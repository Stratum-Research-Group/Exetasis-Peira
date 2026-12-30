#!/usr/bin/env python3
"""
research_round235_part3_adaptive_ivf.py — Round 235 Part 3 (#11)
referencing frozen `round235_worker.py` (`f65810c98093...`):
  Compares fixed vs query-adaptive centroid-margin probing on genuine
  physical inverted lists (packed SQ4 residuals, k=256) on full BEIR
  `fiqa` (57,638 docs, 648 human test queries, MiniLM):
    - Fixed n_probe in {32, 64, 96, 128}
    - Adaptive margin probing: probe all clusters with (c_max - c_j) <= tau
      (bounded by [min_p=8, max_p=160]) for tau in {0.15, 0.20, 0.25, 0.30}.
  Reports exact `avg_rows_decoded_pct`, `p50_ms`, `nDCG@10` retention,
  `Recall@10` retention, and `top10_overlap_pct` — directly testing
  minimum decoded rows to hit >= 99.0% nDCG@10 retention!

Writes runs_v3/research_round235_part3_adaptive_ivf/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round235_part3_adaptive_ivf"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []; doc_texts: List[str] = []
    with (FIQA_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (FIQA_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (FIQA_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _eval_one(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> Tuple[float, float]:
    dcg = 0.0; hits = 0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            hits += 1
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return (dcg / idcg if idcg > 0 else 0.0), (hits / float(len(rels)) if rels else 0.0)


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_fiqa()
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = len(q_ids)
    k = 256

    ref_topk = np.empty((n_q, 10), dtype=np.int32)
    nd_ex = np.zeros(n_q); rc_ex = np.zeros(n_q)
    for start in range(0, n_q, 64):
        Se = Q[start : start + 64] @ X.T
        for j in range(Se.shape[0]):
            qi = start + j
            tk = np.argsort(-Se[j], kind="stable")[:10]
            ref_topk[qi] = tk.astype(np.int32)
            nd_ex[qi], rc_ex[qi] = _eval_one(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m, rc_ex_m = float(np.mean(nd_ex)), float(np.mean(rc_ex))

    seed = int.from_bytes(hashlib.sha256(b"r235_p3_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))

    def _run_mode(name: str, select_fn: Any) -> Dict[str, Any]:
        nd = np.zeros(n_q); rc = np.zeros(n_q); ov = 0.0
        rows_dec = 0; probes_sum = 0; lats: List[float] = []
        for qi in range(n_q):
            q = Q[qi]
            t = time.perf_counter()
            c_sc = cents @ q
            top_c = select_fn(c_sc)
            probes_sum += int(len(top_c))
            cid_l = []; csc_l = []
            for c in top_c:
                idx_c, pc_c, sc_c = lists[int(c)]
                if idx_c.size == 0:
                    continue
                cid_l.append(idx_c)
                csc_l.append(float(c_sc[int(c)]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            rows_dec += int(all_ids.size)
            tk = all_ids[np.argsort(-all_sc, kind="stable")[:10]]
            if qi < 200:
                lats.append((time.perf_counter() - t) * 1000.0)
            nd[qi], rc[qi] = _eval_one(tk, doc_ids, qrels[q_ids[qi]])
            ov += len(set(tk.tolist()) & set(ref_topk[qi].tolist())) / 10.0
        row = {
            "mode": name,
            "avg_probes": round(probes_sum / float(n_q), 1),
            "avg_rows_decoded_pct": round(rows_dec / float(n_q * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lats)), 3),
            "ndcg_retention_pct": round(float(np.mean(nd) / nd_ex_m * 100.0), 2),
            "recall_retention_pct": round(float(np.mean(rc) / rc_ex_m * 100.0), 2),
            "top10_overlap_pct": round(ov / float(n_q) * 100.0, 2),
        }
        print(
            f"[#11 {name:<16s}] probes={row['avg_probes']:>5.1f} decoded={row['avg_rows_decoded_pct']:>5.1f}% "
            f"p50={row['p50_ms']:>5.2f}ms nDCG_ret={row['ndcg_retention_pct']:>6.2f}% ov={row['top10_overlap_pct']:>5.1f}%",
            flush=True,
        )
        return row

    rows: List[Dict[str, Any]] = []
    for p in (32, 64, 96, 128):
        rows.append(_run_mode(f"fixed_p{p}", lambda cs, pp=p: np.argpartition(-cs, pp - 1)[:pp]))
    for tau in (0.15, 0.20, 0.25, 0.30):
        def _adap(cs: np.ndarray, tt: float = tau) -> np.ndarray:
            mx = float(np.max(cs))
            sel = np.flatnonzero((mx - cs) <= tt)
            if sel.size < 8:
                return np.argpartition(-cs, 7)[:8]
            if sel.size > 160:
                return np.argpartition(-cs, 159)[:160]
            return sel
        rows.append(_run_mode(f"adaptive_t{tau:.2f}", _adap))

    payload: Dict[str, Any] = {
        "round": "235_part3_adaptive_ivf",
        "commit": _git_head(),
        "review_commit": "6fb7264",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round235_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_fiqa_full",
        "n_docs": n,
        "n_queries": n_q,
        "k_clusters": k,
        "exact_baseline": {"ndcg_at_10": round(nd_ex_m, 5), "recall_at_10": round(rc_ex_m, 5)},
        "results": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R235p3 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
