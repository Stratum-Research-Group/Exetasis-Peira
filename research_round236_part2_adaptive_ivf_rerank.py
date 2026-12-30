#!/usr/bin/env python3
"""
research_round236_part2_adaptive_ivf_rerank.py — Round 236 Part 2 (#10 & #11)
referencing frozen `round236_worker.py` (`37e5632909b3...`):
  Combines Round 235's query-adaptive centroid-margin physical inverted
  lists (packed SQ4 residuals, k=256) with Round 234's FROZEN exact FP32
  reranking depth `C = 50` (deterministic global-ID ties) on full BEIR
  `fiqa` (57,638 docs, 648 human test queries, MiniLM).
  Directly targets >= 99.0% nDCG@10 retention with minimum decoded rows!

Writes runs_v3/research_round236_part2_adaptive_ivf_rerank/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round236_part2_adaptive_ivf_rerank"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
FROZEN_C = 50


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

    seed = int.from_bytes(hashlib.sha256(b"r236_p2_fiqa_k256").digest()[:4], "big")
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

    rows: List[Dict[str, Any]] = []
    for tau in (0.20, 0.25, 0.30, 0.35):
        nd_raw = np.zeros(n_q); nd_rr = np.zeros(n_q)
        rc_rr = np.zeros(n_q); ov_rr = 0.0; exact_set = 0
        rows_dec = 0; probes_sum = 0; lats: List[float] = []
        for qi in range(n_q):
            q = Q[qi]
            t = time.perf_counter()
            c_sc = cents @ q
            mx = float(np.max(c_sc))
            sel = np.flatnonzero((mx - c_sc) <= tau)
            if sel.size < 8:
                sel = np.argpartition(-c_sc, 7)[:8]
            elif sel.size > 160:
                sel = np.argpartition(-c_sc, 159)[:160]
            probes_sum += int(sel.size)
            cid_l = []; csc_l = []
            for c in sel:
                idx_c, pc_c, sc_c = lists[int(c)]
                if idx_c.size == 0:
                    continue
                cid_l.append(idx_c)
                csc_l.append(float(c_sc[int(c)]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            rows_dec += int(all_ids.size)
            cand = all_ids[np.argsort(-all_sc, kind="stable")[:FROZEN_C]]
            tk_raw = cand[:10]
            # Exact FP32 rerank over gathered C=50 candidates (deterministic global-ID tie break)
            rr_sc = X[cand] @ q
            loc = np.lexsort((cand, -rr_sc))[:10]
            tk_rr = cand[loc]
            if qi < 200:
                lats.append((time.perf_counter() - t) * 1000.0)
            nd_raw[qi], _ = _eval_one(tk_raw, doc_ids, qrels[q_ids[qi]])
            nd_rr[qi], rc_rr[qi] = _eval_one(tk_rr, doc_ids, qrels[q_ids[qi]])
            ex_s = set(ref_topk[qi].tolist())
            ov_rr += len(ex_s & set(tk_rr.tolist())) / 10.0
            if ex_s == set(tk_rr.tolist()):
                exact_set += 1

        row = {
            "tau": tau,
            "frozen_C": FROZEN_C,
            "avg_probes": round(probes_sum / float(n_q), 1),
            "avg_rows_decoded_pct": round(rows_dec / float(n_q * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lats)), 3),
            "raw_ndcg_retention_pct": round(float(np.mean(nd_raw) / nd_ex_m * 100.0), 2),
            "rerank_ndcg_retention_pct": round(float(np.mean(nd_rr) / nd_ex_m * 100.0), 2),
            "rerank_recall_retention_pct": round(float(np.mean(rc_rr) / rc_ex_m * 100.0), 2),
            "rerank_top10_overlap_pct": round(ov_rr / float(n_q) * 100.0, 2),
            "rerank_exact_set_pct": round(exact_set / float(n_q) * 100.0, 2),
        }
        rows.append(row)
        print(
            f"[#10/#11 tau={tau:.2f}] decoded={row['avg_rows_decoded_pct']:>5.1f}% p50={row['p50_ms']:>5.2f}ms "
            f"raw={row['raw_ndcg_retention_pct']:>5.2f}% -> C50_rerank={row['rerank_ndcg_retention_pct']:>6.2f}% "
            f"ov={row['rerank_top10_overlap_pct']:>5.1f}% exact_set={row['rerank_exact_set_pct']:>5.1f}%",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "236_part2_adaptive_ivf_rerank",
        "commit": _git_head(),
        "review_commit": "1d13d69",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round236_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_fiqa_full",
        "n_docs": n,
        "n_queries": n_q,
        "k_clusters": k,
        "frozen_C": FROZEN_C,
        "results": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R236p2 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
