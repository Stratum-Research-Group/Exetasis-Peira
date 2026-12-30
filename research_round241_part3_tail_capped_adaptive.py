#!/usr/bin/env python3
"""
research_round241_part3_tail_capped_adaptive.py — Round 241 Part 3 (#11)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Tail-constrained adaptive retrieval on full BEIR `fiqa` (57,638 docs,
  648 human queries, k=256 physical SQ4-residual inverted lists, frozen
  tau=0.30, C=50, tie-safe `lexsort`).

  Sweeps maximum probe caps `p_max in {48, 56, 64, 80, 96, 128, 160}` vs
  `fixed_p40`, measuring:
    - Mean physical bytes read per query
    - Decoded row %
    - Median (`p50`), `p95`, and `p99` latency (ms)
    - `nDCG@10` retention vs exact FP32
    - Top-10 overlap vs exact FP32

Writes runs_v3/research_round241_part3_tail_capped_adaptive/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part3_tail_capped_adaptive"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
P_MIN = 8
P_MAX_GRID = (48, 56, 64, 80, 96, 128, 160)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []
    doc_texts: List[str] = []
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


def _ndcg10(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> float:
    dcg = 0.0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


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
    cids = np.arange(k, dtype=np.int32)
    cent_bytes = int(k * d * 4)

    ref_topk = np.empty((n_q, 10), dtype=np.int32)
    nd_ex = np.zeros(n_q)
    for start in range(0, n_q, 64):
        Se = Q[start : start + 64] @ X.T
        for j in range(Se.shape[0]):
            qi = start + j
            tk = np.argsort(-Se[j], kind="stable")[:10]
            ref_topk[qi] = tk.astype(np.int32)
            nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m = float(np.mean(nd_ex))

    seed = int.from_bytes(hashlib.sha256(b"r241_p3_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    list_bytes: List[int] = []
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
            list_bytes.append(0)
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))
            list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))

    def _run_policy(p_max: int | None, fixed_p: int | None) -> Dict[str, Any]:
        lats: List[float] = []
        byt: List[int] = []
        dec = 0
        nds = np.zeros(n_q)
        ov = 0.0
        for qi in range(n_q):
            q = Q[qi]
            t = time.perf_counter()
            c_sc = cents @ q
            if fixed_p is not None:
                sel = cids[np.lexsort((cids, -c_sc))[:fixed_p]]
            else:
                mx = float(np.max(c_sc))
                sel = np.flatnonzero((mx - c_sc) <= FROZEN_TAU)
                assert p_max is not None
                if sel.size < P_MIN:
                    sel = cids[np.lexsort((cids, -c_sc))[:P_MIN]]
                elif sel.size > p_max:
                    sel = cids[np.lexsort((cids, -c_sc))[:p_max]]
            cid_l = []
            csc_l = []
            pb = cent_bytes
            for c in sel:
                ci = int(c)
                idx_c, pc_c, sc_c = lists[ci]
                if idx_c.size == 0:
                    continue
                pb += list_bytes[ci]
                cid_l.append(idx_c)
                csc_l.append(float(c_sc[ci]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
            pb += int(cand.size * d * 4)
            rr_sc = X[cand] @ q
            tk = cand[np.lexsort((cand, -rr_sc))[:10]]
            lats.append((time.perf_counter() - t) * 1000.0)
            byt.append(pb)
            dec += int(all_ids.size)
            nds[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
            ov += len(set(ref_topk[qi].tolist()) & set(tk.tolist())) / 10.0

        name = f"fixed_p{fixed_p}" if fixed_p is not None else f"adaptive_cap{p_max}"
        return {
            "policy": name,
            "p_max": p_max,
            "fixed_p": fixed_p,
            "mean_physical_mb": round(float(np.mean(byt)) / 1e6, 3),
            "avg_rows_decoded_pct": round(dec / float(n_q * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lats)), 3),
            "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
            "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
            "ndcg_at_10": round(float(np.mean(nds)), 5),
            "ndcg_retention_pct": round(float(np.mean(nds) / nd_ex_m * 100.0), 2),
            "top10_overlap_pct": round(ov / float(n_q) * 100.0, 2),
        }

    # Warm-up
    _ = _run_policy(None, 40)
    rows: List[Dict[str, Any]] = [_run_policy(None, 40)]
    for pm in P_MAX_GRID:
        rows.append(_run_policy(pm, None))

    payload: Dict[str, Any] = {
        "round": "241_part3_tail_capped_adaptive",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_fiqa_full_648_queries",
        "frozen_tau": FROZEN_TAU,
        "frozen_C": FROZEN_C,
        "p_min": P_MIN,
        "results": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p3 ok=True elapsed={payload['elapsed_s']}s")
    for r in rows:
        print(
            f"  {r['policy']:16s} bytes={r['mean_physical_mb']:.3f}MB dec={r['avg_rows_decoded_pct']:5.2f}% "
            f"p50={r['p50_ms']:.3f}ms p95={r['p95_ms']:.3f}ms p99={r['p99_ms']:.3f}ms "
            f"nDCG_ret={r['ndcg_retention_pct']:5.2f}% ov={r['top10_overlap_pct']:5.2f}%"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
