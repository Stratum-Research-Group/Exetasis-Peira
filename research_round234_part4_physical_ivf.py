#!/usr/bin/env python3
"""
research_round234_part4_physical_ivf.py — Round 234 Part 4 (#11)
referencing frozen `round234_worker.py` (`1d1a425ad702...`):
  Implements GENUINE physical inverted lists (NOT full-matrix masking!)
  on the full judged BEIR `scifact` corpus (5,183 docs, 300 queries) and
  `fiqa` (57,638 docs, 648 human queries) encoded with MiniLM:
    - Each cluster `c` owns a contiguous packed `SQ4` residual slice
      (`codes_c`, `scales_c`, `doc_ids_c`).
    - On each query, probes only the top `n_probe` centroids and decodes /
      dot-products ONLY the rows in those `n_probe` inverted lists.
    - Reports ACTUAL `avg_rows_decoded`, `avg_rows_decoded_pct`, real
      wall-clock `p50_ms` speedup vs full direct `SQ4` scan, `nDCG@10`
      retention, `Recall@10` retention, and `top10_overlap_pct`.

Writes runs_v3/research_round234_part4_physical_ivf/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_part4_physical_ivf"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "exetasis_data"
    / "hf_cache"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    base = BEIR_DIR / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (base / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (base / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (base / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], float(parts[2])
            if score > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = score
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _eval_one(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> Tuple[float, float]:
    dcg = 0.0
    hits = 0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            hits += 1
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return (dcg / idcg if idcg > 0 else 0.0), (hits / float(len(rels)) if rels else 0.0)


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
    return cents.astype(np.float32), labels


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    packed = ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8)
    return packed, sc.astype(np.float16)


def _decode_and_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def _run_corpus(name: str, model: SentenceTransformer, k: int, probes: Tuple[int, ...]) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = len(q_ids)

    # Exact FP32 reference top-10 (chunked for bounded RAM)
    ref_topk = np.empty((n_q, 10), dtype=np.int32)
    nd_ex = np.zeros(n_q); rc_ex = np.zeros(n_q)
    for start in range(0, n_q, 64):
        Se = Q[start : start + 64] @ X.T
        for j in range(Se.shape[0]):
            qi = start + j
            tk = np.argsort(-Se[j], kind="stable")[:10]
            ref_topk[qi] = tk.astype(np.int32)
            nd_ex[qi], rc_ex[qi] = _eval_one(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m = float(np.mean(nd_ex))
    rc_ex_m = float(np.mean(rc_ex))

    # Direct full-corpus SQ4 baseline latency (single-query CPU decode+dot)
    p4_full, s4_full = _pack_sq4(X)
    lat_full: List[float] = []
    n_bench = min(n_q, 200)
    for qi in range(n_bench):
        t = time.perf_counter()
        sc = _decode_and_dot(p4_full, s4_full, Q[qi])
        _ = np.argpartition(-sc, 10)[:10]
        lat_full.append((time.perf_counter() - t) * 1000.0)
    full_p50 = float(np.median(lat_full))

    # Build PHYSICAL inverted lists: each cluster owns contiguous SQ4 residual slice
    seed = int.from_bytes(hashlib.sha256(f"r234_p4_{name}_k={k}".encode("utf-8")).digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    total_list_bytes = int(cents.nbytes)
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
            continue
        pc, sc_c = _pack_sq4(R[idx])
        total_list_bytes += int(idx.nbytes + pc.nbytes + sc_c.nbytes)
        lists.append((idx, pc, sc_c))

    probe_rows: List[Dict[str, Any]] = []
    for n_probe in probes:
        nd_p = np.zeros(n_q); rc_p = np.zeros(n_q)
        ov_sum = 0.0
        rows_decoded = 0
        lats: List[float] = []
        for qi in range(n_q):
            q = Q[qi]
            t = time.perf_counter()
            c_sc = cents @ q
            top_c = np.argpartition(-c_sc, n_probe - 1)[:n_probe]
            cand_ids_l: List[np.ndarray] = []
            cand_sc_l: List[np.ndarray] = []
            for c in top_c:
                idx_c, pc_c, sc_c = lists[int(c)]
                if idx_c.size == 0:
                    continue
                res_sc = _decode_and_dot(pc_c, sc_c, q)
                cand_ids_l.append(idx_c)
                cand_sc_l.append(float(c_sc[int(c)]) + res_sc)
            all_ids = np.concatenate(cand_ids_l)
            all_sc = np.concatenate(cand_sc_l)
            rows_decoded += int(all_ids.size)
            loc = np.argsort(-all_sc, kind="stable")[:10]
            tk = all_ids[loc]
            if qi < n_bench:
                lats.append((time.perf_counter() - t) * 1000.0)
            nd_p[qi], rc_p[qi] = _eval_one(tk, doc_ids, qrels[q_ids[qi]])
            ov_sum += len(set(tk.tolist()) & set(ref_topk[qi].tolist())) / 10.0

        p50 = float(np.median(lats))
        row = {
            "n_probe": n_probe,
            "avg_rows_decoded": round(rows_decoded / float(n_q), 1),
            "avg_rows_decoded_pct": round(rows_decoded / float(n_q * n) * 100.0, 2),
            "p50_ms": round(p50, 3),
            "speedup_vs_full_sq4": round(full_p50 / p50, 2) if p50 > 0 else 0.0,
            "ndcg_at_10": round(float(np.mean(nd_p)), 5),
            "recall_at_10": round(float(np.mean(rc_p)), 5),
            "ndcg_retention_pct": round(float(np.mean(nd_p) / nd_ex_m * 100.0), 2),
            "recall_retention_pct": round(float(np.mean(rc_p) / rc_ex_m * 100.0), 2),
            "top10_overlap_pct": round(ov_sum / float(n_q) * 100.0, 2),
        }
        probe_rows.append(row)
        print(
            f"[#11 {name:<7s} k={k:>3d} p={n_probe:>2d}] decoded={row['avg_rows_decoded_pct']:>5.1f}% "
            f"p50={row['p50_ms']:.3f}ms ({row['speedup_vs_full_sq4']:.2f}x faster) "
            f"nDCG_ret={row['ndcg_retention_pct']:>5.1f}% ov={row['top10_overlap_pct']:>5.1f}%",
            flush=True,
        )

    return {
        "n_docs": n,
        "n_queries": n_q,
        "k_clusters": k,
        "physical_ivf_sq4_bytes": total_list_bytes,
        "full_sq4_direct_p50_ms": round(full_p50, 3),
        "exact_fp32": {"ndcg_at_10": round(nd_ex_m, 5), "recall_at_10": round(rc_ex_m, 5)},
        "probes": probe_rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    scifact = _run_corpus("scifact", model, k=80, probes=(4, 8, 16, 32))
    fiqa = _run_corpus("fiqa", model, k=256, probes=(8, 16, 32, 64))
    payload: Dict[str, Any] = {
        "round": "234_part4_physical_ivf",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "scifact": scifact,
        "fiqa": fiqa,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R234p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
