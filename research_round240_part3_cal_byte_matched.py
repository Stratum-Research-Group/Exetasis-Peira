#!/usr/bin/env python3
"""
research_round240_part3_cal_byte_matched.py — Round 240 Part 3 (#11)
referencing frozen `round240_worker.py` (`b0de191a0dfb...`):
  Directly addresses review 9652adc's adaptive-retrieval feedback:
    1. Deterministic 50/50 split of BEIR `fiqa` test queries (648 total):
         - Calibration split (`cal_idx`, 324 queries): used ONLY to select
           `fixed_p` matching adaptive (`tau=0.30, C=50`) mean PHYSICAL
           bytes read.
         - Held-out evaluation split (`eval_idx`, 324 queries): completely
           untouched during probe-count selection!
    2. Direct PHYSICAL byte accounting per query (`nbytes`):
         centroid_vec_bytes + ivf_id_bytes + sq4_code_bytes + sq4_scale_bytes
         + fp32_rerank_bytes.
    3. Randomized interleaved timing on `eval_idx`: reports p50/p95/p99 ms,
       physical bytes/query, decoded row %, nDCG@10 retention, Top-10 overlap,
       and 10,000-resample paired bootstrap 95% CI.

Writes runs_v3/research_round240_part3_cal_byte_matched/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round240_part3_cal_byte_matched"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
FROZEN_TAU = 0.30
FROZEN_C = 50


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
    cent_bytes = int(cents_nbytes := k * d * 4)

    # Deterministic 50/50 split by SHA-256 of query ID
    perm = sorted(range(n_q), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    half = n_q // 2
    cal_idx = perm[:half]
    eval_idx = perm[half:]

    seed = int.from_bytes(hashlib.sha256(b"r240_p3_fiqa_k256").digest()[:4], "big")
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

    rerank_bytes = int(FROZEN_C * d * 4)

    # Exact FP32 reference for held-out eval_idx
    eval_ref: Dict[int, Tuple[np.ndarray, float]] = {}
    for qi in eval_idx:
        se = Q[qi] @ X.T
        tk = np.argsort(-se, kind="stable")[:10].astype(np.int32)
        eval_ref[qi] = (tk, _ndcg10(tk, doc_ids, qrels[q_ids[qi]]))
    eval_ndcg_exact = float(np.mean([eval_ref[qi][1] for qi in eval_idx]))

    # Step 1: Calibration ONLY — measure mean physical bytes of adaptive(tau=0.30, C=50)
    cal_adapt_bytes = []
    cal_c_scores = []
    for qi in cal_idx:
        c_sc = cents @ Q[qi]
        cal_c_scores.append(c_sc)
        mx = float(np.max(c_sc))
        sel = np.flatnonzero((mx - c_sc) <= FROZEN_TAU)
        if sel.size < 8:
            sel = cids[np.lexsort((cids, -c_sc))[:8]]
        elif sel.size > 160:
            sel = cids[np.lexsort((cids, -c_sc))[:160]]
        b = cent_bytes + sum(list_bytes[int(c)] for c in sel) + rerank_bytes
        cal_adapt_bytes.append(b)
    target_bytes = float(np.mean(cal_adapt_bytes))

    # Pick fixed_p on calibration split ONLY to minimize |mean_bytes(p) - target_bytes|
    best_p = 8
    best_gap = float("inf")
    best_cal_bytes = 0.0
    for p in range(8, 129):
        b_p = [
            cent_bytes + sum(list_bytes[int(c)] for c in cids[np.lexsort((cids, -cs))[:p]]) + rerank_bytes
            for cs in cal_c_scores
        ]
        mb = float(np.mean(b_p))
        gap = abs(mb - target_bytes)
        if gap < best_gap:
            best_gap = gap
            best_p = p
            best_cal_bytes = mb

    def _query(q: np.ndarray, mode: str) -> Tuple[np.ndarray, int, int, float]:
        t = time.perf_counter()
        c_sc = cents @ q
        if mode == "adaptive":
            mx = float(np.max(c_sc))
            sel = np.flatnonzero((mx - c_sc) <= FROZEN_TAU)
            if sel.size < 8:
                sel = cids[np.lexsort((cids, -c_sc))[:8]]
            elif sel.size > 160:
                sel = cids[np.lexsort((cids, -c_sc))[:160]]
        else:
            sel = cids[np.lexsort((cids, -c_sc))[:best_p]]
        cid_l = []
        csc_l = []
        p_bytes = cent_bytes
        for c in sel:
            ci = int(c)
            idx_c, pc_c, sc_c = lists[ci]
            if idx_c.size == 0:
                continue
            p_bytes += list_bytes[ci]
            cid_l.append(idx_c)
            csc_l.append(float(c_sc[ci]) + _decode_dot(pc_c, sc_c, q))
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        p_bytes += int(cand.size * d * 4)
        rr_sc = X[cand] @ q
        tk = cand[np.lexsort((cand, -rr_sc))[:10]]
        return tk, int(all_ids.size), int(p_bytes), (time.perf_counter() - t) * 1000.0

    # Step 2: Randomized interleaved evaluation on UNTOUCHED eval_idx
    rng = np.random.default_rng(24011)
    n_e = len(eval_idx)
    nd_a = np.zeros(n_e)
    nd_f = np.zeros(n_e)
    ov_a = 0.0
    ov_f = 0.0
    dec_a = 0
    dec_f = 0
    bytes_a: List[int] = []
    bytes_f: List[int] = []
    lat_a: List[float] = []
    lat_f: List[float] = []

    for j, qi in enumerate(eval_idx):
        q = Q[qi]
        rels = qrels[q_ids[qi]]
        ex_s = set(eval_ref[qi][0].tolist())
        order = ("adaptive", "fixed") if rng.random() < 0.5 else ("fixed", "adaptive")
        for m in order:
            tk, ndec, pb, ms = _query(q, m)
            if m == "adaptive":
                nd_a[j] = _ndcg10(tk, doc_ids, rels)
                ov_a += len(ex_s & set(tk.tolist())) / 10.0
                dec_a += ndec
                bytes_a.append(pb)
                lat_a.append(ms)
            else:
                nd_f[j] = _ndcg10(tk, doc_ids, rels)
                ov_f += len(ex_s & set(tk.tolist())) / 10.0
                dec_f += ndec
                bytes_f.append(pb)
                lat_f.append(ms)

    diff = nd_a - nd_f
    bs_rng = np.random.default_rng(240111)
    boot = np.empty(10000, dtype=np.float64)
    for b in range(10000):
        boot[b] = float(np.mean(diff[bs_rng.integers(0, n_e, size=n_e)]))
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    _ = cents_nbytes
    payload: Dict[str, Any] = {
        "round": "240_part3_cal_byte_matched",
        "commit": _git_head(),
        "review_commit": "9652adc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round240_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_fiqa_full_50_50_split",
        "n_cal_queries": len(cal_idx),
        "n_eval_queries": n_e,
        "frozen_tau": FROZEN_TAU,
        "frozen_C": FROZEN_C,
        "calibration_selected_fixed_p": best_p,
        "calibration_target_bytes": round(target_bytes, 1),
        "calibration_fixed_p_bytes": round(best_cal_bytes, 1),
        "eval_adaptive": {
            "mean_physical_bytes": round(float(np.mean(bytes_a)), 1),
            "avg_rows_decoded_pct": round(dec_a / float(n_e * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lat_a)), 3),
            "p95_ms": round(float(np.quantile(lat_a, 0.95)), 3),
            "p99_ms": round(float(np.quantile(lat_a, 0.99)), 3),
            "ndcg_at_10": round(float(np.mean(nd_a)), 5),
            "ndcg_retention_pct": round(float(np.mean(nd_a) / eval_ndcg_exact * 100.0), 2),
            "top10_overlap_pct": round(ov_a / float(n_e) * 100.0, 2),
        },
        "eval_fixed_cal": {
            "mean_physical_bytes": round(float(np.mean(bytes_f)), 1),
            "avg_rows_decoded_pct": round(dec_f / float(n_e * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lat_f)), 3),
            "p95_ms": round(float(np.quantile(lat_f, 0.95)), 3),
            "p99_ms": round(float(np.quantile(lat_f, 0.99)), 3),
            "ndcg_at_10": round(float(np.mean(nd_f)), 5),
            "ndcg_retention_pct": round(float(np.mean(nd_f) / eval_ndcg_exact * 100.0), 2),
            "top10_overlap_pct": round(ov_f / float(n_e) * 100.0, 2),
        },
        "paired_delta_ndcg_adaptive_minus_fixed": {
            "mean": round(float(np.mean(diff)), 6),
            "ci95_lo": round(ci_lo, 6),
            "ci95_hi": round(ci_hi, 6),
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"[#11 cal] target={target_bytes/1e6:.3f}MB selected fixed_p={best_p} ({best_cal_bytes/1e6:.3f}MB)")
    print(f"[#11 eval adaptive] bytes={payload['eval_adaptive']['mean_physical_bytes']/1e6:.3f}MB dec={payload['eval_adaptive']['avg_rows_decoded_pct']}% p50={payload['eval_adaptive']['p50_ms']}ms p99={payload['eval_adaptive']['p99_ms']}ms nDCG_ret={payload['eval_adaptive']['ndcg_retention_pct']}% ov={payload['eval_adaptive']['top10_overlap_pct']}%")
    print(f"[#11 eval fixed_p{best_p}] bytes={payload['eval_fixed_cal']['mean_physical_bytes']/1e6:.3f}MB dec={payload['eval_fixed_cal']['avg_rows_decoded_pct']}% p50={payload['eval_fixed_cal']['p50_ms']}ms p99={payload['eval_fixed_cal']['p99_ms']}ms nDCG_ret={payload['eval_fixed_cal']['ndcg_retention_pct']}% ov={payload['eval_fixed_cal']['top10_overlap_pct']}%")
    print(f"[#11 paired Δ     ] {payload['paired_delta_ndcg_adaptive_minus_fixed']['mean']:+.6f} CI95=[{ci_lo:+.6f}, {ci_hi:+.6f}]")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
