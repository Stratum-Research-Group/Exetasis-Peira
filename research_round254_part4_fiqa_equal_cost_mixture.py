#!/usr/bin/env python3
"""
research_round254_part4_fiqa_equal_cost_mixture.py — Round 254 Part 4 (#11)
referencing frozen `round241_worker.py` (`11382e622462...`).

Complements Round 252 Part 7 (`scidocs`) by running the executable
equal-cost randomized fixed-probe mixture vs adaptive(1.75σ) comparison on
BEIR `fiqa` (57,638 docs, K=256, C=50) with BOTH:
  - Paired `Δ nDCG@10` (`10,000` bootstrap `CI95`)
  - Paired `Δ p50` and `Δ p99` latency (`ms`, `2,000` paired bootstrap `CI95`)
  - Exact held-out byte drift (`%`) on identical indexes and interleaved order.

Writes runs_v3/research_round254_part4_fiqa_equal_cost_mixture/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round254_part4_fiqa_equal_cost_mixture"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 256
FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50
ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 128),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 128),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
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


def _paired_mean_ci(diff: np.ndarray, seed: int, n_boot: int = 10000) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    boot = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _paired_pct_diff_ci(a: np.ndarray, b: np.ndarray, pct: float, seed: int, n_boot: int = 2000) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    obs = float(np.percentile(a, pct) - np.percentile(b, pct))
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(np.percentile(a[idx], pct) - np.percentile(b[idx], pct))
    return obs, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_fiqa()
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)
    rows: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        n, d = X.shape
        n_q = len(q_ids)
        cids = np.arange(FROZEN_K, dtype=np.int32)
        cent_bytes = int(FROZEN_K * d * 4)
        cand_fixed_b = FROZEN_C * d * 4

        rng_s = np.random.default_rng(25404)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
        sc_eval = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        nd_ex_m = float(np.mean([
            _ndcg10(np.argsort(-sc_eval[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
            for j in range(len(eval_idx))
        ]))

        seed = int.from_bytes(hashlib.sha256(f"r254_p4_{enc_name}".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
        R = X - cents[labels]
        lists, list_bytes = [], []
        for c in range(FROZEN_K):
            idx = np.flatnonzero(labels == c).astype(np.int32)
            if idx.size == 0:
                lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                list_bytes.append(0)
            else:
                pc, sc = _pack_sq4(R[idx])
                lists.append((idx, pc, sc))
                list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))
        lb_arr = np.array(list_bytes, dtype=np.int64)

        cs_all = Q @ cents.T
        order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)

        def _sel_adapt(qi: int) -> np.ndarray:
            cs = cs_all[qi]
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
            if sel.size < FROZEN_P_MIN:
                return order_all[qi, :FROZEN_P_MIN]
            if sel.size > FROZEN_P_MAX:
                return order_all[qi, :FROZEN_P_MAX]
            return sel

        # Calibration split: bracket adaptive mean bytes with (p_lo, p_hi, w)
        cal_a = float(np.mean([cent_bytes + cand_fixed_b + int(lb_arr[_sel_adapt(int(qi))].sum()) for qi in cal_idx]))
        cal_f = np.array([
            cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :p]].sum(axis=1)))
            for p in range(FROZEN_P_MIN, FROZEN_P_MAX + 1)
        ])
        p_hi_i = int(np.searchsorted(cal_f, cal_a))
        p_hi_i = max(1, min(p_hi_i, len(cal_f) - 1))
        p_lo = FROZEN_P_MIN + p_hi_i - 1
        p_hi = FROZEN_P_MIN + p_hi_i
        denom = max(float(cal_f[p_hi_i] - cal_f[p_hi_i - 1]), 1.0)
        w = max(0.0, min(1.0, float((cal_a - cal_f[p_hi_i - 1]) / denom)))

        def _exec(qi: int, sel: np.ndarray) -> Tuple[np.ndarray, int]:
            q = Q[qi]
            cs = cs_all[qi]
            cid_l, csc_l, pb = [], [], cent_bytes
            for c in sel:
                ci = int(c)
                idx_c, pc_c, sc_c = lists[ci]
                if idx_c.size == 0:
                    continue
                pb += list_bytes[ci]
                cid_l.append(idx_c)
                csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
            pb += int(cand.size * d * 4)
            return cand[np.lexsort((cand, -(X[cand] @ q)))[:10]], int(pb)

        rng_mix = np.random.default_rng(254041)
        nd_a, nd_m = np.zeros(len(eval_idx)), np.zeros(len(eval_idx))
        b_a, b_m = np.zeros(len(eval_idx)), np.zeros(len(eval_idx))
        lat_a, lat_m = np.zeros(len(eval_idx)), np.zeros(len(eval_idx))

        _exec(int(eval_idx[0]), _sel_adapt(int(eval_idx[0])))

        for j, qi_v in enumerate(eval_idx):
            qi = int(qi_v)
            rels = qrels[q_ids[qi]]
            sel_mix = order_all[qi, :(p_hi if float(rng_mix.random()) < w else p_lo)]
            for which in rng_mix.permutation(2):
                ts = time.perf_counter()
                if int(which) == 0:
                    tk, pb = _exec(qi, _sel_adapt(qi))
                    lat_a[j] = (time.perf_counter() - ts) * 1000.0
                    b_a[j] = pb
                    nd_a[j] = _ndcg10(tk, doc_ids, rels)
                else:
                    tk, pb = _exec(qi, sel_mix)
                    lat_m[j] = (time.perf_counter() - ts) * 1000.0
                    b_m[j] = pb
                    nd_m[j] = _ndcg10(tk, doc_ids, rels)

        dm, lo, hi = _paired_mean_ci(nd_a - nd_m, seed=254042)
        dp50, p50_lo, p50_hi = _paired_pct_diff_ci(lat_a, lat_m, 50.0, seed=254043)
        dp99, p99_lo, p99_hi = _paired_pct_diff_ci(lat_a, lat_m, 99.0, seed=254044)
        drift_pct = (float(np.mean(b_a)) / float(np.mean(b_m)) - 1.0) * 100.0
        rec = {
            "encoder": enc_name,
            "cal_mix": {"p_lo": p_lo, "p_hi": p_hi, "w_hi": round(w, 4)},
            "eval_adaptive_mb": round(float(np.mean(b_a)) / 1e6, 3),
            "eval_mixture_mb": round(float(np.mean(b_m)) / 1e6, 3),
            "byte_drift_pct": round(drift_pct, 2),
            "adaptive_ret_pct": round(float(np.mean(nd_a) / nd_ex_m * 100.0), 2),
            "mixture_ret_pct": round(float(np.mean(nd_m) / nd_ex_m * 100.0), 2),
            "adaptive_p50_p99_ms": [round(float(np.percentile(lat_a, 50)), 3), round(float(np.percentile(lat_a, 99)), 3)],
            "mixture_p50_p99_ms": [round(float(np.percentile(lat_m, 50)), 3), round(float(np.percentile(lat_m, 99)), 3)],
            "delta_ndcg_adapt_minus_mix": round(dm, 6),
            "ci95_ndcg_adapt_minus_mix": [round(lo, 6), round(hi, 6)],
            "delta_p50_ms_adapt_minus_mix": round(dp50, 3),
            "ci95_p50_ms_adapt_minus_mix": [round(p50_lo, 3), round(p50_hi, 3)],
            "delta_p99_ms_adapt_minus_mix": round(dp99, 3),
            "ci95_p99_ms_adapt_minus_mix": [round(p99_lo, 3), round(p99_hi, 3)],
        }
        rows.append(rec)
        print(
            f"  [{enc_name:9s}] mix=({p_lo}/{p_hi},w={w:.2f}) | "
            f"a={rec['eval_adaptive_mb']}MB/{rec['adaptive_ret_pct']}%/{rec['adaptive_p50_p99_ms']}ms vs "
            f"m={rec['eval_mixture_mb']}MB/{rec['mixture_ret_pct']}%/{rec['mixture_p50_p99_ms']}ms | "
            f"drift={drift_pct:+.2f}% ΔnDCG={dm:+.5f} Δp50={dp50:+.3f}ms Δp99={dp99:+.3f}ms",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "254_part4_fiqa_equal_cost_mixture",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "fiqa",
        "k_centroids": FROZEN_K,
        "n_cal_queries": int(len(cal_idx)),
        "n_eval_queries": int(len(eval_idx)),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R254p4 ok=True elapsed={payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
