#!/usr/bin/env python3
"""
research_round255_part6_optimal_k_equal_bytes.py — Round 255 Part 6 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`).

Completes Round 255 item #15 from independent Windows review 00f3849:
  Compares `K in {64, 128, 256}` at EQUAL decoded bytes (calibrated to match
  `K=128, p=32` on the calibration split) across `minilm_l6` and `bge_small`
  on BEIR `scidocs` (`25,657` docs, `500` cal / `500` held-out eval, `C=50`,
  `3` clustering seeds), reporting bytes, drift, retention, `p50`, `p99`, and QPS.

Writes runs_v3/research_round255_part6_optimal_k_equal_bytes/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_part6_optimal_k_equal_bytes"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

KS = [64, 128, 256]
SEEDS = [2551, 2552, 2553]
REF_K = 128
REF_P = 32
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


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (SCIDOCS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (SCIDOCS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIDOCS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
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

        _, d = X.shape
        n_q = len(q_ids)
        cand_fixed_b = FROZEN_C * d * 4

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
        sc_eval = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        nd_ex_m = float(np.mean([
            _ndcg10(np.argsort(-sc_eval[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
            for j in range(len(eval_idx))
        ]))

        # Build indexes per (K, seed) and compute target bytes from K=128, p=32 on calibration split
        idx_store: Dict[Tuple[int, int], Any] = {}
        target_bytes_per_seed: Dict[int, float] = {}
        for seed in SEEDS:
            for k in KS:
                cents, labels = _spherical_kmeans(X, k, seed=seed + k, iters=12)
                R = X - cents[labels]
                lists, list_bytes = [], []
                for c in range(k):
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
                cids = np.arange(k, dtype=np.int32)
                order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)
                cent_bytes = int(k * d * 4)
                idx_store[(k, seed)] = (lists, list_bytes, lb_arr, cs_all, order_all, cent_bytes)
                if k == REF_K:
                    target_bytes_per_seed[seed] = cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :REF_P]].sum(axis=1)))

        ref_mb_mean = None
        enc_rows = []
        for k in KS:
            rets, mbs, p50s, p99s, qpss, ps_used = [], [], [], [], [], []
            for seed in SEEDS:
                lists, list_bytes, lb_arr, cs_all, order_all, cent_bytes = idx_store[(k, seed)]
                tb = target_bytes_per_seed[seed]
                # Select integer p minimizing |mean_cal_bytes(p) - target_bytes|
                if k == REF_K:
                    p_best = REF_P
                else:
                    best_diff = float("inf")
                    p_best = 1
                    for p_try in range(1, k + 1):
                        mb_try = cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :p_try]].sum(axis=1)))
                        df = abs(mb_try - tb)
                        if df < best_diff:
                            best_diff = df
                            p_best = p_try
                ps_used.append(p_best)

                nd_v = np.zeros(len(eval_idx), dtype=np.float64)
                b_v = np.zeros(len(eval_idx), dtype=np.float64)
                l_v = np.zeros(len(eval_idx), dtype=np.float64)
                ts_all = time.perf_counter()
                for j, qi_v in enumerate(eval_idx):
                    qi = int(qi_v)
                    q = Q[qi]
                    cs = cs_all[qi]
                    ts = time.perf_counter()
                    cid_l, csc_l, pb = [], [], cent_bytes
                    for c in order_all[qi, :p_best]:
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
                    tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                    l_v[j] = (time.perf_counter() - ts) * 1000.0
                    b_v[j] = pb
                    nd_v[j] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
                tot_s = time.perf_counter() - ts_all
                rets.append(float(np.mean(nd_v) / nd_ex_m * 100.0))
                mbs.append(float(np.mean(b_v)) / 1e6)
                p50s.append(float(np.percentile(l_v, 50)))
                p99s.append(float(np.percentile(l_v, 99)))
                qpss.append(len(eval_idx) / max(tot_s, 1e-6))

            mb_m = float(np.mean(mbs))
            if k == REF_K:
                ref_mb_mean = mb_m
            enc_rows.append({
                "k": k,
                "p_matched_per_seed": ps_used,
                "mean_mb": round(mb_m, 3),
                "mean_ret_pct": round(float(np.mean(rets)), 2),
                "std_ret_pct": round(float(np.std(rets)), 2),
                "mean_p50_ms": round(float(np.mean(p50s)), 3),
                "mean_p99_ms": round(float(np.mean(p99s)), 3),
                "mean_qps": round(float(np.mean(qpss)), 1),
            })

        for r in enc_rows:
            r["byte_drift_vs_k128_pct"] = round((r["mean_mb"] / float(ref_mb_mean) - 1.0) * 100.0, 2)
            print(
                f"  [{enc_name:9s} | K={r['k']:3d}] p={r['p_matched_per_seed']} "
                f"mb={r['mean_mb']:.3f} ({r['byte_drift_vs_k128_pct']:+.2f}%) "
                f"ret={r['mean_ret_pct']:.2f}±{r['std_ret_pct']:.2f}% "
                f"p50={r['mean_p50_ms']:.3f}ms p99={r['mean_p99_ms']:.3f}ms qps={r['mean_qps']:.1f}",
                flush=True,
            )
        rows.append({"encoder": enc_name, "results": enc_rows})

    payload = {
        "round": "255_part6_optimal_k_equal_bytes",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "corpus": "scidocs",
        "ks": KS,
        "seeds": SEEDS,
        "ref_k": REF_K,
        "ref_p": REF_P,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R255p6 ok=True elapsed={payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
