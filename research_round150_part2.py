#!/usr/bin/env python3
"""
research_round150_part2.py — Round 150 (Part 2) addressing High items #4-#5
from review commit 57a4077:
  - #4 High: Measure the exact reranking seed floor on real BEIR corpora
        (SciFact and NFCorpus) preserving train/dev/test splits separately.
        Pair initial seed counts `seed_k in {5, 8, 16, 32}` for certified
        INT8 and INT4 plus fixed-size rerank controls (no bound) on the
        same held-out `test` queries (`300` SciFact, `323` NFCorpus), returning
        10 IDs for true top-10 relevance (Recall@10, nDCG@10, MRR@10) and
        exact ordered top-5 / top-10 agreement vs FP64 oracle.
  - #5 High: Selector stability with strictly disjoint calibration (`train`)
        and evaluation (`test`) queries across probe sizes `m in {10, 50, 100}`
        (500 random draws per size), comparing Fixed INT8, Fixed INT4, and the
        2% INT4 candidate-fraction rule with calibration cost and regret.

Exits non-zero if ANY certified exact-ordering check fails!
Writes runs_v3/research_round150_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from round150_worker import unified_bounded_eligible_topk_v150

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round150_part2"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir_splits(name: str):
    base = BEIR_ROOT / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with open(base / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            doc_texts.append(((row.get("title") or "") + " " + (row.get("text") or "")).strip())

    qrels_by_split: Dict[str, Dict[str, Dict[str, int]]] = {}
    for tsv in sorted((base / "qrels").glob("*.tsv")):
        sp = tsv.stem
        d_sp: Dict[str, Dict[str, int]] = {}
        with open(tsv, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, did, sc = parts[0], parts[1], int(parts[2])
                if sc > 0:
                    d_sp.setdefault(qid, {})[did] = sc
        qrels_by_split[sp] = d_sp

    all_q: Dict[str, str] = {}
    with open(base / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_q[str(row["_id"])] = str(row["text"])

    return doc_ids, doc_texts, all_q, qrels_by_split


def _encode(model, texts: List[str]) -> np.ndarray:
    return np.ascontiguousarray(
        model.encode(texts, batch_size=256, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True),
        dtype=np.float32,
    )


def _pack_int4(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = np.max(np.abs(X), axis=1).astype(np.float32) / 7.0
    scales = np.where(scales > 0.0, scales, np.float32(1.0))
    q = np.clip(np.rint(X / scales[:, None]), -7.0, 7.0).astype(np.int32) + 7
    packed = ((q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    X_hat = ((q.astype(np.float32) - 7.0) * scales[:, None]).astype(np.float32)
    r = np.linalg.norm(X.astype(np.float64) - X_hat.astype(np.float64), axis=1) + 1e-5
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), np.ascontiguousarray(r)


def _unpack_int4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = ((packed & 0x0F).astype(np.float32) - 7.0) * scales[:, None]
    out[:, 1::2] = (((packed >> 4) & 0x0F).astype(np.float32) - 7.0) * scales[:, None]
    return out


def _pack_int8(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = np.max(np.abs(X), axis=1).astype(np.float32) / 127.0
    scales = np.where(scales > 0.0, scales, np.float32(1.0))
    codes = np.clip(np.rint(X / scales[:, None]), -127.0, 127.0).astype(np.int8)
    X_hat = codes.astype(np.float32) * scales[:, None]
    r = np.linalg.norm(X.astype(np.float64) - X_hat.astype(np.float64), axis=1) + 1e-5
    return np.ascontiguousarray(codes), np.ascontiguousarray(scales), np.ascontiguousarray(r)


def _ndcg(ranked: List[str], rel: Dict[str, int], k: int) -> float:
    dcg = sum((2.0**rel[d] - 1.0) / math.log2(i + 2.0) for i, d in enumerate(ranked[:k]) if rel.get(d, 0) > 0)
    idcg = sum((2.0**r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(sorted(rel.values(), reverse=True)[:k]))
    return dcg / idcg if idcg > 0.0 else 0.0


def _recall(ranked: List[str], rel: Dict[str, int], k: int) -> float:
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / len(rel) if rel else 0.0


def _mrr(ranked: List[str], rel: Dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1.0)
    return 0.0


def _run_corpus(name: str, model) -> Dict[str, Any]:
    doc_ids, doc_texts, all_q, qrels_by_split = _load_beir_splits(name)
    D = _encode(model, doc_texts)
    N, d = D.shape
    D64 = D.astype(np.float64)
    elig_all = np.ones(N, dtype=bool)
    row_bytes = d * 4

    p4, s4, r4 = _pack_int4(D)
    p8, s8, r8 = _pack_int8(D)
    D4 = _unpack_int4(p4, s4)
    D8 = p8.astype(np.float32) * s8[:, None]

    # Disjoint train (calibration) vs test (evaluation)
    train_qids = [q for q in sorted(qrels_by_split["train"].keys()) if q in all_q]
    test_qids = [q for q in sorted(qrels_by_split["test"].keys()) if q in all_q]
    test_qrels = qrels_by_split["test"]
    Q_tr = _encode(model, [all_q[q] for q in train_qids])
    Q_te = _encode(model, [all_q[q] for q in test_qids])

    # Full FP64 oracle top-10 on held-out test split (row-wise dot product for tie consistency)
    ref_top10 = np.empty((len(test_qids), 10), dtype=np.int64)
    for qi in range(len(test_qids)):
        q64 = Q_te[qi].astype(np.float64)
        sc = D64 @ q64
        ref_top10[qi] = np.lexsort((np.arange(N), -sc))[:10]

    # #4 Seed floor sweep on held-out test queries (k=5 and k=10!)
    seed_results: Dict[str, Any] = {}
    all_cert_ok = True
    for prec, D_scan, radii in (("int8", D8, r8), ("int4", D4, r4)):
        for seed_k in (5, 8, 16, 32):
            if seed_k < 5:
                continue
            lat_ms = []
            cands_list = []
            exact5 = exact10 = 0
            naive_exact5 = 0
            rec10 = ndcg10 = mrr10 = ndcg5 = 0.0
            for qi in range(len(test_qids)):
                q32 = Q_te[qi]
                q64 = q32.astype(np.float64)
                approx = D_scan @ q32
                t0 = time.perf_counter()
                ids10, nc, _ = unified_bounded_eligible_topk_v150(
                    approx, radii, q64, lambda idx: D[idx], elig_all, k=10, seed_k=max(10, seed_k)
                )
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                cands_list.append(nc)
                if np.array_equal(ids10[:5], ref_top10[qi, :5]):
                    exact5 += 1
                if np.array_equal(ids10, ref_top10[qi]):
                    exact10 += 1
                # Fixed-size naive rerank control (no certified bound)
                ns = np.argpartition(-approx, seed_k - 1)[:seed_k]
                sn = D[ns].astype(np.float64) @ q64
                ord_n = np.lexsort((ns, -sn))[:5]
                if np.array_equal(ns[ord_n], ref_top10[qi, :5]):
                    naive_exact5 += 1
                ranked = [doc_ids[int(j)] for j in ids10]
                rel = test_qrels[test_qids[qi]]
                rec10 += _recall(ranked, rel, 10)
                ndcg10 += _ndcg(ranked, rel, 10)
                mrr10 += _mrr(ranked, rel, 10)
                ndcg5 += _ndcg(ranked, rel, 5)
            nt = len(test_qids)
            ok = (exact5 == nt and exact10 == nt)
            all_cert_ok = all_cert_ok and ok
            seed_results[f"{prec}_seed{seed_k}"] = {
                "precision": prec,
                "seed_k_requested": seed_k,
                "seed_k_effective_for_top10": max(10, seed_k),
                "exact_top5": exact5,
                "exact_top10": exact10,
                "total_test_queries": nt,
                "naive_fixed_seed_exact_top5": naive_exact5,
                "mean_cands": float(np.mean(cands_list)),
                "extra_cands_mean": float(np.mean(cands_list)) - max(10, seed_k),
                "est_backing_bytes_mean": float(np.mean(cands_list)) * row_bytes,
                "lat_ms_p50": float(np.percentile(lat_ms, 50)),
                "lat_ms_p95": float(np.percentile(lat_ms, 95)),
                "lat_ms_p99": float(np.percentile(lat_ms, 99)),
                "recall_at_10": rec10 / nt,
                "ndcg_at_10": ndcg10 / nt,
                "mrr_at_10": mrr10 / nt,
                "ndcg_at_5": ndcg5 / nt,
                "ok": ok,
            }

    # Also measure k=5 with seed_k=5 and seed_k=8 (true seed floor for top-5!)
    top5_floor: Dict[str, Any] = {}
    for prec, D_scan, radii in (("int8", D8, r8), ("int4", D4, r4)):
        for seed_k in (5, 8, 16, 32):
            cands_l = []
            lat_l = []
            exact5 = 0
            for qi in range(len(test_qids)):
                q32 = Q_te[qi]
                q64 = q32.astype(np.float64)
                approx = D_scan @ q32
                t0 = time.perf_counter()
                ids5, nc, _ = unified_bounded_eligible_topk_v150(
                    approx, radii, q64, lambda idx: D[idx], elig_all, k=5, seed_k=seed_k
                )
                lat_l.append((time.perf_counter() - t0) * 1000.0)
                cands_l.append(nc)
                if np.array_equal(ids5, ref_top10[qi, :5]):
                    exact5 += 1
            nt = len(test_qids)
            all_cert_ok = all_cert_ok and (exact5 == nt)
            top5_floor[f"{prec}_k5_seed{seed_k}"] = {
                "mean_cands": float(np.mean(cands_l)),
                "p95_cands": float(np.percentile(cands_l, 95)),
                "max_cands": int(np.max(cands_l)),
                "lat_ms_p50": float(np.percentile(lat_l, 50)),
                "lat_ms_p95": float(np.percentile(lat_l, 95)),
                "exact_top5": exact5,
                "total": nt,
                "ok": exact5 == nt,
            }

    # #5 Selector stability: disjoint train (probe) vs test (eval)
    tr_int4_cands = np.empty(len(train_qids), dtype=np.float64)
    for qi in range(len(train_qids)):
        q32 = Q_tr[qi]
        q64 = q32.astype(np.float64)
        _, nc, _ = unified_bounded_eligible_topk_v150(
            D4 @ q32, r4, q64, lambda idx: D[idx], elig_all, k=5, seed_k=16
        )
        tr_int4_cands[qi] = float(nc)

    te_lat_int4 = float(top5_floor["int4_k5_seed16"]["lat_ms_p50"])
    te_lat_int8 = float(top5_floor["int8_k5_seed16"]["lat_ms_p50"])
    best_fixed_lat = min(te_lat_int4, te_lat_int8)
    best_fixed_name = "int8" if te_lat_int8 <= te_lat_int4 else "int4"

    rng = np.random.default_rng(150500)
    stability: Dict[str, Any] = {}
    for m in (10, 50, 100):
        n_draws = 500
        chose_int8 = 0
        probe_cands = []
        regrets = []
        for _ in range(n_draws):
            idx = rng.choice(len(train_qids), size=m, replace=False)
            frac = float(np.mean(tr_int4_cands[idx])) / float(N)
            pick = "int4" if frac <= 0.02 else "int8"
            if pick == "int8":
                chose_int8 += 1
            probe_cands.append(float(np.sum(tr_int4_cands[idx])))
            pick_lat = te_lat_int8 if pick == "int8" else te_lat_int4
            regrets.append(pick_lat - best_fixed_lat)
        stability[f"probe_m{m}"] = {
            "draws": n_draws,
            "prob_select_int8": chose_int8 / n_draws,
            "mean_probe_candidates_total": float(np.mean(probe_cands)),
            "mean_test_p50_regret_ms": float(np.mean(regrets)),
            "faster_fixed_method": best_fixed_name,
            "te_int4_p50_ms": te_lat_int4,
            "te_int8_p50_ms": te_lat_int8,
        }

    print(
        f"  [{name}] docs={N} train={len(train_qids)} test={len(test_qids)} "
        f"| INT8 k5 seed5 cands={top5_floor['int8_k5_seed5']['mean_cands']:.1f} "
        f"seed16={top5_floor['int8_k5_seed16']['mean_cands']:.1f} "
        f"| nDCG@10={seed_results['int8_seed16']['ndcg_at_10']:.4f} "
        f"| P(INT8) m10={stability['probe_m10']['prob_select_int8']:.3f} "
        f"m50={stability['probe_m50']['prob_select_int8']:.3f} "
        f"m100={stability['probe_m100']['prob_select_int8']:.3f} ok={all_cert_ok}",
        flush=True,
    )
    return {
        "corpus": name,
        "docs": N,
        "dim": d,
        "train_queries": len(train_qids),
        "test_queries": len(test_qids),
        "top10_seed_sweep": seed_results,
        "top5_seed_floor": top5_floor,
        "selector_stability": stability,
        "all_cert_ok": all_cert_ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)

    sf = _run_corpus("scifact", model)
    nf = _run_corpus("nfcorpus", model)
    all_ok = bool(sf["all_cert_ok"] and nf["all_cert_ok"])
    res = {
        "protocol": "research_round150_part2_review_57a4077",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round150_worker.py"),
        "device": device,
        "corpora": {"scifact": sf, "nfcorpus": nf},
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
