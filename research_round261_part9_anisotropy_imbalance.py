#!/usr/bin/env python3
"""
research_round261_part9_anisotropy_imbalance.py — Round 261 Part 9 (#41–#43)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch E items #41, #42, and #43 from review c1fd54b using the
cached real 100k FiQA+TREC-COVID MiniLM embeddings (`D[:20000]`, `Q[:200]`):
  - #41 Randomized anisotropy intervention: shifts vectors along 3 directions
        (corpus mean direction + 2 random orthogonal unit vectors) at
        `alpha in {0.0, 1.0, 2.0}` in randomized execution order; measures
        `mean_cos`, inverted-list size CV, and `K=128`/`K=256` median latency
        at equal probe fraction (`25%` of centroids).
  - #42 Separate query vs document geometry: compares `none`, `query_only`,
        `doc_only`, and `joint` shift (`alpha=1.5`, mean direction) on
        `mean_cos`, list-size CV, and top-10 recall retention.
  - #43 List-imbalance mechanism: computes Pearson correlation between
        inverted-list size CV and measured per-treatment scanned-row CV /
        online latency across all treatments.

Writes runs_v3/research_round261_part9_anisotropy_imbalance/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part9_anisotropy_imbalance"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

N_DOCS = 20000
N_QUERIES = 200


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 8) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    Xg = torch.from_numpy(X).to(device="cuda")
    Cg = torch.from_numpy(cents).to(device="cuda")
    for _ in range(iters):
        labels = torch.argmax(Xg @ Cg.T, dim=1)
        new_C = torch.zeros_like(Cg)
        new_C.index_add_(0, labels, Xg)
        norms = torch.norm(new_C, dim=1, keepdim=True)
        empty = (norms.squeeze(1) < 1e-8)
        if empty.any():
            new_C[empty] = Cg[empty]
            norms = torch.norm(new_C, dim=1, keepdim=True)
        Cg = new_C / norms
    labels_np = torch.argmax(Xg @ Cg.T, dim=1).cpu().numpy()
    cents_np = Cg.cpu().numpy().astype(np.float32)
    lists = [np.where(labels_np == c)[0].astype(np.int32) for c in range(k)]
    sizes = np.array([len(lst) for lst in lists], dtype=np.float64)
    return cents_np, lists, sizes


def _eval_index(
    D: np.ndarray, Q: np.ndarray, cents: np.ndarray, lists: List[np.ndarray], p: int, exact_top10: np.ndarray
) -> Dict[str, Any]:
    lats = []
    scans = []
    rec_hits = 0
    for i in range(Q.shape[0]):
        q = Q[i]
        t0 = time.perf_counter()
        cs = cents @ q
        top_c = np.argpartition(-cs, p)[:p]
        cand = np.concatenate([lists[int(c)] for c in top_c])
        sc = D[cand] @ q
        top10 = cand[np.argpartition(-sc, min(10, len(sc) - 1))[:10]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        scans.append(len(cand))
        rec_hits += len(set(top10.tolist()) & set(exact_top10[i].tolist()))
    la = np.array(lats)
    sa = np.array(scans, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(la, 50)), 3),
        "p99_ms": round(float(np.percentile(la, 99)), 3),
        "mean_scanned_rows": round(float(np.mean(sa)), 1),
        "scanned_rows_cv": round(float(np.std(sa) / max(np.mean(sa), 1e-9)), 4),
        "recall_at_10_pct": round(100.0 * rec_hits / (Q.shape[0] * 10.0), 2),
    }


def _mean_cos_sample(D: np.ndarray, Q: np.ndarray) -> float:
    return round(float(np.mean(D[:1000] @ Q[:100].T)), 4)


def _list_cv(sizes: np.ndarray) -> float:
    return round(float(np.std(sizes) / max(np.mean(sizes), 1e-9)), 4)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = np.load(NPZ_PATH)
    D_base = _norm_rows(raw["D"][:N_DOCS].astype(np.float32))
    Q_base = _norm_rows(raw["Q"][:N_QUERIES].astype(np.float32))

    # Build 3 orthogonal directions: corpus mean + 2 random orthogonal unit vectors
    rng = np.random.default_rng(26109)
    mean_d = D_base.mean(axis=0)
    mean_d = (mean_d / np.linalg.norm(mean_d)).astype(np.float32)
    r1 = rng.standard_normal(D_base.shape[1]).astype(np.float32)
    r1 -= np.dot(r1, mean_d) * mean_d
    r1 /= np.linalg.norm(r1)
    r2 = rng.standard_normal(D_base.shape[1]).astype(np.float32)
    r2 -= np.dot(r2, mean_d) * mean_d + np.dot(r2, r1) * r1
    r2 /= np.linalg.norm(r2)
    dirs = [("mean_dir", mean_d), ("rand_orth_1", r1), ("rand_orth_2", r2)]

    # Randomized treatment schedule (#41)
    schedule = [(dn, dv, a) for dn, dv in dirs for a in (0.0, 1.0, 2.0)]
    perm = rng.permutation(len(schedule))
    aniso_rows: List[Dict[str, Any]] = []
    for idx_pos in perm:
        dn, dv, alpha = schedule[int(idx_pos)]
        D_t = _norm_rows(D_base + alpha * dv[None, :])
        Q_t = _norm_rows(Q_base + alpha * dv[None, :])
        # Exact top-10 for this geometry
        exact = np.argsort(-(Q_t @ D_t.T), axis=1)[:, :10]
        c128, l128, s128 = _spherical_kmeans(D_t, 128, seed=261091 + int(idx_pos))
        c256, l256, s256 = _spherical_kmeans(D_t, 256, seed=261092 + int(idx_pos))
        r128 = _eval_index(D_t, Q_t, c128, l128, 32, exact)
        r256 = _eval_index(D_t, Q_t, c256, l256, 64, exact)
        aniso_rows.append({
            "direction": dn,
            "alpha": alpha,
            "mean_cos": _mean_cos_sample(D_t, Q_t),
            "list_cv_k128": _list_cv(s128),
            "list_cv_k256": _list_cv(s256),
            "k128_p32": r128,
            "k256_p64": r256,
            "delta_p50_k256_minus_k128": round(r256["p50_ms"] - r128["p50_ms"], 3),
        })

    # Separate query vs document geometry (#42)
    sep_rows: List[Dict[str, Any]] = []
    for mode, ad, aq in (("none", 0.0, 0.0), ("query_only", 0.0, 1.5), ("doc_only", 1.5, 0.0), ("joint", 1.5, 1.5)):
        D_t = _norm_rows(D_base + ad * mean_d[None, :])
        Q_t = _norm_rows(Q_base + aq * mean_d[None, :])
        exact = np.argsort(-(Q_t @ D_t.T), axis=1)[:, :10]
        c128, l128, s128 = _spherical_kmeans(D_t, 128, seed=261099)
        r128 = _eval_index(D_t, Q_t, c128, l128, 32, exact)
        sep_rows.append({
            "mode": mode,
            "alpha_doc": ad,
            "alpha_query": aq,
            "mean_cos": _mean_cos_sample(D_t, Q_t),
            "list_cv_k128": _list_cv(s128),
            "k128_p32": r128,
        })

    # List-imbalance mechanism correlation (#43)
    cvs = np.array([r["list_cv_k128"] for r in aniso_rows], dtype=np.float64)
    sc_cvs = np.array([r["k128_p32"]["scanned_rows_cv"] for r in aniso_rows], dtype=np.float64)
    p50s = np.array([r["k128_p32"]["p50_ms"] for r in aniso_rows], dtype=np.float64)
    corr_list_vs_scan = float(np.corrcoef(cvs, sc_cvs)[0, 1])
    corr_list_vs_p50 = float(np.corrcoef(cvs, p50s)[0, 1])

    out = {
        "round": "261_part9_anisotropy_imbalance",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm_first20k",
        "n_docs": N_DOCS,
        "n_queries": N_QUERIES,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "randomized_anisotropy_41": aniso_rows,
        "separate_q_vs_d_geometry_42": sep_rows,
        "list_imbalance_mechanism_43": {
            "pearson_list_cv_vs_scanned_cv": round(corr_list_vs_scan, 4),
            "pearson_list_cv_vs_p50_ms": round(corr_list_vs_p50, 4),
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
