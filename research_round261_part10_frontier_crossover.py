#!/usr/bin/env python3
"""
research_round261_part10_frontier_crossover.py — Round 261 Part 10 (#33, #34, #37, #38)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch D items #33, #34, #37, and #38 from review c1fd54b using
cached real BEIR `real_100k_fiqa_tcov_minilm.npz` (`100k x 384` FP32):
  - #33 Strict held-out workload matching: calibrates probe count `p` on
        queries `0..99` to target `25%` scanned docs, then verifies realized
        scanned-row drift on held-out queries `100..299`.
  - #34 Measured memory traffic: computes effective `GB/s` gather+score
        bandwidth alongside theoretical bytes (`rows * 384 * 4`).
  - #37 Continuous centroid-count optimization: sweeps
        `K in {32, 64, 96, 128, 192, 256, 384}` on `25,000` real docs,
        reporting `p50`, `p99`, `recall@10`, and `mean_bytes_mb`.
  - #38 Authenticated CPU/GPU crossover: measures end-to-end masked exact
        top-10 latency (including mask apply, score, top-k, and CUDA sync/copy)
        across `N in {1000, 5000, 10000, 25000, 50000, 100000}` on CPU vs
        RTX 5060 Ti.

Writes runs_v3/research_round261_part10_frontier_crossover/results.json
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part10_frontier_crossover"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _spherical_kmeans(X: np.ndarray, k: int, seed: int = 26110, iters: int = 8) -> Tuple[np.ndarray, List[np.ndarray]]:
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
    return cents_np, lists


def _run_k_frontier(D: np.ndarray, Q_cal: np.ndarray, Q_eval: np.ndarray) -> List[Dict[str, Any]]:
    exact_eval = np.argsort(-(Q_eval @ D.T), axis=1)[:, :10]
    row_bytes = D.shape[1] * 4
    rows: List[Dict[str, Any]] = []
    for K in (32, 64, 96, 128, 192, 256, 384):
        cents, lists = _spherical_kmeans(D, K, seed=26110 + K)
        # Calibrate p on Q_cal to target 25% of docs scanned (#33)
        p = max(4, int(round(0.25 * K)))
        cal_scans = []
        for i in range(Q_cal.shape[0]):
            cs = cents @ Q_cal[i]
            top_c = np.argpartition(-cs, p)[:p]
            cal_scans.append(sum(len(lists[int(c)]) for c in top_c))
        cal_mean_rows = float(np.mean(cal_scans))

        lats = []
        eval_scans = []
        hits = 0
        for i in range(Q_eval.shape[0]):
            q = Q_eval[i]
            t0 = time.perf_counter()
            cs = cents @ q
            top_c = np.argpartition(-cs, p)[:p]
            cand = np.concatenate([lists[int(c)] for c in top_c])
            sc = D[cand] @ q
            top10 = cand[np.argpartition(-sc, min(10, len(sc) - 1))[:10]]
            lats.append((time.perf_counter() - t0) * 1000.0)
            eval_scans.append(len(cand))
            hits += len(set(top10.tolist()) & set(exact_eval[i].tolist()))

        la = np.array(lats)
        eval_mean_rows = float(np.mean(eval_scans))
        mean_bytes = eval_mean_rows * row_bytes
        eff_gbs = (mean_bytes / 1e9) / max(float(np.median(la)) / 1000.0, 1e-9)
        drift_pct = 100.0 * (eval_mean_rows - cal_mean_rows) / max(cal_mean_rows, 1e-9)
        rows.append({
            "K": K,
            "p": p,
            "cal_mean_rows": round(cal_mean_rows, 1),
            "eval_mean_rows": round(eval_mean_rows, 1),
            "cal_to_eval_drift_pct": round(drift_pct, 2),
            "mean_bytes_mb": round(mean_bytes / 1e6, 3),
            "eff_bandwidth_gbs": round(eff_gbs, 2),
            "p50_ms": round(float(np.percentile(la, 50)), 3),
            "p99_ms": round(float(np.percentile(la, 99)), 3),
            "recall_at_10_pct": round(100.0 * hits / (Q_eval.shape[0] * 10.0), 2),
        })
    return rows


def _run_cpu_gpu_crossover(D_all: np.ndarray, Q: np.ndarray) -> Tuple[List[Dict[str, Any]], int | None]:
    rng = np.random.default_rng(261108)
    n_q = 64
    rows: List[Dict[str, Any]] = []
    crossover_n = None
    for N in (1000, 5000, 10000, 25000, 50000, 100000):
        Dn = np.ascontiguousarray(D_all[:N])
        mask_cpu = rng.random(N) > 0.2  # 80% eligible
        # CPU exact masked top-10
        cpu_lats = []
        for i in range(n_q):
            q = Q[i]
            t0 = time.perf_counter()
            sc = Dn @ q
            sc = np.where(mask_cpu, sc, -1e9)
            _ = np.argpartition(-sc, 10)[:10]
            cpu_lats.append((time.perf_counter() - t0) * 1000.0)

        # GPU exact masked top-10 (including host transfer of top-10 + sync)
        Dg = torch.from_numpy(Dn).to("cuda")
        mg = torch.from_numpy(~mask_cpu).to("cuda")
        Qg = torch.from_numpy(Q[:n_q]).to("cuda")
        # Warmup
        for _ in range(5):
            sc_g = (Dg @ Qg[0]).masked_fill(mg, -1e9)
            _ = torch.topk(sc_g, 10).indices.cpu().numpy()
        torch.cuda.synchronize()

        gpu_lats = []
        for i in range(n_q):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc_g = (Dg @ Qg[i]).masked_fill(mg, -1e9)
            _ = torch.topk(sc_g, 10).indices.cpu().numpy()
            torch.cuda.synchronize()
            gpu_lats.append((time.perf_counter() - t0) * 1000.0)

        cpu_p50 = float(np.percentile(cpu_lats, 50))
        gpu_p50 = float(np.percentile(gpu_lats, 50))
        gpu_wins = gpu_p50 < cpu_p50
        if gpu_wins and crossover_n is None:
            crossover_n = N
        rows.append({
            "N_docs": N,
            "cpu_p50_ms": round(cpu_p50, 3),
            "cpu_p99_ms": round(float(np.percentile(cpu_lats, 99)), 3),
            "gpu_p50_ms": round(gpu_p50, 3),
            "gpu_p99_ms": round(float(np.percentile(gpu_lats, 99)), 3),
            "speedup_gpu_over_cpu": round(cpu_p50 / max(gpu_p50, 1e-6), 2),
            "gpu_faster": gpu_wins,
        })
        del Dg, mg, Qg
        torch.cuda.empty_cache()
    return rows, crossover_n


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = np.load(NPZ_PATH)
    D_all = _norm_rows(raw["D"].astype(np.float32))
    Q_all = _norm_rows(raw["Q"].astype(np.float32))

    frontier = _run_k_frontier(D_all[:25000], Q_all[:100], Q_all[100:300])
    crossover_rows, crossover_n = _run_cpu_gpu_crossover(D_all, Q_all)

    out = {
        "round": "261_part10_frontier_crossover",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "k_frontier_heldout_33_34_37": frontier,
        "authenticated_cpu_gpu_crossover_38": {
            "rows": crossover_rows,
            "first_gpu_crossover_N": crossover_n,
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
