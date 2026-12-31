#!/usr/bin/env python3
"""
research_round267_part4_batchC_numerical_math.py — Round 267 Part 4 (#21–#30)
referencing frozen `round241_worker.py` and `round267_worker.py`.

Executes Round 267 Batch C numerical mathematics on real `100k x 384` embeddings
(`real_100k_fiqa_tcov_minilm.npz`, RTX 5060 Ti):
  - #23–#25 Factorial precision experiment crossing `{single, batched}` x
        `{fixed_topk, expanded_tie}` at `C=20` on identical FP16 scores.
  - #26 Matrix-shape sensitivity: compares `q @ D.T` (`B=1`) vs `Q[0:B] @ D.T`
        (`B in {8, 32, 64}`) max FP32 score difference.
  - #27 Candidate permutation invariance: shuffles physical candidate rows
        while preserving global IDs; verifies `100%` identical reranked output.
  - #28 Independent precision oracle: compares CPU FP32, GPU FP32, and common
        FP64 rankings across `128` queries.
  - #29 Numerical reproducibility metadata: records BLAS/CUDA/PyTorch/TF32/threads.
  - #30 Error decomposition: set omissions vs order-only vs exact ties.

Writes runs_v3/research_round267_part4_batchC_numerical_math/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_part4_batchC_numerical_math"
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    rng = np.random.default_rng(26704)

    raw = np.load(NPZ_PATH)
    D32 = _norm_rows(raw["D"].astype(np.float32))
    n_q = 128
    Q32 = _norm_rows(raw["Q"][:n_q].astype(np.float32))
    D64 = D32.astype(np.float64)
    Q64 = Q32.astype(np.float64)

    Dg32 = torch.from_numpy(D32).to(device)
    Qg32 = torch.from_numpy(Q32).to(device)
    Dg16 = torch.from_numpy(D32.astype(np.float16)).to(device)
    Qg16 = torch.from_numpy(Q32.astype(np.float16)).to(device)

    # #28 Independent FP64 / CPU FP32 / GPU FP32 reference rankings
    ref_fp64 = np.empty((n_q, 10), dtype=np.int64)
    ref_cpu32 = np.empty((n_q, 10), dtype=np.int64)
    ref_gpu32 = np.empty((n_q, 10), dtype=np.int64)
    all_ids = np.arange(D32.shape[0], dtype=np.int64)

    with torch.no_grad():
        sc_gpu32_all = Qg32 @ Dg32.T
        sc_gpu32_np = sc_gpu32_all.cpu().numpy()
        sc_fp16_b = Qg16 @ Dg16.T

    for i in range(n_q):
        s64 = D64 @ Q64[i]
        s32 = D32 @ Q32[i]
        sg32 = sc_gpu32_np[i]
        ref_fp64[i] = np.lexsort((all_ids, -s64))[:10]
        ref_cpu32[i] = np.lexsort((all_ids, -s32))[:10]
        ref_gpu32[i] = np.lexsort((all_ids, -sg32))[:10]

    cpu32_vs_fp64 = int(np.sum(np.all(ref_cpu32 == ref_fp64, axis=1)))
    gpu32_vs_fp64 = int(np.sum(np.all(ref_gpu32 == ref_fp64, axis=1)))
    cpu32_vs_gpu32 = int(np.sum(np.all(ref_cpu32 == ref_gpu32, axis=1)))

    # #26 Matrix-shape sensitivity (B=1 vs B in {8, 32, 64})
    shape_sens: Dict[str, float] = {}
    with torch.no_grad():
        s_b1 = (Dg32 @ Qg32[0]).cpu().numpy()
        for bs in (8, 32, 64):
            s_bs = (Qg32[:bs] @ Dg32.T)[0].cpu().numpy()
            shape_sens[f"max_abs_diff_b1_vs_b{bs}"] = float(np.max(np.abs(s_b1 - s_bs)))

    # #23–#25 Factorial precision: {single, batched} x {fixed_20, expanded_20}
    factorial: Dict[str, Dict[str, Any]] = {}
    expanded_counts = []
    with torch.no_grad():
        for mode in ("single", "batched"):
            for sel in ("fixed_20", "expanded_20"):
                exact_64 = 0
                set_om = 0
                order_only = 0
                for i in range(n_q):
                    sc16 = (Dg16 @ Qg16[i]) if mode == "single" else sc_fp16_b[i]
                    if sel == "fixed_20":
                        cand = torch.topk(sc16, 20).indices.cpu().numpy()
                    else:
                        kth = torch.topk(sc16, 20).values[-1]
                        cand = (sc16 >= kth).nonzero(as_tuple=False).squeeze(1).cpu().numpy()
                        if mode == "single":
                            expanded_counts.append(int(cand.size))
                    s32 = D32[cand] @ Q32[i]
                    got = cand[np.lexsort((cand, -s32))[:10]]
                    if np.array_equal(got, ref_fp64[i]):
                        exact_64 += 1
                    elif set(got.tolist()) != set(ref_fp64[i].tolist()):
                        set_om += 1
                    else:
                        order_only += 1
                factorial[f"{mode}__{sel}"] = {
                    "exact_vs_fp64": f"{exact_64}/{n_q}",
                    "set_omissions": set_om,
                    "order_only": order_only,
                }

    # #27 Candidate permutation invariance
    perm_ok = 0
    with torch.no_grad():
        for i in range(n_q):
            cand = torch.topk(sc_fp16_b[i], 40).indices.cpu().numpy()
            orig_top = cand[np.lexsort((cand, -(D32[cand] @ Q32[i])))[:10]]
            shuf = cand[rng.permutation(len(cand))]
            shuf_top = shuf[np.lexsort((shuf, -(D32[shuf] @ Q32[i])))[:10]]
            if np.array_equal(orig_top, shuf_top):
                perm_ok += 1

    # #29 Numerical reproducibility metadata
    repro = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "numpy_version": np.__version__,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }

    out = {
        "round": "267_part4_batchC_numerical_math",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "precision_oracle_28": {
            "cpu_fp32_vs_fp64": f"{cpu32_vs_fp64}/{n_q}",
            "gpu_fp32_vs_fp64": f"{gpu32_vs_fp64}/{n_q}",
            "cpu_fp32_vs_gpu_fp32": f"{cpu32_vs_gpu32}/{n_q}",
        },
        "matrix_shape_sensitivity_26": shape_sens,
        "effective_expanded_c20_23": {
            "mean": round(float(np.mean(expanded_counts)), 2),
            "max": int(np.max(expanded_counts)),
            "min": int(np.min(expanded_counts)),
        },
        "factorial_precision_24_25_30": factorial,
        "candidate_permutation_invariance_27": f"{perm_ok}/{n_q}",
        "reproducibility_29": repro,
        "all_ok": perm_ok == n_q,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
