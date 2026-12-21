#!/usr/bin/env python3
"""
bench_cuda_throughput.py — Honest float64 throughput benchmark for the
in-repo sm_120 CUDA Cayley kernel vs PyTorch GPU LU and CPU LU fallback.

Measures end-to-end fused_cayley_solve_batched (factor + apply) across
(D, B) shapes, records correctness alongside timing, and measures factor-once
amortized apply throughput at D=12, B=16384.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from clutch.cuda_cayley_solve_d import (
    SOLVE_BATCHED_PATH,
    factor_cayley_a,
    fused_cayley_solve_batched,
    fused_cayley_solve_batched_torch_fallback,
    _load_lib,
)


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_omega(D: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((D, D))
    return 0.5 * (M - M.T)


def _bench_cuda(fn, warmup: int = 10, iters: int = 50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p25_ms": float(np.percentile(arr, 25)),
        "p75_ms": float(np.percentile(arr, 75)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "iters": iters,
    }


def _bench_cpu(fn, warmup: int = 3, iters: int = 15):
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p25_ms": float(np.percentile(arr, 25)),
        "p75_ms": float(np.percentile(arr, 75)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "iters": iters,
    }


def main() -> None:
    assert SOLVE_BATCHED_PATH == "cuda", f"Expected cuda path, got {SOLVE_BATCHED_PATH}"
    out_dir = Path("runs_v3/bench_throughput")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    dt = 0.01
    shapes = [
        (8, 64),
        (8, 1024),
        (12, 1),
        (12, 64),
        (12, 1024),
        (12, 16384),
        (24, 64),
        (24, 1024),
        (24, 16384),
    ]

    props = torch.cuda.get_device_properties(0)
    rows = []
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}) | path={SOLVE_BATCHED_PATH}")
    print(f"torch={torch.__version__} | numpy={np.__version__} | python={platform.python_version()}")
    print(f"{'D':>3} {'B':>6} | {'cuda_ms':>9} {'tgpu_ms':>9} {'tcpu_ms':>9} | {'cuda_rows/s':>12} | {'vs_tgpu':>7} {'vs_tcpu':>7} | {'max_diff':>9}")

    for D, B in shapes:
        omega_np = _make_omega(D, rng)
        z_np = rng.standard_normal((B, D))

        z_cpu = torch.tensor(z_np, dtype=torch.float64, device="cpu")
        om_cpu = torch.tensor(omega_np, dtype=torch.float64, device="cpu")
        z_gpu = z_cpu.cuda().contiguous()
        om_gpu = om_cpu.cuda().contiguous()

        # Correctness check against CPU float64 fallback
        ref_out = fused_cayley_solve_batched_torch_fallback(z_cpu, om_cpu, dt)
        cuda_out = fused_cayley_solve_batched(z_gpu, om_gpu, dt)
        tgpu_out = fused_cayley_solve_batched_torch_fallback(z_gpu, om_gpu, dt)
        max_diff_cuda = float((cuda_out.cpu() - ref_out).abs().max().item())
        max_diff_tgpu = float((tgpu_out.cpu() - ref_out).abs().max().item())
        assert max_diff_cuda < 1e-12, f"CUDA parity failed for D={D}, B={B}: {max_diff_cuda}"

        iters_gpu = 50 if B <= 1024 else 30
        iters_cpu = 15 if B <= 1024 else 5

        t_cuda = _bench_cuda(lambda: fused_cayley_solve_batched(z_gpu, om_gpu, dt), warmup=10, iters=iters_gpu)
        t_tgpu = _bench_cuda(lambda: fused_cayley_solve_batched_torch_fallback(z_gpu, om_gpu, dt), warmup=10, iters=iters_gpu)
        t_tcpu = _bench_cpu(lambda: fused_cayley_solve_batched_torch_fallback(z_cpu, om_cpu, dt), warmup=3, iters=iters_cpu)

        cuda_rps = B / (t_cuda["median_ms"] * 1e-3)
        tgpu_rps = B / (t_tgpu["median_ms"] * 1e-3)
        tcpu_rps = B / (t_tcpu["median_ms"] * 1e-3)
        vs_tgpu = t_tgpu["median_ms"] / t_cuda["median_ms"]
        vs_tcpu = t_tcpu["median_ms"] / t_cuda["median_ms"]

        print(
            f"{D:>3} {B:>6} | {t_cuda['median_ms']:>9.4f} {t_tgpu['median_ms']:>9.4f} {t_tcpu['median_ms']:>9.4f} | "
            f"{cuda_rps:>12.2e} | {vs_tgpu:>6.2f}x {vs_tcpu:>6.2f}x | {max_diff_cuda:>9.2e}"
        )
        rows.append({
            "D": D,
            "B": B,
            "cuda": t_cuda,
            "torch_gpu_lu": t_tgpu,
            "torch_cpu_lu": t_tcpu,
            "cuda_rows_per_s": cuda_rps,
            "torch_gpu_rows_per_s": tgpu_rps,
            "torch_cpu_rows_per_s": tcpu_rps,
            "speedup_cuda_vs_torch_gpu": vs_tgpu,
            "speedup_cuda_vs_torch_cpu": vs_tcpu,
            "max_abs_diff_cuda_vs_cpu": max_diff_cuda,
            "max_abs_diff_torch_gpu_vs_cpu": max_diff_tgpu,
        })

    # Factor-once, apply-only amortized benchmark at D=12, B=16384
    D_am, B_am = 12, 16384
    om_am = torch.tensor(_make_omega(D_am, rng), dtype=torch.float64, device="cuda").contiguous()
    z_am = torch.tensor(rng.standard_normal((B_am, D_am)), dtype=torch.float64, device="cuda").contiguous()
    LU, piv, Bm = factor_cayley_a(om_am, dt)
    out_am = torch.empty_like(z_am)
    lib = _load_lib()
    stream = torch.cuda.current_stream(z_am.device).cuda_stream

    def _apply_only():
        rc = lib.fused_cayley_solve_d_apply(
            z_am.data_ptr(), Bm.data_ptr(), LU.data_ptr(), piv.data_ptr(),
            B_am, D_am, out_am.data_ptr(), stream,
        )
        if rc != 0:
            raise RuntimeError(f"apply failed: {rc}")

    _apply_only()
    ref_am = fused_cayley_solve_batched_torch_fallback(z_am.cpu(), om_am.cpu(), dt)
    max_diff_am = float((out_am.cpu() - ref_am).abs().max().item())
    assert max_diff_am < 1e-12, f"Amortized apply parity failed: {max_diff_am}"

    t_apply = _bench_cuda(_apply_only, warmup=10, iters=50)
    apply_rps = B_am / (t_apply["median_ms"] * 1e-3)
    print(f"\nAmortized apply-only (D={D_am}, B={B_am}): {t_apply['median_ms']:.4f} ms ({apply_rps:.2e} rows/s)")

    results = {
        "benchmark": "cuda_float64_throughput",
        "environment": {
            "gpu_name": props.name,
            "compute_cap": f"sm_{props.major}{props.minor}",
            "solve_batched_path": SOLVE_BATCHED_PATH,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "dt": dt,
        "warmup_gpu": 10,
        "warmup_cpu": 3,
        "rows": rows,
        "amortized_apply_d12_b16384": {
            "D": D_am,
            "B": B_am,
            "timing": t_apply,
            "rows_per_s": apply_rps,
        },
        "script_sha256": _sha256(Path(__file__)),
        "provenance_sha256": _sha256(Path("clutch/PROVENANCE.json")),
        "commit": _git_head(),
    }

    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n")
    res_sha = _sha256(res_path)
    (out_dir / "MANIFEST.sha256").write_text(f"{res_sha}  results.json\n")
    print(f"results.json sha256: {res_sha}")


if __name__ == "__main__":
    main()
