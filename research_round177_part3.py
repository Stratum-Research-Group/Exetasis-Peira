#!/usr/bin/env python3
"""
research_round177_part3.py — Round 177 #7 (full same-process memory accounting
from before imports through numpy import, gcc compilation, mmap, AVX-512F +
compact FP32 scoring, and reference checks, recording `ru_maxrss`,
`ru_maxrss_children`, `VmRSS`, `VmHWM`, and cgroup v2 counters together!).

Run inside:
  systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0 \
    env OPENBLAS_NUM_THREADS=2 python research_round177_part3.py

Writes runs_v3/research_round177_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round177_part3"
SLICE_DIR = Path(os.path.expanduser("~/.cache/exetasis_beir/r174_slices"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _snap(stage: str) -> Dict[str, Any]:
    rs = resource.getrusage(resource.RUSAGE_SELF)
    rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    st: Dict[str, Any] = {
        "stage": stage,
        "ru_maxrss_self_mb": round(rs.ru_maxrss / 1024.0, 2),
        "ru_maxrss_children_mb": round(rc.ru_maxrss / 1024.0, 2),
        "majflt_self": int(rs.ru_majflt),
    }
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            k, v = line.split(":", 1)
            st[k] = v.strip()
    cg_line = Path("/proc/self/cgroup").read_text().strip()
    rel = cg_line.split("::", 1)[-1].lstrip("/") if "::" in cg_line else ""
    cg_dir = Path("/sys/fs/cgroup") / rel
    for name in ("memory.max", "memory.swap.max", "memory.current", "memory.peak"):
        p = cg_dir / name
        if p.exists():
            try:
                st[f"cg_{name}"] = p.read_text().strip()
            except Exception:
                pass
    stat_p = cg_dir / "memory.stat"
    if stat_p.exists():
        try:
            for line in stat_p.read_text().splitlines():
                k, v = line.split()
                if k in ("anon", "file", "kernel"):
                    st[f"cg_stat_{k}_bytes"] = int(v)
        except Exception:
            pass
    return st


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stages: List[Dict[str, Any]] = []

    stages.append(_snap("before_imports"))
    import numpy as np
    from research_round152 import _C_AVX512_SOURCE
    from round176_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171
    stages.append(_snap("after_numpy_and_worker_imports"))

    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "fused_int8.c"
        so_path = Path(td) / "libfused_int8.so"
        c_path.write_text(_C_AVX512_SOURCE)
        subprocess.check_call(
            ["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
        )
        lib = ctypes.CDLL(str(so_path))
        lib.fused_int8_dot_f64_masked_avx512.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ]
        lib.fused_int8_dot_f64_masked_avx512.restype = None
        stages.append(_snap("after_gcc_compile"))

        N, d = 50000, 384
        X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
        Q = np.memmap(SLICE_DIR / "Q_32_f32.bin", dtype=np.float32, mode="r", shape=(32, d))
        Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
        scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
        radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
        out_f64 = np.empty(N, dtype=np.float64)
        stages.append(_snap("after_mmap"))

        rng = np.random.default_rng(177700)
        elig = (rng.random(N) < 0.10).astype(np.uint8)
        elig_bool = elig.astype(bool)
        elig_ids = np.flatnonzero(elig_bool)
        qv = np.ascontiguousarray(Q[0], dtype=np.float32)

        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
        got_fp = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10)
        lib.fused_int8_dot_f64_masked_avx512(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
        got_av = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
        stages.append(_snap("after_scoring"))

        sc_ref = (X[elig_ids] @ qv).astype(np.float64)
        ref = elig_ids[np.lexsort((elig_ids, -sc_ref))[:10]]
        parity_ok = bool(np.array_equal(got_fp, ref) and np.array_equal(got_av, ref))
        stages.append(_snap("after_ref_check"))

    payload = {
        "round": "177_part3",
        "commit": _git_head(),
        "review_commit": "3a1e843",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "parity_ok": parity_ok,
        "stages": stages,
        "all_ok": parity_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for s in stages:
        print(f"  {s['stage']:32s} ru_self={s['ru_maxrss_self_mb']:6.2f}MB ru_child={s['ru_maxrss_children_mb']:6.2f}MB VmHWM={s.get('VmHWM','?'):>10s} cg_peak={s.get('cg_memory.peak','?')}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} parity_ok={parity_ok}")
    return 0 if parity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
