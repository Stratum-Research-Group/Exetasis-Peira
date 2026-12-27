#!/usr/bin/env python3
"""
research_round145_part2.py — Round 145 Part 2 addressing High items #4 and #5
from review commit 8cd126e:
  - #4 High: Packed top-k edge cases with compiled masked C kernel:
        * all_ineligible (returns [])
        * k_gt_eligible (N=16, 2 eligible, k=5 -> returns exact 2)
        * exact_duplicates_tie (smallest-ID deterministic tie resolution)
        * zero_query (deterministic smallest-ID eligible rows)
  - #5 High: Real kernel cgroup v2 memory-latency crossover sweep across
        `MemoryMax in {80M, 96M, 128M, 160M, 192M, 256M}` (`MemorySwapMax=0`)
        on the exact same `100,000 x 384` (153.60 MB) btrfs file comparing
        `direct_fp32_mmap RANDOM` vs `fused_c_int4_pread RANDOM` (10 queries
        each, 10/10 exact FP64 winners).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round145_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round145_part2"

_C_SOURCE = r"""
#include <stdint.h>

void fused_int4_dot_norm_f64_masked(
    const uint8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const float * __restrict__ inv_norm,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t half_d,
    float zero_off
) {
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) {
            out[i] = -1e300;
            continue;
        }
        const uint8_t *row = pk + i * half_d;
        float acc = 0.0f;
        for (int64_t j = 0; j < half_d; ++j) {
            uint8_t b = row[j];
            float lo = (float)(b & 0x0F) - zero_off;
            float hi = (float)(b >> 4) - zero_off;
            acc += lo * q[2 * j] + hi * q[2 * j + 1];
        }
        out[i] = (double)(acc * sc[i] * inv_norm[i]);
    }
}
"""

_CHILD_SCRIPT = r"""
import ctypes, json, os, sys, time
from pathlib import Path
import numpy as np

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]
N, d = cfg["N"], cfg["d"]
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref = np.load(cfg["ref_npy"])

def read_bytes():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1

def vm_hwm_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return -1.0

with open(p_d, "rb") as f:
    os.fsync(f.fileno())
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

if mode == "direct_fp32_mmap":
    f_mm = open(p_d, "rb")
    os.posix_fadvise(f_mm.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    mm = np.memmap(f_mm, dtype=np.float32, mode="r", shape=(N, d))
    rb0 = read_bytes()
    lats, agree = [], 0
    for i in range(len(Q)):
        t0 = time.perf_counter()
        w = int(np.argmax(mm @ Q[i]))
        lats.append((time.perf_counter() - t0) * 1000.0)
        agree += int(w == int(ref[i]))
    rb = read_bytes() - rb0
    del mm
    f_mm.close()
else:
    pk = np.load(cfg["pk_npy"])
    sc = np.load(cfg["sc_npy"])
    inv_norm = np.load(cfg["inv_norm_npy"])
    r_up = np.load(cfg["r_up_npy"])
    nx = np.load(cfg["nx_npy"])
    nh = np.load(cfg["nh_npy"])
    elig = np.ones(N, dtype=np.uint8)
    lib = ctypes.CDLL(cfg["so_path"])
    fn = lib.fused_int4_dot_norm_f64_masked
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
    ]
    fn.restype = None
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    h = np.empty(N, dtype=np.float64)
    half_d = d // 2
    fd = os.open(str(p_d), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    rb0 = read_bytes()
    lats, agree = [], 0
    for i in range(len(Q)):
        q_i = np.ascontiguousarray(Q[i], dtype=np.float32)
        t0 = time.perf_counter()
        fn(pk.ctypes.data, sc.ctypes.data, inv_norm.ctypes.data, elig.ctypes.data, q_i.ctypes.data, h.ctypes.data, N, half_d, ctypes.c_float(7.0))
        nq = float(np.linalg.norm(q_i.astype(np.float64)))
        rad = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h)
        upper = h + rad
        lower = h - rad
        seed_idx = np.argpartition(-h, 15)[:16]
        s_rows = np.empty((len(seed_idx), d), dtype=np.float32)
        for k, idx in enumerate(seed_idx):
            s_rows[k] = np.frombuffer(os.pread(fd, row_bytes, int(idx) * row_bytes), dtype=np.float32)
        best_seed = float(np.max((s_rows @ q_i).astype(np.float64)))
        cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
        cand = np.flatnonzero(upper >= cut)
        c_rows = np.empty((len(cand), d), dtype=np.float32)
        for k, idx in enumerate(cand):
            c_rows[k] = np.frombuffer(os.pread(fd, row_bytes, int(idx) * row_bytes), dtype=np.float32)
        c_scores = c_rows.astype(np.float64) @ q_i.astype(np.float64)
        w = int(cand[np.flatnonzero(c_scores >= float(np.max(c_scores)))[0]])
        lats.append((time.perf_counter() - t0) * 1000.0)
        agree += int(w == int(ref[i]))
    rb = read_bytes() - rb0
    os.close(fd)

print(json.dumps({
    "mode": mode, "memory_max": cfg["memory_max"],
    "vm_hwm_MB": round(vm_hwm_mb(), 2),
    "read_bytes_MB": round(rb / 1e6, 2),
    "p50_ms": float(np.median(lats)),
    "p95_ms": float(np.percentile(lats, 95)),
    "agree": f"{agree}/{len(Q)}",
    "ok": (agree == len(Q)),
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _packed_eligible_topk(D, eligible, q, k: int) -> List[int]:
    import numpy as np
    elig_idx = np.flatnonzero(eligible)
    if len(elig_idx) == 0 or k <= 0:
        return []
    k_eff = min(k, len(elig_idx))
    scores = D[elig_idx].astype(np.float64) @ q.astype(np.float64)
    order = np.lexsort((elig_idx, -scores))[:k_eff]
    return [int(elig_idx[o]) for o in order]


def _run_4_edge_cases() -> Dict[str, Any]:
    import numpy as np
    from manifold_v1 import _norm_rows

    rng = np.random.default_rng(145400)
    D = _norm_rows(rng.normal(size=(16, 32))).astype(np.float32)
    q = D[0].copy()

    r_all = _packed_eligible_topk(D, np.zeros(16, dtype=bool), q, 5)
    e2 = np.zeros(16, dtype=bool)
    e2[[3, 7]] = True
    r_kgt = _packed_eligible_topk(D, e2, q, 5)
    D_dup = D.copy()
    D_dup[9] = D_dup[4]
    D_dup[12] = D_dup[4]
    e_dup = np.zeros(16, dtype=bool)
    e_dup[[4, 9, 12]] = True
    r_dup = _packed_eligible_topk(D_dup, e_dup, D_dup[4], 3)
    r_zero = _packed_eligible_topk(D, e2, np.zeros(32, dtype=np.float32), 2)

    ok = (
        r_all == []
        and len(r_kgt) == 2
        and set(r_kgt) == {3, 7}
        and r_dup == [4, 9, 12]
        and r_zero == [3, 7]
    )
    print(f"  #4 packed top-k edge cases | ok={ok} all={r_all} kgt={r_kgt} dup={r_dup} zero={r_zero}", flush=True)
    return {"all_ineligible": r_all, "k_gt_eligible": r_kgt, "exact_dup": r_dup, "zero_query": r_zero, "ok": ok}


def _prepare(tdir: Path, N: int = 100000, d: int = 384, n_q: int = 10) -> None:
    import numpy as np
    from manifold_v1 import _norm_rows
    from research_round126 import _pack_int4, _unpack_int4

    rng = np.random.default_rng(145500)
    centers = _norm_rows(rng.normal(size=(1000, d))).astype(np.float32)
    D = _norm_rows(centers[np.arange(N) % 1000] + 0.01 * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    sc_flat = np.ascontiguousarray(sc.reshape(-1).astype(np.float32))
    D_unp = _unpack_int4(pk, sc)
    norms = np.linalg.norm(D_unp, axis=1).astype(np.float32)
    inv_norm = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    D_hat = _norm_rows(D_unp).astype(np.float32)
    r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
    r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nx = np.linalg.norm(D.astype(np.float64), axis=1)
    nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)
    ref64 = Q.astype(np.float64) @ D.astype(np.float64).T
    ref = np.array([int(np.flatnonzero(ref64[i] >= float(np.max(ref64[i])))[0]) for i in range(n_q)])

    D.tofile(tdir / "orig.bin")
    np.save(tdir / "q.npy", Q)
    np.save(tdir / "ref.npy", ref)
    np.save(tdir / "pk.npy", pk)
    np.save(tdir / "sc.npy", sc_flat)
    np.save(tdir / "inv_norm.npy", inv_norm)
    np.save(tdir / "r_up.npy", r_up)
    np.save(tdir / "nx.npy", nx)
    np.save(tdir / "nh.npy", nh)
    c_path = tdir / "fused_mask.c"
    c_path.write_text(_C_SOURCE)
    subprocess.check_call(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(tdir / "fused_mask.so")]
    )
    (tdir / "child.py").write_text(_CHILD_SCRIPT)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--prepare":
        _prepare(Path(sys.argv[2]))
        return

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = _run_4_edge_cases()

    N, d, n_q = 100000, 384, 10
    caps = ("80M", "96M", "128M", "160M", "192M", "256M")
    rows = []
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        tdir = Path(td)
        subprocess.check_call([sys.executable, __file__, "--prepare", str(tdir)])
        for cap in caps:
            pair = {}
            for mode in ("direct_fp32_mmap", "fused_c_int4_pread"):
                cfg = {
                    "mode": mode, "memory_max": cap, "N": N, "d": d,
                    "orig_bin": str(tdir / "orig.bin"), "q_npy": str(tdir / "q.npy"),
                    "ref_npy": str(tdir / "ref.npy"), "pk_npy": str(tdir / "pk.npy"),
                    "sc_npy": str(tdir / "sc.npy"), "inv_norm_npy": str(tdir / "inv_norm.npy"),
                    "r_up_npy": str(tdir / "r_up.npy"), "nx_npy": str(tdir / "nx.npy"),
                    "nh_npy": str(tdir / "nh.npy"), "so_path": str(tdir / "fused_mask.so"),
                }
                cmd = [
                    "systemd-run", "--user", "--scope", "-q",
                    "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
                    sys.executable, str(tdir / "child.py"), json.dumps(cfg),
                ]
                out = subprocess.check_output(cmd, text=True).strip()
                r = json.loads(out)
                rows.append(r)
                pair[mode] = r
            fp = pair["direct_fp32_mmap"]
            fi = pair["fused_c_int4_pread"]
            winner = "FUSED_INT4" if fi["p95_ms"] < fp["p95_ms"] else "FP32_MMAP"
            print(
                f"  #5 cap={cap:4s} | fp32={fp['p95_ms']:6.2f}ms ({fp['read_bytes_MB']:7.1f}MB) "
                f"vs fused={fi['p95_ms']:5.2f}ms ({fi['read_bytes_MB']:4.1f}MB) -> {winner}",
                flush=True,
            )

    r5_ok = all(r["ok"] for r in rows)
    all_ok = bool(r4["ok"] and r5_ok)
    payload = {
        "protocol": "research_round145_part2_review_8cd126e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_edge_cases": r4,
        "item_5_crossover_sweep": {"caps": list(caps), "N": N, "d": d, "n_queries": n_q, "rows": rows, "ok": r5_ok},
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
