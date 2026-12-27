#!/usr/bin/env python3
"""
research_round146_part2.py — Round 146 Part 2 addressing High items #4 and #5
from review commit c437c03:
  - #4 High: Actual compiled masked C INT4 (`fused_int4_dot_norm_f64_masked`)
        edge-case verification: all_ineligible, k_gt_eligible, exact_dup ties,
        and zero_query.
  - #5 High: Fine-grained cgroup v2 `MemoryMax` crossover bracket
        {160M, 176M, 192M, 208M, 224M, 256M} (`MemorySwapMax=0`) on
        `100,000 x 384` (153.60 MB btrfs, 10 held-out queries) to narrow the
        implied overhead `H` in `C = 4Nd / 2^20 + H`.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round146_part2/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round146_part2"

from research_round145_part2 import _CHILD_SCRIPT, _C_SOURCE


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_4_actual_masked_c_edges() -> Dict[str, Any]:
    import numpy as np
    from manifold_v1 import _norm_rows
    from research_round126 import _pack_int4, _unpack_int4

    rng = np.random.default_rng(146400)
    N, d = 16, 32
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    D[9] = D[4]
    D[12] = D[4]
    pk, sc = _pack_int4(D)
    sc_flat = np.ascontiguousarray(sc.reshape(-1).astype(np.float32))
    D_unp = _unpack_int4(pk, sc)
    norms = np.linalg.norm(D_unp, axis=1).astype(np.float32)
    inv_norm = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "fused_mask.c"
        so_path = Path(td) / "fused_mask.so"
        c_path.write_text(_C_SOURCE)
        subprocess.check_call(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
        )
        lib = ctypes.CDLL(str(so_path))
        fn = lib.fused_int4_dot_norm_f64_masked
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ]
        fn.restype = None

        def _query(elig_bool: np.ndarray, q: np.ndarray, k: int) -> List[int]:
            elig = np.ascontiguousarray(elig_bool.astype(np.uint8))
            if not np.any(elig_bool) or k <= 0:
                return []
            q_c = np.ascontiguousarray(q, dtype=np.float32)
            out = np.empty(N, dtype=np.float64)
            fn(pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data, elig.ctypes.data, q_c.ctypes.data, out.ctypes.data, N, d // 2, ctypes.c_float(7.0))
            elig_idx = np.flatnonzero(elig_bool)
            scores = out[elig_idx]
            order = np.lexsort((elig_idx, -scores))[: min(k, len(elig_idx))]
            return [int(elig_idx[o]) for o in order]

        r_all = _query(np.zeros(N, dtype=bool), D[0], 5)
        e2 = np.zeros(N, dtype=bool)
        e2[[3, 7]] = True
        r_kgt = _query(e2, D[0], 5)
        e_dup = np.zeros(N, dtype=bool)
        e_dup[[4, 9, 12]] = True
        r_dup = _query(e_dup, D[4], 3)
        r_zero = _query(e2, np.zeros(d, dtype=np.float32), 2)

    ok = (r_all == [] and len(r_kgt) == 2 and set(r_kgt) == {3, 7} and r_dup == [4, 9, 12] and r_zero == [3, 7])
    print(f"  #4 actual masked C edges | ok={ok} all={r_all} kgt={r_kgt} dup={r_dup} zero={r_zero}", flush=True)
    return {"all_ineligible": r_all, "k_gt_eligible": r_kgt, "exact_dup": r_dup, "zero_query": r_zero, "ok": ok}


def _prepare(tdir: Path, N: int = 100000, d: int = 384, n_q: int = 10) -> None:
    import numpy as np
    from manifold_v1 import _norm_rows
    from research_round126 import _pack_int4, _unpack_int4

    rng = np.random.default_rng(146500)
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
    r4 = _run_4_actual_masked_c_edges()

    N, d, n_q = 100000, 384, 10
    caps = ("160M", "176M", "192M", "208M", "224M", "256M")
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
                f"  #5 cap={cap:4s} | fp32={fp['p95_ms']:5.2f}ms ({fp['read_bytes_MB']:5.1f}MB) "
                f"vs fused={fi['p95_ms']:5.2f}ms ({fi['read_bytes_MB']:4.1f}MB) -> {winner}",
                flush=True,
            )

    r5_ok = all(r["ok"] for r in rows)
    all_ok = bool(r4["ok"] and r5_ok)
    payload = {
        "protocol": "research_round146_part2_review_c437c03",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_actual_masked_c_edges": r4,
        "item_5_fine_crossover_sweep": {"caps": list(caps), "N": N, "d": d, "n_queries": n_q, "rows": rows, "ok": r5_ok},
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
