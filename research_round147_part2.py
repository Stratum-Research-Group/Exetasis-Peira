#!/usr/bin/env python3
"""
research_round147_part2.py — Round 147 Part 2 addressing High item #4 from
review commit 6bdaa19:
  - 5 paired randomized repetitions per `MemoryMax` cap across
    `{144M, 160M, 176M, 192M, 256M}` (`MemorySwapMax=0`) on the same
    `100,000 x 384` (`146.48 MiB`) real Linux btrfs corpus (10 held-out queries
    per run, 10/10 exact FP64 winners), reporting mean ± SD for `read_bytes`,
    `p50` ms, and `p95` ms.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round147_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round147_part2"

from research_round145_part2 import _CHILD_SCRIPT, _C_SOURCE


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _prepare(tdir: Path, N: int = 100000, d: int = 384, n_q: int = 10) -> None:
    from manifold_v1 import _norm_rows
    from research_round126 import _pack_int4, _unpack_int4

    rng = np.random.default_rng(147400)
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
    N, d, n_q, n_reps = 100000, 384, 10, 5
    caps = ("144M", "160M", "176M", "192M", "256M")
    rng = np.random.default_rng(147401)
    summary: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        tdir = Path(td)
        subprocess.check_call([sys.executable, __file__, "--prepare", str(tdir)])
        for cap in caps:
            runs: Dict[str, List[Dict[str, Any]]] = {"direct_fp32_mmap": [], "fused_c_int4_pread": []}
            for _ in range(n_reps):
                order = list(rng.permutation(["direct_fp32_mmap", "fused_c_int4_pread"]))
                for mode in order:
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
                    all_ok = all_ok and bool(r["ok"])
                    runs[mode].append(r)

            def _agg(items):
                rb = np.array([x["read_bytes_MB"] for x in items], dtype=np.float64)
                p50 = np.array([x["p50_ms"] for x in items], dtype=np.float64)
                p95 = np.array([x["p95_ms"] for x in items], dtype=np.float64)
                return {
                    "read_bytes_MB_mean": float(np.mean(rb)),
                    "read_bytes_MB_std": float(np.std(rb, ddof=1)),
                    "p50_ms_mean": float(np.mean(p50)),
                    "p50_ms_std": float(np.std(p50, ddof=1)),
                    "p95_ms_mean": float(np.mean(p95)),
                    "p95_ms_std": float(np.std(p95, ddof=1)),
                }

            fp = _agg(runs["direct_fp32_mmap"])
            fi = _agg(runs["fused_c_int4_pread"])
            row = {"cap": cap, "direct_fp32_mmap": fp, "fused_c_int4_pread": fi}
            summary.append(row)
            print(
                f"  #4 cap={cap:4s} | fp32 p95={fp['p95_ms_mean']:5.2f}±{fp['p95_ms_std']:.2f}ms ({fp['read_bytes_MB_mean']:5.1f}±{fp['read_bytes_MB_std']:.1f}MB) "
                f"| fused p95={fi['p95_ms_mean']:5.2f}±{fi['p95_ms_std']:.2f}ms ({fi['read_bytes_MB_mean']:.1f}MB)",
                flush=True,
            )

    payload = {
        "protocol": "research_round147_part2_review_6bdaa19",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_5rep_crossover": {"caps": list(caps), "n_reps": n_reps, "N": N, "d": d, "n_queries": n_q, "summary": summary, "ok": all_ok},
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
