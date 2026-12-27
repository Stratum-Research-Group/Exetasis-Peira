#!/usr/bin/env python3
"""
research_round142.py — Round 142 addressing Critical items #1-#2 and High item
#5 from review commit 230d49c:
  - #1 Critical: Exclude unresolved knowledge from retrieval across all four
        legacy origin cases (0.000, +0.125, -0.125, +0.100). Raw index holds
        corrupted fact 0 at 0.600/0.725/0.475/0.700; valid fact 1 holds 0.300.
        `retrieve_eligible_top_k` MUST return fact 1 (0.300) in all 4 cases.
  - #2 Critical: Atomic publication of eligibility under genuine OS process
        exits (`os.fork()` + `os._exit(73)` at `after_mark_unresolved`, 20 reps).
        Even immediately after crash exit before retry, `fact 0` is already
        `eligible=0` and excluded from `retrieve_eligible_top_k`.
  - #5 High: Integrated fused C INT4 + outward-rounded Higham exclusion bound
        + deterministic smallest-ID FP64 reranking on `100,000 x 384` (50
        held-out queries). Verifies `50/50` exact FP64 winners and reports
        end-to-end p50/p95 ms vs `direct_fp32`.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round142/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round142_worker import (
    get_row_eligibility,
    retrieve_eligible_top_k,
    unified_staged_worker_v142,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round142"

_REF_ZERO_OFFSET = float(-_unpack_int4(np.zeros((1, 1), dtype=np.uint8), np.ones((1, 1), dtype=np.float32))[0, 0])

_C_SOURCE = r"""
#include <stdint.h>

void fused_int4_dot_norm_f64(
    const uint8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const float * __restrict__ inv_norm,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t half_d,
    float zero_off
) {
    for (int64_t i = 0; i < N; ++i) {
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


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str, origin: float):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = origin
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    return paths


def run_1_exclude_unresolved_retrieval() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for origin in (0.0, 0.125, -0.125, 0.10):
            a = _setup_origin(tdir, f"ret_{origin}", origin)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            rs = unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            assert rs["decision"] == "accept"
            ro = unified_staged_worker_v142(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            assert ro["decision"] == "accept"

            elig0 = get_row_eligibility(a[1], "S", 0)
            elig1 = get_row_eligibility(a[1], "S", 1)
            top1 = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)
            raw_top = int(np.argmax(ImmutableIndexStoreV2.load_checkpoint(a[3])._Y.astype(np.float64) @ q_both))

            ok = (
                raw_top == 0  # confirms raw index really does rank corrupted row highest
                and elig0["eligible"] is False
                and elig0["status"] == "unresolved_corrupt"
                and elig1["eligible"] is True
                and len(top1) == 1
                and top1[0]["fact_id"] == 1
                and abs(top1[0]["score"] - 0.3) < 1e-6
            )
            all_ok = all_ok and ok
            cases[f"origin_{origin}"] = {
                "raw_top_fact_id": raw_top,
                "eligible_top1": top1[0],
                "fact0_eligibility": elig0,
                "ok": ok,
            }
            print(f"  #1 origin={origin:+.3f} | raw_top=f{raw_top} -> eligible_top1=f{top1[0]['fact_id']} ({top1[0]['score']:.3f}) ok={ok}", flush=True)

    return {"cases": cases, "ok": all_ok}


def run_2_atomic_eligibility_real_exits() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    reps = 20
    passed = exits_73 = 0

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for r in range(reps):
            a = _setup_origin(tdir, f"ae_{r}", 0.125)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)

            pid = os.fork()
            if pid == 0:
                def _hook(stage: str):
                    if stage == "after_mark_unresolved":
                        os._exit(73)
                try:
                    unified_staged_worker_v142(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids, hook=_hook)
                except Exception:
                    os._exit(99)
                os._exit(0)
            _, st = os.waitpid(pid, 0)
            ec = os.waitstatus_to_exitcode(st)
            if ec == 73:
                exits_73 += 1

            # IMMEDIATELY check eligibility BEFORE retry completes!
            elig0_pre = get_row_eligibility(a[1], "S", 0)
            conn = sqlite3.connect(a[1])
            p_st_pre = conn.execute("SELECT status FROM proposals WHERE prop_id=''").fetchone()[0]
            conn.close()
            # Finish unrelated write
            ro = unified_staged_worker_v142(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            top1 = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)

            if (
                ec == 73
                and p_st_pre == "unresolved_corrupt"
                and elig0_pre["eligible"] is False
                and ro["decision"] == "accept"
                and top1[0]["fact_id"] == 1
            ):
                passed += 1

    all_ok = (passed == reps and exits_73 == reps)
    print(f"  #2 atomic eligibility exits | ok={all_ok} passed={passed}/{reps} exit73={exits_73}/{reps}", flush=True)
    return {"reps": reps, "passed": passed, "exits_code_73": exits_73, "ok": all_ok}


def run_5_integrated_fused_bounded_search() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 50
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    rng = np.random.default_rng(136500)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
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

    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "fused_int4.c"
        so_path = Path(td) / "fused_int4.so"
        c_path.write_text(_C_SOURCE)
        subprocess.check_call(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
        )
        lib = ctypes.CDLL(str(so_path))
        fn = lib.fused_int4_dot_norm_f64
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ]
        fn.restype = None

        h = np.empty(N, dtype=np.float64)
        half_d = d // 2
        t_dir, t_scan, t_full, agree, c_cnts = [], [], [], 0, []
        for i in range(n_q):
            q_i = np.ascontiguousarray(Q[i], dtype=np.float32)
            t0 = time.perf_counter()
            _ = D @ q_i
            t_dir.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            fn(pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data, q_i.ctypes.data, h.ctypes.data, N, half_d, ctypes.c_float(_REF_ZERO_OFFSET))
            t1 = time.perf_counter()
            t_scan.append((t1 - t0) * 1000.0)

            nq = float(np.linalg.norm(q_i.astype(np.float64)))
            rad = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h)
            upper = h + rad
            lower = h - rad
            seed_idx = np.argpartition(-h, 15)[:16]
            best_seed = float(np.max((D[seed_idx] @ q_i).astype(np.float64)))
            cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
            cand = np.flatnonzero(upper >= cut)
            c_scores = D[cand].astype(np.float64) @ q_i.astype(np.float64)
            w = int(cand[np.flatnonzero(c_scores >= float(np.max(c_scores)))[0]])
            t_full.append((time.perf_counter() - t0) * 1000.0)
            c_cnts.append(len(cand))
            agree += int(w == int(ref[i]))

    ok = (agree == n_q)
    res = {
        "n_queries": n_q,
        "agree": f"{agree}/{n_q}",
        "mean_cands": float(np.mean(c_cnts)),
        "direct_fp32_p95_ms": float(np.percentile(t_dir, 95)),
        "fused_scan_only_p95_ms": float(np.percentile(t_scan, 95)),
        "fused_plus_bounds_rerank_p95_ms": float(np.percentile(t_full, 95)),
        "ok": ok,
    }
    print(
        f"  #5 integrated fused+bounds | agree={agree}/{n_q} cands={res['mean_cands']:.1f} | "
        f"dir={res['direct_fp32_p95_ms']:.2f}ms scan={res['fused_scan_only_p95_ms']:.2f}ms "
        f"full={res['fused_plus_bounds_rerank_p95_ms']:.2f}ms",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_exclude_unresolved_retrieval()
    r2 = run_2_atomic_eligibility_real_exits()
    r5 = run_5_integrated_fused_bounded_search()
    all_ok = bool(r1["ok"] and r2["ok"] and r5["ok"])
    payload = {
        "protocol": "research_round142_review_230d49c",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round142_worker.py"),
        "item_1_exclude_unresolved_retrieval": r1,
        "item_2_atomic_eligibility_real_exits": r2,
        "item_5_integrated_fused_bounded_search": r5,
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
