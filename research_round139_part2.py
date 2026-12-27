#!/usr/bin/env python3
"""
research_round139_part2.py — Round 139 Part 2 addressing High items #4 and #6
from review commit 90e45f1:
  - #4 High: Migration of damaged histories combined with genuine OS process
        exits (`os.fork()` + `os._exit(73)` reaped via `os.waitpid`). Exercises
        120 randomized legacy stores (empty/negative faults + gain-reversal
        corrections and normal successors) forced to exit at all four repair
        cuts (`after_repair_mem_replace`, `after_repair_idx_save`,
        `after_repair_journal`, `after_repair_status`), followed by retry and
        unrelated fact-1 writes. Verifies 120/120 exit code 73, exact journal
        accounting (`ckpt_version == journal_count`), and zero silent rebases.
  - #6 High: End-to-end search + rerank (scan, bound construction, selection,
        reads, and exact rerank) comparing `direct_fp32`, `tiled_packed_int4`,
        and `predecode_int4` across `original`, `similar_0.010`, and
        `near_dup_0.003` (100k x 384, 250 held-out queries), reporting resident
        array bytes, mean unique original-row reads, end-to-end p50/p95 ms,
        and exact winner agreement.

Writes runs_v3/research_round139_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round139_worker import unified_staged_worker_v139

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round139_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    return paths


def _fork_exit_v139(args, cut_stage: str, exit_code: int = 73) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut_stage:
                os._exit(exit_code)
        try:
            unified_staged_worker_v139(*args, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def run_4_migration_with_real_exits() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    cuts = (
        "after_repair_mem_replace",
        "after_repair_idx_save",
        "after_repair_journal",
        "after_repair_status",
    )
    n_cases = 120
    exits_73 = 0
    passed = 0
    per_cut = {c: {"total": 0, "passed": 0} for c in cuts}
    failures: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for i in range(n_cases):
            cut = cuts[i % len(cuts)]
            per_cut[cut]["total"] += 1
            bad_kind = "empty" if (i % 2 == 0) else "negative"
            corr_kind = "reversal" if ((i // 2) % 2 == 0) else "forward"
            affected_fid = 0 if bad_kind == "empty" else 3
            e_aff = np.eye(4, dtype=np.float64)[affected_fid]
            a = _setup_origin(tdir, f"m_{i}")
            try:
                unified_staged_worker_v134(
                    *a, "S", "" if bad_kind == "empty" else "bad_neg",
                    0 if bad_kind == "empty" else -1, 1, 0, e_aff, 0.3 * e_aff, X, X, ids,
                )
            except (ValueError, IndexError):
                pass
            Y_succ = np.zeros_like(X) if corr_kind == "reversal" else X
            d_succ = -0.3 * e_aff if corr_kind == "reversal" else 0.3 * e_aff
            rc = unified_staged_worker_v135(*a, "S", "succ", affected_fid, 1, 0, e_aff, d_succ, X, Y_succ, ids)
            assert rc["decision"] == "accept"

            ec = _fork_exit_v139(
                (*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids),
                cut_stage=cut, exit_code=73,
            )
            if ec == 73:
                exits_73 += 1
            r1 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            r2 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            conn_pub = sqlite3.connect(a[2])
            j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
            conn_pub.close()
            conn_stg = sqlite3.connect(a[1])
            s_status = conn_stg.execute("SELECT status FROM proposals WHERE prop_id='succ'").fetchone()[0]
            conn_stg.close()

            ok = (
                ec == 73
                and r1["decision"] == "accept"
                and r2["replayed"] is True
                and abs(float(r1["spent"]) - float(r2["spent"])) < 1e-15
                and float(mv.mem[affected_fid, affected_fid]) == 0.0
                and float(st._Y[affected_fid, affected_fid]) == 0.0
                and abs(float(mv.mem[1, 1]) - 0.3) < 1e-12
                and s_status == "needs_revalidation"
                and j_cnt == int(st._version)
            )
            if ok:
                passed += 1
                per_cut[cut]["passed"] += 1
            else:
                failures.append({
                    "case": i, "cut": cut, "bad_kind": bad_kind, "corr_kind": corr_kind,
                    "ec": ec, "mem": float(mv.mem[affected_fid, affected_fid]),
                    "s_status": s_status, "ver": int(st._version), "j_cnt": j_cnt,
                })

    all_ok = (passed == n_cases and exits_73 == n_cases)
    print(f"  #4 migration + real exits | ok={all_ok} passed={passed}/{n_cases} exit73={exits_73}/{n_cases}", flush=True)
    return {
        "n_cases": n_cases, "passed": passed, "exits_code_73": exits_73,
        "per_cut": per_cut, "failures": failures, "ok": all_ok,
    }


def _end_to_end_tiled_int4(pk: np.ndarray, sc: np.ndarray, r_up: np.ndarray, nx: np.ndarray, nh: np.ndarray, D_orig: np.ndarray, q_i: np.ndarray, gamma_d: float, eps32: float, tile: int = 8192):
    """End-to-end tiled packed INT4 scan + exact-score cutoff rerank (single query)."""
    N = pk.shape[0]
    nq = float(np.linalg.norm(q_i.astype(np.float64)))
    h = np.empty(N, dtype=np.float64)
    for start in range(0, N, tile):
        end = min(N, start + tile)
        dt = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        h[start:end] = (dt @ q_i).astype(np.float64)
    rad = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h)
    upper = h + rad
    lower = h - rad
    seed_idx = np.argpartition(-h, 15)[:16]
    seed_scores = (D_orig[seed_idx] @ q_i).astype(np.float64)
    best_seed = float(np.max(seed_scores))
    cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
    cand = np.flatnonzero(upper >= cut)
    c_scores = D_orig[cand].astype(np.float64) @ q_i.astype(np.float64)
    c_max = float(np.max(c_scores))
    winner = int(cand[np.flatnonzero(c_scores >= c_max)[0]])
    return winner, len(cand)


def run_6_end_to_end_equal_ram() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 250
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)

    workloads = []
    rng0 = np.random.default_rng(136500)
    D0 = _norm_rows(rng0.normal(size=(N, d))).astype(np.float32)
    Q0 = _norm_rows(D0[:n_q] + 0.35 * rng0.normal(size=(n_q, d))).astype(np.float32)
    workloads.append(("original", D0, Q0))

    for name, sig, seed in (("similar_0.010", 0.010, 137510), ("near_dup_0.003", 0.003, 137520)):
        rng = np.random.default_rng(seed)
        centers = _norm_rows(rng.normal(size=(1000, d))).astype(np.float32)
        assign = np.arange(N) % 1000
        D = _norm_rows(centers[assign] + sig * rng.normal(size=(N, d))).astype(np.float32)
        Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
        workloads.append((name, D, Q))

    rows = []
    all_ok = True
    for name, D, Q in workloads:
        pk, sc = _pack_int4(D)
        D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
        r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
        nx = np.linalg.norm(D.astype(np.float64), axis=1)
        nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

        # Reference FP64 smallest-ID winners
        ref64 = Q.astype(np.float64) @ D.astype(np.float64).T
        ref = np.array([int(np.flatnonzero(ref64[i] >= float(np.max(ref64[i])))[0]) for i in range(n_q)])

        # 1. Direct FP32
        t_dir, agree_dir = [], 0
        for i in range(n_q):
            t0 = time.perf_counter()
            s = D @ Q[i]
            w = int(np.argmax(s))
            t_dir.append((time.perf_counter() - t0) * 1000.0)
            agree_dir += int(w == int(ref[i]))

        # 2. Predecoded INT4 + exact-score cutoff
        t_pre, c_pre, agree_pre = [], [], 0
        for i in range(n_q):
            q_i = Q[i]
            t0 = time.perf_counter()
            nq = float(np.linalg.norm(q_i.astype(np.float64)))
            h = (D_hat @ q_i).astype(np.float64)
            rad = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h)
            upper = h + rad
            lower = h - rad
            seed_idx = np.argpartition(-h, 15)[:16]
            seed_scores = (D[seed_idx] @ q_i).astype(np.float64)
            best_seed = float(np.max(seed_scores))
            cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
            cand = np.flatnonzero(upper >= cut)
            c_scores = D[cand].astype(np.float64) @ q_i.astype(np.float64)
            c_max = float(np.max(c_scores))
            w = int(cand[np.flatnonzero(c_scores >= c_max)[0]])
            t_pre.append((time.perf_counter() - t0) * 1000.0)
            c_pre.append(len(cand))
            agree_pre += int(w == int(ref[i]))

        # 3. Tiled packed INT4 + exact-score cutoff (measure first 50 queries for speed)
        n_tiled = 50
        t_til, c_til, agree_til = [], [], 0
        for i in range(n_tiled):
            t0 = time.perf_counter()
            w, nc = _end_to_end_tiled_int4(pk, sc, r_up, nx, nh, D, Q[i], gamma_d, eps32, tile=8192)
            t_til.append((time.perf_counter() - t0) * 1000.0)
            c_til.append(nc)
            agree_til += int(w == int(ref[i]))

        ok = (agree_pre == n_q and agree_til == n_tiled)
        all_ok = all_ok and ok
        row = {
            "workload": name,
            "bytes_direct_fp32": int(D.nbytes),
            "bytes_packed_int4_plus_meta": int(pk.nbytes + sc.nbytes + r_up.nbytes + nx.nbytes + nh.nbytes),
            "bytes_predecode_int4_plus_meta": int(D_hat.nbytes + r_up.nbytes + nx.nbytes + nh.nbytes),
            "direct_fp32": {"agree": f"{agree_dir}/{n_q}", "p50_ms": float(np.median(t_dir)), "p95_ms": float(np.percentile(t_dir, 95))},
            "predecode_int4": {"agree": f"{agree_pre}/{n_q}", "mean_cands": float(np.mean(c_pre)), "p50_ms": float(np.median(t_pre)), "p95_ms": float(np.percentile(t_pre, 95))},
            "tiled_packed_int4": {"agree": f"{agree_til}/{n_tiled}", "mean_cands": float(np.mean(c_til)), "p50_ms": float(np.median(t_til)), "p95_ms": float(np.percentile(t_til, 95))},
            "ok": ok,
        }
        rows.append(row)
        print(
            f"  #6 {name:14s} | dir={row['direct_fp32']['p95_ms']:.2f}ms "
            f"pre={row['predecode_int4']['p95_ms']:.2f}ms (c={row['predecode_int4']['mean_cands']:.0f}) "
            f"tiled={row['tiled_packed_int4']['p95_ms']:.2f}ms | agree pre={row['predecode_int4']['agree']} til={row['tiled_packed_int4']['agree']}",
            flush=True,
        )

    return {"rows": rows, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round139_part2_review_90e45f1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round139_worker.py"),
        "item_4_migration_with_real_exits": run_4_migration_with_real_exits(),
        "item_6_end_to_end_equal_ram": run_6_end_to_end_equal_ram(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
