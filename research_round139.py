#!/usr/bin/env python3
"""
research_round139.py — Round 139 Part 1 addressing items #1, #2, #3, and #5
from review commit 90e45f1:
  - #1 Critical: Gain sign-reversal protection (+0.30, +0.50, +0.80 damaged base
        corrected by -d -> 0.0). On upgrade to Round 139, shifted successors
        are preserved verbatim, marked `needs_revalidation`, and NEVER blindly
        rebased to -0.30 / -0.50 / -0.80. Retrying the old correction returns
        `needs_revalidation` with zero extra risk spend; unrelated writes succeed.
  - #2 Critical: Trusted initial-state reconstruction: initialized ±0.125 with
        no committed proposals stays ±0.125 (never clobbered to 0.0); surviving
        publication with missing committed proposal row marks `unresolved_corrupt`
        and blocks writes to that fact.
  - #3 Critical: Complete repair publication accounting: reserved internal key
        prefix `__r139_internal__/` rejects user spoofing; existing user key
        `child:r138_rebase` causes no collision; every checkpoint version bump
        has a matching journal record (`len(journal) == st._version`); crash
        cuts before/after repair checkpoint and journal recover cleanly across
        two retries.
  - #5 High: Unified numerical pruning & deterministic smallest-ID selection:
        norm-scaled bounds (`||q||_2 * ||x - x_hat||_2`), FP64 subtraction for
        residuals, Higham outward rounding, zero queries, scaling (1e-3, 1, 1e3),
        near ties, and exact duplicates — 0 excluded FP64 winners and 100%
        deterministic smallest-ID tie resolution.

Writes runs_v3/research_round139/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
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
from round139_worker import INTERNAL_KEY_PREFIX, unified_staged_worker_v139

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round139"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str, origin: float = 0.0):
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


def _std_data():
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    return ids, X, x, x1


def run_1_gain_reversal_protection() -> Dict[str, Any]:
    ids, X, x, x1 = _std_data()
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for d in (0.3, 0.5, 0.8):
            a = _setup_origin(tdir, f"rev_{d}", 0.0)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, d * x, X, X, ids)
            except ValueError:
                pass
            r_corr = unified_staged_worker_v135(
                *a, "S", "correction", 0, 1, 0, x, -d * x, X, np.zeros_like(X), ids
            )
            assert r_corr["decision"] == "accept"

            # Upgrade to Round 139 via unrelated write on fact 1
            r_other = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            conn_pub = sqlite3.connect(a[2])
            j_rows = conn_pub.execute("SELECT idempotency_key, version FROM publications ORDER BY version").fetchall()
            conn_pub.close()
            conn_stg = sqlite3.connect(a[1])
            st_corr = conn_stg.execute("SELECT status, m_base_json, target_json FROM proposals WHERE prop_id='correction'").fetchone()
            conn_stg.close()

            # Retry old correction: must return needs_revalidation, zero extra spend!
            r_retry = unified_staged_worker_v139(
                *a, "S", "correction", 0, 1, 0, x, -d * x, X, np.zeros_like(X), ids
            )
            ok = (
                r_other["decision"] == "accept"
                and float(mv.mem[0, 0]) == 0.0
                and float(st._Y[0, 0]) == 0.0
                and st_corr is not None and st_corr[0] == "needs_revalidation"
                and r_retry["decision"] == "needs_revalidation"
                and abs(float(r_retry["spent"]) - float(r_other["spent"])) < 1e-15
                and len(j_rows) == int(st._version)
            )
            all_ok = all_ok and ok
            cases[f"offset_{d}"] = {
                "mem0_after_upgrade": float(mv.mem[0, 0]),
                "idx0_after_upgrade": float(st._Y[0, 0]),
                "corr_status": st_corr[0] if st_corr else None,
                "retry_decision": r_retry["decision"],
                "ckpt_version": int(st._version),
                "journal_count": len(j_rows),
                "ok": ok,
            }

    print(f"  #1 gain reversal (0.3/0.5/0.8) | ok={all_ok} mem0={[cases[f'offset_{d}']['mem0_after_upgrade'] for d in (0.3,0.5,0.8)]}", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_2_trusted_origin_reconstruction() -> Dict[str, Any]:
    ids, X, x, x1 = _std_data()
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # (a) Initialized +0.125 and -0.125 with no committed proposals
        for origin in (0.125, -0.125):
            a = _setup_origin(tdir, f"origin_{origin}", origin)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 0.3 * x, X, X, ids)
            except ValueError:
                pass
            r1 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            r2 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            ok = (
                r1["decision"] == "accept" and r2["replayed"] is True
                and float(mv.mem[0, 0]) == origin and float(st._Y[0, 0]) == origin
            )
            all_ok = all_ok and ok
            cases[f"origin_{origin}"] = {"mem0": float(mv.mem[0, 0]), "idx0": float(st._Y[0, 0]), "ok": ok}

        # (b) Missing committed proposal row with surviving journal entry
        a = _setup_origin(tdir, "missing_row", 0.0)
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 0.3 * x, X, X, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "child", 0, 1, 0, x, 0.3 * x, X, X, ids)
        conn = sqlite3.connect(a[1])
        conn.execute("DELETE FROM proposals WHERE prop_id='child'")
        conn.commit()
        conn.close()
        r_other = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
        blocked = False
        try:
            unified_staged_worker_v139(*a, "S", "blocked_f0", 0, 2, 1, x, 0.3 * x, X, X, ids)
        except ValueError as e:
            blocked = "unresolved_corrupt" in str(e)
        conn = sqlite3.connect(a[1])
        status = conn.execute("SELECT status FROM proposals WHERE prop_id=''").fetchone()[0]
        conn.close()
        ok_m = (r_other["decision"] == "accept" and blocked and status == "unresolved_corrupt")
        all_ok = all_ok and ok_m
        cases["missing_row"] = {"blocked": blocked, "status": status, "ok": ok_m}

    print(f"  #2 trusted origin & missing row | ok={all_ok} pos={cases['origin_0.125']['mem0']} neg={cases['origin_-0.125']['mem0']} blocked={cases['missing_row']['blocked']}", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_3_repair_accounting_and_collision() -> Dict[str, Any]:
    ids, X, x, x1 = _std_data()
    x2 = np.eye(4, dtype=np.float64)[2]
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # (a) Reserved prefix rejected for user keys
        a = _setup_origin(tdir, "reserved_prefix", 0.0)
        rejected = False
        try:
            unified_staged_worker_v139(*a, "S", f"{INTERNAL_KEY_PREFIX}spoof", 0, 1, 0, x, 0.3 * x, X, X, ids)
        except ValueError:
            rejected = True
        all_ok = all_ok and rejected
        cases["reserved_prefix_rejected"] = {"ok": rejected}

        # (b) Occupied `child:r138_rebase` key + exact version==journal accounting
        a = _setup_origin(tdir, "key_collision", 0.0)
        unified_staged_worker_v135(*a, "S", "child:r138_rebase", 2, 1, 0, x2, 0.3 * x2, X, X, ids)
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 0.3 * x, X, X, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "child", 0, 1, 0, x, 0.3 * x, X, X, ids)
        unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn = sqlite3.connect(a[2])
        j_rows = conn.execute("SELECT idempotency_key, version FROM publications ORDER BY version").fetchall()
        conn.close()
        ok_k = (
            float(mv.mem[0, 0]) == 0.0 and float(st._Y[0, 0]) == 0.0
            and abs(float(mv.mem[2, 2]) - 0.3) < 1e-12
            and len(j_rows) == int(st._version)
            and any(k.startswith(INTERNAL_KEY_PREFIX) for k, _ in j_rows)
        )
        all_ok = all_ok and ok_k
        cases["key_collision"] = {
            "mem0": float(mv.mem[0, 0]), "idx0": float(st._Y[0, 0]),
            "ckpt_version": int(st._version), "journal_count": len(j_rows), "ok": ok_k,
        }

        # (c) Crash cuts during repair before/after idx save and journal record
        for cut in ("after_repair_idx_save", "after_repair_journal"):
            a = _setup_origin(tdir, f"crash_{cut}", 0.0)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 0.3 * x, X, X, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "child", 0, 1, 0, x, 0.3 * x, X, X, ids)

            class _Boom(RuntimeError):
                pass

            def _hook(stage: str):
                if stage == cut:
                    raise _Boom(cut)

            try:
                unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids, hook=_hook)
            except _Boom:
                pass
            r1 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            r2 = unified_staged_worker_v139(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            conn = sqlite3.connect(a[2])
            j_rows = conn.execute("SELECT idempotency_key, version FROM publications ORDER BY version").fetchall()
            conn.close()
            ok_c = (
                r1["decision"] == "accept" and r2["replayed"] is True
                and len(j_rows) == int(st._version)
                and abs(float(r1["spent"]) - float(r2["spent"])) < 1e-15
            )
            all_ok = all_ok and ok_c
            cases[f"crash_{cut}"] = {"ckpt_version": int(st._version), "journal_count": len(j_rows), "ok": ok_c}

    print(f"  #3 repair accounting & collision | ok={all_ok} collision_ver={cases['key_collision']['ckpt_version']}=={cases['key_collision']['journal_count']}", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_5_unified_norm_scaled_pruning() -> Dict[str, Any]:
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    rng = np.random.default_rng(139500)
    N, d, n_q = 10000, 384, 300
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    centers = _norm_rows(rng.normal(size=(100, d))).astype(np.float32)
    D = _norm_rows(centers[np.arange(N) % 100] + 0.003 * rng.normal(size=(N, d))).astype(np.float32)
    # Inject exact duplicates so tie resolution is rigorously tested!
    for j in range(50):
        D[N - 1 - j] = D[j]
    Q_unit = _norm_rows(D[:n_q] + 0.01 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
    # Subtract in FP64 before computing residual norm, then round UP to next FP32 float
    r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
    r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nx = np.linalg.norm(D.astype(np.float64), axis=1)
    nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

    rows = []
    all_ok = True
    for label, scale in (("zero", 0.0), ("scale_1e-3", 1e-3), ("unit", 1.0), ("scale_1e3", 1e3)):
        Q = (Q_unit * np.float32(scale)).astype(np.float32)
        ref64 = Q.astype(np.float64) @ D.astype(np.float64).T
        excluded = 0
        tie_mismatch = 0
        for i in range(n_q):
            q_i = Q[i]
            nq = float(np.linalg.norm(q_i.astype(np.float64)))
            # Deterministic smallest-ID reference winner in FP64
            best_ref_score = float(np.max(ref64[i]))
            ref_id = int(np.flatnonzero(ref64[i] >= best_ref_score)[0])

            # Unified norm-scaled FP32-safe pruning + deterministic smallest-ID selection
            if nq == 0.0:
                chosen_id = 0
            else:
                h_i = (D_hat @ q_i).astype(np.float64)
                rad_i = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h_i)
                upper_i = h_i + rad_i
                lower_i = h_i - rad_i
                seed_idx = np.argpartition(-h_i, 15)[:16]
                seed_scores = (D[seed_idx] @ q_i).astype(np.float64)
                best_seed = float(np.max(seed_scores))
                cut = max(float(np.max(lower_i)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
                cand = np.flatnonzero(upper_i >= cut)
                if ref_id not in cand:
                    excluded += 1
                # Deterministic smallest-ID rerank in FP64
                c_scores = D[cand].astype(np.float64) @ q_i.astype(np.float64)
                c_max = float(np.max(c_scores))
                chosen_id = int(cand[np.flatnonzero(c_scores >= c_max)[0]])
            if chosen_id != ref_id:
                tie_mismatch += 1

        ok = (excluded == 0 and tie_mismatch == 0)
        all_ok = all_ok and ok
        rows.append({"case": label, "scale": scale, "excluded_winners": excluded, "tie_mismatches": tie_mismatch, "ok": ok})
        print(f"  #5 {label:10s} | excluded={excluded} tie_mismatch={tie_mismatch} ok={ok}", flush=True)

    return {"n_queries": n_q, "rows": rows, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round139_review_90e45f1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round139_worker.py"),
        "item_1_gain_reversal_protection": run_1_gain_reversal_protection(),
        "item_2_trusted_origin_reconstruction": run_2_trusted_origin_reconstruction(),
        "item_3_repair_accounting_and_collision": run_3_repair_accounting_and_collision(),
        "item_5_unified_norm_scaled_pruning": run_5_unified_norm_scaled_pruning(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
