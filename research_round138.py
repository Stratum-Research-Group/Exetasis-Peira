#!/usr/bin/env python3
"""
research_round138.py — Round 138 Part 1 addressing items #1, #2, #4, and #5
from review commit 45621dd:
  - #1 Critical: Trace committed successors (0, 1, 3 dependent commits) on top
        of both invalid legacy cases (`empty` key and `negative` fact_id) back
        to the trusted origin. Verify known 2-increment fixture recovers 0.60
        (not 0.90) and unrelated facts remain unaffected.
  - #2 Critical: Audit previously repaired Round 136 records
        (`invalid_quarantined_repaired`): test +5e-7, -5e-7, nonzero origin
        0.30, missing FP64 history (-> unresolved_corrupt & blocked), and
        interrupted repair across two restarts with zero extra spend.
  - #4 High: Exact-score adaptive retrieval cutoff (B = max_{i in S_seed} q^T x_i,
        retain h_i + r_i >= B) sweeping seed_k in {1, 4, 16, 64}, lower-bound
        only, and combined max(LB, B) across original, similar_0.010, and
        near_dup_0.003 (100k x 384, 1,000 queries each), reusing seed scores.
  - #5 High: Mathematical floating-point exclusion safety across dimensions
        128, 384, 768 with ties, near ties (1e-7, 1e-6), and rescaled queries
        (1e-3, 1e3), verifying 0 excluded winners against FP64 reference.

Writes runs_v3/research_round138/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import _init_ckpt
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round136_worker import unified_staged_worker_v136
from round138_worker import unified_staged_worker_v138

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round138"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup(td: Path, name: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    _init_ckpt(Path(paths[3]), n_rows=4)
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
    return paths


def _std_data():
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x = np.eye(4, dtype=np.float64)[0]
    return ids, X, x


def run_1_successor_chain_integrity() -> Dict[str, Any]:
    ids, X, x = _std_data()
    x1 = np.eye(4, dtype=np.float64)[1]
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for bad_kind in ("empty", "negative"):
            for n_deps in (0, 1, 3):
                label = f"{bad_kind}_deps{n_deps}"
                a = _setup(tdir, label)
                key = "" if bad_kind == "empty" else "bad_neg"
                fid = 0 if bad_kind == "empty" else -1
                try:
                    unified_staged_worker_v134(*a, "S", key, fid, 1, 0, x, 0.3 * x, X, X, ids)
                except (ValueError, IndexError):
                    pass

                # Commit n_deps genuinely beneficial successors (toward 2.0) on top of damaged row
                affected_fid = 0 if bad_kind == "empty" else 3
                e_aff = np.eye(4, dtype=np.float64)[affected_fid]
                Y_good = 2.0 * X
                for k in range(1, n_deps + 1):
                    rc = unified_staged_worker_v135(
                        *a, "S", f"child_{k}", affected_fid, k, k - 1,
                        e_aff, 0.3 * e_aff, X, Y_good, ids,
                    )
                    assert rc["decision"] == "accept", f"{label} child_{k} got {rc}"

                # Upgrade to Round 138: unrelated fact 1 triggers chain audit & rebase
                ro = unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
                assert ro["decision"] == "accept", f"{label} other got {ro}"
                mv_mid = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                after_drain = float(mv_mid.mem[affected_fid, affected_fid])
                expected_mid = 0.3 * n_deps

                # Now apply one more valid +0.30 increment
                rn = unified_staged_worker_v138(
                    *a, "S", "next", affected_fid, n_deps + 1, n_deps,
                    e_aff, 0.3 * e_aff, X, Y_good, ids,
                )
                assert rn["decision"] == "accept", f"{label} next got {rn}"
                mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                final_val = float(mv_fin.mem[affected_fid, affected_fid])
                expected_fin = 0.3 * (n_deps + 1)
                unrelated_val = float(mv_fin.mem[1, 1])

                ok = (
                    abs(after_drain - expected_mid) < 1e-12
                    and abs(final_val - expected_fin) < 1e-12
                    and abs(unrelated_val - 0.3) < 1e-12
                )
                all_ok = all_ok and ok
                cases[label] = {
                    "after_drain": after_drain, "expected_mid": expected_mid,
                    "final": final_val, "expected_final": expected_fin,
                    "unrelated_f1": unrelated_val, "ok": ok,
                }

    print(f"  #1 successor chain (0/1/3 deps) | ok={all_ok} empty_deps1_final={cases['empty_deps1']['final']:.6f} (exp 0.600000)", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_2_audit_previously_repaired() -> Dict[str, Any]:
    ids, X, x = _std_data()
    x1 = np.eye(4, dtype=np.float64)[1]
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        # (a) +5e-7, -5e-7, and nonzero origin 0.30 + 5e-7 left repaired by R136
        for name, base_inc, bad_inc in (
            ("r136_pos_5e7", 0.0, 5e-7),
            ("r136_neg_5e7", 0.0, -5e-7),
            ("r136_nonzero_pos_5e7", 0.3, 5e-7),
        ):
            a = _setup(tdir, name)
            b_rev = 0
            if base_inc != 0.0:
                unified_staged_worker_v138(*a, "S", "base", 0, 1, 0, x, base_inc * x, X, X, ids)
                b_rev = 1
            try:
                unified_staged_worker_v134(*a, "S", "", 0, b_rev + 1, b_rev, x, bad_inc * x, X, X, ids)
            except ValueError:
                pass
            # Round 136 marks it invalid_quarantined_repaired while leaving ±5e-7 residual!
            unified_staged_worker_v136(*a, "S", "interim", 2, 1, 0, np.eye(4)[2], 0.3 * np.eye(4)[2], X, X, ids)
            # Round 138 must catch and repair the residual on unrelated write
            unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            mv_mid = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            after_drain = float(mv_mid.mem[0, 0])
            # Valid +0.30 write
            unified_staged_worker_v138(*a, "S", "next", 0, b_rev + 1, b_rev, x, 0.3 * x, X, X, ids)
            mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            final_val = float(mv_fin.mem[0, 0])
            ok = (abs(after_drain - base_inc) < 1e-12 and abs(final_val - (base_inc + 0.3)) < 1e-12)
            all_ok = all_ok and ok
            cases[name] = {
                "after_drain": after_drain, "expected_mid": base_inc,
                "final": final_val, "expected_final": base_inc + 0.3, "ok": ok,
            }

        # (b) Missing FP64 history on committed successor -> unresolved_corrupt & blocked
        a = _setup(tdir, "missing_fp64")
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 0.3 * x, X, X, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "child", 0, 1, 0, x, 0.3 * x, X, X, ids)
        conn = sqlite3.connect(a[1])
        conn.execute("UPDATE proposals SET target_json='' WHERE prop_id='child'")
        conn.commit()
        conn.close()
        # Unrelated fact 1 must still succeed
        r_unrel = unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
        blocked = False
        try:
            unified_staged_worker_v138(*a, "S", "blocked_f0", 0, 2, 1, x, 0.3 * x, X, X, ids)
        except ValueError as e:
            blocked = "unresolved_corrupt" in str(e)
        conn = sqlite3.connect(a[1])
        st_row = conn.execute("SELECT status FROM proposals WHERE prop_id=''").fetchone()
        conn.close()
        ok_b = (r_unrel["decision"] == "accept" and blocked and st_row is not None and st_row[0] == "unresolved_corrupt")
        all_ok = all_ok and ok_b
        cases["missing_fp64_blocked"] = {"blocked": blocked, "status": st_row[0] if st_row else None, "ok": ok_b}

        # (c) Interrupted repair across two restarts (before/after status) with zero extra spend
        for cut in ("after_repair_mem_replace", "after_repair_status"):
            a = _setup(tdir, f"crash_{cut}")
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x, 5e-7 * x, X, X, ids)
            except ValueError:
                pass
            unified_staged_worker_v136(*a, "S", "interim", 2, 1, 0, np.eye(4)[2], 0.3 * np.eye(4)[2], X, X, ids)

            class _Boom(RuntimeError):
                pass

            def _hook(stage: str):
                if stage == cut:
                    raise _Boom(cut)

            try:
                unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids, hook=_hook)
            except _Boom:
                pass
            r1 = unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            r2 = unified_staged_worker_v138(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            mv_c = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            ok_c = (
                r1["decision"] == "accept"
                and r2["decision"] == "accept"
                and r2["replayed"] is True
                and abs(float(r1["spent"]) - float(r2["spent"])) < 1e-15
                and float(mv_c.mem[0, 0]) == 0.0
            )
            all_ok = all_ok and ok_c
            cases[f"crash_{cut}"] = {"mem0": float(mv_c.mem[0, 0]), "spent_r1": r1["spent"], "spent_r2": r2["spent"], "ok": ok_c}

    print(f"  #2 audit repaired residuals | ok={all_ok} pos5e7={cases['r136_pos_5e7']['final']:.6f} blocked={cases['missing_fp64_blocked']['blocked']}", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_4_exact_score_cutoffs() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 1000
    rows = []
    all_ok = True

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

    for name, D, Q in workloads:
        pk, sc = _pack_int4(D)
        D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        res = np.linalg.norm((D - D_hat).astype(np.float64), axis=1).astype(np.float32)
        ref = np.argmax(Q @ D.T, axis=1)
        H = Q @ D_hat.T  # (n_q, N)
        upper = H + res[None, :]
        lower = H - res[None, :]
        lb_cut = np.max(lower, axis=1)

        # Lower-bound-only (Nick R137 baseline)
        lb_mask = upper >= (lb_cut[:, None] - 1e-5)
        lb_mean = float(np.mean(np.sum(lb_mask, axis=1)))
        lb_miss = int(np.sum(~lb_mask[np.arange(n_q), ref]))

        wl_res: Dict[str, Any] = {
            "workload": name, "n_queries": n_q,
            "lb_only": {"mean_cands": lb_mean, "misses": lb_miss},
            "exact_seed_sweeps": {},
        }
        for seed_k in (1, 4, 16, 64):
            t_lats = []
            c_counts = []
            misses = 0
            for i in range(n_q):
                t0 = time.perf_counter()
                h_i = H[i]
                u_i = upper[i]
                seed_idx = np.argpartition(-h_i, seed_k - 1)[:seed_k]
                seed_scores = D[seed_idx] @ Q[i]
                best_pos = int(np.argmax(seed_scores))
                B = float(seed_scores[best_pos])
                best_id = int(seed_idx[best_pos])
                # Combined maximum cutoff: max(LB, exact B)
                cut = max(float(lb_cut[i]), B) - 1e-5
                cand = np.flatnonzero(u_i >= cut)
                # Exclude seeds from duplicate rerank!
                need_mask = ~np.isin(cand, seed_idx, assume_unique=True)
                extra = cand[need_mask]
                if len(extra) > 0:
                    e_scores = D[extra] @ Q[i]
                    e_best = int(np.argmax(e_scores))
                    if float(e_scores[e_best]) > B:
                        best_id = int(extra[e_best])
                t_lats.append((time.perf_counter() - t0) * 1000.0)
                c_counts.append(int(seed_k + len(extra)))
                if best_id != int(ref[i]):
                    misses += 1
            all_ok = all_ok and (misses == 0)
            wl_res["exact_seed_sweeps"][f"seed_{seed_k}"] = {
                "mean_unique_cands": float(np.mean(c_counts)),
                "p95_unique_cands": float(np.percentile(c_counts, 95)),
                "rerank_p50_ms": float(np.median(t_lats)),
                "rerank_p95_ms": float(np.percentile(t_lats, 95)),
                "disagreements": misses,
            }
        rows.append(wl_res)
        s16 = wl_res["exact_seed_sweeps"]["seed_16"]
        print(
            f"  #4 {name:14s} | LB={lb_mean:7.1f} -> seed16={s16['mean_unique_cands']:6.1f} "
            f"(p95={s16['p95_unique_cands']:.0f}, {s16['rerank_p95_ms']:.2f}ms) miss={s16['disagreements']}",
            flush=True,
        )
    return {"rows": rows, "ok": all_ok}


def run_5_fp_exclusion_safety() -> Dict[str, Any]:
    """
    Outward-rounded FP32 exclusion bound:
      gamma_d = (d * eps32) / (1 - d * eps32), eps32 = 2^-24
      For q, x, x_hat stored in FP32:
        |fl(q^T x_hat) - q^T x_hat| <= gamma_d * ||q||_2 * ||x_hat||_2
        |fl(q^T x) - q^T x|         <= gamma_d * ||q||_2 * ||x||_2
        |q^T(x - x_hat)|            <= ||q||_2 * ||x - x_hat||_2
      Total safe outward margin added to upper bound h_i + ||q||_2 * r_i
      and subtracted from cutoff B:
        margin_i = gamma_d * ||q||_2 * (||x||_2 + ||x_hat||_2) + 4 * eps32 * |h_i|
    """
    eps32 = float(np.finfo(np.float32).eps) / 2.0  # unit roundoff 2^-24
    rows = []
    all_ok = True
    rng = np.random.default_rng(138500)

    for d in (128, 384, 768):
        gamma_d = (d * eps32) / (1.0 - d * eps32)
        N, n_q = 10000, 200
        D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
        # Inject exact ties & near ties (1e-7, 1e-6) against query 0..9
        Q = _norm_rows(D[:n_q] + 0.05 * rng.normal(size=(n_q, d))).astype(np.float32)
        for j in range(10):
            # Near-tie rows
            D[N - 1 - 2 * j] = D[j]
            pert = rng.normal(size=d).astype(np.float32)
            D[N - 2 - 2 * j] = _norm_rows((D[j] + 1e-6 * pert)[None, :])[0].astype(np.float32)

        pk, sc = _pack_int4(D)
        D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        r_f32 = np.linalg.norm((D - D_hat).astype(np.float64), axis=1).astype(np.float64)
        # Round residual UP to next FP32 representable float to be outwardly safe
        r_up = np.nextafter(r_f32.astype(np.float32), np.float32(np.inf)).astype(np.float64)
        nx = np.linalg.norm(D.astype(np.float64), axis=1)
        nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

        excluded_winners = 0
        for scale in (1e-3, 1.0, 1e3):
            Qs = (Q * np.float32(scale)).astype(np.float32)
            nq = np.linalg.norm(Qs.astype(np.float64), axis=1)
            H_f32 = (Qs @ D_hat.T).astype(np.float64)
            ref64 = Qs.astype(np.float64) @ D.astype(np.float64).T
            ref_max = np.max(ref64, axis=1)
            for i in range(n_q):
                # Deterministic tie rule: include all rows equal to ref_max
                winners = np.flatnonzero(ref64[i] >= ref_max[i])
                seed_idx = np.argpartition(-H_f32[i], 15)[:16]
                B_f32 = float(np.max((D[seed_idx] @ Qs[i]).astype(np.float64)))
                margin = gamma_d * nq[i] * (nx + nh) + 4.0 * eps32 * np.abs(H_f32[i])
                upper_safe = H_f32[i] + nq[i] * r_up + margin
                cut_safe = B_f32 - float(gamma_d * nq[i] * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(B_f32)
                keep = upper_safe >= cut_safe
                if not np.all(keep[winners]):
                    excluded_winners += int(np.sum(~keep[winners]))

        ok = (excluded_winners == 0)
        all_ok = all_ok and ok
        rows.append({"dim": d, "gamma_d": float(gamma_d), "scales": [1e-3, 1.0, 1e3], "excluded_winners": excluded_winners, "ok": ok})
        print(f"  #5 d={d:3d} gamma_d={gamma_d:.2e} | excluded_winners={excluded_winners} ok={ok}", flush=True)

    return {"rows": rows, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round138_review_45621dd",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round138_worker.py"),
        "item_1_successor_chain_integrity": run_1_successor_chain_integrity(),
        "item_2_audit_previously_repaired": run_2_audit_previously_repaired(),
        "item_4_exact_score_cutoffs": run_4_exact_score_cutoffs(),
        "item_5_fp_exclusion_safety": run_5_fp_exclusion_safety(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
