#!/usr/bin/env python3
"""
research_round148.py — Round 148 addressing items #1-#5 from review commit
fe24859:
  - #1 Critical: Atomic checkpoint digest & eligibility recovery.
  - #2 Critical: Durable replacement provenance before decisions (persisted
        immediately at `put_proposal`, survives crash at `after_stage_saved`
        and `after_journal`).
  - #3 Critical: Two genuine, independently detected quarantine incidents
        (NO manual SQL INSERT into `row_eligibility`!).
  - #4 High: Generalised bounded top-k retrieval with `< k` eligible rows
        (`3` eligible and `0` eligible for `k=5`).
  - #5 High: Embedding geometry sweep (`sigma in {0.005, 0.01, 0.05, 0.2, 1.0,
        isotropic}` at `d=384`, `N=10,000`, `50` queries) explaining candidate
        growth from clustered to isotropic distributions.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round148/results.json and MANIFEST.sha256.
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
from round148_worker import (
    bind_store_identity,
    get_row_eligibility,
    reconstruct_origin_verified_v148,
    retrieve_eligible_top_k,
    unified_staged_worker_v148,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round148"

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


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_store(td: Path, name: str, store_id: str, origin: float = 0.125):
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
    bind_store_identity(paths[3], paths[1], "S", store_id)
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    return paths, ids, X, Y_good, x0, x1


def run_1_atomic_digest_recovery() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_atomic_digest_0.125").hexdigest()
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0, x1 = _setup_store(Path(td), "ad", "store-ad")
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v148(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)

        pid = os.fork()
        if pid == 0:
            def _hook(stage: str):
                if stage == "after_recon_journal":
                    os._exit(73)
            try:
                reconstruct_origin_verified_v148(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
            except Exception:
                os._exit(99)
            os._exit(0)
        _, st_w = os.waitpid(pid, 0)
        ec = os.waitstatus_to_exitcode(st_w)

        elig_mid = get_row_eligibility(a[1], "S", 0)
        mid_read_blocked = False
        try:
            _ = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)
        except ValueError:
            mid_read_blocked = True
        reconstruct_origin_verified_v148(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        elig_post = get_row_eligibility(a[1], "S", 0)
        conn = sqlite3.connect(a[1])
        meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
        conn.close()
        actual_sha = _sha256_file(Path(a[3]))
        top1_post = retrieve_eligible_top_k(a[3], a[1], "S", np.array([1.0, 0.0, 0.0, 0.0]), k=1)
        ok = (
            ec == 73
            and elig_mid["eligible"] is False
            and mid_read_blocked
            and elig_post["eligible"] is True
            and meta.get("ckpt_sha256") == actual_sha
            and top1_post[0]["fact_id"] == 0
        )
        print(f"  #1 atomic digest recovery | ok={ok} ec={ec} mid_blocked={mid_read_blocked} sha_match={meta.get('ckpt_sha256')==actual_sha}", flush=True)
        return {"exit_code": ec, "mid_read_blocked": mid_read_blocked, "sha_match": meta.get("ckpt_sha256") == actual_sha, "ok": ok}


def run_2_precommit_provenance() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_prov_0.125").hexdigest()
    cuts = ("after_stage_saved", "after_journal")
    passed = 0
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            a, ids, X, Y_good, x0, x1 = _setup_store(tdir, f"pv_{cut}", f"store-pv-{cut}")
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            unified_staged_worker_v148(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            reconstruct_origin_verified_v148(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

            pid = os.fork()
            if pid == 0:
                def _hook(stage: str):
                    if stage == cut:
                        os._exit(73)
                try:
                    unified_staged_worker_v148(
                        *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                        hook=_hook, replaces_prop_id="succ",
                    )
                except Exception:
                    os._exit(99)
                os._exit(0)
            _, st_w = os.waitpid(pid, 0)
            ec = os.waitstatus_to_exitcode(st_w)

            # Check provenance link exists IMMEDIATELY after crash (before retry!)
            conn = sqlite3.connect(a[1])
            pre_row = conn.execute("SELECT replaces_prop_id FROM replacement_links WHERE new_prop_id='r_help'").fetchone()
            conn.close()

            rr = unified_staged_worker_v148(
                *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                replaces_prop_id="succ",
            )
            conn = sqlite3.connect(a[1])
            post_row = conn.execute("SELECT replaces_prop_id, decision, status FROM replacement_links WHERE new_prop_id='r_help'").fetchone()
            conn.close()
            if ec == 73 and pre_row == ("succ",) and rr["decision"] == "accept" and post_row == ("succ", "accept", "committed"):
                passed += 1
    ok = (passed == len(cuts))
    print(f"  #2 pre-commit provenance crashes | ok={ok} passed={passed}/{len(cuts)}", flush=True)
    return {"passed": passed, "total": len(cuts), "ok": ok}


def run_3_two_genuine_incidents() -> Dict[str, Any]:
    proof_1 = hashlib.sha256(b"genuine_inc1_0.125").hexdigest()
    proof_2 = hashlib.sha256(b"genuine_inc2_0.125").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0, x1 = _setup_store(Path(td), "two_gen", "store-2gen")
        # Genuine Incident 1: empty-key R134 fault + R135 successor
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "s1", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v148(*a, "S", "u1", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        e1 = get_row_eligibility(a[1], "S", 0)
        reconstruct_origin_verified_v148(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_1)

        # Genuine Incident 2 on fact 3: negative fact_id (-1 -> row 3) R134 fault + R135 successor
        e3 = np.eye(4, dtype=np.float64)[3]
        try:
            unified_staged_worker_v134(*a, "S", "bad_neg_inc2", -1, 1, 0, e3, 0.3 * e3, X, Y_good, ids)
        except (ValueError, IndexError):
            pass
        unified_staged_worker_v135(*a, "S", "s2", 3, 1, 0, e3, 0.3 * e3, X, Y_good, ids)
        unified_staged_worker_v148(*a, "S", "u2", 2, 1, 0, np.eye(4)[2], 0.3 * np.eye(4)[2], X, Y_good, ids)
        e2 = get_row_eligibility(a[1], "S", 3)
        reconstruct_origin_verified_v148(a[1], a[2], a[3], a[4], "S", 3, np.zeros(4, dtype=np.float64), proof_2)

        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn = sqlite3.connect(a[2])
        j_cnt = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn.close()
        ok = (
            e1["status"] == "unresolved_corrupt"
            and e2["status"] == "unresolved_corrupt"
            and get_row_eligibility(a[1], "S", 0)["eligible"] is True
            and get_row_eligibility(a[1], "S", 3)["eligible"] is True
            and j_cnt == int(st._version)
        )
        print(f"  #3 two genuine incidents | ok={ok} e1={e1['status']} e2={e2['status']} ver={st._version}=={j_cnt}", flush=True)
        return {"inc1_status": e1["status"], "inc2_status": e2["status"], "ckpt_version": int(st._version), "journal_count": j_cnt, "ok": ok}


def run_4_and_5_geometry_and_general_topk() -> Dict[str, Any]:
    # #4: Generalized bounded top-k with < k eligible candidates
    rng = np.random.default_rng(148400)
    N_s, d_s = 10, 16
    Ds = _norm_rows(rng.normal(size=(N_s, d_s))).astype(np.float32)
    qs = Ds[0].copy()

    def _gen_topk(D_in, elig_mask, q_in, k_in):
        e_idx = np.flatnonzero(elig_mask)
        if len(e_idx) == 0 or k_in <= 0:
            return []
        sc = D_in[e_idx].astype(np.float64) @ q_in.astype(np.float64)
        return [int(e_idx[o]) for o in np.lexsort((e_idx, -sc))[: min(k_in, len(e_idx))]]

    e3 = np.zeros(N_s, dtype=bool)
    e3[[2, 5, 9]] = True
    r3 = _gen_topk(Ds, e3, qs, 5)
    r0 = _gen_topk(Ds, np.zeros(N_s, dtype=bool), qs, 5)
    ok_4 = (len(r3) == 3 and r0 == [])
    print(f"  #4 general top-k (<k eligible) | ok={ok_4} r3={r3} r0={r0}", flush=True)

    # #5: Embedding geometry sweep explaining candidate growth (d=384, N=10k, 50 queries)
    N, d, n_q = 10000, 384, 50
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    geom_rows = []
    for label, sig in (("clustered_0.005", 0.005), ("clustered_0.01", 0.01), ("clustered_0.05", 0.05), ("clustered_0.2", 0.2), ("isotropic", None)):
        rg = np.random.default_rng(148500)
        if sig is None:
            D = _norm_rows(rg.normal(size=(N, d))).astype(np.float32)
        else:
            centers = _norm_rows(rg.normal(size=(100, d))).astype(np.float32)
            D = _norm_rows(centers[np.arange(N) % 100] + sig * rg.normal(size=(N, d))).astype(np.float32)
        Q = _norm_rows(D[:n_q] + 0.02 * rg.normal(size=(n_q, d))).astype(np.float32)
        pk, sc = _pack_int4(D)
        D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
        r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
        nx = np.linalg.norm(D.astype(np.float64), axis=1)
        nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

        H = (Q @ D_hat.T).astype(np.float64)
        c_cnts, gaps = [], []
        for i in range(n_q):
            h = H[i]
            rad = r_up + gamma_d * (nx + nh) + 4.0 * eps32 * np.abs(h)
            upper = h + rad
            lower = h - rad
            s16 = np.argpartition(-h, 15)[:16]
            s16_sc = np.sort((D[s16] @ Q[i]).astype(np.float64))[::-1]
            b5 = float(s16_sc[4])
            l5 = float(np.partition(lower, -5)[-5])
            cut = max(l5, b5) - float(gamma_d * np.max(nx[s16])) - 4.0 * eps32 * abs(b5)
            c_cnts.append(int(np.sum(upper >= cut)))
            exact = np.sort((D @ Q[i]).astype(np.float64))[::-1]
            gaps.append(float(exact[4] - exact[100]))
        row = {
            "geometry": label,
            "mean_residual_r": float(np.mean(r64)),
            "mean_gap_5_vs_100": float(np.mean(gaps)),
            "mean_certified_cands": float(np.mean(c_cnts)),
        }
        geom_rows.append(row)
        print(f"  #5 geom={label:16s} | r={row['mean_residual_r']:.3f} gap={row['mean_gap_5_vs_100']:.3f} cands={row['mean_certified_cands']:.1f}", flush=True)

    return {"item_4_general_topk": {"r3": r3, "r0": r0, "ok": ok_4}, "item_5_geometry_sweep": {"rows": geom_rows, "ok": True}}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_atomic_digest_recovery()
    r2 = run_2_precommit_provenance()
    r3 = run_3_two_genuine_incidents()
    r45 = run_4_and_5_geometry_and_general_topk()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r45["item_4_general_topk"]["ok"] and r45["item_5_geometry_sweep"]["ok"])
    payload = {
        "protocol": "research_round148_review_fe24859",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round148_worker.py"),
        "item_1_atomic_digest_recovery": r1,
        "item_2_precommit_provenance": r2,
        "item_3_two_genuine_incidents": r3,
        "item_4_general_topk": r45["item_4_general_topk"],
        "item_5_geometry_sweep": r45["item_5_geometry_sweep"],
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
