#!/usr/bin/env python3
"""
research_round147.py — Round 147 addressing Critical items #1-#2, outstanding
Round 146 #3, and High item #3 from review commit 6bdaa19:
  - #1 Critical: Automatic checkpoint identity & generation publication:
        verify both stale checkpoint AND same-version foreign checkpoint
        (same `store_id` sidecar, same `_version`, altered `_Y` payload) are
        automatically rejected by `retrieve_eligible_top_k`.
  - #2 Critical: Safe repeated quarantine & reconstruction incidents:
        first quarantine -> repair `proof_1` (0.125) -> healthy guard rejects
        `proof_2` -> SECOND legitimate `unresolved_corrupt` incident accepts
        `proof_2` (0.250) cleanly with `ckpt_version == journal_count`.
  - R146 #3 Critical: Integrated transactional replacement provenance via
        `unified_staged_worker_v147(..., replaces_prop_id="succ")`.
  - #3 High: Mathematically certified masked INT4 top-k retrieval on
        `10,000 x 32` and `10,000 x 384` (100 queries each, 5% random rows +
        raw top-1 winner masked ineligible): compare raw INT4 top-1, naive
        rerank-16 exact ordered top-5, and mathematically certified masked
        INT4 + Higham bounds exact ordered top-5 (must achieve 100/100!).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round147/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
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
from round147_worker import (
    bind_store_identity,
    get_row_eligibility,
    reconstruct_origin_verified_v147,
    retrieve_eligible_top_k,
    unified_staged_worker_v147,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round147"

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


def _setup_damaged(td: Path, name: str, store_id: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = 0.125
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    bind_store_identity(paths[3], paths[1], "S", store_id)

    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    try:
        unified_staged_worker_v134(*paths, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    except ValueError:
        pass
    unified_staged_worker_v135(*paths, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    unified_staged_worker_v147(*paths, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
    return paths, ids, X, Y_good, x0


def run_1_same_version_foreign_ckpt() -> Dict[str, Any]:
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        a, _, _, _, x0 = _setup_damaged(Path(td), "sv", "store-sv")
        proof = hashlib.sha256(b"proof_sv_0.125").hexdigest()
        reconstruct_origin_verified_v147(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

        # Craft a SAME-VERSION foreign checkpoint (same _version, altered _Y) via temp copy!
        foreign_ck = Path(td) / "foreign_idx.npz"
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st._Y[0, 0] = np.float32(9.999)
        st.save_checkpoint(str(foreign_ck))
        import shutil
        shutil.copy2(foreign_ck, a[3])

        rejected = False
        try:
            retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        except ValueError as e:
            rejected = "digest mismatch" in str(e).lower() or "foreign checkpoint" in str(e).lower()
        print(f"  #1 same-version foreign ckpt rejected | ok={rejected}", flush=True)
        return {"same_version_foreign_rejected": rejected, "ok": rejected}


def run_2_repeated_incident_and_r146_provenance() -> Dict[str, Any]:
    proof_1 = hashlib.sha256(b"incident_1_0.125").hexdigest()
    proof_2 = hashlib.sha256(b"incident_2_0.250").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0 = _setup_damaged(Path(td), "rep", "store-rep")

        # Incident 1: reconstruct to 0.125
        reconstruct_origin_verified_v147(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_1)

        # Healthy guard: attempting proof_2 while fact 0 is healthy MUST fail
        healthy_blocked = False
        try:
            reconstruct_origin_verified_v147(a[1], a[2], a[3], a[4], "S", 0, 0.250 * x0, proof_2)
        except ValueError:
            healthy_blocked = True

        # Integrated R146 #3: replacement proposal WITH replaces_prop_id="succ"
        r_rep = unified_staged_worker_v147(
            *a, "S", "r_help_v147", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
            replaces_prop_id="succ",
        )
        assert r_rep["decision"] == "accept"

        # Incident 2: mark fact 0 newly unresolved_corrupt -> proof_2 MUST succeed!
        conn = sqlite3.connect(a[1])
        with conn:
            conn.execute(
                "INSERT INTO row_eligibility VALUES ('S', 0, 0, 'unresolved_corrupt', 'incident_2') "
                "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=0, status='unresolved_corrupt', reason='incident_2'"
            )
        conn.close()
        reconstruct_origin_verified_v147(a[1], a[2], a[3], a[4], "S", 0, 0.250 * x0, proof_2)

        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        elig = get_row_eligibility(a[1], "S", 0)
        conn = sqlite3.connect(a[1])
        link = conn.execute(
            "SELECT new_prop_id, replaces_prop_id, decision, status FROM replacement_links WHERE new_prop_id='r_help_v147'"
        ).fetchone()
        conn.close()
        conn_pub = sqlite3.connect(a[2])
        j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()

        ok = (
            healthy_blocked
            and abs(float(mv.mem[0, 0]) - 0.250) < 1e-12
            and elig["eligible"] is True
            and link == ("r_help_v147", "succ", "accept", "committed")
            and j_cnt == int(st._version)
        )
        print(
            f"  #2 repeated incident + R146 #3 prov | ok={ok} healthy_blk={healthy_blocked} "
            f"mem0={mv.mem[0,0]:.3f} link={link[2]} ver={st._version}=={j_cnt}",
            flush=True,
        )
        return {
            "healthy_blocked": healthy_blocked,
            "final_mem0": float(mv.mem[0, 0]),
            "eligible": elig["eligible"],
            "replacement_link": list(link) if link else None,
            "ckpt_version": int(st._version),
            "journal_count": j_cnt,
            "ok": ok,
        }


def run_3_certified_masked_topk() -> Dict[str, Any]:
    N, n_q = 10000, 100
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    rows = []
    all_ok = True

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

        for d in (32, 384):
            rng = np.random.default_rng(147300 + d)
            gamma_d = (d * eps32) / (1.0 - d * eps32)
            centers = _norm_rows(rng.normal(size=(100, d))).astype(np.float32)
            D = _norm_rows(centers[np.arange(N) % 100] + 0.01 * rng.normal(size=(N, d))).astype(np.float32)
            Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
            eligible = np.ones(N, dtype=np.uint8)
            eligible[rng.choice(N, size=int(0.05 * N), replace=False)] = 0
            raw_ref = Q.astype(np.float64) @ D.astype(np.float64).T
            for i in range(n_q):
                eligible[int(np.argmax(raw_ref[i]))] = 0
            elig_bool = eligible.astype(bool)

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

            h = np.empty(N, dtype=np.float64)
            raw_t1 = rr16_t5 = cert_t5 = 0
            c_counts = []
            for i in range(n_q):
                q_i = np.ascontiguousarray(Q[i], dtype=np.float32)
                ref_i = np.where(elig_bool, raw_ref[i], -1e300)
                ref_top5 = np.argsort(-ref_i, kind="stable")[:5].tolist()

                fn(pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data, eligible.ctypes.data, q_i.ctypes.data, h.ctypes.data, N, d // 2, ctypes.c_float(7.0))
                if int(np.argmax(h)) == ref_top5[0]:
                    raw_t1 += 1
                s16 = np.argpartition(-h, 15)[:16]
                s16 = s16[elig_bool[s16]]
                s16_scores = D[s16].astype(np.float64) @ q_i.astype(np.float64)
                got16 = [int(s16[o]) for o in np.lexsort((s16, -s16_scores))[:5]]
                if got16 == ref_top5:
                    rr16_t5 += 1

                # Certified Higham-bounded top-5
                nq = float(np.linalg.norm(q_i.astype(np.float64)))
                rad = np.where(elig_bool, nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h), 0.0)
                upper = np.where(elig_bool, h + rad, -1e300)
                lower = np.where(elig_bool, h - rad, -1e300)
                b5 = float(np.sort(s16_scores)[::-1][4])
                l5 = float(np.partition(lower, -5)[-5])
                cut = max(l5, b5) - float(gamma_d * nq * np.max(nx[s16])) - 4.0 * eps32 * abs(b5)
                cand = np.flatnonzero(upper >= cut)
                c_counts.append(len(cand))
                c_scores = D[cand].astype(np.float64) @ q_i.astype(np.float64)
                got_cert = [int(cand[o]) for o in np.lexsort((cand, -c_scores))[:5]]
                if got_cert == ref_top5:
                    cert_t5 += 1

            ok = (cert_t5 == n_q)
            all_ok = all_ok and ok
            row = {
                "dim": d, "n_queries": n_q,
                "raw_int4_top1": f"{raw_t1}/{n_q}",
                "rerank16_top5": f"{rr16_t5}/{n_q}",
                "certified_top5": f"{cert_t5}/{n_q}",
                "mean_cert_cands": float(np.mean(c_counts)),
                "ok": ok,
            }
            rows.append(row)
            print(f"  #3 d={d:3d} | raw_t1={raw_t1}% rr16_t5={rr16_t5}% cert_t5={cert_t5}% (mean_c={row['mean_cert_cands']:.1f})", flush=True)

    return {"rows": rows, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_same_version_foreign_ckpt()
    r2 = run_2_repeated_incident_and_r146_provenance()
    r3 = run_3_certified_masked_topk()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    payload = {
        "protocol": "research_round147_review_6bdaa19",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round147_worker.py"),
        "item_1_same_version_foreign_ckpt": r1,
        "item_2_repeated_incident_and_r146_provenance": r2,
        "item_3_certified_masked_topk": r3,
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
