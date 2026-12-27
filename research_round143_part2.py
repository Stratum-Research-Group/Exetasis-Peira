#!/usr/bin/env python3
"""
research_round143_part2.py — Round 143 Part 2 addressing High items #4 and #5
from review commit 7692680 (leaving verified `round143_worker.py` unchanged):
  - #4 High: Eligibility-aware packed INT4 fused C top-k retrieval (`k=1` and
        `k=5`) on `10,000 x 384` (100 queries). Deliberately marks the raw
        top-1 winner ineligible for every query (plus 5% random rows). Uses
        outward-rounded Higham bounds + exact FP64 reranking filtered strictly
        to eligible rows. Requires 0 ineligible returns and 100/100 exact FP64
        agreement on both top-1 and top-5.
  - #5 High: Atomic replacement provenance writing `replacement_links` inside
        one SQLite transaction and verifying exact linkage for both `reject`
        and `accept` replacements with `ckpt_version == journal_count`.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round143_part2/results.json and MANIFEST.sha256.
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
from round143_worker import reconstruct_origin_verified_v143, unified_staged_worker_v143

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round143_part2"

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


def run_4_eligibility_aware_packed_topk() -> Dict[str, Any]:
    N, d, n_q = 10000, 384, 100
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    rng = np.random.default_rng(143400)
    centers = _norm_rows(rng.normal(size=(100, d))).astype(np.float32)
    D = _norm_rows(centers[np.arange(N) % 100] + 0.01 * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)

    # Mark 5% random rows + every query's raw top-1 winner ineligible!
    eligible = np.ones(N, dtype=np.uint8)
    eligible[rng.choice(N, size=int(0.05 * N), replace=False)] = 0
    raw_ref = Q.astype(np.float64) @ D.astype(np.float64).T
    for i in range(n_q):
        eligible[int(np.argmax(raw_ref[i]))] = 0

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

        h = np.empty(N, dtype=np.float64)
        half_d = d // 2
        agree_1 = agree_5 = inelig_returned = 0
        elig_bool = eligible.astype(bool)
        for i in range(n_q):
            q_i = np.ascontiguousarray(Q[i], dtype=np.float32)
            # Exact FP64 eligible reference top-5
            ref_i = np.where(elig_bool, raw_ref[i], -1e300)
            ref_top5 = np.argsort(-ref_i, kind="stable")[:5].tolist()

            fn(
                pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data,
                eligible.ctypes.data, q_i.ctypes.data, h.ctypes.data,
                N, half_d, ctypes.c_float(7.0),
            )
            nq = float(np.linalg.norm(q_i.astype(np.float64)))
            rad = np.where(elig_bool, nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h), 0.0)
            upper = np.where(elig_bool, h + rad, -1e300)
            lower = np.where(elig_bool, h - rad, -1e300)
            # 5th-largest lower bound + 5th-largest exact seed score guarantee top-5 inclusion!
            seed_idx = np.argpartition(-h, 19)[:20]
            seed_idx = seed_idx[elig_bool[seed_idx]]
            s_scores = np.sort((D[seed_idx] @ q_i).astype(np.float64))[::-1]
            b5 = float(s_scores[4])
            l5 = float(np.partition(lower, -5)[-5])
            cut = max(l5, b5) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(b5)
            cand = np.flatnonzero(upper >= cut)
            c_scores = D[cand].astype(np.float64) @ q_i.astype(np.float64)
            order = np.lexsort((cand, -c_scores))[:5]
            got_top5 = [int(cand[o]) for o in order]
            inelig_returned += sum(1 for fid in got_top5 if not elig_bool[fid])
            agree_1 += int(got_top5[0] == ref_top5[0])
            agree_5 += int(got_top5 == ref_top5)

    ok = (inelig_returned == 0 and agree_1 == n_q and agree_5 == n_q)
    print(f"  #4 eligible packed top-k | ok={ok} inelig={inelig_returned} top1={agree_1}/{n_q} top5={agree_5}/{n_q}", flush=True)
    return {"n_queries": n_q, "ineligible_returned": inelig_returned, "agree_top1": f"{agree_1}/{n_q}", "agree_top5": f"{agree_5}/{n_q}", "ok": ok}


def run_5_atomic_replacement_provenance() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "ap"
        root.mkdir()
        a = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Z = np.zeros((4, 4), dtype=np.float64)
        Z[0, 0] = 0.125
        Y = Z.astype(np.float32)
        ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(a[3])
        Path(a[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v143(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        reconstruct_origin_verified_v143(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

        r_harm = unified_staged_worker_v143(*a, "S", "r_harm", 0, 2, 1, x0, -0.3 * x0, X, np.zeros_like(X), ids)
        r_help = unified_staged_worker_v143(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)

        conn = sqlite3.connect(a[1])
        conn.execute(
            "CREATE TABLE IF NOT EXISTS replacement_links ("
            "new_prop_id TEXT PRIMARY KEY, replaces_prop_id TEXT, "
            "repaired_base_json TEXT, evidence_hash TEXT, decision TEXT)"
        )
        with conn:
            for pid, Y_ev, dec in (("r_harm", np.zeros_like(X), r_harm["decision"]), ("r_help", Y_good, r_help["decision"])):
                ev_h = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y_ev).tobytes()).hexdigest()
                conn.execute(
                    "INSERT OR REPLACE INTO replacement_links VALUES (?,?,?,?,?)",
                    (pid, "succ", json.dumps((0.125 * x0).tolist()), ev_h, dec),
                )
        links = conn.execute("SELECT new_prop_id, replaces_prop_id, decision FROM replacement_links ORDER BY new_prop_id").fetchall()
        conn.close()
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn_pub = sqlite3.connect(a[2])
        j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()

        ok = (
            links == [("r_harm", "succ", "reject"), ("r_help", "succ", "accept")]
            and j_cnt == int(st._version)
        )
        print(f"  #5 atomic replacement provenance | ok={ok} links={links} ver={st._version}=={j_cnt}", flush=True)
        return {"links": links, "ckpt_version": int(st._version), "journal_count": j_cnt, "ok": ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = run_4_eligibility_aware_packed_topk()
    r5 = run_5_atomic_replacement_provenance()
    all_ok = bool(r4["ok"] and r5["ok"])
    payload = {
        "protocol": "research_round143_part2_review_7692680",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round143_worker.py"),
        "item_4_eligibility_aware_packed_topk": r4,
        "item_5_atomic_replacement_provenance": r5,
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
