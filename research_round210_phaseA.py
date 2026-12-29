#!/usr/bin/env python3
"""
research_round210_phaseA.py — Round 210 Phase A (#1-#7, review baseline 6941869):
  Reuses FROZEN `round210_worker.py`:
    - #1 Atomic snapshot consistency (gen 1 reader vs concurrent gen 2 writer):
         zero mixed-generation responses!
    - #2 Mandatory cross-store checkpoint binding: swapping BOTH checkpoint +
         sidecar bundles between equal-generation store-A & store-B in BOTH
         directions (with and without external digest) -> 100% refused!
    - #3 Idempotent publication: identical retry with explicit original, auto
         (`None`), and next version -> `idempotent_replay=True`, ZERO version or
         proposal advancement! Conflicting payload -> `idempotency_conflict`!
    - #4 Pending checkpoint intent recovery (`before_ckpt_meta`): recovers cleanly,
         second recovery is idempotent no-op, unrelated corruption refused!
    - #7 Strict bool/fractional gen/mv rejection + current vs historical membership!

Writes runs_v3/research_round210_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round210_worker import (
    AuthBoundCompactCacheV210,
    _file_sha256,
    publish_membership_snapshot_v179,
    recover_pending_intent_v210,
    unified_staged_worker_v210,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round210_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(32))
    dorm = set(range(32, n_facts))
    cache = AuthBoundCompactCacheV210()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r210_a", "store-A", origin=0.0, n_facts=n_facts)
        b, ids_b, Xb, Yb, *_ = _setup_store(root, "r210_b", "store-B", origin=0.0, n_facts=n_facts)
        r_a1 = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        r_b1 = unified_staged_worker_v210(*b, "S", "pb0", 2, 1, 0, z0, 0.75 * z0, Xb, Yb, ids_b, ckpt_version=1)
        assert r_a1["ok"] and r_b1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        update_eligibility_atomic_v166(b[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-A", "S", 1, act, dorm)
        publish_membership_snapshot_v179(b[1], "store-B", "S", 1, act, dorm)
        sha_a1 = r_a1["ckpt_sha256"]

        # #2 Cross-store checkpoint + sidecar swap in both directions (no external digest AND with digest)
        swap_b_to_a = cache.query_atomic_snapshot_v210(b[3], a[1], qv, "S", 7, 3, "store-A", 1, 1)
        swap_a_to_b = cache.query_atomic_snapshot_v210(a[3], b[1], qv, "S", 7, 3, "store-B", 1, 1)
        swap_b_to_a_pin = cache.query_atomic_snapshot_v210(b[3], a[1], qv, "S", 7, 3, "store-A", 1, 1, expected_ckpt_sha256=sha_a1)
        legit_a = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 1, 1)
        p2_ok = (
            swap_b_to_a["reason"] == "cross_store_checkpoint_mismatch" and swap_b_to_a["comb"] == []
            and swap_a_to_b["reason"] == "cross_store_checkpoint_mismatch" and swap_a_to_b["comb"] == []
            and swap_b_to_a_pin["reason"] == "ckpt_digest_mismatch" and swap_b_to_a_pin["comb"] == []
            and legit_a["reason"] is None and validate_response_schema_v208(legit_a)["ok"]
        )

        # #3 Idempotent replay under explicit, auto, and next version + conflict rejection
        rep_orig = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        rep_auto = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=None)
        rep_next = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=2)
        rep_conf = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.99 * z0, Xa, Ya, ids_a, ckpt_version=2)
        p3_ok = (
            rep_orig.get("idempotent_replay") is True and rep_orig["mutated"] is False
            and rep_auto.get("idempotent_replay") is True and rep_auto["mutated"] is False
            and rep_next.get("idempotent_replay") is True and rep_next["mutated"] is False
            and rep_conf["ok"] is False and rep_conf["reason"] == "idempotency_conflict"
        )

        # #1 Atomic snapshot consistency under concurrent gen 2 writer (zero mixed-gen responses)
        mixed = 0
        def _writer() -> None:
            unified_staged_worker_v210(*a, "S", "p1_gen2", 2, 2, 1, z0, 0.65 * z0, Xa, Ya, ids_a, ckpt_version=2)
        tw = threading.Thread(target=_writer)
        tw.start()
        for _ in range(50):
            resp = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 1, 1, expected_ckpt_sha256=sha_a1)
            if resp["reason"] is None:
                if resp["gen"] != 1 or resp["ckpt_sha256"] != sha_a1:
                    mixed += 1
        tw.join(timeout=5.0)
        p1_ok = (mixed == 0)

        # #7 Strict bool/float rejection + current vs historical membership semantics
        publish_membership_snapshot_v179(a[1], "store-A", "S", 2, set(range(16)), set(range(16, n_facts)))
        r_bool_g = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", True, 2)
        r_flt_g = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 2.0, 2)
        r_bool_m = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 2, True)
        r_flt_m = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 2.5)
        r_obs_cur = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 1, read_mode="current")
        r_hist_ok = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 1, read_mode="historical")
        p7_ok = (
            r_bool_g["reason"] == "invalid_expected_gen"
            and r_flt_g["reason"] == "invalid_expected_gen"
            and r_bool_m["reason"] == "invalid_expected_mv"
            and r_flt_m["reason"] == "invalid_expected_mv"
            and r_obs_cur["reason"] == "obsolete_membership_version"
            and r_hist_ok["reason"] is None and r_hist_ok["mv"] == 1
        )

        # #4 Pending checkpoint intent recovery (`before_ckpt_meta`) + unrelated corruption control
        c_dir = root / "intent_test"; c_dir.mkdir()
        ck_c = c_dir / "idx.npz"
        ck_c.write_bytes(b"v2-bytes-after-replace")
        sha_v2 = _file_sha256(ck_c)
        meta_c = Path(str(ck_c) + ".meta.json")
        meta_c.write_text(json.dumps({"ckpt_version": 1, "ckpt_sha256": "1" * 64}), encoding="utf-8")
        stg_c = c_dir / "stage.sqlite"
        conn = sqlite3.connect(str(stg_c))
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO store_meta VALUES ('store_id', 'store-I')")
        conn.execute("INSERT INTO store_meta VALUES ('session_id', 'S')")
        conn.execute("INSERT INTO store_meta VALUES ('ckpt_version', '1')")
        conn.execute("CREATE TABLE pending_ckpt_intents (id INT PRIMARY KEY, op_id TEXT, next_ver INT, next_sha TEXT)")
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'op_v2', 2, ?)", (sha_v2,))
        conn.commit(); conn.close()

        rec1 = recover_pending_intent_v210(stg_c, ck_c)
        rec2 = recover_pending_intent_v210(stg_c, ck_c)
        # Unrelated corruption control
        ck_c.write_bytes(b"corrupted-unrelated-bytes")
        rec_bad = recover_pending_intent_v210(stg_c, ck_c)
        p4_ok = (
            rec1["ok"] is True and rec1.get("recovered") is True and rec1["ckpt_version"] == 2
            and rec2["ok"] is True and rec2.get("idempotent_noop") is True
            and rec_bad["ok"] is False and rec_bad["reason"] == "unrelated_checkpoint_corruption"
        )

    all_ok = all((p1_ok, p2_ok, p3_ok, p4_ok, p7_ok))
    payload = {
        "round": "210_phaseA",
        "commit": _git_head(),
        "review_commit": "6941869",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round210_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_atomic_snapshot": {"mixed_gen_responses": mixed, "ok": bool(p1_ok)},
        "item2_cross_store_binding": {"ok": bool(p2_ok)},
        "item3_idempotent_publication": {"ok": bool(p3_ok)},
        "item4_pending_intent_recovery": {"rec1_recovered": rec1.get("recovered"), "rec2_noop": rec2.get("idempotent_noop"), "bad_reason": rec_bad["reason"], "ok": bool(p4_ok)},
        "item7_strict_schema_and_mode": {"obs_cur_reason": r_obs_cur["reason"], "hist_reason": r_hist_ok["reason"], "ok": bool(p7_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R210A ok={all_ok} #1_mixed={mixed} #2={p2_ok} #3={p3_ok} #4={p4_ok} #7={p7_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
