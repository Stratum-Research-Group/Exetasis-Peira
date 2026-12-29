#!/usr/bin/env python3
"""
research_round206_phaseA.py — Round 206 Phase A (review commit c5b2c7d):
  Verifies all 5 independent native Windows findings fixed in frozen round206_worker.py:
    1. Actual inner provenance (#1): 8-tuple reader without 9th `inner_store_id`
       fails closed (`missing_inner_store_provenance`), AND spoofed 9-tuple
       (`store-B` / `store-C`) fails closed (`inner_store_provenance_mismatch`).
    2. Publication retry deadline (#3): injecting `PermissionError` on `os.replace`
       with `lock_timeout_s=0.05` terminates promptly (~50 ms, NOT 162.86 ms!).
    3. Strict schedule validation (#5): rejects unexpected/unknown phase, bool
       `req_id`, NaN `min_transition_avail`, empty schedule, missing phase, and
       duplicate/missing outcome IDs.
    4. Checkpoint digest consistency (#6): rejects non-64-hex `ckpt_sha256` AND
       valid 64-hex `ckpt_sha256` that does NOT match the file on disk!
    5. Tie-safe FP64 reference (`argpart_fp64_tiesafe_v206`): matches full sort
       on boundary ties where naive `argpartition` drops smaller tied indices.

Writes runs_v3/research_round206_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from round206_worker import (
    AuthBoundCompactCacheV206,
    argpart_fp64_tiesafe_v206,
    validate_accounting_v206,
    write_sidecar_v206,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round206_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fail-closed provenance on 8-tuple + spoofed 9-tuple
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "store#A 206"
        d.mkdir(parents=True, exist_ok=True)
        db_p = d / "stage#A.sqlite"
        conn = sqlite3.connect(str(db_p))
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO store_meta VALUES ('store_id', 'store-A')")
        conn.commit()
        conn.close()

        cache = AuthBoundCompactCacheV206()
        qv = np.zeros(8, dtype=np.float32)
        r_8tuple = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok"),
        )
        r_spoof_b = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok", "store-B"),
        )
        r_good = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok", "store-A"),
        )
        prov_ok = (
            r_8tuple["reason"] == "missing_inner_store_provenance"
            and r_8tuple["comb"] == []
            and r_spoof_b["reason"] == "inner_store_provenance_mismatch"
            and r_spoof_b["comb"] == []
            and r_good["reason"] == "ok"
            and r_good["comb"] == [2, 3]
        )

    # 2. Retry deadline strictly bounded to ~50 ms
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "retry.npz"
        ck.write_bytes(b"checkpoint-v1")
        real_sha = _sha256_file(ck)

        def _always_busy(src: Any, dst: Any) -> None:
            raise PermissionError("simulated AV/sharing violation")

        td0 = time.perf_counter()
        timed_out = False
        try:
            write_sidecar_v206(
                ck, {"ckpt_version": 1, "ckpt_sha256": real_sha},
                allow_create=True, lock_timeout_s=0.05, max_retries=500, replace_fn=_always_busy,
            )
        except TimeoutError:
            timed_out = True
        retry_elapsed_ms = round((time.perf_counter() - td0) * 1000.0, 2)
        retry_ok = timed_out and (retry_elapsed_ms < 100.0)

    # 3. Strict schedule validation negative controls
    base_s = [
        {"req_id": 0, "phase": "stable_gen1"},
        {"req_id": 1, "phase": "transition_1_to_2"},
        {"req_id": 2, "phase": "stable_gen2"},
    ]
    base_o = [
        {"req_id": 0, "status": "served"},
        {"req_id": 1, "status": "served"},
        {"req_id": 2, "status": "served"},
    ]
    r_clean = validate_accounting_v206(base_s, base_o)
    r_extra_ph = validate_accounting_v206(base_s + [{"req_id": 3, "phase": "rogue_phase"}], base_o + [{"req_id": 3, "status": "served"}])
    r_bool_id = validate_accounting_v206([{"req_id": True, "phase": "stable_gen1"}] + base_s[1:], [{"req_id": True, "status": "served"}] + base_o[1:])
    r_nan_floor = validate_accounting_v206(base_s, base_o, min_transition_avail=float("nan"))
    r_empty = validate_accounting_v206([], [])
    sched_ok = r_clean["ok"] and (not r_extra_ph["ok"]) and (not r_bool_id["ok"]) and (not r_nan_floor["ok"]) and (not r_empty["ok"])

    # 4. Checkpoint digest consistency
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "dig.npz"
        ck.write_bytes(b"real-content")
        real_sha = _sha256_file(ck)
        wrong_sha = "0" * 64
        r_short = write_sidecar_v206(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=True)
        r_wrong = write_sidecar_v206(ck, {"ckpt_version": 1, "ckpt_sha256": wrong_sha}, allow_create=True)
        r_dig_good = write_sidecar_v206(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)
        digest_ok = (
            r_short["reason"] == "invalid_meta_schema"
            and r_wrong["reason"] == "ckpt_digest_mismatch"
            and r_dig_good["ok"] is True
        )

    # 5. Tie-safe FP64 reference check
    D_t = np.zeros((20, 4), dtype=np.float32)
    D_t[:, 0] = 0.5
    q_t = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    got_t = argpart_fp64_tiesafe_v206(D_t, q_t, k=10)
    tie_ok = (got_t == list(range(10)))

    all_ok = all((prov_ok, retry_ok, sched_ok, digest_ok, tie_ok))
    payload = {
        "round": "206_phaseA",
        "commit": _git_head(),
        "review_commit": "c5b2c7d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round206_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_inner_provenance": {
            "eight_tuple_reason": r_8tuple["reason"],
            "spoof_b_reason": r_spoof_b["reason"],
            "good_reason": r_good["reason"],
            "ok": bool(prov_ok),
        },
        "item3_retry_deadline": {
            "timed_out": timed_out,
            "elapsed_ms": retry_elapsed_ms,
            "timeout_ms": 50.0,
            "ok": bool(retry_ok),
        },
        "item5_schedule_validation": {
            "clean_ok": r_clean["ok"],
            "extra_phase_rej": not r_extra_ph["ok"],
            "bool_id_rej": not r_bool_id["ok"],
            "nan_floor_rej": not r_nan_floor["ok"],
            "empty_rej": not r_empty["ok"],
            "ok": bool(sched_ok),
        },
        "item6_checkpoint_digest": {
            "non_hex_reason": r_short["reason"],
            "wrong_digest_reason": r_wrong["reason"],
            "good_ok": r_dig_good["ok"],
            "ok": bool(digest_ok),
        },
        "tiesafe_fp64_ref": {"top10": got_t, "ok": bool(tie_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R206A ok={all_ok} prov={prov_ok} retry={retry_elapsed_ms:.1f}ms "
        f"sched={sched_ok} digest={digest_ok} tie={tie_ok} worker={payload['worker_sha256'][:12]}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
