#!/usr/bin/env python3
"""
research_round254_part2_repeated_postcommit_recovery.py — Round 254 Part 2 (#8–#9)
referencing frozen `round241_worker.py`, `round254_worker.py`, and new `round254b_worker.py`.

Covers Round 253 items #8 and #9 from independent Windows review 2844ff1:
  - First REPRODUCES the newly discovered P0 defect in `v241`/`v254`:
      When `p1` crashes immediately after `pub.db` COMMIT (leaving
      `pending_op_digests_json={"p1": ...}` and `publications=[1,2]` with no
      `p1` receipt), a competing writer `p2` commits gen 3 WITHOUT recovering
      `p1`, permanently orphaning `p1`'s receipt (`['p0', 'p2']`).
  - Then VERIFIES the fix in `round254b_worker.py` (`unified_staged_worker_v254b`):
      1. Gen 1 (`p0`) clean commit.
      2. Gen 2 (`p1`) child subprocess `os._exit(77)` immediately after `pub.db` COMMIT.
      3. Competing writer `p2` under `v254b` fails closed with `pending_recovery_required`.
      4. Consecutive recovery interruption #1 (`os._exit(78)` after `stg.db` COMMIT).
      5. Clean recovery reconciles `p1`.
      6. Gen 3 (`p2`) child subprocess `os._exit(80)` immediately after `pub.db` COMMIT.
      7. Consecutive recovery interruption #2 (`os._exit(81)` after `stg.db` COMMIT).
      8. Clean recovery reconciles `p2`; idempotent replay returns `idempotent_noop=True`.
      9. Independent serial-history reconstruction (`_validate_storage_v252`) with
         100% pre-write independently derived `exp_requests`, `exp_op_shas`,
         `exp_payload_hashes`, `FROZEN_CHARGES`, and physical `exp_ckpt_shas`
         returns `ok=True`, while 2 negative controls are rejected.

Writes runs_v3/research_round254_part2_repeated_postcommit_recovery/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round241_worker as w241
import round254_worker as w254
import round254b_worker as w254b
from research_round158 import _setup_store
from research_round252_phaseA_49controls import (
    FROZEN_ALPHA,
    FROZEN_SESSION,
    FROZEN_STORE,
    _derive_op_sha,
    _validate_storage_v252,
)
from research_round253_part7_independent_49controls import _derive_policy_hash_prewrite

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round254_part2_repeated_postcommit_recovery"
OPS3 = ["p0", "p1", "p2"]
CHARGES3 = {op: FROZEN_ALPHA / float((j + 1) * (j + 2)) for j, op in enumerate(OPS3)}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


CHILD_DRIVER = r"""
import json, os, sqlite3, sys
import numpy as np

REPO = sys.argv[1]
sys.path.insert(0, REPO)
cfg = json.loads(sys.argv[2])

mode = cfg["mode"]
worker_ver = cfg.get("worker_ver", "v254b")
target_suffix = cfg.get("target_suffix", "")
exit_code = int(cfg.get("exit_code", 0))

_orig_connect = sqlite3.connect

class HookedConn(sqlite3.Connection):
    def __init__(self, *a, **kw):
        self._is_target = bool(target_suffix and len(a) > 0 and str(a[0]).endswith(target_suffix))
        super().__init__(*a, **kw)

    def _on_committed(self):
        if self._is_target and exit_code > 0:
            os._exit(exit_code)

    def commit(self):
        res = super().commit()
        self._on_committed()
        return res

    def execute(self, sql, *args):
        res = super().execute(sql, *args)
        if isinstance(sql, str) and sql.strip().upper().startswith("COMMIT"):
            self._on_committed()
        return res

def _patched_connect(*args, **kwargs):
    kwargs.setdefault("factory", HookedConn)
    return _orig_connect(*args, **kwargs)

if exit_code > 0:
    sqlite3.connect = _patched_connect

import round241_worker as w241
import round254_worker as w254
import round254b_worker as w254b

a = tuple(str(p) for p in cfg["a"])
arr_d = np.load(cfg["arrays_npz"])
X, Y, ids = arr_d["X"], arr_d["Y"], arr_d["ids"]

if mode == "publish":
    z0 = np.array(cfg["q_vec"], dtype=np.float64)
    delta = np.array(cfg["delta_vec"], dtype=np.float64)
    fn = w254b.unified_staged_worker_v254b if worker_ver == "v254b" else w254.unified_staged_worker_v254
    r = fn(
        *a,
        cfg["session_id"],
        cfg["op_id"],
        int(cfg["fact_id"]),
        int(cfg["target_rev"]),
        int(cfg["prev_rev"]),
        z0,
        delta,
        X,
        Y,
        ids,
        lock_timeout_s=float(cfg.get("lock_timeout_s", 2.0)),
        ckpt_version=int(cfg["ckpt_version"]),
    )
    print(json.dumps(r, default=str))
elif mode == "recover":
    r = w241.recover_and_reconcile_v241(
        a[1], a[3], journal_p=a[2], mem_p=None, lock_timeout_s=2.0
    )
    print(json.dumps(r, default=str))
else:
    raise ValueError(f"unknown mode: {mode}")
"""


def _run_child(cfg: Dict[str, Any]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", CHILD_DRIVER, str(REPO_ROOT), json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def _dump_json_last_line(stdout: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    assert lines, "no stdout lines from child"
    return json.loads(lines[-1])


def _precompute_expectations(X: np.ndarray, Y: np.ndarray, ids: np.ndarray):
    z0 = np.eye(4, dtype=np.float64)[0]
    zeros = np.zeros(4, dtype=np.float64)
    exp_requests: Dict[str, Dict[str, Any]] = {}
    exp_op_shas: Dict[str, str] = {}
    exp_payload_hashes: Dict[str, str] = {}
    deltas: Dict[str, np.ndarray] = {}
    for i, op in enumerate(OPS3):
        delta_vec = (0.2 + 0.1 * i) * z0
        deltas[op] = delta_vec
        cum_vec = delta_vec.copy()
        exp_requests[op] = {
            "fact_id": i, "target_rev": 1, "prev_rev": 0,
            "q_vec": z0, "m_base_vec": zeros, "delta_vec": delta_vec, "cum_target_vec": cum_vec,
        }
        exp_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, i, 1, 0, z0, delta_vec)
        exp_payload_hashes[op] = _derive_policy_hash_prewrite(
            FROZEN_SESSION, op, i, 0, 1, z0, zeros, cum_vec, X, Y, ids,
        )
    return z0, deltas, exp_requests, exp_op_shas, exp_payload_hashes


def _reproduce_v254_defect() -> Dict[str, Any]:
    """Reproduce the P0 competing-writer receipt-orphaning defect in v241/v254."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "repro_v254", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        arr_p = root / "arr.npz"
        np.savez(arr_p, X=X, Y=Y, ids=ids)
        z0, deltas, exp_requests, exp_op_shas, exp_payload_hashes = _precompute_expectations(X, Y, ids)
        exp_ckpt_shas: Dict[str, str] = {}

        r0 = w254.unified_staged_worker_v254(
            *a, FROZEN_SESSION, "p0", 0, 1, 0, z0, deltas["p0"], X, Y, ids,
            lock_timeout_s=2.0, ckpt_version=1,
        )
        assert r0["ok"] is True
        exp_ckpt_shas["p0"] = _sha256_file(ck_p)

        cp1 = _run_child({
            "mode": "publish", "worker_ver": "v254", "a": [str(p) for p in a],
            "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p1",
            "fact_id": 1, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p1"].tolist(), "ckpt_version": 2,
            "target_suffix": pub_p.name, "exit_code": 77,
        })
        assert cp1.returncode == 77
        exp_ckpt_shas["p1"] = _sha256_file(ck_p)

        # Competing writer p2 under v254 bypasses pending p1!
        cp_comp = _run_child({
            "mode": "publish", "worker_ver": "v254", "a": [str(p) for p in a],
            "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p2",
            "fact_id": 2, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "lock_timeout_s": 0.10, "exit_code": 0,
        })
        comp_res = _dump_json_last_line(cp_comp.stdout)
        exp_ckpt_shas["p2"] = _sha256_file(ck_p)

        r_rec = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)
        val = _validate_storage_v252(
            led_p, stg_p, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3,
            exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
        )
        return {
            "defect_reproduced": (comp_res.get("ok") is True and val["ok"] is False),
            "p2_competing_ok": comp_res.get("ok"),
            "recovery_reported_ok": r_rec.get("ok"),
            "recovery_reported_noop": r_rec.get("idempotent_noop"),
            "oracle_reasons": val.get("reasons", []),
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    repro = _reproduce_v254_defect()

    # Now verify round254b_worker.py fixes it completely under repeated post-COMMIT crashes
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r254p2_fix", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        arr_p = root / "arr.npz"
        np.savez(arr_p, X=X, Y=Y, ids=ids)
        a_strs = [str(p) for p in a]
        z0, deltas, exp_requests, exp_op_shas, exp_payload_hashes = _precompute_expectations(X, Y, ids)
        exp_ckpt_shas: Dict[str, str] = {}

        # 1) Gen 1 (p0): clean baseline
        r_p0 = w254b.unified_staged_worker_v254b(
            *a, FROZEN_SESSION, "p0", 0, 1, 0, z0, deltas["p0"], X, Y, ids,
            lock_timeout_s=2.0, ckpt_version=1,
        )
        assert r_p0["ok"] is True, r_p0
        exp_ckpt_shas["p0"] = _sha256_file(ck_p)

        # 2) Gen 2 (p1): post-COMMIT exit immediately after pub.db COMMIT (77)
        cp_p1_crash = _run_child({
            "mode": "publish", "worker_ver": "v254b", "a": a_strs,
            "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p1",
            "fact_id": 1, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p1"].tolist(), "ckpt_version": 2,
            "target_suffix": pub_p.name, "exit_code": 77,
        })
        assert cp_p1_crash.returncode == 77
        exp_ckpt_shas["p1"] = _sha256_file(ck_p)

        # 3) Competing writer p2 under v254b MUST fail closed!
        cp_comp = _run_child({
            "mode": "publish", "worker_ver": "v254b", "a": a_strs,
            "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p2",
            "fact_id": 2, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "lock_timeout_s": 0.10, "exit_code": 0,
        })
        assert cp_comp.returncode == 0, cp_comp.stderr
        comp_res = _dump_json_last_line(cp_comp.stdout)
        comp_blocked_safely = (
            comp_res.get("ok") is False
            and comp_res.get("reason") == "pending_recovery_required"
            and comp_res.get("committed") is False
            and comp_res.get("mutated") is False
        )

        # 4) Consecutive recovery interruption #1 after stg.db COMMIT (78)
        cp_rec1_crash = _run_child({
            "mode": "recover", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "target_suffix": stg_p.name, "exit_code": 78,
        })
        assert cp_rec1_crash.returncode == 78

        # 5) Clean recovery reconciles p1
        r_rec1 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)
        assert r_rec1["ok"] is True, r_rec1

        # 6) Gen 3 (p2): post-COMMIT exit immediately after pub.db COMMIT (80)
        cp_p2_crash = _run_child({
            "mode": "publish", "worker_ver": "v254b", "a": a_strs,
            "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p2",
            "fact_id": 2, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "target_suffix": pub_p.name, "exit_code": 80,
        })
        assert cp_p2_crash.returncode == 80
        exp_ckpt_shas["p2"] = _sha256_file(ck_p)

        # 7) Consecutive recovery interruption #2 after stg.db COMMIT (81)
        cp_rec2_crash = _run_child({
            "mode": "recover", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "target_suffix": stg_p.name, "exit_code": 81,
        })
        assert cp_rec2_crash.returncode == 81

        # 8) Clean recovery reconciles p2 + idempotent replay
        r_rec2 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)
        assert r_rec2["ok"] is True, r_rec2
        r_idem = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)
        assert r_idem["ok"] is True and r_idem.get("idempotent_noop") is True, r_idem

        # 9) Independent serial-history reconstruction (#9)
        val_pos = _validate_storage_v252(
            led_p, stg_p, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3,
            exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
        )

        # Negative control 1: corrupt p1 receipt gen -> 99
        stg_bad_gen = root / "stg_bad_gen.db"
        shutil.copy2(stg_p, stg_bad_gen)
        c = sqlite3.connect(str(stg_bad_gen))
        la = json.loads(w241._read_store_meta_rw(c)["op_ledger_json"])
        la["p1"]["ckpt_version"] = 99
        blob = json.dumps(la, sort_keys=True)
        c.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (blob,))
        c.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (blob,))
        c.commit()
        c.close()
        val_neg_gen = _validate_storage_v252(
            led_p, stg_bad_gen, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3,
            exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
        )

        # Negative control 2: delete p2 proposal
        stg_del_p2 = root / "stg_del_p2.db"
        shutil.copy2(stg_p, stg_del_p2)
        c = sqlite3.connect(str(stg_del_p2))
        c.execute("DELETE FROM proposals WHERE prop_id='p2'")
        c.commit()
        c.close()
        val_neg_prop = _validate_storage_v252(
            led_p, stg_del_p2, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3,
            exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
        )

    all_ok = (
        repro["defect_reproduced"] is True
        and comp_blocked_safely is True
        and cp_p1_crash.returncode == 77
        and cp_rec1_crash.returncode == 78
        and cp_p2_crash.returncode == 80
        and cp_rec2_crash.returncode == 81
        and r_idem.get("idempotent_noop") is True
        and val_pos["ok"] is True
        and val_neg_gen["ok"] is False
        and val_neg_prop["ok"] is False
    )

    out = {
        "round": "254_part2_repeated_postcommit_recovery",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "worker_v254_sha256": _sha256_file(REPO_ROOT / "round254_worker.py"),
        "worker_v254b_sha256": _sha256_file(REPO_ROOT / "round254b_worker.py"),
        "sqlite_version": sqlite3.sqlite_version,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "v254_defect_reproduction": repro,
        "v254b_fix_verification": {
            "p1_postcommit_crash_exit": cp_p1_crash.returncode,
            "competing_writer_blocked_safely": comp_blocked_safely,
            "competing_writer_reason": comp_res.get("reason"),
            "competing_writer_pending_other": comp_res.get("pending_other"),
            "competing_writer_missing_receipts": comp_res.get("missing_receipts"),
            "recovery_1_crash_exit": cp_rec1_crash.returncode,
            "p2_postcommit_crash_exit": cp_p2_crash.returncode,
            "recovery_2_crash_exit": cp_rec2_crash.returncode,
            "idempotent_replay_noop": r_idem.get("idempotent_noop"),
            "serial_history_validation": val_pos,
            "negative_control_receipt_gen99_rejected": val_neg_gen["ok"] is False,
            "negative_control_deleted_p2_rejected": val_neg_prop["ok"] is False,
        },
        "all_ok": all_ok,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
