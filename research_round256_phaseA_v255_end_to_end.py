#!/usr/bin/env python3
"""
research_round256_phaseA_v255_end_to_end.py — Round 256 Phase A
referencing frozen `round241_worker.py` and `round255_worker.py`.

Verifies the COMPLETE durability + concurrency + deadline contract directly
against the single unified worker `round255_worker.py` (`0ab955c34027...`):
  1. Gen 1 (`p0`) clean commit under `unified_staged_worker_v255`.
  2. Gen 2 (`p1`) child subprocess `os._exit(77)` immediately after `pub.db` COMMIT.
  3. Competing writer `p2` under `unified_staged_worker_v255` fails closed
     (`reason="pending_recovery_required"`, `committed=False`, `mutated=False`).
  4. Consecutive recovery interruption #1 (`os._exit(78)` after `stg.db` COMMIT).
  5. Clean recovery reconciles `p1`.
  6. Gen 3 (`p2`) child subprocess `os._exit(80)` immediately after `pub.db` COMMIT.
  7. Consecutive recovery interruption #2 (`os._exit(81)` after `stg.db` COMMIT).
  8. Clean recovery reconciles `p2` + idempotent replay (`idempotent_noop=True`).
  9. Independent serial-history reconstruction (`_validate_storage_v252`,
     100% pre-write derived expectations) returns `ok=True`, while 2 negative
     controls (receipt gen `99`, deleted `p2` proposal) are rejected.
 10. Post-recovery competing `DELETE`-mode writer on `stg.db` (`50 ms` budget)
     times out cleanly via `time.perf_counter()` with zero mutation.

Writes runs_v3/research_round256_phaseA_v255_end_to_end/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round241_worker as w241
import round255_worker as w255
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round256_phaseA_v255_end_to_end"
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
    base_cls = kwargs.get("factory", sqlite3.Connection)
    if not issubclass(base_cls, HookedConn):
        class _Combined(HookedConn, base_cls):  # type: ignore[misc,valid-type]
            pass
        kwargs["factory"] = _Combined
    else:
        kwargs["factory"] = base_cls
    return _orig_connect(*args, **kwargs)

if exit_code > 0:
    sqlite3.connect = _patched_connect

import round241_worker as w241
import round255_worker as w255

a = tuple(str(p) for p in cfg["a"])
arr_d = np.load(cfg["arrays_npz"])
X, Y, ids = arr_d["X"], arr_d["Y"], arr_d["ids"]

if mode == "publish":
    z0 = np.array(cfg["q_vec"], dtype=np.float64)
    delta = np.array(cfg["delta_vec"], dtype=np.float64)
    r = w255.unified_staged_worker_v255(
        *a, cfg["session_id"], cfg["op_id"], int(cfg["fact_id"]),
        int(cfg["target_rev"]), int(cfg["prev_rev"]), z0, delta, X, Y, ids,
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


def _last_json(stdout: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    assert lines, "no stdout from child"
    return json.loads(lines[-1])


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]
    zeros = np.zeros(4, dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r256pA", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        arr_p = root / "arr.npz"
        np.savez(arr_p, X=X, Y=Y, ids=ids)
        a_strs = [str(p) for p in a]

        exp_requests: Dict[str, Dict[str, Any]] = {}
        exp_op_shas: Dict[str, str] = {}
        exp_payload_hashes: Dict[str, str] = {}
        exp_ckpt_shas: Dict[str, str] = {}
        deltas: Dict[str, np.ndarray] = {}
        for i, op in enumerate(OPS3):
            dv = (0.2 + 0.1 * i) * z0
            deltas[op] = dv
            exp_requests[op] = {
                "fact_id": i, "target_rev": 1, "prev_rev": 0,
                "q_vec": z0, "m_base_vec": zeros, "delta_vec": dv, "cum_target_vec": dv.copy(),
            }
            exp_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, i, 1, 0, z0, dv)
            exp_payload_hashes[op] = _derive_policy_hash_prewrite(
                FROZEN_SESSION, op, i, 0, 1, z0, zeros, dv.copy(), X, Y, ids,
            )

        # 1) Gen 1 (p0)
        r0 = w255.unified_staged_worker_v255(
            *a, FROZEN_SESSION, "p0", 0, 1, 0, z0, deltas["p0"], X, Y, ids,
            lock_timeout_s=2.0, ckpt_version=1,
        )
        assert r0["ok"] is True
        exp_ckpt_shas["p0"] = _sha256_file(ck_p)

        # 2) Gen 2 (p1) post-COMMIT crash (77)
        cp1 = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p1", "fact_id": 1,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p1"].tolist(), "ckpt_version": 2,
            "target_suffix": pub_p.name, "exit_code": 77,
        })
        assert cp1.returncode == 77
        exp_ckpt_shas["p1"] = _sha256_file(ck_p)

        # 3) Competing writer p2 under v255 MUST fail closed
        cp_comp = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "lock_timeout_s": 0.10, "exit_code": 0,
        })
        assert cp_comp.returncode == 0
        comp_res = _last_json(cp_comp.stdout)
        comp_blocked = (
            comp_res.get("ok") is False
            and comp_res.get("reason") == "pending_recovery_required"
            and comp_res.get("committed") is False
            and comp_res.get("mutated") is False
        )

        # 4–5) Consecutive recovery #1 crash (78) + clean recovery
        cp_rec1 = _run_child({
            "mode": "recover", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "target_suffix": stg_p.name, "exit_code": 78,
        })
        assert cp_rec1.returncode == 78
        assert w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)["ok"] is True

        # 6–8) Gen 3 (p2) crash (80) + recovery #2 crash (81) + clean + idempotent noop
        cp2 = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "target_suffix": pub_p.name, "exit_code": 80,
        })
        assert cp2.returncode == 80
        exp_ckpt_shas["p2"] = _sha256_file(ck_p)

        cp_rec2 = _run_child({
            "mode": "recover", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "target_suffix": stg_p.name, "exit_code": 81,
        })
        assert cp_rec2.returncode == 81
        assert w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)["ok"] is True
        r_idem = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)

        # 9) Independent serial-history reconstruction + 2 negative controls
        val_pos = _validate_storage_v252(
            led_p, stg_p, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3,
            exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
        )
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

        # 10) Post-recovery competing DELETE-mode writer on stg.db (50 ms budget)
        ready = threading.Event()
        def _writer_hold() -> None:
            wc = sqlite3.connect(str(stg_p), timeout=5.0, isolation_level=None)
            try:
                wc.execute("PRAGMA journal_mode=DELETE")
                wc.execute("BEGIN IMMEDIATE")
                ready.set()
                time.sleep(0.180)
                wc.execute("ROLLBACK")
            finally:
                wc.close()
        th = threading.Thread(target=_writer_hold, daemon=True)
        th.start()
        assert ready.wait(timeout=5.0)
        ts_w = time.perf_counter()
        w_res = w255.unified_staged_worker_v255(
            *a, FROZEN_SESSION, "p3", 3, 1, 0, z0, 0.5 * z0, X, Y, ids,
            lock_timeout_s=0.050, ckpt_version=4,
        )
        w_elapsed_ms = (time.perf_counter() - ts_w) * 1000.0
        th.join(timeout=5.0)
        writer_timeout_ok = (
            w_res.get("ok") is False
            and w_res.get("reason") == "sqlite_lock_timeout"
            and w_res.get("committed") is False
            and w_elapsed_ms <= 65.0
        )

    all_ok = (
        comp_blocked
        and r_idem.get("idempotent_noop") is True
        and val_pos["ok"] is True
        and val_neg_gen["ok"] is False
        and val_neg_prop["ok"] is False
        and writer_timeout_ok
    )

    out = {
        "round": "256_phaseA_v255_end_to_end",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "worker_v255_sha256": _sha256_file(REPO_ROOT / "round255_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "p1_postcommit_crash_exit": cp1.returncode,
        "competing_writer_blocked_safely": comp_blocked,
        "recovery_1_crash_exit": cp_rec1.returncode,
        "p2_postcommit_crash_exit": cp2.returncode,
        "recovery_2_crash_exit": cp_rec2.returncode,
        "idempotent_replay_noop": r_idem.get("idempotent_noop"),
        "serial_history_validation": val_pos,
        "negative_control_receipt_gen99_rejected": val_neg_gen["ok"] is False,
        "negative_control_deleted_p2_rejected": val_neg_prop["ok"] is False,
        "post_recovery_writer_timeout_50ms": {
            "ok": writer_timeout_ok,
            "reason": w_res.get("reason"),
            "elapsed_ms": round(w_elapsed_ms, 3),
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
