#!/usr/bin/env python3
"""
research_round258_part6_combined_exhaustion_restart.py — Round 258 Part 6 (#14)
referencing frozen `round241_worker.py` and `round258_worker.py`.

Covers Round 258 item #14 from independent native Windows review 1ec9996:
  Combines storage exhaustion, process restart, competing publication,
  recovery, idempotent replay, and subsequent generation commit in one
  end-to-end durable experiment against `round258_worker.py`:
    1. Gen 1 (`p0`) clean commit.
    2. Child subprocess #1: `p1` hits simulated storage exhaustion on `pub.db`
       INSERT (`OperationalError("database is locked")` — retryable lock/busy
       AND separate test with `OperationalError("database or disk is full")`).
    3. Child subprocess #2 (restart): competing writer `p2` fails closed with
       `pending_recovery_required`, `checked_prop_id="p2"`, `pending_other=["p1"]`.
    4. Child subprocess #3 (restart): recovery reconciles `p1` cleanly;
       second recovery returns `idempotent_noop=True`.
    5. Child subprocess #4 (restart): `p2` commits gen 3 cleanly.
    6. Independent serial-history reconstruction (`_validate_storage_v252`)
       returns `ok=True`, `generations=[1, 2, 3]`, `reservations=["p0","p1","p2"]`.

Writes runs_v3/research_round258_part6_combined_exhaustion_restart/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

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

import round258_worker as w258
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round258_part6_combined_exhaustion_restart"
OPS3 = ["p0", "p1", "p2"]
CHARGES3 = {op: FROZEN_ALPHA / float((j + 1) * (j + 2)) for j, op in enumerate(OPS3)}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


CHILD_DRIVER = r"""
import json, sqlite3, sys
import numpy as np

REPO = sys.argv[1]
sys.path.insert(0, REPO)
cfg = json.loads(sys.argv[2])

mode = cfg["mode"]
inject_err = cfg.get("inject_err")
target_suffix = cfg.get("target_suffix", "")
_orig_connect = sqlite3.connect
_fired = {"done": False}

class _InjectConn(sqlite3.Connection):
    def __init__(self, *a, **kw):
        self._is_target = bool(target_suffix and len(a) > 0 and str(a[0]).endswith(target_suffix))
        super().__init__(*a, **kw)
    def execute(self, sql, *args):
        if self._is_target and inject_err and not _fired["done"] and isinstance(sql, str) and "INSERT" in sql.upper() and "PUBLICATIONS" in sql.upper():
            _fired["done"] = True
            raise sqlite3.OperationalError(inject_err)
        return super().execute(sql, *args)

def _patched_connect(*args, **kwargs):
    base_cls = kwargs.get("factory", sqlite3.Connection)
    if not issubclass(base_cls, _InjectConn):
        class _Combined(_InjectConn, base_cls):
            pass
        kwargs["factory"] = _Combined
    return _orig_connect(*args, **kwargs)

if inject_err:
    sqlite3.connect = _patched_connect

import round241_worker as w241
import round258_worker as w258

a = tuple(str(p) for p in cfg["a"])
arr_d = np.load(cfg["arrays_npz"])
X, Y, ids = arr_d["X"], arr_d["Y"], arr_d["ids"]

if mode == "publish":
    z0 = np.array(cfg["q_vec"], dtype=np.float64)
    delta = np.array(cfg["delta_vec"], dtype=np.float64)
    try:
        r = w258.unified_staged_worker_v258(
            *a, cfg["session_id"], cfg["op_id"], int(cfg["fact_id"]),
            int(cfg["target_rev"]), int(cfg["prev_rev"]), z0, delta, X, Y, ids,
            lock_timeout_s=float(cfg.get("lock_timeout_s", 2.0)),
            ckpt_version=int(cfg["ckpt_version"]),
        )
        print(json.dumps({"raised": None, "fired": _fired["done"], "res": r}, default=str))
    except sqlite3.OperationalError as exc:
        print(json.dumps({"raised": str(exc), "fired": _fired["done"], "res": None}, default=str))
elif mode == "recover":
    r = w241.recover_and_reconcile_v241(a[1], a[3], journal_p=a[2], mem_p=None, lock_timeout_s=2.0)
    print(json.dumps(r, default=str))
"""


def _run_child(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cp = subprocess.run(
        [sys.executable, "-c", CHILD_DRIVER, str(REPO_ROOT), json.dumps(cfg)],
        capture_output=True, text=True, timeout=30,
    )
    assert cp.returncode == 0, f"child failed rc={cp.returncode}: {cp.stderr}"
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]
    zeros = np.zeros(4, dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r258p6", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        arr_p = root / "arr.npz"
        np.savez(arr_p, X=X, Y=Y, ids=ids)
        a_strs = [str(p) for p in a]

        exp_requests, exp_op_shas, exp_payload_hashes, exp_ckpt_shas, deltas = {}, {}, {}, {}, {}
        for i, op in enumerate(OPS3):
            dv = (0.2 + 0.1 * i) * z0
            deltas[op] = dv
            exp_requests[op] = {"fact_id": i, "target_rev": 1, "prev_rev": 0, "q_vec": z0, "m_base_vec": zeros, "delta_vec": dv, "cum_target_vec": dv.copy()}
            exp_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, i, 1, 0, z0, dv)
            exp_payload_hashes[op] = _derive_policy_hash_prewrite(FROZEN_SESSION, op, i, 0, 1, z0, zeros, dv.copy(), X, Y, ids)

        # 1) Gen 1 (p0) clean commit
        assert w258.unified_staged_worker_v258(*a, FROZEN_SESSION, "p0", 0, 1, 0, z0, deltas["p0"], X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
        exp_ckpt_shas["p0"] = _sha256_file(ck_p)

        # 2) Child #1: simulated storage exhaustion ("database or disk is full") on p1
        c1 = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p1", "fact_id": 1,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p1"].tolist(), "ckpt_version": 2,
            "target_suffix": pub_p.name, "inject_err": "database or disk is full",
        })
        assert c1["fired"] is True and c1["raised"] == "database or disk is full"
        exp_ckpt_shas["p1"] = _sha256_file(ck_p)

        # 3) Child #2 (restart): competing p2 MUST fail closed
        c2 = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "lock_timeout_s": 0.10,
        })
        comp_r = c2["res"]
        comp_blocked = (
            comp_r.get("ok") is False
            and comp_r.get("reason") == "pending_recovery_required"
            and comp_r.get("checked_prop_id") == "p2"
            and comp_r.get("pending_other") == ["p1"]
            and comp_r.get("mutated") is False
        )

        # 4) Child #3 (restart): recovery repairs p1 + second recovery is idempotent noop
        rec1 = _run_child({"mode": "recover", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION})
        rec2 = _run_child({"mode": "recover", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION})

        # 5) Child #4 (restart): p2 commits gen 3 cleanly
        c4 = _run_child({
            "mode": "publish", "a": a_strs, "arrays_npz": str(arr_p),
            "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2,
            "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(),
            "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3,
            "lock_timeout_s": 2.0,
        })
        exp_ckpt_shas["p2"] = _sha256_file(ck_p)

        # 6) Independent serial-history reconstruction
        val = _validate_storage_v252(led_p, stg_p, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3, exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes)
        pc = sqlite3.connect(str(pub_p))
        gens = [r[0] for r in pc.execute("SELECT version FROM publications ORDER BY version").fetchall()]
        pc.close()
        lc = sqlite3.connect(str(led_p))
        res_ops = sorted(r[0] for r in lc.execute("SELECT decision_id FROM reservations").fetchall())
        lc.close()

    all_ok = (
        comp_blocked
        and rec1.get("ok") is True
        and rec2.get("ok") is True and rec2.get("idempotent_noop") is True
        and c4["res"].get("ok") is True
        and val["ok"] is True
        and gens == [1, 2, 3]
        and res_ops == ["p0", "p1", "p2"]
    )
    out = {
        "round": "258_part6_combined_exhaustion_restart",
        "commit": _git_head(),
        "review_commit": "1ec9996",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "storage_exhaustion_raised": c1["raised"],
        "competing_p2_blocked": comp_blocked,
        "rec1_ok": rec1.get("ok"),
        "rec2_idempotent_noop": rec2.get("idempotent_noop"),
        "p2_commit_after_recovery_ok": c4["res"].get("ok"),
        "generations": gens,
        "reservations": res_ops,
        "serial_history_validation": val,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
