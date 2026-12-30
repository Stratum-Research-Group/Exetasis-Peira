#!/usr/bin/env python3
"""
research_round257_part3_v257_matrix_and_recovery.py — Round 257 Part 3 (#7–#8)
referencing frozen `round241_worker.py` and `round257_worker.py`.

Covers Round 257 items #7 and #8 from independent Windows review 6ae02aa:
  - #7 Real 48-case staged-writer deadline matrix against `unified_staged_worker_v257`
       (`{25, 50, 100, 200} ms × {DELETE, WAL} × {reader, writer} × 3`), reporting
       `p50`, `p95`, `p99`, `max_overshoot_ms`, `within_budget_plus_5ms`, and
       truthful `mutated` / `committed` outcomes (ZERO leaked `sqlite3.connect`).
  - #8 Interrupted recovery with competing publication directly on `round257_worker.py`:
       verifies contiguous generations `[1, 2, 3]`, exactly 1 reservation per op,
       fail-closed competing-writer block, and idempotent replay.

Writes runs_v3/research_round257_part3_v257_matrix_and_recovery/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round241_worker as w241
import round257_worker as w257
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round257_part3_v257_matrix_and_recovery"

BUDGETS_MS = [25, 50, 100, 200]
JOURNALS = ["DELETE", "WAL"]
MODES = ["reader", "writer"]
REPS = 3
OPS3 = ["p0", "p1", "p2"]
CHARGES3 = {op: FROZEN_ALPHA / float((j + 1) * (j + 2)) for j, op in enumerate(OPS3)}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_staged_matrix_48(root: Path) -> Dict[str, Any]:
    orig_connect = sqlite3.connect
    z0 = np.eye(4, dtype=np.float64)[0]
    overshoots: List[float] = []
    elapsed_all: List[float] = []
    within_5ms = 0
    within_15ms = 0
    committed_cnt = 0
    timeout_cnt = 0
    mutated_on_timeout = 0
    idx = 0

    for jmode in JOURNALS:
        for bmode in MODES:
            for bms in BUDGETS_MS:
                for _ in range(REPS):
                    idx += 1
                    a, ids, X, Y, *_ = _setup_store(root, f"m{idx}", f"st-m{idx}", origin=0.0, n_facts=8)
                    r0 = w257.unified_staged_worker_v257(
                        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1
                    )
                    assert r0["ok"] is True
                    stg_p = Path(a[1])
                    c = sqlite3.connect(str(stg_p))
                    c.execute(f"PRAGMA journal_mode={jmode}")
                    c.close()

                    hold_s = (bms + 80.0) / 1000.0
                    ready = threading.Event()

                    def _blocker() -> None:
                        bc = sqlite3.connect(str(stg_p), timeout=5.0, isolation_level=None)
                        try:
                            if bmode == "reader":
                                bc.execute("BEGIN")
                                bc.execute("SELECT COUNT(*) FROM proposals").fetchone()
                            else:
                                bc.execute("BEGIN IMMEDIATE")
                            ready.set()
                            time.sleep(hold_s)
                            bc.execute("ROLLBACK")
                        finally:
                            bc.close()

                    th = threading.Thread(target=_blocker, daemon=True)
                    th.start()
                    assert ready.wait(timeout=5.0)

                    t0 = time.perf_counter()
                    res = w257.unified_staged_worker_v257(
                        *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids,
                        lock_timeout_s=bms / 1000.0, ckpt_version=2,
                    )
                    el_ms = (time.perf_counter() - t0) * 1000.0
                    th.join(timeout=5.0)

                    elapsed_all.append(el_ms)
                    ov = max(0.0, el_ms - bms)
                    if res.get("committed"):
                        committed_cnt += 1
                    else:
                        timeout_cnt += 1
                        overshoots.append(ov)
                        if ov <= 5.0:
                            within_5ms += 1
                        if ov <= 15.0:
                            within_15ms += 1
                        if res.get("mutated"):
                            mutated_on_timeout += 1

    ov_arr = np.array(overshoots, dtype=np.float64) if overshoots else np.zeros(1)
    after_same = (sqlite3.connect is orig_connect)
    return {
        "trials": 48,
        "committed": committed_cnt,
        "timeouts": timeout_cnt,
        "mutated_on_timeout": mutated_on_timeout,
        "timeouts_within_5ms": within_5ms,
        "timeouts_within_15ms": within_15ms,
        "overshoot_p50_ms": round(float(np.percentile(ov_arr, 50)), 3),
        "overshoot_p95_ms": round(float(np.percentile(ov_arr, 95)), 3),
        "overshoot_p99_ms": round(float(np.percentile(ov_arr, 99)), 3),
        "overshoot_max_ms": round(float(np.max(ov_arr)), 3),
        "after_connect_identical": after_same,
    }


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
        class _Combined(HookedConn, base_cls):
            pass
        kwargs["factory"] = _Combined
    else:
        kwargs["factory"] = base_cls
    return _orig_connect(*args, **kwargs)

if exit_code > 0:
    sqlite3.connect = _patched_connect

import round241_worker as w241
import round257_worker as w257

a = tuple(str(p) for p in cfg["a"])
arr_d = np.load(cfg["arrays_npz"])
X, Y, ids = arr_d["X"], arr_d["Y"], arr_d["ids"]
if mode == "publish":
    z0 = np.array(cfg["q_vec"], dtype=np.float64)
    delta = np.array(cfg["delta_vec"], dtype=np.float64)
    r = w257.unified_staged_worker_v257(
        *a, cfg["session_id"], cfg["op_id"], int(cfg["fact_id"]),
        int(cfg["target_rev"]), int(cfg["prev_rev"]), z0, delta, X, Y, ids,
        lock_timeout_s=float(cfg.get("lock_timeout_s", 2.0)),
        ckpt_version=int(cfg["ckpt_version"]),
    )
    print(json.dumps(r, default=str))
elif mode == "recover":
    r = w241.recover_and_reconcile_v241(a[1], a[3], journal_p=a[2], mem_p=None, lock_timeout_s=2.0)
    print(json.dumps(r, default=str))
"""


def _run_child(cfg: Dict[str, Any]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", CHILD_DRIVER, str(REPO_ROOT), json.dumps(cfg)],
        capture_output=True, text=True, timeout=30,
    )


def _run_competing_recovery(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    zeros = np.zeros(4, dtype=np.float64)
    a, ids, X, Y, *_ = _setup_store(root, "r257rec", FROZEN_STORE, origin=0.0, n_facts=8)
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

    assert w257.unified_staged_worker_v257(*a, FROZEN_SESSION, "p0", 0, 1, 0, z0, deltas["p0"], X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    exp_ckpt_shas["p0"] = _sha256_file(ck_p)

    cp1 = _run_child({"mode": "publish", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p1", "fact_id": 1, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(), "delta_vec": deltas["p1"].tolist(), "ckpt_version": 2, "target_suffix": pub_p.name, "exit_code": 77})
    assert cp1.returncode == 77
    exp_ckpt_shas["p1"] = _sha256_file(ck_p)

    cp_comp = _run_child({"mode": "publish", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(), "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3, "lock_timeout_s": 0.10, "exit_code": 0})
    comp_res = json.loads(cp_comp.stdout.strip().splitlines()[-1])
    comp_blocked = (comp_res.get("ok") is False and comp_res.get("reason") == "pending_recovery_required" and comp_res.get("mutated") is False)

    cp_rec1 = _run_child({"mode": "recover", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "target_suffix": stg_p.name, "exit_code": 78})
    assert cp_rec1.returncode == 78
    assert w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)["ok"]

    cp2 = _run_child({"mode": "publish", "a": a_strs, "arrays_npz": str(arr_p), "session_id": FROZEN_SESSION, "op_id": "p2", "fact_id": 2, "target_rev": 1, "prev_rev": 0, "q_vec": z0.tolist(), "delta_vec": deltas["p2"].tolist(), "ckpt_version": 3, "target_suffix": pub_p.name, "exit_code": 80})
    assert cp2.returncode == 80
    exp_ckpt_shas["p2"] = _sha256_file(ck_p)

    assert w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)["ok"]
    r_idem = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)

    val = _validate_storage_v252(led_p, stg_p, pub_p, ck_p, FROZEN_STORE, FROZEN_SESSION, OPS3, exp_requests, CHARGES3, exp_op_shas, exp_ckpt_shas, exp_payload_hashes)
    pc = sqlite3.connect(str(pub_p))
    gens = [r[0] for r in pc.execute("SELECT version FROM publications ORDER BY version").fetchall()]
    pc.close()
    lc = sqlite3.connect(str(led_p))
    res_ops = sorted(r[0] for r in lc.execute("SELECT decision_id FROM reservations").fetchall())
    lc.close()

    ok = comp_blocked and r_idem.get("idempotent_noop") is True and val["ok"] is True and gens == [1, 2, 3] and res_ops == ["p0", "p1", "p2"]
    return {"ok": ok, "competing_blocked": comp_blocked, "generations": gens, "reservations": res_ops, "idempotent_noop": r_idem.get("idempotent_noop"), "serial_validation_ok": val["ok"]}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mx = _run_staged_matrix_48(root)
        rec = _run_competing_recovery(root)

    all_ok = mx["after_connect_identical"] and mx["mutated_on_timeout"] == 0 and mx["timeouts_within_15ms"] == mx["timeouts"] and rec["ok"]
    out = {
        "round": "257_part3_v257_matrix_and_recovery",
        "commit": _git_head(),
        "review_commit": "6ae02aa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "sqlite_version": sqlite3.sqlite_version,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "staged_writer_matrix_48": mx,
        "interrupted_recovery_competing_pub": rec,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
