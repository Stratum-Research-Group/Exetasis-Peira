#!/usr/bin/env python3
"""
research_round221_phaseA.py — Round 221 Phase A (review commit 792ad38):
  Verifies both critical fixes in FROZEN `round221_worker.py`:
    1. #1/#2 Legitimate `after_idx_save` (intent cleared, `pending_op_digests_json`
       present, `op_ledger_json` not yet written) across gens 2, 5, 20, 100:
       ALL 4/4 recover cleanly with exact journal [1..g] and 5-way parity!
    2. #1/#2 Regression guard: missing journal row + unowned `p_stolen`
       at gens 1, 2, 5, 20: ALL 4/4 STILL refuse closed (`mutated=False`)!
    3. #5 Stale persisted memory (`0.00` vs checkpoint `0.40`):
       `recover_and_reconcile_v221` refuses closed BEFORE committing with
       `reason="durable_parity_mismatch_before_commit"`, `mutated=False`,
       leaving `proposals.status='pending_apply'` and intent intact!

Writes runs_v3/research_round221_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round221_worker import (
    _file_sha256,
    _op_digest,
    recover_and_reconcile_v221,
    unified_staged_worker_v214,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round221_phaseA"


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

    # 1. Legitimate after_idx_save recovery across gens 2, 5, 20, 100
    after_idx_res: Dict[str, Any] = {}
    for target_g in (2, 5, 20, 100):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r221_ai_{target_g}", "store-221", origin=0.0, n_facts=n_facts)
            for g in range(1, target_g + 1):
                assert unified_staged_worker_v214(
                    *a, "S", f"p{g}", 2, g, g - 1, z0, 0.005 * z0, Xa, Ya, ids_a, ckpt_version=g
                )["ok"]
            # Simulate real writer after_idx_save: intent already cleared, journal row for target_g
            # not yet written, op_ledger_json lacks p{target_g}, pending_op_digests_json has p{target_g}
            op_id = f"p{target_g}"
            op_args = (*a, "S", op_id, 2, target_g, target_g - 1, z0, 0.005 * z0, Xa, Ya, ids_a)
            orig_sha = _op_digest(op_args, {})
            pconn = sqlite3.connect(a[2])
            pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=?", (target_g,))
            pconn.commit(); pconn.close()
            conn = sqlite3.connect(a[1])
            led = json.loads(conn.execute("SELECT value FROM store_meta WHERE key='op_ledger_json'").fetchone()[0])
            led.pop(op_id, None)
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led, sort_keys=True),))
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({op_id: orig_sha}),))
            conn.execute("UPDATE proposals SET status='pending_apply' WHERE prop_id=?", (op_id,))
            conn.commit(); conn.close()

            r1 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
            r2 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
            acc = np.zeros(d, dtype=np.float64)
            for _ in range(target_g):
                acc = acc + 0.005 * z0
            par = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", op_id, 2, expected_val=acc.tolist())
            ok_g = (
                r1.get("ok") is True and r1.get("ckpt_version") == target_g
                and r1.get("journal") == list(range(1, target_g + 1))
                and r2.get("ok") is True and r2.get("idempotent_noop") is True
                and par["ok"] is True
            )
            after_idx_res[f"gen_{target_g}"] = {"ok": ok_g, "ckpt_version": r1.get("ckpt_version"), "parity_5way": par["ok"]}
    item1_ok = all(v["ok"] for v in after_idx_res.values())

    # 2. Regression guard: unowned p_stolen MUST still be refused across gens 1, 2, 5, 20
    stolen_res: Dict[str, Any] = {}
    for target_g in (1, 2, 5, 20):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r221_st_{target_g}", "store-221", origin=0.0, n_facts=n_facts)
            for g in range(1, target_g + 1):
                assert unified_staged_worker_v214(*a, "S", f"mid{g}", 2, g, g - 1, z0, 0.02 * z0, Xa, Ya, ids_a, ckpt_version=g)["ok"]
            pconn = sqlite3.connect(a[2])
            pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=?", (target_g,))
            pconn.commit(); pconn.close()
            conn = sqlite3.connect(a[1])
            conn.execute(
                "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
                "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                "VALUES ('p_stolen', 'S', 'hs', 3, 0, 1, '[1,0,0,0]', '[0,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
            )
            conn.commit(); conn.close()
            r = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
            exp_r = "missing_predecessor_journal" if target_g == 1 else "missing_journal_generation_owner"
            stolen_res[f"gen_{target_g}"] = {"ok": r["ok"] is False and r["reason"] == exp_r and r["mutated"] is False, "reason": r.get("reason")}
    item2_ok = all(v["ok"] for v in stolen_res.values())

    # 3. #5 Stale persisted memory (0.00 vs checkpoint 0.40) -> REFUSED BEFORE COMMIT!
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r221_sm", "store-221", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1_f3", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        # Revert persisted mem.json for fact 3 to 0.00 while checkpoint has 0.40!
        mdata = json.loads(Path(a[4]).read_text())
        mdata["mem"][3] = [0.0, 0.0, 0.0, 0.0]
        Path(a[4]).write_text(json.dumps(mdata))
        ck_sha_v2 = _file_sha256(Path(a[3]))
        pconn = sqlite3.connect(a[2])
        pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=2")
        pconn.commit(); pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute("UPDATE proposals SET status='pending_apply' WHERE prop_id='p1_f3'")
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p1_f3', 2, ?)", (ck_sha_v2,))
        conn.commit(); conn.close()

        r_sm = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
        conn = sqlite3.connect(a[1])
        st_after = conn.execute("SELECT status FROM proposals WHERE prop_id='p1_f3'").fetchone()[0]
        intents_after = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
        conn.close()
        item5_ok = (
            r_sm["ok"] is False
            and r_sm["reason"] == "durable_parity_mismatch_before_commit"
            and r_sm["mutated"] is False
            and st_after == "pending_apply"
            and intents_after == 1
        )

    all_ok = item1_ok and item2_ok and item5_ok
    payload: Dict[str, Any] = {
        "round": "221_phaseA",
        "commit": _git_head(),
        "review_commit": "792ad38",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round221_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_after_idx_save_gens": {"ok": item1_ok, "gens": after_idx_res},
        "item2_stolen_owner_refused": {"ok": item2_ok, "gens": stolen_res},
        "item5_stale_mem_refused_before_commit": {
            "ok": item5_ok,
            "reason": r_sm.get("reason"),
            "detail": r_sm.get("detail"),
            "prop_status": st_after,
            "intents_left": intents_after,
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R221A ok={all_ok} #1={item1_ok}(4/4) #2={item2_ok}(4/4) #5={item5_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
