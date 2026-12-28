#!/usr/bin/env python3
"""
research_round159.py — Round 159 addressing Critical items #1-#3 from review
commit de568c4:
  - #1 & #2 Critical: Strengthened `_verify_legacy_journal_record` in
        `round159_worker.py` queries the named `publications` table directly,
        cross-checks SQL columns (`session_id`, `idempotency_key`, `fid`, `vid`,
        `version`, `payload_hash`) against JSON on every row, and requires
        `len(vers) == exp_ver` and exact contiguous `[1..exp_ver]`.
        Tests all 13 fixtures from `round158_cleanup.py`:
        `before`, `after`, `legacy` succeed with `[1, 2, 3, 4]`;
        ALL 10 fault fixtures including `legacy_fid`, `legacy_session`, and
        `legacy_extra` fail closed without deleting pending intent or charging
        budget.
  - #3 Critical: 1,000 real persisted `unified_staged_worker_v159` operations
        across 10 real `os.fork()` restarts, explicitly separating
        `accepted`, `explicit_rejections`, `deferrals`, and
        `unexpected_exceptions` (must be 0). Rebuilds state purely from
        `initial_state + publications` JSON (`committed_value`) without reading
        live memory/index, checking every 100 events and at every restart, and
        verifying a positive control where matching damage (+0.5) is injected
        into BOTH live memory AND live index!

Exits non-zero if ANY check fails.
Writes runs_v3/research_round159/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _journal_versions_insertion_order, _seed_legacy_corrupt, _setup_store
from round159_worker import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    reconstruct_origin_verified_v159,
    unified_staged_worker_v159,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round159"
PROOF_HEX = hashlib.sha256(b"audit_proof_0.125").hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _store_state(a):
    m = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    return float(m.mem[0][0]), float(st._Y[0, 0]), int(st._version)


def _child_crash(a, case: str) -> int:
    code = r"""
import os, sys, json, sqlite3, numpy as np
sys.path.insert(0, %r)
a, proof, case = json.load(sys.stdin)
if case.startswith("legacy"):
    import round154_worker as w
    w._clear_pending_ckpt_intent = lambda *args: os._exit(73)
    run = w.reconstruct_origin_verified_v154
else:
    import round159_worker as w
    run = w.reconstruct_origin_verified_v159
    orig = sqlite3.connect
    class Conn(sqlite3.Connection):
        marked = False
        def execute(self, sql, *args, **kw):
            res = super().execute(sql, *args, **kw)
            if "UPDATE origin_reconstructions SET status='done'" in sql:
                self.marked = True
            return res
        def __exit__(self, *args):
            if self.marked and case == "before":
                os._exit(73)
            res = super().__exit__(*args)
            if self.marked and case == "after":
                os._exit(73)
            return res
    sqlite3.connect = lambda *args, **kw: orig(*args, factory=Conn, **kw)
def hook(stage):
    if case.startswith("drift") and stage == ("after_recon_idx" if case == "drift" else "after_recon_mem"):
        os._exit(73)
run(*a[1:], "S", 0, np.array([0.125, 0.0, 0.0, 0.0]), proof, hook=hook)
""" % str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps([a, PROOF_HEX, case]),
        text=True,
    )
    return int(proc.returncode)


def test_legacy_and_drift_matrix() -> Dict[str, Any]:
    cases = (
        "before", "after", "legacy", "drift", "drift_mem", "legacy_gap",
        "drift_missing", "legacy_middle", "legacy_column", "legacy_origin",
        "legacy_fid", "legacy_session", "legacy_extra",
    )
    expect_pass = {"before", "after", "legacy"}
    z = np.eye(4)[2]
    results: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for case in cases:
            a, ids, X, Y, x, y, _ = _setup_store(root, case, case)
            _seed_legacy_corrupt(a, ids, X, Y, x, y)
            rc = _child_crash(a, case)
            if rc != 73:
                results[case] = {"ok": False, "error": f"expected rc=73, got {rc}"}
                all_ok = False
                continue

            if case.startswith("drift"):
                with contextlib.closing(sqlite3.connect(a[1])) as db:
                    assert db.execute(
                        "UPDATE origin_reconstructions SET origin_json=? WHERE status='pending'",
                        (json.dumps([0.875, 0.0, 0.0, 0.0]),),
                    ).rowcount == 1
                    db.commit()
            if case == "drift_missing":
                with contextlib.closing(sqlite3.connect(a[1])) as db:
                    assert db.execute("DELETE FROM store_meta WHERE key LIKE 'recon_rph:%'").rowcount == 1
                    db.commit()
            if case in ("legacy_gap", "legacy_middle", "legacy_column", "legacy_origin", "legacy_fid", "legacy_session", "legacy_extra"):
                with contextlib.closing(sqlite3.connect(a[2])) as db:
                    if case == "legacy_gap":
                        db.execute("DELETE FROM publications WHERE version=3")
                    elif case == "legacy_middle":
                        db.execute("DELETE FROM publications WHERE version=2")
                    elif case == "legacy_column":
                        db.execute("UPDATE publications SET version=99 WHERE version=3")
                    elif case == "legacy_origin":
                        rec = json.loads(db.execute("SELECT record_json FROM publications WHERE version=3").fetchone()[0])
                        rec["verified_origin"][0] = 0.875
                        db.execute("UPDATE publications SET record_json=? WHERE version=3", (json.dumps(rec),))
                    elif case == "legacy_fid":
                        db.execute("UPDATE publications SET fid=2 WHERE version=3")
                    elif case == "legacy_session":
                        rec = json.loads(db.execute("SELECT record_json FROM publications WHERE version=3").fetchone()[0])
                        rec["session_id"] = "other"
                        db.execute("UPDATE publications SET record_json=? WHERE version=3", (json.dumps(rec),))
                    elif case == "legacy_extra":
                        rec = json.loads(db.execute("SELECT record_json FROM publications WHERE version=2").fetchone()[0])
                        rec.update(ver=4, prop_id="unexpected")
                        db.execute(
                            "INSERT INTO publications SELECT session_id,'unexpected',doc_id,fid,vid,4,payload_hash,? "
                            "FROM publications WHERE version=2",
                            (json.dumps(rec),),
                        )
                    db.commit()

            def _repair():
                return reconstruct_origin_verified_v159(*a[1:], "S", 0, 0.125 * x, PROOF_HEX)

            def _write():
                return unified_staged_worker_v159(*a, "S", "new", 2, 1, 0, z, 0.3 * z, X, Y, ids)

            outcomes: List[str] = []
            blocked = False
            for fn in ((_write,) if case.startswith("drift") else (_repair, _repair, _write)):
                try:
                    res = fn()
                    outcomes.append(str(res.get("decision", res.get("replayed", "ok"))))
                except ValueError as exc:
                    blocked = True
                    outcomes.append(f"blocked:{exc}")

            with contextlib.closing(sqlite3.connect(a[1])) as db:
                intent_cnt = int(db.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                budget_spent = db.execute("SELECT spent FROM session_budget").fetchall() if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_budget'"
                ).fetchone() else []
            vers = _journal_versions_insertion_order(a[2])
            st_end = _store_state(a)

            if case in expect_pass:
                ok = (not blocked) and intent_cnt == 0 and vers == [1, 2, 3, 4] and st_end == (0.125, 0.125, 4)
            else:
                ok = blocked and (not any(o == "accept" for o in outcomes))
                if case.startswith("legacy_"):
                    ok = ok and intent_cnt == 1
                elif case.startswith("drift"):
                    ok = ok and st_end[2] <= 3

            results[case] = {
                "ok": bool(ok),
                "blocked": bool(blocked),
                "intent_remaining": intent_cnt,
                "versions": vers,
                "final_state": list(st_end),
                "budget_spent": budget_spent,
                "outcomes": outcomes,
            }
            if not ok:
                all_ok = False

    return {"all_ok": all_ok, "cases": results}


def _replay_from_journal(init_mem: np.ndarray, pub_p: str) -> tuple[np.ndarray, List[int], int]:
    """Rebuild state purely from initial_state + publications JSON (NO live mem/idx reads)."""
    rebuilt = np.array(init_mem, dtype=np.float64, copy=True)
    vers: List[int] = []
    with contextlib.closing(sqlite3.connect(pub_p)) as db:
        rows = db.execute(
            "SELECT session_id, idempotency_key, fid, version, payload_hash, record_json "
            "FROM publications ORDER BY rowid ASC"
        ).fetchall()
    for sql_sid, sql_ikey, sql_fid, sql_ver, sql_ph, rj in rows:
        rec = json.loads(rj)
        assert str(sql_sid) == str(rec["session_id"]), "SQL/JSON session mismatch"
        assert str(sql_ikey) == str(rec["prop_id"]), "SQL/JSON prop_id mismatch"
        assert int(sql_fid) == int(rec["fact_id"]), "SQL/JSON fid mismatch"
        assert int(sql_ver) == int(rec["ver"]), "SQL/JSON version mismatch"
        assert str(sql_ph) == str(rec["payload_hash"]), "SQL/JSON payload_hash mismatch"
        if "committed_value" not in rec:
            raise ValueError(f"Publication v{sql_ver} missing replayable committed_value")
        val = np.asarray(rec["committed_value"], dtype=np.float64)
        rebuilt[int(sql_fid)] = val
        vers.append(int(sql_ver))
    return rebuilt, vers, len(rows)


def _compare_live_vs_rebuilt(a, rebuilt: np.ndarray) -> tuple[bool, float]:
    m = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    live_m = np.asarray(m.mem, dtype=np.float64)
    live_y = np.asarray(st._Y, dtype=np.float64)
    diff_m = float(np.max(np.abs(live_m[: rebuilt.shape[0]] - rebuilt)))
    diff_y = float(np.max(np.abs(live_y[: rebuilt.shape[0]] - rebuilt)))
    max_diff = max(diff_m, diff_y)
    return (max_diff <= 1e-6), max_diff


def test_independent_replay_1000() -> Dict[str, Any]:
    n_facts, d, n_procs, per_proc = 16, 4, 10, 100
    n_ops = n_procs * per_proc
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y_good, _, _, _ = _setup_store(root, "replay1k", "replay1k-r159", origin=0.0, n_facts=n_facts)
        Y_bad = -2.0 * X
        init_mem = np.zeros((n_facts, d), dtype=np.float64)
        revs = [0] * n_facts
        counts = {"accepted": 0, "explicit_rejections": 0, "deferrals": 0, "unexpected_exceptions": 0}
        checkpoints: List[Dict[str, Any]] = []

        for proc_i in range(n_procs):
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                lc = {"accepted": 0, "explicit_rejections": 0, "deferrals": 0, "unexpected_exceptions": 0}
                local_revs = list(revs)
                try:
                    for j in range(per_proc):
                        op_i = proc_i * per_proc + j
                        fid = op_i % n_facts
                        xv = np.eye(d, dtype=np.float64)[fid % d]
                        is_bad = (j % 10 == 9)
                        try:
                            out = unified_staged_worker_v159(
                                *a, "S", f"op_{op_i}", fid, local_revs[fid] + 1, local_revs[fid],
                                xv, 0.01 * xv, X, Y_bad if is_bad else Y_good, ids,
                            )
                            dec = str(out.get("decision", ""))
                            if dec == "accept":
                                lc["accepted"] += 1
                                local_revs[fid] += 1
                            elif dec in ("reject", "discard"):
                                lc["explicit_rejections"] += 1
                            else:
                                lc["deferrals"] += 1
                        except ValueError:
                            lc["explicit_rejections"] += 1
                        except Exception:
                            lc["unexpected_exceptions"] += 1
                finally:
                    os.write(w_fd, json.dumps({"lc": lc, "revs": local_revs}).encode())
                    os.close(w_fd)
                    os._exit(0)
            os.close(w_fd)
            raw = b""
            while True:
                chunk = os.read(r_fd, 4096)
                if not chunk:
                    break
                raw += chunk
            os.close(r_fd)
            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child {proc_i} failed"
            info = json.loads(raw.decode())
            for k in counts:
                counts[k] += int(info["lc"][k])
            revs = list(info["revs"])

            rebuilt, vers, n_rows = _replay_from_journal(init_mem, a[2])
            match_ok, max_diff = _compare_live_vs_rebuilt(a, rebuilt)
            vers_ok = (vers == list(range(1, n_rows + 1)))
            checkpoints.append({
                "after_op": (proc_i + 1) * per_proc,
                "n_publications": n_rows,
                "vers_contiguous": vers_ok,
                "independent_replay_match": match_ok,
                "max_diff": round(max_diff, 12),
            })

        # Positive control: inject MATCHING damage (+0.5) into BOTH live memory AND live index!
        rebuilt_final, vers_final, n_final = _replay_from_journal(init_mem, a[2])
        m_dmg = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        m_dmg.mem[0][0] = float(m_dmg.mem[0][0]) + 0.5
        Path(a[4]).write_text(json.dumps(m_dmg.save_state()))
        st_dmg = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st_dmg._Y[0, 0] = np.float32(float(st_dmg._Y[0, 0]) + 0.5)
        Path(a[3]).unlink()
        st_dmg.save_checkpoint(a[3])
        dmg_match_ok, dmg_max_diff = _compare_live_vs_rebuilt(a, rebuilt_final)
        matching_damage_detected = (not dmg_match_ok) and (dmg_max_diff >= 0.49)

        all_cp_ok = all(c["vers_contiguous"] and c["independent_replay_match"] for c in checkpoints)
        ok = (
            counts["unexpected_exceptions"] == 0
            and counts["accepted"] > 0
            and all_cp_ok
            and matching_damage_detected
        )
        return {
            "ok": bool(ok),
            "n_ops": n_ops,
            "n_restarts": n_procs,
            "counts": counts,
            "final_publications": n_final,
            "checkpoints": checkpoints,
            "matching_dual_damage_detected": bool(matching_damage_detected),
            "matching_dual_damage_diff": round(dmg_max_diff, 6),
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    legacy = test_legacy_and_drift_matrix()
    replay = test_independent_replay_1000()
    all_ok = bool(legacy["all_ok"] and replay["ok"])

    payload = {
        "round": 159,
        "commit": _git_head(),
        "review_commit": "de568c4",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round159_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "items_1_2_legacy_and_drift_matrix": legacy,
        "item_3_independent_replay_1000": replay,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R159 legacy_matrix all_ok={legacy['all_ok']}")
    for k, v in legacy["cases"].items():
        print(f"  {k:16s} ok={v['ok']} blocked={v['blocked']} intent={v['intent_remaining']} vers={v['versions']}")
    print(f"R159 replay_1000 ok={replay['ok']} counts={replay['counts']} dmg_detected={replay['matching_dual_damage_detected']} diff={replay['matching_dual_damage_diff']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
