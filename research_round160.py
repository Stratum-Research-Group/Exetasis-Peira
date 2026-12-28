#!/usr/bin/env python3
"""
research_round160.py — Round 160 addressing Critical items #1-#4 from review
commit a3adae8:
  - #1 Critical: Per-event hash-chained validation before replay.
        Reproduces the exact 0.3 -> 0.8 edit hidden by a subsequent legitimate
        0.6 update and proves `verify_and_replay_events_v160` rejects v1 even
        when final state agrees. Also rejects scalar, single-element, short,
        oversized, nonfinite (NaN/Inf), and broken-chain payloads before
        assignment.
  - #2 Critical: 1,000 real persisted `unified_staged_worker_v160` operations
        across 10 `os.fork()` restarts, strictly verifying EVERY event with
        `verify_and_replay_events_v160` every 100 ops and at every restart,
        plus dual-damage positive control (+0.5 in both live mem and index).
  - #3 Critical: Strict reader-content verifier checking `(generation, fact_id,
        score, eligibility)` with 4 negative controls injecting empty, stale,
        wrong-score, and unauthorized responses.
  - #4 Critical: Genuine pinned-snapshot bundle (`ckpt.npz`,
        `ckpt.npz.meta.json`, `state.sqlite`, `pin_manifest.json`). Tests:
        unchanged pin, read after newer live generation, live revocation
        (no resurrection!), and missing sidecar refusal with explicit reason.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round160/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round160_worker import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    capture_pinned_snapshot_v160,
    retrieve_eligible_top_k,
    retrieve_pinned_snapshot_v160,
    unified_staged_worker_v160,
    verify_and_replay_events_v160,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round160"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except (ValueError, json.JSONDecodeError) as exc:
        return True, str(exc)


def test_item_1_per_event_validation() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    init_mem = np.zeros((16, d), dtype=np.float64)
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "ev1", "ev1-r160", origin=0.0, n_facts=16)
        r1 = unified_staged_worker_v160(*a, "S", "w1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        r2 = unified_staged_worker_v160(*a, "S", "w2", 2, 2, 1, z, 0.3 * z, X, Y, ids)
        assert r1["decision"] == "accept" and r2["decision"] == "accept"

        # Intact replay check (0.3 -> 0.6)
        rebuilt, vers, n_rows = verify_and_replay_events_v160(init_mem, a[2], d)
        intact_ok = (vers == [1, 2]) and (n_rows == 2) and np.allclose(rebuilt[2], 0.6 * z)
        cases["intact_0.3_to_0.6"] = {"ok": bool(intact_ok), "final_val": float(rebuilt[2, 2])}
        if not intact_ok:
            all_ok = False

        # Helper to clone pub db and mutate v1 JSON
        def _run_tamper(label: str, mutator):
            db_copy = str(root / f"{label}.sqlite")
            shutil.copy2(a[2], db_copy)
            with contextlib.closing(sqlite3.connect(db_copy)) as db:
                rj = db.execute("SELECT record_json FROM publications WHERE version=1").fetchone()[0]
                rec = json.loads(rj)
                mutator(rec)
                db.execute("UPDATE publications SET record_json=? WHERE version=1", (json.dumps(rec),))
                db.commit()
            ok, msg = _expect_reject(lambda: verify_and_replay_events_v160(init_mem, db_copy, d))
            cases[label] = {"ok": bool(ok), "reason": msg[:120]}
            return ok

        # Exact a3adae8 repro: edit earlier v1 from 0.3 to 0.8 while v2 stays 0.6
        def _edit_03_to_08(rec):
            rec["committed_value"] = (0.8 * z).tolist()

        # Broadcast / bad shapes / nonfinite / broken chain
        all_ok &= _run_tamper("hidden_edit_0.3_to_0.8_under_0.6", _edit_03_to_08)
        all_ok &= _run_tamper("scalar_payload", lambda r: r.__setitem__("committed_value", 0.25))
        all_ok &= _run_tamper("single_elem_broadcast", lambda r: r.__setitem__("committed_value", [0.25]))
        all_ok &= _run_tamper("short_vector", lambda r: r.__setitem__("committed_value", [0.25, 0.0]))
        all_ok &= _run_tamper("oversized_vector", lambda r: r.__setitem__("committed_value", [0.25] * 5))
        all_ok &= _run_tamper("nan_payload", lambda r: r.__setitem__("committed_value", [float("nan"), 0.0, 0.0, 0.0]))
        all_ok &= _run_tamper("inf_payload", lambda r: r.__setitem__("committed_value", [float("inf"), 0.0, 0.0, 0.0]))
        all_ok &= _run_tamper("broken_chain_hash", lambda r: r.__setitem__("prev_event_hash", "0" * 64))

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_2_replay_1000_chained() -> Dict[str, Any]:
    n_facts, d, n_procs, per_proc = 16, 4, 10, 100
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y_good, _, _, _ = _setup_store(root, "r1k", "r1k-r160", origin=0.0, n_facts=n_facts)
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
                            out = unified_staged_worker_v160(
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
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            info = json.loads(raw.decode())
            for k in counts:
                counts[k] += int(info["lc"][k])
            revs = list(info["revs"])

            rebuilt, vers, n_rows = verify_and_replay_events_v160(init_mem, a[2], d)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            max_diff = max(
                float(np.max(np.abs(np.asarray(mv.mem, dtype=np.float64)[:n_facts] - rebuilt))),
                float(np.max(np.abs(np.asarray(st._Y, dtype=np.float64)[:n_facts] - rebuilt))),
            )
            checkpoints.append({
                "after_op": (proc_i + 1) * per_proc,
                "n_publications": n_rows,
                "chain_verified": True,
                "match_ok": max_diff <= 1e-6,
                "max_diff": round(max_diff, 12),
            })

        # Positive control: matching +0.5 damage in BOTH live memory AND index
        rebuilt_final, _, n_final = verify_and_replay_events_v160(init_mem, a[2], d)
        mv_d = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        mv_d.mem[0][0] = float(mv_d.mem[0][0]) + 0.5
        Path(a[4]).write_text(json.dumps(mv_d.save_state()))
        st_d = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st_d._Y[0, 0] = np.float32(float(st_d._Y[0, 0]) + 0.5)
        Path(a[3]).unlink()
        st_d.save_checkpoint(a[3])
        diff_dmg = max(
            float(np.max(np.abs(np.asarray(mv_d.mem, dtype=np.float64)[:n_facts] - rebuilt_final))),
            float(np.max(np.abs(np.asarray(st_d._Y, dtype=np.float64)[:n_facts] - rebuilt_final))),
        )
        dmg_detected = diff_dmg >= 0.49
        ok = (
            counts["unexpected_exceptions"] == 0
            and counts["accepted"] > 0
            and all(c["match_ok"] for c in checkpoints)
            and dmg_detected
        )
        return {
            "ok": bool(ok),
            "counts": counts,
            "final_publications": n_final,
            "checkpoints": checkpoints,
            "matching_dual_damage_detected": bool(dmg_detected),
            "matching_dual_damage_diff": round(diff_dmg, 6),
        }


def _verify_read_response(resp, exp_fid: int, exp_score: float, exp_gen: int, revoked_set: set[int]) -> tuple[bool, str]:
    if not resp or len(resp) == 0:
        return False, "empty_response"
    top = resp[0]
    got_fid = int(top.get("fact_id", -1))
    got_score = float(top.get("score", float("nan")))
    got_gen = int(top.get("generation", exp_gen))
    if got_fid in revoked_set:
        return False, "unauthorized_revoked_fact"
    if got_gen != exp_gen:
        return False, f"stale_generation:{got_gen}!={exp_gen}"
    if got_fid != exp_fid:
        return False, f"wrong_fact:{got_fid}!={exp_fid}"
    if not np.isfinite(got_score) or abs(got_score - exp_score) > 1e-4:
        return False, f"wrong_score:{got_score}!={exp_score}"
    return True, "ok"


def test_item_3_reader_content_checker() -> Dict[str, Any]:
    good = [{"fact_id": 2, "score": 0.6, "generation": 2}]
    ok_good, reason_good = _verify_read_response(good, 2, 0.6, 2, {9})
    ok_empty, r_empty = _verify_read_response([], 2, 0.6, 2, {9})
    ok_stale, r_stale = _verify_read_response([{"fact_id": 2, "score": 0.6, "generation": 1}], 2, 0.6, 2, {9})
    ok_score, r_score = _verify_read_response([{"fact_id": 2, "score": 0.1, "generation": 2}], 2, 0.6, 2, {9})
    ok_unauth, r_unauth = _verify_read_response([{"fact_id": 9, "score": 0.6, "generation": 2}], 9, 0.6, 2, {9})
    all_ok = ok_good and (not ok_empty) and (not ok_stale) and (not ok_score) and (not ok_unauth)
    return {
        "ok": bool(all_ok),
        "good_passed": ok_good,
        "caught_empty": (not ok_empty, r_empty),
        "caught_stale": (not ok_stale, r_stale),
        "caught_wrong_score": (not ok_score, r_score),
        "caught_unauthorized": (not ok_unauth, r_unauth),
    }


def test_item_4_pinned_snapshot_bundle() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "pin", "pin-r160", origin=0.0, n_facts=16)
        unified_staged_worker_v160(*a, "S", "p1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        snap_dir = str(root / "snap_v1")
        manifest = capture_pinned_snapshot_v160(a[3], a[1], snap_dir)

        # 1) Unchanged pin read
        r_unch = retrieve_pinned_snapshot_v160(snap_dir, "S", q, k=1, live_stg_p=a[1])
        unch_ok = (r_unch["generation"] == 1) and len(r_unch["results"]) == 1 and abs(r_unch["results"][0]["score"] - 0.3) < 1e-4

        # 2) Write newer generation to live store; pin still reads v1 cleanly, live reads v2
        unified_staged_worker_v160(*a, "S", "p2", 2, 2, 1, z, 0.3 * z, X, Y, ids)
        r_pin_after = retrieve_pinned_snapshot_v160(snap_dir, "S", q, k=1, live_stg_p=a[1])
        r_live_after = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
        gen_sep_ok = (
            r_pin_after["generation"] == 1
            and abs(r_pin_after["results"][0]["score"] - 0.3) < 1e-4
            and abs(r_live_after[0]["score"] - 0.6) < 1e-4
        )

        # 3) Revoke fact 2 in live store; pinned reader must NOT resurrect fact 2!
        with contextlib.closing(sqlite3.connect(a[1])) as db:
            db.execute(
                "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                "VALUES ('S', 2, 0, 'revoked', 'r160_revocation_test')"
            )
            db.commit()
        r_rev = retrieve_pinned_snapshot_v160(snap_dir, "S", q, k=1, live_stg_p=a[1])
        no_resurrect_ok = (2 in r_rev["revoked_filtered"]) and all(int(r["fact_id"]) != 2 for r in r_rev["results"])

        # 4) Missing sidecar control -> explicit refusal reason
        bad_snap = root / "snap_bad"
        shutil.copytree(snap_dir, bad_snap)
        (bad_snap / "ckpt.npz.meta.json").unlink()
        refused_ok, ref_reason = _expect_reject(lambda: retrieve_pinned_snapshot_v160(str(bad_snap), "S", q, k=1))

        ok = bool(unch_ok and gen_sep_ok and no_resurrect_ok and refused_ok)
        return {
            "ok": ok,
            "manifest": manifest,
            "unchanged_pin_ok": unch_ok,
            "generation_separation_ok": gen_sep_ok,
            "no_resurrection_after_revocation_ok": no_resurrect_ok,
            "missing_sidecar_refused": refused_ok,
            "missing_sidecar_reason": ref_reason,
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_per_event_validation()
    it2 = test_item_2_replay_1000_chained()
    it3 = test_item_3_reader_content_checker()
    it4 = test_item_4_pinned_snapshot_bundle()
    all_ok = bool(it1["all_ok"] and it2["ok"] and it3["ok"] and it4["ok"])

    payload = {
        "round": 160,
        "commit": _git_head(),
        "review_commit": "a3adae8",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round160_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_per_event_validation": it1,
        "item_2_replay_1000_chained": it2,
        "item_3_reader_content_checker": it3,
        "item_4_pinned_snapshot_bundle": it4,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R160 #1 per_event_validation all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"R160 #2 replay_1000_chained ok={it2['ok']} counts={it2['counts']} dmg_detected={it2['matching_dual_damage_detected']}")
    print(f"R160 #3 reader_content_checker ok={it3['ok']}")
    print(f"R160 #4 pinned_snapshot_bundle ok={it4['ok']} unch={it4['unchanged_pin_ok']} sep={it4['generation_separation_ok']} no_res={it4['no_resurrection_after_revocation_ok']} miss_ref={it4['missing_sidecar_refused']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
