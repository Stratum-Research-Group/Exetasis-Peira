#!/usr/bin/env python3
"""
research_round223_part2_durability.py — Round 223 Part 2 (#7–#10)
against frozen `round223_worker.py` (`aa4e4144873b...`):
  - #7 Multi-pending queue reconciliation (`2, 4, 8, 16` pending proposals).
  - #8 Genuine 500 OS child exits (`os._exit(137)`) across all 5 boundaries
       (`after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`,
       `after_idx_save`, `after_journal`) using `unified_staged_worker_v223`
       with ZERO manual binding injection!
  - #9 Write-heavy soak (`2,000` ops, ~20% writes, 5 REAL OS subprocess
       restarts reconstructing from disk).
  - #10 Storage exhaustion (`ENOSPC`) during `unified_staged_worker_v223`
        checkpoint replacement + recovery after capacity restoration.

Writes runs_v3/research_round223_part2_durability/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round223_worker import (
    AuthBoundCompactCacheV223,
    _validate_journal_before_mutate_v217,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v223,
    unified_staged_worker_v223,
    update_eligibility_atomic_v166,
    validate_response_oracle_v223,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round223_part2_durability"
BOUNDARIES = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_child(td: str, boundary: str, trial: int) -> None:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    base = Path(td)
    a = (base / "mem.json", base / "stg.db", base / "pub.db", base / "idx.npz", base / "lock")
    # Reconstruct minimal arrays matching _setup_store
    n_facts = 16
    ids = [f"f{i}" for i in range(n_facts)]
    X = np.zeros((n_facts, d), dtype=np.float32)
    Y = np.zeros((n_facts, d), dtype=np.float32)
    for i in range(n_facts):
        X[i, 0] = 0.01
    def _hook(name: str) -> None:
        if name == boundary:
            os._exit(137)
    try:
        unified_staged_worker_v223(
            *a, "S", f"p1_{trial}", 2, 2, 1, z0, 0.15 * z0, X, Y, ids,
            ckpt_version=2, hook=_hook,
        )
    except Exception:
        os._exit(138)
    os._exit(0)


def _item7_multi_pending() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    out: Dict[str, Any] = {}
    all_ok = True
    for n in (2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), f"mp{n}", f"st-mp{n}", origin=0.0, n_facts=32)
            r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
            assert r0["ok"]
            sconn = sqlite3.connect(str(a[1]))
            for k in range(1, n + 1):
                sconn.execute(
                    "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, target_json, status) "
                    "VALUES (?, 'S', ?, ?, ?, ?, ?, 'pending_apply')",
                    (f"qp_{k}", f"ph_{k}", 2 + (k % 8), 0, 1, json.dumps([0.1] + [0.0] * 3)),
                )
            sconn.commit()
            sconn.close()
            rec = recover_and_reconcile_v223(a[1], a[3], journal_p=a[2], mem_p=a[4])
            ok = bool(rec.get("ok")) and bool(rec.get("predecessor_intact")) and bool(rec.get("requires_retry")) and (not rec.get("mutated"))
            out[f"n_{n}"] = {"ok": ok, "predecessor_intact": rec.get("predecessor_intact"), "requires_retry": rec.get("requires_retry"), "mutated": rec.get("mutated")}
            all_ok = all_ok and ok
    return {"ok": all_ok, "cases": out}


def _item8_500_genuine_exits() -> Dict[str, Any]:
    """5 x 100 genuine os._exit(137) exits using unified_staged_worker_v223
    (ZERO manual binding injection!)."""
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    counts: Dict[str, Any] = {}
    total_ok = 0
    for b in BOUNDARIES:
        b_ok = 0
        for trial in range(100):
            with tempfile.TemporaryDirectory() as td:
                a, ids, X, Y, *_ = _setup_store(Path(td), "c", "st-c", origin=0.0, n_facts=16)
                # Copy paths to canonical names expected by _crash_child
                tdp = Path(td)
                p_stg = tdp / "stg.db"; p_pub = tdp / "pub.db"; p_ck = tdp / "idx.npz"; p_mem = tdp / "mem.json"; p_lk = tdp / "lock"
                # Re-use _setup_store paths directly by moving/running wrapper
                r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
                assert r0["ok"]
                def _run_child(a_paths, b_name, tr, z_vec, Xm, Ym, ids_l):
                    def _hk(nm: str) -> None:
                        if nm == b_name:
                            os._exit(137)
                    unified_staged_worker_v223(
                        *a_paths, "S", f"p1_{tr}", 2, 2, 1, z_vec, 0.15 * z_vec, Xm, Ym, ids_l,
                        ckpt_version=2, hook=_hk,
                    )
                    os._exit(0)
                proc = ctx.Process(target=_run_child, args=(a, b, trial, z0, X, Y, ids))
                proc.start()
                proc.join(timeout=15)
                if proc.exitcode != 137:
                    continue
                rec1 = recover_and_reconcile_v223(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if not rec1.get("ok"):
                    continue
                if rec1.get("requires_retry"):
                    rr = unified_staged_worker_v223(*a, "S", f"p1_{trial}", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
                    if not rr.get("ok"):
                        continue
                rec2 = recover_and_reconcile_v223(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                if rec2.get("ok") and rec2.get("idempotent_noop") and jval["versions"] == [1, 2]:
                    b_ok += 1
        counts[b] = b_ok
        total_ok += b_ok
    return {"ok": total_ok == 500, "total_ok": total_ok, "total_trials": 500, "by_boundary": counts}


def _restart_verify_child(a_paths, sid: str, cur_gen: int, cur_sha: str, mv: int, revoked: bool, q_out) -> None:
    try:
        cache = AuthBoundCompactCacheV223()
        rec = recover_and_reconcile_v223(a_paths[1], a_paths[3], journal_p=a_paths[2], mem_p=a_paths[4])
        qv = np.eye(4, dtype=np.float32)[0]
        resp = cache.query_atomic_coherent_snapshot_v223(
            a_paths[3], a_paths[1], qv, "S", 7, 3, sid, cur_gen, mv, expected_ckpt_sha256=cur_sha
        )
        orc = validate_response_oracle_v223(resp, sid, cur_gen, mv, revoked_ids=[2] if revoked else [])
        q_out.put({"ok": bool(rec.get("ok")) and bool(orc["ok"]), "noop": bool(rec.get("idempotent_noop"))})
    except Exception as exc:
        q_out.put({"ok": False, "error": str(exc)})


def _item9_write_heavy_soak_restarts() -> Dict[str, Any]:
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV223()
    rng = random.Random(22309)
    n_ops = 2_000
    stats = {"writes": 0, "retries": 0, "revokes": 0, "reinstates": 0, "migrations": 0, "reads": 0, "restarts_ok": 0, "errors": 0, "disclosures": 0}
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "wh", "st-wh", origin=0.0, n_facts=32)
        r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        cur_gen, cur_sha = 1, r0["ckpt_sha256"]
        f_revs = {2: 1}
        last_w = ("p0", 2, 1, 0, 0.35 * z0, 1)
        auth_rev, mv, revoked = 1, 1, False
        update_eligibility_atomic_v166(a[1], "S", 0, auth_rev, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-wh", "S", mv, set(range(16)), set(range(16, 32)))

        for i in range(1, n_ops + 1):
            u = rng.random()
            if u < 0.15:
                fid = 2 + (i % 8)
                pr = f_revs.get(fid, 0); nr = pr + 1; ng = cur_gen + 1
                op_id = f"wh_{ng}"; dl = 0.0005 * z0
                rw = unified_staged_worker_v223(*a, "S", op_id, fid, nr, pr, z0, dl, X, Y, ids, ckpt_version=ng)
                if rw.get("ok"):
                    cur_gen, cur_sha = ng, rw["ckpt_sha256"]; f_revs[fid] = nr; last_w = (op_id, fid, nr, pr, dl, ng); stats["writes"] += 1
                else:
                    stats["errors"] += 1
            elif u < 0.25:
                op_id, fid, nr, pr, dl, gg = last_w
                rr = unified_staged_worker_v223(*a, "S", op_id, fid, nr, pr, z0, dl, X, Y, ids, ckpt_version=gg)
                if rr.get("ok") and rr.get("idempotent_replay"):
                    stats["retries"] += 1
                else:
                    stats["errors"] += 1
            elif u < 0.28:
                auth_rev += 1; revoked = not revoked
                update_eligibility_atomic_v166(a[1], "S", 2, auth_rev, "revoked" if revoked else "eligible", f"wh_{i}")
                stats["revokes" if revoked else "reinstates"] += 1
            elif u < 0.30:
                mv += 1
                publish_membership_snapshot_v179(a[1], "st-wh", "S", mv, set(range(16)), set(range(16, 32)))
                stats["migrations"] += 1
            else:
                resp = cache.query_atomic_coherent_snapshot_v223(
                    a[3], a[1], qv, "S", 7, 3, "st-wh", cur_gen, mv, expected_ckpt_sha256=cur_sha
                )
                if revoked and (2 in resp.get("ids", [])):
                    stats["disclosures"] += 1
                orc = validate_response_oracle_v223(resp, "st-wh", cur_gen, mv, revoked_ids=[2] if revoked else [])
                if orc["ok"]:
                    stats["reads"] += 1
                else:
                    stats["errors"] += 1

            if i % 400 == 0:
                q_out = ctx.Queue()
                p = ctx.Process(target=_restart_verify_child, args=(a, "st-wh", cur_gen, cur_sha, mv, revoked, q_out))
                p.start(); p.join(timeout=15)
                res_q = q_out.get() if not q_out.empty() else {"ok": False}
                if p.exitcode == 0 and res_q.get("ok"):
                    stats["restarts_ok"] += 1
                else:
                    stats["errors"] += 1

        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
    ok = stats["errors"] == 0 and stats["disclosures"] == 0 and stats["restarts_ok"] == 5 and jval["versions"] == list(range(1, cur_gen + 1))
    return {"ok": ok, "n_ops": n_ops, "final_gen": cur_gen, "stats": stats}


def _item10_enospc() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "eno", "st-eno", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        sha_v1 = _sha256_file(Path(a[3]))
        orig_rep = os.replace
        ck_abs = os.path.abspath(str(a[3]))

        def _enospc_rep(src: Any, dst: Any) -> None:
            if os.path.abspath(os.fspath(dst)) == ck_abs:
                raise OSError(errno.ENOSPC, "No space left on device")
            orig_rep(src, dst)

        caught_enospc = False
        os.replace = _enospc_rep  # type: ignore[assignment]
        try:
            unified_staged_worker_v223(*a, "S", "p1", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
        except OSError as exc:
            caught_enospc = (exc.errno == errno.ENOSPC)
        finally:
            os.replace = orig_rep  # type: ignore[assignment]
        sha_after_enospc = _sha256_file(Path(a[3]))
        r1 = unified_staged_worker_v223(*a, "S", "p1", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
        ok = caught_enospc and (sha_after_enospc == sha_v1) and bool(r1.get("ok"))
        return {"ok": ok, "caught_enospc": caught_enospc, "v1_intact": sha_after_enospc == sha_v1, "restored_write_ok": bool(r1.get("ok"))}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r7 = _item7_multi_pending()
    r8 = _item8_500_genuine_exits()
    r9 = _item9_write_heavy_soak_restarts()
    r10 = _item10_enospc()
    all_ok = r7["ok"] and r8["ok"] and r9["ok"] and r10["ok"]
    payload: Dict[str, Any] = {
        "round": "223_part2_durability",
        "commit": _git_head(),
        "review_commit": "3fd01b6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round223_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item7_multi_pending": r7,
        "item8_500_genuine_exits": r8,
        "item9_write_heavy_soak_restarts": r9,
        "item10_enospc": r10,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R223p2 ok={all_ok} #7={r7['ok']} #8={r8['total_ok']}/500 #9_gens={r9['final_gen']} restarts={r9['stats']['restarts_ok']} #10={r10['ok']} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
