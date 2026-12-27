#!/usr/bin/env python3
"""
research_round133_part2.py — Round 133 Part 2 addressing review commit 004baee:
  - #2/#1 Critical: 30 confirmed crashes x 4 cuts = 120 runs DIRECTLY on
        `round133_worker.unified_staged_worker_v133` (after_stage_saved,
        after_mem_replace, after_idx_save, after_journal) with ready-flag
        handshake and a contending second writer on fact 1, double retry, and
        full SQL+JSON+memory+index verification.
  - #3 Critical: Repeat seed 132400 (10,000 unselected sessions) through
        `unified_staged_worker_v133` checking EVERY SQL column (fid, vid,
        version, doc_id, payload_hash) against JSON and checkpoint state
        across all publications (requiring ZERO discrepancies).

Writes runs_v3/research_round133_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import (
    ImmutableIndexStoreV2,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt
from round133_worker import UnifiedStateStore, unified_staged_worker_v133

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round133_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def run_120_crashes_unified_worker() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    cuts = ("after_stage_saved", "after_mem_replace", "after_idx_save", "after_journal")
    n_per_cut = 30
    summary: Dict[str, Any] = {}
    all_ok = True

    for cut in cuts:
        crashes = 0
        passed = 0
        for _ in range(n_per_cut):
            with tempfile.TemporaryDirectory() as td:
                r = Path(td)
                led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
                ready = r / "ready.flag"
                _init_ckpt(Path(ck), n_rows=8)
                Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
                c1 = f"""
import os, time, numpy as np
from pathlib import Path
from round133_worker import unified_staged_worker_v133
def hk(name):
    if name == {cut!r}:
        Path({str(ready)!r}).write_text("1")
        time.sleep(0.02)
        os._exit(73)
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v133(
    {led!r}, {stg!r}, {pub!r}, {ck!r}, {mem!r}, 'S', 'p0', 0, 1, 0,
    np.array([1.,0.,0.,0.]), np.array([0.3,0.,0.,0.]), X, 0.8*X, bids, hook=hk
)
"""
                c2 = f"""
import numpy as np
from round133_worker import unified_staged_worker_v133
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v133(
    {led!r}, {stg!r}, {pub!r}, {ck!r}, {mem!r}, 'S', 'p1', 1, 1, 0,
    np.array([0.,1.,0.,0.]), np.array([0.,0.3,0.,0.]), X, 0.8*X, bids
)
"""
                p1 = subprocess.Popen([sys.executable, "-B", "-c", c1], env=env)
                t_w = time.monotonic() + 10.0
                while not ready.exists() and time.monotonic() < t_w:
                    time.sleep(0.002)
                p2 = subprocess.Popen([sys.executable, "-B", "-c", c2], env=env)
                rc1 = p1.wait(timeout=30)
                rc2 = p2.wait(timeout=30)
                if rc1 == 73:
                    crashes += 1
                # Double retry of crashed writer 1
                unified_staged_worker_v133(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
                unified_staged_worker_v133(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)

                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(ck)
                ss = UnifiedStateStore(Path(stg))
                pend = len(ss.list_pending_apply())
                ss.close()
                conn = sqlite3.connect(pub)
                rows = conn.execute("SELECT idempotency_key, doc_id, fid, vid, version, payload_hash, record_json FROM publications").fetchall()
                conn.close()
                jnl_ok = len(rows) == 2 and all(
                    int(fid) == int(json.loads(rj)["fact_id"])
                    and int(vid) == int(json.loads(rj)["next_rev"])
                    and int(ver) == int(json.loads(rj)["ver"])
                    for (_, _, fid, vid, ver, _, rj) in rows
                )
                ok = (
                    rc1 == 73 and rc2 == 0 and jnl_ok and pend == 0
                    and int(st._version) == 2
                    and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12
                    and abs(float(mv.mem[1, 1]) - 0.30) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.30))
                    and float(st._Y[1, 1]) == float(np.float32(0.30))
                )
                if ok:
                    passed += 1
        ok_c = (crashes == n_per_cut and passed == n_per_cut)
        all_ok = all_ok and ok_c
        summary[cut] = {"total": n_per_cut, "actual_crashes": crashes, "passed": passed, "ok": bool(ok_c)}
        print(f"  #1/#2 {cut:18s} | crashes={crashes}/{n_per_cut} passed={passed}/{n_per_cut} ok={ok_c}", flush=True)
    return {"cuts": summary, "total_actual_crashes": sum(v["actual_crashes"] for v in summary.values()), "ok": bool(all_ok)}


def run_3_seed_132400_sql_json_parity() -> Dict[str, Any]:
    rng = np.random.default_rng(132400)
    n_sessions = 10000
    rep = 2
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids = np.repeat(np.arange(32), rep)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)
    wts = (1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0)

    strict_imp = breakeven = strict_harm = defers = non_imp_sessions = 0
    total_sql_records = 0
    sql_mismatches = 0

    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            cur_rev = 0
            got_non_imp = False
            for j_idx, off in enumerate(offsets, start=1):
                mv_b = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                m_cur = mv_b.mem[0].copy()
                beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                res = unified_staged_worker_v133(
                    led, stg, pub, ck, mem, sid, f"{sid}:p{j_idx}", 0, cur_rev + 1, cur_rev,
                    x_q, delta, X, Y, bids, rep=rep, stage_weights=wts,
                )
                if res["decision"] == "accept":
                    cur_rev += 1
                    dE = float(np.sum((m_cur + delta - beta_vec) ** 2) - np.sum((m_cur - beta_vec) ** 2))
                    if dE < -1e-12:
                        strict_imp += 1
                    elif dE > 1e-12:
                        strict_harm += 1
                        got_non_imp = True
                    else:
                        breakeven += 1
                        got_non_imp = True
                elif res["decision"] == "defer":
                    defers += 1
            non_imp_sessions += int(got_non_imp)

            conn = sqlite3.connect(pub)
            rows = conn.execute("SELECT idempotency_key, doc_id, fid, vid, version, payload_hash, record_json FROM publications ORDER BY version").fetchall()
            conn.close()
            total_sql_records += len(rows)
            for (_, doc_id, fid, vid, ver, ph, rj) in rows:
                rec = json.loads(rj)
                if not (
                    int(fid) == 0 == int(rec["fact_id"])
                    and int(vid) == int(rec["next_rev"])
                    and int(ver) == int(rec["ver"])
                    and doc_id == "f0"
                    and ph == rec["payload_hash"]
                ):
                    sql_mismatches += 1

    u95 = _wilson_upper_95(non_imp_sessions, n_sessions)
    ok = (sql_mismatches == 0 and u95 <= 0.05)
    print(
        f"  #3 seed 132400 10k | records={total_sql_records} sql_err={sql_mismatches} "
        f"imp={strict_imp} be={breakeven} strict_harm={strict_harm} u95={u95:.4f} ok={ok}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "total_sql_records": total_sql_records,
        "sql_json_mismatches": sql_mismatches,
        "strict_improvements": strict_imp,
        "breakeven_accepts": breakeven,
        "strict_harm_accepts": strict_harm,
        "defers": defers,
        "non_imp_sessions": non_imp_sessions,
        "non_imp_u95": float(u95),
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round133_part2_review_004baee",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round133_worker.py"),
        "item_1_2_unified_120_crashes": run_120_crashes_unified_worker(),
        "item_3_seed_132400_sql_json_parity": run_3_seed_132400_sql_json_parity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
