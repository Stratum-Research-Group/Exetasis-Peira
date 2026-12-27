#!/usr/bin/env python3
"""
research_round136.py — Round 136 verification suite addressing review commit
1efd399 (#1, #2, #3 + 120 same-fact crash matrix):
  - #1 Critical: Exact silent-loss reproducer (A: +0.30 exits after_stage_saved;
        B: +0.20 expecting rev 1 drains A first -> MUST produce 0.50, NEVER 0.20!)
        plus 120 confirmed crashes (30 x 4 cuts) directly on `round136_worker.py`.
  - #2 Critical: Legacy stranded corrupted memory (fact_id=-1 mutating last row,
        empty prop_id mutating row 0) repaired cleanly from committed checkpoint.
  - #3 Critical: Dimension mismatch (delta width != mem/idx width) and FP64
        target overflowing FP32 range rejected BEFORE ledger reservation (next
        valid request retains FIRST allowance 0.025).

Writes runs_v3/research_round136/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt
from round136_worker import UnifiedStateStoreV136, unified_staged_worker_v136

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round136"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_post_drain_reload_and_120_crashes() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    cuts = ("after_stage_saved", "after_mem_replace", "after_idx_save", "after_journal")
    n_per = 30
    summary = {}
    all_ok = True

    for cut in cuts:
        crashes = passed = 0
        for _ in range(n_per):
            with tempfile.TemporaryDirectory() as td:
                r = Path(td)
                led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
                ready = r / "ready.flag"
                _init_ckpt(Path(ck), n_rows=8)
                Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
                cA = f"""
import os, time, numpy as np
from pathlib import Path
from round136_worker import unified_staged_worker_v136
def hk(name):
    if name == {cut!r}:
        Path({str(ready)!r}).write_text("1")
        time.sleep(0.02)
        os._exit(73)
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v136({led!r},{stg!r},{pub!r},{ck!r},{mem!r},'S','pA',0,1,0,np.array([1.,0.,0.,0.]),np.array([0.3,0.,0.,0.]),X,0.8*X,bids,hook=hk)
"""
                cB = f"""
import numpy as np
from round136_worker import unified_staged_worker_v136
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v136({led!r},{stg!r},{pub!r},{ck!r},{mem!r},'S','pB',0,2,1,np.array([1.,0.,0.,0.]),np.array([0.2,0.,0.,0.]),X,1.0*X,bids)
"""
                pA = subprocess.Popen([sys.executable, "-B", "-c", cA], env=env)
                tw = time.monotonic() + 10.0
                while not ready.exists() and time.monotonic() < tw:
                    time.sleep(0.002)
                pB = subprocess.Popen([sys.executable, "-B", "-c", cB], env=env)
                rcA = pA.wait(timeout=30)
                rcB = pB.wait(timeout=30)
                if rcA == 73:
                    crashes += 1
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(ck)
                jnl = PublicationJournal(pub, session_id="S").list_records()
                # MUST be 0.30 + 0.20 = 0.50 EVERY SINGLE TIME (NEVER 0.20!)
                ok = (
                    rcA == 73 and rcB == 0
                    and len(jnl) == 2 and int(st._version) == 2
                    and abs(float(mv.mem[0, 0]) - 0.50) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.50))
                )
                if ok:
                    passed += 1
        ok_c = (crashes == n_per and passed == n_per)
        all_ok = all_ok and ok_c
        summary[cut] = {"actual_crashes": crashes, "passed": passed, "ok": bool(ok_c)}
        print(f"  #1 same-fact {cut:18s} | crashes={crashes}/{n_per} passed={passed}/{n_per} (0.50 verified) ok={ok_c}", flush=True)
    return {"cuts": summary, "total_actual_crashes": sum(v["actual_crashes"] for v in summary.values()), "ok": bool(all_ok)}


def run_2_repair_legacy_corrupted_memory() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    for label, bad_pid, bad_fid, corrupt_row in (("legacy_neg_fid", "p_neg", -1, -1), ("legacy_empty_pid", "", 0, 0)):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            corrupt = np.zeros((8, 4), dtype=np.float64)
            corrupt[corrupt_row, 0] = 0.30  # uncommitted corruption matching Round 134 edges
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(corrupt).save_state()))
            ss = UnifiedStateStoreV136(Path(stg))
            ss.put_proposal(bad_pid, "S", "hbad", bad_fid, 0, 1, x0, np.zeros(4), d0, 0.025, (8, 16, 32), (1 / 9, 2 / 9, 6 / 9), 2)
            ss.set_status(bad_pid, "pending_apply")
            ss.close()
            # Unrelated valid write on fact 1 MUST trigger repair of corrupted row AND succeed
            rv = unified_staged_worker_v136(led, stg, pub, ck, mem, "S", "p_ok", 1, 1, 0, x0, d0, X, 0.8 * X, bids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            ss = UnifiedStateStoreV136(Path(stg))
            status = str(ss.get_proposal(bad_pid)[12])
            ss.close()
            ok = (rv["decision"] == "accept" and status == "invalid_quarantined_repaired" and float(mv.mem[corrupt_row, 0]) == 0.0 and abs(float(mv.mem[1, 0]) - 0.30) < 1e-12)
            cases[label] = {"status": status, "repaired_row_val": float(mv.mem[corrupt_row, 0]), "fact1_val": float(mv.mem[1, 0]), "ok": bool(ok)}
            assert ok
    print(f"  #2 legacy repair | ok=True cases={cases}", flush=True)
    return {"cases": cases, "ok": True}


def run_3_dim_and_fp32_range_before_reserve() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    for label, d_vec, Y_in in (
        ("delta_width_mismatch", np.array([0.30, 0.0]), 0.8 * X[:, :2]),
        ("fp32_overflow_target", np.array([1e300, 0.0, 0.0, 0.0]), 0.8 * X),
    ):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
            raised = False
            try:
                unified_staged_worker_v136(led, stg, pub, ck, mem, "S", "pbad", 0, 1, 0, x0, d_vec, X, Y_in, bids)
            except ValueError:
                raised = True
            spent_before = float(RiskBudgetLedger(led, session_id="S").total_spent) if Path(led).exists() else 0.0
            rv = unified_staged_worker_v136(led, stg, pub, ck, mem, "S", "pvalid", 0, 1, 0, x0, np.array([0.30, 0., 0., 0.]), X, 0.8 * X, bids)
            ok = (raised and spent_before == 0.0 and rv["decision"] == "accept" and abs(rv["spent"] - 0.025) < 1e-12)
            cases[label] = {"raised": raised, "spent_before": spent_before, "valid_spent": rv["spent"], "ok": bool(ok)}
            assert ok
    print(f"  #3 dim & fp32 overflow before reserve | ok=True cases={list(cases.keys())}", flush=True)
    return {"cases": cases, "ok": True}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round136_review_1efd399",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round136_worker.py"),
        "item_1_same_fact_120_crashes": run_1_post_drain_reload_and_120_crashes(),
        "item_2_repair_legacy_corrupted_memory": run_2_repair_legacy_corrupted_memory(),
        "item_3_dim_and_fp32_range_before_reserve": run_3_dim_and_fp32_range_before_reserve(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
