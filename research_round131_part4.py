#!/usr/bin/env python3
"""
research_round131_part4.py — Round 131 Part 4 addressing High item #5 (Linux)
from review commit 6efeac6:
  - #5 High: 30 schedules per cut (60 total 3-writer runs) crashing writer 1
        immediately after PublicationJournal.record_once (journal_append) and
        immediately after DecisionStore.mark_committed (completion_mark),
        followed by double recovery and a distinct late ID, verifying legal
        serial equivalence (version, journal_len, spend, rows, pending == 0).

Writes runs_v3/research_round131_part4/results.json and MANIFEST.sha256.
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
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round131_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_5_journal_and_completion_cuts() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    summary: Dict[str, Any] = {}
    all_ok = True
    for cut_name in ("journal_append", "completion_mark"):
        passed = 0
        outcomes = {"v1_first_crashed_recovered": 0, "v2_first_v1_superseded": 0}
        n_sched = 30
        for _ in range(n_sched):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
                _init_ckpt(Path(ck), n_rows=8)
                Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
                a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
                a2 = (led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
                a3 = (led, dec, pub, ck, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1)
                if cut_name == "journal_append":
                    patch = """
orig = v2.PublicationJournal.record_once
def cut(self, *a, **kw):
    res = orig(self, *a, **kw)
    os._exit(73)
v2.PublicationJournal.record_once = cut
"""
                else:
                    patch = """
orig = v2.DecisionStore.mark_committed
def cut(self, *a, **kw):
    res = orig(self, *a, **kw)
    os._exit(73)
v2.DecisionStore.mark_committed = cut
"""
                c1 = f"import os, manifold_v2 as v2, research_round124 as r\n{patch}\nr._worker_v124(*{a1!r})"
                c2 = f"import research_round124 as r; r._worker_v124(*{a2!r})"
                c3 = f"import research_round124 as r; r._worker_v124(*{a3!r})"
                p1 = subprocess.Popen([sys.executable, "-B", "-c", c1], env=env)
                p2 = subprocess.Popen([sys.executable, "-B", "-c", c2], env=env)
                p3 = subprocess.Popen([sys.executable, "-B", "-c", c3], env=env)
                rc1 = p1.wait(timeout=30)
                rc2 = p2.wait(timeout=30)
                rc3 = p3.wait(timeout=30)
                _worker_v124(*a1)
                _worker_v124(*a1)
                _worker_v124(led, dec, pub, ck, mem, "S", "f0:v0_late", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)

                st = ImmutableIndexStoreV2.load_checkpoint(ck)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                jnl = PublicationJournal(pub, session_id="S").list_records()
                spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
                pend = len(DecisionStore(dec, session_id="S").list_pending())
                legal_v1 = (
                    rc1 == 73 and rc2 == 0 and rc3 == 0
                    and int(st._version) == 3 and len(jnl) == 3
                    and abs(spent - 0.0375) < 1e-12 and pend == 0
                    and abs(float(mv.mem[0, 0]) - 0.51) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.51))
                    and float(st._Y[1, 1]) == float(np.float32(0.30))
                )
                legal_v2 = (
                    rc1 == 0 and rc2 == 0 and rc3 == 0
                    and int(st._version) == 2 and len(jnl) == 2
                    and abs(spent - 0.03333333333333333) < 1e-10 and pend == 0
                    and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.30))
                    and float(st._Y[1, 1]) == float(np.float32(0.30))
                )
                if legal_v1:
                    passed += 1
                    outcomes["v1_first_crashed_recovered"] += 1
                elif legal_v2:
                    passed += 1
                    outcomes["v2_first_v1_superseded"] += 1
        ok_c = (passed == n_sched)
        all_ok = all_ok and ok_c
        summary[cut_name] = {"total": n_sched, "passed": passed, "outcomes": outcomes, "ok": bool(ok_c)}
        print(f"  #5 {cut_name} | passed={passed}/{n_sched} outcomes={outcomes}", flush=True)
    return {"cuts": summary, "ok": bool(all_ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round131_part4_review_6efeac6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_journal_and_completion_cuts": run_5_journal_and_completion_cuts(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
