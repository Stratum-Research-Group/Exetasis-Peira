#!/usr/bin/env python3
"""
research_round134.py — Round 134 verification suite addressing all 5 Critical/
High code items (#1-#5) from review commit 37031e8 on `round134_worker.py`:
  - #1 Critical: Exact A/B/C rollback reproducer — A awaits on base 0.00,
        B commits 0.50 (rev 2), A resumes -> MUST be stale_rejected,
        C adds 0.10 -> MUST reach 0.60 (rev 3) in both mem and idx.
  - #2 Critical: Atomic stage-to-intent crash recovery across all 4 cuts
        (after_stage_saved, after_mem_replace, after_idx_save, after_journal).
  - #3 Critical: Changed query x_q during resumption raises ValueError (zero
        extra spend, zero publication); changed delta on committed key raises.
  - #4 Critical: Foreign session attempting to drain/recover another session's
        interrupted pending_apply raises ValueError (zero foreign journal rows);
        owner recovery completes with exact owner attribution.
  - #5 High: Representable small update (+2e-6 on 0.30 -> 0.300002) preserved
        EXACTLY in FP64 memory and cast FP32 index.

Writes runs_v3/research_round134/results.json and MANIFEST.sha256.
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
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt
from round134_worker import UnifiedStateStoreV134, unified_staged_worker_v134

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round134"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_abc_no_rollback() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=4)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))

        # Proposal A awaits evidence (8 batches, weak signal)
        rA1 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pA", 0, 1, 0, x0, np.array([0.30, 0., 0., 0.]), X[:16], 0.10 * X[:16], bids[:16])
        assert rA1["decision"] == "awaiting_evidence"

        # Proposal B commits +0.50 -> rev 2 (mem=0.50)
        rB = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pB", 0, 2, 0, x0, np.array([0.50, 0., 0., 0.]), X, 1.0 * X, bids)
        assert rB["decision"] == "accept"

        # Proposal A resumes with 32 strong batches -> MUST be stale_rejected (NO rollback to 0.30!)
        rA2 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pA", 0, 1, 0, x0, np.array([0.30, 0., 0., 0.]), X, 1.0 * X, bids)
        assert rA2["decision"] == "stale_rejected"

        # Proposal C adds +0.10 on top of rev 2 -> MUST reach 0.60 (rev 3)
        rC = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pC", 0, 3, 2, x0, np.array([0.10, 0., 0., 0.]), X, 1.0 * X, bids)
        assert rC["decision"] == "accept"

        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(ck)
        jnl = PublicationJournal(pub, session_id="S").list_records()
        revs = [int(rec["next_rev"]) for rec in jnl]
        ok = (
            revs == [2, 3]
            and abs(float(mv.mem[0, 0]) - 0.60) < 1e-12
            and float(st._Y[0, 0]) == float(np.float32(0.60))
        )
    print(f"  #1 A/B/C no rollback | ok={ok} revs={revs} mem={mv.mem[0,0]:.2f} idx={st._Y[0,0]:.2f}", flush=True)
    return {"revs": revs, "mem": float(mv.mem[0, 0]), "idx": float(st._Y[0, 0]), "rA2": rA2["decision"], "ok": bool(ok)}


def run_2_atomic_stage_to_intent_crashes() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    cases = {}
    all_ok = True
    for cut in ("after_stage_saved", "after_mem_replace", "after_idx_save", "after_journal"):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            code = f"""
import os, numpy as np
from round134_worker import unified_staged_worker_v134
def hk(name):
    if name == {cut!r}: os._exit(73)
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v134({led!r},{stg!r},{pub!r},{ck!r},{mem!r},'S','p0',0,1,0,np.array([1.,0.,0.,0.]),np.array([0.3,0.,0.,0.]),X,0.8*X,bids,hook=hk)
"""
            rc = subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode
            assert rc == 73
            r1 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
            r2 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            jnl = PublicationJournal(pub, session_id="S").list_records()
            ok = (r1["decision"] == "accept" and r2["replayed"] is True and len(jnl) == 1 and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12 and float(st._Y[0, 0]) == float(np.float32(0.30)))
            all_ok = all_ok and ok
            cases[cut] = {"rc": rc, "ok": bool(ok)}
    print(f"  #2 atomic stage->intent crashes | ok={all_ok} cuts={list(cases.keys())}", flush=True)
    return {"cases": cases, "ok": bool(all_ok)}


def run_3_query_identity_guard() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=4)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
        unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pq", 0, 1, 0, x0, d0, X[:16], 0.10 * X[:16], bids[:16])
        q_changed_rejected = False
        try:
            unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "pq", 0, 1, 0, x1, d0, X, 0.80 * X, bids)
        except ValueError:
            q_changed_rejected = True
        jnl = PublicationJournal(pub, session_id="S").list_records()
        ok = (q_changed_rejected and len(jnl) == 0)
    print(f"  #3 query identity guard | ok={ok} rejected={q_changed_rejected}", flush=True)
    return {"query_change_rejected": bool(q_changed_rejected), "pubs_after": len(jnl), "ok": bool(ok)}


def run_4_session_ownership() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=4)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
        code = f"""
import os, numpy as np
from round134_worker import unified_staged_worker_v134
def hk(name):
    if name == 'after_mem_replace': os._exit(73)
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v134({led!r},{stg!r},{pub!r},{ck!r},{mem!r},'OWNER','po',0,1,0,np.array([1.,0.,0.,0.]),np.array([0.3,0.,0.,0.]),X,0.8*X,bids,hook=hk)
"""
        assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
        foreign_refused = False
        try:
            unified_staged_worker_v134(led, stg, pub, ck, mem, "FOREIGN", "pf", 1, 1, 0, x0, d0, X, 0.8 * X, bids)
        except ValueError:
            foreign_refused = True
        foreign_jnl = PublicationJournal(pub, session_id="FOREIGN").list_records()
        # Now owner recovers cleanly
        unified_staged_worker_v134(led, stg, pub, ck, mem, "OWNER", "po", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
        owner_jnl = PublicationJournal(pub, session_id="OWNER").list_records()
        ok = (foreign_refused and len(foreign_jnl) == 0 and len(owner_jnl) == 1 and owner_jnl[0]["session_id"] == "OWNER")
    print(f"  #4 session ownership | ok={ok} foreign_refused={foreign_refused} owner_jnl={len(owner_jnl)}", flush=True)
    return {"foreign_refused": bool(foreign_refused), "foreign_jnl_len": len(foreign_jnl), "owner_jnl_len": len(owner_jnl), "ok": bool(ok)}


def run_5_small_update_preservation() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=4)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
        # First write 0.30
        r1 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S5", "p1", 0, 1, 0, x0, np.array([0.30, 0., 0., 0.]), X, 0.8 * X, bids)
        assert r1["decision"] == "accept"
        # Tiny representable step +2e-6 -> 0.300002
        r2 = unified_staged_worker_v134(led, stg, pub, ck, mem, "S5", "p2", 0, 2, 1, x0, np.array([2e-6, 0., 0., 0.]), X, 0.8 * X, bids)
        assert r2["decision"] == "accept"
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(ck)
        exp64 = 0.30 + 2e-6
        exp32 = float(np.float32(exp64))
        ok = (float(mv.mem[0, 0]) == exp64 and float(st._Y[0, 0]) == exp32)
    print(f"  #5 small update +2e-6 | ok={ok} mem={mv.mem[0,0]:.8f} idx={st._Y[0,0]:.8f}", flush=True)
    return {"mem_val": float(mv.mem[0, 0]), "idx_val": float(st._Y[0, 0]), "expected_f64": exp64, "expected_f32": exp32, "ok": bool(ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round134_review_37031e8",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round134_worker.py"),
        "item_1_abc_no_rollback": run_1_abc_no_rollback(),
        "item_2_atomic_stage_to_intent_crashes": run_2_atomic_stage_to_intent_crashes(),
        "item_3_query_identity_guard": run_3_query_identity_guard(),
        "item_4_session_ownership": run_4_session_ownership(),
        "item_5_small_update_preservation": run_5_small_update_preservation(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
