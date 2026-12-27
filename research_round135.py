#!/usr/bin/env python3
"""
research_round135.py — Round 135 verification suite addressing review commit
68a1e8f (#1-#3 + #5 batch latency):
  - #1 Critical: Malformed inputs (fact_id=-1, fact_id=99, empty prop_id,
        zero weight (0, 0.5, 0.5)) rejected BEFORE any mutation/reservation;
        next valid request receives the FIRST allowance (0.025).
  - #2 Critical: Already-stranded invalid pending_apply intents (fact_id=-1,
        empty prop_id) are quarantined with status='invalid_quarantined' so
        subsequent valid writes succeed cleanly.
  - #3 Critical: Committed replay revalidates consumed stage prefixes (edited
        row raises ValueError; appended unrelated rows succeed).
  - #5 High: Batch shortlist latency (batches 1, 10, 50) separating batch
        completion time from amortized ms/query for INT4 unpack vs predecoded
        FP32 scan.

Writes runs_v3/research_round135/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt
from research_round126 import _pack_int4, _unpack_int4
from round135_worker import UnifiedStateStoreV135, unified_staged_worker_v135

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round135"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_validate_before_mutation() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    results = {}
    for label, pid, fid, wts in (
        ("neg_fact_id", "p_neg", -1, (1 / 9, 2 / 9, 6 / 9)),
        ("oob_fact_id", "p_oob", 99, (1 / 9, 2 / 9, 6 / 9)),
        ("empty_prop_id", "", 0, (1 / 9, 2 / 9, 6 / 9)),
        ("zero_weight", "p_zw", 0, (0.0, 0.5, 0.5)),
    ):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
            raised = False
            try:
                unified_staged_worker_v135(led, stg, pub, ck, mem, "S", pid, fid, 1, 0, x0, d0, X, 0.8 * X, bids, stage_weights=wts)
            except (ValueError, IndexError):
                raised = True
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            spent_before = float(RiskBudgetLedger(led, session_id="S").total_spent) if Path(led).exists() else 0.0
            # Next valid request MUST receive FIRST allowance (0.025)
            rv = unified_staged_worker_v135(led, stg, pub, ck, mem, "S", "p_valid", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
            ok = (raised and spent_before == 0.0 and rv["decision"] == "accept" and abs(rv["spent"] - 0.025) < 1e-12 and int(st._version) == 0 and np.all(mv.mem == 0.0))
            results[label] = {"raised": raised, "spent_before": spent_before, "valid_spent": rv["spent"], "ok": bool(ok)}
            assert ok, f"failed {label}: {results[label]}"
    print(f"  #1 validate before mutation | ok=True cases={list(results.keys())}", flush=True)
    return {"cases": results, "ok": True}


def run_2_quarantine_stranded_intents() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    for label, bad_pid, bad_fid in (("stranded_neg_fid", "p_bad_neg", -1), ("stranded_empty_pid", "", 0)):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
            ss = UnifiedStateStoreV135(Path(stg))
            ss.put_proposal(bad_pid, "S", "hbad", bad_fid, 0, 1, x0, np.zeros(4), d0, 0.025, (8, 16, 32), (1 / 9, 2 / 9, 6 / 9), 2)
            ss.set_status(bad_pid, "pending_apply")
            ss.close()
            rv = unified_staged_worker_v135(led, stg, pub, ck, mem, "S", "p_ok", 1, 1, 0, x0, d0, X, 0.8 * X, bids)
            ss = UnifiedStateStoreV135(Path(stg))
            bad_status = str(ss.get_proposal(bad_pid)[12])
            ss.close()
            ok = (bad_status == "invalid_quarantined" and rv["decision"] == "accept")
            cases[label] = {"bad_status": bad_status, "valid_dec": rv["decision"], "ok": bool(ok)}
            assert ok
    print(f"  #2 quarantine stranded intents | ok=True cases={cases}", flush=True)
    return {"cases": cases, "ok": True}


def run_3_replay_revalidates_evidence() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    Y = 0.80 * X
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=8)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
        r1 = unified_staged_worker_v135(led, stg, pub, ck, mem, "S", "pr", 0, 1, 0, x0, d0, X, Y, bids)
        assert r1["decision"] == "accept"
        # Appending unrelated batch 99 succeeds
        X_app = np.vstack([X, np.array([[1., 0., 0., 0.], [1., 0., 0., 0.]])])
        Y_app = np.vstack([Y, np.array([[0.8, 0., 0., 0.], [0.8, 0., 0., 0.]])])
        b_app = np.concatenate([bids, np.array([99, 99])])
        r_app = unified_staged_worker_v135(led, stg, pub, ck, mem, "S", "pr", 0, 1, 0, x0, d0, X_app, Y_app, b_app)
        assert r_app["replayed"] is True
        # Editing a consumed row raises ValueError
        Y_ed = Y.copy()
        Y_ed[0, 0] += 0.1
        edit_rejected = False
        try:
            unified_staged_worker_v135(led, stg, pub, ck, mem, "S", "pr", 0, 1, 0, x0, d0, X, Y_ed, bids)
        except ValueError:
            edit_rejected = True
        assert edit_rejected
    print(f"  #3 replay evidence validation | ok=True append_ok=True edit_rejected={edit_rejected}", flush=True)
    return {"append_allowed": True, "edit_rejected": bool(edit_rejected), "ok": True}


def run_5_shortlist_batch_latency() -> Dict[str, Any]:
    N, d, chunk = 100000, 384, 4096
    rng = np.random.default_rng(135500)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    predec = [_norm_rows(_unpack_int4(pk[s:min(N, s + chunk)], sc[s:min(N, s + chunk)])).astype(np.float32) for s in range(0, N, chunk)]
    out = {}
    for bs in (1, 10, 50):
        Q = _norm_rows(D[:bs] + 0.35 * rng.normal(size=(bs, d))).astype(np.float32)
        t_int4, t_pre = [], []
        for _ in range(10):
            t0 = time.perf_counter()
            cur_sc = np.full((bs, 16), -1e9, dtype=np.float32)
            cur_id = np.full((bs, 16), -1, dtype=np.int64)
            for s in range(0, N, chunk):
                blk = _norm_rows(_unpack_int4(pk[s:min(N, s + chunk)], sc[s:min(N, s + chunk)])).astype(np.float32)
                scs = Q @ blk.T
                part = np.argpartition(-scs, 15, axis=1)[:, :16]
                all_sc = np.hstack([cur_sc, np.take_along_axis(scs, part, axis=1)])
                all_id = np.hstack([cur_id, s + part])
                kp = np.argpartition(-all_sc, 15, axis=1)[:, :16]
                cur_sc = np.take_along_axis(all_sc, kp, axis=1)
                cur_id = np.take_along_axis(all_id, kp, axis=1)
            t_int4.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            cur_sc2 = np.full((bs, 16), -1e9, dtype=np.float32)
            cur_id2 = np.full((bs, 16), -1, dtype=np.int64)
            for idx, s in enumerate(range(0, N, chunk)):
                scs = Q @ predec[idx].T
                part = np.argpartition(-scs, 15, axis=1)[:, :16]
                all_sc = np.hstack([cur_sc2, np.take_along_axis(scs, part, axis=1)])
                all_id = np.hstack([cur_id2, s + part])
                kp = np.argpartition(-all_sc, 15, axis=1)[:, :16]
                cur_sc2 = np.take_along_axis(all_sc, kp, axis=1)
                cur_id2 = np.take_along_axis(all_id, kp, axis=1)
            t_pre.append((time.perf_counter() - t1) * 1000.0)
        med_i = float(np.median(t_int4))
        med_p = float(np.median(t_pre))
        out[f"batch_{bs}"] = {
            "int4_unpack_batch_ms": med_i, "int4_amort_ms": med_i / bs,
            "predecoded_batch_ms": med_p, "predecoded_amort_ms": med_p / bs,
            "speedup": med_i / med_p if med_p > 0 else 0.0,
        }
        print(f"  #5 batch={bs:2d} | int4={med_i:.1f}ms ({med_i/bs:.2f}/q) vs predec={med_p:.1f}ms ({med_p/bs:.2f}/q) speedup={med_i/med_p:.1f}x", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round135_review_68a1e8f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round135_worker.py"),
        "item_1_validate_before_mutation": run_1_validate_before_mutation(),
        "item_2_quarantine_stranded_intents": run_2_quarantine_stranded_intents(),
        "item_3_replay_revalidates_evidence": run_3_replay_revalidates_evidence(),
        "item_5_shortlist_batch_latency": run_5_shortlist_batch_latency(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
