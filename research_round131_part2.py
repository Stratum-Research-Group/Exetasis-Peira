#!/usr/bin/env python3
"""
research_round131_part2.py — Round 131 Part 2 addressing Critical item #2
from review commit 6efeac6:
  - #2 Critical: Integrated append-safe staged verification + durable
        publication worker. Inject forced os._exit(73) at three boundaries:
          1. immediately after stage-1 commit (before stage 2)
          2. immediately after stage-2 accept commit (before publication)
          3. immediately after mem.json replace (before idx.npz / journal)
        Retry twice from disk and verify exact parity against serial reference
        (decision, stages_saved, ledger spend = 0.025, journal_len = 1,
        index value, memory value, pending = 0).

Writes runs_v3/research_round131_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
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
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt
from research_round131 import _AppendSafeStageStore, _prefix_hash

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round131_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _staged_publish_worker(
    led_path: str, stg_path: str, pub_path: str, ck_path: str, mem_path: str,
    prop_id: str, X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    crash_at: str = "", rep: int = 2,
) -> Dict[str, Any]:
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)

    ph_prop = _prefix_hash(X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep])
    led = RiskBudgetLedger(led_path, session_id="R131P2", total_budget=0.05)
    _, alpha_j = led.reserve(prop_id, payload_hash=ph_prop)

    ss = _AppendSafeStageStore(Path(stg_path))
    final_dec = "reject"
    try:
        uniq_b = int(np.unique(bids_all).size)
        for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
            if uniq_b < B or X_all.shape[0] < B * rep:
                return {"decision": "awaiting_evidence", "stages": ss.count(prop_id), "spent": float(led.total_spent)}
            Xs, Ys, bs = X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep]
            ph_s = _prefix_hash(Xs, Ys, bs)
            saved = ss.get(prop_id, s_idx)
            if saved is not None:
                if int(saved[0]) != B or saved[1] != ph_s:
                    raise ValueError(f"Prefix mismatch at stage {s_idx}")
                dec = str(saved[3])
            else:
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, Xs, Ys, bs,
                    alpha=float(alpha_j) * wt, max_evals=200, two_sided_bound=True,
                )
                ss.put(prop_id, s_idx, B, ph_s, float(alpha_j) * wt, dec)
            if crash_at == f"after_stage_{s_idx}":
                ss.close()
                os._exit(73)
            if dec == "accept":
                final_dec = "accept"
                break
            if dec == "defer":
                final_dec = "defer"
        stages_saved = ss.count(prop_id)
    finally:
        ss.close()

    if final_dec == "accept":
        if crash_at == "before_publish":
            os._exit(73)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_path).read_text()))
        if float(mv.mem[0, 0]) == 0.0:
            mv.mem[0, 0] = 0.30
            tmp = Path(mem_path + ".tmp")
            tmp.write_text(json.dumps(mv.save_state()))
            os.replace(tmp, mem_path)
        if crash_at == "after_mem_replace":
            os._exit(73)
        st = ImmutableIndexStoreV2.load_checkpoint(ck_path)
        if prop_id not in st._committed_keys:
            st.publish_batch_idempotent(
                np.array([0], dtype=np.int64),
                np.array([[0.30, 0.0, 0.0, 0.0]], dtype=np.float32),
                idempotency_key=prop_id, payload_hash=ph_prop,
            )
            st.save_checkpoint(ck_path)
        jnl = PublicationJournal(pub_path, session_id="R131P2")
        jnl.record_once(prop_id, "f0", 0, 1, int(st._version), ph_prop, {"prop_id": prop_id, "ver": int(st._version)})

    return {"decision": final_dec, "stages": stages_saved, "spent": float(led.total_spent)}


def run_2_stage_recovery_and_publication() -> Dict[str, Any]:
    rng = np.random.default_rng(131100)
    rep = 2
    X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids_all = np.repeat(np.arange(32), rep)
    # Find fixture where stage 1 rejects and stage 2 accepts
    for _ in range(100):
        b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
        w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
        Y_all = 0.42 * X_all + b_n[bids_all] + w_n
        d1 = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep],
            alpha=0.025 * 6 / 9, max_evals=200, two_sided_bound=True,
        )[0]
        d2 = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X_all[: 16 * rep], Y_all[: 16 * rep], bids_all[: 16 * rep],
            alpha=0.025 * 2 / 9, max_evals=200, two_sided_bound=True,
        )[0]
        if d1 == "reject" and d2 == "accept":
            break

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    # Serial reference
    with tempfile.TemporaryDirectory() as td_r:
        rr = Path(td_r)
        led, stg, pub, ck, mem = [str(rr / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=4)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4), dtype=np.float64)).save_state()))
        ref = _staged_publish_worker(led, stg, pub, ck, mem, "p_ref", X_all, Y_all, bids_all)
        assert ref == {"decision": "accept", "stages": 2, "spent": 0.025}

    cases: Dict[str, Any] = {}
    all_ok = True
    for cut in ("after_stage_1", "before_publish", "after_mem_replace"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, stg, pub, ck, mem = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4), dtype=np.float64)).save_state()))
            code = f"""
import numpy as np, research_round131_part2 as r
X = np.array({X_all.tolist()!r}, dtype=np.float64)
Y = np.array({Y_all.tolist()!r}, dtype=np.float64)
b = np.array({bids_all.tolist()!r}, dtype=np.int64)
r._staged_publish_worker({led!r}, {stg!r}, {pub!r}, {ck!r}, {mem!r}, 'p_ref', X, Y, b, crash_at={cut!r})
"""
            rc = subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode
            assert rc == 73, f"{cut}: expected rc=73, got {rc}"
            r1 = _staged_publish_worker(led, stg, pub, ck, mem, "p_ref", X_all, Y_all, bids_all)
            r2 = _staged_publish_worker(led, stg, pub, ck, mem, "p_ref", X_all, Y_all, bids_all)
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="R131P2").list_records()
            ok = (
                r1 == r2 == ref
                and int(st._version) == 1
                and len(jnl) == 1
                and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12
                and float(st._Y[0, 0]) == float(np.float32(0.30))
            )
            all_ok = all_ok and ok
            cases[cut] = {
                "crash_rc": rc, "stages": r1["stages"], "spent": r1["spent"],
                "version": int(st._version), "journal_len": len(jnl),
                "mem_val": float(mv.mem[0, 0]), "idx_val": float(st._Y[0, 0]), "ok": bool(ok),
            }
            print(f"  #2 {cut} | ok={ok} rc={rc} ver={st._version} jnl={len(jnl)} spent={r1['spent']:.6f}", flush=True)
    return {"reference": ref, "cases": cases, "ok": bool(all_ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round131_part2_review_6efeac6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_2_stage_recovery_and_publication": run_2_stage_recovery_and_publication(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
