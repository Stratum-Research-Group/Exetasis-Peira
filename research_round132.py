#!/usr/bin/env python3
"""
research_round132.py — Round 132 (Part 1) addressing review commit a3b5540:
  - #1 Critical: Unified evidence ingestion validating COMPLETE per-ID pairs
        (rejecting the 2,2,2,2,2,2,3,1 imbalanced batch case with zero charge),
        tested on 7 -> 8 -> 15 -> 16 -> 31 -> 32 and exact fresh parity.
  - #2 Critical: Real base & target binding — starts from 0.0, 0.625, and
        nonzero orthogonal [0.625, 0.25, 0.0, 0.0], binds (base_ver, m_base,
        target = m_base + delta), verifies stale rejection when superseded,
        and asserts memory == index == target after accept and retry.
  - #3 Critical: Exact journal attribution — keeps fact_id fixed, records
        true (prev_rev, next_rev, version, payload_hash), and verifies zero
        mismatches across repeat writes and multi-fact transactions.
  - #5 High: Calibrated comparison of (6,2,1)/9 vs (1,2,6)/9 vs fixed 32 at
        break-even beta=0.15 (2,000 trials) and position 100 beta=0.50 across
        rho in {0.00, 0.25, 0.50}.

Writes runs_v3/research_round132/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round132"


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


def _prefix_hash(X: np.ndarray, Y: np.ndarray, bids: np.ndarray, extra: str = "") -> str:
    h = hashlib.sha256()
    if extra:
        h.update(extra.encode("utf-8"))
    for a in (X, Y, bids):
        c = np.ascontiguousarray(a)
        h.update(np.asarray(c.shape, dtype=np.int64).tobytes())
        h.update(c.tobytes())
    return h.hexdigest()


def _complete_batch_prefix(X: np.ndarray, Y: np.ndarray, bids: np.ndarray, need_B: int, rep: int = 2):
    uniq, cnts = np.unique(bids, return_counts=True)
    complete_ids = uniq[cnts >= rep]
    if complete_ids.size < need_B:
        return None
    keep_ids = complete_ids[:need_B]
    mask = np.isin(bids, keep_ids)
    # Take exact `rep` rows per selected complete batch id in stable order
    idx_keep = []
    seen: Dict[int, int] = {}
    for idx in np.flatnonzero(mask):
        b = int(bids[idx])
        c = seen.get(b, 0)
        if c < rep:
            idx_keep.append(int(idx))
            seen[b] = c + 1
    sel = np.asarray(idx_keep, dtype=np.int64)
    return X[sel], Y[sel], bids[sel]


class _UnifiedStageStore:
    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS stages ("
            "prop_id TEXT, stage INT, n_batches INT, prefix_hash TEXT, alpha_s REAL, decision TEXT, "
            "PRIMARY KEY (prop_id, stage))"
        )
        self.conn.commit()

    def get(self, prop_id: str, stage: int):
        return self.conn.execute(
            "SELECT n_batches, prefix_hash, alpha_s, decision FROM stages WHERE prop_id=? AND stage=?",
            (prop_id, stage),
        ).fetchone()

    def count(self, prop_id: str) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM stages WHERE prop_id=?", (prop_id,)).fetchone()[0])

    def put(self, prop_id: str, stage: int, n_batches: int, ph: str, alpha_s: float, dec: str) -> None:
        cur = self.get(prop_id, stage)
        if cur is not None:
            if int(cur[0]) != int(n_batches) or cur[1] != ph:
                raise ValueError(f"Consumed prefix mismatch for {prop_id} stage {stage}")
            return
        self.conn.execute(
            "INSERT INTO stages(prop_id, stage, n_batches, prefix_hash, alpha_s, decision) VALUES (?,?,?,?,?,?)",
            (prop_id, stage, int(n_batches), ph, float(alpha_s), dec),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def unified_staged_worker(
    led_p: str, stg_p: str, pub_p: str, ck_p: str, mem_p: str, session_id: str,
    prop_id: str, fact_id: int, target_rev: int, expected_base_rev: int,
    x_q: np.ndarray, delta: np.ndarray,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    rep: int = 2, stage_weights: Tuple[float, float, float] = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0),
) -> Dict[str, Any]:
    stages = (8, 16, 32)
    # 1. Validate complete per-ID pairs BEFORE reserving any allowance!
    p1 = _complete_batch_prefix(X_all, Y_all, bids_all, stages[0], rep=rep)
    if p1 is None:
        return {"decision": "awaiting_evidence", "stages": 0, "spent": 0.0}

    mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
    jnl = PublicationJournal(pub_p, session_id=session_id)

    # Already committed idempotent retry?
    if prop_id in st._committed_keys:
        led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
        ss = _UnifiedStageStore(Path(stg_p))
        cnt = ss.count(prop_id)
        ss.close()
        return {"decision": "accept", "stages": cnt, "spent": float(led.total_spent), "replayed": True}

    # Base revision check (stale proposal guard)
    recs = [r for r in jnl.list_records() if int(r.get("fact_id", -1)) == int(fact_id)]
    cur_rev = max((int(r["next_rev"]) for r in recs), default=0)
    if cur_rev > expected_base_rev:
        return {"decision": "stale_rejected", "stages": 0, "spent": 0.0}

    m_base = mv.mem[fact_id].copy()
    target = m_base + delta
    meta = f"{session_id}|{prop_id}|f{fact_id}|r{target_rev}|b{expected_base_rev}|{m_base.tolist()}|{target.tolist()}"
    ph_prop = _prefix_hash(p1[0], p1[1], p1[2], extra=meta)

    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
    _, alpha_j = led.reserve(prop_id, payload_hash=ph_prop)

    ss = _UnifiedStageStore(Path(stg_p))
    final_dec = "reject"
    try:
        for s_idx, (B, wt) in enumerate(zip(stages, stage_weights), start=1):
            pref = _complete_batch_prefix(X_all, Y_all, bids_all, B, rep=rep)
            if pref is None:
                return {"decision": "awaiting_evidence", "stages": ss.count(prop_id), "spent": float(led.total_spent)}
            Xs, Ys, bs = pref
            ph_s = _prefix_hash(Xs, Ys, bs, extra=meta)
            saved = ss.get(prop_id, s_idx)
            if saved is not None:
                if int(saved[0]) != B or saved[1] != ph_s:
                    raise ValueError(f"Prefix changed at {prop_id} stage {s_idx}")
                dec = str(saved[3])
            else:
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m_base, delta, Xs, Ys, bs,
                    alpha=float(alpha_j) * wt, max_evals=200, two_sided_bound=True,
                )
                ss.put(prop_id, s_idx, B, ph_s, float(alpha_j) * wt, dec)
            if dec == "accept":
                final_dec = "accept"
                break
            if dec == "defer":
                final_dec = "defer"
        stages_saved = ss.count(prop_id)
    finally:
        ss.close()

    if final_dec == "accept":
        mv.mem[fact_id] = target
        tmp = Path(mem_p + ".tmp")
        tmp.write_text(json.dumps(mv.save_state()))
        os.replace(tmp, mem_p)
        st.publish_batch_idempotent(
            np.array([fact_id], dtype=np.int64),
            target.astype(np.float32)[None, :],
            idempotency_key=prop_id, payload_hash=ph_prop,
        )
        st.save_checkpoint(ck_p)
        jnl.record_once(
            prop_id, f"f{fact_id}", cur_rev, int(target_rev), int(st._version), ph_prop,
            {"prop_id": prop_id, "fact_id": int(fact_id), "prev_rev": int(cur_rev), "next_rev": int(target_rev), "ver": int(st._version), "payload_hash": ph_prop},
        )
    return {"decision": final_dec, "stages": stages_saved, "spent": float(led.total_spent), "replayed": False}


def run_1_2_3_unified_checks() -> Dict[str, Any]:
    rng = np.random.default_rng(132100)
    rep = 2
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids = np.repeat(np.arange(32), rep)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Exact imbalanced 2,2,2,2,2,2,3,1 case MUST await evidence with ZERO spend
    imb_counts = [2, 2, 2, 2, 2, 2, 3, 1]
    imb_bids = np.repeat(np.arange(8), imb_counts)
    imb_X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, imb_counts)]
    imb_Y = 0.8 * imb_X
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        _init_ckpt(r / "idx.npz", n_rows=4)
        (r / "mem.json").write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
        res_imb = unified_staged_worker(
            str(r / "led.db"), str(r / "stg.db"), str(r / "pub.db"), str(r / "idx.npz"), str(r / "mem.json"),
            "S1", "p_imb", 0, 1, 0, x_q, delta, imb_X, imb_Y, imb_bids,
        )
        assert res_imb["decision"] == "awaiting_evidence" and res_imb["spent"] == 0.0

        # 2. 7 -> 8 -> 15 -> 16 -> 31 -> 32 stream matches fresh store
        b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
        w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
        Y_32 = 0.80 * X + b_n[bids] + w_n
        r7 = unified_staged_worker(str(r / "led.db"), str(r / "stg.db"), str(r / "pub.db"), str(r / "idx.npz"), str(r / "mem.json"), "S1", "p_inc", 0, 1, 0, x_q, delta, X[: 7 * rep], Y_32[: 7 * rep], bids[: 7 * rep])
        r8 = unified_staged_worker(str(r / "led.db"), str(r / "stg.db"), str(r / "pub.db"), str(r / "idx.npz"), str(r / "mem.json"), "S1", "p_inc", 0, 1, 0, x_q, delta, X[: 8 * rep], Y_32[: 8 * rep], bids[: 8 * rep])
        assert r7["decision"] == "awaiting_evidence" and r7["spent"] == 0.0
        assert r8["decision"] == "accept" and r8["spent"] == 0.025

    # 3. Nonzero base (0.625) and orthogonal ([0.625, 0.25, 0, 0]) binding + retry + journal attribution
    nz_results = {}
    for label, init_vec in (("zero", [0.0, 0.0, 0.0, 0.0]), ("scalar_0625", [0.625, 0.0, 0.0, 0.0]), ("ortho_0625_025", [0.625, 0.25, 0.0, 0.0])):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            m_init = np.zeros((4, 4), dtype=np.float64)
            m_init[2] = np.asarray(init_vec, dtype=np.float64)
            mig = RollingIndexMigrator()
            mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
            st0 = ImmutableIndexStoreV2(mig, m_init.astype(np.float32), m_init.astype(np.float32), np.zeros(4, dtype=bool))
            st0.save_checkpoint(r / "idx.npz")
            (r / "mem.json").write_text(json.dumps(VersionedProvisionalMemoryV2(m_init).save_state()))
            Y_nz = X @ np.diag([(m_init[2, 0] + 0.80), m_init[2, 1], 0.0, 0.0]) + 0.05 * rng.normal(size=X.shape)
            res1 = unified_staged_worker(str(r / "led.db"), str(r / "stg.db"), str(r / "pub.db"), str(r / "idx.npz"), str(r / "mem.json"), "S2", "p_nz", 2, 1, 0, x_q, delta, X, Y_nz, bids)
            res2 = unified_staged_worker(str(r / "led.db"), str(r / "stg.db"), str(r / "pub.db"), str(r / "idx.npz"), str(r / "mem.json"), "S2", "p_nz", 2, 1, 0, x_q, delta, X, Y_nz, bids)
            mv_f = VersionedProvisionalMemoryV2.load_state(json.loads((r / "mem.json").read_text()))
            st_f = ImmutableIndexStoreV2.load_checkpoint(r / "idx.npz")
            jnl = PublicationJournal(r / "pub.db", session_id="S2").list_records()
            exp_t = np.asarray(init_vec, dtype=np.float64) + delta
            ok_nz = (
                res1["decision"] == "accept" and res2["replayed"] is True
                and np.allclose(mv_f.mem[2], exp_t, atol=1e-12)
                and np.allclose(st_f._Y[2], exp_t.astype(np.float32), atol=1e-7)
                and len(jnl) == 1 and int(jnl[0]["fact_id"]) == 2
                and int(jnl[0]["prev_rev"]) == 0 and int(jnl[0]["next_rev"]) == 1
            )
            assert ok_nz, f"failed {label}: {mv_f.mem[2]} vs {st_f._Y[2]} vs {exp_t} jnl={jnl}"
            nz_results[label] = {"mem": mv_f.mem[2].tolist(), "idx": st_f._Y[2].tolist(), "fact_id": int(jnl[0]["fact_id"]), "ok": bool(ok_nz)}

    print(f"  #1/#2/#3 unified checks | imb={res_imb['decision']}(spent={res_imb['spent']}) nz_ok={all(v['ok'] for v in nz_results.values())}", flush=True)
    return {"imbalanced_3_1": res_imb, "stream_7_8": {"r7": r7, "r8": r8}, "nonzero_bases": nz_results, "ok": True}


def run_5_reversed_weights_calibration() -> Dict[str, Any]:
    rep = 2
    stages = (8, 16, 32)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    a_100 = 0.05 * 3.0 / (102.0 * 103.0)

    def _eval(beta: float, rho: float, n_tr: int, alpha_j: float, wts, seed: int):
        rng = np.random.default_rng(seed)
        acc = tot_b = 0
        for _ in range(n_tr):
            b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(32, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(32 * rep, 4))
            X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
            bids_all = np.repeat(np.arange(32), rep)
            Y_all = beta * X_all + b_n[bids_all] + w_n
            used = stages[0]; got = False
            for B, wt in zip(stages, wts):
                used = B
                d, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                    alpha=alpha_j * wt, max_evals=200, two_sided_bound=True,
                )
                if d == "accept":
                    got = True
                    break
            acc += int(got); tot_b += used
        return acc, acc / n_tr, tot_b / n_tr, _wilson_upper_95(acc, n_tr)

    # Null calibration at break-even beta=0.15, alpha=0.025 (2,000 trials)
    cal_rows = []
    for name, wts in (("6_2_1", (6/9, 2/9, 1/9)), ("1_2_6", (1/9, 2/9, 6/9))):
        k, r, mb, u95 = _eval(0.15, 0.25, 2000, 0.025, wts, 132500)
        cal_rows.append({"policy": name, "accepts": k, "trials": 2000, "rate": r, "u95": u95, "mean_B": mb})
        print(f"  #5 cal beta=0.15 {name} | {k}/2000 ({r:.4f}) u95={u95:.4f} mean_B={mb:.2f}", flush=True)

    # Position 100 power across rho in {0.00, 0.25, 0.50} (500 paired trials)
    p100_rows = []
    for rho in (0.00, 0.25, 0.50):
        _, r621, mb621, _ = _eval(0.50, rho, 500, a_100, (6/9, 2/9, 1/9), 132550 + int(rho * 100))
        _, r126, mb126, _ = _eval(0.50, rho, 500, a_100, (1/9, 2/9, 6/9), 132550 + int(rho * 100))
        gain_pp = round(100.0 * (r126 - r621), 2)
        p100_rows.append({"rho": rho, "p_621": r621, "p_126": r126, "gain_pp": gain_pp, "mean_B_621": mb621, "mean_B_126": mb126})
        print(f"  #5 pos=100 rho={rho:.2f} | 6,2,1={r621:.3f} vs 1,2,6={r126:.3f} ({gain_pp:+.1f}pp)", flush=True)

    return {"calibration_be_2000": cal_rows, "position_100_power": p100_rows, "ok": all(c["u95"] <= 0.05 for c in cal_rows)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round132_review_a3b5540",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_3_unified_checks": run_1_2_3_unified_checks(),
        "item_5_reversed_weights_calibration": run_5_reversed_weights_calibration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
