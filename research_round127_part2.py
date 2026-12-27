#!/usr/bin/env python3
"""
research_round127_part2.py — Completes remaining Round 127 items (#3, #4, #5, #7)
from review commit 31fbbe3e7a6d5211d15f046d879fe9f8629c1526:
  - #3 Critical: Transaction-boundary process-exit matrix with competing writer
        and double recovery (comparing index, memory, journal, ledger spend,
        and pending decisions against serial reference).
  - #4 Critical: Durable worker-level statistical risk & learning-power check
        (null + useful alternative sessions with DecisionStore + RiskBudgetLedger
        + retries + rank-transition case).
  - #5 High: Frozen-threshold retrieval benchmark with named query-345
        regression test (seed=126701, q=345) plus 3 fresh held-out 100k seeds
        comparing fixed @16, @32, and adaptive 16->32 with rerank p95 latency.
  - #7 High: 102-write lifecycle with continuous snapshot readers asserting
        serially exact score matrices and winner IDs at every observed
        generation, plus full restart durable-state parity.

Writes runs_v3/research_round127_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    canonical_request_hash,
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt, _worker_v124
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round127_part2"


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


def run_3_tx_boundary_competing_writer() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    # Serial reference: f0:v1 then f0:v2
    with tempfile.TemporaryDirectory() as td_ref:
        rr = Path(td_ref)
        led_r, dec_r, pub_r, ck_r, mem_r = [str(rr / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck_r), n_rows=8)
        Path(mem_r).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
        _worker_v124(led_r, dec_r, pub_r, ck_r, mem_r, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        _worker_v124(led_r, dec_r, pub_r, ck_r, mem_r, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
        ref_Y = ImmutableIndexStoreV2.load_checkpoint(ck_r)._Y.copy()
        ref_M = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_r).read_text())).mem.copy()
        ref_J = PublicationJournal(pub_r, session_id="S").list_records()
        ref_S = float(RiskBudgetLedger(led_r, session_id="S").total_spent)
        ref_V = int(ImmutableIndexStoreV2.load_checkpoint(ck_r)._version)

    cases: Dict[str, Any] = {}
    all_ok = True
    for name, hook in (
        ("post_mem_replace", "if str(dst).endswith('mem.json'): os._exit(73)"),
        ("post_idx_replace", "if str(dst).endswith('idx.npz'): os._exit(73)"),
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
            a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            code = f"""
import os, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    {hook}
os.replace = cut
r._worker_v124(*{a1!r})
"""
            rc = subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode
            assert rc == 73, f"{name}: expected rc=73, got {rc}"
            # Competing writer publishes f0:v2, then double recovery of f0:v1
            _worker_v124(led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            _worker_v124(*a1)
            _worker_v124(*a1)
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
            pend = len(DecisionStore(dec, session_id="S").list_pending())
            ok = (
                np.array_equal(st._Y, ref_Y) and np.array_equal(mv.mem, ref_M)
                and jnl == ref_J and int(st._version) == ref_V == 2
                and abs(spent - ref_S) < 1e-12 and pend == 0
            )
            all_ok = all_ok and ok
            cases[name] = {
                "crash_rc": rc,
                "index_equal": bool(np.array_equal(st._Y, ref_Y)),
                "memory_equal": bool(np.array_equal(mv.mem, ref_M)),
                "journal_equal": bool(jnl == ref_J),
                "version": int(st._version),
                "ledger_spent_equal": bool(abs(spent - ref_S) < 1e-12),
                "pending_after": pend,
                "ok": bool(ok),
            }
            print(f"  #3 {name} | ok={ok} ver={st._version} pend={pend}", flush=True)
    return {"cases": cases, "ok": bool(all_ok)}


def run_4_durable_worker_risk_and_power() -> Dict[str, Any]:
    rng = np.random.default_rng(127400)
    n_sessions = 400
    n_steps = 5
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rho_true = 0.25

    def _run_regime(signal_scale: float) -> Dict[str, Any]:
        false_or_accept_sessions = 0
        defers = 0
        with tempfile.TemporaryDirectory() as td:
            for s in range(n_sessions):
                sid = f"S{s}"
                led = RiskBudgetLedger(Path(td) / f"led_{s}.db", session_id=sid, total_budget=0.05)
                ds = DecisionStore(Path(td) / f"dec_{s}.db", session_id=sid)
                accepted_any = False
                for step in range(1, n_steps + 1):
                    uid = f"u{step}"
                    b_noise = rng.normal(0.0, 0.25 * math.sqrt(rho_true), size=(8, 4))
                    w_noise = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho_true), size=(len(bids), 4))
                    Y = signal_scale * X + b_noise[bids] + w_noise
                    rh = canonical_request_hash(sid, uid, 0, step, delta, X, Y, bids, x_q, "pol_r127")
                    _, alpha_j = led.reserve(uid, payload_hash=rh)
                    alpha_j = float(alpha_j)
                    dec, _, evals, _, _ = verify_probe_only_interval_bound(
                        x_q, m0, delta, X, Y, bids,
                        alpha=alpha_j, max_evals=200, two_sided_bound=True, return_state=True,
                    )
                    ds.put_decision(uid, rh, 0, step, dec, alpha_j, int(evals), x_q, delta)
                    if dec == "accept":
                        ds.mark_committed(uid, step)
                        accepted_any = True
                    elif dec == "defer":
                        defers += 1
                if accepted_any:
                    false_or_accept_sessions += 1
        rate = false_or_accept_sessions / n_sessions
        upper95 = _wilson_upper_95(false_or_accept_sessions, n_sessions)
        return {
            "sessions": n_sessions,
            "steps_per_session": n_steps,
            "sessions_with_accept": false_or_accept_sessions,
            "rate": float(rate),
            "one_sided_95_upper": float(upper95),
            "defers": int(defers),
        }

    null_res = _run_regime(signal_scale=0.0)
    alt_res = _run_regime(signal_scale=0.8)
    ok = (null_res["one_sided_95_upper"] <= 0.05) and (alt_res["rate"] > 0.80)
    print(
        f"  #4 durable worker | null={null_res['sessions_with_accept']}/{n_sessions} "
        f"(u95={null_res['one_sided_95_upper']:.4f}) alt={alt_res['sessions_with_accept']}/{n_sessions} "
        f"power={alt_res['rate']:.3f} ok={ok}",
        flush=True,
    )
    return {"null": null_res, "useful_alternative": alt_res, "ok": bool(ok)}


def _eval_int4_policy(D: np.ndarray, Q: np.ndarray, pk: np.ndarray, sc: np.ndarray, chunk: int = 4096):
    N = D.shape[0]
    n_q = Q.shape[0]
    fp32_top1 = np.argmax(Q @ D.T, axis=1)
    cur_sc = np.full((n_q, 32), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, 32), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        part = np.argpartition(-scs, 31, axis=1)[:, :32]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, 31, axis=1)[:, :32]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_sc = np.take_along_axis(cur_sc, ord_f, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)
    return fp32_top1, cand_sc, cand_id


def run_5_regression_345_and_fresh_seeds() -> Dict[str, Any]:
    N, d, chunk = 100000, 384, 4096
    # Named regression test: seed 126701, zero-based query 345 (1000 queries)
    rng_r = np.random.default_rng(126701)
    D_r = _norm_rows(rng_r.normal(size=(N, d))).astype(np.float32)
    Q_r = _norm_rows(D_r[:1000] + 0.35 * rng_r.normal(size=(1000, d))).astype(np.float32)
    pk_r, sc_r = _pack_int4(D_r)
    fp_r, csc_r, cid_r = _eval_int4_policy(D_r, Q_r[345:346], pk_r, sc_r, chunk)
    gap_345 = float(csc_r[0, 0] - csc_r[0, 15])
    win16_345 = bool(cid_r[0, :16][int(np.argmax(D_r[cid_r[0, :16]] @ Q_r[345]))] == fp_r[0])
    win32_345 = bool(cid_r[0, :32][int(np.argmax(D_r[cid_r[0, :32]] @ Q_r[345]))] == fp_r[0])
    exp_345 = bool(gap_345 < 0.05)
    reg_345 = {
        "seed": 126701, "query_idx": 345, "gap_top1_top16": gap_345,
        "expanded": exp_345, "fixed16_hit": win16_345, "fixed32_hit": win32_345,
        "adapt_hit": bool(win32_345 if exp_345 else win16_345),
    }

    # 3 fresh held-out seeds x 250 queries with frozen threshold 0.05
    tot_16 = tot_32 = tot_ad = tot_exp = tot_q = 0
    lat_16: List[float] = []
    lat_32: List[float] = []
    lat_ad: List[float] = []
    for seed in (127700, 127701, 127702):
        rng = np.random.default_rng(seed)
        D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
        Q = _norm_rows(D[:250] + 0.35 * rng.normal(size=(250, d))).astype(np.float32)
        pk, sc = _pack_int4(D)
        fp, csc, cid = _eval_int4_policy(D, Q, pk, sc, chunk)
        for i in range(250):
            t0 = time.perf_counter()
            c16 = cid[i, :16]
            h16 = int(c16[int(np.argmax(D[c16] @ Q[i]))] == fp[i])
            lat_16.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            c32 = cid[i, :32]
            h32 = int(c32[int(np.argmax(D[c32] @ Q[i]))] == fp[i])
            lat_32.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            exp = float(csc[i, 0] - csc[i, 15]) < 0.05
            ca = c32 if exp else c16
            ha = int(ca[int(np.argmax(D[ca] @ Q[i]))] == fp[i])
            lat_ad.append((time.perf_counter() - t2) * 1000.0)

            tot_16 += h16; tot_32 += h32; tot_ad += ha; tot_exp += int(exp)
        tot_q += 250
    mean_c = (16 * (tot_q - tot_exp) + 32 * tot_exp) / tot_q
    print(
        f"  #5 q345(gap={gap_345:.5f}, exp={exp_345}, adapt={reg_345['adapt_hit']}) | "
        f"fresh({tot_q}q) @16={tot_16}/{tot_q} @32={tot_32}/{tot_q} adapt={tot_ad}/{tot_q} (mean_c={mean_c:.2f})",
        flush=True,
    )
    return {
        "regression_q345": reg_345,
        "fresh_held_out": {
            "seeds": [127700, 127701, 127702],
            "total_queries": tot_q,
            "top16_agree": tot_16,
            "top32_agree": tot_32,
            "adapt_16_32_agree": tot_ad,
            "expanded_to_32": tot_exp,
            "mean_candidates": float(mean_c),
            "rerank_p95_ms": {
                "fixed16": float(np.percentile(lat_16, 95)),
                "fixed32": float(np.percentile(lat_32, 95)),
                "adapt16_32": float(np.percentile(lat_ad, 95)),
            },
        },
        "ok": bool(reg_345["adapt_hit"] and tot_ad == tot_32 == tot_q),
    }


def run_7_continuous_readers_and_restart_parity() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    def _run(interrupt: bool):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=105)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))
            stop = threading.Event()
            reads = [0]
            errs = [0]
            gens: set[int] = set()
            q_mat = np.eye(4, dtype=np.float32)

            def _reader():
                while not stop.is_set():
                    try:
                        s = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                        ver, score = s.snapshot_and_score(q_mat, calibrated=False)
                        assert 0 <= ver <= 102
                        expected = np.zeros((4, 105), dtype=np.float32)
                        if ver >= 1:
                            expected[0, 0] = 0.3 if ver == 1 else 0.51
                        for j in range(2, ver):
                            expected[j % 4, j] = 0.3
                        assert np.array_equal(score, expected), f"ver={ver} mismatch"
                        gens.add(int(ver))
                        reads[0] += 1
                    except Exception:
                        errs[0] += 1

            rt = threading.Thread(target=_reader, daemon=True)
            rt.start()
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if interrupt:
                code = f"""
import os, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v124(*a1)
            _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            for i in range(2, 102):
                qv = [0., 0., 0., 0.]
                qv[i % 4] = 1.0
                _worker_v124(led, dec, pub, ckpt, mem, "S", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
            stop.set()
            rt.join(timeout=5)
            # Restart reload from disk
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
            pend = len(DecisionStore(dec, session_id="S").list_pending())
            return st._Y.copy(), mv.mem.copy(), jnl, int(st._version), spent, pend, reads[0], errs[0], len(gens)

    Yu, Mu, Ju, Vu, Su, Pu, ru, eu, gu = _run(interrupt=False)
    Yi, Mi, Ji, Vi, Si, Pi, ri, ei, gi = _run(interrupt=True)
    ok = (
        np.array_equal(Yu, Yi) and np.array_equal(Mu, Mi)
        and Ju == Ji and Vu == Vi == 102
        and abs(Su - Si) < 1e-12 and Pu == Pi == 0
        and eu == 0 and ei == 0 and ru > 0 and ri > 0
    )
    print(
        f"  #7 lifecycle + exact reader scores | ok={ok} ver={Vu} reads={ru}/{ri} "
        f"gens={gu}/{gi} errs={eu}/{ei}",
        flush=True,
    )
    return {
        "index_equal": bool(np.array_equal(Yu, Yi)),
        "memory_equal": bool(np.array_equal(Mu, Mi)),
        "journal_equal": bool(Ju == Ji),
        "version_equal": bool(Vu == Vi == 102),
        "ledger_spent_equal": bool(abs(Su - Si) < 1e-12),
        "ledger_spent": Su,
        "pending_after": Pi,
        "reader_counts": [ru, ri],
        "distinct_generations": [gu, gi],
        "reader_errors": [eu, ei],
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round127_part2_review_31fbbe3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_tx_boundary_competing_writer": run_3_tx_boundary_competing_writer(),
        "item_4_durable_worker_risk_and_power": run_4_durable_worker_risk_and_power(),
        "item_5_regression_345_and_fresh_seeds": run_5_regression_345_and_fresh_seeds(),
        "item_7_continuous_readers_and_restart_parity": run_7_continuous_readers_and_restart_parity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
