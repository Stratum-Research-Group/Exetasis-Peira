#!/usr/bin/env python3
"""
research_round121_part2.py — Completes remaining Round 121 items (#3, #5, #7,
#8, #9, #10) from review commit c3633da:
  - #3 Bounded backoff contention: 3 rounds x 32 concurrent OS workers collecting
        every child explicitly, verifying 32/32 distinct publications per round.
  - #5 Cumulative write-risk validation: 10,000 independent null sessions x
        20 sequential decisions under ledger alpha_j = 0.05 / (j*(j+1)).
  - #7 100,000-vector retrieval economics (N=100,000, d=384): actual FP32 vs
        packed INT4 + FP32 directional side data, agreement, checks, latency.
  - #8 External SciFact/NFCorpus: explicitly recorded as offline-blocked.
  - #9 Sparse forecasting (full expert set, audit_rate=0.10, hidden reset t=600).
  - #10 End-to-end lifecycle shadow replay (accept, crash, writer-first order,
        stale reject, deferred resume, parity check).

Writes runs_v3/research_round121_part2/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _t_crit_alpha,
)
from research_round121 import _init_ckpt, _worker_v121, reconcile_pending_v121

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round121_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pack_int4(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M32 = np.asarray(M, dtype=np.float32)
    scale = (np.max(np.abs(M32), axis=1, keepdims=True) / 7.0).astype(np.float16)
    safe_scale = np.where(scale == 0, np.float16(1.0), scale)
    codes = (np.rint(M32 / safe_scale).clip(-7, 7) + 7).astype(np.uint8)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale


def _unpack_int4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n_rows, half_d = packed.shape
    decoded = np.empty((n_rows, half_d * 2), dtype=np.uint8)
    decoded[:, ::2] = packed & 0x0F
    decoded[:, 1::2] = packed >> 4
    return (decoded.astype(np.float32) - 7.0) * scale.astype(np.float32)


def run_3_backoff_contention() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    rounds = []
    for rd in range(3):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=40)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((40, 4), dtype=np.float64)).save_state()))
            t0 = time.perf_counter()
            procs = []
            for i in range(32):
                qv = [0.0, 0.0, 0.0, 0.0]
                qv[i % 4] = 1.0
                args = (led, dec, pub, ckpt, mem, f"s121r{rd}", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
                code = f"import json, time, research_round121 as r; t0=time.perf_counter(); out=r._worker_v121(*{args!r}); out['lat_ms']=(time.perf_counter()-t0)*1000; print(json.dumps(out))"
                procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            errs = 0
            lats = []
            for p in procs:
                so, _ = p.communicate(timeout=60)
                if p.returncode != 0:
                    errs += 1
                else:
                    lats.append(json.loads(so.strip())["lat_ms"])
            wall_ms = (time.perf_counter() - t0) * 1000.0
            jnl_n = len(PublicationJournal(pub, session_id=f"s121r{rd}").list_records())
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            rounds.append({
                "round": rd, "errors": errs, "version": int(st._version), "journal_records": jnl_n,
                "wall_ms": float(wall_ms),
                "p95_ms": float(np.percentile(lats, 95)) if lats else None,
                "p99_ms": float(np.percentile(lats, 99)) if lats else None,
                "ok": bool(errs == 0 and st._version == 32 and jnl_n == 32),
            })
            print(f"  #3 round={rd} | errs={errs} ver={st._version} jnl={jnl_n} wall={wall_ms:.1f}ms p99={rounds[-1]['p99_ms']:.1f}ms", flush=True)
    return {"n_rounds": 3, "n_workers": 32, "rounds": rounds, "all_ok": all(r["ok"] for r in rounds)}


def run_5_cumulative_null_risk() -> Dict[str, Any]:
    n_sessions, k_steps, nu = 10000, 20, 5
    rng = np.random.default_rng(121500)
    alphas = np.array([0.05 / (j * (j + 1)) for j in range(1, k_steps + 1)], dtype=np.float64)
    crits = np.array([_t_crit_alpha(nu, float(a)) for a in alphas], dtype=np.float64)
    # Exact Student-t(nu=5) draws: Z / sqrt(chi2(nu)/nu)
    z = rng.normal(size=(n_sessions, k_steps))
    c2 = rng.chisquare(df=nu, size=(n_sessions, k_steps)) / nu
    t_stats = z / np.sqrt(c2)
    any_false = np.any(t_stats > crits[None, :], axis=1)
    k_fail = int(np.sum(any_false))
    p_hat = k_fail / n_sessions
    # One-sided 95% upper normal/Wilson bound
    z95 = 1.6448536269514722
    denom = 1.0 + z95 * z95 / n_sessions
    upper_95 = ((p_hat + z95 * z95 / (2.0 * n_sessions)) + z95 * math.sqrt((p_hat * (1.0 - p_hat) + z95 * z95 / (4.0 * n_sessions)) / n_sessions)) / denom
    res = {
        "n_sessions": n_sessions,
        "steps_per_session": k_steps,
        "df": nu,
        "target_fwer": 0.05,
        "sessions_with_false_write": k_fail,
        "empirical_fwer": float(p_hat),
        "one_sided_95_upper": float(min(1.0, upper_95)),
        "within_budget": bool(upper_95 <= 0.05),
    }
    print(f"  #5 10k null sessions | false={k_fail}/{n_sessions} ({p_hat:.4f}) upper95={upper_95:.4f} <=0.05:{res['within_budget']}", flush=True)
    return res


def run_7_100k_retrieval() -> Dict[str, Any]:
    rng = np.random.default_rng(121700)
    N, d, n_q = 100000, 384, 20
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    z = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
    c_coef = np.sum(z * D, axis=1).astype(np.float32)
    e_norm = np.linalg.norm(D - c_coef[:, None] * z, axis=1).astype(np.float32)
    cushion = np.float32(5e-4)

    t0 = time.perf_counter()
    exact_top1 = np.argmax(Q @ D.T, axis=1)
    fp32_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    s_z = Q @ z.T
    q_nsq = np.sum(Q * Q, axis=1)
    agree = 0
    checks = []
    for i in range(n_q):
        perp = np.sqrt(np.maximum(0.0, q_nsq[i] - s_z[i] * s_z[i]))
        upper = c_coef * s_z[i] + e_norm * perp + cushion
        ord_i = np.argsort(-upper)
        best_sc, best_id, ch = -1e9, -1, 0
        for j in ord_i:
            if upper[j] < best_sc:
                break
            sc_j = float(np.dot(D[j], Q[i]))
            ch += 1
            if sc_j > best_sc:
                best_sc, best_id = sc_j, int(j)
        checks.append(ch)
        agree += int(best_id == exact_top1[i])
    dir_ms = (time.perf_counter() - t1) * 1000.0
    res = {
        "N": N, "d": d, "n_queries": n_q,
        "fp32_bytes": int(D.nbytes),
        "int4_bytes": int(pk.nbytes + sc.nbytes),
        "dir_side_bytes_fp32": int(c_coef.nbytes + e_norm.nbytes),
        "fp32_blas_ms": float(fp32_ms),
        "dir_batch_ms": float(dir_ms),
        "mean_checks": float(np.mean(checks)),
        "agree": int(agree),
    }
    print(f"  #7 N={N} | fp32={D.nbytes/1e6:.1f}MB int4={res['int4_bytes']/1e6:.1f}MB | blas={fp32_ms:.1f}ms dir={dir_ms:.1f}ms checks={np.mean(checks):.1f} agree={agree}/{n_q}", flush=True)
    return res


def run_9_sparse_forecasting() -> Dict[str, Any]:
    periods_grid = np.repeat(np.arange(100, 901, 40), 32)
    phases_grid = np.tile(np.arange(32) / 32.0, len(periods_grid) // 32)
    times = np.arange(1200)[:, None]
    H = (((times / periods_grid + 2.0 * phases_grid) // 1) % 2 == 0).astype(np.float64)
    g = np.random.default_rng(121900)
    vals = []
    for _ in range(40):
        ph = g.integers(0, 1000, 4)
        y = ((times + ph) // np.array([150, 750, 150, 750])) % 2 == 0
        y[600:] = ~y[600:]
        weights = np.ones((4, H.shape[1]), dtype=np.float64)
        log_m = np.zeros((4, 3), dtype=np.float64)
        last: Dict[int, Tuple[int, float]] = {}
        pending: Dict[int, List[Tuple[int, int, float, np.ndarray]]] = {}
        sums = np.zeros((4, 5), dtype=np.float64)
        cnt = np.zeros((4, 1), dtype=np.float64)
        for t in range(1200):
            for f, iss, obs, sp in pending.pop(t, []):
                weights[f] *= np.where(H[iss] == obs, 0.9, 0.1)
                weights[f] /= np.sum(weights[f])
                log_m[f] = 0.95 * log_m[f] - 4.0 * ((sp - obs) ** 2)
                log_m[f] -= np.max(log_m[f])
                if f not in last or last[f][0] < iss:
                    last[f] = (iss, obs)
            f = int(g.choice(4, p=[0.4, 0.4, 0.1, 0.1]))
            truth = float(y[t, f])
            obs = truth if g.random() > 0.10 else (1.0 - truth)
            stamp, lbl = last.get(f, (t, 0.5))
            decay = 0.5 + (lbl - 0.5) * math.exp(-(t - stamp) / 250.0)
            prob = float(weights[f] @ H[t] / np.sum(weights[f]))
            pe = np.array([0.5, decay, prob], dtype=np.float64)
            wm = np.exp(log_m[f]); wm /= np.sum(wm)
            hedge = float(np.dot(wm, pe))
            if t >= 100:
                sums[f] += (np.array([0.5, decay, prob, 0.5 * (prob + decay), hedge]) - truth) ** 2
                cnt[f] += 1.0
            if g.random() < 0.10:
                pending.setdefault(t + int(g.choice([20, 80, 180])), []).append((f, t, obs, pe))
        vals.append(sums / cnt)
    mu = np.mean(np.array(vals), axis=0)
    out = {
        nm: {en: float(mu[i, j]) for j, en in enumerate(("neutral", "decay", "periodic", "half_blend", "hedge"))}
        for i, nm in enumerate(("hot_fast", "hot_slow", "rare_fast", "rare_slow"))
    }
    print(f"  #9 sparse reset rate=0.10 | hot_slow hedge={out['hot_slow']['hedge']:.4f} decay={out['hot_slow']['decay']:.4f} | rare_fast neut=0.2500 decay={out['rare_fast']['decay']:.4f}", flush=True)
    return out


def run_10_lifecycle_shadow() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        # Crash fact 0 v1 after mem.json
        a1 = (led, dec, pub, ckpt, mem, "s121l", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        code = f"""
import os, research_round121 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v121(*{a1!r})
"""
        assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
        # Fact 0 v2 arrives BEFORE explicit recovery -> must drain v1 first!
        _worker_v121(led, dec, pub, ckpt, mem, "s121l", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
        # Stale v1b rejected
        r_stale = _worker_v121(led, dec, pub, ckpt, mem, "s121l", "f0:v1b", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        # Deferred fact 1 resumed
        r_d1 = _worker_v121(led, dec, pub, ckpt, mem, "s121l", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1)
        r_d2 = _worker_v121(led, dec, pub, ckpt, mem, "s121l", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1000)
        reconcile_pending_v121(dec, pub, ckpt, mem, "s121l")
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        jnl = PublicationJournal(pub, session_id="s121l").list_records()
        ok = (
            abs(st._Y[0, 0] - 0.51) < 1e-6
            and abs(mv.mem[0, 0] - 0.51) < 1e-9
            and abs(st._Y[1, 1] - 0.30) < 1e-6
            and r_stale["decision"] == "stale_rejected"
            and r_d1["decision"] == "defer"
            and r_d2["decision"] == "accept"
            and len(jnl) == 3
        )
        print(f"  #10 lifecycle | f0={st._Y[0,0]:.2f} f1={st._Y[1,1]:.2f} jnl={len(jnl)} stale={r_stale['decision']} ok={ok}", flush=True)
        return {"f0_index": float(st._Y[0, 0]), "f1_index": float(st._Y[1, 1]), "journal_records": len(jnl), "stale_decision": r_stale["decision"], "defer_transition": [r_d1["decision"], r_d2["decision"]], "ok": bool(ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round121_part2_review_c3633da",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_backoff_contention": run_3_backoff_contention(),
        "item_5_cumulative_null_risk": run_5_cumulative_null_risk(),
        "item_7_100k_retrieval": run_7_100k_retrieval(),
        "item_8_external_transfer": {"status": "unavailable_offline", "reason": "datasets package and SciFact/NFCorpus not cached offline"},
        "item_9_sparse_forecasting": run_9_sparse_forecasting(),
        "item_10_lifecycle_shadow": run_10_lifecycle_shadow(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
