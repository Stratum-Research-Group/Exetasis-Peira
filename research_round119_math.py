#!/usr/bin/env python3
"""
research_round119_math.py — Round 119 High-priority mathematical verification
items #6–#10 from review commit 2b5c73e:
  - #6 Deferred evidence management: identical retry of capped evaluation
        preserves risk budget (1 reservation, no double spend); adding fresh
        probes under a new update_id allocates a separate reservation.
  - #7 Resumable interval verification: checkpoint pending intervals +
        evaluated endpoints at caps {32, 64, 128} and resume sample 345
        (fresh_rotation_116300, beta=0.19) to completion with zero repeated
        endpoint evaluations and exact match to uninterrupted decision.
  - #8 Adaptive interval subdivision / pruning cost: compare right-only,
        two-sided (DFS), and best-first (lowest-bound-first) splitting over
        10 randomized paired seeds (200 draws each), reporting agreement,
        deferrals, p95 evals, and p95 wall time.
  - #9 Numerical stability boundaries: sweep nearly dependent columns
        (eps in {1e-2, 1e-4, 1e-6, 1e-9}) and uniform rescalings
        {1e-6, 1.0, 1e6}, verifying zero false accepts and clean deferral.
  - #10 Correlation model mismatch: batch-specific heterogeneous correlations
        [0.0, 0.1, 0.5, 0.9, 0.2, 0.8, 0.3] with unequal sizes
        [1, 2, 4, 8, 16, 32, 64] under null (beta=0.15) and alternative
        (beta=0.25), reporting false accepts with 95% Wilson CI bounds.

Writes runs_v3/research_round119_math/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v2 import (
    RiskBudgetLedger,
    _t_crit_alpha,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round119_math"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_95(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------------------
# Resumable interval solver (for #7 and #8)
# ---------------------------------------------------------------------------
def _resumable_interval_verify(
    X: np.ndarray,
    y: np.ndarray,
    sizes: np.ndarray,
    x: np.ndarray,
    alpha: float = 0.05,
    chunk_evals: int = 1000,
    two_sided: bool = True,
    best_first: bool = False,
    state: Optional[Dict[str, Any]] = None,
    slack: float = 1e-10,
) -> Tuple[str, int, int, float, Dict[str, Any]]:
    """Resumable interval branch-and-bound returning:
    `(decision, new_evals, total_unique_evals, worst_bound, state)`."""
    rank0 = 2
    nu = len(sizes) - rank0
    crit = _t_crit_alpha(nu, alpha)
    offset = 0.15

    if state is None:
        cache: Dict[float, Tuple[float, float, float, float, np.ndarray, np.ndarray]] = {}
        pending: List[Tuple[float, float, float]] = [(0.0, 1.0, -math.inf)]
        worst_bound = math.inf
    else:
        cache = state["cache"]
        pending = list(state["pending"])
        worst_bound = float(state["worst_bound"])

    start_size = len(cache)
    calls_used = 0

    def _eval_r(r: float):
        nonlocal calls_used
        if r in cache:
            return cache[r]
        w = 1.0 / np.sqrt(r + (1.0 - r) / sizes)
        A = X * w[:, None]
        b = y * w
        pinv = np.linalg.pinv(A)
        h = x @ pinv
        theta = pinv @ b
        e = y - X @ theta
        rss = float(np.sum((w * e) ** 2))
        hn = float(np.linalg.norm(h))
        ts = float(np.dot(x, theta)) - offset
        mg = ts - crit * hn * math.sqrt(rss / nu)
        cache[r] = (ts, rss, hn, mg, e, w)
        calls_used += 1
        return cache[r]

    while pending:
        if best_first:
            idx_best = min(range(len(pending)), key=lambda k: pending[k][2])
            a, b, _ = pending.pop(idx_best)
        else:
            a, b, _ = pending.pop()

        if a not in cache and calls_used >= chunk_evals:
            pending.append((a, b, -math.inf))
            return "defer", calls_used, len(cache), worst_bound, {"cache": cache, "pending": pending, "worst_bound": worst_bound}
        ta, ra, ha, ma, ea, wa = _eval_r(a)
        if ma <= 0.0:
            return "reject", calls_used, len(cache), ma, {"cache": cache, "pending": pending, "worst_bound": ma}

        if b not in cache and calls_used >= chunk_evals:
            pending.append((a, b, -math.inf))
            return "defer", calls_used, len(cache), worst_bound, {"cache": cache, "pending": pending, "worst_bound": worst_bound}
        tb, rb, hb, mb, eb, wb = _eval_r(b)
        if mb <= 0.0:
            return "reject", calls_used, len(cache), mb, {"cache": cache, "pending": pending, "worst_bound": mb}

        worst_bound = min(worst_bound, ma, mb)
        if a == b:
            continue
        r_drift = min(math.sqrt(max(0.0, ra - rb)), float(np.linalg.norm((wa * wa - wb * wb) * eb / wa)))
        bnd = tb - hb * (r_drift + crit * math.sqrt(ra / nu))
        if two_sided:
            l_drift = min(math.sqrt(max(0.0, ra - rb)), float(np.linalg.norm((wa * wa - wb * wb) * ea / wb)))
            bnd = max(bnd, ta - hb * (l_drift + crit * math.sqrt(ra / nu)))
        if bnd > slack:
            worst_bound = min(worst_bound, bnd)
            continue
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            return "defer", calls_used, len(cache), bnd, {"cache": cache, "pending": pending, "worst_bound": bnd}
        pending.append((mid, b, bnd))
        pending.append((a, mid, bnd))

    return "accept", calls_used, len(cache), worst_bound, {"cache": cache, "pending": pending, "worst_bound": worst_bound}


# ---------------------------------------------------------------------------
# #6 Deferred evidence management
# ---------------------------------------------------------------------------
def run_6_deferred_evidence() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        led = RiskBudgetLedger(Path(td) / "led.db", session_id="s119_6")
        j1, a1 = led.reserve("u_cap", split_k=1, payload_hash="h_orig")
        j1_retry, a1_retry = led.reserve("u_cap", split_k=1, payload_hash="h_orig")
        # Adding fresh probes uses a distinct update_id -> separate risk reservation
        j2, a2 = led.reserve("u_cap_fresh", split_k=1, payload_hash="h_fresh")
        res = {
            "orig_alloc_j": int(j1),
            "retry_alloc_j": int(j1_retry),
            "no_double_spend_on_resume": bool(j1 == j1_retry and a1 == a1_retry),
            "fresh_probe_alloc_j": int(j2),
            "fresh_probe_alpha": float(a2),
            "total_reservations": int(len(led.reservations)),
            "total_spent": float(led.total_spent),
        }
        print(f"  #6 no_double_spend={res['no_double_spend_on_resume']} j1={j1} j2={j2} spent={led.total_spent:.5f}", flush=True)
        return res


# ---------------------------------------------------------------------------
# #7 Resumable interval verification on sample 345
# ---------------------------------------------------------------------------
def run_7_resumable_intervals() -> Dict[str, Any]:
    X = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    g = np.random.default_rng(116301)
    _ = g.normal(size=(500, 7))
    ys = 0.19 * X[:, 0] + 0.04 * g.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes)
    y345 = ys[345]
    x = np.array([1.0, 0.0], dtype=np.float64)

    dec_ref, new_ref, tot_ref, b_ref, _ = _resumable_interval_verify(X, y345, sizes, x, chunk_evals=1000, two_sided=True)
    caps_out: Dict[str, Any] = {}
    for cap in (32, 64, 128):
        st = None
        chunks = 0
        sum_new = 0
        dec = "defer"
        while dec == "defer":
            dec, n_new, n_tot, bnd, st = _resumable_interval_verify(X, y345, sizes, x, chunk_evals=cap, two_sided=True, state=st)
            sum_new += n_new
            chunks += 1
        caps_out[f"cap_{cap}"] = {
            "decision": dec,
            "chunks": chunks,
            "sum_new_evals": sum_new,
            "total_unique_evals": n_tot,
            "zero_repeated_endpoints": bool(sum_new == n_tot == tot_ref),
            "matches_uninterrupted": bool(dec == dec_ref and abs(bnd - b_ref) < 1e-12),
        }
        print(f"  #7 cap={cap:3d} | chunks={chunks:2d} sum_new={sum_new} uniq={n_tot} ref={tot_ref} ok={caps_out[f'cap_{cap}']['matches_uninterrupted']}", flush=True)
    return {"uninterrupted": {"decision": dec_ref, "evals": tot_ref, "bound": float(b_ref)}, "resumed": caps_out}


# ---------------------------------------------------------------------------
# #8 Adaptive interval subdivision / pruning cost (10 seeds x 200 draws)
# ---------------------------------------------------------------------------
def run_8_pruning_cost() -> Dict[str, Any]:
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    x = np.array([1.0, 0.0], dtype=np.float64)
    modes = (("right_only", False, False), ("two_sided_dfs", True, False), ("two_sided_bestfirst", True, True))
    agg: Dict[str, Dict[str, List[float]]] = {m[0]: {"evals": [], "wall_ms": [], "defer": [], "acc": []} for m in modes}
    disagreements = 0

    for seed in range(119800, 119810):
        rng = np.random.default_rng(seed)
        X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
        ys = 0.19 * X[:, 0] + 0.04 * rng.normal(size=(200, 7)) * np.sqrt(0.25 + 0.75 / sizes)
        decs_by_mode: Dict[str, List[str]] = {}
        for mname, two_s, bf in modes:
            t0 = time.perf_counter()
            ds = []
            for y in ys:
                d, _, tot, _, _ = _resumable_interval_verify(X, y, sizes, x, chunk_evals=1000, two_sided=two_s, best_first=bf)
                ds.append(d)
                agg[mname]["evals"].append(float(tot))
                agg[mname]["defer"].append(float(d == "defer"))
                agg[mname]["acc"].append(float(d == "accept"))
            agg[mname]["wall_ms"].append((time.perf_counter() - t0) * 1000.0)
            decs_by_mode[mname] = ds
        for i in range(200):
            if not (decs_by_mode["right_only"][i] == decs_by_mode["two_sided_dfs"][i] == decs_by_mode["two_sided_bestfirst"][i]):
                disagreements += 1

    out: Dict[str, Any] = {"disagreements_across_2000_draws": disagreements}
    for mname, _, _ in modes:
        ev = np.asarray(agg[mname]["evals"])
        wm = np.asarray(agg[mname]["wall_ms"])
        out[mname] = {
            "accept_count": int(np.sum(agg[mname]["acc"])),
            "defer_count": int(np.sum(agg[mname]["defer"])),
            "evals_total": int(np.sum(ev)),
            "evals_p95": float(np.percentile(ev, 95)),
            "wall_p50_ms": float(np.median(wm)),
            "wall_p95_ms": float(np.percentile(wm, 95)),
        }
        print(f"  #8 {mname:19s} | acc={out[mname]['accept_count']} def={out[mname]['defer_count']} tot={out[mname]['evals_total']} p95ev={out[mname]['evals_p95']:.1f} wall_p50={out[mname]['wall_p50_ms']:.1f}ms", flush=True)
    return out


# ---------------------------------------------------------------------------
# #9 Numerical stability boundaries
# ---------------------------------------------------------------------------
def run_9_numerical_boundaries() -> Dict[str, Any]:
    out: Dict[str, Any] = {"near_dependent": {}, "rescaling": {}}
    rng = np.random.default_rng(119900)
    bids = np.arange(7, dtype=np.int64)
    for eps in (1e-2, 1e-4, 1e-6, 1e-9):
        c1 = np.ones((7, 1))
        c2 = c1 + eps * rng.normal(size=(7, 1))
        Xp = np.hstack([c1, c2])
        Yp = 0.15 * Xp[:, :1] + 0.02 * rng.normal(size=(7, 1))
        dec, wr, ev, bnd = verify_probe_only_interval_bound(
            np.array([1.0, 1.0]), np.zeros(1), np.array([0.3]), Xp, Yp, bids, tight_bound=True, two_sided_bound=True
        )
        out["near_dependent"][f"eps={eps:.0e}"] = {"decision": dec, "evals": int(ev), "bound": float(bnd) if math.isfinite(bnd) else None}
        print(f"  #9 eps={eps:.0e} -> {dec} (ev={ev})", flush=True)

    X_base = np.ones((7, 1), dtype=np.float64)
    Y_base = 0.35 * X_base + 0.02 * rng.normal(size=(7, 1))
    for sc in (1e-6, 1.0, 1e6):
        dec, wr, ev, bnd = verify_probe_only_interval_bound(
            np.array([sc]), np.zeros(1), np.array([0.3 * sc]), X_base * sc, Y_base * sc, bids, tight_bound=True, two_sided_bound=True
        )
        out["rescaling"][f"scale={sc:.0e}"] = {"decision": dec, "evals": int(ev), "bound_over_scale": float(bnd / sc) if math.isfinite(bnd) else None}
    return out


# ---------------------------------------------------------------------------
# #10 Correlation model mismatch (batch-specific heterogeneous rhos)
# ---------------------------------------------------------------------------
def run_10_correlation_mismatch() -> Dict[str, Any]:
    sizes = np.array([1, 2, 4, 8, 16, 32, 64])
    ids = np.arange(7).repeat(sizes)
    rhos_true = np.array([0.0, 0.1, 0.5, 0.9, 0.2, 0.8, 0.3])
    rng = np.random.default_rng(1191000)
    X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)
    n_trials = 400
    out: Dict[str, Any] = {"batch_rhos": rhos_true.tolist(), "batch_sizes": sizes.tolist()}

    for beta in (0.15, 0.25):
        acc = rej = dfr = 0
        for _ in range(n_trials):
            sd = 0.04 * np.sqrt(rhos_true + (1.0 - rhos_true) / sizes)
            y_b = beta * X[:, 0] + sd * rng.normal(size=7)
            dec, _, _, _ = verify_probe_only_interval_bound(
                x, m, d, X_rows, y_b[ids, None], ids, max_evals=300, tight_bound=True, two_sided_bound=True
            )
            if dec == "accept":
                acc += 1
            elif dec == "reject":
                rej += 1
            else:
                dfr += 1
        lo, hi = _wilson_95(acc, n_trials)
        out[f"beta={beta:.2f}"] = {
            "accept": acc, "reject": rej, "defer": dfr,
            "accept_rate": acc / n_trials,
            "wilson_95_lo": lo, "wilson_95_hi": hi,
        }
        print(f"  #10 beta={beta:.2f} | a/r/d={acc}/{rej}/{dfr} rate={acc/n_trials:.4f} CI95=[{lo:.4f},{hi:.4f}]", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round119_math_2b5c73e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_deferred_evidence": run_6_deferred_evidence(),
        "item_7_resumable_intervals": run_7_resumable_intervals(),
        "item_8_pruning_cost": run_8_pruning_cost(),
        "item_9_numerical_boundaries": run_9_numerical_boundaries(),
        "item_10_correlation_mismatch": run_10_correlation_mismatch(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
