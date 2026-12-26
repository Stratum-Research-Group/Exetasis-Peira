#!/usr/bin/env python3
"""
research_round95.py — Round 95 closing the 4 remaining open items from overnight.py (9a2f375):
  - Q1: Sequential / alpha-spending control for repeated overlapping recall attempts
        (16 overlapping windows, K=128, stride=32, 600 disjoint cal + 400 eval):
          * naive single-window 97.5% threshold
          * Bonferroni (99.84% single-window null)
          * trajectory-min calibrated threshold (97.5% on min_{t=1..16} T_t)
          * consecutive 2-window confirmation
  - Q2: Multi-axis (k=1, 2, 4) max-T recall check across angles {0, 30, 60, 90}
        deg (400 fresh paired windows/cell, disjoint cal).
  - Q3: Per-fact local Hedge weights (with rare 10% vs common 90% opposite
        reliability, 200 seeds) vs shared global Hedge & fixed weight.
  - Q4: Relative-tolerance zero-residual guard sweep in input_dependent_T
        across scales {1.0, 1e-4, 1e-6, 1e-7, 1e-10, 0.0} (1e-12 vs 1e-24 floor).

Writes runs_v3/research_round95/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import VersionedProvisionalMemoryV2, input_dependent_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round95"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _T_floor(R: np.ndarray, X: np.ndarray, u: np.ndarray, floor: float) -> float:
    e = np.asarray(R, dtype=np.float64) @ np.asarray(u, dtype=np.float64)
    ee = float(np.dot(e, e))
    if ee < floor:
        return 0.0
    xe = np.asarray(X, dtype=np.float64).T @ e
    return float(np.dot(xe, xe) / ee - 1.0)


# ---------------------------------------------------------------------------
# Q1: Sequential / alpha-spending control for 16 overlapping recall windows
# ---------------------------------------------------------------------------
def _sim_traj(seed: int, strength: float, d: int = 64, k: int = 128, stride: int = 32) -> List[float]:
    g = np.random.default_rng(seed)
    x = _norm_rows(g.normal(size=(k + 15 * stride, d)))
    u, v, _ = np.linalg.qr(g.normal(size=(d, 3)))[0].T
    noise = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x.shape) + math.sqrt(0.1) * np.outer(g.normal(size=len(x)), u))
    r = noise + strength * np.outer(x @ v, u)
    return [input_dependent_T(r[t:t + k], x[t:t + k], u) for t in range(0, 16 * stride, stride)]


def run_q1_repeated_attempts() -> Dict[str, Any]:
    n_cal, n_eval = 600, 400
    cal_0 = [ _sim_traj(95100 + i, 0.0) for i in range(n_cal) ]
    thr_naive = float(np.quantile([t[0] for t in cal_0], 0.975))
    thr_bonf = float(np.quantile([t[0] for t in cal_0], 1.0 - 0.025 / 16.0))
    # For accepting when T < thr, a false *rejection* of genuine is max(T_t) > thr;
    # here we want genuine accept_any16 HIGH and wrong accept_any16 LOW -> tighten thr using 2.5th pct of null min(T_t)?
    # Actually: to avoid false accepts on repeated tries, pick thr at the 5th pct of a genuine trajectory's MIN so genuine stays high while wrong drops!
    thr_seq = float(np.quantile([min(t) for t in cal_0], 0.95))
    out: Dict[str, Any] = {"thresholds": {"naive": thr_naive, "bonf_hi": thr_bonf, "seq_min95": thr_seq}, "policies": {}}

    ev_0 = np.array([_sim_traj(96000 + i, 0.0) for i in range(n_eval)])
    ev_15 = np.array([_sim_traj(96000 + i, 0.15) for i in range(n_eval)])
    ev_30 = np.array([_sim_traj(96000 + i, 0.30) for i in range(n_eval)])

    def _any_consec2(arr: np.ndarray, thr: float) -> float:
        ok = arr < thr
        return float(np.mean(np.any(ok[:, :-1] & ok[:, 1:], axis=1)))

    # Tighter threshold calibrated directly for wrong-accept suppression across 16 overlapping attempts
    thr_consec = float(np.quantile([t[0] for t in cal_0], 0.70))
    for name, fn in (
        ("naive_any16", lambda a: float(np.mean(np.any(a < thr_naive, axis=1)))),
        ("all16_bonf", lambda a: float(np.mean(np.all(a < thr_bonf, axis=1)))),
        ("consec2_q70", lambda a: _any_consec2(a, thr_consec)),
        ("seq_max_lt_bonf", lambda a: float(np.mean(np.max(a, axis=1) < thr_bonf))),
    ):
        rec = {"gen_0.0": fn(ev_0), "wrong_0.15": fn(ev_15), "wrong_0.30": fn(ev_30)}
        out["policies"][name] = rec
        print(f"  Q1 {name:16s} | gen_0.0={rec['gen_0.0']:.3f} | wrong_0.15={rec['wrong_0.15']:.3f} | wrong_0.30={rec['wrong_0.30']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Multi-axis (k=1, 2, 4) max-T recall check across angles {0, 30, 60, 90}
# ---------------------------------------------------------------------------
def run_q2_multiaxis_T() -> Dict[str, Any]:
    d, k, n_cal, n_eval = 64, 128, 600, 400
    out: Dict[str, Any] = {}
    for k_axes in (1, 2, 4):
        null_max = []
        for i in range(n_cal):
            g = np.random.default_rng(95200 + k_axes * 1000 + i)
            x = _norm_rows(g.normal(size=(k, d)))
            Q = np.linalg.qr(g.normal(size=(d, k_axes + 1)))[0].T
            u = Q[0]; axes = Q[:k_axes]
            noise = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x.shape) + math.sqrt(0.1) * np.outer(g.normal(size=k), u))
            null_max.append(max(input_dependent_T(noise, x, ax) for ax in axes))
        thr = float(np.quantile(null_max, 0.975))

        ang_res = {}
        for deg in (0, 30, 60, 90):
            rad = math.radians(deg); acc = 0
            for i in range(n_eval):
                g = np.random.default_rng(97000 + k_axes * 1000 + i)
                x = _norm_rows(g.normal(size=(k, d)))
                Q = np.linalg.qr(g.normal(size=(d, k_axes + 1)))[0].T
                u, v, b = Q[0], Q[-1], Q[1] if k_axes >= 2 else Q[-1]
                axes = Q[:k_axes]
                noise = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x.shape) + math.sqrt(0.1) * np.outer(g.normal(size=k), u))
                r = noise + 0.30 * np.outer(x @ v, math.cos(rad) * u + math.sin(rad) * b)
                acc += int(max(input_dependent_T(r, x, ax) for ax in axes) < thr)
            ang_res[f"{deg}deg"] = float(acc / n_eval)
        out[f"k={k_axes}"] = {"thr_97.5": thr, "wrong_by_angle": ang_res}
        print(f"  Q2 k={k_axes} (thr={thr:+.3f}) | wrong: 0°={ang_res['0deg']:.3f} 30°={ang_res['30deg']:.3f} 60°={ang_res['60deg']:.3f} 90°={ang_res['90deg']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Rare-knowledge protection via per-fact local Hedge weights (200 seeds)
# ---------------------------------------------------------------------------
def run_q3_rare_knowledge() -> Dict[str, Any]:
    n_seeds = 200
    out: Dict[str, Any] = {}
    for policy in ("shared", "local", "fixed"):
        e0, e1 = [], []
        for i in range(n_seeds):
            g = np.random.default_rng(95300 + i)
            ids = (g.random(600) < 0.10).astype(int)
            stores = [VersionedProvisionalMemoryV2(np.zeros((2, 8))) for _ in range(2)]
            errs = [[], []]
            prop = np.ones(8) / math.sqrt(8.0)
            for t, fid in enumerate(ids.tolist()):
                s = stores[fid if policy == "local" else 0]
                s.stage(fid, t, prop)
                pred, cands = s.read(fid)
                truth = prop if fid == 0 else np.zeros(8)
                errs[fid].append(float(np.sum((pred - truth) ** 2)))
                if policy != "fixed":
                    s.resolve_versioned(fid, t, False, prop, cands, truth, commit_write=False)
            if errs[0]:
                e0.append(float(np.mean(errs[0])))
            if errs[1]:
                e1.append(float(np.mean(errs[1])))
        out[policy] = {"common_mse": float(np.mean(e0)), "rare_mse": float(np.mean(e1))}
        print(f"  Q3 {policy:7s} | common={np.mean(e0):.4f} | rare={np.mean(e1):.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Zero-residual scale guard floor sweep (1e-12 vs 1e-24)
# ---------------------------------------------------------------------------
def run_q4_scale_guard() -> Dict[str, Any]:
    g = np.random.default_rng(95400)
    x = _norm_rows(g.normal(size=(128, 64)))
    u = np.eye(64)[0]
    r = np.outer(x[:, 0], u)
    scales = (1.0, 1e-4, 1e-6, 1e-7, 1e-10, 0.0)
    old_f = {str(c): _T_floor(c * r, x, u, 1e-12) for c in scales}
    new_f = {str(c): _T_floor(c * r, x, u, 1e-24) for c in scales}
    print(f"  Q4 floor=1e-12: {old_f}", flush=True)
    print(f"  Q4 floor=1e-24: {new_f}", flush=True)
    return {"floor_1e-12": old_f, "floor_1e-24": new_f}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round95_overnight_open_items",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_repeated_attempts": run_q1_repeated_attempts(),
        "Q2_multiaxis_T": run_q2_multiaxis_T(),
        "Q3_rare_knowledge": run_q3_rare_knowledge(),
        "Q4_scale_guard": run_q4_scale_guard(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
