#!/usr/bin/env python3
"""
research_round234_part2_evt_repaired.py — Round 234 Part 2 (#13)
referencing frozen `round234_worker.py` (`1d1a425ad702...`):
  Repairs Model D's empirical extreme-value probability normalization defect
  identified in independent review df6b5aa/e0b0ea9:
    - Uses exact empirical CDF F(s_j) = cumsum(p_j) with F(s_m) == 1.0
      (eliminating the missing (1 - ((m-0.5)/m)^N) upper-tail mass!).
    - Verifies EXACT probability mass == 1.0 AND exact numerical agreement
      against brute-force enumeration on a 5-point discrete distribution for
      N=2 (25 outcomes) and N=3 (125 outcomes).
    - Re-evaluates Model D (repaired) vs naive buggy R232 vs frozen R231
      sqrt_log_N on `real_100k_fiqa_tcov_minilm.npz` (N in {500..95000}) with
      explicit reporting of `pmf_mass_sum` and `top_bin_mass` (saturation
      diagnostic when N > n_ref).

Writes runs_v3/research_round234_part2_evt_repaired/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_part2_evt_repaired"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _rmse(y: np.ndarray, yh: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def _exact_max_pmf(probs: np.ndarray, N: int) -> np.ndarray:
    """Exact PMF of max(N i.i.d. draws): P(M_N = s_j) = F(s_j)^N - F(s_{j-1})^N with F(s_m)=1."""
    cdf = np.cumsum(probs, dtype=np.float64)
    cdf[-1] = 1.0  # enforce exact unit endpoint
    cdf_n = np.power(cdf, N)
    return np.diff(np.concatenate(([0.0], cdf_n)))


def _verify_enumerable() -> Dict[str, Any]:
    s = np.array([0.1, 0.2, 0.5, 0.7, 0.9], dtype=np.float64)
    p = np.array([0.1, 0.2, 0.3, 0.25, 0.15], dtype=np.float64)
    checks: Dict[str, Any] = {}
    for N in (2, 3):
        pmf_formula = _exact_max_pmf(p, N)
        e_formula = float(np.dot(s, pmf_formula))
        # Brute-force enumeration over all 5^N outcomes
        e_enum = 0.0
        mass_enum = 0.0
        for idxs in itertools.product(range(len(s)), repeat=N):
            prob = 1.0
            for idx in idxs:
                prob *= float(p[idx])
            mass_enum += prob
            e_enum += prob * float(max(s[idx] for idx in idxs))
        checks[f"N={N}"] = {
            "n_outcomes": len(s) ** N,
            "formula_mass": float(np.sum(pmf_formula)),
            "enum_mass": round(mass_enum, 15),
            "formula_E_max": round(e_formula, 15),
            "enum_E_max": round(e_enum, 15),
            "abs_err": float(abs(e_formula - e_enum)),
            "ok": bool(abs(np.sum(pmf_formula) - 1.0) < 1e-14 and abs(e_formula - e_enum) < 1e-14),
        }
    return checks


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enum_checks = _verify_enumerable()
    assert all(v["ok"] for v in enum_checks.values())

    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    total = D.shape[0]
    q_sample = 256

    rng_split = np.random.default_rng(_det_seed("r232_evt_split"))
    perm = rng_split.permutation(total)
    Q_pool = D[perm[:256]]
    ref_10k = D[perm[256:10256]]
    S_ref = np.sort(Q_pool @ ref_10k.T, axis=1)  # (256, 10000)
    n_ref = S_ref.shape[1]
    unif_p = np.full(n_ref, 1.0 / float(n_ref), dtype=np.float64)
    ranks_buggy = (np.arange(1, n_ref + 1, dtype=np.float64) - 0.5) / float(n_ref)

    schedule = [(500, 15), (1000, 15), (2000, 15), (5000, 12), (10000, 10), (25000, 6), (50000, 5), (95000, 5)]
    rows: List[Dict[str, Any]] = []
    for N, reps in schedule:
        rng = np.random.default_rng(_det_seed(f"r234_evt_N={N}"))
        vals = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            idx = rng.choice(total, size=N + q_sample, replace=False)
            Q = D[idx[:q_sample]]
            T = D[idx[q_sample:]]
            q_max = np.full(q_sample, -2.0, dtype=np.float32)
            for start in range(0, N, 10000):
                np.maximum(q_max, np.max(Q @ T[start : start + 10000].T, axis=1), out=q_max)
            vals[r] = float(np.mean(q_max))

        pmf_fixed = _exact_max_pmf(unif_p, N)
        mass_fixed = float(np.sum(pmf_fixed))
        pred_fixed = float(np.mean(S_ref.astype(np.float64) @ pmf_fixed))

        pmf_buggy = np.diff(np.concatenate(([0.0], np.power(ranks_buggy, N))))
        mass_buggy = float(np.sum(pmf_buggy))
        pred_buggy = float(np.mean(S_ref.astype(np.float64) @ pmf_buggy))

        pred_frz = -0.167396 + 0.249281 * math.sqrt(math.log(N))
        rows.append({
            "N": N,
            "obs_mean_M_N": round(float(np.mean(vals)), 6),
            "pred_frozen_sqrt_log": round(pred_frz, 6),
            "pred_repaired_emp_evt": round(pred_fixed, 6),
            "repaired_pmf_mass": round(mass_fixed, 15),
            "repaired_top_bin_mass": round(float(pmf_fixed[-1]), 6),
            "pred_buggy_r232_emp_evt": round(pred_buggy, 6),
            "buggy_pmf_mass": round(mass_buggy, 6),
        })
        print(
            f"[#13] N={N:>6d} obs={rows[-1]['obs_mean_M_N']:.5f} "
            f"frz={pred_frz:.5f} fixed_EVT={pred_fixed:.5f} (mass={mass_fixed:.6f}, top={pmf_fixed[-1]:.3f}) "
            f"buggy={pred_buggy:.5f} (mass={mass_buggy:.4f})",
            flush=True,
        )

    Ns = np.array([r["N"] for r in rows], dtype=np.float64)
    y = np.array([r["obs_mean_M_N"] for r in rows], dtype=np.float64)
    y_frz = np.array([r["pred_frozen_sqrt_log"] for r in rows], dtype=np.float64)
    y_fix = np.array([r["pred_repaired_emp_evt"] for r in rows], dtype=np.float64)
    y_bug = np.array([r["pred_buggy_r232_emp_evt"] for r in rows], dtype=np.float64)
    te = Ns >= 5000.0
    all_mass_one = all(abs(r["repaired_pmf_mass"] - 1.0) < 1e-12 for r in rows)

    payload: Dict[str, Any] = {
        "round": "234_part2_evt_repaired",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "enumerable_discrete_verification": enum_checks,
        "all_repaired_pmf_mass_eq_one": all_mass_one,
        "rmse_5k_to_95k": {
            "frozen_r231_sqrt_log": round(_rmse(y[te], y_frz[te]), 6),
            "repaired_emp_evt": round(_rmse(y[te], y_fix[te]), 6),
            "buggy_r232_emp_evt": round(_rmse(y[te], y_bug[te]), 6),
        },
        "by_N": rows,
        "all_ok": bool(all_mass_one and all(v["ok"] for v in enum_checks.values())),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R234p2 ok={payload['all_ok']} mass_eq_1={all_mass_one} rmse_5k_95k={payload['rmse_5k_to_95k']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
