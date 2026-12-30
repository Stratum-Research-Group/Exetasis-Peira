#!/usr/bin/env python3
"""
research_round236_part5_exact_order_stats.py — Round 236 Part 5 (#13)
referencing frozen `round236_worker.py` (`37e5632909b3...`):
  Computes the EXACT analytical finite-population extreme-value order
  statistics for a pool M = 99,744 (`real_100k_fiqa_tcov_minilm.npz`,
  exact same split & 256 queries as Round 235 Part 4!):
    - WITHOUT replacement: P(M_N = s_(j)) = C(j-1, N-1) / C(M, N)  [log-space]
    - WITH replacement:    P(M_N = s_(j)) = (j/M)^N - ((j-1)/M)^N
  Verifies `sum(pmf) == 1.0` to machine precision across ALL 9 values of N
  (500..95,000), and compares exact analytical means & gaps directly against
  Round 235 Part 4's Monte Carlo estimates and the `N_eff` approximation!

Writes runs_v3/research_round236_part5_exact_order_stats/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.special import gammaln  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round236_part5_exact_order_stats"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
MC_JSON = REPO_ROOT / "runs_v3" / "research_round235_part4_finite_pop_evt" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _pmf_without_replacement(M: int, N: int) -> np.ndarray:
    """Exact P(max of N drawn without replacement from 1..M == j) in log space."""
    j = np.arange(N, M + 1, dtype=np.float64)
    log_denom = float(gammaln(M + 1) - gammaln(N + 1) - gammaln(M - N + 1))
    log_num = gammaln(j) - gammaln(N) - gammaln(j - N + 1)
    pmf = np.zeros(M, dtype=np.float64)
    pmf[N - 1 :] = np.exp(log_num - log_denom)
    return pmf


def _pmf_with_replacement(M: int, N: int) -> np.ndarray:
    """Exact P(max of N drawn with replacement from 1..M == j)."""
    j = np.arange(1, M + 1, dtype=np.float64)
    cdf = np.power(j / float(M), N)
    cdf[-1] = 1.0
    return np.diff(np.concatenate(([0.0], cdf)))


def _rmse(a: List[float], b: List[float]) -> float:
    return float(np.sqrt(np.mean((np.array(a) - np.array(b)) ** 2)))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mc = json.loads(MC_JSON.read_text())

    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    rng_sp = np.random.default_rng(_det_seed("r235_p4_split"))
    perm = rng_sp.permutation(D.shape[0])
    Q_fixed = D[perm[:256]]
    pool = D[perm[256:]]
    M = pool.shape[0]
    S_sorted = np.sort(Q_fixed @ pool.T, axis=1).astype(np.float64)  # (256, 99744)

    rows: List[Dict[str, Any]] = []
    all_mass_ok = True
    for r_mc in mc["by_N"]:
        N = int(r_mc["N"])
        p_wo = _pmf_without_replacement(M, N)
        p_wi = _pmf_with_replacement(M, N)
        mass_wo = float(np.sum(p_wo))
        mass_wi = float(np.sum(p_wi))
        if abs(mass_wo - 1.0) > 1e-9 or abs(mass_wi - 1.0) > 1e-9:
            all_mass_ok = False
        ex_wo = float(np.mean(S_sorted @ p_wo))
        ex_wi = float(np.mean(S_sorted @ p_wi))
        ex_gap = ex_wi - ex_wo
        rows.append({
            "N": N,
            "exact_mass_without": round(mass_wo, 12),
            "exact_mass_with": round(mass_wi, 12),
            "exact_E_without": round(ex_wo, 6),
            "mc_E_without": r_mc["mean_M_without_rep"],
            "exact_E_with": round(ex_wi, 6),
            "mc_E_with": r_mc["mean_M_with_rep"],
            "exact_gap": round(ex_gap, 6),
            "mc_gap": r_mc["obs_gap_with_minus_without"],
            "neff_approx_gap": r_mc["pred_gap_sqrt_log_Neff"],
        })
        print(
            f"[#13 exact N={N:>5d}] wo={ex_wo:.5f}(mc={r_mc['mean_M_without_rep']:.5f}) "
            f"wi={ex_wi:.5f}(mc={r_mc['mean_M_with_rep']:.5f}) "
            f"gap={ex_gap:+.5f}(neff={r_mc['pred_gap_sqrt_log_Neff']:+.5f})",
            flush=True,
        )

    rmse_wo_mc = _rmse([r["exact_E_without"] for r in rows], [r["mc_E_without"] for r in rows])
    rmse_wi_mc = _rmse([r["exact_E_with"] for r in rows], [r["mc_E_with"] for r in rows])
    rmse_gap_neff = _rmse([r["exact_gap"] for r in rows], [r["neff_approx_gap"] for r in rows])

    payload: Dict[str, Any] = {
        "round": "236_part5_exact_order_stats",
        "commit": _git_head(),
        "review_commit": "1d13d69",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round236_worker.py"),
        "source_mc_sha256": _sha256_file(MC_JSON),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pool_size_M": M,
        "all_exact_pmf_mass_eq_one": all_mass_ok,
        "rmse_exact_vs_mc_without": round(rmse_wo_mc, 6),
        "rmse_exact_vs_mc_with": round(rmse_wi_mc, 6),
        "rmse_exact_gap_vs_neff_approx": round(rmse_gap_neff, 6),
        "by_N": rows,
        "all_ok": all_mass_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R236p5 ok={all_mass_ok} rmse_wo_mc={rmse_wo_mc:.6f} rmse_wi_mc={rmse_wi_mc:.6f} rmse_gap_neff={rmse_gap_neff:.6f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_mass_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
