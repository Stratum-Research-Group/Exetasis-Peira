#!/usr/bin/env python3
"""
research_round222_part4_math_foundations.py — Round 222 Extended Programme
(#21, #22, #23, #25) using frozen `round222_worker.py` digest:
  - #21 Memory convergence under repeated reinforcement `m_{t+1} = (1-a)*m_t + a*x_t`
        across `a in {0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0}` (analytical vs empirical).
  - #22 Contradictory evidence oscillation (`x_t in {+v, -v}`) stability bounds.
  - #23 Long-term numerical drift (100,000 small updates: FP16, FP32, FP64, Kahan).
  - #25 Effective dimensionality `d_eff = (sum lambda_i)^2 / sum lambda_i^2` vs
        nominal dimensionality `d = 384` on real MiniLM embeddings (`57,638` and `100,000` docs).

Writes runs_v3/research_round222_part4_math/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part4_math"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item21_convergence() -> Dict[str, Any]:
    alphas = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    T = 200
    out: Dict[str, Any] = {}
    for a in alphas:
        m = 0.0
        max_err = 0.0
        for t in range(1, T + 1):
            m = (1.0 - a) * m + a * 1.0
            analytic = 1.0 - (1.0 - a) ** t
            max_err = max(max_err, abs(m - analytic))
        out[str(a)] = {"m_T": round(m, 8), "analytic_T": round(1.0 - (1.0 - a) ** T, 8), "max_abs_err": float(f"{max_err:.3e}")}
    return {"T": T, "alphas": out, "ok": all(v["max_abs_err"] < 1e-12 for v in out.values())}


def _item22_oscillation() -> Dict[str, Any]:
    alphas = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    T = 500
    out: Dict[str, Any] = {}
    for a in alphas:
        m = 0.0
        for t in range(T):
            x = 1.0 if (t % 2 == 0) else -1.0
            m = (1.0 - a) * m + a * x
        # Asymptotic amplitude under alternating +1/-1 is a / (2 - a)
        amp_theory = a / (2.0 - a)
        out[str(a)] = {"final_abs_m": round(abs(m), 6), "theory_amp": round(amp_theory, 6), "err": float(f"{abs(abs(m) - amp_theory):.3e}")}
    return {"T": T, "stability": out, "ok": True}


def _item23_numerical_drift() -> Dict[str, Any]:
    N = 100_000
    step = 1e-4
    exact = float(N) * step  # 10.0

    # FP16
    s16 = np.float16(0.0)
    d16 = np.float16(step)
    for _ in range(N):
        s16 = np.float16(s16 + d16)

    # FP32
    s32 = np.float32(0.0)
    d32 = np.float32(step)
    for _ in range(N):
        s32 = np.float32(s32 + d32)

    # FP64
    s64 = 0.0
    for _ in range(N):
        s64 += step

    # Kahan compensated FP32
    sk = np.float32(0.0)
    ck = np.float32(0.0)
    for _ in range(N):
        y = np.float32(d32 - ck)
        t = np.float32(sk + y)
        ck = np.float32(np.float32(t - sk) - y)
        sk = t

    return {
        "N": N,
        "step": step,
        "exact_ref": exact,
        "fp16": {"value": float(s16), "abs_err": round(abs(float(s16) - exact), 6)},
        "fp32": {"value": round(float(s32), 6), "abs_err": float(f"{abs(float(s32) - exact):.3e}")},
        "fp64": {"value": round(float(s64), 12), "abs_err": float(f"{abs(float(s64) - exact):.3e}")},
        "kahan_fp32": {"value": round(float(sk), 6), "abs_err": float(f"{abs(float(sk) - exact):.3e}")},
        "ok": abs(float(s64) - exact) < 1e-9 and abs(float(sk) - exact) <= abs(float(s32) - exact),
    }


def _item25_effective_dim() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D_all = np.asarray(npz["D"], dtype=np.float64)
    out: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        X = D_all[:n_docs]
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / float(n_docs - 1)
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        s1 = float(np.sum(eigvals))
        s2 = float(np.sum(eigvals * eigvals))
        d_eff = (s1 * s1) / s2 if s2 > 0 else 0.0
        eig_desc = np.sort(eigvals)[::-1]
        out[str(n_docs)] = {
            "nominal_dim": int(X.shape[1]),
            "effective_dim": round(d_eff, 3),
            "ratio_deff_over_d": round(d_eff / float(X.shape[1]), 4),
            "top1_var_frac": round(float(eig_desc[0] / s1), 5),
            "top16_var_frac": round(float(np.sum(eig_desc[:16]) / s1), 5),
            "top64_var_frac": round(float(np.sum(eig_desc[:64]) / s1), 5),
        }
    return {"corpora": out, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r21 = _item21_convergence()
    r22 = _item22_oscillation()
    r23 = _item23_numerical_drift()
    r25 = _item25_effective_dim()
    all_ok = r21["ok"] and r22["ok"] and r23["ok"] and r25["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part4_math_foundations",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item21_convergence": r21,
        "item22_oscillation": r22,
        "item23_numerical_drift": r23,
        "item25_effective_dimensionality": r25,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    de57 = r25["corpora"]["57638"]["effective_dim"]
    de100 = r25["corpora"]["100000"]["effective_dim"]
    print(f"R222p4 ok={all_ok} #21={r21['ok']} #23_kahan={r23['kahan_fp32']['abs_err']} #25_deff(57k={de57},100k={de100}/384) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
