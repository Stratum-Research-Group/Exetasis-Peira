#!/usr/bin/env python3
"""
research_round148_part2.py — Round 148 Part 2: Testing the `Δ vs 2r` phase
transition prediction from Round 148 #5 by comparing INT4 (`r ≈ 0.129`) vs
symmetric per-row INT8 (`r ≈ 0.008`, 16x smaller error ball) on the exact
same `d=384, N=10,000, 50 queries` geometries.

Prediction:
  Since `2 * r_int8 ≈ 0.016 < Δ ≈ 0.054` even on `clustered_0.2` and `isotropic`,
  INT8 certified candidate counts should collapse from ~2,000 back down to ~5-20
  while preserving 50/50 exact ordered top-5 and 4x smaller storage vs FP32.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round148_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round148_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _quant_int8(D: np.ndarray):
    amax = np.max(np.abs(D), axis=1, keepdims=True)
    scale = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(D / scale), -127, 127).astype(np.int8)
    D_hat = _norm_rows(q.astype(np.float32) * scale).astype(np.float32)
    return q, scale, D_hat


def _eval_cert_top5(D: np.ndarray, D_hat: np.ndarray, Q: np.ndarray, eps32: float, gamma_d: float) -> Dict[str, Any]:
    r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
    r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nx = np.linalg.norm(D.astype(np.float64), axis=1)
    nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)
    H = (Q @ D_hat.T).astype(np.float64)
    raw = (Q @ D.T).astype(np.float64)
    agree = 0
    c_cnts = []
    for i in range(len(Q)):
        ref5 = np.argsort(-raw[i], kind="stable")[:5].tolist()
        h = H[i]
        rad = r_up + gamma_d * (nx + nh) + 4.0 * eps32 * np.abs(h)
        upper = h + rad
        lower = h - rad
        s16 = np.argpartition(-h, 15)[:16]
        s16_sc = np.sort((D[s16] @ Q[i]).astype(np.float64))[::-1]
        b5 = float(s16_sc[4])
        l5 = float(np.partition(lower, -5)[-5])
        cut = max(l5, b5) - float(gamma_d * np.max(nx[s16])) - 4.0 * eps32 * abs(b5)
        cand = np.flatnonzero(upper >= cut)
        c_cnts.append(len(cand))
        c_sc = D[cand].astype(np.float64) @ Q[i].astype(np.float64)
        got5 = [int(cand[o]) for o in np.lexsort((cand, -c_sc))[:5]]
        agree += int(got5 == ref5)
    return {
        "mean_r": float(np.mean(r64)),
        "mean_cands": float(np.mean(c_cnts)),
        "exact_top5": f"{agree}/{len(Q)}",
        "ok": (agree == len(Q)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d, n_q = 10000, 384, 50
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    rows = []
    all_ok = True

    for label, sig in (("clustered_0.01", 0.01), ("clustered_0.05", 0.05), ("clustered_0.2", 0.2), ("isotropic", None)):
        rg = np.random.default_rng(148500)
        if sig is None:
            D = _norm_rows(rg.normal(size=(N, d))).astype(np.float32)
        else:
            centers = _norm_rows(rg.normal(size=(100, d))).astype(np.float32)
            D = _norm_rows(centers[np.arange(N) % 100] + sig * rg.normal(size=(N, d))).astype(np.float32)
        Q = _norm_rows(D[:n_q] + 0.02 * rg.normal(size=(n_q, d))).astype(np.float32)

        pk, sc = _pack_int4(D)
        D_hat4 = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        _, _, D_hat8 = _quant_int8(D)

        m4 = _eval_cert_top5(D, D_hat4, Q, eps32, gamma_d)
        m8 = _eval_cert_top5(D, D_hat8, Q, eps32, gamma_d)
        all_ok = all_ok and m4["ok"] and m8["ok"]
        reduction = round(m4["mean_cands"] / max(1e-6, m8["mean_cands"]), 1)
        row = {"geometry": label, "int4": m4, "int8": m8, "int4_to_int8_cand_ratio": reduction}
        rows.append(row)
        print(
            f"  {label:15s} | INT4 r={m4['mean_r']:.3f} cands={m4['mean_cands']:6.1f} ({m4['exact_top5']}) "
            f"vs INT8 r={m8['mean_r']:.4f} cands={m8['mean_cands']:5.1f} ({m8['exact_top5']}) [{reduction:.1f}x fewer]",
            flush=True,
        )

    payload = {
        "protocol": "research_round148_part2_int4_vs_int8_transition",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "rows": rows,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
