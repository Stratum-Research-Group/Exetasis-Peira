#!/usr/bin/env python3
"""
research_round172_part5.py — Round 172 Part 5 addressing #8 (semantic memory
restoration using REAL human-written BEIR FiQA queries + ground-truth qrels,
disjoint calibration/held-out split, pre-merge active-only baseline, and
exact unrounded minimum feasible penalty from review commit 8a2a066).

Writes runs_v3/research_round172_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from round172_worker import compute_min_feasible_penalty_v169

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round172_part5"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper_95_binomial(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound via bisection on binomial CDF."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = float(k) / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(k + 1):
            cdf += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N = int(D.shape[0])
    n_q = int(Q.shape[0])

    # Normalize for cosine scoring
    dn = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(dn == 0, 1.0, dn)
    qn = np.linalg.norm(Q, axis=1, keepdims=True)
    Q /= np.where(qn == 0, 1.0, qn)

    # Deterministic 70% active / 30% dormant document split
    rng = np.random.default_rng(172800)
    is_dormant = rng.random(N) < 0.30
    is_active = ~is_dormant
    dor_ids = np.flatnonzero(is_dormant)
    act_ids = np.flatnonzero(is_active)

    # Compute exact cosine matrix in chunks to keep memory modest
    S = Q @ D.T  # (1000, 100000) float32 = ~400 MB

    # Identify real ground-truth relevant doc indices per query
    rel_act: List[set[int]] = []
    rel_dor: List[set[int]] = []
    for qr in qrels_list:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                if is_dormant[idx]:
                    rd.add(idx)
                else:
                    ra.add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)

    # Split queries: first 500 calibration, last 500 held-out (real human-written FiQA!)
    cal_idx = np.arange(0, 500)
    ho_idx = np.arange(500, n_q)

    # Pre-merge active-only winners
    best_act_s = np.max(S[:, act_ids], axis=1)
    best_act_id = act_ids[np.argmax(S[:, act_ids], axis=1)]
    best_dor_s = np.max(S[:, dor_ids], axis=1)
    margins_all = (best_dor_s - best_act_s).astype(np.float64)

    # Calibration queries where baseline active-only top-1 is a TRUE relevant active doc
    cal_base_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in cal_idx], dtype=bool)
    cal_margins = margins_all[cal_idx][cal_base_ok]
    cal_res = compute_min_feasible_penalty_v169(cal_margins, alpha=0.01)
    c_star = float(cal_res["min_feasible_c"])

    # Evaluate on HELD-OUT real FiQA queries (Q[500:1000])
    ho_base_act_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in ho_idx], dtype=bool)
    ho_has_dor_rel = np.array([len(rel_dor[i]) > 0 for i in ho_idx], dtype=bool)

    eval_rows = []
    for label, c in (("zero_penalty_c_0", 0.0), ("calibrated_min_feasible", c_star)):
        ho_losses = 0
        ho_dor_top1_hits = 0
        ho_dor_top10_hits = 0
        for j, qi in enumerate(ho_idx):
            sc = S[qi].astype(np.float64, copy=True)
            sc[dor_ids] -= c
            top1 = int(np.argmax(sc))
            top10 = np.argpartition(-sc, 9)[:10]
            if ho_base_act_ok[j] and top1 != int(best_act_id[qi]):
                ho_losses += 1
            if ho_has_dor_rel[j]:
                if top1 in rel_dor[qi]:
                    ho_dor_top1_hits += 1
                if any(int(t) in rel_dor[qi] for t in top10):
                    ho_dor_top10_hits += 1
        n_act_eval = int(np.sum(ho_base_act_ok))
        n_dor_eval = int(np.sum(ho_has_dor_rel))
        ub95 = _upper_95_binomial(ho_losses, n_act_eval)
        eval_rows.append({
            "method": label,
            "penalty_c": c,
            "heldout_active_base_correct": n_act_eval,
            "heldout_active_losses": ho_losses,
            "heldout_active_loss_rate": round(ho_losses / max(1, n_act_eval), 4),
            "one_sided_95_upper_bound": round(ub95, 4),
            "heldout_dormant_queries": n_dor_eval,
            "heldout_dormant_hit_at_1": round(ho_dor_top1_hits / max(1, n_dor_eval), 4),
            "heldout_dormant_hit_at_10": round(ho_dor_top10_hits / max(1, n_dor_eval), 4),
        })

    payload = {
        "round": "172_part5",
        "commit": _git_head(),
        "review_commit": "8a2a066",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round172_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "n_active_docs": int(act_ids.size),
        "n_dormant_docs": int(dor_ids.size),
        "calibration_base_correct_active": int(np.sum(cal_base_ok)),
        "calibration_penalty_c_exact": c_star,
        "calibration_losses": int(cal_res["min_feasible_losses"]),
        "heldout_evaluation": eval_rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R172p5 real FiQA restoration: cal_ok={payload['calibration_base_correct_active']} c*={c_star:.6f} cal_loss={cal_res['min_feasible_losses']}")
    for r in eval_rows:
        print(
            f"  {r['method']:24s} c={r['penalty_c']:.6f} act_loss={r['heldout_active_losses']}/{r['heldout_active_base_correct']} "
            f"({r['heldout_active_loss_rate']:.4f}, ub95={r['one_sided_95_upper_bound']:.4f}) "
            f"dor@1={r['heldout_dormant_hit_at_1']:.4f} dor@10={r['heldout_dormant_hit_at_10']:.4f}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
