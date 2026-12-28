#!/usr/bin/env python3
"""
research_round173_part2.py — Round 173 #7 (dual-channel / reserved dormant slots
at equal total k=10 on real BEIR FiQA 100k docs / 1k human-written queries) and
#8 (explicit separation of execution success from the 1% statistical bound decision).

Writes runs_v3/research_round173_part2/results.json and MANIFEST.sha256.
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
from round173_worker import compute_min_feasible_penalty_v169

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round173_part2"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper_95_binomial(k: int, n: int) -> float:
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


def _ndcg_at_k(ranked_ids: List[int], rel_set: set[int], k: int = 10) -> float:
    if not rel_set:
        return 0.0
    dcg = 0.0
    for rank, did in enumerate(ranked_ids[:k], start=1):
        if did in rel_set:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _ordered_topk(scores: np.ndarray, ids: np.ndarray, k: int) -> List[int]:
    ok = min(k, int(scores.size))
    if ok <= 0:
        return []
    thr = float(np.partition(scores, scores.size - ok)[scores.size - ok])
    cand_l = np.flatnonzero(scores >= thr)
    cand_g = ids[cand_l]
    ord_i = np.lexsort((cand_g, -scores[cand_l]))[:ok]
    return [int(x) for x in cand_g[ord_i].tolist()]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, n_q = int(D.shape[0]), int(Q.shape[0])

    dn = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(dn == 0, 1.0, dn)
    qn = np.linalg.norm(Q, axis=1, keepdims=True)
    Q /= np.where(qn == 0, 1.0, qn)

    # Exact same deterministic 70% active / 30% dormant split as Round 172 Part 5
    rng = np.random.default_rng(172800)
    is_dormant = rng.random(N) < 0.30
    is_active = ~is_dormant
    dor_ids = np.flatnonzero(is_dormant)
    act_ids = np.flatnonzero(is_active)

    S = Q @ D.T
    rel_act: List[set[int]] = []
    rel_dor: List[set[int]] = []
    rel_all: List[set[int]] = []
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
        rel_all.append(ra | rd)

    cal_idx = np.arange(0, 500)
    ho_idx = np.arange(500, n_q)

    best_act_s = np.max(S[:, act_ids], axis=1)
    best_act_id = act_ids[np.argmax(S[:, act_ids], axis=1)]
    best_dor_s = np.max(S[:, dor_ids], axis=1)
    margins_all = (best_dor_s - best_act_s).astype(np.float64)

    cal_base_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in cal_idx], dtype=bool)
    cal_res = compute_min_feasible_penalty_v169(margins_all[cal_idx][cal_base_ok], alpha=0.01)
    c_star = float(cal_res["min_feasible_c"])

    ho_base_act_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in ho_idx], dtype=bool)
    ho_has_dor_rel = np.array([len(rel_dor[i]) > 0 for i in ho_idx], dtype=bool)
    ho_has_any_rel = np.array([len(rel_all[i]) > 0 for i in ho_idx], dtype=bool)
    n_act_eval = int(np.sum(ho_base_act_ok))
    n_dor_eval = int(np.sum(ho_has_dor_rel))
    n_any_eval = int(np.sum(ho_has_any_rel))

    all_ids = np.arange(N, dtype=np.int64)
    # Precompute top-10 active and top-10 dormant per held-out query for fast exact dual-channel eval
    top10_act = [_ordered_topk(S[qi, act_ids].astype(np.float64), act_ids, 10) for qi in ho_idx]
    top10_dor = [_ordered_topk(S[qi, dor_ids].astype(np.float64), dor_ids, 10) for qi in ho_idx]

    policies = [
        ("active_only_10_0", "dual", 10, 0, None),
        ("zero_penalty_c_0", "merged", 0, 0, 0.0),
        ("calibrated_min_feasible", "merged", 0, 0, c_star),
        ("dual_channel_9_1", "dual", 9, 1, None),
        ("dual_channel_8_2", "dual", 8, 2, None),
        ("dual_channel_7_3", "dual", 7, 3, None),
    ]

    rows: List[Dict[str, Any]] = []
    for name, mode, n_act_slots, n_dor_slots, pen in policies:
        id_losses = 0
        rel_losses = 0
        dor_top1_hits = 0
        dor_chan_top1_hits = 0
        dor_top10_hits = 0
        ndcg_sum = 0.0

        for j, qi in enumerate(ho_idx):
            if mode == "dual":
                act_part = top10_act[j][:n_act_slots]
                dor_part = top10_dor[j][:n_dor_slots]
                ranked = act_part + dor_part
                top1 = ranked[0]
                dor_c1 = dor_part[0] if dor_part else None
            else:
                sc = S[qi].astype(np.float64, copy=True)
                assert pen is not None
                sc[dor_ids] -= pen
                ranked = _ordered_topk(sc, all_ids, 10)
                top1 = ranked[0]
                dor_c1 = top1

            if ho_base_act_ok[j]:
                if top1 != int(best_act_id[qi]):
                    id_losses += 1
                if top1 not in rel_all[qi]:
                    rel_losses += 1
            if ho_has_dor_rel[j]:
                if top1 in rel_dor[qi]:
                    dor_top1_hits += 1
                if dor_c1 is not None and dor_c1 in rel_dor[qi]:
                    dor_chan_top1_hits += 1
                if any(t in rel_dor[qi] for t in ranked):
                    dor_top10_hits += 1
            if ho_has_any_rel[j]:
                ndcg_sum += _ndcg_at_k(ranked, rel_all[qi], k=10)

        ub95_id = _upper_95_binomial(id_losses, n_act_eval)
        ub95_rel = _upper_95_binomial(rel_losses, n_act_eval)
        rows.append({
            "policy": name,
            "mode": mode,
            "total_k": 10,
            "active_slots": n_act_slots if mode == "dual" else None,
            "dormant_slots": n_dor_slots if mode == "dual" else None,
            "penalty_c": pen,
            "active_base_correct": n_act_eval,
            "active_identity_losses": id_losses,
            "active_identity_ub95": round(ub95_id, 4),
            "active_relevance_losses": rel_losses,
            "active_relevance_ub95": round(ub95_rel, 4),
            "dormant_queries": n_dor_eval,
            "dormant_top1_hits": dor_top1_hits,
            "dormant_channel_top1_hits": dor_chan_top1_hits,
            "dormant_hit_at_10_hits": dor_top10_hits,
            "dormant_hit_at_10_rate": round(dor_top10_hits / max(1, n_dor_eval), 4),
            "overall_ndcg_at_10": round(ndcg_sum / max(1, n_any_eval), 4),
            "stat_1pct_bound_proven": bool(ub95_id <= 0.01 and n_act_eval >= 299),
        })

    payload = {
        "round": "173_part2",
        "commit": _git_head(),
        "review_commit": "f9a43ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round173_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "n_active_docs": int(act_ids.size),
        "n_dormant_docs": int(dor_ids.size),
        "calibration_base_correct_active": int(np.sum(cal_base_ok)),
        "calibration_penalty_c_exact": c_star,
        "heldout_active_base_correct": n_act_eval,
        "heldout_dormant_queries": n_dor_eval,
        "heldout_any_rel_queries": n_any_eval,
        "minimum_n_for_1pct_95conf_zero_loss": int(math.ceil(math.log(0.05) / math.log(0.99))),
        "policies": rows,
        "execution_ok": True,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R173p2 FiQA dual-channel (k=10): n_act={n_act_eval} n_dor={n_dor_eval} n_any={n_any_eval} c*={c_star:.6f}")
    for r in rows:
        print(
            f"  {r['policy']:24s} id_loss={r['active_identity_losses']:2d}/{n_act_eval} "
            f"rel_loss={r['active_relevance_losses']:2d}/{n_act_eval} "
            f"dor_c1={r['dormant_channel_top1_hits']:3d}/{n_dor_eval} "
            f"dor@10={r['dormant_hit_at_10_hits']:3d}/{n_dor_eval} ({r['dormant_hit_at_10_rate']:.4f}) "
            f"ndcg@10={r['overall_ndcg_at_10']:.4f} 1pct_proven={r['stat_1pct_bound_proven']}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} execution_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
