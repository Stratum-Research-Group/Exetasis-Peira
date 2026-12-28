#!/usr/bin/env python3
"""
research_round174_part2.py — Round 174 #7 (equivalent ranking-position
comparisons materializing exactly 10 displayed IDs per policy on the same
500 held-out FiQA queries, reporting global Hit@1, first dormant candidate hit,
dormant Hit@10, active identity & relevance losses, nDCG@10 separately, PLUS a
forced first-position swap proving the loss counter triggers!).

Writes runs_v3/research_round174_part2/results.json and MANIFEST.sha256.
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
from round174_worker import compute_min_feasible_penalty_v169

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round174_part2"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper_95_binomial(k: int, n: int) -> float:
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = float(k) / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def _ndcg_at_10(ranked: List[int], rel: set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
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


def _score_displayed_list(
    ranked_10: List[int],
    best_act_id: int,
    base_act_ok: bool,
    rel_all: set[int],
    rel_dor: set[int],
    first_dor_slot_id: int | None,
) -> Dict[str, int | float]:
    assert len(ranked_10) == 10
    top1 = ranked_10[0]
    return {
        "active_id_loss": 1 if (base_act_ok and top1 != best_act_id) else 0,
        "active_rel_loss": 1 if (base_act_ok and top1 not in rel_all) else 0,
        "global_dormant_hit1": 1 if (len(rel_dor) > 0 and top1 in rel_dor) else 0,
        "first_dormant_slot_hit": 1 if (len(rel_dor) > 0 and first_dor_slot_id is not None and first_dor_slot_id in rel_dor) else 0,
        "dormant_hit10": 1 if (len(rel_dor) > 0 and any(t in rel_dor for t in ranked_10)) else 0,
        "ndcg10": _ndcg_at_10(ranked_10, rel_all),
    }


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

    rng = np.random.default_rng(172800)
    is_dormant = rng.random(N) < 0.30
    dor_ids = np.flatnonzero(is_dormant)
    act_ids = np.flatnonzero(~is_dormant)
    all_ids = np.arange(N, dtype=np.int64)

    S = Q @ D.T
    rel_act, rel_dor, rel_all = [], [], []
    for qr in qrels_list:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dormant[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    cal_idx = np.arange(0, 500)
    ho_idx = np.arange(500, n_q)

    best_act_s = np.max(S[:, act_ids], axis=1)
    best_act_id = act_ids[np.argmax(S[:, act_ids], axis=1)]
    best_dor_s = np.max(S[:, dor_ids], axis=1)
    cal_base_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in cal_idx], dtype=bool)
    c_star = float(compute_min_feasible_penalty_v169((best_dor_s - best_act_s)[cal_idx][cal_base_ok].astype(np.float64), alpha=0.01)["min_feasible_c"])

    ho_base_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in ho_idx], dtype=bool)
    n_act = int(np.sum(ho_base_ok))
    n_dor = int(sum(1 for qi in ho_idx if len(rel_dor[qi]) > 0))
    n_any = len(ho_idx)

    top10_act = [_ordered_topk(S[qi, act_ids].astype(np.float64), act_ids, 10) for qi in ho_idx]
    top10_dor = [_ordered_topk(S[qi, dor_ids].astype(np.float64), dor_ids, 10) for qi in ho_idx]

    # Forced first-position swap control: proves _score_displayed_list detects active_id_loss!
    swap_res = _score_displayed_list(
        [int(dor_ids[0])] + top10_act[0][:9],
        int(best_act_id[ho_idx[0]]),
        True,
        rel_all[ho_idx[0]],
        rel_dor[ho_idx[0]],
        int(dor_ids[0]),
    )
    swap_detected = (swap_res["active_id_loss"] == 1)

    policies = [
        ("active_only_10_0", "dual", 10, 0, None),
        ("zero_penalty_c_0", "merged", 0, 0, 0.0),
        ("calibrated_min_feasible", "merged", 0, 0, c_star),
        ("dual_channel_9_1", "dual", 9, 1, None),
        ("dual_channel_8_2", "dual", 8, 2, None),
        ("dual_channel_7_3", "dual", 7, 3, None),
    ]
    rows: List[Dict[str, Any]] = []
    for name, mode, na, nd, pen in policies:
        id_l = rel_l = g_d1 = slot_d1 = d10 = 0
        ndcg_sum = 0.0
        for j, qi in enumerate(ho_idx):
            if mode == "dual":
                ranked = top10_act[j][:na] + top10_dor[j][:nd]
                first_dor = top10_dor[j][0] if nd > 0 else None
            else:
                sc = S[qi].astype(np.float64, copy=True)
                assert pen is not None
                sc[dor_ids] -= pen
                ranked = _ordered_topk(sc, all_ids, 10)
                first_dor = next((x for x in ranked if is_dormant[x]), None)
            m = _score_displayed_list(ranked, int(best_act_id[qi]), bool(ho_base_ok[j]), rel_all[qi], rel_dor[qi], first_dor)
            id_l += int(m["active_id_loss"])
            rel_l += int(m["active_rel_loss"])
            g_d1 += int(m["global_dormant_hit1"])
            slot_d1 += int(m["first_dormant_slot_hit"])
            d10 += int(m["dormant_hit10"])
            ndcg_sum += float(m["ndcg10"])
        rows.append({
            "policy": name,
            "total_displayed_k": 10,
            "active_id_losses": id_l,
            "active_id_ub95": round(_upper_95_binomial(id_l, n_act), 4),
            "active_rel_losses": rel_l,
            "global_dormant_hit_at_1": g_d1,
            "first_dormant_slot_hit": slot_d1,
            "dormant_hit_at_10": d10,
            "overall_ndcg_at_10": round(ndcg_sum / max(1, n_any), 4),
        })

    payload = {
        "round": "174_part2",
        "commit": _git_head(),
        "review_commit": "74c6170",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round174_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_act_eval": n_act,
        "n_dor_eval": n_dor,
        "n_any_eval": n_any,
        "forced_first_position_swap_detected": bool(swap_detected),
        "policies": rows,
        "all_ok": bool(swap_detected),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R174p2 eq-rank (k=10) swap_detected={swap_detected}:")
    for r in rows:
        print(
            f"  {r['policy']:24s} id_loss={r['active_id_losses']:2d}/{n_act} rel_loss={r['active_rel_losses']:2d}/{n_act} "
            f"g_dor@1={r['global_dormant_hit_at_1']:3d}/{n_dor} slot_d1={r['first_dormant_slot_hit']:3d}/{n_dor} "
            f"dor@10={r['dormant_hit_at_10']:3d}/{n_dor} ndcg@10={r['overall_ndcg_at_10']:.4f}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
