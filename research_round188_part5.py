#!/usr/bin/env python3
"""
research_round188_part5.py — Closes Round 188 #8 and #12:
  - #8 Imperfect duplicate geometry with EXACTLY MATCHED marginal exceedance
       probability `p = Pr(Z_i > z_crit)` across all `eta in {0.0, 0.5, 0.7,
       0.85, 0.95, 1.0}` (`Z_i = sqrt(eta)*c + sqrt(1-eta)*eps_i`, each margin
       strictly N(0, 1)!), isolating pure correlation from marginal shift!
  - #12 Fresh untouched 5th-corpus 2x2 allocation x presentation interaction
        on BEIR `arguana` (`1,406` test queries, `5` seeds, frozen thresholds
        `t_lo=-0.10, t_hi=+0.02`).

Writes runs_v3/research_round188_part5/results.json and MANIFEST.sha256.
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
import torch
from scipy.stats import binom as binom_dist  # type: ignore
from scipy.stats import norm as norm_dist  # type: ignore

from research_round181_part6 import _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_part5"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_8_matched_marginal_imperfect() -> Dict[str, Any]:
    """
    Every copy j in triplet i has EXACTLY marginal N(0, 1):
      Z_{i,j} = sqrt(eta) * C_i + sqrt(1 - eta) * eps_{i,j}
    so `Pr(Z_{i,j} > z_crit) = p` is IDENTICAL for all eta in [0, 1]!
    """
    rng = np.random.default_rng(18808)
    n_groups = 10_000
    g = 3
    k = 3
    p_marg = 1.0 / (n_groups * g)  # lambda = N * p = 1.0 (low pressure: exact triplets HURT!)
    z_crit = float(norm_dist.isf(p_marg))
    trials = 1_500

    # Exact endpoints:
    surv_indep = float(binom_dist.cdf(k - 1, n_groups * g, p_marg))
    surv_exact_trip = float(binom_dist.cdf(0, n_groups, p_marg))

    rows = []
    for eta in (0.0, 0.50, 0.70, 0.85, 0.95, 1.00):
        a = math.sqrt(eta)
        b = math.sqrt(1.0 - eta)
        hits = 0
        marg_exceed = 0
        tot_draws = 0
        for _ in range(trials):
            c = rng.standard_normal((n_groups, 1))
            eps = rng.standard_normal((n_groups, g))
            z = a * c + b * eps
            exc = (z > z_crit)
            if int(np.sum(exc)) < k:
                hits += 1
            marg_exceed += int(np.sum(exc))
            tot_draws += n_groups * g
        rows.append({
            "eta_corr": eta,
            "survival_k3": round(hits / trials, 4),
            "empirical_marginal_p": f"{marg_exceed / tot_draws:.2e}",
            "expected_marginal_p": f"{p_marg:.2e}",
        })
    return {
        "n_groups": n_groups,
        "g": g,
        "k": k,
        "lambda": 1.0,
        "trials": trials,
        "exact_indep_survival": round(surv_indep, 4),
        "exact_triplet_survival": round(surv_exact_trip, 4),
        "rows": rows,
        "ok": bool(rows[-1]["survival_k3"] < rows[0]["survival_k3"]),
    }


@torch.no_grad()
def run_12_arguana_2x2() -> Dict[str, Any]:
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("arguana")
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid_qi], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    t_lo, t_hi = -0.10, 0.02
    seeds = list(range(188500, 188505))
    ba_list, dc_list, de_list = [], [], []
    per_seed = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:int(0.65 * len(doc_ids))]] = True
        act_arr = np.flatnonzero(act_mask)
        dor_arr = np.flatnonzero(~act_mask)

        kds_adapt = []
        top_act = []
        top_dor = []
        for r in range(len(valid_qi)):
            row = scores_all[r]
            sa = row[act_arr]
            sd = row[dor_arr]
            ia = np.argpartition(-sa, 10)[:10]
            ia = ia[np.argsort(-sa[ia], kind="stable")]
            id_ = np.argpartition(-sd, 10)[:10]
            id_ = id_[np.argsort(-sd[id_], kind="stable")]
            top_act.append((act_arr[ia], sa[ia]))
            top_dor.append((dor_arr[id_], sd[id_]))
            m = float(sd[id_[0]]) - float(sa[ia[0]])
            kds_adapt.append(1 if m < t_lo else (5 if m > t_hi else 3))
        kds_rand = rng.permutation(kds_adapt).tolist()

        def eval_arm(kds: List[int], merge: bool) -> float:
            vals = np.empty(len(valid_qi), dtype=np.float64)
            for r, qi in enumerate(valid_qi):
                rm = qrels[q_ids[qi]]
                kd = kds[r]
                ka = 10 - kd
                ai, asc = top_act[r]
                di, dsc = top_dor[r]
                if merge:
                    cands = [(float(asc[j]), int(ai[j])) for j in range(ka)] + [(float(dsc[j]), int(di[j])) for j in range(kd)]
                    cands.sort(key=lambda t: (-t[0], t[1]))
                    chosen = [d for _, d in cands[:10]]
                else:
                    chosen = [int(ai[j]) for j in range(ka)] + [int(di[j]) for j in range(kd)]
                rels = [int(rm.get(doc_ids[idx], 0)) for idx in chosen]
                idcg = _dcg(sorted(rm.values(), reverse=True)[:10])
                vals[r] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
            return float(np.mean(vals))

        k73 = [3] * len(valid_qi)
        a = eval_arm(k73, False)
        b = eval_arm(kds_adapt, False)
        c = eval_arm(k73, True)
        d = eval_arm(kds_adapt, True)
        e = eval_arm(kds_rand, True)
        ba_list.append(b - a)
        dc_list.append(d - c)
        de_list.append(d - e)
        per_seed.append({"seed": seed, "B_minus_A": round(b - a, 6), "D_minus_C": round(d - c, 6), "D_minus_E": round(d - e, 6)})

    return {
        "dataset": "arguana",
        "n_queries": len(valid_qi),
        "n_seeds": len(seeds),
        "mean_B_minus_A": round(float(np.mean(ba_list)), 6),
        "B_gt_A_count": f"{sum(1 for x in ba_list if x > 0)}/{len(seeds)}",
        "mean_D_minus_C": round(float(np.mean(dc_list)), 6),
        "C_gt_D_count": f"{sum(1 for x in dc_list if x < 0)}/{len(seeds)}",
        "mean_D_minus_E": round(float(np.mean(de_list)), 6),
        "per_seed": per_seed,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r8 = run_8_matched_marginal_imperfect()
    r12 = run_12_arguana_2x2()

    payload = {
        "round": "188_part5_gates_8_12",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_matched_marginal_imperfect": r8,
        "item12_arguana_2x2": r12,
        "all_ok": bool(r8["ok"]),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R188 #8 matched-marginal imperfect (indep={r8['exact_indep_survival']:.4f}, trip={r8['exact_triplet_survival']:.4f}):")
    for r in r8["rows"]:
        print(f"  eta={r['eta_corr']:.2f}: surv={r['survival_k3']:.4f} (marg_p={r['empirical_marginal_p']})")
    print(f"R188 #12 ArguAna 2x2: B-A={r12['mean_B_minus_A']:+.6f} ({r12['B_gt_A_count']}) | D-C={r12['mean_D_minus_C']:+.6f} (C>D:{r12['C_gt_D_count']}) | D-E={r12['mean_D_minus_E']:+.6f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={r8['ok']}")
    return 0 if r8["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
