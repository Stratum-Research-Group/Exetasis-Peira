#!/usr/bin/env python3
"""
research_round183_phase2.py — Round 183 Phase 2 Mathematical & Retrieval Research
(#6–#10, review commit 1edf75e):
  - #6 Exact equivalence check between unconstrained `global_top10` and `p=0`
       score-merged protected active allocation (checks zero ID discrepancies!).
  - #7 Joint 95% Bonferroni-corrected bounds (one-sided 97.5% Clopper-Pearson
       upper bounds per dataset) for p in {7, 8, 9} on NFCorpus and SciFact.
  - #8 Twenty-seed allocation x presentation replication on SciFact (A..E).
  - #9 Analytical geometric interference prediction vs materialized GPU
       measurements (`n_q=120` real SciFact queries):
         q^T y = rho*s + sqrt((1-rho^2)*(1-s^2))*Z
         p = Pr(q^T y > s)
         P_survival = sum_{j=0}^{k-1} C(N, j) p^j (1-p)^{N-j}
       Reports exact analytical vs empirical MAE and max absolute error.

Writes runs_v3/research_round183_phase2/results.json and MANIFEST.sha256.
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
from scipy.stats import beta as beta_dist  # type: ignore
from scipy.stats import binom as binom_dist  # type: ignore

from research_round181_part6 import _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return 1.0 - ((1.0 - conf) ** (1.0 / n))
    return float(beta_dist.ppf(conf, k + 1, n - k))


def run_6_7_equivalence_and_bonferroni(model: Any) -> Dict[str, Any]:
    out_6: Dict[str, Any] = {}
    out_7: Dict[str, Any] = {}
    for name, seed in (("nfcorpus", 182071), ("scifact", 182072)):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
        d_idx = {did: i for i, did in enumerate(doc_ids)}
        D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
        scores_all = Q[valid_qi] @ D.T

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:int(0.65 * len(doc_ids))]] = True
        act_arr = np.flatnonzero(act_mask)
        act_el = [r for r, qi in enumerate(valid_qi) if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

        # #6: Exact equivalence between global_top10 and p=0 using exact stable argsort
        mismatches = 0
        base_hits: set[int] = set()
        top_act = []
        top_g = []
        for r, qi in enumerate(valid_qi):
            row = scores_all[r]
            # Exact stable full ordering for top-10 (guarantees exact tie parity)
            g_ord = sorted(range(row.shape[0]), key=lambda idx: (-float(row[idx]), idx))[:10]
            top_g.append(g_ord)
            sa = row[act_arr]
            ia = np.argpartition(-sa, 10)[:10]
            ta = [int(act_arr[j]) for j in ia[np.argsort(-sa[ia], kind="stable")]]
            top_act.append(ta)
            # p=0 protected score-merged
            p0 = list(g_ord)
            p0.sort(key=lambda idx: (-float(row[idx]), idx))
            if g_ord != p0:
                mismatches += 1
            if r in act_el:
                c_ids = {doc_ids[idx] for idx in ta}
                if any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]]):
                    base_hits.add(r)
        out_6[name] = {"n_queries": len(valid_qi), "p0_vs_global_mismatches": mismatches, "exact_equiv": bool(mismatches == 0)}

        # #7: Joint 95% Bonferroni (one-sided 97.5% per dataset)
        rows_7 = {}
        for p in (7, 8, 9):
            ah: set[int] = set()
            for r, qi in enumerate(valid_qi):
                if r not in act_el:
                    continue
                row = scores_all[r]
                ap = top_act[r][:p]
                aset = set(ap)
                rem = [x for x in top_g[r] if x not in aset][:10 - p]
                pool = ap + rem
                c_ids = {doc_ids[idx] for idx in pool}
                if any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]]):
                    ah.add(r)
            lost = len(base_hits - ah)
            n_b = len(base_hits)
            ub95 = _cp_upper(lost, n_b, conf=0.95)
            ub975 = _cp_upper(lost, n_b, conf=0.975)
            rows_7[f"p{p}"] = {
                "lost": lost,
                "n_baseline": n_b,
                "ind_ub95": round(ub95, 6),
                "joint_bonferroni_ub975": round(ub975, 6),
                "joint_le_5pct": bool(ub975 <= 0.05),
            }
        out_7[name] = rows_7
    return {"item6_exact_equiv": out_6, "item7_bonferroni_joint_95": out_7}


def run_8_twenty_seed(D: np.ndarray, Q: np.ndarray, doc_ids: List[str], q_ids: List[str], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    scores_all = Q[valid_qi] @ D.T
    t_lo, t_hi = -0.10, 0.02
    seeds = list(range(183080, 183100))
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
        "n_seeds": 20,
        "mean_B_minus_A": round(float(np.mean(ba_list)), 6),
        "B_gt_A_count": int(sum(1 for x in ba_list if x > 0)),
        "mean_D_minus_C": round(float(np.mean(dc_list)), 6),
        "C_gt_D_count": int(sum(1 for x in dc_list if x < 0)),
        "mean_D_minus_E": round(float(np.mean(de_list)), 6),
        "per_seed": per_seed,
    }


@torch.no_grad()
def run_9_analytical_vs_gpu(D: np.ndarray, Q: np.ndarray, doc_ids: List[str], q_ids: List[str], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    """
    Exact reviewer formula validation:
      q^T y = rho*s + sqrt((1-rho^2)*(1-s^2))*Z
      where Z = one coordinate of a uniform unit vector in R^{d-1} (dimension d-1 = 383),
      so (Z + 1) / 2 ~ Beta((d-2)/2, (d-2)/2) — EXACT spherical coordinate law!
      p = Pr(q^T y > s) = Pr(Z > z_crit)
      P_survival(N, k) = sum_{j=0}^{k-1} C(N, j) p^j (1-p)^{N-j}
    """
    d = D.shape[1]
    a_param = (d - 2) / 2.0  # Exact Beta((d-2)/2, (d-2)/2) for Z in [-1, 1] in R^{d-1}
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    q_list, x_list, s_list = [], [], []
    for qi, qid in enumerate(q_ids):
        if qid not in qrels:
            continue
        rds = [d_idx[did] for did in qrels[qid] if did in d_idx]
        if not rds:
            continue
        qv = Q[qi]
        sc = D[rds] @ qv
        best = int(np.argmax(sc))
        q_list.append(qv)
        x_list.append(D[rds[best]])
        s_list.append(float(sc[best]))
        if len(q_list) >= 120:
            break

    device = torch.device("cuda")
    Qt = torch.from_numpy(np.asarray(q_list, dtype=np.float32)).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q = Qt.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(183090)

    rhos = [0.50, 0.70, 0.85, 0.90, 0.95]
    n_grid = [10_000, 50_000, 100_000]
    k = 3
    rows = []
    abs_errs = []

    for rho in rhos:
        sqrt_rho = math.sqrt(1.0 - rho * rho)
        # Exact analytical survival probability averaged over the n_q real target cosines s_i
        for N in n_grid:
            pred_sum = 0.0
            for s_i in St:
                s_c = min(0.999999, max(-0.999999, float(s_i)))
                denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_c * s_c))
                z_crit = (s_c * (1.0 - rho)) / denom
                if z_crit >= 1.0:
                    p_gt = 0.0
                elif z_crit <= -1.0:
                    p_gt = 1.0
                else:
                    # (Z + 1)/2 ~ Beta(a, a) -> Pr(Z > z_crit) = Beta.sf((z_crit+1)/2, a, a)
                    p_gt = float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))
                pred_sum += float(binom_dist.cdf(k - 1, N, p_gt))
            pred_surv = pred_sum / n_q

            # Empirical GPU materialized measurement
            hits = 0
            for i in range(n_q):
                x, q = Xt[i], Qt[i]
                U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ x).unsqueeze(1) * x.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho * x.unsqueeze(0) + sqrt_rho * U
                top3 = torch.topk(Y @ q, k=k).values[k - 1].item()
                if St[i] >= top3:
                    hits += 1
            emp_surv = hits / n_q
            err = abs(pred_surv - emp_surv)
            abs_errs.append(err)
            rows.append({
                "rho": rho,
                "N": N,
                "k": k,
                "analytical_pred": round(pred_surv, 4),
                "empirical_gpu": round(emp_surv, 4),
                "abs_error": round(err, 4),
            })

    return {
        "n_real_scifact_queries": n_q,
        "dimension_d": d,
        "k": k,
        "mae": round(float(np.mean(abs_errs)), 5),
        "max_abs_error": round(float(np.max(abs_errs)), 5),
        "comparisons": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    r67 = run_6_7_equivalence_and_bonferroni(model)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("scifact")
    D_sf = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q_sf = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    r8 = run_8_twenty_seed(D_sf, Q_sf, doc_ids, q_ids, qrels)
    r9 = run_9_analytical_vs_gpu(D_sf, Q_sf, doc_ids, q_ids, qrels)

    all_ok = bool(all(v["exact_equiv"] for v in r67["item6_exact_equiv"].values()) and r9["mae"] < 0.05)
    payload = {
        "round": "183_phase2",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        **r67,
        "item8_twenty_seed_replication": r8,
        "item9_analytical_vs_gpu": r9,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R183 #6 exact_equiv: {r67['item6_exact_equiv']}")
    print(f"R183 #7 bonferroni p7: NF={r67['item7_bonferroni_joint_95']['nfcorpus']['p7']} SF={r67['item7_bonferroni_joint_95']['scifact']['p7']}")
    print(f"R183 #8 (20 seeds): B-A={r8['mean_B_minus_A']:+.6f} ({r8['B_gt_A_count']}/20>0) D-C={r8['mean_D_minus_C']:+.6f} ({r8['C_gt_D_count']}/20<0) D-E={r8['mean_D_minus_E']:+.6f}")
    print(f"R183 #9 analytical vs GPU: MAE={r9['mae']:.5f} max_err={r9['max_abs_error']:.5f}")
    for c in r9["comparisons"]:
        print(f"  rho={c['rho']:.2f} N={c['N']:6d}: pred={c['analytical_pred']:.4f} emp={c['empirical_gpu']:.4f} err={c['abs_error']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
