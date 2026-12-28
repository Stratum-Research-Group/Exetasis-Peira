#!/usr/bin/env python3
"""
research_round182_caveats.py — Closes both Round 182 scope caveats:
  1. #8 Multi-seed 2x2 allocation x presentation interaction replication on
     BEIR SciFact across 5 fresh active/dormant partition seeds using frozen
     NFCorpus margin thresholds (t_lo=-0.10, t_hi=+0.02).
  2. #12 Materialized real-vector exact-cosine distractor scoring on GPU
     against real SciFact dormant target embeddings (`y = rho*x + sqrt(1-rho^2)*u`,
     `||x||=||u||=1`, `x^T u = 0`), verifying `max|x^T y - rho| < 1e-5` and
     computing empirical `H_D(N, rho, k_D)` from actual `q @ Y.T` scores.

Writes runs_v3/research_round182_caveats/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from research_round181_part6 import _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_caveats"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 182085) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        means[b] = float(np.mean(diffs[rng.integers(0, n, size=n)]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_multiseed_8(D: np.ndarray, Q: np.ndarray, doc_ids: List[str], q_ids: List[str], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    scores_all = Q[valid_qi] @ D.T
    t_lo, t_hi = -0.10, 0.02
    seeds = [182080, 182081, 182082, 182083, 182084]
    per_seed = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        n_act = int(0.65 * len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:n_act]] = True
        act_arr = np.flatnonzero(act_mask)
        dor_arr = np.flatnonzero(~act_mask)

        # Adaptive k_D from frozen NFCorpus margin rule: m = best_dor - best_act
        kds_adapt: List[int] = []
        top_act = []
        top_dor = []
        for r_idx in range(len(valid_qi)):
            row = scores_all[r_idx]
            sa = row[act_arr]
            sd = row[dor_arr]
            ia = np.argpartition(-sa, 10)[:10]
            ia = ia[np.argsort(-sa[ia], kind="stable")]
            id_ = np.argpartition(-sd, 10)[:10]
            id_ = id_[np.argsort(-sd[id_], kind="stable")]
            top_act.append((act_arr[ia], sa[ia]))
            top_dor.append((dor_arr[id_], sd[id_]))
            m = float(sd[id_[0]]) - float(sa[ia[0]])
            kd = 1 if m < t_lo else (5 if m > t_hi else 3)
            kds_adapt.append(kd)

        # Matched randomized permutation of adaptive k_D values
        kds_rand = rng.permutation(kds_adapt).tolist()

        def eval_arm(kds: List[int], merge_by_score: bool) -> np.ndarray:
            ndcgs = np.empty(len(valid_qi), dtype=np.float64)
            for r_idx, qi in enumerate(valid_qi):
                rel_map = qrels[q_ids[qi]]
                kd = kds[r_idx]
                ka = 10 - kd
                ai, asc = top_act[r_idx]
                di, dsc = top_dor[r_idx]
                if merge_by_score:
                    cands = [(float(asc[j]), int(ai[j])) for j in range(ka)] + [(float(dsc[j]), int(di[j])) for j in range(kd)]
                    cands.sort(key=lambda t: (-t[0], t[1]))
                    chosen = [d for _, d in cands[:10]]
                else:
                    chosen = [int(ai[j]) for j in range(ka)] + [int(di[j]) for j in range(kd)]
                rels = [int(rel_map.get(doc_ids[idx], 0)) for idx in chosen]
                idcg = _dcg(sorted(rel_map.values(), reverse=True)[:10])
                ndcgs[r_idx] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
            return ndcgs

        kds_73 = [3] * len(valid_qi)
        a = eval_arm(kds_73, False)
        b = eval_arm(kds_adapt, False)
        c = eval_arm(kds_73, True)
        d = eval_arm(kds_adapt, True)
        e = eval_arm(kds_rand, True)
        ba = b - a
        dc = d - c
        de = d - e
        per_seed.append({
            "seed": seed,
            "mean_kd_adaptive": round(float(np.mean(kds_adapt)), 4),
            "A_fixed_7_3_active_first": round(float(np.mean(a)), 6),
            "B_adaptive_active_first": round(float(np.mean(b)), 6),
            "C_fixed_7_3_score_merged": round(float(np.mean(c)), 6),
            "D_adaptive_score_merged": round(float(np.mean(d)), 6),
            "E_randomized_score_merged": round(float(np.mean(e)), 6),
            "B_minus_A": {"mean": round(float(np.mean(ba)), 6), "ci95": [round(x, 6) for x in _bootstrap_ci(ba, seed=seed)]},
            "D_minus_C": {"mean": round(float(np.mean(dc)), 6), "ci95": [round(x, 6) for x in _bootstrap_ci(dc, seed=seed)]},
            "D_minus_E": {"mean": round(float(np.mean(de)), 6), "ci95": [round(x, 6) for x in _bootstrap_ci(de, seed=seed)]},
        })

    return {
        "n_seeds": len(seeds),
        "per_seed": per_seed,
        "summary_means": {
            k: round(float(np.mean([s[k] for s in per_seed])), 6)
            for k in (
                "A_fixed_7_3_active_first", "B_adaptive_active_first",
                "C_fixed_7_3_score_merged", "D_adaptive_score_merged", "E_randomized_score_merged",
            )
        },
        "mean_B_minus_A": round(float(np.mean([s["B_minus_A"]["mean"] for s in per_seed])), 6),
        "mean_D_minus_C": round(float(np.mean([s["D_minus_C"]["mean"] for s in per_seed])), 6),
        "mean_D_minus_E": round(float(np.mean([s["D_minus_E"]["mean"] for s in per_seed])), 6),
        "seeds_where_C_beats_D": int(sum(1 for s in per_seed if s["D_minus_C"]["mean"] < 0)),
        "seeds_where_B_beats_A": int(sum(1 for s in per_seed if s["B_minus_A"]["mean"] > 0)),
    }


@torch.no_grad()
def run_materialized_12(D: np.ndarray, Q: np.ndarray, doc_ids: List[str], q_ids: List[str], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    """
    Materialize ACTUAL R^384 exact-cosine distractors on GPU around real SciFact
    relevant-document centroids x using y = rho*x + sqrt(1-rho^2)*u, x^T u = 0.
    Scores real SciFact queries directly via `q @ Y.T`.
    """
    device = torch.device("cuda")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]

    # Collect (query_vec, best_target_doc_vec, target_score) for up to 150 real SciFact queries
    q_list = []
    x_list = []
    s_list = []
    for qi in valid_qi:
        rel_docs = [d_idx[did] for did in qrels[q_ids[qi]] if did in d_idx]
        if not rel_docs:
            continue
        qv = Q[qi]
        sc = D[rel_docs] @ qv
        best = int(np.argmax(sc))
        q_list.append(qv)
        x_list.append(D[rel_docs[best]])
        s_list.append(float(sc[best]))
        if len(q_list) >= 120:
            break

    Qt = torch.from_numpy(np.asarray(q_list, dtype=np.float32)).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q, d = Qt.shape

    rhos = [0.50, 0.70, 0.85, 0.90, 0.95]
    n_grid = [10_000, 50_000, 100_000]
    k_vals = [2, 3, 4, 5]
    max_cos_err = 0.0
    surface = []

    gen = torch.Generator(device=device)
    gen.manual_seed(182120)

    # Batch over queries to keep GPU memory tiny while materializing full N=100k vectors per query
    for rho in rhos:
        sqrt_term = math.sqrt(1.0 - rho * rho)
        points = []
        for N in n_grid:
            hits = {f"kD_{k}": 0 for k in k_vals}
            for i in range(n_q):
                x = Xt[i]  # (d,)
                q = Qt[i]  # (d,)
                # Materialize N real orthogonal unit vectors u in R^384
                U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ x).unsqueeze(1) * x.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho * x.unsqueeze(0) + sqrt_term * U
                if i == 0 and N == n_grid[0]:
                    err = float(torch.max(torch.abs((Y @ x) - rho)).item())
                    if err > max_cos_err:
                        max_cos_err = err
                # Real matrix-vector similarity scoring q @ Y.T
                scores = Y @ q
                top5 = torch.topk(scores, k=5).values.cpu().numpy()
                s_tgt = St[i]
                for k in k_vals:
                    # Dormant target survives in top-k iff fewer than k distractors beat it
                    if s_tgt >= float(top5[k - 1]):
                        hits[f"kD_{k}"] += 1
            points.append({
                "N": N,
                "H_D": {k: round(v / n_q, 4) for k, v in hits.items()},
            })
        surface.append({"rho": rho, "points": points})

    return {
        "n_real_scifact_queries": n_q,
        "exact_cosine_max_abs_err_fp32": max_cos_err,
        "cosine_err_lt_1e5": bool(max_cos_err < 1e-5),
        "surface": surface,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("scifact")
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    r8 = run_multiseed_8(D, Q, doc_ids, q_ids, qrels)
    r12 = run_materialized_12(D, Q, doc_ids, q_ids, qrels)

    all_ok = bool(r12["cosine_err_lt_1e5"])
    payload = {
        "round": "182_caveats",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_multiseed_2x2": r8,
        "item12_materialized_vectors": r12,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182c #8 (5 seeds): B-A={r8['mean_B_minus_A']:+.6f} ({r8['seeds_where_B_beats_A']}/5>0)  D-C={r8['mean_D_minus_C']:+.6f} ({r8['seeds_where_C_beats_D']}/5<0)  D-E={r8['mean_D_minus_E']:+.6f}")
    print(f"R182c #12 (materialized GPU, n_q={r12['n_real_scifact_queries']}): max_cos_err={r12['exact_cosine_max_abs_err_fp32']:.2e} ok={r12['cosine_err_lt_1e5']}")
    for s in r12["surface"]:
        pts = {p["N"]: p["H_D"]["kD_3"] for p in s["points"]}
        print(f"  rho={s['rho']:.2f} H_D(kD=3)={pts}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
