#!/usr/bin/env python3
"""
research_round182_phase2.py — Round 182 Phase 2 Mathematical Retrieval Research
(#6–#10, review commit 7a106e7):
  - #6 Live score-merged retrieval through `AuthBoundCompactCacheV182`.
  - #7 Unconstrained global top-10 retrieval vs every reserved-channel policy.
  - #8 Allocation x presentation interaction replication (5 arms, paired CIs).
  - #9 Statistical retention frontier (1%, 3%, 5% Clopper-Pearson ub95 bounds).
  - #10 Protected active-memory allocation:
        S(q) = A_protected(q) U Top_{10-p}[(A U D) \\ A_protected(q)]
        for p in {0, 1, 2, 3, 5, 7, 10} on NFCorpus and SciFact.

Writes runs_v3/research_round182_phase2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from research_round181_part6 import _clopper_pearson_upper_95, _dcg, _find_minilm_snapshot, _load_beir
from round182_worker import (
    AuthBoundCompactCacheV182,
    publish_membership_snapshot_v179,
    unified_staged_worker_v182,
    update_eligibility_atomic_v166,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 18208) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(diffs[idx]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def test_6_live_score_merged() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = 4
        rng = np.random.default_rng(18206)
        z0 = np.eye(d, dtype=np.float64)[0]
        qv = rng.normal(size=d).astype(np.float32)
        qv /= np.linalg.norm(qv)

        a, ids, X, Y, *_ = _setup_store(root, "sm", "sm-store", origin=0.0, n_facts=20)
        unified_staged_worker_v182(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, X, Y, ids)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "sm-store", "S", 1, set(range(0, 10)), set(range(10, 20)))

        cache = AuthBoundCompactCacheV182(max_entries=4)
        _, _, comb_af, g1, ar1, mv1, r1, err1 = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="sm-store",
            expected_membership_ver=1, expected_gen=1, score_merged=False,
        )
        _, _, comb_sm, g2, ar2, mv2, r2, err2 = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="sm-store",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        z_ck = np.load(a[3])
        X_ck = z_ck["X_mig"] if "X_mig" in z_ck else z_ck["X"]
        sm_scores = (X_ck[comb_sm].astype(np.float32) @ qv).tolist()
        non_increasing = all(sm_scores[i] >= sm_scores[i + 1] - 1e-7 for i in range(len(sm_scores) - 1))
        same_set = (set(comb_af.tolist()) == set(comb_sm.tolist()))
        ok = (err1 is None and err2 is None and same_set and non_increasing and g1 == g2 and ar1 == ar2 and mv1 == mv2)
        return {
            "active_first_comb": comb_af.tolist(),
            "score_merged_comb": comb_sm.tolist(),
            "same_authorized_set": same_set,
            "score_merged_monotone_non_increasing": non_increasing,
            "ok": bool(ok),
        }


def _eval_suite(name: str, model: Any, seed: int) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    rng = np.random.default_rng(seed)

    perm = rng.permutation(len(doc_ids))
    n_act = int(0.65 * len(doc_ids))
    act_mask = np.zeros(len(doc_ids), dtype=bool)
    act_mask[perm[:n_act]] = True
    dor_mask = ~act_mask
    act_arr = np.flatnonzero(act_mask)
    dor_arr = np.flatnonzero(dor_mask)

    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    scores_all = Q[valid_qi] @ D.T
    qi_to_row = {qi: r for r, qi in enumerate(valid_qi)}
    act_el = [qi for qi in valid_qi if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]
    dor_el = [qi for qi in valid_qi if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

    def metrics_for_rankings(rankings: Dict[int, List[int]], base_hit_set: set[int] | None = None) -> Dict[str, Any]:
        act_hits: set[int] = set()
        dor_hits = 0
        ndcgs: List[float] = []
        for qi in valid_qi:
            qid = q_ids[qi]
            rel_map = qrels[qid]
            chosen = rankings[qi]
            c_ids = {doc_ids[idx] for idx in chosen}
            if qi in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rel_map):
                act_hits.add(qi)
            if qi in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rel_map):
                dor_hits += 1
            rels = [int(rel_map.get(doc_ids[idx], 0)) for idx in chosen]
            idcg = _dcg(sorted(rel_map.values(), reverse=True)[:10])
            ndcgs.append((_dcg(rels) / idcg) if idcg > 0 else 0.0)
        lost = len(base_hit_set - act_hits) if base_hit_set is not None else 0
        n_base = len(base_hit_set) if base_hit_set is not None else len(act_hits)
        ub95 = _clopper_pearson_upper_95(lost, n_base)
        return {
            "active_hits": len(act_hits),
            "active_hits_lost": lost,
            "active_hit_loss_ub95": round(ub95, 6),
            "dormant_hits": dor_hits,
            "dormant_hit_rate": round(dor_hits / max(1, len(dor_el)), 6),
            "nDCG_10": round(float(np.mean(ndcgs)), 6),
            "frontier": {
                "le_1pct": bool(ub95 <= 0.01),
                "le_3pct": bool(ub95 <= 0.03),
                "le_5pct": bool(ub95 <= 0.05),
            },
            "_ndcgs": np.asarray(ndcgs, dtype=np.float64),
            "_act_hits": act_hits,
        }

    # Precompute top-10 global, active, dormant
    top_act: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    top_dor: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    top_global: Dict[int, List[int]] = {}
    for qi in valid_qi:
        row = scores_all[qi_to_row[qi]]
        ig = np.argpartition(-row, 10)[:10]
        ig = ig[np.argsort(-row[ig], kind="stable")]
        top_global[qi] = ig.tolist()

        sa = row[act_arr]
        ia = np.argpartition(-sa, 10)[:10]
        ia = ia[np.argsort(-sa[ia], kind="stable")]
        top_act[qi] = (act_arr[ia], sa[ia])

        sd = row[dor_arr]
        id_ = np.argpartition(-sd, 10)[:10]
        id_ = id_[np.argsort(-sd[id_], kind="stable")]
        top_dor[qi] = (dor_arr[id_], sd[id_])

    # Baseline 10+0 active-only
    r_10_0 = {qi: top_act[qi][0][:10].tolist() for qi in valid_qi}
    m_10_0 = metrics_for_rankings(r_10_0, None)
    base_hits = m_10_0["_act_hits"]

    # #7: Global top-10 vs reserved-channel score-merged
    m_global = metrics_for_rankings(top_global, base_hits)
    reserved_rows: List[Dict[str, Any]] = []
    ndcg_arrays: Dict[str, np.ndarray] = {"global_top10": m_global["_ndcgs"], "10+0": m_10_0["_ndcgs"]}
    for ka, kd in ((10, 0), (9, 1), (8, 2), (7, 3), (6, 4), (5, 5)):
        rk: Dict[int, List[int]] = {}
        for qi in valid_qi:
            ai, asc = top_act[qi]
            di, dsc = top_dor[qi]
            cands = [(float(asc[j]), int(ai[j])) for j in range(ka)] + [(float(dsc[j]), int(di[j])) for j in range(kd)]
            cands.sort(key=lambda t: (-t[0], t[1]))
            rk[qi] = [d for _, d in cands[:10]]
        m = metrics_for_rankings(rk, base_hits)
        ndcg_arrays[f"{ka}+{kd}"] = m["_ndcgs"]
        reserved_rows.append({"policy": f"{ka}+{kd}", **{k: v for k, v in m.items() if not k.startswith("_")}})

    # #10: Protected active-memory allocation S(q) = A_prot(p) U Top_{10-p}[(A U D) \ A_prot(p)]
    prot_rows: List[Dict[str, Any]] = []
    for p in (0, 1, 2, 3, 5, 7, 10):
        rk_p: Dict[int, List[int]] = {}
        for qi in valid_qi:
            ai, asc = top_act[qi]
            row = scores_all[qi_to_row[qi]]
            a_prot = ai[:p].tolist()
            a_prot_set = set(a_prot)
            if p < 10:
                # Top_{10-p} from full (A U D) \ A_prot
                ig = np.argpartition(-row, 10 + p)[:10 + p]
                ig = ig[np.argsort(-row[ig], kind="stable")]
                rem = [int(x) for x in ig if int(x) not in a_prot_set][:10 - p]
            else:
                rem = []
            rk_p[qi] = a_prot + rem
        m = metrics_for_rankings(rk_p, base_hits)
        prot_rows.append({"p_protected_active": p, **{k: v for k, v in m.items() if not k.startswith("_")}})

    # #8: Paired bootstrap CI: 7+3 vs global_top10 and 8+2 vs global_top10
    d_73_vs_g = ndcg_arrays["7+3"] - ndcg_arrays["global_top10"]
    d_82_vs_g = ndcg_arrays["8+2"] - ndcg_arrays["global_top10"]
    ci_73_g = _bootstrap_ci(d_73_vs_g)
    ci_82_g = _bootstrap_ci(d_82_vs_g)

    return {
        "dataset": name,
        "n_queries": len(valid_qi),
        "n_act_eligible": len(act_el),
        "n_dor_eligible": len(dor_el),
        "global_top10": {k: v for k, v in m_global.items() if not k.startswith("_")},
        "reserved_score_merged": reserved_rows,
        "protected_active_allocation": prot_rows,
        "paired_vs_global_top10": {
            "7+3_minus_global": {"mean": round(float(np.mean(d_73_vs_g)), 6), "ci95": [round(ci_73_g[0], 6), round(ci_73_g[1], 6)]},
            "8+2_minus_global": {"mean": round(float(np.mean(d_82_vs_g)), 6), "ci95": [round(ci_82_g[0], 6), round(ci_82_g[1], 6)]},
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = test_6_live_score_merged()

    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    nf = _eval_suite("nfcorpus", model, seed=182071)
    sf = _eval_suite("scifact", model, seed=182072)

    all_ok = bool(r6["ok"])
    payload = {
        "round": "182_phase2",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round182_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_live_score_merged": r6,
        "datasets": {"nfcorpus": nf, "scifact": sf},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182 #6 live_score_merged ok={r6['ok']}")
    for name, d in (("nfcorpus", nf), ("scifact", sf)):
        g = d["global_top10"]
        print(f"R182 #7/#9/#10 {name}: global_top10 nDCG={g['nDCG_10']:.4f} dor={g['dormant_hit_rate']:.4f} lost={g['active_hits_lost']} ub95={g['active_hit_loss_ub95']:.4f}")
        print(f"  7+3 - global = {d['paired_vs_global_top10']['7+3_minus_global']}")
        print(f"  protected p=3: {d['protected_active_allocation'][3]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
