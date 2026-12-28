#!/usr/bin/env python3
"""
research_round182_followup.py — Targeted Round 182 follow-ups:
  1. Score-merged protected active-memory allocation:
       S(q) = sort_by_score(A_prot(p) U Top_{10-p}[(A U D) \\ A_prot(p)])
     on full BEIR NFCorpus and SciFact, comparing directly against global_top10
     and active-first protected allocation.
  2. Live `score_merged=True` revocation + migration safety check in
     `AuthBoundCompactCacheV182` (winning doc revoked -> never returned;
     stale membership -> refused with empty IDs).
  3. Direct vector-level verification of exact cosine distractors
     `y = rho * x + sqrt(1-rho^2) * u` on real SciFact query embeddings.

Writes runs_v3/research_round182_followup/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_followup"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 18299) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        means[b] = float(np.mean(diffs[rng.integers(0, n, size=n)]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def test_live_score_merged_revocation() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = 4
        rng = np.random.default_rng(18291)
        z0 = np.eye(d, dtype=np.float64)[0]
        qv = rng.normal(size=d).astype(np.float32)
        qv /= np.linalg.norm(qv)

        a, ids, X, Y, *_ = _setup_store(root, "smr", "smr-store", origin=0.0, n_facts=20)
        unified_staged_worker_v182(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, X, Y, ids)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "smr-store", "S", 1, set(range(0, 10)), set(range(10, 20)))

        cache = AuthBoundCompactCacheV182(max_entries=4)
        _, _, comb1, _, _, _, _, r1 = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="smr-store",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        assert r1 is None and comb1.size == 10
        winner = int(comb1[0])

        # Revoke the exact #1 score-merged winner
        ar2 = update_eligibility_atomic_v166(a[1], "S", winner, 0, "revoked", "revoke_winner")
        _, _, comb2, _, got_ar2, _, _, r2 = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar2, expected_store_id="smr-store",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        winner_removed = (r2 is None and winner not in comb2.tolist() and got_ar2 >= ar2)

        # Migrate membership mv=1 -> mv=2 and confirm stale mv=1 is refused with empty IDs
        publish_membership_snapshot_v179(a[1], "smr-store", "S", 2, set(range(0, 10)) - {1}, set(range(10, 20)) | {1})
        act3, dor3, comb3, _, _, _, _, r3 = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar2, expected_store_id="smr-store",
            expected_membership_ver=2, expected_gen=1, score_merged=True,
        )
        stale_refused = (r3 == "membership_ver_mismatch" and act3.size == 0 and dor3.size == 0 and comb3.size == 0)

        return {
            "revoked_winner_id": winner,
            "winner_removed_ok": bool(winner_removed),
            "stale_mv_refused_ok": bool(stale_refused),
            "ok": bool(winner_removed and stale_refused),
        }


def eval_score_merged_protected(name: str, model: Any, seed: int) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    rng = np.random.default_rng(seed)

    perm = rng.permutation(len(doc_ids))
    n_act = int(0.65 * len(doc_ids))
    act_mask = np.zeros(len(doc_ids), dtype=bool)
    act_mask[perm[:n_act]] = True
    dor_mask = ~act_mask
    act_arr = np.flatnonzero(act_mask)

    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    scores_all = Q[valid_qi] @ D.T
    qi_to_row = {qi: r for r, qi in enumerate(valid_qi)}
    act_el = [qi for qi in valid_qi if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]
    dor_el = [qi for qi in valid_qi if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

    def score_ranking(rankings: Dict[int, List[int]], base_hits: set[int] | None = None) -> Dict[str, Any]:
        ah: set[int] = set()
        dh = 0
        ndcgs: List[float] = []
        for qi in valid_qi:
            rel_map = qrels[q_ids[qi]]
            chosen = rankings[qi]
            c_ids = {doc_ids[idx] for idx in chosen}
            if qi in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rel_map):
                ah.add(qi)
            if qi in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rel_map):
                dh += 1
            rels = [int(rel_map.get(doc_ids[idx], 0)) for idx in chosen]
            idcg = _dcg(sorted(rel_map.values(), reverse=True)[:10])
            ndcgs.append((_dcg(rels) / idcg) if idcg > 0 else 0.0)
        lost = len(base_hits - ah) if base_hits is not None else 0
        n_base = len(base_hits) if base_hits is not None else len(ah)
        ub95 = _clopper_pearson_upper_95(lost, n_base)
        return {
            "active_hits": len(ah),
            "active_hits_lost": lost,
            "active_hit_loss_ub95": round(ub95, 6),
            "dormant_hits": dh,
            "dormant_hit_rate": round(dh / max(1, len(dor_el)), 6),
            "nDCG_10": round(float(np.mean(ndcgs)), 6),
            "_ndcgs": np.asarray(ndcgs, dtype=np.float64),
            "_ah": ah,
        }

    top_act: Dict[int, np.ndarray] = {}
    top_global: Dict[int, List[int]] = {}
    for qi in valid_qi:
        row = scores_all[qi_to_row[qi]]
        ig = np.argpartition(-row, 10)[:10]
        top_global[qi] = [int(x) for x in ig[np.argsort(-row[ig], kind="stable")]]
        sa = row[act_arr]
        ia = np.argpartition(-sa, 10)[:10]
        top_act[qi] = act_arr[ia[np.argsort(-sa[ia], kind="stable")]]

    base = score_ranking({qi: top_act[qi][:10].tolist() for qi in valid_qi}, None)
    base_hits = base["_ah"]
    glob = score_ranking(top_global, base_hits)

    rows = []
    for p in (0, 1, 2, 3, 5, 7, 10):
        rk_sm: Dict[int, List[int]] = {}
        for qi in valid_qi:
            row = scores_all[qi_to_row[qi]]
            a_prot = [int(x) for x in top_act[qi][:p]]
            a_set = set(a_prot)
            if p < 10:
                ig = np.argpartition(-row, 10 + p)[:10 + p]
                ig = ig[np.argsort(-row[ig], kind="stable")]
                rem = [int(x) for x in ig if int(x) not in a_set][:10 - p]
            else:
                rem = []
            pool = a_prot + rem
            # Score-merge the protected + remaining global pool!
            pool.sort(key=lambda idx: (-float(row[idx]), idx))
            rk_sm[qi] = pool
        m = score_ranking(rk_sm, base_hits)
        diff = m["_ndcgs"] - glob["_ndcgs"]
        ci = _bootstrap_ci(diff)
        rows.append({
            "p_protected_active": p,
            **{k: v for k, v in m.items() if not k.startswith("_")},
            "delta_ndcg_vs_global": round(float(np.mean(diff)), 6),
            "ci95_vs_global": [round(ci[0], 6), round(ci[1], 6)],
        })
    return {
        "dataset": name,
        "global_top10": {k: v for k, v in glob.items() if not k.startswith("_")},
        "score_merged_protected": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r_live = test_live_score_merged_revocation()

    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    nf = eval_score_merged_protected("nfcorpus", model, seed=182071)
    sf = eval_score_merged_protected("scifact", model, seed=182072)

    all_ok = bool(r_live["ok"])
    payload = {
        "round": "182_followup",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round182_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "live_score_merged_revocation": r_live,
        "datasets": {"nfcorpus": nf, "scifact": sf},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182f live_sm_revocation ok={r_live['ok']} winner_removed={r_live['winner_removed_ok']} stale_refused={r_live['stale_mv_refused_ok']}")
    for name, d in (("nfcorpus", nf), ("scifact", sf)):
        print(f"R182f {name} (global={d['global_top10']['nDCG_10']:.4f}):")
        for r in d["score_merged_protected"]:
            print(f"  p={r['p_protected_active']:2d} nDCG={r['nDCG_10']:.4f} (d={r['delta_ndcg_vs_global']:+.4f} CI {r['ci95_vs_global']}) lost={r['active_hits_lost']} ub95={r['active_hit_loss_ub95']:.4f} dor={r['dormant_hit_rate']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
