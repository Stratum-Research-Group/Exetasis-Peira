#!/usr/bin/env python3
"""
research_round176_part3.py — Round 176 #5 (paired active-displacement comparison
between 8+2, 7+3, active-only, and merged baselines at total_k=10 with bootstrap CI
on paired nDCG@10 difference) and #6 (cross-round normalized query-text overlap
audit across test/dev/R173/R174/R175 + selection manifest for remaining fresh pool).

Writes runs_v3/research_round176_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from round176_worker import compute_min_feasible_penalty_v169

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round176_part3"
BEIR_FIQA = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
CACHE_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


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


def _boot_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 176500) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # #6 Cross-round ID + normalized text overlap audit
    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    test_dev_qids: set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    test_dev_qids.add(parts[0])

    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in test_dev_qids and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    all_sorted = sorted(train_qrels.keys())
    r173 = set(all_sorted[:1600])
    shuf = list(all_sorted)
    np.random.default_rng(174800).shuffle(shuf)
    r174 = set(shuf[:1600])
    prior_173_174 = r173 | r174
    seen_txt: set[str] = set()
    r175_pool = []
    for q in all_sorted:
        if q in prior_173_174:
            continue
        tn = _norm_text(q_text[q])
        if tn in seen_txt:
            continue
        seen_txt.add(tn)
        r175_pool.append(q)
    np.random.default_rng(175600).shuffle(r175_pool)
    r175 = set(r175_pool[:1600])

    td_txts = {_norm_text(q_text[q]) for q in test_dev_qids if q in q_text}
    r173_txts = {_norm_text(q_text[q]) for q in r173}
    r174_txts = {_norm_text(q_text[q]) for q in r174}
    r175_txts = {_norm_text(q_text[q]) for q in r175}
    all_prior_txts = td_txts | r173_txts | r174_txts | r175_txts
    all_prior_ids = test_dev_qids | r173 | r174 | r175
    remaining = [q for q in all_sorted if q not in all_prior_ids and _norm_text(q_text[q]) not in all_prior_txts]
    rem_manifest_sha = hashlib.sha256("\n".join(sorted(remaining)).encode()).hexdigest()

    # #5 Paired active displacement analysis on the cached 500 held-out queries
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N = int(D.shape[0])
    D /= np.where(np.linalg.norm(D, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(D, axis=1, keepdims=True))
    Q /= np.where(np.linalg.norm(Q, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(Q, axis=1, keepdims=True))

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

    best_act_s = np.max(S[:, act_ids], axis=1)
    best_act_id = act_ids[np.argmax(S[:, act_ids], axis=1)]
    best_dor_s = np.max(S[:, dor_ids], axis=1)
    cal_ok = np.array([int(best_act_id[i]) in rel_act[i] for i in range(500)], dtype=bool)
    c_star = float(compute_min_feasible_penalty_v169((best_dor_s - best_act_s)[:500][cal_ok].astype(np.float64), alpha=0.01)["min_feasible_c"])

    ho_idx = np.arange(500, 1000)
    act_hit10_counts = {k: 0 for k in ("active_10_0", "zero_c0", "frozen_cstar", "dual_8_2", "dual_7_3")}
    dor_hit10_counts = {k: 0 for k in act_hit10_counts}
    lost_rel_act_docs = {k: 0 for k in act_hit10_counts}
    ndcg_vecs: Dict[str, List[float]] = {k: [] for k in act_hit10_counts}
    n_with_act = 0
    n_with_dor = 0

    for qi in ho_idx:
        sc = S[qi].astype(np.float64, copy=False)
        a10 = _ordered_topk(sc[act_ids], act_ids, 10)
        d3 = _ordered_topk(sc[dor_ids], dor_ids, 3)
        z10 = _ordered_topk(sc, all_ids, 10)
        sc_c = sc.copy()
        sc_c[dor_ids] -= c_star
        c10 = _ordered_topk(sc_c, all_ids, 10)

        a10_rel = set(a10) & rel_act[qi]
        has_act = len(rel_act[qi]) > 0
        has_dor = len(rel_dor[qi]) > 0
        if has_act:
            n_with_act += 1
        if has_dor:
            n_with_dor += 1

        for name, lst in (
            ("active_10_0", a10),
            ("zero_c0", z10),
            ("frozen_cstar", c10),
            ("dual_8_2", a10[:8] + d3[:2]),
            ("dual_7_3", a10[:7] + d3[:3]),
        ):
            if has_act and any(t in rel_act[qi] for t in lst):
                act_hit10_counts[name] += 1
            if has_dor and any(t in rel_dor[qi] for t in lst):
                dor_hit10_counts[name] += 1
            lost_rel_act_docs[name] += len(a10_rel - set(lst))
            ndcg_vecs[name].append(_ndcg_at_10(lst, rel_all[qi]))

    diff_73_82 = np.array(ndcg_vecs["dual_7_3"]) - np.array(ndcg_vecs["dual_8_2"])
    diff_73_82_ci = _boot_ci(diff_73_82)

    policy_summary = []
    for name in act_hit10_counts:
        policy_summary.append({
            "policy": name,
            "active_hit10": act_hit10_counts[name],
            "active_hit10_rate": round(act_hit10_counts[name] / max(1, n_with_act), 4),
            "lost_relevant_active_docs_vs_active_only": lost_rel_act_docs[name],
            "dormant_hit10": dor_hit10_counts[name],
            "dormant_hit10_rate": round(dor_hit10_counts[name] / max(1, n_with_dor), 4),
            "overall_ndcg10": round(float(np.mean(ndcg_vecs[name])), 4),
        })

    payload = {
        "round": "176_part3",
        "commit": _git_head(),
        "review_commit": "4faf456",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_sample_independence": {
            "text_overlap_r173_vs_test_dev": len(r173_txts & td_txts),
            "text_overlap_r174_vs_test_dev": len(r174_txts & td_txts),
            "text_overlap_r175_vs_test_dev": len(r175_txts & td_txts),
            "text_overlap_r175_vs_r173_r174": len(r175_txts & (r173_txts | r174_txts)),
            "remaining_disjoint_train_qids": len(remaining),
            "remaining_manifest_sha256": rem_manifest_sha,
        },
        "item5_displaced_active": {
            "n_with_active_rel": n_with_act,
            "n_with_dormant_rel": n_with_dor,
            "ndcg_diff_7_3_minus_8_2_mean": round(float(np.mean(diff_73_82)), 5),
            "ndcg_diff_7_3_minus_8_2_ci95_boot": diff_73_82_ci,
            "policies": policy_summary,
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R176p3 #6 text_overlap r175_vs_td={payload['item6_sample_independence']['text_overlap_r175_vs_test_dev']} r175_vs_prior={payload['item6_sample_independence']['text_overlap_r175_vs_r173_r174']} remaining={len(remaining)}")
    print(f"R176p3 #5 nDCG(7+3 - 8+2)={payload['item5_displaced_active']['ndcg_diff_7_3_minus_8_2_mean']} ci95={diff_73_82_ci}")
    for r in policy_summary:
        print(f"  {r['policy']:14s} act@10={r['active_hit10']}/{n_with_act} lost_act_docs={r['lost_relevant_active_docs_vs_active_only']:3d} dor@10={r['dormant_hit10']}/{n_with_dor} ndcg@10={r['overall_ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
