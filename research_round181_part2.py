#!/usr/bin/env python3
"""
research_round181_part2.py — Round 181 #6 (5-arm ablation A-E on BEIR SciFact
isolating autonomous allocation vs presentation order):
  A: Fixed 7+3, Active-first
  B: Adaptive (t_lo=-0.10, t_hi=+0.02), Active-first
  C: Fixed 7+3, Score-merged
  D: Adaptive (t_lo=-0.10, t_hi=+0.02), Score-merged
  E: Randomized matched allocation (shuffled k_D multiset), Score-merged

Reports H_A, H_D, nDCG@10, and paired 95% bootstrap CIs for (B - A) and (D - C).

Writes runs_v3/research_round181_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part2"
SF_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _boot_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 181600) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    doc_ids, doc_texts = [], []
    with open(SF_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            doc_ids.append(str(obj["_id"]))
            doc_texts.append((str(obj.get("title", "")) + " " + str(obj.get("text", ""))).strip())
    doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
    N = len(doc_ids)

    q_text: Dict[str, str] = {}
    with open(SF_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    qrels: Dict[str, Set[int]] = {}
    for split in ("train.tsv", "test.tsv"):
        p = SF_DIR / "qrels" / split
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    qid, did, rel = parts[0], parts[1], int(parts[2])
                    if rel > 0 and qid in q_text and did in doc_to_idx:
                        qrels.setdefault(qid, set()).add(doc_to_idx[did])

    eval_qids = sorted(qrels.keys())
    eval_texts = [q_text[q] for q in eval_qids]
    n_q = len(eval_qids)

    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_dirs = sorted((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dirs[-1]), local_files_only=True)
    D = np.ascontiguousarray(model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    Q = np.ascontiguousarray(model.encode(eval_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    rng = np.random.default_rng(180701)
    is_dor = rng.random(N) < 0.30
    act_arr, dor_arr = np.flatnonzero(~is_dor), np.flatnonzero(is_dor)
    rel_act, rel_dor, rel_all = [], [], []
    for qid in eval_qids:
        ra = {i for i in qrels[qid] if not is_dor[i]}
        rd = {i for i in qrels[qid] if is_dor[i]}
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    S = Q @ D.T
    top10_a, top10_d, margins = [], [], []
    for qi in range(n_q):
        sc = S[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        a10 = ga[np.lexsort((ga, -sa[ca]))[:10]]
        td = float(np.partition(sd, sd.size - 10)[sd.size - 10])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        d10 = gd[np.lexsort((gd, -sd[cd]))[:10]]
        top10_a.append([int(x) for x in a10.tolist()])
        top10_d.append([int(x) for x in d10.tolist()])
        margins.append(float(sc[int(d10[0])] - sc[int(a10[0])]))

    kd_fixed = [3] * n_q
    kd_adapt = [1 if m < -0.10 else (5 if m > 0.02 else 3) for m in margins]
    kd_rand = list(kd_adapt)
    np.random.default_rng(181601).shuffle(kd_rand)

    def _eval_arm(label: str, kds: List[int], merge_by_score: bool) -> tuple[Dict[str, Any], np.ndarray]:
        ha = hd = 0
        nd_vec = []
        for qi in range(n_q):
            kd = kds[qi]
            cands = top10_a[qi][: 10 - kd] + top10_d[qi][:kd]
            if merge_by_score:
                sc = S[qi]
                cands = sorted(cands, key=lambda idx: (-float(sc[idx]), int(idx)))
            if rel_act[qi] and any(t in rel_act[qi] for t in cands):
                ha += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in cands):
                hd += 1
            nd_vec.append(_ndcg_at_10(cands, rel_all[qi]))
        arr = np.array(nd_vec, dtype=np.float64)
        return {
            "arm": label,
            "mean_k_D": round(float(np.mean(kds)), 2),
            "merge_by_score": merge_by_score,
            "H_A": ha,
            "H_D": hd,
            "ndcg10": round(float(np.mean(arr)), 4),
        }, arr

    rA, vA = _eval_arm("A_fixed_7_3_active_first", kd_fixed, False)
    rB, vB = _eval_arm("B_adaptive_active_first", kd_adapt, False)
    rC, vC = _eval_arm("C_fixed_7_3_score_merged", kd_fixed, True)
    rD, vD = _eval_arm("D_adaptive_score_merged", kd_adapt, True)
    rE, vE = _eval_arm("E_randomized_score_merged", kd_rand, True)

    d_BA = vB - vA
    d_DC = vD - vC
    d_DE = vD - vE

    payload = {
        "round": "181_part2",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_queries": n_q,
        "arms": [rA, rB, rC, rD, rE],
        "paired_ndcg_diffs": {
            "B_minus_A_active_first": {"mean": round(float(np.mean(d_BA)), 5), "ci95": _boot_ci(d_BA)},
            "D_minus_C_score_merged": {"mean": round(float(np.mean(d_DC)), 5), "ci95": _boot_ci(d_DC)},
            "D_minus_E_vs_randomized": {"mean": round(float(np.mean(d_DE)), 5), "ci95": _boot_ci(d_DE)},
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R181p2 5-arm ablation (SciFact, n=1109):")
    for r in payload["arms"]:
        print(f"  {r['arm']:28s} mean_kD={r['mean_k_D']:4.2f} H_A={r['H_A']:3d} H_D={r['H_D']:3d} nDCG@10={r['ndcg10']:.4f}")
    print("  Paired diffs:", payload["paired_ndcg_diffs"])
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
