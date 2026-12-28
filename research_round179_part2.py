#!/usr/bin/env python3
"""
research_round179_part2.py — Round 179 #6 (complete dormant-slot allocation curve
k_D in {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10} subject to k_A + k_D = 10 on the fixed
100,000-doc FiQA+TREC-COVID corpus, computing exact H_A(k_D), H_D(k_D), nDCG@10,
and optimal k_D*(V_D/V_A) frontier!).

Writes runs_v3/research_round179_part2/results.json and MANIFEST.sha256.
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

from research_round150_part5 import _load_real_100k_and_1000q

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round179_part2"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][500:1000], dtype=np.float32)
    qrels_ho = qrels_list[500:1000]
    D /= np.where(np.linalg.norm(D, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(D, axis=1, keepdims=True))
    Q /= np.where(np.linalg.norm(Q, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(Q, axis=1, keepdims=True))

    rng = np.random.default_rng(177100)
    is_dor = rng.random(D.shape[0]) < 0.30
    act_arr = np.flatnonzero(~is_dor)
    dor_arr = np.flatnonzero(is_dor)

    rel_act, rel_dor, rel_all = [], [], []
    for qr in qrels_ho:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dor[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    S = Q @ D.T
    n_q = Q.shape[0]
    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)

    top10_act: List[List[int]] = []
    top10_dor: List[List[int]] = []
    for qi in range(n_q):
        sc = S[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        top10_act.append([int(x) for x in ga[np.lexsort((ga, -sa[ca]))[:10]].tolist()])
        td = float(np.partition(sd, sd.size - 10)[sd.size - 10])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        top10_dor.append([int(x) for x in gd[np.lexsort((gd, -sd[cd]))[:10]].tolist()])

    curve: List[Dict[str, Any]] = []
    for k_d in range(11):
        k_a = 10 - k_d
        ha = hd = 0
        ndcg_sum = 0.0
        for qi in range(n_q):
            ranked = top10_act[qi][:k_a] + top10_dor[qi][:k_d]
            if rel_act[qi] and any(t in rel_act[qi] for t in ranked):
                ha += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in ranked):
                hd += 1
            ndcg_sum += _ndcg_at_10(ranked, rel_all[qi])
        curve.append({
            "k_A": k_a,
            "k_D": k_d,
            "H_A": ha,
            "H_A_rate": round(ha / max(1, n_act_r), 4),
            "H_D": hd,
            "H_D_rate": round(hd / max(1, n_dor_r), 4),
            "ndcg10": round(ndcg_sum / n_q, 4),
        })

    # Optimal k_D* across V_D / V_A ratios
    frontier = []
    for ratio in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        best = max(curve, key=lambda c: c["H_A"] + ratio * c["H_D"])
        frontier.append({"VD_over_VA": ratio, "optimal_k_D": best["k_D"], "optimal_k_A": best["k_A"]})

    payload = {
        "round": "179_part2",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": int(D.shape[0]),
        "n_queries": n_q,
        "n_with_act_rel": n_act_r,
        "n_with_dor_rel": n_dor_r,
        "allocation_curve": curve,
        "utility_frontier": frontier,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R179p2 full k_D=0..10 curve (N=100k, n_act={n_act_r}, n_dor={n_dor_r}):")
    for c in curve:
        print(f"  {c['k_A']:2d}+{c['k_D']:2d}: H_A={c['H_A']:3d} ({c['H_A_rate']:.4f}) H_D={c['H_D']:3d} ({c['H_D_rate']:.4f}) nDCG@10={c['ndcg10']:.4f}")
    print("  Frontier:", frontier)
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
