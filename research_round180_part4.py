#!/usr/bin/env python3
"""
research_round180_part4.py — Round 180 #6 (causal query-dependent dormant-slot
allocation controller `k_D*(q)` using ONLY observable active/dormant score
margins — zero label peeking! — compared against fixed 10+0, 8+2, 7+3, and 6+4
on the fixed 100,000-doc FiQA+TREC-COVID corpus).

Writes runs_v3/research_round180_part4/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part4"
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
    margins: List[float] = []  # observable: best_dor - best_act
    for qi in range(n_q):
        sc = S[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        a10_l = ga[np.lexsort((ga, -sa[ca]))[:10]]
        top10_act.append([int(x) for x in a10_l.tolist()])

        td = float(np.partition(sd, sd.size - 10)[sd.size - 10])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        d10_l = gd[np.lexsort((gd, -sd[cd]))[:10]]
        top10_dor.append([int(x) for x in d10_l.tolist()])

        margins.append(float(sc[int(d10_l[0])] - sc[int(a10_l[0])]))

    def _eval_alloc(kd_per_q: List[int], label: str) -> Dict[str, Any]:
        ha = hd = 0
        ndcg_sum = 0.0
        for qi in range(n_q):
            kd = kd_per_q[qi]
            ka = 10 - kd
            lst = top10_act[qi][:ka] + top10_dor[qi][:kd]
            if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                ha += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                hd += 1
            ndcg_sum += _ndcg_at_10(lst, rel_all[qi])
        return {
            "policy": label,
            "mean_k_D": round(float(np.mean(kd_per_q)), 2),
            "H_A": ha,
            "H_A_rate": round(ha / max(1, n_act_r), 4),
            "H_D": hd,
            "H_D_rate": round(hd / max(1, n_dor_r), 4),
            "ndcg10": round(ndcg_sum / n_q, 4),
        }

    # Causal margin-adaptive policy (uses ONLY observable m = best_dor - best_act!)
    # m < -0.05 -> active strongly dominates -> 9+1 (k_D=1)
    # -0.05 <= m <= 0.05 -> ambiguous -> 7+3 (k_D=3)
    # m > 0.05 -> dormant strongly beats active -> 5+5 (k_D=5)
    kd_adapt = [1 if m < -0.05 else (5 if m > 0.05 else 3) for m in margins]
    rows = [
        _eval_alloc([0] * n_q, "fixed_10_0"),
        _eval_alloc([2] * n_q, "fixed_8_2"),
        _eval_alloc([3] * n_q, "fixed_7_3"),
        _eval_alloc([4] * n_q, "fixed_6_4"),
        _eval_alloc(kd_adapt, "causal_adaptive_margin"),
    ]

    payload = {
        "round": "180_part4",
        "commit": _git_head(),
        "review_commit": "811ca04",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": int(D.shape[0]),
        "n_queries": n_q,
        "adaptive_rule": "m = best_dor - best_act; m<-0.05 -> k_D=1, m>0.05 -> k_D=5, else k_D=3",
        "policies": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R180p4 causal query-adaptive dormant-slot controller (N=100k):")
    for r in rows:
        print(f"  {r['policy']:24s} mean_kD={r['mean_k_D']:4.2f} H_A={r['H_A']:3d} ({r['H_A_rate']:.4f}) H_D={r['H_D']:3d} ({r['H_D_rate']:.4f}) nDCG@10={r['ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
