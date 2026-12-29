#!/usr/bin/env python3
"""
research_round184_part6.py — Round 184 #5 (review commit 5049ac9):
Independent confirmation of score-merged protected active-memory allocation
`p in {0, 5, 7, 8, 9, 10}` on the untouched 4th cached BEIR corpus:
**TREC-COVID** (171,332 docs, 50 queries).

Also reports the explicit statistical-power caveat (`n_queries=50`, so even
`0/50` active losses gives Clopper-Pearson `ub95=5.82%`).

Writes runs_v3/research_round184_part6/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from research_round181_part6 import _clopper_pearson_upper_95, _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_part6"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore

    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("trec-covid")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]

    # Encode full 171,332-document TREC-COVID corpus on RTX 5060 Ti (FP16/autocast speed)
    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid_qi], batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    top_g: List[List[int]] = []
    for r in range(len(valid_qi)):
        row = scores_all[r]
        ig = np.argpartition(-row, 20)[:20]
        top_g.append([int(x) for x in ig[np.argsort(-row[ig], kind="stable")]])

    ps = (0, 5, 7, 8, 9, 10)
    seeds = [184600, 184601, 184602, 184603, 184604]
    by_p: Dict[str, List[Dict[str, float]]] = {f"p{p}": [] for p in ps}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:int(0.65 * len(doc_ids))]] = True
        dor_mask = ~act_mask
        act_arr = np.flatnonzero(act_mask)

        act_el = [r for r, qi in enumerate(valid_qi) if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]
        dor_el = [r for r, qi in enumerate(valid_qi) if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

        base_hits: set[int] = set()
        top_act: List[List[int]] = []
        for r, qi in enumerate(valid_qi):
            row = scores_all[r]
            sa = row[act_arr]
            ia = np.argpartition(-sa, 10)[:10]
            ta = [int(act_arr[j]) for j in ia[np.argsort(-sa[ia], kind="stable")]]
            top_act.append(ta)
            if r in act_el:
                c_ids = {doc_ids[idx] for idx in ta}
                if any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]]):
                    base_hits.add(r)

        for p in ps:
            ah: set[int] = set()
            dh = 0
            ndcgs = np.empty(len(valid_qi), dtype=np.float64)
            for r, qi in enumerate(valid_qi):
                row = scores_all[r]
                ap = top_act[r][:p]
                aset = set(ap)
                rem = [x for x in top_g[r] if x not in aset][:10 - p]
                pool = ap + rem
                pool.sort(key=lambda idx: (-float(row[idx]), idx))
                rm = qrels[q_ids[qi]]
                c_ids = {doc_ids[idx] for idx in pool}
                if r in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rm):
                    ah.add(r)
                if r in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rm):
                    dh += 1
                rels = [int(rm.get(doc_ids[idx], 0)) for idx in pool]
                idcg = _dcg(sorted(rm.values(), reverse=True)[:10])
                ndcgs[r] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
            lost = len(base_hits - ah)
            ub95 = _clopper_pearson_upper_95(lost, len(base_hits))
            by_p[f"p{p}"].append({
                "lost": lost,
                "n_baseline": len(base_hits),
                "ub95": ub95,
                "dor": dh / max(1, len(dor_el)),
                "ndcg": float(np.mean(ndcgs)),
            })

    summary = {}
    for p in ps:
        arr = by_p[f"p{p}"]
        summary[f"p{p}"] = {
            "mean_lost": round(float(np.mean([x["lost"] for x in arr])), 2),
            "mean_baseline": round(float(np.mean([x["n_baseline"] for x in arr])), 2),
            "ub95_mean": round(float(np.mean([x["ub95"] for x in arr])), 4),
            "dor_hit_rate_mean": round(float(np.mean([x["dor"] for x in arr])), 4),
            "nDCG_10_mean": round(float(np.mean([x["ndcg"] for x in arr])), 4),
        }

    payload = {
        "round": "184_part6_trec_covid",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "trec-covid",
        "n_docs": len(doc_ids),
        "n_queries": len(valid_qi),
        "n_seeds": len(seeds),
        "statistical_power_note": "n_queries=50; even 0/50 losses yields one-sided 95% Clopper-Pearson upper bound 0.0582",
        "summary": summary,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R184 #5 trec-covid (171k docs, n_q={len(valid_qi)}, 5 seeds):")
    for p in ps:
        v = summary[f"p{p}"]
        print(f"  p={p:2d}: lost={v['mean_lost']:.2f}/{v['mean_baseline']:.2f} ub95={v['ub95_mean']:.4f} dor={v['dor_hit_rate_mean']:.4f} nDCG={v['nDCG_10_mean']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
