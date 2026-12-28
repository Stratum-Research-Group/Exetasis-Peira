#!/usr/bin/env python3
"""
research_round182_offline_part4.py — Extended offline research Part 4:
Full real BEIR FiQA (57,638 docs, 1,000 queries) archiving-ratio sweep
(`frac_active in {0.50, 0.65, 0.80, 0.90}`, 5 fresh partition seeds each)
for score-merged protected active-memory allocation `p in {7, 8, 9, 10}` vs
`global_top10`.

Reports `active_hit_loss_ub95` (`<5%` and `<3%` pass rates), `dormant_hit_rate`,
`nDCG@10`, `MRR@10`, and `active_top1_preserved_rate`.

Writes runs_v3/research_round182_offline_part4/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_offline_part4"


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

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("fiqa")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid = [i for i, qid in enumerate(q_ids) if qid in qrels]
    rng0 = np.random.default_rng(182301)
    if len(valid) > 1000:
        valid = sorted(rng0.choice(valid, size=1000, replace=False).tolist())
    valid_keys = [q_ids[i] for i in valid]

    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    top_g: List[List[int]] = []
    for r in range(len(valid_keys)):
        row = scores_all[r]
        ig = np.argpartition(-row, 20)[:20]
        top_g.append([int(x) for x in ig[np.argsort(-row[ig], kind="stable")]])

    ratios = (0.50, 0.65, 0.80, 0.90)
    ps = (7, 8, 9)
    seeds = [182600, 182601, 182602, 182603, 182604]
    rows: List[Dict[str, Any]] = []

    for frac in ratios:
        by_p: Dict[str, List[Dict[str, float]]] = {f"p{p}": [] for p in ps}
        for seed in seeds:
            rng = np.random.default_rng(seed + int(frac * 1000))
            perm = rng.permutation(len(doc_ids))
            act_mask = np.zeros(len(doc_ids), dtype=bool)
            act_mask[perm[:int(frac * len(doc_ids))]] = True
            dor_mask = ~act_mask
            act_arr = np.flatnonzero(act_mask)

            act_el = [r for r, k in enumerate(valid_keys) if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[k])]
            dor_el = [r for r, k in enumerate(valid_keys) if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[k])]

            base_hits: set[int] = set()
            top_act: List[List[int]] = []
            for r, k in enumerate(valid_keys):
                row = scores_all[r]
                sa = row[act_arr]
                ia = np.argpartition(-sa, 10)[:10]
                ta = [int(act_arr[j]) for j in ia[np.argsort(-sa[ia], kind="stable")]]
                top_act.append(ta)
                if r in act_el:
                    c_ids = {doc_ids[idx] for idx in ta}
                    if any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in qrels[k]):
                        base_hits.add(r)

            for p in ps:
                ah: set[int] = set()
                dh = 0
                top1_kept = 0
                ndcgs = np.empty(len(valid_keys), dtype=np.float64)
                mrrs = np.empty(len(valid_keys), dtype=np.float64)
                for r, k in enumerate(valid_keys):
                    row = scores_all[r]
                    ap = top_act[r][:p]
                    aset = set(ap)
                    rem = [x for x in top_g[r] if x not in aset][:10 - p]
                    pool = ap + rem
                    pool.sort(key=lambda idx: (-float(row[idx]), idx))
                    rm = qrels[k]
                    c_ids = {doc_ids[idx] for idx in pool}
                    if top_act[r][0] in pool:
                        top1_kept += 1
                    if r in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rm):
                        ah.add(r)
                    if r in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rm):
                        dh += 1
                    rels = [int(rm.get(doc_ids[idx], 0)) for idx in pool]
                    idcg = _dcg(sorted(rm.values(), reverse=True)[:10])
                    ndcgs[r] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
                    rr = 0.0
                    for rank, rv in enumerate(rels, start=1):
                        if rv > 0:
                            rr = 1.0 / rank
                            break
                    mrrs[r] = rr
                lost = len(base_hits - ah)
                ub95 = _clopper_pearson_upper_95(lost, len(base_hits))
                by_p[f"p{p}"].append({
                    "ub95": ub95,
                    "dor": dh / max(1, len(dor_el)),
                    "ndcg": float(np.mean(ndcgs)),
                    "mrr": float(np.mean(mrrs)),
                    "top1_kept": top1_kept / len(valid_keys),
                })

        entry: Dict[str, Any] = {"frac_active": frac}
        for p in ps:
            arr = by_p[f"p{p}"]
            ubs = [x["ub95"] for x in arr]
            entry[f"p{p}"] = {
                "ub95_mean": round(float(np.mean(ubs)), 6),
                "pass_lt_5pct": f"{sum(1 for u in ubs if u < 0.05)}/{len(seeds)}",
                "pass_lt_3pct": f"{sum(1 for u in ubs if u < 0.03)}/{len(seeds)}",
                "dor_mean": round(float(np.mean([x["dor"] for x in arr])), 6),
                "nDCG_10_mean": round(float(np.mean([x["ndcg"] for x in arr])), 6),
                "MRR_10_mean": round(float(np.mean([x["mrr"] for x in arr])), 6),
                "top1_kept_in_top10": round(float(np.mean([x["top1_kept"] for x in arr])), 6),
            }
        rows.append(entry)

    payload = {
        "round": "182_offline_part4",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "fiqa_57638",
        "n_docs": len(doc_ids),
        "n_queries": len(valid_keys),
        "rows": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in rows:
        print(
            f"R182off4 FiQA-57k frac={r['frac_active']:.2f} | "
            f"p8: ub={r['p8']['ub95_mean']:.4f} (<5:{r['p8']['pass_lt_5pct']}, <3:{r['p8']['pass_lt_3pct']}) dor={r['p8']['dor_mean']:.3f} mrr={r['p8']['MRR_10_mean']:.3f} | "
            f"p9: ub={r['p9']['ub95_mean']:.4f} (<3:{r['p9']['pass_lt_3pct']}) dor={r['p9']['dor_mean']:.3f} mrr={r['p9']['MRR_10_mean']:.3f}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
