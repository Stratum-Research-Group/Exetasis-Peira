#!/usr/bin/env python3
"""
research_round188_part4.py — Closes remaining Round 188 gates (#10, #11):
  - #11 ArguAna boundary-tie audit & 10-seed confirmation of `p=9` using the
        actual worker selector `select_protected_score_merged_v186`.
        Also measures exact boundary ties at rank 10 (`|s_10 - s_11| < 1e-6`).
  - #10 Multiple-centroid overlapping semantic-domain interference on GPU,
        comparing truncated PGF convolution against real overlapping centroids.

Writes runs_v3/research_round188_part4/results.json and MANIFEST.sha256.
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

from research_round181_part6 import _clopper_pearson_upper_95, _dcg, _find_minilm_snapshot, _load_beir
from research_round184_phase2 import _pgf_survival_truncated, _single_p_gt
from round186_worker import select_protected_score_merged_v186

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def run_arguana_10seed_tie_audit(model: Any) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("arguana")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]

    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid_qi], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    # Exact rank-10 boundary tie audit on global scores
    boundary_ties = 0
    for r in range(len(valid_qi)):
        row = scores_all[r]
        top11 = np.sort(np.partition(row, -11)[-11:])[::-1]
        if abs(float(top11[9]) - float(top11[10])) < 1e-6:
            boundary_ties += 1

    seeds = list(range(188400, 188410))
    p9_rows = []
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
        p9_hits: set[int] = set()
        dh = 0
        for r, qi in enumerate(valid_qi):
            row = scores_all[r]
            ig = np.argpartition(-row, 15)[:15]
            sa = row[act_arr]
            ia = np.argpartition(-sa, 10)[:10]
            cand_ids = np.unique(np.concatenate([ig, act_arr[ia]]))
            sub_sc = row[cand_ids]
            sub_am = act_mask[cand_ids]
            rm = qrels[q_ids[qi]]

            ta = [int(cand_ids[j]) for j in select_protected_score_merged_v186(sub_sc, sub_am, p=10, k=10)]
            if r in act_el and any(did in {doc_ids[i] for i in ta} and did in d_idx and act_mask[d_idx[did]] for did in rm):
                base_hits.add(r)

            tp = [int(cand_ids[j]) for j in select_protected_score_merged_v186(sub_sc, sub_am, p=9, k=10)]
            c_ids = {doc_ids[i] for i in tp}
            if r in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rm):
                p9_hits.add(r)
            if r in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rm):
                dh += 1

        lost = len(base_hits - p9_hits)
        ub95 = _clopper_pearson_upper_95(lost, len(base_hits))
        p9_rows.append({"seed": seed, "lost": lost, "n_base": len(base_hits), "ub95": round(ub95, 5), "dor": round(dh / max(1, len(dor_el)), 4)})

    ubs = [x["ub95"] for x in p9_rows]
    return {
        "n_queries": len(valid_qi),
        "rank10_boundary_ties_lt_1e6": boundary_ties,
        "p9_ub95_mean": round(float(np.mean(ubs)), 5),
        "p9_ub95_max": round(float(np.max(ubs)), 5),
        "p9_pass_lt_5pct": f"{sum(1 for u in ubs if u < 0.05)}/{len(seeds)}",
        "p9_dor_mean": round(float(np.mean([x["dor"] for x in p9_rows])), 4),
        "per_seed": p9_rows,
    }


@torch.no_grad()
def run_multi_centroid_10() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(188410)
    d, s, k, trials = 384, 0.62, 3, 250
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)

    # 3 overlapping semantic domains with distinct radii/populations
    spec = [(30_000, 0.72), (15_000, 0.84), (5_000, 0.90)]
    pgf_pred = _pgf_survival_truncated([(N_i, _single_p_gt(d, r_i, s)) for N_i, r_i in spec], k=k)
    hits = 0
    for _ in range(trials):
        top_all = None
        for N_i, rho_i in spec:
            U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
            U[:, 0] = 0.0
            U /= torch.linalg.norm(U, dim=1, keepdim=True)
            Y = rho_i * x.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
            bt = torch.topk(Y @ q, k=k).values
            top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
        if s >= float(top_all[k - 1].item()):
            hits += 1
    emp = hits / trials
    return {"spec": spec, "pgf_pred": round(pgf_pred, 4), "gpu_emp": round(emp, 4), "abs_err": round(abs(pgf_pred - emp), 4)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    r11 = run_arguana_10seed_tie_audit(model)
    r10 = run_multi_centroid_10()
    all_ok = bool(r10["abs_err"] < 0.06)

    payload = {
        "round": "188_part4_arguana_p9_and_multicentroid",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item11_arguana_p9_10seed": r11,
        "item10_multi_centroid": r10,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R188 #11 ArguAna p=9 (10 seeds): ties={r11['rank10_boundary_ties_lt_1e6']} ub95={r11['p9_ub95_mean']:.4f} (max={r11['p9_ub95_max']:.4f}) <5%={r11['p9_pass_lt_5pct']} dor={r11['p9_dor_mean']:.4f}")
    print(f"R188 #10 multi-centroid: {r10}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
