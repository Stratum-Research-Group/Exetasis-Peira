#!/usr/bin/env python3
"""
research_round184_part5.py — Round 184 #6 (review commit 5049ac9):
Cross-domain 2x2 allocation x presentation interaction replication on BOTH
BEIR NFCorpus and full BEIR FiQA-57k (`5` fresh partition seeds each).

Uses frozen margin rule (t_lo=-0.10, t_hi=+0.02) and compares:
  - A_fixed_7_3_active_first
  - B_adaptive_active_first
  - C_fixed_7_3_score_merged
  - D_adaptive_score_merged
  - E_randomized_score_merged

Writes runs_v3/research_round184_part5/results.json and MANIFEST.sha256.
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

from research_round181_part6 import _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_part5"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def eval_dataset(name: str, model: Any, max_q: int | None, seed_base: int) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    rng0 = np.random.default_rng(seed_base)
    if max_q is not None and len(valid_qi) > max_q:
        valid_qi = sorted(rng0.choice(valid_qi, size=max_q, replace=False).tolist())

    D = model.encode(doc_texts, batch_size=512 if len(doc_ids) > 10000 else 256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid_qi], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    t_lo, t_hi = -0.10, 0.02
    seeds = [seed_base + i for i in range(1, 6)]
    ba_list, dc_list, de_list = [], [], []
    per_seed = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:int(0.65 * len(doc_ids))]] = True
        act_arr = np.flatnonzero(act_mask)
        dor_arr = np.flatnonzero(~act_mask)

        kds_adapt = []
        top_act = []
        top_dor = []
        for r in range(len(valid_qi)):
            row = scores_all[r]
            sa = row[act_arr]
            sd = row[dor_arr]
            ia = np.argpartition(-sa, 10)[:10]
            ia = ia[np.argsort(-sa[ia], kind="stable")]
            id_ = np.argpartition(-sd, 10)[:10]
            id_ = id_[np.argsort(-sd[id_], kind="stable")]
            top_act.append((act_arr[ia], sa[ia]))
            top_dor.append((dor_arr[id_], sd[id_]))
            m = float(sd[id_[0]]) - float(sa[ia[0]])
            kds_adapt.append(1 if m < t_lo else (5 if m > t_hi else 3))
        kds_rand = rng.permutation(kds_adapt).tolist()

        def eval_arm(kds: List[int], merge: bool) -> float:
            vals = np.empty(len(valid_qi), dtype=np.float64)
            for r, qi in enumerate(valid_qi):
                rm = qrels[q_ids[qi]]
                kd = kds[r]
                ka = 10 - kd
                ai, asc = top_act[r]
                di, dsc = top_dor[r]
                if merge:
                    cands = [(float(asc[j]), int(ai[j])) for j in range(ka)] + [(float(dsc[j]), int(di[j])) for j in range(kd)]
                    cands.sort(key=lambda t: (-t[0], t[1]))
                    chosen = [d for _, d in cands[:10]]
                else:
                    chosen = [int(ai[j]) for j in range(ka)] + [int(di[j]) for j in range(kd)]
                rels = [int(rm.get(doc_ids[idx], 0)) for idx in chosen]
                idcg = _dcg(sorted(rm.values(), reverse=True)[:10])
                vals[r] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
            return float(np.mean(vals))

        k73 = [3] * len(valid_qi)
        a = eval_arm(k73, False)
        b = eval_arm(kds_adapt, False)
        c = eval_arm(k73, True)
        d = eval_arm(kds_adapt, True)
        e = eval_arm(kds_rand, True)
        ba_list.append(b - a)
        dc_list.append(d - c)
        de_list.append(d - e)
        per_seed.append({"seed": seed, "A": round(a, 6), "B": round(b, 6), "C": round(c, 6), "D": round(d, 6), "E": round(e, 6), "B_minus_A": round(b - a, 6), "D_minus_C": round(d - c, 6), "D_minus_E": round(d - e, 6)})

    return {
        "dataset": name,
        "n_docs": len(doc_ids),
        "n_queries": len(valid_qi),
        "n_seeds": len(seeds),
        "mean_B_minus_A": round(float(np.mean(ba_list)), 6),
        "B_gt_A_count": f"{sum(1 for x in ba_list if x > 0)}/{len(seeds)}",
        "mean_D_minus_C": round(float(np.mean(dc_list)), 6),
        "C_gt_D_count": f"{sum(1 for x in dc_list if x < 0)}/{len(seeds)}",
        "mean_D_minus_E": round(float(np.mean(de_list)), 6),
        "per_seed": per_seed,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    nf = eval_dataset("nfcorpus", model, max_q=None, seed_base=184510)
    fi = eval_dataset("fiqa", model, max_q=1000, seed_base=184520)

    payload = {
        "round": "184_part5_cross_domain_2x2",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "datasets": {"nfcorpus": nf, "fiqa": fi},
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for name, d in (("nfcorpus", nf), ("fiqa", fi)):
        print(f"R184 #6 {name}: B-A={d['mean_B_minus_A']:+.6f} ({d['B_gt_A_count']}) | D-C={d['mean_D_minus_C']:+.6f} (C>D:{d['C_gt_D_count']}) | D-E={d['mean_D_minus_E']:+.6f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
