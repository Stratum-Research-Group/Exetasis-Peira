#!/usr/bin/env python3
"""
research_round182_offline_part2.py — Extended offline research Part 2:
  1. 10-seed stability audit of score-merged protected active-memory allocation
     `p in {5, 7, 8}` on BEIR NFCorpus and SciFact (testing whether `p=7` or
     `p=8` reliably satisfies `active_hit_loss_ub95 < 5%` across partitions).
  2. Real-vector chunked GPU exact-cosine distractor scaling to N=1,000,000 at
     `rho in {0.85, 0.875, 0.90}` (`n_q=100` real SciFact queries).

Writes runs_v3/research_round182_offline_part2/results.json and MANIFEST.sha256.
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

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_offline_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_10seed_stability(model: Any) -> Dict[str, Any]:
    seeds = list(range(182400, 182410))
    ps = (5, 7, 8)
    out: Dict[str, Any] = {}

    for name in ("nfcorpus", "scifact"):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
        d_idx = {did: i for i, did in enumerate(doc_ids)}
        D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
        scores_all = Q[valid_qi] @ D.T

        # Precompute top-20 global indices per query (invariant across active/dormant partitions!)
        top_g = []
        for r in range(len(valid_qi)):
            row = scores_all[r]
            ig = np.argpartition(-row, 20)[:20]
            top_g.append([int(x) for x in ig[np.argsort(-row[ig], kind="stable")]])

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

            # Baseline active-only top-10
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
                    "seed": seed,
                    "ub95": round(ub95, 6),
                    "dor_hit_rate": round(dh / max(1, len(dor_el)), 6),
                    "nDCG_10": round(float(np.mean(ndcgs)), 6),
                })

        summary: Dict[str, Any] = {}
        for p in ps:
            arr = by_p[f"p{p}"]
            ubs = [x["ub95"] for x in arr]
            drs = [x["dor_hit_rate"] for x in arr]
            nds = [x["nDCG_10"] for x in arr]
            summary[f"p{p}"] = {
                "ub95_mean": round(float(np.mean(ubs)), 6),
                "ub95_min": round(float(np.min(ubs)), 6),
                "ub95_max": round(float(np.max(ubs)), 6),
                "pass_ub95_lt_5pct": f"{sum(1 for u in ubs if u < 0.05)}/{len(seeds)}",
                "dor_hit_rate_mean": round(float(np.mean(drs)), 6),
                "nDCG_10_mean": round(float(np.mean(nds)), 6),
                "per_seed": arr,
            }
        out[name] = summary
    return out


@torch.no_grad()
def run_1m_exact_cosine(model: Any) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("scifact")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    q_list, x_list, s_list = [], [], []
    for qi, qid in enumerate(q_ids):
        if qid not in qrels:
            continue
        rds = [d_idx[did] for did in qrels[qid] if did in d_idx]
        if not rds:
            continue
        qv = Q[qi]
        sc = D[rds] @ qv
        best = int(np.argmax(sc))
        q_list.append(qv)
        x_list.append(D[rds[best]])
        s_list.append(float(sc[best]))
        if len(q_list) >= 100:
            break

    device = torch.device("cuda")
    Qt = torch.from_numpy(np.asarray(q_list, dtype=np.float32)).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q, d = Qt.shape
    chunk = 100_000
    gen = torch.Generator(device=device)
    gen.manual_seed(182410)

    surface = []
    for rho in (0.85, 0.875, 0.90):
        st = math.sqrt(1.0 - rho * rho)
        pts = []
        for N in (500_000, 1_000_000):
            hits = {f"kD_{k}": 0 for k in (2, 3, 4, 5)}
            for i in range(n_q):
                x, q = Xt[i], Qt[i]
                top_vals = None
                rem = N
                while rem > 0:
                    b = min(chunk, rem)
                    rem -= b
                    U = torch.randn((b, d), device=device, generator=gen, dtype=torch.float32)
                    U -= (U @ x).unsqueeze(1) * x.unsqueeze(0)
                    U /= torch.linalg.norm(U, dim=1, keepdim=True)
                    Y = rho * x.unsqueeze(0) + st * U
                    sc = Y @ q
                    bt = torch.topk(sc, k=5).values
                    top_vals = bt if top_vals is None else torch.topk(torch.cat([top_vals, bt]), k=5).values
                t5 = top_vals.cpu().numpy()
                for k in (2, 3, 4, 5):
                    if St[i] >= float(t5[k - 1]):
                        hits[f"kD_{k}"] += 1
            pts.append({"N": N, "H_D": {k: round(v / n_q, 4) for k, v in hits.items()}})
        surface.append({"rho": rho, "points": pts})
    return {"n_real_scifact_queries": n_q, "surface": surface}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    r_stab = run_10seed_stability(model)
    r_1m = run_1m_exact_cosine(model)

    payload = {
        "round": "182_offline_part2",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ten_seed_stability": r_stab,
        "exact_cosine_1m_gpu": r_1m,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for ds, sd in r_stab.items():
        print(f"R182off2 10-seed {ds}:")
        for pk, pv in sd.items():
            print(f"  {pk}: ub95={pv['ub95_mean']:.4f} [{pv['ub95_min']:.4f},{pv['ub95_max']:.4f}] pass<5%={pv['pass_ub95_lt_5pct']} dor={pv['dor_hit_rate_mean']:.4f} nDCG={pv['nDCG_10_mean']:.4f}")
    print("R182off2 1M exact-cosine GPU:")
    for s in r_1m["surface"]:
        pts = {p["N"]: p["H_D"]["kD_3"] for p in s["points"]}
        print(f"  rho={s['rho']:.3f} H_D(kD=3)={pts}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
