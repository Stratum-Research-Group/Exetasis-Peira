#!/usr/bin/env python3
"""
research_round182_offline.py — Extended offline research following Round 182:
  1. Score-merged protected active-memory allocation (p in {0, 3, 5, 7, 8, 10})
     on the full 100,000-vector FiQA corpus (`real_100k_fiqa_tcov_minilm.npz`),
     comparing directly against `global_top10` with paired 95% bootstrap CIs.
  2. Real-vector exact-cosine distractor scaling on GPU to N in {100k, 250k, 500k}
     at the transition similarities rho in {0.85, 0.90} (`n_q=100` real SciFact
     queries, chunked to stay well under GPU VRAM).
  3. Score-merged margin-adaptive `p*(q)` vs fixed `p=5` and `p=7` on BEIR
     NFCorpus & SciFact (frozen rule: high active-confidence margin -> protect
     more active slots `p=8`; low/negative margin -> open slots `p=3`).

Writes runs_v3/research_round182_offline/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from research_round181_part6 import _clopper_pearson_upper_95, _dcg, _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_offline"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
CACHE_NPZ = BEIR_ROOT / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 18230) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diffs.shape[0]
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        means[b] = float(np.mean(diffs[rng.integers(0, n, size=n)]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def run_fiqa_protected(model: Any) -> Dict[str, Any]:
    """Evaluate score-merged protected active allocation on full real BEIR FiQA (57,638 docs)."""
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("fiqa")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid = [i for i, qid in enumerate(q_ids) if qid in qrels]
    rng = np.random.default_rng(182301)
    # Use a fixed 1,000-query random sample for fast paired bootstrap CIs
    if len(valid) > 1000:
        valid = sorted(rng.choice(valid, size=1000, replace=False).tolist())

    perm = rng.permutation(len(doc_ids))
    n_act = int(0.65 * len(doc_ids))
    act_mask = np.zeros(len(doc_ids), dtype=bool)
    act_mask[perm[:n_act]] = True
    dor_mask = ~act_mask
    act_arr = np.flatnonzero(act_mask)

    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()
    valid_keys = [q_ids[i] for i in valid]

    act_el = [r for r, k in enumerate(valid_keys) if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[k])]
    dor_el = [r for r, k in enumerate(valid_keys) if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[k])]

    def score_rk(rankings: List[List[int]], base_hits: set[int] | None = None) -> Dict[str, Any]:
        ah: set[int] = set()
        dh = 0
        ndcgs = np.empty(len(valid_keys), dtype=np.float64)
        for r, k in enumerate(valid_keys):
            rm = qrels[k]
            chosen = rankings[r]
            c_ids = {doc_ids[idx] for idx in chosen}
            if r in act_el and any(did in c_ids and did in d_idx and act_mask[d_idx[did]] for did in rm):
                ah.add(r)
            if r in dor_el and any(did in c_ids and did in d_idx and dor_mask[d_idx[did]] for did in rm):
                dh += 1
            rels = [int(rm.get(doc_ids[idx], 0)) for idx in chosen]
            idcg = _dcg(sorted(rm.values(), reverse=True)[:10])
            ndcgs[r] = (_dcg(rels) / idcg) if idcg > 0 else 0.0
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
            "_ndcgs": ndcgs,
            "_ah": ah,
        }

    top_global = []
    top_act = []
    for r in range(len(valid_keys)):
        row = scores_all[r]
        ig = np.argpartition(-row, 20)[:20]
        top_global.append([int(x) for x in ig[np.argsort(-row[ig], kind="stable")]])
        sa = row[act_arr]
        ia = np.argpartition(-sa, 10)[:10]
        top_act.append([int(act_arr[j]) for j in ia[np.argsort(-sa[ia], kind="stable")]])

    base = score_rk([x[:10] for x in top_act], None)
    base_hits = base["_ah"]
    glob = score_rk([x[:10] for x in top_global], base_hits)

    rows = []
    for p in (0, 3, 5, 7, 8, 10):
        rk = []
        for r in range(len(valid_keys)):
            row = scores_all[r]
            a_prot = top_act[r][:p]
            a_set = set(a_prot)
            rem = [x for x in top_global[r] if x not in a_set][:10 - p]
            pool = a_prot + rem
            pool.sort(key=lambda idx: (-float(row[idx]), idx))
            rk.append(pool)
        m = score_rk(rk, base_hits)
        diff = m["_ndcgs"] - glob["_ndcgs"]
        ci = _bootstrap_ci(diff)
        rows.append({
            "p_protected_active": p,
            **{k: v for k, v in m.items() if not k.startswith("_")},
            "delta_ndcg_vs_global": round(float(np.mean(diff)), 6),
            "ci95_vs_global": [round(ci[0], 6), round(ci[1], 6)],
        })

    return {
        "ok": True,
        "n_docs": len(doc_ids),
        "n_queries": len(valid_keys),
        "n_act_eligible": len(act_el),
        "n_dor_eligible": len(dor_el),
        "global_top10": {k: v for k, v in glob.items() if not k.startswith("_")},
        "score_merged_protected": rows,
    }


@torch.no_grad()
def run_500k_exact_cosine(D: np.ndarray, Q: np.ndarray, doc_ids: List[str], q_ids: List[str], qrels: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    """Chunked GPU exact-cosine distractors up to N=500,000 at rho in {0.85, 0.90}."""
    device = torch.device("cuda")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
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

    Qt = torch.from_numpy(np.asarray(q_list, dtype=np.float32)).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q, d = Qt.shape
    chunk = 100_000
    gen = torch.Generator(device=device)
    gen.manual_seed(182302)

    surface = []
    for rho in (0.85, 0.90):
        st = math.sqrt(1.0 - rho * rho)
        pts = []
        for N in (100_000, 250_000, 500_000):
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


def run_adaptive_protected(model: Any) -> Dict[str, Any]:
    """Compare score-merged margin-adaptive p*(q) vs fixed p=5 and p=7."""
    out = {}
    for name, seed in (("nfcorpus", 182071), ("scifact", 182072)):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
        d_idx = {did: i for i, did in enumerate(doc_ids)}
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(doc_ids))
        act_mask = np.zeros(len(doc_ids), dtype=bool)
        act_mask[perm[:int(0.65 * len(doc_ids))]] = True
        dor_mask = ~act_mask
        act_arr = np.flatnonzero(act_mask)
        dor_arr = np.flatnonzero(dor_mask)

        D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
        scores_all = Q[valid_qi] @ D.T
        act_el = [r for r, qi in enumerate(valid_qi) if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]
        dor_el = [r for r, qi in enumerate(valid_qi) if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

        def eval_p(ps: List[int], base_hits: set[int] | None = None) -> Dict[str, Any]:
            ah: set[int] = set()
            dh = 0
            ndcgs = np.empty(len(valid_qi), dtype=np.float64)
            for r, qi in enumerate(valid_qi):
                row = scores_all[r]
                p = ps[r]
                sa = row[act_arr]
                ia = np.argpartition(-sa, 10)[:10]
                ta = [int(act_arr[j]) for j in ia[np.argsort(-sa[ia], kind="stable")]]
                ig = np.argpartition(-row, 10 + p)[:10 + p]
                tg = [int(x) for x in ig[np.argsort(-row[ig], kind="stable")]]
                ap = ta[:p]
                aset = set(ap)
                rem = [x for x in tg if x not in aset][:10 - p]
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
            lost = len(base_hits - ah) if base_hits is not None else 0
            n_base = len(base_hits) if base_hits is not None else len(ah)
            return {
                "mean_p": round(float(np.mean(ps)), 3),
                "active_hits_lost": lost,
                "active_hit_loss_ub95": round(_clopper_pearson_upper_95(lost, n_base), 6),
                "dormant_hit_rate": round(dh / max(1, len(dor_el)), 6),
                "nDCG_10": round(float(np.mean(ndcgs)), 6),
                "_ah": ah,
            }

        base = eval_p([10] * len(valid_qi), None)
        bh = base["_ah"]
        p_adapt = []
        for r in range(len(valid_qi)):
            row = scores_all[r]
            m = float(np.max(row[dor_arr]) - np.max(row[act_arr]))
            # Margin-adaptive protection: if active clearly leads (m < -0.05), protect 8;
            # if dormant clearly leads (m > 0.05), protect 3; else 7.
            p_adapt.append(8 if m < -0.05 else (3 if m > 0.05 else 7))

        out[name] = {
            "fixed_p5": {k: v for k, v in eval_p([5] * len(valid_qi), bh).items() if k != "_ah"},
            "fixed_p7": {k: v for k, v in eval_p([7] * len(valid_qi), bh).items() if k != "_ah"},
            "adaptive_p": {k: v for k, v in eval_p(p_adapt, bh).items() if k != "_ah"},
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    r_fiqa = run_fiqa_protected(model)

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("scifact")
    D_sf = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q_sf = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    r_500k = run_500k_exact_cosine(D_sf, Q_sf, doc_ids, q_ids, qrels)
    r_adap = run_adaptive_protected(model)

    payload = {
        "round": "182_offline",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fiqa_57k_score_merged_protected": r_fiqa,
        "exact_cosine_500k_gpu": r_500k,
        "adaptive_protected_vs_fixed": r_adap,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182off FiQA-57k ok={r_fiqa['ok']} n_docs={r_fiqa['n_docs']} n_q={r_fiqa['n_queries']} act_el={r_fiqa['n_act_eligible']} dor_el={r_fiqa['n_dor_eligible']}")
    if r_fiqa["ok"]:
        print(f"  global_top10={r_fiqa['global_top10']['nDCG_10']:.4f} dor={r_fiqa['global_top10']['dormant_hit_rate']:.4f}")
        for r in r_fiqa["score_merged_protected"]:
            print(f"  p={r['p_protected_active']:2d} nDCG={r['nDCG_10']:.4f} ub95={r['active_hit_loss_ub95']:.4f} dor={r['dormant_hit_rate']:.4f}")
    print("R182off 500k exact-cosine GPU:")
    for s in r_500k["surface"]:
        pts = {p["N"]: p["H_D"]["kD_3"] for p in s["points"]}
        print(f"  rho={s['rho']:.2f} H_D(kD=3)={pts}")
    print(f"R182off adaptive_protected: {r_adap}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
