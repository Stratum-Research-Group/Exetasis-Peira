#!/usr/bin/env python3
"""
research_round183_ext.py — Cross-corpus validation of the Round 183 #9
analytical Beta spherical interference law on real BEIR NFCorpus and FiQA-57k
queries (`n_q=100` each, `rho in {0.50, 0.70, 0.85, 0.90, 0.95}`, `N in {10k, 50k, 100k}`).

Tests whether the ~1% MAE observed on SciFact generalizes across medical
(NFCorpus) and financial (FiQA-57k) embedding score distributions.

Writes runs_v3/research_round183_ext/results.json and MANIFEST.sha256.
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
from scipy.stats import beta as beta_dist  # type: ignore
from scipy.stats import binom as binom_dist  # type: ignore

from research_round181_part6 import _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_ext"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def eval_corpus(name: str, model: Any, seed: int) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    valid = [i for i, qid in enumerate(q_ids) if qid in qrels]
    rng = np.random.default_rng(seed)
    rng.shuffle(valid)

    # Select first 100 valid queries whose relevant doc(s) exist in corpus
    chosen_q = []
    chosen_d = []
    for qi in valid:
        rds = [d_idx[did] for did in qrels[q_ids[qi]] if did in d_idx]
        if rds:
            chosen_q.append(qi)
            chosen_d.append(rds)
            if len(chosen_q) >= 100:
                break

    needed_docs = sorted({d for rds in chosen_d for d in rds})
    d_remap = {d: i for i, d in enumerate(needed_docs)}

    D_sub = model.encode([doc_texts[d] for d in needed_docs], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q_sub = model.encode([q_texts[q] for q in chosen_q], batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    x_list, s_list = [], []
    for i, rds in enumerate(chosen_d):
        remapped = [d_remap[d] for d in rds]
        sc = D_sub[remapped] @ Q_sub[i]
        best = int(np.argmax(sc))
        x_list.append(D_sub[remapped[best]])
        s_list.append(float(sc[best]))

    device = torch.device("cuda")
    Qt = torch.from_numpy(Q_sub).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q, d = Qt.shape
    a_param = (d - 2) / 2.0
    k = 3
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 7)

    rhos = [0.50, 0.70, 0.85, 0.90, 0.95]
    n_grid = [10_000, 50_000, 100_000]
    rows: List[Dict[str, Any]] = []
    abs_errs: List[float] = []

    for rho in rhos:
        sqrt_rho = math.sqrt(1.0 - rho * rho)
        for N in n_grid:
            pred_sum = 0.0
            for s_i in St:
                s_c = min(0.999999, max(-0.999999, float(s_i)))
                denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_c * s_c))
                z_crit = (s_c * (1.0 - rho)) / denom
                if z_crit >= 1.0:
                    p_gt = 0.0
                elif z_crit <= -1.0:
                    p_gt = 1.0
                else:
                    p_gt = float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))
                pred_sum += float(binom_dist.cdf(k - 1, N, p_gt))
            pred_surv = pred_sum / n_q

            hits = 0
            for i in range(n_q):
                x, q = Xt[i], Qt[i]
                U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ x).unsqueeze(1) * x.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho * x.unsqueeze(0) + sqrt_rho * U
                top3 = torch.topk(Y @ q, k=k).values[k - 1].item()
                if St[i] >= top3:
                    hits += 1
            emp_surv = hits / n_q
            err = abs(pred_surv - emp_surv)
            abs_errs.append(err)
            rows.append({
                "rho": rho, "N": N, "k": k,
                "analytical_pred": round(pred_surv, 4),
                "empirical_gpu": round(emp_surv, 4),
                "abs_error": round(err, 4),
            })

    return {
        "dataset": name,
        "n_queries": n_q,
        "mean_target_cosine": round(float(np.mean(St)), 4),
        "std_target_cosine": round(float(np.std(St)), 4),
        "mae": round(float(np.mean(abs_errs)), 5),
        "max_abs_error": round(float(np.max(abs_errs)), 5),
        "comparisons": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    nf = eval_corpus("nfcorpus", model, seed=183901)
    fi = eval_corpus("fiqa", model, seed=183902)

    all_ok = bool(nf["mae"] < 0.05 and fi["mae"] < 0.05)
    payload = {
        "round": "183_ext_cross_corpus_beta",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "datasets": {"nfcorpus": nf, "fiqa": fi},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for name, d in (("nfcorpus", nf), ("fiqa", fi)):
        print(f"R183ext #9 {name}: mean_s={d['mean_target_cosine']:.4f} MAE={d['mae']:.5f} max_err={d['max_abs_error']:.5f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
