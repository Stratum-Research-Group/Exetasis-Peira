#!/usr/bin/env python3
"""
research_round222_part14_semantic_entropy.py — Round 222 Extended Programme
(#31–#35) referencing frozen `round222_worker.py` (`5abe71efd023...`):
  - #31 Cosine similarity distribution & anisotropy on real 100k MiniLM embeddings.
  - #32 Top-k score decay & rank-10 boundary margin distribution.
  - #33 Query score entropy H(q) = -sum(p_i log p_i) across temperatures and
        correlation with margin (s_10 - s_11) and top-1 dominance (s_1 - s_2).
  - #34 Hubness: reverse top-10 occurrence distribution, skewness, max hub, Gini.
  - #35 Local Intrinsic Dimensionality (Levina-Bickel MLE on L2 chord distances, k=20).

Writes runs_v3/research_round222_part14_semantic_entropy/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part14_semantic_entropy"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(np.dot(xc, yc) / denom) if denom > 0.0 else 0.0


def _gini(counts: np.ndarray) -> float:
    vals = np.sort(counts.astype(np.float64))
    n = vals.size
    total = float(vals.sum())
    if n == 0 or total == 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * vals) / (n * total)) - (n + 1.0) / n)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)  # (100000, 384)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    N, d = D.shape

    # Normalize defensively to guarantee exact cosine similarities
    D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    Q_all = Q_all / np.maximum(np.linalg.norm(Q_all, axis=1, keepdims=True), 1e-12)

    # Use up to 500 queries (deterministic subset if larger)
    n_q = min(500, Q_all.shape[0])
    Q = Q_all[:n_q]

    # #31 Anisotropy & random doc-doc cosine distribution
    mean_doc = np.mean(D, axis=0)
    anisotropy_mean_norm = float(np.linalg.norm(mean_doc))
    rng = np.random.default_rng(22231)
    pair_a = rng.integers(0, N, size=50_000)
    pair_b = rng.integers(0, N, size=50_000)
    mask_diff = pair_a != pair_b
    doc_cos = np.sum(D[pair_a[mask_diff]] * D[pair_b[mask_diff]], axis=1)

    item31 = {
        "N_docs": int(N),
        "dim": int(d),
        "n_queries_used": int(n_q),
        "mean_embedding_norm_anisotropy": round(anisotropy_mean_norm, 5),
        "doc_doc_pairs": int(doc_cos.size),
        "doc_doc_cos_mean": round(float(np.mean(doc_cos)), 5),
        "doc_doc_cos_std": round(float(np.std(doc_cos)), 5),
        "doc_doc_cos_p05": round(float(np.percentile(doc_cos, 5)), 5),
        "doc_doc_cos_p50": round(float(np.percentile(doc_cos, 50)), 5),
        "doc_doc_cos_p95": round(float(np.percentile(doc_cos, 95)), 5),
        "doc_doc_cos_p99": round(float(np.percentile(doc_cos, 99)), 5),
        "ok": True,
    }

    # Exact scores (500 x 100,000) -> ~200 MB float32, processed in batches of 50
    top_k_vals = np.empty((n_q, 100), dtype=np.float32)
    top10_counts = np.zeros(N, dtype=np.int32)
    q_doc_mean_sum = 0.0
    q_doc_std_sum = 0.0

    bs = 50
    for start in range(0, n_q, bs):
        end = min(start + bs, n_q)
        S = Q[start:end] @ D.T  # (bs, N)
        q_doc_mean_sum += float(np.sum(np.mean(S, axis=1)))
        q_doc_std_sum += float(np.sum(np.std(S, axis=1)))
        part = np.argpartition(-S, 100, axis=1)[:, :100]
        rows = np.arange(end - start)[:, None]
        vals = S[rows, part]
        order = np.argsort(-vals, axis=1)
        sorted_vals = np.take_along_axis(vals, order, axis=1)
        sorted_ids = np.take_along_axis(part, order, axis=1)
        top_k_vals[start:end] = sorted_vals
        np.add.at(top10_counts, sorted_ids[:, :10].ravel(), 1)

    item31["q_doc_cos_mean"] = round(q_doc_mean_sum / n_q, 5)
    item31["q_doc_cos_std"] = round(q_doc_std_sum / n_q, 5)

    # #32 Top-k concentration & score decay
    s1 = top_k_vals[:, 0]
    s2 = top_k_vals[:, 1]
    s5 = top_k_vals[:, 4]
    s10 = top_k_vals[:, 9]
    s11 = top_k_vals[:, 10]
    s50 = top_k_vals[:, 49]
    s100 = top_k_vals[:, 99]
    margin_1_2 = (s1 - s2).astype(np.float64)
    margin_10_11 = (s10 - s11).astype(np.float64)

    item32 = {
        "mean_s1": round(float(np.mean(s1)), 5),
        "mean_s5": round(float(np.mean(s5)), 5),
        "mean_s10": round(float(np.mean(s10)), 5),
        "mean_s50": round(float(np.mean(s50)), 5),
        "mean_s100": round(float(np.mean(s100)), 5),
        "mean_drop_s1_s10": round(float(np.mean(s1 - s10)), 5),
        "mean_drop_s10_s100": round(float(np.mean(s10 - s100)), 5),
        "margin_10_11_mean": round(float(np.mean(margin_10_11)), 6),
        "margin_10_11_p10": round(float(np.percentile(margin_10_11, 10)), 6),
        "margin_10_11_p50": round(float(np.percentile(margin_10_11, 50)), 6),
        "margin_10_11_p90": round(float(np.percentile(margin_10_11, 90)), 6),
        "ok": True,
    }

    # #33 Query score entropy across temperatures
    ent_by_temp: Dict[str, Any] = {}
    for tau in (0.05, 0.1, 0.2):
        logits = top_k_vals.astype(np.float64) / tau
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        H = -np.sum(probs * np.log(np.maximum(probs, 1e-300)), axis=1)
        ent_by_temp[f"tau_{tau}"] = {
            "entropy_mean_nats": round(float(np.mean(H)), 5),
            "entropy_std_nats": round(float(np.std(H)), 5),
            "entropy_p10": round(float(np.percentile(H, 10)), 5),
            "entropy_p90": round(float(np.percentile(H, 90)), 5),
            "max_possible_nats": round(float(np.log(100.0)), 5),
            "pearson_H_vs_margin_1_2": round(_pearson(H, margin_1_2), 5),
            "pearson_H_vs_margin_10_11": round(_pearson(H, margin_10_11), 5),
        }
    item33 = {"temperatures": ent_by_temp, "ok": True}

    # #34 Hubness (reverse top-10 occurrence distribution)
    mu_h = float(np.mean(top10_counts))
    sd_h = float(np.std(top10_counts))
    skew_h = float(np.mean(((top10_counts - mu_h) / sd_h) ** 3)) if sd_h > 0.0 else 0.0
    item34 = {
        "total_top10_slots": int(top10_counts.sum()),
        "docs_with_hits": int(np.count_nonzero(top10_counts)),
        "frac_docs_never_hit": round(float(np.mean(top10_counts == 0)), 5),
        "mean_hits_per_doc": round(mu_h, 5),
        "std_hits_per_doc": round(sd_h, 5),
        "max_hits_single_doc": int(top10_counts.max()),
        "skewness": round(skew_h, 4),
        "gini": round(_gini(top10_counts), 5),
        "ok": True,
    }

    # #35 Local Intrinsic Dimensionality (Levina-Bickel MLE, k=20) on chord distances
    k_lid = 20
    dists = np.sqrt(np.maximum(2.0 - 2.0 * top_k_vals[:, :k_lid].astype(np.float64), 1e-12))
    r_k = dists[:, -1:]
    ratios = np.maximum(r_k / dists[:, :-1], 1.0 + 1e-12)
    denom = np.mean(np.log(ratios), axis=1)
    lid_vals = np.where(denom > 0.0, 1.0 / denom, np.nan)
    lid_clean = lid_vals[np.isfinite(lid_vals)]
    item35 = {
        "k": k_lid,
        "n_valid_queries": int(lid_clean.size),
        "lid_median": round(float(np.median(lid_clean)), 3),
        "lid_mean": round(float(np.mean(lid_clean)), 3),
        "lid_p10": round(float(np.percentile(lid_clean, 10)), 3),
        "lid_p90": round(float(np.percentile(lid_clean, 90)), 3),
        "s1_over_s10_median": round(float(np.median(s1 / np.maximum(s10, 1e-12))), 4),
        "s10_over_s50_median": round(float(np.median(s10 / np.maximum(s50, 1e-12))), 4),
        "ok": bool(lid_clean.size == n_q),
    }

    all_ok = item31["ok"] and item32["ok"] and item33["ok"] and item34["ok"] and item35["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part14_semantic_entropy",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item31_anisotropy_cos": item31,
        "item32_score_decay": item32,
        "item33_query_entropy": item33,
        "item34_hubness": item34,
        "item35_lid": item35,
        "all_ok": bool(all_ok),
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R222p14 ok={all_ok} elapsed={payload['elapsed_s']}s "
        f"#31_aniso={item31['mean_embedding_norm_anisotropy']} "
        f"#32_drop1_10={item32['mean_drop_s1_s10']} "
        f"#33_H(0.1)={ent_by_temp['tau_0.1']['entropy_mean_nats']} "
        f"#34_maxhub={item34['max_hits_single_doc']} skew={item34['skewness']} "
        f"#35_LID={item35['lid_median']} worker={payload['worker_sha256'][:12]}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
