#!/usr/bin/env python3
"""
research_round240_part4_unseen_evt.py — Round 240 Part 4 (#14)
referencing frozen `round240_worker.py` (`b0de191a0dfb...`):
  Zero-parameter extreme-value model selection on an UNSEEN corpus
  (`nfcorpus`, 3,633 biomedical docs) across ALL 4 cached encoders
  (3 families, 384-d & 768-d):
    1. `gaussian`            — finite-N numerical Gaussian expectation
    2. `cf_raw`              — raw Cornish-Fisher
    3. `cf_clipped`          — raw CF clipped to [-1, 1]
    4. `cf_monotone_bounded` — cumulative-max isotonization + clip [-1, 1]
    5. `skew_gated`          — frozen rule: MB-CF if |g1| > 0.25 else Gaussian
  Reports complete moments, per-N observations & predictions, RMSE per
  encoder, pooled RMSE, and paired (MB-CF - Gaussian) delta across all
  (encoder, N) points with 10,000-resample bootstrap 95% CI.

Writes runs_v3/research_round240_part4_unseen_evt/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import norm  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round240_part4_unseen_evt"
NFCORPUS_PATH = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

ENCODERS: List[Tuple[str, str, int]] = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]

POP_NS = (250, 500, 1000, 2000)
DRAWS_PER_N = 400
Z_FULL = np.linspace(-5.5, 5.5, 11001, dtype=np.float64)
Z_TAIL_MASK = Z_FULL >= 0.0
VS = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0
SKEW_GATE = 0.25


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_nfcorpus() -> List[str]:
    texts: List[str] = []
    with NFCORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            texts.append(f"{title} {body}".strip() if title else body)
    return texts


def _cf_raw(z: np.ndarray, g1: float, g2: float) -> np.ndarray:
    return (
        z
        + (g1 / 6.0) * (z * z - 1.0)
        + (g2 / 24.0) * (z ** 3 - 3.0 * z)
        - (g1 * g1 / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    texts = _load_nfcorpus()
    n_docs = len(texts)
    rng_q = np.random.default_rng(_det_seed("r240_p4_nfcorpus_q"))
    q_idx = rng_q.choice(n_docs, size=128, replace=False)
    q_mask = np.zeros(n_docs, dtype=bool)
    q_mask[q_idx] = True
    cand_pool = np.flatnonzero(~q_mask)

    rows: List[Dict[str, Any]] = []
    abs_err_g: List[float] = []
    abs_err_mb: List[float] = []
    total_mb_viols = 0

    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        E = model.encode(
            texts, batch_size=bs, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # Moments from full candidate-candidate off-diagonal cosine similarities
        C_sub = E[cand_pool[:2000]]
        S_sub = C_sub @ C_sub.T
        vals = S_sub[np.triu_indices(C_sub.shape[0], k=1)].astype(np.float64)
        mu, sig = float(np.mean(vals)), float(np.std(vals))
        z = (vals - mu) / max(sig, 1e-12)
        g1 = float(np.mean(z ** 3))
        g2 = float(np.mean(z ** 4) - 3.0)

        # Empirical E[M_N] using disjoint 128 queries against candidate pool
        S_qc = (E[q_idx] @ E[cand_pool].T).astype(np.float64)
        rng_d = np.random.default_rng(_det_seed(f"r240_p4_draws_{label}"))
        by_N_obs: List[Tuple[int, float]] = []
        for N in POP_NS:
            mx_sum = 0.0
            for d_i in range(DRAWS_PER_N):
                sel = rng_d.choice(S_qc.shape[1], size=N, replace=False)
                qi_local = d_i % S_qc.shape[0]
                mx_sum += float(np.max(S_qc[qi_local, sel]))
            by_N_obs.append((N, mx_sum / float(DRAWS_PER_N)))

        qf_gauss = mu + sig * Z_FULL
        qf_raw = mu + sig * _cf_raw(Z_FULL, g1, g2)
        qf_clip = np.clip(qf_raw, -1.0, 1.0)
        qf_mb = np.clip(np.maximum.accumulate(qf_raw), -1.0, 1.0)

        qt_mb = qf_mb[Z_TAIL_MASK]
        mb_viols = int(np.sum(np.diff(qt_mb) < 0.0) + np.sum((qt_mb > 1.0) | (qt_mb < -1.0)))
        total_mb_viols += mb_viols

        se = {"gaussian": [], "cf_raw": [], "cf_clipped": [], "cf_monotone_bounded": [], "skew_gated": []}
        per_N: List[Dict[str, Any]] = []
        use_mb = abs(g1) > SKEW_GATE
        for N, obs in by_N_obs:
            zg = norm.ppf(np.power(VS, 1.0 / float(N)))
            pg = float(np.mean(np.interp(zg, Z_FULL, qf_gauss)))
            pr = float(np.mean(np.interp(zg, Z_FULL, qf_raw)))
            pc = float(np.mean(np.interp(zg, Z_FULL, qf_clip)))
            pm = float(np.mean(np.interp(zg, Z_FULL, qf_mb)))
            ps = pm if use_mb else pg
            se["gaussian"].append((obs - pg) ** 2)
            se["cf_raw"].append((obs - pr) ** 2)
            se["cf_clipped"].append((obs - pc) ** 2)
            se["cf_monotone_bounded"].append((obs - pm) ** 2)
            se["skew_gated"].append((obs - ps) ** 2)
            abs_err_g.append(abs(obs - pg))
            abs_err_mb.append(abs(obs - pm))
            per_N.append({
                "N": N,
                "obs": round(obs, 6),
                "pred_gaussian": round(pg, 6),
                "pred_cf_raw": round(pr, 6),
                "pred_cf_clipped": round(pc, 6),
                "pred_cf_monotone_bounded": round(pm, 6),
                "pred_skew_gated": round(ps, 6),
            })

        rmse = {k: round(float(np.sqrt(np.mean(v))), 6) for k, v in se.items()}
        rows.append({
            "encoder": label,
            "mu_cos": round(mu, 8),
            "sigma_cos": round(sig, 8),
            "skewness": round(g1, 8),
            "excess_kurtosis": round(g2, 8),
            "skew_gate_selected": "cf_monotone_bounded" if use_mb else "gaussian",
            "mb_tail_violations": mb_viols,
            "rmse": rmse,
            "mb_beats_gaussian": bool(rmse["cf_monotone_bounded"] < rmse["gaussian"]),
            "per_N": per_N,
        })

    keys = ("gaussian", "cf_raw", "cf_clipped", "cf_monotone_bounded", "skew_gated")
    mean_rmse = {k: round(float(np.mean([r["rmse"][k] for r in rows])), 6) for k in keys}
    mb_wins = sum(1 for r in rows if r["mb_beats_gaussian"])

    # Paired bootstrap on (|err_mb| - |err_g|); negative = MB-CF better!
    diff = np.array(abs_err_mb) - np.array(abs_err_g)
    bs_rng = np.random.default_rng(24014)
    boot = np.empty(10000, dtype=np.float64)
    m = diff.size
    for b in range(10000):
        boot[b] = float(np.mean(diff[bs_rng.integers(0, m, size=m)]))
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    all_ok = bool(len(rows) == 4 and total_mb_viols == 0)
    payload: Dict[str, Any] = {
        "round": "240_part4_unseen_evt",
        "commit": _git_head(),
        "review_commit": "9652adc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round240_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": f"beir_nfcorpus_full_{n_docs}_docs",
        "pop_Ns": list(POP_NS),
        "draws_per_N": DRAWS_PER_N,
        "skew_gate_threshold": SKEW_GATE,
        "mean_rmse": mean_rmse,
        "mb_beats_gaussian_encoders": f"{mb_wins}/4",
        "paired_delta_abs_err_mb_minus_gauss": {
            "mean": round(float(np.mean(diff)), 6),
            "ci95_lo": round(ci_lo, 6),
            "ci95_hi": round(ci_hi, 6),
        },
        "total_mb_tail_violations": total_mb_viols,
        "encoders": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R240p4 ok={all_ok} mb_wins={mb_wins}/4 mean_rmse={mean_rmse}")
    print(f"  paired Δ|err| (MB-G)={np.mean(diff):+.6f} CI95=[{ci_lo:+.6f}, {ci_hi:+.6f}]")
    for r in rows:
        print(f"  {r['encoder']:9s} mu={r['mu_cos']:.4f} sig={r['sigma_cos']:.4f} g1={r['skewness']:.3f} g2={r['excess_kurtosis']:.3f} G={r['rmse']['gaussian']:.5f} MB={r['rmse']['cf_monotone_bounded']:.5f} SG={r['rmse']['skew_gated']:.5f} ({r['skew_gate_selected']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
