#!/usr/bin/env python3
"""
research_round240_part2_scidocs_mbcf.py — Round 240 Part 2 (#12 & #13)
referencing frozen `round240_worker.py` (`b0de191a0dfb...`):
  Directly resolves review 9652adc's mathematical reconstruction gap:
    - Computes & publishes FULL `scidocs` moments (`mu_cos`, `sigma_cos`,
      `skewness`, `excess_kurtosis`) for all 4 cached encoders on the exact
      deterministic 2,000-doc sample (`r237_p2_cos_moments` from `r235_scidocs_10k`).
    - Runs the IDENTICAL 4 zero-parameter extreme-value predictors across
      BOTH `fiqa` and `scidocs` (8 encoder-corpus pairs total):
        1. `gaussian`            — finite-N numerical Gaussian expectation
        2. `cf_raw`              — raw Cornish-Fisher
        3. `cf_clipped`          — raw CF clipped to [-1, 1] (no isotonization)
        4. `cf_monotone_bounded` — cumulative-max isotonization + clip [-1, 1]
    - Separates the effects of monotonicity vs clipping across tail reversals
      and bound violations through N = 1,000,000.
    - Publishes complete per-N observations & predictions + LOEO RMSE.

Writes runs_v3/research_round240_part2_scidocs_mbcf/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round240_part2_scidocs_mbcf"
SCIDOCS_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "scidocs" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

SRC_FIQA_OBS = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"
SRC_FIQA_MOM = REPO_ROOT / "runs_v3" / "research_round238_part2_skew_kurt_evt" / "results.json"
SRC_SCIDOCS_OBS = REPO_ROOT / "runs_v3" / "research_round235_part2_universal_scaling" / "results.json"

ENCODERS: List[Tuple[str, str, int]] = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]

Z_FULL = np.linspace(-5.5, 5.5, 11001, dtype=np.float64)
Z_TAIL_MASK = Z_FULL >= 0.0
VS = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_scidocs_subtexts() -> List[str]:
    rng = np.random.default_rng(_det_seed("r235_scidocs_10k"))
    texts: List[str] = []
    seen = 0
    with SCIDOCS_CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            seen += 1
            if len(texts) < 10000:
                texts.append(txt)
            else:
                j = int(rng.integers(0, seen))
                if j < 10000:
                    texts[j] = txt
    rng_idx = np.random.default_rng(_det_seed("r237_p2_cos_moments"))
    return [texts[int(i)] for i in rng_idx.choice(len(texts), size=2000, replace=False)]


def _cf_raw(z: np.ndarray, g1: float, g2: float) -> np.ndarray:
    return (
        z
        + (g1 / 6.0) * (z * z - 1.0)
        + (g2 / 24.0) * (z ** 3 - 3.0 * z)
        - (g1 * g1 / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )


def _eval_pair(
    corpus: str,
    encoder: str,
    mu: float,
    sig: float,
    g1: float,
    g2: float,
    by_N: List[Tuple[int, float]],
) -> Dict[str, Any]:
    qf_gauss = mu + sig * Z_FULL
    qf_raw = mu + sig * _cf_raw(Z_FULL, g1, g2)
    qf_clip = np.clip(qf_raw, -1.0, 1.0)
    qf_mono = np.maximum.accumulate(qf_raw)
    qf_mb = np.clip(qf_mono, -1.0, 1.0)

    qt_raw = qf_raw[Z_TAIL_MASK]
    qt_clip = qf_clip[Z_TAIL_MASK]
    qt_mb = qf_mb[Z_TAIL_MASK]

    tail_stats = {
        "raw_reversals": int(np.sum(np.diff(qt_raw) < 0.0)),
        "raw_bound_violations": int(np.sum((qt_raw > 1.0) | (qt_raw < -1.0))),
        "clipped_reversals": int(np.sum(np.diff(qt_clip) < 0.0)),
        "clipped_bound_violations": int(np.sum((qt_clip > 1.0) | (qt_clip < -1.0))),
        "mb_reversals": int(np.sum(np.diff(qt_mb) < 0.0)),
        "mb_bound_violations": int(np.sum((qt_mb > 1.0) | (qt_mb < -1.0))),
    }

    per_N: List[Dict[str, Any]] = []
    se = {"gaussian": [], "cf_raw": [], "cf_clipped": [], "cf_monotone_bounded": []}
    for N, obs in by_N:
        zg = norm.ppf(np.power(VS, 1.0 / float(N)))
        p_g = float(np.mean(np.interp(zg, Z_FULL, qf_gauss)))
        p_r = float(np.mean(np.interp(zg, Z_FULL, qf_raw)))
        p_c = float(np.mean(np.interp(zg, Z_FULL, qf_clip)))
        p_m = float(np.mean(np.interp(zg, Z_FULL, qf_mb)))
        se["gaussian"].append((obs - p_g) ** 2)
        se["cf_raw"].append((obs - p_r) ** 2)
        se["cf_clipped"].append((obs - p_c) ** 2)
        se["cf_monotone_bounded"].append((obs - p_m) ** 2)
        per_N.append({
            "N": int(N),
            "obs": round(float(obs), 6),
            "pred_gaussian": round(p_g, 6),
            "pred_cf_raw": round(p_r, 6),
            "pred_cf_clipped": round(p_c, 6),
            "pred_cf_monotone_bounded": round(p_m, 6),
        })

    rmse = {k: round(float(np.sqrt(np.mean(v))), 6) for k, v in se.items()}
    return {
        "corpus": corpus,
        "encoder": encoder,
        "mu_cos": round(float(mu), 8),
        "sigma_cos": round(float(sig), 8),
        "skewness": round(float(g1), 8),
        "excess_kurtosis": round(float(g2), 8),
        "tail_audit_to_1m": tail_stats,
        "rmse": rmse,
        "mb_beats_gaussian": bool(rmse["cf_monotone_bounded"] < rmse["gaussian"]),
        "per_N": per_N,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fiqa_obs = json.loads(SRC_FIQA_OBS.read_text())["encoders"]
    fiqa_mom = {r["encoder"]: r for r in json.loads(SRC_FIQA_MOM.read_text())["encoders"]}
    sci_obs = json.loads(SRC_SCIDOCS_OBS.read_text())["encoders"]

    sub_texts = _load_scidocs_subtexts()
    pairs: List[Dict[str, Any]] = []

    for label, rel, bs in ENCODERS:
        # 1. fiqa (using published moments + obs)
        fm = fiqa_mom[label]
        f_by_N = [(int(r["N"]), float(r["obs"])) for r in fiqa_obs[label]["by_N"]]
        pairs.append(_eval_pair(
            "fiqa", label,
            float(fm["mu_cos"]), float(fm["sigma_cos"]),
            float(fm["skewness"]), float(fm["excess_kurtosis"]),
            f_by_N,
        ))

        # 2. scidocs (freshly computed & published full moments)
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        E = model.encode(
            sub_texts, batch_size=bs, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        S = E @ E.T
        vals = S[np.triu_indices(E.shape[0], k=1)].astype(np.float64)
        mu, sig = float(np.mean(vals)), float(np.std(vals))
        z = (vals - mu) / max(sig, 1e-12)
        g1 = float(np.mean(z ** 3))
        g2 = float(np.mean(z ** 4) - 3.0)
        s_by_N = [(int(r["N"]), float(r["mean_M_N"])) for r in sci_obs[label]["by_N"]]
        pairs.append(_eval_pair("scidocs", label, mu, sig, g1, g2, s_by_N))

    keys = ("gaussian", "cf_raw", "cf_clipped", "cf_monotone_bounded")
    mean_rmse = {k: round(float(np.mean([p["rmse"][k] for p in pairs])), 6) for k in keys}
    mb_wins = sum(1 for p in pairs if p["mb_beats_gaussian"])
    total_mb_viols = sum(p["tail_audit_to_1m"]["mb_reversals"] + p["tail_audit_to_1m"]["mb_bound_violations"] for p in pairs)
    all_ok = bool(len(pairs) == 8 and total_mb_viols == 0)

    payload: Dict[str, Any] = {
        "round": "240_part2_scidocs_mbcf",
        "commit": _git_head(),
        "review_commit": "9652adc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round240_worker.py"),
        "source_sha256s": {
            "fiqa_obs": _sha256_file(SRC_FIQA_OBS),
            "fiqa_mom": _sha256_file(SRC_FIQA_MOM),
            "scidocs_obs": _sha256_file(SRC_SCIDOCS_OBS),
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pairs": len(pairs),
        "mean_rmse": mean_rmse,
        "mb_beats_gaussian_pairs": f"{mb_wins}/{len(pairs)}",
        "total_mb_tail_violations_or_reversals": total_mb_viols,
        "pairs": pairs,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R240p2 ok={all_ok} mb_wins={mb_wins}/8 mb_viols={total_mb_viols} mean_rmse={mean_rmse}")
    for p in pairs:
        print(
            f"  {p['corpus']:7s} {p['encoder']:9s} mu={p['mu_cos']:.4f} sig={p['sigma_cos']:.4f} "
            f"g1={p['skewness']:.3f} g2={p['excess_kurtosis']:.3f} "
            f"G={p['rmse']['gaussian']:.5f} raw={p['rmse']['cf_raw']:.5f} "
            f"clip={p['rmse']['cf_clipped']:.5f} mb={p['rmse']['cf_monotone_bounded']:.5f}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
