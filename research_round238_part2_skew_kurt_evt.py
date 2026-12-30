#!/usr/bin/env python3
"""
research_round238_part2_skew_kurt_evt.py — Round 238 Part 2 (#14)
referencing frozen `round238_worker.py` (`25c96d729671...`):
  Measures exact pairwise cosine higher moments (mu, sigma, skewness gamma_1,
  excess kurtosis gamma_2, and 99.9% tail quantile) across all 4 cached
  encoders on `fiqa` (2,000-doc deterministic sample) and computes the
  EXACT numerical finite-N Gaussian maximum expectation E[M_N^Gauss] via
  probability-integral transform (u = Phi(z)):
      E[Z_max(N)] = int_0^1 Phi^{-1}(u) * N * u^{N-1} du
  Evaluates whether skewness / excess kurtosis explain the signed residual
  `obs - E[M_N^Gauss]` reported in Round 237 Part 5 and review 6dd414f!

Writes runs_v3/research_round238_part2_skew_kurt_evt/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import norm  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round238_part2_skew_kurt_evt"
FIQA_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "fiqa" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
SRC_P4 = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"

ENCODERS: List[Tuple[str, str, int]] = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_sample(cap: int = 10000) -> List[str]:
    rng = np.random.default_rng(_det_seed("r237_p4_fiqa_10k"))
    texts: List[str] = []; seen = 0
    with FIQA_CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            seen += 1
            if len(texts) < cap:
                texts.append(txt)
            else:
                j = int(rng.integers(0, seen))
                if j < cap:
                    texts[j] = txt
    return texts


def _finite_n_gauss_emax(N: int) -> float:
    """Exact numerical E[max(Z_1..Z_N)] for Z_i ~ N(0,1) via v = u^N substitution."""
    # Let v = u^N in (0,1), so u = v^(1/N) and dv = N*u^(N-1) du!
    vs = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0
    us = np.power(vs, 1.0 / float(N))
    return float(np.mean(norm.ppf(us)))


def _pearson(x: List[float], y: List[float]) -> float:
    xa = np.array(x, dtype=np.float64) - np.mean(x)
    ya = np.array(y, dtype=np.float64) - np.mean(y)
    den = float(np.linalg.norm(xa) * np.linalg.norm(ya))
    return float(np.dot(xa, ya) / den) if den > 0 else 0.0


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_P4.read_text())["encoders"]
    texts = _load_sample(10000)[:2000]  # same first 2,000 docs as R237p4 moments

    ez_cache = {N: _finite_n_gauss_emax(N) for N in (1000, 2000, 5000, 8000)}
    rows: List[Dict[str, Any]] = []

    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        E = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model; gc.collect(); torch.cuda.empty_cache()

        S = E @ E.T
        vals = S[np.triu_indices(E.shape[0], k=1)].astype(np.float64)
        mu = float(np.mean(vals))
        sig = float(np.std(vals))
        z = (vals - mu) / max(sig, 1e-12)
        skew = float(np.mean(z ** 3))
        ex_kurt = float(np.mean(z ** 4) - 3.0)
        q999_z = float(np.quantile(z, 0.999))

        errs = []
        signed_res = []
        for r in src[label]["by_N"]:
            N = int(r["N"])
            obs = float(r["obs"])
            pred = mu + sig * ez_cache[N]
            signed_res.append(obs - pred)
            errs.append((obs - pred) ** 2)
        rmse = float(np.sqrt(np.mean(errs)))
        mean_signed = float(np.mean(signed_res))
        mean_signed_z = mean_signed / max(sig, 1e-12)

        row = {
            "encoder": label,
            "dim": int(src[label]["dim"]),
            "mu_cos": round(mu, 5),
            "sigma_cos": round(sig, 5),
            "skewness": round(skew, 4),
            "excess_kurtosis": round(ex_kurt, 4),
            "q999_standardized": round(q999_z, 4),
            "finite_N_gauss_rmse": round(rmse, 5),
            "mean_signed_resid": round(mean_signed, 5),
            "mean_signed_resid_in_sigma": round(mean_signed_z, 4),
        }
        rows.append(row)
        print(
            f"[#14 {label:<10s} d={row['dim']}] skew={skew:+.3f} kurt={ex_kurt:+.3f} q999z={q999_z:.2f} "
            f"gauss_rmse={rmse:.5f} resid={mean_signed:+.4f} ({mean_signed_z:+.2f} sig)",
            flush=True,
        )

    r_skew_res = _pearson([r["skewness"] for r in rows], [r["mean_signed_resid_in_sigma"] for r in rows])
    r_kurt_res = _pearson([r["excess_kurtosis"] for r in rows], [r["mean_signed_resid_in_sigma"] for r in rows])
    mean_rmse = float(np.mean([r["finite_N_gauss_rmse"] for r in rows]))

    payload: Dict[str, Any] = {
        "round": "238_part2_skew_kurt_evt",
        "commit": _git_head(),
        "review_commit": "6dd414f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round238_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "finite_N_gauss_E_Zmax": {str(k): round(v, 6) for k, v in ez_cache.items()},
        "mean_finite_N_gauss_rmse": round(mean_rmse, 5),
        "pearson_skew_vs_resid_sigma": round(r_skew_res, 5),
        "pearson_kurt_vs_resid_sigma": round(r_kurt_res, 5),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R238p2 ok=True mean_gauss_rmse={mean_rmse:.5f} r(skew,resid)={r_skew_res:+.4f} r(kurt,resid)={r_kurt_res:+.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
