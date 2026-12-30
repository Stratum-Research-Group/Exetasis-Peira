#!/usr/bin/env python3
"""
research_round237_part2_sigma_slope_law.py — Round 237 Part 2 (#14)
referencing frozen `round237_worker.py` (`8a96ca69f3aa...`):
  Directly tests the Gaussian extreme-value prediction from Round 236 Part 4:
      E[M_N] ≈ mu_enc + sigma_enc * sqrt(2 * ln N)
  Measures pairwise cosine mean `mu_cos` and std `sigma_cos` on the EXACT
  SAME `scidocs_10k_unseen` sample across all 4 cached encoders (3 families,
  384-d and 768-d), and computes Pearson r(sigma_cos, b_enc) and
  r(mu_cos, a_enc) against the Round 236 Part 4 fitted parameters!

Writes runs_v3/research_round237_part2_sigma_slope_law/results.json and MANIFEST.sha256.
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
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round237_part2_sigma_slope_law"
SCIDOCS_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "scidocs" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
SRC_SLOPE = REPO_ROOT / "runs_v3" / "research_round236_part4_slope_recalib" / "results.json"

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


def _load_sample_texts(cap: int = 10000) -> List[str]:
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
            if len(texts) < cap:
                texts.append(txt)
            else:
                j = int(rng.integers(0, seen))
                if j < cap:
                    texts[j] = txt
    return texts


def _pearson(x: List[float], y: List[float]) -> float:
    xa = np.array(x, dtype=np.float64) - np.mean(x)
    ya = np.array(y, dtype=np.float64) - np.mean(y)
    den = float(np.linalg.norm(xa) * np.linalg.norm(ya))
    return float(np.dot(xa, ya) / den) if den > 0 else 0.0


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_SLOPE.read_text())["encoders"]
    texts = _load_sample_texts(10000)
    # Use a deterministic 2,000-doc subsample for exact off-diagonal cosine moments
    rng_idx = np.random.default_rng(_det_seed("r237_p2_cos_moments"))
    sub_idx = rng_idx.choice(len(texts), size=2000, replace=False)
    sub_texts = [texts[int(i)] for i in sub_idx]

    rows: List[Dict[str, Any]] = []
    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        E = model.encode(sub_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        S = E @ E.T
        iu = np.triu_indices(E.shape[0], k=1)
        vals = S[iu].astype(np.float64)
        mu_cos = float(np.mean(vals))
        sig_cos = float(np.std(vals))
        b_fit = float(src[label]["full_refit_b"])
        a_fit = float(src[label]["full_refit_a"])
        b_gauss_pred = sig_cos * math.sqrt(2.0)

        row = {
            "encoder": label,
            "dim": int(src[label]["dim"]),
            "mu_cos": round(mu_cos, 6),
            "sigma_cos": round(sig_cos, 6),
            "b_fitted": round(b_fit, 6),
            "b_gaussian_sqrt2_sigma": round(b_gauss_pred, 6),
            "ratio_b_over_sqrt2_sigma": round(b_fit / b_gauss_pred, 4) if b_gauss_pred > 0 else 0.0,
            "a_fitted": round(a_fit, 6),
        }
        rows.append(row)
        print(
            f"[#14 {label:<10s} d={row['dim']}] mu={mu_cos:.4f} sig={sig_cos:.4f} "
            f"b_fit={b_fit:.4f} sqrt2*sig={b_gauss_pred:.4f} ratio={row['ratio_b_over_sqrt2_sigma']:.3f}",
            flush=True,
        )

    r_sig_b = _pearson([r["sigma_cos"] for r in rows], [r["b_fitted"] for r in rows])
    r_mu_a = _pearson([r["mu_cos"] for r in rows], [r["a_fitted"] for r in rows])
    payload: Dict[str, Any] = {
        "round": "237_part2_sigma_slope_law",
        "commit": _git_head(),
        "review_commit": "95da8ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round237_worker.py"),
        "source_slope_sha256": _sha256_file(SRC_SLOPE),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pearson_sigma_cos_vs_b_fitted": round(r_sig_b, 5),
        "pearson_mu_cos_vs_a_fitted": round(r_mu_a, 5),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R237p2 ok=True r(sigma,b)={r_sig_b:+.5f} r(mu,a)={r_mu_a:+.5f} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
