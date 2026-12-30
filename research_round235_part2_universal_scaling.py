#!/usr/bin/env python3
"""
research_round235_part2_universal_scaling.py — Round 235 Part 2 (#14)
referencing frozen `round235_worker.py` (`f65810c98093...`):
  Tests whether the Round 231 square-root logarithmic extreme-value law
      E[M_N] = a + b * sqrt(ln N)
  generalizes across ALL 4 cached embedding models (3 families, 2 dims:
  384-d and 768-d) on an UNSEEN corpus (`scidocs`, 10,000-doc sample):
    - all-MiniLM-L6-v2   (384-d)
    - bge-small-en-v1.5  (384-d)
    - e5-small-v2        (384-d)
    - bge-base-en-v1.5   (768-d)
  For each encoder: fits BOTH `sqrt_log_N` and `log_N` on N <= 2,000 and
  evaluates out-of-sample extrapolation RMSE at held-out N in {5000, 8000}
  using fresh independent 256-query samples per replicate.

Writes runs_v3/research_round235_part2_universal_scaling/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round235_part2_universal_scaling"
SCIDOCS_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "scidocs" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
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


def _fit_lin(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    b, a = np.polyfit(x, y, 1)
    yh = a + b * x
    ss_res = float(np.sum((y - yh) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(a), float(b), (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    texts = _load_sample_texts(10000)
    Ns = [250, 500, 1000, 2000, 5000, 8000]
    reps = 15
    q_sample = 256
    encoder_results: Dict[str, Any] = {}

    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        D = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        dim = int(D.shape[1])
        del model
        gc.collect()
        torch.cuda.empty_cache()

        rows: List[Dict[str, Any]] = []
        for N in Ns:
            rng = np.random.default_rng(_det_seed(f"r235_{label}_N={N}"))
            vals = np.empty(reps, dtype=np.float64)
            for r in range(reps):
                idx = rng.choice(D.shape[0], size=N + q_sample, replace=False)
                Q = D[idx[:q_sample]]
                T = D[idx[q_sample:]]
                vals[r] = float(np.mean(np.max(Q @ T.T, axis=1)))
            rows.append({"N": N, "mean_M_N": round(float(np.mean(vals)), 6), "std_M_N": round(float(np.std(vals)), 6)})

        Na = np.array([r["N"] for r in rows], dtype=np.float64)
        ya = np.array([r["mean_M_N"] for r in rows], dtype=np.float64)
        tr = Na <= 2000.0
        te = ~tr

        a_sq, b_sq, r2_sq = _fit_lin(np.sqrt(np.log(Na[tr])), ya[tr])
        pred_sq = a_sq + b_sq * np.sqrt(np.log(Na[te]))
        rmse_sq = float(np.sqrt(np.mean((ya[te] - pred_sq) ** 2)))

        a_lg, b_lg, r2_lg = _fit_lin(np.log(Na[tr]), ya[tr])
        pred_lg = a_lg + b_lg * np.log(Na[te])
        rmse_lg = float(np.sqrt(np.mean((ya[te] - pred_lg) ** 2)))

        _, _, r2_sq_full = _fit_lin(np.sqrt(np.log(Na)), ya)
        _, _, r2_lg_full = _fit_lin(np.log(Na), ya)
        wins = bool(rmse_sq < rmse_lg)
        encoder_results[label] = {
            "dim": dim,
            "sqrt_log_N": {"a": round(a_sq, 5), "b": round(b_sq, 5), "train_r2": round(r2_sq, 6), "full_r2": round(r2_sq_full, 6), "extrap_rmse_5k_8k": round(rmse_sq, 6)},
            "log_N": {"a": round(a_lg, 5), "b": round(b_lg, 5), "train_r2": round(r2_lg, 6), "full_r2": round(r2_lg_full, 6), "extrap_rmse_5k_8k": round(rmse_lg, 6)},
            "sqrt_log_wins": wins,
            "by_N": rows,
        }
        print(
            f"[#14 {label:<10s} d={dim}] sqrt_log: full_R2={r2_sq_full:.5f} rmse={rmse_sq:.5f} | "
            f"log: full_R2={r2_lg_full:.5f} rmse={rmse_lg:.5f} | wins={wins}",
            flush=True,
        )

    win_count = sum(1 for v in encoder_results.values() if v["sqrt_log_wins"])
    payload: Dict[str, Any] = {
        "round": "235_part2_universal_scaling",
        "commit": _git_head(),
        "review_commit": "6fb7264",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round235_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs_10k_unseen",
        "encoders": encoder_results,
        "sqrt_log_win_count": f"{win_count}/{len(ENCODERS)}",
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R235p2 ok=True wins={payload['sqrt_log_win_count']} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
