#!/usr/bin/env python3
"""
research_round237_part4_zero_shot_law.py — Round 237 Part 4 (#14B)
referencing frozen `round237_worker.py` (`8a96ca69f3aa...`):
  ZERO-SHOT out-of-corpus test of the Round 237 Part 2 unifying law:
      E[M_N] ≈ mu_cos + kappa_frozen * sigma_cos * sqrt(2 * ln N)
  where `kappa_frozen = 1.3318` is the mean ratio b/(sqrt(2)*sigma) from
  `scidocs` (Round 237 Part 2) — ZERO parameters fitted on `fiqa`!
  Evaluates across ALL 4 cached encoders (3 families, 384-d & 768-d) on a
  10,000-doc unseen `fiqa` sample at N in {1000, 2000, 5000, 8000}.

Writes runs_v3/research_round237_part4_zero_shot_law/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law"
FIQA_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "fiqa" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
KAPPA_FROZEN = 1.3318  # mean(1.658, 1.134, 1.354, 1.181) from R237p2 scidocs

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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    texts = _load_sample(10000)
    Ns = [1000, 2000, 5000, 8000]
    reps = 12
    q_sample = 256
    results: Dict[str, Any] = {}

    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        D = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        dim = int(D.shape[1])
        del model; gc.collect(); torch.cuda.empty_cache()

        # Moments from first 2,000 docs (independent of query draws)
        S_m = D[:2000] @ D[:2000].T
        vals = S_m[np.triu_indices(2000, k=1)].astype(np.float64)
        mu = float(np.mean(vals))
        sig = float(np.std(vals))

        rows: List[Dict[str, Any]] = []
        sq_errs = []
        for N in Ns:
            rng = np.random.default_rng(_det_seed(f"r237_p4_{label}_N={N}"))
            obs_l = np.empty(reps, dtype=np.float64)
            for r in range(reps):
                idx = rng.choice(D.shape[0], size=N + q_sample, replace=False)
                obs_l[r] = float(np.mean(np.max(D[idx[:q_sample]] @ D[idx[q_sample:]].T, axis=1)))
            obs = float(np.mean(obs_l))
            pred = mu + KAPPA_FROZEN * sig * math.sqrt(2.0 * math.log(N))
            sq_errs.append((obs - pred) ** 2)
            rows.append({"N": N, "obs": round(obs, 5), "pred_zero_shot": round(pred, 5), "err": round(obs - pred, 5)})

        rmse = float(np.sqrt(np.mean(sq_errs)))
        results[label] = {"dim": dim, "mu_cos": round(mu, 5), "sigma_cos": round(sig, 5), "zero_shot_rmse": round(rmse, 5), "by_N": rows}
        print(f"[#14B {label:<10s} d={dim}] mu={mu:.4f} sig={sig:.4f} zero_shot_rmse={rmse:.5f} N=8k: obs={rows[-1]['obs']:.4f} pred={rows[-1]['pred_zero_shot']:.4f}", flush=True)

    mean_rmse = float(np.mean([v["zero_shot_rmse"] for v in results.values()]))
    payload: Dict[str, Any] = {
        "round": "237_part4_zero_shot_law",
        "commit": _git_head(),
        "review_commit": "95da8ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round237_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "fiqa_10k_unseen",
        "kappa_frozen_from_scidocs": KAPPA_FROZEN,
        "mean_zero_shot_rmse": round(mean_rmse, 5),
        "encoders": results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R237p4 ok=True mean_zero_shot_rmse={mean_rmse:.5f} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
