#!/usr/bin/env python3
"""
research_round238_part4_cf_scidocs_rep.py — Round 238 Part 4 (#14C)
referencing frozen `round238_worker.py` (`25c96d729671...`):
  Two-corpus replication of Round 238 Part 3's zero-parameter
  Cornish-Fisher finite-N extreme-value predictor on `scidocs`
  (reusing verified `by_N` observations from Round 235 Part 2, `ce981ea`)
  across ALL 4 cached encoders (3 families, 384-d & 768-d):
      z_CF(u) = z + (g1/6)*(z^2 - 1) + (g2/24)*(z^3 - 3z) - (g1^2/36)*(2z^3 - 5z)
      E[M_N^CF] = mu + sigma * E_v[ z_CF(v^(1/N)) ]
  ZERO fitted parameters!

Writes runs_v3/research_round238_part4_cf_scidocs_rep/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round238_part4_cf_scidocs_rep"
SCIDOCS_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "scidocs" / "corpus.jsonl"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
SRC_R235 = REPO_ROOT / "runs_v3" / "research_round235_part2_universal_scaling" / "results.json"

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
    rng = np.random.default_rng(_det_seed("r235_scidocs_10k"))
    texts: List[str] = []; seen = 0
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


def _cf_emax(z_grid: np.ndarray, mu: float, sig: float, g1: float, g2: float) -> float:
    z_cf = (
        z_grid
        + (g1 / 6.0) * (z_grid * z_grid - 1.0)
        + (g2 / 24.0) * (z_grid ** 3 - 3.0 * z_grid)
        - (g1 * g1 / 36.0) * (2.0 * z_grid ** 3 - 5.0 * z_grid)
    )
    return float(mu + sig * np.mean(z_cf))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_R235.read_text())["encoders"]
    texts = _load_sample(10000)
    rng_idx = np.random.default_rng(_det_seed("r237_p2_cos_moments"))
    sub_texts = [texts[int(i)] for i in rng_idx.choice(len(texts), size=2000, replace=False)]

    vs = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0
    z_by_N = {int(r["N"]): norm.ppf(np.power(vs, 1.0 / float(r["N"]))) for r in src["minilm_l6"]["by_N"]}

    rows: List[Dict[str, Any]] = []
    for label, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        E = model.encode(sub_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model; gc.collect(); torch.cuda.empty_cache()

        S = E @ E.T
        vals = S[np.triu_indices(E.shape[0], k=1)].astype(np.float64)
        mu, sig = float(np.mean(vals)), float(np.std(vals))
        z = (vals - mu) / max(sig, 1e-12)
        g1 = float(np.mean(z ** 3))
        g2 = float(np.mean(z ** 4) - 3.0)

        e_g, e_s, e_f = [], [], []
        for r in src[label]["by_N"]:
            N = int(r["N"]); obs = float(r["mean_M_N"])
            zg = z_by_N[N]
            e_g.append((obs - _cf_emax(zg, mu, sig, 0.0, 0.0)) ** 2)
            e_s.append((obs - _cf_emax(zg, mu, sig, g1, 0.0)) ** 2)
            e_f.append((obs - _cf_emax(zg, mu, sig, g1, g2)) ** 2)
        rg, rs, rf = float(np.sqrt(np.mean(e_g))), float(np.sqrt(np.mean(e_s))), float(np.sqrt(np.mean(e_f)))
        row = {
            "encoder": label,
            "dim": int(src[label]["dim"]),
            "skewness": round(g1, 4),
            "excess_kurtosis": round(g2, 4),
            "gauss_rmse": round(rg, 5),
            "cf_skew_only_rmse": round(rs, 5),
            "cf_full_rmse": round(rf, 5),
            "cf_skew_reduction_pct": round((1.0 - rs / rg) * 100.0, 2),
            "cf_full_reduction_pct": round((1.0 - rf / rg) * 100.0, 2),
        }
        rows.append(row)
        print(
            f"[#14C {label:<10s} d={row['dim']}] skew={g1:+.3f} kurt={g2:+.3f} | "
            f"gauss={rg:.5f} -> cf_skew={rs:.5f} (-{row['cf_skew_reduction_pct']:.1f}%) -> "
            f"cf_full={rf:.5f} (-{row['cf_full_reduction_pct']:.1f}%)",
            flush=True,
        )

    mg = float(np.mean([r["gauss_rmse"] for r in rows]))
    ms = float(np.mean([r["cf_skew_only_rmse"] for r in rows]))
    mf = float(np.mean([r["cf_full_rmse"] for r in rows]))
    payload: Dict[str, Any] = {
        "round": "238_part4_cf_scidocs_rep",
        "commit": _git_head(),
        "review_commit": "6dd414f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round238_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs_10k",
        "mean_gauss_rmse": round(mg, 5),
        "mean_cf_skew_only_rmse": round(ms, 5),
        "mean_cf_full_rmse": round(mf, 5),
        "mean_cf_full_reduction_pct": round((1.0 - mf / mg) * 100.0, 2),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R238p4 ok=True mean_gauss={mg:.5f} -> cf_skew={ms:.5f} -> cf_full={mf:.5f} (-{payload['mean_cf_full_reduction_pct']:.1f}%)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
