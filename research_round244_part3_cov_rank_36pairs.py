#!/usr/bin/env python3
"""
research_round244_part3_cov_rank_36pairs.py — Round 244 Part 3 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly executes review bbf93ec's #1 mathematical recommendation:
    Computes exact spectral effective rank across ALL 36 pairs (9 corpora
    x 4 cached encoders):
      - `d_eff_cov`: centered covariance participation rank
            (tr C)^2 / tr(C^2),  C = (1/N) sum (x_i - xbar)(x_i - xbar)^T
      - `d_eff_unc`: uncentered second-moment participation rank
            (tr G)^2 / tr(G^2),  G = (1/N) sum x_i x_i^T
      - `mean_norm_sq`: ||xbar||^2 (exact theoretical anisotropy)
      - `inv_mu_sq`: 1 / mu_cos^2
      - `d_proxy`: 1 / (mu_cos^2 + sigma_cos^2)
    Runs BOTH full-sample within-corpus correlation AND exact
    leave-one-encoder-out correlation (specifically testing MiniLM-L6
    exclusion from review bbf93ec!).

Writes runs_v3/research_round244_part3_cov_rank_36pairs/results.json and MANIFEST.sha256.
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
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round244_part3_cov_rank_36pairs"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
SRC_36 = REPO_ROOT / "runs_v3" / "research_round242_part3_evt_36pairs" / "results.json"

ENCODERS: Dict[str, Tuple[str, int]] = {
    "minilm_l6": ("models--sentence-transformers--all-MiniLM-L6-v2", 64),
    "bge_small": ("models--BAAI--bge-small-en-v1.5", 64),
    "e5_small": ("models--intfloat--e5-small-v2", 64),
    "bge_base": ("models--BAAI--bge-base-en-v1.5", 32),
}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_sample(corpus: str, cap: int = 2000) -> List[str]:
    rng = np.random.default_rng(_det_seed(f"r244_p3_{corpus}_{cap}"))
    texts: List[str] = []
    seen = 0
    with (BEIR_DIR / corpus / "corpus.jsonl").open("r", encoding="utf-8") as f:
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


def _center_by(x: np.ndarray, groups: List[str]) -> np.ndarray:
    out = x.copy()
    for g in sorted(set(groups)):
        m = np.array([gi == g for gi in groups])
        out[m] -= float(np.mean(x[m]))
    return out


def _within_corpus_r(x: np.ndarray, y: np.ndarray, corpora: List[str], mask: np.ndarray) -> float:
    cs = [c for c, m in zip(corpora, mask) if m]
    xc = _center_by(x[mask], cs)
    yc = _center_by(y[mask], cs)
    return float(np.corrcoef(xc, yc)[0, 1])


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs: List[Dict[str, Any]] = json.loads(SRC_36.read_text())["pairs"]
    corpora_list = sorted(set(str(p["corpus"]) for p in pairs))
    texts_by_corpus = {c: _load_sample(c, cap=2000) for c in corpora_list}

    # Compute exact spectral ranks for each (corpus, encoder)
    spec: Dict[Tuple[str, str], Dict[str, float]] = {}
    for enc, (rel, bs) in ENCODERS.items():
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        for corpus in corpora_list:
            E = model.encode(
                texts_by_corpus[corpus], batch_size=bs, normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            ).astype(np.float64)
            N = float(E.shape[0])
            xbar = np.mean(E, axis=0)
            Ec = E - xbar[None, :]
            # Compute traces via Gram matrices / cov cleanly in float64
            C = (Ec.T @ Ec) / N
            G = (E.T @ E) / N
            tr_c = float(np.trace(C))
            tr_c2 = float(np.sum(C * C))
            tr_g = float(np.trace(G))
            tr_g2 = float(np.sum(G * G))
            spec[(corpus, enc)] = {
                "d_eff_cov": round((tr_c * tr_c) / max(tr_c2, 1e-18), 4),
                "d_eff_unc": round((tr_g * tr_g) / max(tr_g2, 1e-18), 4),
                "mean_norm_sq": round(float(np.dot(xbar, xbar)), 6),
                "tr_cov": round(tr_c, 6),
            }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    enriched: List[Dict[str, Any]] = []
    for p in pairs:
        c, e = str(p["corpus"]), str(p["encoder"])
        sp = spec[(c, e)]
        enriched.append({**p, **sp})

    corpora = [str(p["corpus"]) for p in enriched]
    encoders = [str(p["encoder"]) for p in enriched]
    rg = np.array([float(p["rmse"]["gaussian"]) for p in enriched])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in enriched])
    y = rg - rm

    mu = np.array([float(p["mu_cos"]) for p in enriched])
    sig = np.array([float(p["sigma_cos"]) for p in enriched])
    feats = {
        "d_eff_cov": np.array([float(p["d_eff_cov"]) for p in enriched]),
        "d_eff_unc": np.array([float(p["d_eff_unc"]) for p in enriched]),
        "mean_norm_sq": np.array([float(p["mean_norm_sq"]) for p in enriched]),
        "inv_mu_sq": 1.0 / np.maximum(mu * mu, 1e-6),
        "d_proxy": 1.0 / np.maximum(mu * mu + sig * sig, 1e-8),
    }

    summary: Dict[str, Any] = {}
    all_mask = np.ones(len(enriched), dtype=bool)
    for fname, vec in feats.items():
        excl = {}
        for drop_e in sorted(ENCODERS.keys()):
            mk = np.array([e != drop_e for e in encoders])
            excl[f"excl_{drop_e}"] = round(_within_corpus_r(vec, y, corpora, mk), 4)
        summary[fname] = {
            "within_corpus_r_all": round(_within_corpus_r(vec, y, corpora, all_mask), 4),
            "leave_one_encoder_out_r": excl,
        }

    payload: Dict[str, Any] = {
        "round": "244_part3_cov_rank_36pairs",
        "commit": _git_head(),
        "review_commit": "bbf93ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_36),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pairs": len(enriched),
        "summary": summary,
        "pairs": enriched,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R244p3 ok=True elapsed={payload['elapsed_s']}s")
    print(f"  {'feature':14s} {'all':>8s} {'ex_minilm':>10s} {'ex_bge_s':>9s} {'ex_e5_s':>9s} {'ex_bge_b':>9s}")
    for fname, s in summary.items():
        le = s["leave_one_encoder_out_r"]
        print(f"  {fname:14s} {s['within_corpus_r_all']:+8.4f} {le['excl_minilm_l6']:+10.4f} {le['excl_bge_small']:+9.4f} {le['excl_e5_small']:+9.4f} {le['excl_bge_base']:+9.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
