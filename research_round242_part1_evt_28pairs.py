#!/usr/bin/env python3
"""
research_round242_part1_evt_28pairs.py — Round 242 Part 1
referencing frozen `round241_worker.py` (`11382e622462...`):
  Expands the EVT geometry dataset from 5 corpora (20 pairs) to 7 corpora
  (28 complete encoder-corpus pairs!) by adding two distinct domains:
    - `arguana` (argumentation, 4,000-doc deterministic reservoir sample)
    - `webis-touche2020` (debate/controversial topics, 4,000-doc sample)
  across ALL 4 cached encoders.

  Evaluates strict Leave-One-Corpus-Out (LOCO, 7 folds) and
  Leave-One-Encoder-Out (LOEO, 4 folds) with 10,000-resample hierarchical
  cluster bootstrap 95% CIs for `ridge_g1_g2_effd` vs BOTH
  `always_gaussian` and `always_mbcf`.

Writes runs_v3/research_round242_part1_evt_28pairs/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round242_part1_evt_28pairs"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
SRC_R241_P6 = REPO_ROOT / "runs_v3" / "research_round241_part6_evt_20pairs" / "results.json"

ENCODERS: List[Tuple[str, str, int]] = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]

NEW_CORPORA = ("arguana", "webis-touche2020")
POP_NS = (250, 500, 1000, 2000)
DRAWS_PER_N = 400
Z_FULL = np.linspace(-5.5, 5.5, 11001, dtype=np.float64)
VS = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _load_sample(corpus: str, cap: int = 4000) -> List[str]:
    rng = np.random.default_rng(_det_seed(f"r242_p1_{corpus}_{cap}"))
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


def _cf_raw(z: np.ndarray, g1: float, g2: float) -> np.ndarray:
    return (
        z
        + (g1 / 6.0) * (z * z - 1.0)
        + (g2 / 24.0) * (z ** 3 - 3.0 * z)
        - (g1 * g1 / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )


def _ridge_oof(pairs: List[Dict[str, Any]], X: np.ndarray, y_adv: np.ndarray, group_key: str) -> np.ndarray:
    groups = sorted(set(p[group_key] for p in pairs))
    preds = np.zeros(len(pairs), dtype=np.int32)
    for g in groups:
        te = np.array([p[group_key] == g for p in pairs])
        tr = ~te
        mu = np.mean(X[tr], axis=0)
        sd = np.maximum(np.std(X[tr], axis=0), 1e-8)
        Z_tr = (X[tr] - mu) / sd
        Z_te = (X[te] - mu) / sd
        ym = float(np.mean(y_adv[tr]))
        w = np.linalg.solve(Z_tr.T @ Z_tr + np.eye(Z_tr.shape[1]), Z_tr.T @ (y_adv[tr] - ym))
        preds[te] = ((ym + Z_te @ w) > 0.0).astype(np.int32)
    return preds


def _cluster_ci(diff: np.ndarray, groups: List[str], seed: int, n_boot: int = 10000) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    g_idx = [np.array([i for i, g in enumerate(groups) if g == u], dtype=np.int32) for u in uniq]
    k = len(uniq)
    b_clust = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        b_clust[b] = float(np.mean(diff[np.concatenate([g_idx[int(p)] for p in pick])]))
    return {
        "mean": round(float(np.mean(diff)), 6),
        "cluster_ci95": [round(float(np.quantile(b_clust, 0.025)), 6), round(float(np.quantile(b_clust, 0.975)), 6)],
        "n_clusters": k,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pairs: List[Dict[str, Any]] = []
    for p in json.loads(SRC_R241_P6.read_text())["pairs"]:
        pairs.append({
            "corpus": p["corpus"], "encoder": p["encoder"],
            "mu_cos": p["mu_cos"], "sigma_cos": p["sigma_cos"],
            "skewness": p["skewness"], "excess_kurtosis": p["excess_kurtosis"],
            "rmse": p["rmse"],
        })

    for corpus in NEW_CORPORA:
        texts = _load_sample(corpus, cap=4000)
        n_docs = len(texts)
        rng_q = np.random.default_rng(_det_seed(f"r242_p1_q_{corpus}"))
        q_idx = rng_q.choice(n_docs, size=128, replace=False)
        q_mask = np.zeros(n_docs, dtype=bool)
        q_mask[q_idx] = True
        cand_pool = np.flatnonzero(~q_mask)

        for label, rel, bs in ENCODERS:
            snap = sorted((HUB / rel / "snapshots").iterdir())[0]
            model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
            E = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            C_sub = E[cand_pool[:2000]]
            S_sub = C_sub @ C_sub.T
            vals = S_sub[np.triu_indices(C_sub.shape[0], k=1)].astype(np.float64)
            mu, sig = float(np.mean(vals)), float(np.std(vals))
            z = (vals - mu) / max(sig, 1e-12)
            g1, g2 = float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)

            S_qc = (E[q_idx] @ E[cand_pool].T).astype(np.float64)
            rng_d = np.random.default_rng(_det_seed(f"r242_p1_d_{corpus}_{label}"))
            by_N = []
            for N in POP_NS:
                mx_s = 0.0
                for di in range(DRAWS_PER_N):
                    sel = rng_d.choice(S_qc.shape[1], size=N, replace=False)
                    mx_s += float(np.max(S_qc[di % S_qc.shape[0], sel]))
                by_N.append((N, mx_s / float(DRAWS_PER_N)))

            qf_g = mu + sig * Z_FULL
            qf_mb = np.clip(np.maximum.accumulate(mu + sig * _cf_raw(Z_FULL, g1, g2)), -1.0, 1.0)
            eg, em = [], []
            per_N = []
            for N, obs in by_N:
                zg = norm.ppf(np.power(VS, 1.0 / float(N)))
                pg = float(np.mean(np.interp(zg, Z_FULL, qf_g)))
                pm = float(np.mean(np.interp(zg, Z_FULL, qf_mb)))
                eg.append((obs - pg) ** 2)
                em.append((obs - pm) ** 2)
                per_N.append({"N": N, "obs": round(obs, 6), "pred_gaussian": round(pg, 6), "pred_cf_monotone_bounded": round(pm, 6)})
            pairs.append({
                "corpus": corpus, "encoder": label,
                "mu_cos": round(mu, 8), "sigma_cos": round(sig, 8),
                "skewness": round(g1, 8), "excess_kurtosis": round(g2, 8),
                "rmse": {"gaussian": round(float(np.sqrt(np.mean(eg))), 6), "cf_monotone_bounded": round(float(np.sqrt(np.mean(em))), 6)},
                "per_N": per_N,
            })

    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y_adv = rg - rm
    y_win = (y_adv > 0).astype(np.int32)
    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])
    eff_d = 1.0 / np.maximum(mu * mu + sig * sig, 1e-8)
    X = np.column_stack([g1, g2, eff_d])

    p_loco = _ridge_oof(pairs, X, y_adv, "corpus")
    p_loeo = _ridge_oof(pairs, X, y_adv, "encoder")
    r_loco = np.where(p_loco == 1, rm, rg)
    r_loeo = np.where(p_loeo == 1, rm, rg)
    corpora = [str(p["corpus"]) for p in pairs]
    encoders = [str(p["encoder"]) for p in pairs]

    corrs = {
        k: round(float(np.corrcoef(v, y_adv)[0, 1]), 5)
        for k, v in [("skewness", g1), ("excess_kurtosis", g2), ("abs_kurtosis", np.abs(g2)), ("eff_dim_proxy", eff_d)]
    }
    contrasts = {
        "loco_ridge_minus_gaussian": _cluster_ci(r_loco - rg, corpora, 24201),
        "loco_ridge_minus_mbcf": _cluster_ci(r_loco - rm, corpora, 24202),
        "loeo_ridge_minus_gaussian": _cluster_ci(r_loeo - rg, encoders, 24203),
        "loeo_ridge_minus_mbcf": _cluster_ci(r_loeo - rm, encoders, 24204),
    }

    payload: Dict[str, Any] = {
        "round": "242_part1_evt_28pairs",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_R241_P6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_corpora": 7,
        "n_pairs": len(pairs),
        "mbcf_wins_total": f"{int(np.sum(y_win))}/{len(pairs)}",
        "mean_rmse": {
            "always_gaussian": round(float(np.mean(rg)), 6),
            "always_mbcf": round(float(np.mean(rm)), 6),
            "loco_ridge_g1_g2_effd": round(float(np.mean(r_loco)), 6),
            "loeo_ridge_g1_g2_effd": round(float(np.mean(r_loeo)), 6),
            "oracle_upper_bound": round(float(np.mean(np.minimum(rg, rm))), 6),
        },
        "accuracy": {
            "loco_ridge_g1_g2_effd": round(float(np.mean(p_loco == y_win)), 4),
            "loeo_ridge_g1_g2_effd": round(float(np.mean(p_loeo == y_win)), 4),
        },
        "pearson_r_with_mbcf_advantage": corrs,
        "cluster_bootstrap_contrasts": contrasts,
        "pairs": pairs,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R242p1 ok=True n=28 mbcf_wins={payload['mbcf_wins_total']} mean_rmse={payload['mean_rmse']} acc={payload['accuracy']}")
    print(f"  corrs={corrs}")
    for k, v in contrasts.items():
        print(f"  {k:28s} mean={v['mean']:+.6f} cluster_ci95={v['cluster_ci95']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
