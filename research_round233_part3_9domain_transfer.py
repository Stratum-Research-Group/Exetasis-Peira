#!/usr/bin/env python3
"""
research_round233_part3_9domain_transfer.py — Round 233 Part 3 (#14)
referencing frozen `round233_worker.py` (`e0d33cbb6bf1...`):
  Expands Round 231's strict both-role exclusion cross-domain transfer from
  6 BEIR domains (30 pairs) to ALL 9 cached BEIR domains (72 ordered pairs,
  144 strict OOS predictions), retaining `arguana` in the primary analysis:
    `fiqa`, `scifact`, `nfcorpus`, `arguana`, `trec-covid`, `scidocs`,
    `quora`, `webis-touche2020`, `climate-fever`
  Uses deterministic SHA-256 reservoir sampling seeds (#11) and compares:
    - Constant training-mean baseline
    - nn_src only
    - nn_dst only
    - nn_src + nn_dst
    - lid_src only (Levina-Bickel k=20 local intrinsic dimensionality)
    - nn_src + lid_src
  Also reports paired domain-level win count (out of 9 domains).

Writes runs_v3/research_round233_part3_9domain_transfer/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round233_part3_9domain_transfer"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "exetasis_data"
    / "hf_cache"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
DOMAINS = (
    "fiqa",
    "scifact",
    "nfcorpus",
    "arguana",
    "trec-covid",
    "scidocs",
    "quora",
    "webis-touche2020",
    "climate-fever",
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"r233_9dom:{name}".encode("utf-8")).digest()[:4], "big")


def _load_domain_texts(name: str, cap: int = 2000) -> tuple[List[str], int]:
    seed = _det_seed(name)
    rng = np.random.default_rng(seed)
    texts: List[str] = []
    seen = 0
    with (BEIR_DIR / name / "corpus.jsonl").open("r", encoding="utf-8") as f:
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
    return texts, seed


def _median_lid(S_in: np.ndarray, k: int = 20) -> float:
    """Levina-Bickel MLE local intrinsic dimensionality from cosine similarity matrix."""
    # Convert cosine similarity to Euclidean distance on unit sphere: d = sqrt(max(0, 2 - 2*s))
    top_k = np.sort(S_in, axis=1)[:, -k:]  # ascending similarity => descending distance
    dists = np.sqrt(np.maximum(2.0 - 2.0 * top_k.astype(np.float64), 1e-12))
    r_k = dists[:, 0:1]  # largest distance = k-th nearest neighbor
    ratios = np.clip(dists[:, 1:] / np.maximum(r_k, 1e-12), 1e-9, 1.0 - 1e-9)
    denom = -np.mean(np.log(ratios), axis=1)
    lids = 1.0 / np.maximum(denom, 1e-9)
    return float(np.median(lids))


def _eval_cv(
    pairs: List[Dict[str, Any]],
    hold_fn: Callable[[Dict[str, Any], str], bool],
    feat_fn: Callable[[Dict[str, Any]], List[float]],
) -> Dict[str, Any]:
    errs_base, errs_pred, ys, yhats, ybars = [], [], [], [], []
    domains_improved = 0
    per_domain: Dict[str, Dict[str, float]] = {}
    for hold in DOMAINS:
        tr = [p for p in pairs if not hold_fn(p, hold)]
        te = [p for p in pairs if hold_fn(p, hold)]
        y_tr = np.array([p["M_ab"] for p in tr], dtype=np.float64)
        y_te = np.array([p["M_ab"] for p in te], dtype=np.float64)
        y_bar = float(np.mean(y_tr))
        X_tr = np.array([[1.0] + feat_fn(p) for p in tr], dtype=np.float64)
        X_te = np.array([[1.0] + feat_fn(p) for p in te], dtype=np.float64)
        w = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
        yh = X_te @ w
        eb = np.abs(y_te - y_bar)
        ep = np.abs(y_te - yh)
        errs_base.extend(eb.tolist())
        errs_pred.extend(ep.tolist())
        ys.extend(y_te.tolist())
        yhats.extend(yh.tolist())
        ybars.extend([y_bar] * len(y_te))
        mb = float(np.mean(eb))
        mp = float(np.mean(ep))
        if mp < mb:
            domains_improved += 1
        per_domain[hold] = {
            "n_train": len(tr),
            "n_test": len(te),
            "mae_base": round(mb, 6),
            "mae_pred": round(mp, 6),
        }
    ys_a, yh_a, yb_a = np.array(ys), np.array(yhats), np.array(ybars)
    mae_base = float(np.mean(errs_base))
    mae_pred = float(np.mean(errs_pred))
    ss_base = float(np.sum((ys_a - yb_a) ** 2))
    r2 = (1.0 - float(np.sum((ys_a - yh_a) ** 2)) / ss_base) if ss_base > 0 else 0.0
    return {
        "n_oos_predictions": len(ys),
        "mae_baseline": round(mae_base, 6),
        "mae_model": round(mae_pred, 6),
        "mae_reduction_pct": round((mae_base - mae_pred) / mae_base * 100.0, 2),
        "oos_r2": round(r2, 5),
        "domains_improved": f"{domains_improved}/{len(DOMAINS)}",
        "beats_baseline": bool(mae_pred < mae_base),
        "per_held_out_domain": per_domain,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    embs: Dict[str, np.ndarray] = {}
    nn_within: Dict[str, float] = {}
    lid_within: Dict[str, float] = {}
    seeds: Dict[str, int] = {}

    for dom in DOMAINS:
        txts, seed = _load_domain_texts(dom, cap=2000)
        seeds[dom] = seed
        E = model.encode(txts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        embs[dom] = E
        S_in = E @ E.T
        np.fill_diagonal(S_in, -2.0)
        nn_within[dom] = float(np.mean(np.max(S_in, axis=1)))
        lid_within[dom] = _median_lid(S_in, k=20)
        print(f"[#14] {dom:<18s} seed={seed} nn={nn_within[dom]:.5f} lid={lid_within[dom]:.2f}", flush=True)

    pairs: List[Dict[str, Any]] = []
    for a in DOMAINS:
        for b in DOMAINS:
            if a == b:
                continue
            M_ab = float(np.mean(np.max(embs[a] @ embs[b].T, axis=1)))
            pairs.append({
                "src": a, "dst": b,
                "nn_src": nn_within[a], "nn_dst": nn_within[b],
                "lid_src": lid_within[a],
                "M_ab": M_ab,
            })

    strict = lambda p, h: (p["src"] == h or p["dst"] == h)
    models = {
        "nn_src_only": _eval_cv(pairs, strict, lambda p: [p["nn_src"]]),
        "nn_dst_only": _eval_cv(pairs, strict, lambda p: [p["nn_dst"]]),
        "nn_src_and_dst": _eval_cv(pairs, strict, lambda p: [p["nn_src"], p["nn_dst"]]),
        "lid_src_only": _eval_cv(pairs, strict, lambda p: [p["lid_src"]]),
        "nn_src_and_lid_src": _eval_cv(pairs, strict, lambda p: [p["nn_src"], p["lid_src"]]),
    }

    for k_m, v in models.items():
        print(
            f"[#14 strict 9dom] {k_m:<20s} mae={v['mae_model']:.6f} (base={v['mae_baseline']:.6f}) "
            f"red={v['mae_reduction_pct']:+.2f}% r2={v['oos_r2']:+.5f} wins={v['domains_improved']}",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "233_part3_9domain_transfer",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round233_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "domains": list(DOMAINS),
        "n_ordered_pairs": len(pairs),
        "deterministic_sha256_seeds": seeds,
        "domain_stats": {
            d: {"nn_within": round(nn_within[d], 5), "lid_median_k20": round(lid_within[d], 3)}
            for d in DOMAINS
        },
        "strict_both_roles_excluded": models,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R233p3 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
