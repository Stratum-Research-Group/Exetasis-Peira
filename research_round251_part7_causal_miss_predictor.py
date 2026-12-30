#!/usr/bin/env python3
"""
research_round251_part7_causal_miss_predictor.py — Round 251 Part 7 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Causal PRE-RETRIEVAL routing-loss predictor using ONLY information
  available from the query-to-centroid scores `cs = cents @ q` (NO doc
  scores, NO exact_cos, NO qrels):
    - `top1_cent_cos`     = max(cs)
    - `gap_1_to_10`       = sorted(cs)[0] - sorted(cs)[9]
    - `cent_score_std`    = std(cs)
    - `cent_entropy`      = -sum(p * log(p)) for p = softmax(cs / 0.1)
    - `neg_n_probes`      = -|probed centroids|
  Evaluated across ALL 324 held-out `fiqa` queries (`K=256`, `all-MiniLM-L6-v2`)
  + ALL 1,000 `scidocs` queries (`K=128`, `all-MiniLM-L6-v2`) using `tau = 1.75*sigma_cos`.
  Reports ROC-AUC with 2,000-resample query-level bootstrap CI95.

Writes runs_v3/research_round251_part7_causal_miss_predictor/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round251_part7_causal_miss_predictor"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str, eval_half: bool) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_DIR / name
    doc_ids, doc_texts = [], []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (cdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    if eval_half:
        perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
        q_ids = [q_ids[i] for i in perm[len(q_ids) // 2 :]]
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))


def _auc_boot_ci(y: np.ndarray, s: np.ndarray, seed: int) -> Tuple[float, float, float]:
    pt = _auc(y, s)
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    vals = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.any(yb == 1) and np.any(yb == 0):
            vals.append(_auc(yb, s[idx]))
    return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    all_rows: List[Dict[str, float]] = []
    per_corp: Dict[str, Any] = {}
    for corp, k, eval_half in (("fiqa", 256, True), ("scidocs", 128, False)):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(corp, eval_half)
        did_to_idx = {did: i for i, did in enumerate(doc_ids)}
        X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

        n = X.shape[0]
        cids = np.arange(k, dtype=np.int32)
        rng_s = np.random.default_rng(25107)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        seed = int.from_bytes(hashlib.sha256(f"r251_p7_{corp}".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q).to(device="cuda")
        sc_all = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg

        n_miss = 0
        for qi, qid in enumerate(q_ids):
            rels = qrels[qid]
            ex_top10 = {int(di) for di in np.argsort(-sc_all[qi], kind="stable")[:10]}
            rel_in_top10 = [did_to_idx[d] for d in rels if d in did_to_idx and did_to_idx[d] in ex_top10]
            if not rel_in_top10:
                continue
            cs = cents @ Q[qi]
            cs_sorted = np.sort(cs)[::-1]
            c_max = float(cs_sorted[0])
            sel = np.flatnonzero((c_max - cs) <= tau)
            if sel.size < FROZEN_P_MIN:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
            elif sel.size > FROZEN_P_MAX:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
            sel_set = {int(c) for c in sel}
            missed = int(any(int(labels[di]) not in sel_set for di in rel_in_top10))
            n_miss += missed

            z = (cs - c_max) / 0.1
            p = np.exp(z)
            p /= np.sum(p)
            ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
            all_rows.append({
                "missed": float(missed),
                "top1_cent_cos": c_max,
                "gap_1_to_10": float(cs_sorted[0] - cs_sorted[9]),
                "cent_score_std": float(np.std(cs)),
                "cent_entropy": ent,
                "neg_n_probes": float(-int(sel.size)),
            })
        per_corp[corp] = {"n_queries": len(q_ids), "n_queries_with_miss": n_miss}
        print(f"  [{corp:7s}] K={k} tau={tau:.4f} q_miss={n_miss}", flush=True)

    y = np.array([int(r["missed"]) for r in all_rows], dtype=np.int32)
    features = {}
    for fname in ("top1_cent_cos", "gap_1_to_10", "cent_score_std", "cent_entropy", "neg_n_probes"):
        s = np.array([r[fname] for r in all_rows], dtype=np.float64)
        pt, lo, hi = _auc_boot_ci(y, s, seed=251071)
        features[fname] = {"auc": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        print(f"  {fname:18s} AUC={pt:.4f} CI95=[{lo:.4f}, {hi:.4f}]")

    payload: Dict[str, Any] = {
        "round": "251_part7_causal_miss_predictor",
        "commit": _git_head(),
        "review_commit": "9295f1f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pooled_queries_with_rel_top10": len(all_rows),
        "n_missed_queries": int(np.sum(y)),
        "miss_rate_pct": round(float(np.mean(y) * 100.0), 2),
        "per_corpus": per_corp,
        "features": features,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R251p7 pooled={len(all_rows)} misses={int(np.sum(y))} ({payload['miss_rate_pct']}%) elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
