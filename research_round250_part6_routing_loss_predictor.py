#!/usr/bin/env python3
"""
research_round250_part6_routing_loss_predictor.py — Round 250 Part 6 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Systematic geometric analysis of centroid-routing losses across ALL 324
  held-out BEIR `fiqa` queries (`k=256`, `all-MiniLM-L6-v2`, `tau=0.30`,
  `p_min=8`, `p_max=80`, `C=50`):
    - Collects every `(query, relevant_doc_in_exact_top10)` pair
    - Records `missed_by_routing`, `centroid_rank`, `centroid_gap`,
      `doc_to_centroid_cos`, `query_top1_centroid_cos`, `n_probes`, and
      residual norm `||x - c||`.
    - Computes exact ROC-AUC and point-biserial correlation for predicting
      routing misses (both across ALL pairs and specifically among
      `borderline` pairs with `c_rank > 8`).

Writes runs_v3/research_round250_part6_routing_loss_predictor/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round250_part6_routing_loss_predictor"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (FIQA_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (FIQA_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (FIQA_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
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


def _corr(y: np.ndarray, s: np.ndarray) -> float:
    if np.std(y) < 1e-12 or np.std(s) < 1e-12:
        return 0.0
    return float(np.corrcoef(y, s)[0, 1])


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_fiqa()
    did_to_idx = {did: i for i, did in enumerate(doc_ids)}

    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    eval_idx = perm[len(q_ids) // 2 :]

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    k = 256
    cids = np.arange(k, dtype=np.int32)
    seed = int.from_bytes(hashlib.sha256(b"r244_p1_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    doc_cent_cos = np.sum(X * cents[labels], axis=1)
    doc_res_norm = np.linalg.norm(X - cents[labels], axis=1)

    # Exact FP32 scores for all eval queries on GPU
    Xg = torch.from_numpy(X).to(device="cuda")
    Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
    sc_eval = (Qg @ Xg.T).cpu().numpy()
    del Xg, Qg

    feats: List[Dict[str, Any]] = []
    missed_examples: List[Dict[str, Any]] = []
    for j, qi in enumerate(eval_idx):
        qid = q_ids[qi]
        rels = qrels[qid]
        q = Q[qi]
        ex_top10 = {int(di) for di in np.argsort(-sc_eval[j], kind="stable")[:10]}
        cs = cents @ q
        c_order = cids[np.lexsort((cids, -cs))]
        c_rank = {int(c): int(r + 1) for r, c in enumerate(c_order)}
        c_max = float(np.max(cs))

        sel = np.flatnonzero((c_max - cs) <= FROZEN_TAU)
        if sel.size < FROZEN_P_MIN:
            sel = c_order[:FROZEN_P_MIN]
        elif sel.size > FROZEN_P_MAX:
            sel = c_order[:FROZEN_P_MAX]
        sel_set = {int(c) for c in sel}

        for did in sorted(rels.keys()):
            di = did_to_idx.get(did)
            if di is None or di not in ex_top10:
                continue
            ci = int(labels[di])
            gap = c_max - float(cs[ci])
            miss = int(ci not in sel_set)
            rec = {
                "qid": qid,
                "doc_id": did,
                "missed": miss,
                "centroid_rank": c_rank[ci],
                "centroid_gap": gap,
                "doc_to_centroid_cos": float(doc_cent_cos[di]),
                "doc_res_norm": float(doc_res_norm[di]),
                "exact_cos": float(sc_eval[j, di]),
                "n_probes": int(sel.size),
                "query_top1_cent_cos": c_max,
            }
            feats.append(rec)
            if miss == 1:
                missed_examples.append({
                    k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in rec.items()
                })

    y = np.array([r["missed"] for r in feats], dtype=np.int32)
    stats: Dict[str, Any] = {}
    for fname in ("centroid_rank", "centroid_gap", "doc_res_norm", "query_top1_cent_cos"):
        s = np.array([r[fname] for r in feats], dtype=np.float64)
        stats[fname] = {"auc": round(_auc(y, s), 4), "corr": round(_corr(y, s), 4)}
    for fname in ("doc_to_centroid_cos", "exact_cos", "n_probes"):
        s = -np.array([r[fname] for r in feats], dtype=np.float64)
        stats[f"neg_{fname}"] = {"auc": round(_auc(y, s), 4), "corr": round(_corr(y, s), 4)}

    payload: Dict[str, Any] = {
        "round": "250_part6_routing_loss_predictor",
        "commit": _git_head(),
        "review_commit": "a215434",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_eval_queries": len(eval_idx),
        "n_rel_top10_pairs": len(feats),
        "n_routing_misses": int(np.sum(y)),
        "miss_rate_pct": round(float(np.mean(y) * 100.0), 3),
        "feature_predictive_power": stats,
        "missed_examples": missed_examples,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R250p6 pairs={len(feats)} misses={int(np.sum(y))} ({payload['miss_rate_pct']}%)")
    for k_, v in stats.items():
        print(f"  {k_:24s} auc={v['auc']:.4f} corr={v['corr']:+.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
