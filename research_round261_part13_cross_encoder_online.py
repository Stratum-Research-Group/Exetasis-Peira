#!/usr/bin/env python3
"""
research_round261_part13_cross_encoder_online.py — Round 261 Part 13 (#36)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch D item #36 from review c1fd54b:
  Cross-encoder online routing replication on real BEIR `scifact` (`5,183` docs,
  test queries) across two distinct architectures:
    - `intfloat/e5-small-v2` (384-d, high mean cosine)
    - `BAAI/bge-base-en-v1.5` (768-d, wider dimensionality)
  Evaluates `K=64, p=16` vs `K=128, p=32` (matched `25%` probe fraction) across
  3 independent spherical k-means builds per encoder, with centroid scoring and
  ordering inside the online timer. Reports `p50`, `p99`, `recall@10`,
  `mean_cos`, `list_cv`, and `mean_bytes_mb`.

Writes runs_v3/research_round261_part13_cross_encoder_online/results.json
and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part13_cross_encoder_online"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

SEEDS = [261131, 261132, 261133]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scifact() -> Tuple[List[str], List[str]]:
    doc_texts: List[str] = []
    with (CORPUS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (CORPUS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    q_ids = set()
    with (CORPUS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and float(parts[2]) > 0 and parts[0] in q_all:
                q_ids.add(parts[0])
    q_texts = [q_all[q] for q in sorted(q_ids)]
    return doc_texts, q_texts


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 8) -> Tuple[np.ndarray, List[np.ndarray], float]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    Xg = torch.from_numpy(X).to(device="cuda")
    Cg = torch.from_numpy(cents).to(device="cuda")
    for _ in range(iters):
        labels = torch.argmax(Xg @ Cg.T, dim=1)
        new_C = torch.zeros_like(Cg)
        new_C.index_add_(0, labels, Xg)
        norms = torch.norm(new_C, dim=1, keepdim=True)
        empty = (norms.squeeze(1) < 1e-8)
        if empty.any():
            new_C[empty] = Cg[empty]
            norms = torch.norm(new_C, dim=1, keepdim=True)
        Cg = new_C / norms
    labels_np = torch.argmax(Xg @ Cg.T, dim=1).cpu().numpy()
    cents_np = Cg.cpu().numpy().astype(np.float32)
    lists = [np.where(labels_np == c)[0].astype(np.int32) for c in range(k)]
    sizes = np.array([len(lst) for lst in lists], dtype=np.float64)
    list_cv = float(np.std(sizes) / max(np.mean(sizes), 1e-9))
    return cents_np, lists, list_cv


def _eval_online(
    D: np.ndarray, Q: np.ndarray, cents: np.ndarray, lists: List[np.ndarray], p: int, exact_top10: np.ndarray
) -> Dict[str, Any]:
    lats = []
    scans = []
    hits = 0
    for i in range(Q.shape[0]):
        q = Q[i]
        t0 = time.perf_counter()
        cs = cents @ q
        top_c = np.argpartition(-cs, p)[:p]
        cand = np.concatenate([lists[int(c)] for c in top_c])
        sc = D[cand] @ q
        top10 = cand[np.argpartition(-sc, min(10, len(sc) - 1))[:10]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        scans.append(len(cand))
        hits += len(set(top10.tolist()) & set(exact_top10[i].tolist()))
    la = np.array(lats)
    mean_rows = float(np.mean(scans))
    return {
        "p50_ms": round(float(np.percentile(la, 50)), 3),
        "p99_ms": round(float(np.percentile(la, 99)), 3),
        "mean_scanned_rows": round(mean_rows, 1),
        "mean_bytes_mb": round(mean_rows * D.shape[1] * 4 / 1e6, 3),
        "recall_at_10_pct": round(100.0 * hits / (Q.shape[0] * 10.0), 2),
    }


def _run_encoder(
    label: str, hub_name: str, q_prefix: str, d_prefix: str, doc_texts: List[str], q_texts: List[str]
) -> Dict[str, Any]:
    snap = sorted((HUB / hub_name / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    d_in = [d_prefix + t for t in doc_texts] if d_prefix else doc_texts
    q_in = [q_prefix + t for t in q_texts] if q_prefix else q_texts
    D = model.encode(d_in, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_in, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    mean_cos = float(np.mean(Q @ D[:1000].T))
    exact_top10 = np.argsort(-(Q @ D.T), axis=1)[:, :10]

    seed_rows = []
    for seed in SEEDS:
        c64, l64, cv64 = _spherical_kmeans(D, 64, seed)
        c128, l128, cv128 = _spherical_kmeans(D, 128, seed + 100)
        r64 = _eval_online(D, Q, c64, l64, 16, exact_top10)
        r128 = _eval_online(D, Q, c128, l128, 32, exact_top10)
        seed_rows.append({
            "seed": seed,
            "list_cv_k64": round(cv64, 4),
            "list_cv_k128": round(cv128, 4),
            "k64_p16": r64,
            "k128_p32": r128,
            "delta_p50_k128_minus_k64": round(r128["p50_ms"] - r64["p50_ms"], 3),
            "delta_recall_k128_minus_k64": round(r128["recall_at_10_pct"] - r64["recall_at_10_pct"], 2),
        })

    return {
        "encoder": label,
        "dim": int(D.shape[1]),
        "n_docs": int(D.shape[0]),
        "n_queries": int(Q.shape[0]),
        "mean_cos": round(mean_cos, 4),
        "mean_delta_p50_k128_minus_k64": round(float(np.mean([r["delta_p50_k128_minus_k64"] for r in seed_rows])), 3),
        "mean_delta_recall_k128_minus_k64": round(float(np.mean([r["delta_recall_k128_minus_k64"] for r in seed_rows])), 2),
        "mean_recall_k64": round(float(np.mean([r["k64_p16"]["recall_at_10_pct"] for r in seed_rows])), 2),
        "mean_recall_k128": round(float(np.mean([r["k128_p32"]["recall_at_10_pct"] for r in seed_rows])), 2),
        "seeds": seed_rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_texts, q_texts = _load_scifact()

    e5_res = _run_encoder("e5-small-v2", "models--intfloat--e5-small-v2", "query: ", "passage: ", doc_texts, q_texts)
    bge_res = _run_encoder("bge-base-en-v1.5", "models--BAAI--bge-base-en-v1.5", "", "", doc_texts, q_texts)

    out = {
        "round": "261_part13_cross_encoder_online",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "beir_scifact_test",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "encoders": [e5_res, bge_res],
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
