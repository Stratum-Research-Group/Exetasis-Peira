#!/usr/bin/env python3
"""
research_round231_part4_compression_frontier.py — Round 231 Part 4 (#10)
referencing frozen `round231_worker.py` (`23750e37f3fc...`):
  Measures the physical compression-fidelity-retrieval frontier on the full
  judged BEIR `scifact` corpus (5,183 docs, 300 test queries with qrels)
  encoded with local MiniLM `all-MiniLM-L6-v2` across
  k in {32, 48, 64, 80, 96, 128, 256}:
    - Actual serialized NPZ bytes (raw uncompressed, raw compressed,
      and consolidated compressed including centroids C + int32 assignments A
      + int64 provenance P).
    - Semantic fidelity: mean centroid cosine, mean medoid cosine,
      mean L2 reconstruction error.
    - Judged retrieval quality: nDCG@10 and Recall@10 vs exact uncompressed
      embeddings, plus exact-vs-compressed retrieval retention ratio.
    - Also includes an exact k=N (no compression) row as baseline.

Writes runs_v3/research_round231_part4_compression_frontier/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round231_part4_compression_frontier"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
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
KS = (32, 48, 64, 80, 96, 128, 256)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scifact() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (SCIFACT_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)

    q_all: Dict[str, str] = {}
    with (SCIFACT_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])

    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        header = f.readline()
        _ = header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], float(parts[2])
            if score > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = score

    q_ids = sorted(qrels.keys())
    q_texts = [q_all[q] for q in q_ids]
    return doc_ids, doc_texts, q_ids, q_texts, qrels


def _eval_retrieval(
    scores: np.ndarray,
    doc_ids: List[str],
    q_ids: List[str],
    qrels: Dict[str, Dict[str, float]],
    k_top: int = 10,
) -> Tuple[float, float, np.ndarray]:
    """Deterministic tie-safe top-k evaluation returning (mean_ndcg, mean_recall, topk_idx)."""
    n_q = scores.shape[0]
    ndcgs = np.zeros(n_q, dtype=np.float64)
    recalls = np.zeros(n_q, dtype=np.float64)
    topk_all = np.empty((n_q, k_top), dtype=np.int32)
    doc_arr = doc_ids

    for i, qid in enumerate(q_ids):
        # Stable argsort on (-score) breaks ties by ascending global doc index
        order = np.argsort(-scores[i], kind="stable")[:k_top]
        topk_all[i] = order.astype(np.int32)
        rels = qrels[qid]
        dcg = 0.0
        hits = 0
        for rank, di in enumerate(order):
            g = rels.get(doc_arr[int(di)], 0.0)
            if g > 0:
                hits += 1
                dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
        ideal_gains = sorted(rels.values(), reverse=True)[:k_top]
        idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
        ndcgs[i] = dcg / idcg if idcg > 0 else 0.0
        recalls[i] = hits / float(len(rels)) if rels else 0.0
    return float(np.mean(ndcgs)), float(np.mean(recalls)), topk_all


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
    return cents.astype(np.float32), labels


def _medoid_cosine(X: np.ndarray, labels: np.ndarray, k: int) -> float:
    sims = np.empty(X.shape[0], dtype=np.float32)
    for c in range(k):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            continue
        Xc = X[idx]
        if idx.size == 1:
            sims[idx] = 1.0
            continue
        # Medoid = member with highest average cosine to other cluster members
        S = Xc @ Xc.T
        m_local = int(np.argmax(np.mean(S, axis=1)))
        sims[idx] = S[:, m_local]
    return float(np.mean(sims))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scifact()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    X = model.encode(
        doc_texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    Q = model.encode(
        q_texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    n, d = X.shape
    prov = np.arange(n, dtype=np.int64)

    buf_raw = io.BytesIO()
    np.savez(buf_raw, X=X)
    raw_uncomp_bytes = buf_raw.tell()

    buf_raw_c = io.BytesIO()
    np.savez_compressed(buf_raw_c, X=X)
    raw_comp_bytes = buf_raw_c.tell()

    S_exact = Q @ X.T
    ndcg_exact, rec_exact, topk_exact = _eval_retrieval(S_exact, doc_ids, q_ids, qrels, 10)
    print(
        f"[#10] EXACT n={n} q={len(q_ids)} raw_uncomp={raw_uncomp_bytes}B raw_comp={raw_comp_bytes}B "
        f"nDCG@10={ndcg_exact:.5f} Recall@10={rec_exact:.5f}",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    for k in KS:
        seed = int.from_bytes(hashlib.sha256(f"r231_p4_k={k}".encode("utf-8")).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, k, seed=seed, iters=15)
        X_hat = cents[labels]
        cent_cos = float(np.mean(np.sum(X * X_hat, axis=1)))
        med_cos = _medoid_cosine(X, labels, k)
        rmse = float(np.sqrt(np.mean(np.sum((X - X_hat) ** 2, axis=1))))

        buf_c = io.BytesIO()
        np.savez_compressed(buf_c, C=cents, A=labels, P=prov)
        comp_bytes = buf_c.tell()

        # Scores from centroid representation: S_hat[q, doc] = (Q @ C.T)[q, label[doc]]
        S_hat = (Q @ cents.T)[:, labels]
        ndcg_k, rec_k, topk_k = _eval_retrieval(S_hat, doc_ids, q_ids, qrels, 10)

        # Also measure cluster-expansion rerank? No — pure compressed centroid retrieval
        # (shows honest tradeoff with no raw-vector access!)
        row = {
            "k": k,
            "seed": seed,
            "consolidated_compressed_bytes": comp_bytes,
            "ratio_vs_raw_uncompressed": round(raw_uncomp_bytes / float(comp_bytes), 2),
            "ratio_vs_raw_compressed": round(raw_comp_bytes / float(comp_bytes), 2),
            "byte_reduction_vs_compressed_pct": round((1.0 - comp_bytes / float(raw_comp_bytes)) * 100.0, 2),
            "mean_centroid_cos": round(cent_cos, 5),
            "mean_medoid_cos": round(med_cos, 5),
            "mean_l2_err": round(rmse, 5),
            "ndcg_at_10": round(ndcg_k, 5),
            "recall_at_10": round(rec_k, 5),
            "ndcg_retention_pct": round(ndcg_k / ndcg_exact * 100.0, 2) if ndcg_exact > 0 else 0.0,
            "recall_retention_pct": round(rec_k / rec_exact * 100.0, 2) if rec_exact > 0 else 0.0,
        }
        rows.append(row)
        print(
            f"[#10] k={k:>3d} bytes={comp_bytes:>7d} ratio_comp={row['ratio_vs_raw_compressed']:>5.2f}x "
            f"cent={cent_cos:.4f} med={med_cos:.4f} "
            f"nDCG@10={ndcg_k:.4f} ({row['ndcg_retention_pct']:>5.1f}%) "
            f"Rec@10={rec_k:.4f} ({row['recall_retention_pct']:>5.1f}%)",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "231_part4_compression_frontier",
        "commit": _git_head(),
        "review_commit": "652023b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round231_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_scifact_full",
        "n_docs": n,
        "dim": d,
        "n_judged_test_queries": len(q_ids),
        "raw_uncompressed_bytes": raw_uncomp_bytes,
        "raw_compressed_bytes": raw_comp_bytes,
        "exact_baseline": {
            "ndcg_at_10": round(ndcg_exact, 5),
            "recall_at_10": round(rec_exact, 5),
        },
        "frontier": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R231p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
