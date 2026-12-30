#!/usr/bin/env python3
"""
research_round233_part2_hierarchical_residual.py — Round 233 Part 2 (#12)
referencing frozen `round233_worker.py` (`e0d33cbb6bf1...`):
  Tests hierarchical centroid routing + document-specific residuals
  x_i = c_{a(i)} + r_i on the full judged BEIR `scifact` corpus
  (5,183 docs, 300 test queries, MiniLM `all-MiniLM-L6-v2`, k=80 clusters):
    1. Centroid-only (no residual) — baseline collapse
    2. Centroid + packed 1-bit binary residual (reloaded from NPZ bytes)
    3. Centroid + packed 4-bit SQ4 residual (reloaded from NPZ bytes)
    4. Multi-centroid probing (n_probe in {4, 8, 16, 32}) + exact doc scoring
       (measures nDCG@10 retention AND fraction of corpus scored!)
    5. Multi-centroid probing (n_probe in {4, 8, 16}) + reloaded SQ4 residual

All quantized archives are serialized to physical NPZ bytes and scored
exclusively from the reloaded bytes (Round 232 #10 discipline).

Writes runs_v3/research_round233_part2_hierarchical_residual/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round233_part2_hierarchical_residual"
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
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], float(parts[2])
            if score > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = score
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _eval_retrieval(
    scores: np.ndarray,
    doc_ids: List[str],
    q_ids: List[str],
    qrels: Dict[str, Dict[str, float]],
    k_top: int = 10,
) -> Tuple[float, float, np.ndarray]:
    n_q = scores.shape[0]
    ndcgs = np.zeros(n_q, dtype=np.float64)
    recalls = np.zeros(n_q, dtype=np.float64)
    topk = np.empty((n_q, k_top), dtype=np.int32)
    for i, qid in enumerate(q_ids):
        order = np.argsort(-scores[i], kind="stable")[:k_top]
        topk[i] = order.astype(np.int32)
        rels = qrels[qid]
        dcg = 0.0
        hits = 0
        for rank, di in enumerate(order):
            g = rels.get(doc_ids[int(di)], 0.0)
            if g > 0:
                hits += 1
                dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
        ideal_gains = sorted(rels.values(), reverse=True)[:k_top]
        idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
        ndcgs[i] = dcg / idcg if idcg > 0 else 0.0
        recalls[i] = hits / float(len(rels)) if rels else 0.0
    return float(np.mean(ndcgs)), float(np.mean(recalls)), topk


def _serialize_npz(**arrays: Any) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scifact()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    prov = np.arange(n, dtype=np.int64)
    k = 80
    raw_comp_b = len(_serialize_npz(X=X, P=prov))

    S_exact = Q @ X.T
    ndcg_ex, rec_ex, topk_ex = _eval_retrieval(S_exact, doc_ids, q_ids, qrels, 10)

    seed = int.from_bytes(hashlib.sha256(b"r233_p2_k=80").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=15)
    R = X - cents[labels]  # document-specific residual vectors
    S_cent_q = Q @ cents.T  # (n_q, k)

    results: List[Dict[str, Any]] = []

    def _rec(name: str, archive_bytes: int, S: np.ndarray, extra: Dict[str, Any] | None = None) -> None:
        nd, rc, tk = _eval_retrieval(S, doc_ids, q_ids, qrels, 10)
        ov = float(np.mean([len(set(tk[i].tolist()) & set(topk_ex[i].tolist())) / 10.0 for i in range(len(q_ids))]))
        row: Dict[str, Any] = {
            "method": name,
            "archive_bytes": archive_bytes,
            "ratio_vs_raw_comp": round(raw_comp_b / float(archive_bytes), 2),
            "bytes_per_doc": round(archive_bytes / float(n), 2),
            "ndcg_at_10": round(nd, 5),
            "recall_at_10": round(rc, 5),
            "ndcg_retention_pct": round(nd / ndcg_ex * 100.0, 2),
            "recall_retention_pct": round(rc / rec_ex * 100.0, 2),
            "top10_overlap_pct": round(ov * 100.0, 2),
        }
        if extra:
            row.update(extra)
        results.append(row)
        print(
            f"[#12] {name:<24s} {archive_bytes:>8d}B ({row['ratio_vs_raw_comp']:>5.2f}x) "
            f"nDCG={nd:.5f} ({row['ndcg_retention_pct']:>5.1f}%) "
            f"Rec={rc:.5f} ({row['recall_retention_pct']:>5.1f}%) ov={row['top10_overlap_pct']:>5.1f}%",
            flush=True,
        )

    # 1. Centroid-only
    b_cent = _serialize_npz(C=cents.astype(np.float16), A=labels, P=prov)
    zc = np.load(io.BytesIO(b_cent))
    S_cent_only = (Q @ zc["C"].astype(np.float32).T)[:, zc["A"]]
    _rec("centroid_only_k80", len(b_cent), S_cent_only)

    # 2. Centroid + packed 1-bit binary residual (scaled by residual norm stored as fp16)
    r_norm = np.linalg.norm(R, axis=1).astype(np.float16)
    r_bits = np.packbits((R >= 0).astype(np.uint8), axis=1)
    b_rbq = _serialize_npz(C=cents.astype(np.float16), A=labels, B=r_bits, N=r_norm, P=prov)
    zrb = np.load(io.BytesIO(b_rbq))
    C_rb = zrb["C"].astype(np.float32)
    A_rb = zrb["A"]
    R_rb_hat = (
        (np.unpackbits(zrb["B"], axis=1)[:, :d].astype(np.float32) * 2.0 - 1.0)
        / math.sqrt(d)
    ) * zrb["N"].astype(np.float32)[:, None]
    X_rb_hat = C_rb[A_rb] + R_rb_hat
    S_rbq = Q @ X_rb_hat.T
    _rec("centroid_plus_bq_res", len(b_rbq), S_rbq)

    # 3. Centroid + packed 4-bit SQ4 residual
    sc4 = np.maximum(np.max(np.abs(R), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(R / sc4[:, None]), -7, 7).astype(np.int8) + 8
    p4 = ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8)
    b_rsq4 = _serialize_npz(C=cents.astype(np.float16), A=labels, Q=p4, S=sc4.astype(np.float16), P=prov)
    zr4 = np.load(io.BytesIO(b_rsq4))
    p4_r = zr4["Q"]
    unp = np.empty((n, d), dtype=np.int8)
    unp[:, 0::2] = (p4_r >> 4) & 0x0F
    unp[:, 1::2] = p4_r & 0x0F
    R_r4_hat = (unp.astype(np.float32) - 8.0) * zr4["S"].astype(np.float32)[:, None]
    X_r4_hat = zr4["C"].astype(np.float32)[zr4["A"]] + R_r4_hat
    S_rsq4 = Q @ X_r4_hat.T
    _rec("centroid_plus_sq4_res", len(b_rsq4), S_rsq4)

    # 4. Multi-centroid probing + exact FP32 / reloaded SQ4 residual scoring
    cent_order = np.argsort(-S_cent_q, axis=1, kind="stable")
    for n_probe in (4, 8, 16, 32):
        # Mask out docs outside probed clusters
        S_probe_ex = np.full_like(S_exact, -1e9)
        S_probe_sq4 = np.full_like(S_rsq4, -1e9)
        frac_scored = 0.0
        for qi in range(len(q_ids)):
            p_set = cent_order[qi, :n_probe]
            mask = np.isin(labels, p_set)
            frac_scored += float(np.sum(mask)) / float(n)
            S_probe_ex[qi, mask] = S_exact[qi, mask]
            S_probe_sq4[qi, mask] = S_rsq4[qi, mask]
        frac_pct = round(frac_scored / len(q_ids) * 100.0, 2)
        _rec(f"ivf_probe{n_probe}_exact", raw_comp_b, S_probe_ex, {"avg_corpus_scored_pct": frac_pct})
        _rec(f"ivf_probe{n_probe}_sq4_res", len(b_rsq4), S_probe_sq4, {"avg_corpus_scored_pct": frac_pct})

    payload: Dict[str, Any] = {
        "round": "233_part2_hierarchical_residual",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round233_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_scifact_full",
        "k_clusters": k,
        "n_docs": n,
        "n_queries": len(q_ids),
        "raw_compressed_bytes": raw_comp_b,
        "exact_baseline": {"ndcg_at_10": round(ndcg_ex, 5), "recall_at_10": round(rec_ex, 5)},
        "results": results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R233p2 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
