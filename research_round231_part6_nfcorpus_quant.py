#!/usr/bin/env python3
"""
research_round231_part6_nfcorpus_quant.py — Round 231 Part 6 (#10C)
referencing frozen `round231_worker.py` (`23750e37f3fc...`):
  Replicates the Part 5 quantization Pareto frontier on a second,
  graded-relevance BEIR corpus: `nfcorpus` (3,633 docs, 323 test queries,
  12,334 graded qrel rows, MiniLM `all-MiniLM-L6-v2`).
  Also measures top-10 exact-ID overlap against fp32_exact for each method.
  All archives include provenance P (int64) and all scales/codebooks.

Writes runs_v3/research_round231_part6_nfcorpus_quant/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round231_part6_nfcorpus_quant"
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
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


def _load_nfcorpus() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (NFC_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (NFC_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (NFC_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _npz_bytes(compressed: bool = True, **arrays: Any) -> int:
    buf = io.BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return buf.tell()


def _pq_fit_encode(X: np.ndarray, m: int, seed: int, ks: int = 256, iters: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    sub_d = d // m
    rng = np.random.default_rng(seed)
    codebooks = np.empty((m, ks, sub_d), dtype=np.float32)
    codes = np.empty((n, m), dtype=np.uint8)
    for j in range(m):
        Xs = X[:, j * sub_d : (j + 1) * sub_d]
        cents = Xs[rng.choice(n, size=ks, replace=False)].copy()
        for _ in range(iters):
            c_norm = np.sum(cents * cents, axis=1)
            dist = c_norm[None, :] - 2.0 * (Xs @ cents.T)
            lab = np.argmin(dist, axis=1)
            for c in range(ks):
                idx = np.flatnonzero(lab == c)
                if idx.size > 0:
                    cents[c] = np.mean(Xs[idx], axis=0)
        c_norm = np.sum(cents * cents, axis=1)
        dist = c_norm[None, :] - 2.0 * (Xs @ cents.T)
        codes[:, j] = np.argmin(dist, axis=1).astype(np.uint8)
        codebooks[j] = cents
    return codebooks, codes


def _pq_adc_scores(Q: np.ndarray, codebooks: np.ndarray, codes: np.ndarray) -> np.ndarray:
    m, _, sub_d = codebooks.shape
    scores = np.zeros((Q.shape[0], codes.shape[0]), dtype=np.float32)
    for j in range(m):
        lut = Q[:, j * sub_d : (j + 1) * sub_d] @ codebooks[j].T
        scores += lut[:, codes[:, j]]
    return scores


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_nfcorpus()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    prov = np.arange(n, dtype=np.int64)

    raw_uncomp = _npz_bytes(False, X=X, P=prov)
    raw_comp = _npz_bytes(True, X=X, P=prov)
    ndcg_ex, rec_ex, topk_ex = _eval_retrieval(Q @ X.T, doc_ids, q_ids, qrels, 10)

    def _row(name: str, comp_bytes: int, scores: np.ndarray) -> Dict[str, Any]:
        ndcg, rec, topk = _eval_retrieval(scores, doc_ids, q_ids, qrels, 10)
        ov = float(np.mean([len(set(topk[i].tolist()) & set(topk_ex[i].tolist())) / 10.0 for i in range(len(q_ids))]))
        r = {
            "method": name,
            "compressed_bytes": comp_bytes,
            "ratio_vs_raw_uncomp": round(raw_uncomp / float(comp_bytes), 2),
            "ratio_vs_raw_comp": round(raw_comp / float(comp_bytes), 2),
            "bytes_per_doc": round(comp_bytes / float(n), 2),
            "ndcg_at_10": round(ndcg, 5),
            "recall_at_10": round(rec, 5),
            "ndcg_retention_pct": round(ndcg / ndcg_ex * 100.0, 2),
            "recall_retention_pct": round(rec / rec_ex * 100.0, 2),
            "top10_overlap_pct": round(ov * 100.0, 2),
        }
        print(
            f"[#10C] {name:<10s} bytes={comp_bytes:>8d} ({r['bytes_per_doc']:>7.1f} B/doc) "
            f"ratio={r['ratio_vs_raw_comp']:>5.2f}x "
            f"nDCG@10={ndcg:.5f} ({r['ndcg_retention_pct']:>5.1f}%) "
            f"Rec@10={rec:.5f} ({r['recall_retention_pct']:>5.1f}%) "
            f"ov@10={r['top10_overlap_pct']:>5.1f}%",
            flush=True,
        )
        return r

    rows: List[Dict[str, Any]] = []
    rows.append(_row("fp32_exact", raw_comp, Q @ X.T))

    X16 = X.astype(np.float16)
    rows.append(_row("fp16", _npz_bytes(True, X=X16, P=prov), Q @ X16.astype(np.float32).T))

    scale8 = np.maximum(np.max(np.abs(X), axis=1), 1e-12) / 127.0
    Q8 = np.round(X / scale8[:, None]).astype(np.int8)
    rows.append(_row("sq8", _npz_bytes(True, Q=Q8, S=scale8.astype(np.float16), P=prov), Q @ (Q8.astype(np.float32) * scale8[:, None]).T))

    scale4 = np.maximum(np.max(np.abs(X), axis=1), 1e-12) / 7.0
    Q4_u = np.clip(np.round(X / scale4[:, None]), -7, 7).astype(np.int8) + 8
    packed4 = ((Q4_u[:, 0::2] << 4) | Q4_u[:, 1::2]).astype(np.uint8)
    Q4_unp = np.empty_like(Q4_u)
    Q4_unp[:, 0::2] = (packed4 >> 4) & 0x0F
    Q4_unp[:, 1::2] = packed4 & 0x0F
    rows.append(_row("sq4", _npz_bytes(True, Q=packed4, S=scale4.astype(np.float16), P=prov), Q @ ((Q4_unp.astype(np.float32) - 8.0) * scale4[:, None]).T))

    packed1 = np.packbits((X >= 0).astype(np.uint8), axis=1)
    Xb_hat = (np.unpackbits(packed1, axis=1)[:, :d].astype(np.float32) * 2.0 - 1.0) / math.sqrt(d)
    rows.append(_row("bq_1bit", _npz_bytes(True, B=packed1, P=prov), Q @ Xb_hat.T))

    for m in (32, 48, 64):
        seed = int.from_bytes(hashlib.sha256(f"r231_p6_nfc_pq_m={m}".encode("utf-8")).digest()[:4], "big")
        cb, codes = _pq_fit_encode(X, m=m, seed=seed, ks=256, iters=10)
        cb16 = cb.astype(np.float16)
        rows.append(_row(f"pq_m{m}", _npz_bytes(True, CB=cb16, C=codes, P=prov), _pq_adc_scores(Q, cb16.astype(np.float32), codes)))

    payload: Dict[str, Any] = {
        "round": "231_part6_nfcorpus_quant",
        "commit": _git_head(),
        "review_commit": "652023b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round231_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir_nfcorpus_full",
        "n_docs": n,
        "dim": d,
        "n_judged_test_queries": len(q_ids),
        "raw_uncompressed_bytes": raw_uncomp,
        "raw_compressed_bytes": raw_comp,
        "frontier": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R231p6 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
