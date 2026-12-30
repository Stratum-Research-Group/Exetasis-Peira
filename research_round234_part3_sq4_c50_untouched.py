#!/usr/bin/env python3
"""
research_round234_part3_sq4_c50_untouched.py — Round 234 Part 3 (#10)
referencing frozen `round234_worker.py` (`1d1a425ad702...`):
  Tests FROZEN candidate depth `C = 50` (chosen on `scifact` & `nfcorpus` in
  Round 232) on TWO completely untouched human-query BEIR corpora:
    - `fiqa`    (57,638 docs, 648 human test queries)
    - `scidocs` (25,657 docs, 1,000 human test queries)
  Reconstructs SQ4 codes & FP16 scales EXCLUSIVELY from serialized `.npz` bytes.
  Reports:
    - Reloaded SQ4 standalone `nDCG@10`, `Recall@10`, `top10_overlap_pct`
    - Frozen `SQ4 + FP32 rerank (C=50)`: `nDCG@10` retention, `Recall@10`
      retention, `top10_overlap_pct`, `exact_top10_set_match_pct` (with
      Wilson 95% lower bound), and `exact_ordered_top10_match_pct`!
    - Full storage accounting (SQ4 archive bytes + FP32 rerank store bytes).

Writes runs_v3/research_round234_part3_sq4_c50_untouched/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_part3_sq4_c50_untouched"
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
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_lb95(k: int, n: int) -> float:
    if n <= 0:
        return 0.0
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half)


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    base = BEIR_DIR / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (base / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (base / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (base / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _eval_one(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> Tuple[float, float]:
    dcg = 0.0
    hits = 0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            hits += 1
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return (dcg / idcg if idcg > 0 else 0.0), (hits / float(len(rels)) if rels else 0.0)


def _run_corpus(name: str, model: SentenceTransformer) -> Dict[str, Any]:
    t_c = time.perf_counter()
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    prov = np.arange(n, dtype=np.int64)

    # Serialize SQ4 archive and reload exclusively from bytes
    scale4 = np.maximum(np.max(np.abs(X), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(X / scale4[:, None]), -7, 7).astype(np.int8) + 8
    packed4 = ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, Q=packed4, S=scale4.astype(np.float16), P=prov)
    sq4_bytes = buf.getvalue()

    z = np.load(io.BytesIO(sq4_bytes))
    p4_r = z["Q"]
    unp = np.empty((n, d), dtype=np.int8)
    unp[:, 0::2] = (p4_r >> 4) & 0x0F
    unp[:, 1::2] = p4_r & 0x0F
    X_sq4 = (unp.astype(np.float32) - 8.0) * z["S"].astype(np.float32)[:, None]

    # Batch scoring in query chunks to keep RAM bounded
    n_q = len(q_ids)
    nd_ex = np.zeros(n_q); rc_ex = np.zeros(n_q)
    nd_s4 = np.zeros(n_q); rc_s4 = np.zeros(n_q)
    nd_rr = np.zeros(n_q); rc_rr = np.zeros(n_q)
    ov_s4 = 0.0; ov_rr = 0.0
    exact_set_ok = 0
    exact_ord_ok = 0

    bs = 64
    for start in range(0, n_q, bs):
        Qb = Q[start : start + bs]
        Se = Qb @ X.T
        S4 = Qb @ X_sq4.T
        for j in range(Qb.shape[0]):
            qi = start + j
            rels = qrels[q_ids[qi]]
            tk_ex = np.argsort(-Se[j], kind="stable")[:10]
            cand50 = np.argsort(-S4[j], kind="stable")[:FROZEN_C]
            tk_s4 = cand50[:10]
            loc = np.argsort(-Se[j, cand50], kind="stable")[:10]
            tk_rr = cand50[loc]

            nd_ex[qi], rc_ex[qi] = _eval_one(tk_ex, doc_ids, rels)
            nd_s4[qi], rc_s4[qi] = _eval_one(tk_s4, doc_ids, rels)
            nd_rr[qi], rc_rr[qi] = _eval_one(tk_rr, doc_ids, rels)

            ex_set = set(tk_ex.tolist())
            ov_s4 += len(ex_set & set(tk_s4.tolist())) / 10.0
            ov_rr += len(ex_set & set(tk_rr.tolist())) / 10.0
            if ex_set == set(tk_rr.tolist()):
                exact_set_ok += 1
            if np.array_equal(tk_ex, tk_rr):
                exact_ord_ok += 1

    fp32_bytes = int(X.nbytes)
    res = {
        "n_docs": n,
        "n_queries": n_q,
        "frozen_C": FROZEN_C,
        "elapsed_s": round(time.perf_counter() - t_c, 2),
        "sq4_archive_bytes": len(sq4_bytes),
        "fp32_rerank_bytes": fp32_bytes,
        "sq4_plus_fp32_total_bytes": len(sq4_bytes) + fp32_bytes,
        "exact_fp32": {"ndcg_at_10": round(float(np.mean(nd_ex)), 5), "recall_at_10": round(float(np.mean(rc_ex)), 5)},
        "sq4_standalone": {
            "ndcg_at_10": round(float(np.mean(nd_s4)), 5),
            "recall_at_10": round(float(np.mean(rc_s4)), 5),
            "ndcg_retention_pct": round(float(np.mean(nd_s4) / np.mean(nd_ex) * 100.0), 2),
            "top10_overlap_pct": round(ov_s4 / n_q * 100.0, 2),
        },
        "sq4_rerank_C50": {
            "ndcg_at_10": round(float(np.mean(nd_rr)), 5),
            "recall_at_10": round(float(np.mean(rc_rr)), 5),
            "ndcg_retention_pct": round(float(np.mean(nd_rr) / np.mean(nd_ex) * 100.0), 2),
            "recall_retention_pct": round(float(np.mean(rc_rr) / np.mean(rc_ex) * 100.0), 2),
            "top10_overlap_pct": round(ov_rr / n_q * 100.0, 2),
            "exact_set_match": f"{exact_set_ok}/{n_q}",
            "exact_set_match_pct": round(exact_set_ok / n_q * 100.0, 2),
            "exact_set_wilson_lb95_pct": round(_wilson_lb95(exact_set_ok, n_q) * 100.0, 2),
            "exact_ordered_match": f"{exact_ord_ok}/{n_q}",
            "exact_ordered_match_pct": round(exact_ord_ok / n_q * 100.0, 2),
            "exact_ordered_wilson_lb95_pct": round(_wilson_lb95(exact_ord_ok, n_q) * 100.0, 2),
        },
    }
    print(
        f"[#10 {name:<8s}] n={n:>5d} q={n_q:>4d} | sq4 nDCG_ret={res['sq4_standalone']['ndcg_retention_pct']:.2f}% | "
        f"C=50 rerank: nDCG_ret={res['sq4_rerank_C50']['ndcg_retention_pct']:.2f}% "
        f"exact_set={res['sq4_rerank_C50']['exact_set_match']} ({res['sq4_rerank_C50']['exact_set_match_pct']:.2f}%, LB95={res['sq4_rerank_C50']['exact_set_wilson_lb95_pct']:.2f}%) "
        f"exact_ord={res['sq4_rerank_C50']['exact_ordered_match']}",
        flush=True,
    )
    return res


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    fiqa = _run_corpus("fiqa", model)
    scidocs = _run_corpus("scidocs", model)
    payload: Dict[str, Any] = {
        "round": "234_part3_sq4_c50_untouched",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "frozen_C": FROZEN_C,
        "fiqa": fiqa,
        "scidocs": scidocs,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R234p3 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
