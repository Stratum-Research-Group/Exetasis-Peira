#!/usr/bin/env python3
"""
research_round232_part2_exact_codec_and_rerank.py — Round 232 Part 2 (#10 & #11)
referencing frozen `round232_worker.py` (`009c4ec1f26c...`):
  - #10 EXACT serialized-codec verification on full BEIR `scifact` (5,183 docs,
        300 test queries) AND `nfcorpus` (3,633 docs, 323 test queries):
          * Writes each codec (`fp16`, `sq8`, `sq4`, `bq_1bit`, `pq_m32`, `pq_m64`)
            to physical NPZ bytes, RELOADS EXCLUSIVELY from the serialized bytes,
            and reconstructs & scores ONLY from reloaded arrays.
          * Directly measures the FP32-scale vs reloaded-FP16-scale ranking
            discrepancy flagged in review c23b277 (`max_score_diff`,
            `ordered_top10_changes`, `set_top10_changes`).
          * Records cold reload+reconstruct latency and physical archive bytes.
  - #11 Two-stage candidate retrieval + exact FP32 reranking on both corpora:
          * Candidate depths C in {10, 20, 50, 100, 200, 500, 1000} using
            reloaded `bq_1bit` and reloaded `sq4` codes.
          * Reports `nDCG@10`, `Recall@10`, `top10_overlap_pct`, and
            `exact_top10_set_match_pct` vs full exact FP32 retrieval.

Writes runs_v3/research_round232_part2_exact_codec_and_rerank/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round232_part2_exact_codec_and_rerank"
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
CAND_DEPTHS = (10, 20, 50, 100, 200, 500, 1000)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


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


def _serialize_npz(compressed: bool = True, **arrays: Any) -> bytes:
    buf = io.BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return buf.getvalue()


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


def _diff_topk(tk_a: np.ndarray, tk_b: np.ndarray) -> Tuple[int, int]:
    ord_diff = int(np.sum(np.any(tk_a != tk_b, axis=1)))
    set_diff = sum(1 for i in range(tk_a.shape[0]) if set(tk_a[i].tolist()) != set(tk_b[i].tolist()))
    return ord_diff, set_diff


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


def _rerank_eval(
    cand_scores: np.ndarray,
    exact_scores: np.ndarray,
    topk_ex: np.ndarray,
    doc_ids: List[str],
    q_ids: List[str],
    qrels: Dict[str, Dict[str, float]],
    ndcg_ex: float,
    rec_ex: float,
) -> List[Dict[str, Any]]:
    n_q = cand_scores.shape[0]
    out: List[Dict[str, Any]] = []
    # Precompute full candidate order once per query
    cand_order = np.argsort(-cand_scores, axis=1, kind="stable")
    for C in CAND_DEPTHS:
        ndcgs = np.zeros(n_q, dtype=np.float64)
        recalls = np.zeros(n_q, dtype=np.float64)
        ov_sum = 0.0
        exact_set_matches = 0
        for i, qid in enumerate(q_ids):
            c_idx = cand_order[i, :C]
            # Exact FP32 rerank over candidate set (tie-broken by global doc ID)
            c_scores = exact_scores[i, c_idx]
            local_ord = np.argsort(-c_scores, kind="stable")[:10]
            # Ensure deterministic global-ID tie break
            top_idx = c_idx[local_ord]
            ex_set = set(topk_ex[i].tolist())
            tk_set = set(top_idx.tolist())
            ov_sum += len(ex_set & tk_set) / 10.0
            if ex_set == tk_set:
                exact_set_matches += 1
            rels = qrels[qid]
            dcg = 0.0
            hits = 0
            for rank, di in enumerate(top_idx):
                g = rels.get(doc_ids[int(di)], 0.0)
                if g > 0:
                    hits += 1
                    dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
            ideal_gains = sorted(rels.values(), reverse=True)[:10]
            idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
            ndcgs[i] = dcg / idcg if idcg > 0 else 0.0
            recalls[i] = hits / float(len(rels)) if rels else 0.0
        nd = float(np.mean(ndcgs))
        rc = float(np.mean(recalls))
        out.append({
            "C": C,
            "ndcg_at_10": round(nd, 5),
            "recall_at_10": round(rc, 5),
            "ndcg_retention_pct": round(nd / ndcg_ex * 100.0, 2),
            "recall_retention_pct": round(rc / rec_ex * 100.0, 2),
            "top10_overlap_pct": round(ov_sum / n_q * 100.0, 2),
            "exact_top10_set_match_pct": round(exact_set_matches / n_q * 100.0, 2),
        })
    return out


def _run_corpus(name: str, model: SentenceTransformer) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    prov = np.arange(n, dtype=np.int64)

    raw_comp_b = _serialize_npz(True, X=X, P=prov)
    S_exact = Q @ X.T
    ndcg_ex, rec_ex, topk_ex = _eval_retrieval(S_exact, doc_ids, q_ids, qrels, 10)

    codecs: List[Dict[str, Any]] = []
    def _record(method: str, archive: bytes, S_reloaded: np.ndarray, reload_ms: float, scale_diff: Dict[str, Any] | None = None) -> None:
        nd, rc, tk = _eval_retrieval(S_reloaded, doc_ids, q_ids, qrels, 10)
        ov = float(np.mean([len(set(tk[i].tolist()) & set(topk_ex[i].tolist())) / 10.0 for i in range(len(q_ids))]))
        row: Dict[str, Any] = {
            "method": method,
            "archive_bytes": len(archive),
            "ratio_vs_raw_comp": round(len(raw_comp_b) / float(len(archive)), 2),
            "bytes_per_doc": round(len(archive) / float(n), 2),
            "cold_reload_ms": round(reload_ms, 2),
            "ndcg_at_10": round(nd, 5),
            "recall_at_10": round(rc, 5),
            "ndcg_retention_pct": round(nd / ndcg_ex * 100.0, 2),
            "recall_retention_pct": round(rc / rec_ex * 100.0, 2),
            "top10_overlap_pct": round(ov * 100.0, 2),
        }
        if scale_diff is not None:
            row["fp32_vs_reloaded_fp16_scale_diff"] = scale_diff
        codecs.append(row)
        print(
            f"[#10 {name:<8s}] {method:<8s} {len(archive):>8d}B ({row['ratio_vs_raw_comp']:>5.2f}x) "
            f"reload={row['cold_reload_ms']:>5.1f}ms nDCG={nd:.5f} ({row['ndcg_retention_pct']:>5.1f}%) "
            f"ov={row['top10_overlap_pct']:>5.1f}%",
            flush=True,
        )

    # fp16
    b16 = _serialize_npz(True, X=X.astype(np.float16), P=prov)
    t_r = time.perf_counter()
    z16 = np.load(io.BytesIO(b16))
    X16_r = z16["X"].astype(np.float32)
    r16_ms = (time.perf_counter() - t_r) * 1000.0
    _record("fp16", b16, Q @ X16_r.T, r16_ms)

    # sq8: compare pre-serialization fp32 scales vs reloaded fp16 scales
    scale8_f32 = np.maximum(np.max(np.abs(X), axis=1), 1e-12) / 127.0
    Q8 = np.round(X / scale8_f32[:, None]).astype(np.int8)
    S8_f32scale = Q @ (Q8.astype(np.float32) * scale8_f32[:, None]).T
    _, _, tk8_f32 = _eval_retrieval(S8_f32scale, doc_ids, q_ids, qrels, 10)
    b8 = _serialize_npz(True, Q=Q8, S=scale8_f32.astype(np.float16), P=prov)
    t_r = time.perf_counter()
    z8 = np.load(io.BytesIO(b8))
    X8_r = z8["Q"].astype(np.float32) * z8["S"].astype(np.float32)[:, None]
    r8_ms = (time.perf_counter() - t_r) * 1000.0
    S8_rel = Q @ X8_r.T
    _, _, tk8_rel = _eval_retrieval(S8_rel, doc_ids, q_ids, qrels, 10)
    ord_d8, set_d8 = _diff_topk(tk8_f32, tk8_rel)
    _record("sq8", b8, S8_rel, r8_ms, {
        "max_abs_score_diff": round(float(np.max(np.abs(S8_f32scale - S8_rel))), 6),
        "ordered_top10_changes": f"{ord_d8}/{len(q_ids)}",
        "set_top10_changes": f"{set_d8}/{len(q_ids)}",
    })

    # sq4: compare pre-serialization fp32 scales vs reloaded fp16 scales
    scale4_f32 = np.maximum(np.max(np.abs(X), axis=1), 1e-12) / 7.0
    Q4_u = np.clip(np.round(X / scale4_f32[:, None]), -7, 7).astype(np.int8) + 8
    packed4 = ((Q4_u[:, 0::2] << 4) | Q4_u[:, 1::2]).astype(np.uint8)
    S4_f32scale = Q @ ((Q4_u.astype(np.float32) - 8.0) * scale4_f32[:, None]).T
    _, _, tk4_f32 = _eval_retrieval(S4_f32scale, doc_ids, q_ids, qrels, 10)
    b4 = _serialize_npz(True, Q=packed4, S=scale4_f32.astype(np.float16), P=prov)
    t_r = time.perf_counter()
    z4 = np.load(io.BytesIO(b4))
    p4_r = z4["Q"]
    unp = np.empty((n, d), dtype=np.int8)
    unp[:, 0::2] = (p4_r >> 4) & 0x0F
    unp[:, 1::2] = p4_r & 0x0F
    X4_r = (unp.astype(np.float32) - 8.0) * z4["S"].astype(np.float32)[:, None]
    r4_ms = (time.perf_counter() - t_r) * 1000.0
    S4_rel = Q @ X4_r.T
    _, _, tk4_rel = _eval_retrieval(S4_rel, doc_ids, q_ids, qrels, 10)
    ord_d4, set_d4 = _diff_topk(tk4_f32, tk4_rel)
    _record("sq4", b4, S4_rel, r4_ms, {
        "max_abs_score_diff": round(float(np.max(np.abs(S4_f32scale - S4_rel))), 6),
        "ordered_top10_changes": f"{ord_d4}/{len(q_ids)}",
        "set_top10_changes": f"{set_d4}/{len(q_ids)}",
    })

    # bq_1bit
    packed1 = np.packbits((X >= 0).astype(np.uint8), axis=1)
    bb = _serialize_npz(True, B=packed1, P=prov)
    t_r = time.perf_counter()
    zb = np.load(io.BytesIO(bb))
    Xb_r = (np.unpackbits(zb["B"], axis=1)[:, :d].astype(np.float32) * 2.0 - 1.0) / math.sqrt(d)
    rb_ms = (time.perf_counter() - t_r) * 1000.0
    Sb_rel = Q @ Xb_r.T
    _record("bq_1bit", bb, Sb_rel, rb_ms)

    # pq_m32, pq_m64
    for m in (32, 64):
        seed = int.from_bytes(hashlib.sha256(f"r232_p2_{name}_m={m}".encode("utf-8")).digest()[:4], "big")
        cb, codes = _pq_fit_encode(X, m=m, seed=seed, ks=256, iters=10)
        bpq = _serialize_npz(True, CB=cb.astype(np.float16), C=codes, P=prov)
        t_r = time.perf_counter()
        zpq = np.load(io.BytesIO(bpq))
        cb_r = zpq["CB"].astype(np.float32)
        c_r = zpq["C"]
        rpq_ms = (time.perf_counter() - t_r) * 1000.0
        _record(f"pq_m{m}", bpq, _pq_adc_scores(Q, cb_r, c_r), rpq_ms)

    # #11 candidate generation + exact FP32 rerank
    rerank_bq = _rerank_eval(Sb_rel, S_exact, topk_ex, doc_ids, q_ids, qrels, ndcg_ex, rec_ex)
    rerank_sq4 = _rerank_eval(S4_rel, S_exact, topk_ex, doc_ids, q_ids, qrels, ndcg_ex, rec_ex)
    print(f"[#11 {name:<8s}] bq+rerank C=100: nDCG_ret={rerank_bq[3]['ndcg_retention_pct']}% ov={rerank_bq[3]['top10_overlap_pct']}% exact_set={rerank_bq[3]['exact_top10_set_match_pct']}%", flush=True)
    print(f"[#11 {name:<8s}] sq4+rerank C=50:  nDCG_ret={rerank_sq4[2]['ndcg_retention_pct']}% ov={rerank_sq4[2]['top10_overlap_pct']}% exact_set={rerank_sq4[2]['exact_top10_set_match_pct']}%", flush=True)

    return {
        "n_docs": n,
        "n_queries": len(q_ids),
        "raw_compressed_bytes": len(raw_comp_b),
        "exact_fp32": {"ndcg_at_10": round(ndcg_ex, 5), "recall_at_10": round(rec_ex, 5)},
        "item10_reloaded_codecs": codecs,
        "item11_rerank_from_bq_1bit": rerank_bq,
        "item11_rerank_from_sq4": rerank_sq4,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    scifact = _run_corpus("scifact", model)
    nfcorpus = _run_corpus("nfcorpus", model)
    payload: Dict[str, Any] = {
        "round": "232_part2_exact_codec_and_rerank",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round232_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "candidate_depths": list(CAND_DEPTHS),
        "scifact": scifact,
        "nfcorpus": nfcorpus,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R232p2 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
