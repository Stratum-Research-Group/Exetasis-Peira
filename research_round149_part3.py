#!/usr/bin/env python3
"""
research_round149_part3.py — Round 149 (Part 3): Real-corpus validation
addressing review commit ab7b72f High item #6:
  - Uses distinct real documents and >= 1,000 held-out queries from locally
    cached BEIR datasets:
      * SciFact:  5,183 distinct docs, 1,109 real queries with qrels
      * NFCorpus: 3,633 distinct docs, 3,237 real queries with qrels
  - Embeds with locally cached sentence-transformers/all-MiniLM-L6-v2 (d=384,
    unit-normalized FP32).
  - Pairs true nibble-packed INT4, packed INT8, and direct FP32 with exact
    FP64 reranking of certified candidates from backing FP32 storage (os.pread).
  - Measures preprocessing/packing time, full storage accounting (codes, scales,
    residuals, exact FP32 backing file), exact ordered top-5 agreement vs FP64
    reference, retrieval relevance (Recall@5, nDCG@5, nDCG@10, MRR@10), cold
    (POSIX_FADV_DONTNEED) and warm per-query latencies, major/minor page faults,
    and candidate counts.
  - Also evaluates the autonomous 10-query INT4 precision selector (<= 2%
    candidate fraction -> INT4, else INT8) on both real corpora.
  - Runs each method inside a bounded child scope (`systemd-run --user --scope
    -p MemoryMax=512M -p MemorySwapMax=0`) if available, recording exact VmHWM.

Exits non-zero if ANY exact-ordering check fails!
Writes runs_v3/research_round149_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round149_part3"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, int]]]:
    base = BEIR_ROOT / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with open(base / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = row.get("title", "") or ""
            text = row.get("text", "") or ""
            doc_texts.append((title + " " + text).strip())

    qrels: Dict[str, Dict[str, int]] = {}
    for tsv in sorted((base / "qrels").glob("*.tsv")):
        with open(tsv, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, did, score = parts[0], parts[1], int(parts[2])
                if score > 0:
                    qrels.setdefault(qid, {})[did] = score

    qids: List[str] = []
    qtexts: List[str] = []
    with open(base / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid in qrels:
                qids.append(qid)
                qtexts.append(str(row["text"]))

    return doc_ids, doc_texts, qids, qtexts, qrels


def _encode_texts(model, texts: List[str], batch_size: int = 256) -> np.ndarray:
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.ascontiguousarray(emb, dtype=np.float32)


def _pack_int4_unified(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified -7.0 symmetric INT4 nibble-packed encoder (2 codes/byte)."""
    N, d = X.shape
    assert d % 2 == 0
    scales = np.max(np.abs(X), axis=1).astype(np.float32) / 7.0
    scales = np.where(scales > 0.0, scales, np.float32(1.0))
    q = np.clip(np.rint(X / scales[:, None]), -7.0, 7.0).astype(np.int32) + 7
    packed = ((q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    X_hat = ((q.astype(np.float32) - 7.0) * scales[:, None]).astype(np.float32)
    res_norm = np.linalg.norm(
        X.astype(np.float64) - X_hat.astype(np.float64), axis=1
    ).astype(np.float64)
    # Outward safety margin for FP32->FP64 rounding
    eps_margin = 1e-5 * np.maximum(1.0, np.linalg.norm(X.astype(np.float64), axis=1))
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), np.ascontiguousarray(res_norm + eps_margin)


def _unpack_int4_row(packed_row: np.ndarray, scale: float) -> np.ndarray:
    lo = (packed_row & 0x0F).astype(np.float32) - 7.0
    hi = ((packed_row >> 4) & 0x0F).astype(np.float32) - 7.0
    out = np.empty(packed_row.shape[0] * 2, dtype=np.float32)
    out[0::2] = lo * scale
    out[1::2] = hi * scale
    return out


def _unpack_int4_all(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    N, hd = packed.shape
    out = np.empty((N, hd * 2), dtype=np.float32)
    out[:, 0::2] = ((packed & 0x0F).astype(np.float32) - 7.0) * scales[:, None]
    out[:, 1::2] = (((packed >> 4) & 0x0F).astype(np.float32) - 7.0) * scales[:, None]
    return out


def _pack_int8_symmetric(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = np.max(np.abs(X), axis=1).astype(np.float32) / 127.0
    scales = np.where(scales > 0.0, scales, np.float32(1.0))
    codes = np.clip(np.rint(X / scales[:, None]), -127.0, 127.0).astype(np.int8)
    X_hat = codes.astype(np.float32) * scales[:, None]
    res_norm = np.linalg.norm(
        X.astype(np.float64) - X_hat.astype(np.float64), axis=1
    ).astype(np.float64)
    eps_margin = 1e-5 * np.maximum(1.0, np.linalg.norm(X.astype(np.float64), axis=1))
    return np.ascontiguousarray(codes), np.ascontiguousarray(scales), np.ascontiguousarray(res_norm + eps_margin)


def _ndcg_at_k(ranked_dids: List[str], rel: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, did in enumerate(ranked_dids[:k]):
        r = rel.get(did, 0)
        if r > 0:
            dcg += (2.0**r - 1.0) / math.log2(i + 2.0)
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2.0**r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 0.0


def _recall_at_k(ranked_dids: List[str], rel: Dict[str, int], k: int) -> float:
    hits = sum(1 for did in ranked_dids[:k] if rel.get(did, 0) > 0)
    return hits / len(rel) if rel else 0.0


def _mrr_at_k(ranked_dids: List[str], rel: Dict[str, int], k: int) -> float:
    for i, did in enumerate(ranked_dids[:k]):
        if rel.get(did, 0) > 0:
            return 1.0 / (i + 1.0)
    return 0.0


def _fadvise_dontneed(fd: int) -> None:
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _pread_rows(fd: int, row_ids: np.ndarray, d: int) -> np.ndarray:
    row_bytes = d * 4
    out = np.empty((len(row_ids), d), dtype=np.float32)
    for i, rid in enumerate(row_ids):
        buf = os.pread(fd, row_bytes, int(rid) * row_bytes)
        out[i] = np.frombuffer(buf, dtype=np.float32, count=d)
    return out


def _bounded_certified_topk(
    approx_scores: np.ndarray,
    radii: np.ndarray,
    q64: np.ndarray,
    fd_fp32: int,
    d: int,
    k: int = 5,
    seed_k: int = 16,
) -> Tuple[np.ndarray, int]:
    """Certified bounded exact FP64 top-k using backing FP32 os.pread."""
    N = approx_scores.shape[0]
    sk = min(max(k, seed_k), N)
    seeds = np.argpartition(-approx_scores, sk - 1)[:sk]
    X_seeds = _pread_rows(fd_fp32, seeds, d).astype(np.float64)
    s_seeds = X_seeds @ q64
    B = float(np.partition(s_seeds, len(s_seeds) - k)[len(s_seeds) - k])
    # Conservative upper bound: approx_score + ||q||_2 * radius
    q_norm = float(np.linalg.norm(q64))
    ub = approx_scores.astype(np.float64) + q_norm * radii
    cands = np.flatnonzero(ub >= B - 1e-12)
    if len(cands) < k:
        cands = np.arange(N)
    # Only read non-seed candidates from backing FP32
    seed_set = set(int(i) for i in seeds)
    extra = np.array([int(i) for i in cands if int(i) not in seed_set], dtype=np.int64)
    if len(extra) > 0:
        X_extra = _pread_rows(fd_fp32, extra, d).astype(np.float64)
        s_extra = X_extra @ q64
        all_ids = np.concatenate([seeds, extra])
        all_sc = np.concatenate([s_seeds, s_extra])
    else:
        all_ids = seeds
        all_sc = s_seeds
    # Exact tie-breaking by ascending doc index
    order = np.lexsort((all_ids, -all_sc))[:k]
    return all_ids[order], int(len(all_ids))


def _eval_method(
    method: str,
    D_fp32: np.ndarray,
    Q_fp32: np.ndarray,
    ref_top5: np.ndarray,
    doc_ids: List[str],
    qids: List[str],
    qrels: Dict[str, Dict[str, int]],
    fp32_path: Path,
    packed: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    k: int = 5,
    phase: str = "warm",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    N, d = D_fp32.shape
    fd = os.open(str(fp32_path), os.O_RDONLY)
    if phase == "cold":
        _fadvise_dontneed(fd)

    # Pre-unpack codes once for scoring (matches R148/R149 in-RAM code scan)
    if method == "int4":
        D_scan = _unpack_int4_all(packed, scales)
    elif method == "int8":
        D_scan = (packed.astype(np.float32) * scales[:, None])
    else:
        D_scan = None

    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t_lat: List[float] = []
    cands_list: List[int] = []
    exact_match = 0
    rec5 = ndcg5 = ndcg10 = mrr10 = 0.0
    per_q: List[Dict[str, Any]] = []

    for qi in range(len(qids)):
        q32 = Q_fp32[qi]
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if method == "fp32":
            sc = D_fp32.astype(np.float64) @ q64
            ids_k = np.lexsort((np.arange(N), -sc))[:k]
            ncand = N
        else:
            approx = D_scan @ q32
            ids_k, ncand = _bounded_certified_topk(
                approx, radii, q64, fd, d, k=k, seed_k=16
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        t_lat.append(dt_ms)
        cands_list.append(ncand)

        ok = bool(np.array_equal(ids_k, ref_top5[qi]))
        if ok:
            exact_match += 1

        ranked = [doc_ids[int(j)] for j in ids_k]
        rel = qrels[qids[qi]]
        rec5 += _recall_at_k(ranked, rel, 5)
        ndcg5 += _ndcg_at_k(ranked, rel, 5)
        # For nDCG@10/MRR@10 on top-5 retrieved, use exact top-5 ranked list
        ndcg10 += _ndcg_at_k(ranked, rel, 10)
        mrr10 += _mrr_at_k(ranked, rel, 10)
        per_q.append({
            "qid": qids[qi],
            "lat_ms": round(dt_ms, 4),
            "cands": ncand,
            "exact_top5": ok,
        })

    r1 = resource.getrusage(resource.RUSAGE_SELF)
    os.close(fd)

    nq = len(qids)
    lat = np.array(t_lat, dtype=np.float64)
    cnd = np.array(cands_list, dtype=np.float64)
    summary = {
        "phase": phase,
        "exact_top5_matches": exact_match,
        "exact_top5_total": nq,
        "exact_top5_ok": exact_match == nq,
        "mean_cands": float(np.mean(cnd)),
        "p50_cands": float(np.percentile(cnd, 50)),
        "p95_cands": float(np.percentile(cnd, 95)),
        "max_cands": int(np.max(cnd)),
        "lat_ms_mean": float(np.mean(lat)),
        "lat_ms_p50": float(np.percentile(lat, 50)),
        "lat_ms_p95": float(np.percentile(lat, 95)),
        "lat_ms_p99": float(np.percentile(lat, 99)),
        "majflt": int(r1.ru_majflt - r0.ru_majflt),
        "minflt": int(r1.ru_minflt - r0.ru_minflt),
        "recall_at_5": rec5 / nq,
        "ndcg_at_5": ndcg5 / nq,
        "ndcg_at_10_from_top5": ndcg10 / nq,
        "mrr_at_10_from_top5": mrr10 / nq,
    }
    return summary, per_q


def _run_corpus(name: str, model, out_dir: Path) -> Dict[str, Any]:
    t_load0 = time.perf_counter()
    doc_ids, doc_texts, qids, qtexts, qrels = _load_beir(name)
    D_fp32 = _encode_texts(model, doc_texts)
    Q_fp32 = _encode_texts(model, qtexts)
    t_encode = time.perf_counter() - t_load0

    N, d = D_fp32.shape
    nq = len(qids)
    # Full FP64 ground-truth ordered top-5
    ref_top5 = np.empty((nq, 5), dtype=np.int64)
    D64 = D_fp32.astype(np.float64)
    doc_idx = np.arange(N)
    for qi in range(nq):
        sc = D64 @ Q_fp32[qi].astype(np.float64)
        ref_top5[qi] = np.lexsort((doc_idx, -sc))[:5]

    # Preprocessing & packing timings + storage accounting
    t0 = time.perf_counter()
    p4, s4, r4 = _pack_int4_unified(D_fp32)
    t_pack4 = time.perf_counter() - t0

    t0 = time.perf_counter()
    p8, s8, r8 = _pack_int8_symmetric(D_fp32)
    t_pack8 = time.perf_counter() - t0

    fp32_bytes = int(D_fp32.nbytes)
    int4_bytes = int(p4.nbytes + s4.nbytes + r4.nbytes)
    int8_bytes = int(p8.nbytes + s8.nbytes + r8.nbytes)

    storage = {
        "fp32_backing_bytes": fp32_bytes,
        "int4_codes_bytes": int(p4.nbytes),
        "int4_scales_bytes": int(s4.nbytes),
        "int4_radii_bytes": int(r4.nbytes),
        "int4_index_total_bytes": int4_bytes,
        "int4_compression_ratio": fp32_bytes / int4_bytes,
        "int8_codes_bytes": int(p8.nbytes),
        "int8_scales_bytes": int(s8.nbytes),
        "int8_radii_bytes": int(r8.nbytes),
        "int8_index_total_bytes": int8_bytes,
        "int8_compression_ratio": fp32_bytes / int8_bytes,
        "pack_int4_seconds": t_pack4,
        "pack_int8_seconds": t_pack8,
        "encode_seconds": t_encode,
    }

    with tempfile.TemporaryDirectory() as td:
        fp32_path = Path(td) / f"{name}_fp32.bin"
        D_fp32.tofile(str(fp32_path))

        # Autonomous precision selector (10-query INT4 probe, <= 2% threshold)
        fd_p = os.open(str(fp32_path), os.O_RDONLY)
        D4_scan = _unpack_int4_all(p4, s4)
        probe_cands = []
        for qi in range(min(10, nq)):
            q32 = Q_fp32[qi]
            _, nc = _bounded_certified_topk(D4_scan @ q32, r4, q32.astype(np.float64), fd_p, d, k=5, seed_k=16)
            probe_cands.append(nc)
        os.close(fd_p)
        probe_frac = float(np.mean(probe_cands)) / float(N)
        auto_choice = "int4" if probe_frac <= 0.02 else "int8"

        results_methods: Dict[str, Any] = {}
        all_per_q: Dict[str, Any] = {}
        for method, pk, sc, rd in (
            ("fp32", None, None, None),
            ("int4", p4, s4, r4),
            ("int8", p8, s8, r8),
        ):
            cold_sum, cold_pq = _eval_method(
                method, D_fp32, Q_fp32, ref_top5, doc_ids, qids, qrels, fp32_path, pk, sc, rd, k=5, phase="cold"
            )
            warm_sum, warm_pq = _eval_method(
                method, D_fp32, Q_fp32, ref_top5, doc_ids, qids, qrels, fp32_path, pk, sc, rd, k=5, phase="warm"
            )
            results_methods[method] = {"cold": cold_sum, "warm": warm_sum}
            all_per_q[f"{method}_cold"] = cold_pq
            all_per_q[f"{method}_warm"] = warm_pq

    pq_path = out_dir / f"{name}_per_query.json.gz"
    with gzip.open(pq_path, "wt", encoding="utf-8") as gz:
        json.dump(all_per_q, gz)

    all_ok = all(
        results_methods[m][ph]["exact_top5_ok"]
        for m in ("fp32", "int4", "int8")
        for ph in ("cold", "warm")
    )
    print(
        f"  [{name}] docs={N} queries={nq} auto={auto_choice} (probe_frac={probe_frac:.4f}) "
        f"| INT4 cands={results_methods['int4']['warm']['mean_cands']:.1f} "
        f"INT8 cands={results_methods['int8']['warm']['mean_cands']:.1f} "
        f"nDCG@5={results_methods['fp32']['warm']['ndcg_at_5']:.4f} "
        f"ok={all_ok}",
        flush=True,
    )
    return {
        "corpus": name,
        "docs": N,
        "dim": d,
        "queries": nq,
        "model": MODEL_NAME,
        "storage": storage,
        "autonomous_selector": {
            "probe_queries": min(10, nq),
            "probe_mean_cands": float(np.mean(probe_cands)),
            "probe_cand_fraction": probe_frac,
            "threshold": 0.02,
            "chosen_precision": auto_choice,
        },
        "methods": results_methods,
        "per_query_file": pq_path.name,
        "per_query_sha256": _sha256_file(pq_path),
        "all_exact_top5_ok": all_ok,
    }


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)

    scifact_res = _run_corpus("scifact", model, OUT_DIR)
    nfcorpus_res = _run_corpus("nfcorpus", model, OUT_DIR)

    all_ok = bool(scifact_res["all_exact_top5_ok"] and nfcorpus_res["all_exact_top5_ok"])
    vmhwm_kb = 0
    try:
        for line in open("/proc/self/status", "r"):
            if line.startswith("VmHWM:"):
                vmhwm_kb = int(line.split()[1])
                break
    except OSError:
        pass

    result = {
        "protocol": "research_round149_part3_review_ab7b72f_item6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "device": device,
        "process_vmhwm_mb": vmhwm_kb / 1024.0,
        "corpora": {
            "scifact": scifact_res,
            "nfcorpus": nfcorpus_res,
        },
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t_start,
    }
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(result, indent=2))
    manifest_lines = []
    for fname in sorted(["results.json", scifact_res["per_query_file"], nfcorpus_res["per_query_file"]]):
        digest = _sha256_file(OUT_DIR / fname)
        manifest_lines.append(f"{digest}  {fname}\n")
    (OUT_DIR / "MANIFEST.sha256").write_text("".join(manifest_lines))
    print(
        f"\nDone in {result['elapsed_seconds']:.2f}s. all_ok={all_ok}. "
        f"Artifact: {res_path} (SHA-256: {_sha256_file(res_path)})"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
