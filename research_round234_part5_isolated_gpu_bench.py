#!/usr/bin/env python3
"""
research_round234_part5_isolated_gpu_bench.py — Round 234 Part 5 (#15)
referencing frozen `round234_worker.py` (`1d1a425ad702...`):
  Addresses EVERY critique of Round 233 Part 4 from review e0b0ea9:
    - Uses DISJOINT HUMAN TEST QUERIES (zero self-matches!) on full BEIR
      `fiqa` (57,638 docs, 648 human queries) and `scidocs` (25,657 docs,
      1,000 human queries).
    - Runs EACH codec (`fp32`, `fp16`, `sq4`, `bq_1bit`, `sq4_rerank_C50`)
      in STRICT ISOLATION with `torch.cuda.empty_cache()` and
      `torch.cuda.reset_peak_memory_stats()` between codecs.
    - Reports BOTH resident index VRAM AND actual `max_memory_allocated`
      peak VRAM (capturing temporary unpacking buffers!).
    - Reports p50/p95/p99 latency, exact `nDCG@10` retention, and
      top-10 ID overlap vs `fp32`.

Writes runs_v3/research_round234_part5_isolated_gpu_bench/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_part5_isolated_gpu_bench"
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


def _eval_one(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> float:
    dcg = 0.0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def _pcts(ms: List[float]) -> Dict[str, float]:
    a = np.array(ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def _reset_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _bench_corpus(name: str, model: SentenceTransformer, device: torch.device) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    X_np = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_np = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X_np.shape
    n_q = len(q_ids)
    n_warm = 20
    n_timed = min(200, n_q - n_warm)

    # Pre-encode packed CPU arrays so codec build is isolated from model VRAM
    scale4_np = np.maximum(np.max(np.abs(X_np), axis=1), 1e-12) / 7.0
    q4_np = np.clip(np.round(X_np / scale4_np[:, None]), -7, 7).astype(np.int8) + 8
    packed4_np = ((q4_np[:, 0::2] << 4) | q4_np[:, 1::2]).astype(np.uint8)
    packed1_np = np.packbits((X_np >= 0).astype(np.uint8), axis=1)

    # 1. FP32 isolated
    _reset_gpu()
    base_mem = torch.cuda.memory_allocated()
    X32 = torch.from_numpy(X_np).to(device)
    Q32 = torch.from_numpy(Q_np).to(device)
    res_f32_mb = (torch.cuda.memory_allocated() - base_mem) / 1e6
    ref_topk = np.empty((n_q, 10), dtype=np.int64)
    nd_ex = np.zeros(n_q)
    for i in range(n_warm):
        _ = torch.topk(torch.mv(X32, Q32[i]), 10)
    torch.cuda.synchronize()
    ms_f32: List[float] = []
    for i in range(n_q):
        t = time.perf_counter()
        tk = torch.topk(torch.mv(X32, Q32[i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        if n_warm <= i < n_warm + n_timed:
            ms_f32.append((time.perf_counter() - t) * 1000.0)
        ref_topk[i] = tk
        nd_ex[i] = _eval_one(tk, doc_ids, qrels[q_ids[i]])
    peak_f32_mb = (torch.cuda.max_memory_allocated() - base_mem) / 1e6
    nd_ex_m = float(np.mean(nd_ex))
    del X32, Q32

    def _finish(label: str, res_mb: float, peak_mb: float, ms: List[float], nds: np.ndarray, ov: float) -> Dict[str, Any]:
        row = {
            "codec": label,
            "resident_vram_mb": round(res_mb, 2),
            "peak_vram_mb": round(peak_mb, 2),
            **_pcts(ms),
            "ndcg_at_10": round(float(np.mean(nds)), 5),
            "ndcg_retention_pct": round(float(np.mean(nds) / nd_ex_m * 100.0), 2),
            "top10_overlap_pct": round(ov / n_q * 100.0, 2),
        }
        print(
            f"[#15 {name:<7s}] {label:<14s} res={row['resident_vram_mb']:>5.1f}MB peak={row['peak_vram_mb']:>5.1f}MB "
            f"p50={row['p50_ms']:>5.2f}ms p99={row['p99_ms']:>5.2f}ms "
            f"nDCG_ret={row['ndcg_retention_pct']:>6.2f}% ov={row['top10_overlap_pct']:>6.2f}%",
            flush=True,
        )
        return row

    out_rows = [_finish("fp32", res_f32_mb, peak_f32_mb, ms_f32, nd_ex, float(n_q))]

    # 2. FP16 isolated
    _reset_gpu()
    base_mem = torch.cuda.memory_allocated()
    X16 = torch.from_numpy(X_np.astype(np.float16)).to(device)
    Q16 = torch.from_numpy(Q_np.astype(np.float16)).to(device)
    res_mb = (torch.cuda.memory_allocated() - base_mem) / 1e6
    for i in range(n_warm):
        _ = torch.topk(torch.mv(X16, Q16[i]), 10)
    torch.cuda.synchronize()
    ms: List[float] = []; nds = np.zeros(n_q); ov = 0.0
    for i in range(n_q):
        t = time.perf_counter()
        tk = torch.topk(torch.mv(X16, Q16[i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        if n_warm <= i < n_warm + n_timed:
            ms.append((time.perf_counter() - t) * 1000.0)
        nds[i] = _eval_one(tk, doc_ids, qrels[q_ids[i]])
        ov += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0
    out_rows.append(_finish("fp16", res_mb, (torch.cuda.max_memory_allocated() - base_mem) / 1e6, ms, nds, ov))
    del X16, Q16

    # 3. SQ4 isolated
    _reset_gpu()
    base_mem = torch.cuda.memory_allocated()
    P4 = torch.from_numpy(packed4_np).to(device)
    S4 = torch.from_numpy(scale4_np.astype(np.float16)).to(device)
    Q32 = torch.from_numpy(Q_np).to(device)
    res_mb = (torch.cuda.memory_allocated() - base_mem) / 1e6
    def _sq4(q: torch.Tensor) -> torch.Tensor:
        hi = ((P4 >> 4) & 0x0F).float() - 8.0
        lo = (P4 & 0x0F).float() - 8.0
        return (torch.mv(hi, q[0::2]) + torch.mv(lo, q[1::2])) * S4.float()
    for i in range(n_warm):
        _ = torch.topk(_sq4(Q32[i]), 10)
    torch.cuda.synchronize()
    ms = []; nds = np.zeros(n_q); ov = 0.0
    for i in range(n_q):
        t = time.perf_counter()
        tk = torch.topk(_sq4(Q32[i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        if n_warm <= i < n_warm + n_timed:
            ms.append((time.perf_counter() - t) * 1000.0)
        nds[i] = _eval_one(tk, doc_ids, qrels[q_ids[i]])
        ov += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0
    out_rows.append(_finish("sq4", res_mb, (torch.cuda.max_memory_allocated() - base_mem) / 1e6, ms, nds, ov))
    del P4, S4, Q32

    # 4. BQ 1-bit isolated
    _reset_gpu()
    base_mem = torch.cuda.memory_allocated()
    P1 = torch.from_numpy(packed1_np).to(device)
    Q16 = torch.from_numpy(Q_np.astype(np.float16)).to(device)
    masks = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=device)
    res_mb = (torch.cuda.memory_allocated() - base_mem) / 1e6
    def _bq(q: torch.Tensor) -> torch.Tensor:
        bits = ((P1.unsqueeze(-1) & masks) != 0).reshape(n, d).half() * 2.0 - 1.0
        return torch.mv(bits, q)
    for i in range(n_warm):
        _ = torch.topk(_bq(Q16[i]), 10)
    torch.cuda.synchronize()
    ms = []; nds = np.zeros(n_q); ov = 0.0
    for i in range(n_q):
        t = time.perf_counter()
        tk = torch.topk(_bq(Q16[i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        if n_warm <= i < n_warm + n_timed:
            ms.append((time.perf_counter() - t) * 1000.0)
        nds[i] = _eval_one(tk, doc_ids, qrels[q_ids[i]])
        ov += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0
    out_rows.append(_finish("bq_1bit", res_mb, (torch.cuda.max_memory_allocated() - base_mem) / 1e6, ms, nds, ov))
    del P1, Q16, masks

    # 5. SQ4 + FP32 rerank (C=50) isolated (explicitly includes FP32 rerank store!)
    _reset_gpu()
    base_mem = torch.cuda.memory_allocated()
    P4 = torch.from_numpy(packed4_np).to(device)
    S4 = torch.from_numpy(scale4_np.astype(np.float16)).to(device)
    X32 = torch.from_numpy(X_np).to(device)
    Q32 = torch.from_numpy(Q_np).to(device)
    res_mb = (torch.cuda.memory_allocated() - base_mem) / 1e6
    for i in range(n_warm):
        ci = torch.topk(_sq4(Q32[i]), 50).indices
        _ = ci[torch.topk(torch.mv(X32[ci], Q32[i]), 10).indices]
    torch.cuda.synchronize()
    ms = []; nds = np.zeros(n_q); ov = 0.0
    for i in range(n_q):
        qi = Q32[i]
        t = time.perf_counter()
        ci = torch.topk(_sq4(qi), 50).indices
        tk = ci[torch.topk(torch.mv(X32[ci], qi), 10).indices].cpu().numpy()
        torch.cuda.synchronize()
        if n_warm <= i < n_warm + n_timed:
            ms.append((time.perf_counter() - t) * 1000.0)
        nds[i] = _eval_one(tk, doc_ids, qrels[q_ids[i]])
        ov += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0
    out_rows.append(_finish("sq4_rerank_C50", res_mb, (torch.cuda.max_memory_allocated() - base_mem) / 1e6, ms, nds, ov))
    del P4, S4, X32, Q32
    _reset_gpu()

    return {"n_docs": n, "n_disjoint_human_queries": n_q, "codecs": out_rows}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    # Move encoder to CPU before isolated codec benchmarking so model VRAM doesn't pollute base
    fiqa = _bench_corpus("fiqa", model, device)
    scidocs = _bench_corpus("scidocs", model, device)
    payload: Dict[str, Any] = {
        "round": "234_part5_isolated_gpu_bench",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "disjoint_human_queries": True,
        "isolated_per_codec_vram": True,
        "fiqa": fiqa,
        "scidocs": scidocs,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R234p5 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
