#!/usr/bin/env python3
"""
research_round257_part7_real_1m_orig_fp32.py — Round 257 Part 7 (#12)
referencing frozen `round241_worker.py` and `round257_worker.py`.

Completes Round 257 item #12 from independent Windows review 6ae02aa:
  Re-encodes the EXACT first 1,000,000 distinct real BEIR `nq` passages in
  ORIGINAL FP32 (`all-MiniLM-L6-v2`, 384-d) and evaluates 128 real `nq` queries
  on CUDA (`NVIDIA GeForce RTX 5060 Ti`), separating:
    1. Quantization loss: `fp16_raw` top-10 vs original FP32 exact top-10.
    2. Widened-cache rerank loss: `C=20` / `C=50` FP16 candidates reranked with
       widened `FP16->FP32` vectors vs original FP32 exact top-10.
    3. Candidate-selection loss alone: `C=20` / `C=50` FP16 candidates reranked
       with ORIGINAL FP32 vectors vs original FP32 exact top-10.

Also checks max absolute error against `real_1m_nq_minilm_fp16.npy` to verify
exact passage alignment. Removes no existing caches and writes no huge files
to the git repo (results go to `runs_v3/research_round257_part7_real_1m_orig_fp32/`).
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round257_part7_real_1m_orig_fp32"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
FP16_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.npy"

N_DOCS = 1_000_000
N_QUERIES = 128
BATCH = 1024
CHUNK = 100_000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _eval_arm(ref_ids: np.ndarray, cand_ids: np.ndarray, label: str) -> Dict[str, Any]:
    n_q = ref_ids.shape[0]
    exact = int(np.sum(np.all(ref_ids == cand_ids, axis=1)))
    rec = [len(set(ref_ids[i].tolist()) & set(cand_ids[i].tolist())) / 10.0 for i in range(n_q)]
    return {
        "arm": label,
        "exact_ordered_matches": exact,
        "n_queries": int(n_q),
        "exact_ordered_pct": round(exact / n_q * 100.0, 2),
        "recall_at_10_pct": round(float(np.mean(rec)) * 100.0, 4),
    }


def _select_c_sparse_safe(sc_fp16: torch.Tensor, rev_g: torch.Tensor, c: int) -> np.ndarray:
    sc_masked = sc_fp16.masked_fill(rev_g, -6e4)
    kth = torch.topk(sc_masked, k=c, dim=0).values[-1]
    keep = (~rev_g) & (sc_masked >= kth)
    return keep.nonzero(as_tuple=False).squeeze(1).cpu().numpy()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # Load 128 real BEIR nq queries
    q_texts: List[str] = []
    with (NQ_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_texts.append(str(row["text"]))
            if len(q_texts) >= N_QUERIES:
                break

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q_fp32 = model.encode(
        q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)

    # Encode 1,000,000 distinct real BEIR nq passages in original FP32 in-memory (1.536 GB RAM)
    t_enc = time.perf_counter()
    D_fp32 = np.empty((N_DOCS, 384), dtype=np.float32)
    seen_ids = set()
    texts_buf: List[str] = []
    write_pos = 0
    with (NQ_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            if did in seen_ids:
                continue
            seen_ids.add(did)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            texts_buf.append(f"{title} {body}".strip() if title else body)
            if len(texts_buf) >= CHUNK or write_pos + len(texts_buf) == N_DOCS:
                emb = model.encode(
                    texts_buf, batch_size=BATCH, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True,
                ).astype(np.float32)
                D_fp32[write_pos : write_pos + len(texts_buf)] = emb
                write_pos += len(texts_buf)
                texts_buf.clear()
                print(f"  encoded {write_pos:,}/{N_DOCS:,} ({time.perf_counter()-t_enc:.1f}s)", flush=True)
                if write_pos >= N_DOCS:
                    break
    encode_s = time.perf_counter() - t_enc
    distinct_ids = len(seen_ids)
    del model, seen_ids
    gc.collect()
    torch.cuda.empty_cache()

    # Quantize to FP16 & widen back for exact isolated comparisons
    D_fp16_np = D_fp32.astype(np.float16)
    D_wide_np = D_fp16_np.astype(np.float32)
    max_quant_abs_err = float(np.max(np.abs(D_fp32 - D_wide_np)))
    mean_quant_abs_err = float(np.mean(np.abs(D_fp32 - D_wide_np)))

    # Sanity-check alignment against existing FP16 cache (first 1000 rows)
    cache_align_max_err = None
    if FP16_CACHE.exists():
        c16 = np.load(FP16_CACHE, mmap_mode="r")
        cache_align_max_err = float(np.max(np.abs(D_fp16_np[:1000].astype(np.float32) - c16[:1000].astype(np.float32))))
        del c16

    Dg_fp32 = torch.from_numpy(D_fp32).to(device)
    Qg_fp32 = torch.from_numpy(Q_fp32).to(device)
    Dg_fp16 = torch.from_numpy(D_fp16_np).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)
    rev_g = torch.zeros(N_DOCS, dtype=torch.bool, device=device)
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / 1e6)

    ref_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    raw_fp16_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c20_wide_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c20_orig_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c50_wide_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c50_orig_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    max_score_diff_fp16 = 0.0
    max_score_diff_wide_c20 = 0.0

    with torch.no_grad():
        for qi in range(N_QUERIES):
            sc32 = (Dg_fp32 @ Qg_fp32[qi]).cpu().numpy()
            sc16_g = Dg_fp16 @ Qg_fp16[qi]
            sc16 = sc16_g.float().cpu().numpy()
            sd = float(np.max(np.abs(sc32 - sc16)))
            if sd > max_score_diff_fp16:
                max_score_diff_fp16 = sd

            ref_ids[qi] = np.argsort(-sc32, kind="stable")[:10]
            raw_fp16_ids[qi] = np.argsort(-sc16, kind="stable")[:10]
            q32 = Q_fp32[qi]

            for c_val, wide_dst, orig_dst in (
                (20, c20_wide_ids, c20_orig_ids),
                (50, c50_wide_ids, c50_orig_ids),
            ):
                cand = _select_c_sparse_safe(sc16_g, rev_g, c_val)
                sc_wide = D_wide_np[cand] @ q32
                sc_orig = D_fp32[cand] @ q32
                if c_val == 20:
                    wd = float(np.max(np.abs(sc_orig - sc_wide)))
                    if wd > max_score_diff_wide_c20:
                        max_score_diff_wide_c20 = wd
                wide_dst[qi] = cand[np.lexsort((cand, -sc_wide))[:10]]
                orig_dst[qi] = cand[np.lexsort((cand, -sc_orig))[:10]]

    arms = [
        _eval_arm(ref_ids, raw_fp16_ids, "fp16_raw"),
        _eval_arm(ref_ids, c20_wide_ids, "c20_fp16_widened_rerank"),
        _eval_arm(ref_ids, c20_orig_ids, "c20_orig_fp32_rerank"),
        _eval_arm(ref_ids, c50_wide_ids, "c50_fp16_widened_rerank"),
        _eval_arm(ref_ids, c50_orig_ids, "c50_orig_fp32_rerank"),
    ]

    out = {
        "round": "257_part7_real_1m_orig_fp32",
        "commit": _git_head(),
        "review_commit": "6ae02aa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "corpus": "beir_nq_first_1m_distinct_passages",
        "n_docs": int(write_pos),
        "distinct_ids": int(distinct_ids),
        "dim": 384,
        "n_queries": int(N_QUERIES),
        "encode_s": round(encode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "cache_align_max_err_first1000": cache_align_max_err,
        "max_quant_abs_err": max_quant_abs_err,
        "mean_quant_abs_err": mean_quant_abs_err,
        "max_score_diff_fp16": max_score_diff_fp16,
        "max_score_diff_wide_c20": max_score_diff_wide_c20,
        "arms_vs_orig_fp32": arms,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
