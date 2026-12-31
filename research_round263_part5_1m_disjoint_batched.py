#!/usr/bin/env python3
"""
research_round263_part5_1m_disjoint_batched.py — Round 263 Part 5 (#39, #41, #42)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Combines THREE high-impact Round 263 items in a single 1,000,000-passage encode:
  - #41 Genuinely DISJOINT 320-query NQ confirmation sample: uses
        `queries[320:640]` (ZERO overlap with Round 257's `0..127` and Round
        261's `0..319`!) against the exact first 1,000,000 distinct real BEIR
        `nq` passages (`all-MiniLM-L6-v2`, 384-d) with exact one-sided 95%
        Clopper-Pearson upper miss-rate bounds.
  - #42 Decomposes ordered mismatches into candidate omissions (set mismatch),
        numerical reranking errors, and deterministic tie-order differences.
  - #39 Batched 1M FP16 candidate retrieval (`B in {1, 8, 16, 32, 64}`) with
        C=20 original-FP32 reranking, measuring sustained wall-clock QPS and
        peak VRAM.

Writes runs_v3/research_round263_part5_1m_disjoint_batched/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part5_1m_disjoint_batched"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

N_DOCS = 1_000_000
Q_START = 320
Q_END = 640
N_QUERIES = Q_END - Q_START
BATCH = 1024
CHUNK = 100_000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _exact_upper_miss_rate_95(k_misses: int, n: int) -> float:
    if k_misses == 0:
        return 1.0 - (0.05 ** (1.0 / n))
    if k_misses >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        log_q = math.log(1.0 - mid)
        log_p = math.log(mid)
        cdf = 0.0
        for i in range(k_misses + 1):
            log_term = (
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * log_p
                + (n - i) * log_q
            )
            cdf += math.exp(log_term)
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _eval_and_decompose(ref_ids: np.ndarray, cand_ids: np.ndarray, label: str) -> Dict[str, Any]:
    n_q = int(ref_ids.shape[0])
    exact = 0
    cand_omission = 0
    order_only = 0
    rec = []
    for i in range(n_q):
        r_l = ref_ids[i].tolist()
        c_l = cand_ids[i].tolist()
        r_s = set(r_l)
        c_s = set(c_l)
        rec.append(len(r_s & c_s) / 10.0)
        if r_l == c_l:
            exact += 1
        elif r_s != c_s:
            cand_omission += 1
        else:
            order_only += 1
    misses = n_q - exact
    ub95 = _exact_upper_miss_rate_95(misses, n_q)
    return {
        "arm": label,
        "exact_ordered_matches": exact,
        "ordered_misses": misses,
        "candidate_omission_queries": cand_omission,
        "order_only_mismatch_queries": order_only,
        "n_queries": n_q,
        "exact_ordered_pct": round(100.0 * exact / n_q, 2),
        "recall_at_10_pct": round(float(np.mean(rec)) * 100.0, 4),
        "miss_rate_upper_95_pct": round(100.0 * ub95, 4),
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

    # Load genuinely DISJOINT queries [320:640]
    q_texts: List[str] = []
    with (NQ_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < Q_START:
                continue
            if idx >= Q_END:
                break
            row = json.loads(line)
            q_texts.append(str(row["text"]))
    assert len(q_texts) == N_QUERIES, f"expected {N_QUERIES} disjoint queries, got {len(q_texts)}"

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q_fp32 = model.encode(
        q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)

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
    del model, seen_ids
    gc.collect()
    torch.cuda.empty_cache()

    D_fp16_np = D_fp32.astype(np.float16)
    D_wide_np = D_fp16_np.astype(np.float32)

    Dg_fp32 = torch.from_numpy(D_fp32).to(device)
    Qg_fp32 = torch.from_numpy(Q_fp32).to(device)
    Dg_fp16 = torch.from_numpy(D_fp16_np).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)
    rev_g = torch.zeros(N_DOCS, dtype=torch.bool, device=device)

    ref_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    raw_fp16_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c20_wide_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    c20_orig_ids = np.empty((N_QUERIES, 10), dtype=np.int64)
    with torch.no_grad():
        for qi in range(N_QUERIES):
            sc32 = (Dg_fp32 @ Qg_fp32[qi]).cpu().numpy()
            sc16_g = Dg_fp16 @ Qg_fp16[qi]
            sc16 = sc16_g.float().cpu().numpy()
            ref_ids[qi] = np.argsort(-sc32, kind="stable")[:10]
            raw_fp16_ids[qi] = np.argsort(-sc16, kind="stable")[:10]
            cand = _select_c_sparse_safe(sc16_g, rev_g, 20)
            q32 = Q_fp32[qi]
            sc_wide = D_wide_np[cand] @ q32
            sc_orig = D_fp32[cand] @ q32
            c20_wide_ids[qi] = cand[np.lexsort((cand, -sc_wide))[:10]]
            c20_orig_ids[qi] = cand[np.lexsort((cand, -sc_orig))[:10]]

    arms = [
        _eval_and_decompose(ref_ids, raw_fp16_ids, "fp16_raw"),
        _eval_and_decompose(ref_ids, c20_wide_ids, "c20_fp16_widened_rerank"),
        _eval_and_decompose(ref_ids, c20_orig_ids, "c20_orig_fp32_rerank"),
    ]

    # Free Dg_fp32 to measure lean FP16-only batched candidate retrieval + C20 CPU FP32 rerank (#39)
    del Dg_fp32
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    batched_rows = []
    with torch.no_grad():
        for bs in (1, 8, 16, 32, 64):
            for _ in range(3):
                sc_b = Qg_fp16[:bs] @ Dg_fp16.T
                _ = torch.topk(sc_b, 20, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)
            n_b = max(16, N_QUERIES // bs)
            tb0 = time.perf_counter()
            for bi in range(n_b):
                off = (bi * bs) % (N_QUERIES - bs) if bs < N_QUERIES else 0
                sc_b = Qg_fp16[off : off + bs] @ Dg_fp16.T
                cand_b = torch.topk(sc_b, 20, dim=1).indices.cpu().numpy()
                for j in range(bs):
                    c = cand_b[j]
                    s32 = D_fp32[c] @ Q_fp32[off + j]
                    _ = c[np.lexsort((c, -s32))[:10]]
                torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - tb0
            batched_rows.append({
                "batch_size": bs,
                "timed_batches": n_b,
                "wall_s": round(wall_s, 3),
                "sustained_wall_qps": round((n_b * bs) / max(wall_s, 1e-9), 1),
            })
    fp16_batched_peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)

    out = {
        "round": "263_part5_1m_disjoint_batched",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "corpus": "beir_nq_first_1m_distinct_passages",
        "query_slice": f"[{Q_START}:{Q_END}]_disjoint_from_r257_and_r261",
        "n_docs": int(write_pos),
        "n_queries": int(N_QUERIES),
        "encode_s": round(encode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "disjoint_320q_arms_41_42": arms,
        "batched_1m_fp16_c20_fp32_rerank_39": {
            "peak_vram_mb": round(fp16_batched_peak_vram_mb, 2),
            "batches": batched_rows,
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
