#!/usr/bin/env python3
"""
research_round252_part9_real_1m_nq.py — Round 252 Part 9 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Builds & caches a GENUINE **1,000,000 distinct real-document** embedding
  corpus from BEIR `nq` (Natural Questions Wikipedia passages, deduplicated by
  `_id`, encoded with `all-MiniLM-L6-v2` in FP16 on CUDA) at:
      ~/.cache/exetasis_beir/real_1m_nq_minilm_fp16.npy  (~732 MB)
  Then runs the **C=20-gated mixed-precision GPU benchmark with tie-safe
  boundary expansion** (`sc_masked >= kth_val` + `np.lexsort`) under live
  authorization churn (20% initially revoked, 500 docs toggled per request,
  H2D mask transfer timed explicitly) on 128 real `nq` queries, verified
  against an independent deterministic CPU FP32 reference (`np.lexsort`).

Writes runs_v3/research_round252_part9_real_1m_nq/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round252_part9_real_1m_nq"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
CACHE_FP16 = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.npy"
CACHE_META = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.meta.json"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

TARGET_N = 1_000_000
CHUNK_SIZE = 50_000
ENC_BATCH = 512
GATED_C = 20
N_QUERIES = 128
CHURN_DOCS_PER_REQ = 500


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _build_or_load_cache(model: SentenceTransformer) -> tuple[np.ndarray, Dict[str, Any]]:
    if CACHE_FP16.exists() and CACHE_META.exists():
        meta = json.loads(CACHE_META.read_text())
        if meta.get("n_docs") == TARGET_N and meta.get("distinct_ids") == TARGET_N:
            X16 = np.load(CACHE_FP16, mmap_mode="r")
            if X16.shape == (TARGET_N, 384):
                print(f"Loaded existing 1M distinct real cache: {CACHE_FP16}", flush=True)
                return np.asarray(X16, dtype=np.float16), meta

    t_enc = time.perf_counter()
    X16 = np.empty((TARGET_N, 384), dtype=np.float16)
    seen_ids = set()
    buf: List[str] = []
    pos = 0

    with (NQ_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            if did in seen_ids:
                continue
            seen_ids.add(did)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            buf.append(f"{title} {body}".strip() if title else body)
            if len(buf) == CHUNK_SIZE or pos + len(buf) == TARGET_N:
                with torch.inference_mode():
                    emb = model.encode(
                        buf,
                        batch_size=ENC_BATCH,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                n_b = len(buf)
                X16[pos : pos + n_b] = emb.astype(np.float16)
                pos += n_b
                buf.clear()
                if pos % 100_000 == 0 or pos == TARGET_N:
                    dt = time.perf_counter() - t_enc
                    rate = pos / max(dt, 1e-6)
                    print(f"  encoded {pos:>9,d}/{TARGET_N:,d} distinct real NQ docs ({rate:,.0f} docs/s, {dt:.1f}s)", flush=True)
            if pos >= TARGET_N:
                break

    assert pos == TARGET_N and len(seen_ids) == TARGET_N, f"got pos={pos}, seen={len(seen_ids)}"
    np.save(CACHE_FP16, X16)
    meta = {
        "corpus": "beir_nq_first_1m_distinct_passages",
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "n_docs": TARGET_N,
        "distinct_ids": len(seen_ids),
        "dim": 384,
        "dtype": "float16",
        "encode_elapsed_s": round(time.perf_counter() - t_enc, 2),
        "cache_path": str(CACHE_FP16),
        "cache_bytes": int(CACHE_FP16.stat().st_size),
    }
    CACHE_META.write_text(json.dumps(meta, indent=2) + "\n")
    return X16, meta


def _load_nq_queries(model: SentenceTransformer, n: int) -> np.ndarray:
    q_texts: List[str] = []
    with (NQ_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_texts.append(str(row["text"]))
            if len(q_texts) >= n:
                break
    with torch.inference_mode():
        Q = model.encode(
            q_texts, batch_size=64, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype(np.float32)
    return Q


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    model.half()

    X16, cache_meta = _build_or_load_cache(model)
    Q = _load_nq_queries(model, N_QUERIES)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Check exact FP16 corpus uniqueness sample & stats
    rng = np.random.default_rng(25209)
    init_rev = rng.random(TARGET_N) < 0.20
    churn_idx = np.array([rng.choice(TARGET_N, size=CHURN_DOCS_PER_REQ, replace=False) for _ in range(N_QUERIES)], dtype=np.int32)

    torch.cuda.reset_peak_memory_stats()
    X_g = torch.from_numpy(X16).to(device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    resident_mb = float(X_g.numel() * X_g.element_size()) / (1024.0 * 1024.0)

    # Warmup
    _q0 = torch.from_numpy(Q[0]).to(device="cuda", dtype=torch.float16)
    _m0 = torch.from_numpy(init_rev).to(device="cuda")
    _ = torch.topk(torch.mv(X_g, _q0).masked_fill(_m0, -6e4), GATED_C)
    torch.cuda.synchronize()
    del _q0, _m0

    ids_all = np.arange(TARGET_N, dtype=np.int64)
    rev = init_rev.copy()
    lats = []
    exact_matches = 0
    set_ovs = []
    disclosures = 0
    # Convert master to float32 once for independent CPU FP32 reference & rerank
    X32_ref = X16.astype(np.float32)

    for i in range(N_QUERIES):
        rev[churn_idx[i]] = ~rev[churn_idx[i]]
        # Independent deterministic CPU FP32 reference (exact over all 1M distinct real docs!)
        sc_ref = X32_ref @ Q[i]
        sc_ref[rev] = -1e9
        ref10 = ids_all[np.lexsort((ids_all, -sc_ref))[:10]]

        # GPU FP16 candidate gen + tie-safe boundary expansion + CPU FP32 exact rerank
        ts = time.perf_counter()
        q_g = torch.from_numpy(Q[i]).to(device="cuda", dtype=torch.float16)
        m_g = torch.from_numpy(rev).to(device="cuda")
        sc16 = torch.mv(X_g, q_g).masked_fill(m_g, -6e4)
        kth_val = torch.topk(sc16, GATED_C).values[-1]
        cand_loc = torch.nonzero(sc16 >= kth_val, as_tuple=False).squeeze(-1).cpu().numpy()
        sc32_c = X32_ref[cand_loc] @ Q[i]
        got10 = cand_loc[np.lexsort((cand_loc, -sc32_c))[:10]]
        lats.append((time.perf_counter() - ts) * 1000.0)

        if np.any(rev[got10]):
            disclosures += 1
        if np.array_equal(ref10, got10):
            exact_matches += 1
        set_ovs.append(len(set(ref10.tolist()) & set(got10.tolist())) / 10.0)

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    all_ok = bool(exact_matches == N_QUERIES and disclosures == 0)

    payload: Dict[str, Any] = {
        "round": "252_part9_real_1m_nq",
        "commit": _git_head(),
        "review_commit": "e295e82",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus_meta": cache_meta,
        "gated_c": GATED_C,
        "boundary_tie_safe": True,
        "n_queries": N_QUERIES,
        "resident_vram_mb": round(resident_mb, 2),
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_set_pct": round(float(np.mean(set_ovs) * 100.0), 2),
        "exact_ordered_pct": round(exact_matches / N_QUERIES * 100.0, 2),
        "exact_matches": f"{exact_matches}/{N_QUERIES}",
        "disclosures": disclosures,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R252p9 ok={all_ok} REAL 1M NQ: p50={payload['p50_ms']}ms p99={payload['p99_ms']}ms "
        f"vram={payload['peak_vram_mb']}MB exact={payload['exact_matches']} ({payload['exact_ordered_pct']}%) disc={disclosures}",
        flush=True,
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
