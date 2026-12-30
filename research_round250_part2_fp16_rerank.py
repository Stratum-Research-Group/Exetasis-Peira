#!/usr/bin/env python3
"""
research_round250_part2_fp16_rerank.py — Round 250 Part 2 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Million-document mixed-precision authenticated retrieval:
    - FP16 candidate generation (`C in {20, 32, 50}`) + tie-safe FP32 exact
      reranking of only the `C` gathered candidate rows (from CPU FP32 master
      corpus or resident FP32) against exact GPU FP32 reference.
    - 100,000 real cached BEIR MiniLM docs (`real_100k_fiqa_tcov_minilm.npz`)
    - 1,000,000 docs (explicitly labeled `sign_flipped_augmentation_of_real_100k`)
    - 128 real `scifact` test queries (`all-MiniLM-L6-v2`)
    - Live authorization churn: 20% initially revoked, 500 docs toggled per req
      with full H2D mask transfer timed explicitly
    - Reports exact ordered top-10 agreement %, top-10 set %, p50/p99 ms,
      peak VRAM MB, and 0 revoked disclosures.

Writes runs_v3/research_round250_part2_fp16_rerank/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round250_part2_fp16_rerank"
REAL_100K = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

N_QUERIES = 128
CHURN_DOCS_PER_REQ = 500
CAND_SIZES = [20, 32, 50]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_real_queries(n: int) -> np.ndarray:
    q_all: Dict[str, str] = {}
    with (SCIFACT_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qids = sorted(q_all.keys())[:n]
    texts = [q_all[q] for q in qids]
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return Q


def _build_corpus(base: np.ndarray, target_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if target_n <= base.shape[0]:
        return base[:target_n].copy()
    chunks = [base]
    need = target_n - base.shape[0]
    while need > 0:
        take = min(base.shape[0], need)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=base.shape[1])
        chunks.append(base[:take] * signs[None, :])
        need -= take
    return np.concatenate(chunks, axis=0)


def _exact_fp32_ref(X_cpu: np.ndarray, Q_cpu: np.ndarray, init_rev: np.ndarray, churn_idx: np.ndarray) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    X_g = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float32)
    rev = init_rev.copy()
    topks = np.empty((Q_cpu.shape[0], 10), dtype=np.int64)
    lats = []
    disc = 0
    for i in range(Q_cpu.shape[0]):
        rev[churn_idx[i]] = ~rev[churn_idx[i]]
        t0 = time.perf_counter()
        q_g = torch.from_numpy(Q_cpu[i]).to(device="cuda", dtype=torch.float32)
        m_g = torch.from_numpy(rev).to(device="cuda")
        sc = torch.mv(X_g, q_g).masked_fill(m_g, -1e9)
        tk = torch.topk(sc, 10).indices
        torch.cuda.synchronize()
        idx = tk.cpu().numpy()
        lats.append((time.perf_counter() - t0) * 1000.0)
        topks[i] = idx
        if np.any(rev[idx]):
            disc += 1
    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    del X_g
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "backend": "gpu_fp32_ref",
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_set_pct": 100.0,
        "exact_ordered_pct": 100.0,
        "disclosures": disc,
        "_topks": topks,
    }


def _bench_mixed(
    X_cpu: np.ndarray,
    Q_cpu: np.ndarray,
    init_rev: np.ndarray,
    churn_idx: np.ndarray,
    cand_c: int,
    ref_topk: np.ndarray,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    X_g = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    # Warm-up
    _q0 = torch.from_numpy(Q_cpu[0]).to(device="cuda", dtype=torch.float16)
    _m0 = torch.from_numpy(init_rev).to(device="cuda")
    _ = torch.topk(torch.mv(X_g, _q0).masked_fill(_m0, -6e4), max(cand_c, 10))
    torch.cuda.synchronize()
    del _q0, _m0

    n_q = Q_cpu.shape[0]
    rev = init_rev.copy()
    lats = []
    topks = np.empty((n_q, 10), dtype=np.int64)
    disc = 0
    for i in range(n_q):
        rev[churn_idx[i]] = ~rev[churn_idx[i]]
        t0 = time.perf_counter()
        q_g = torch.from_numpy(Q_cpu[i]).to(device="cuda", dtype=torch.float16)
        m_g = torch.from_numpy(rev).to(device="cuda")
        sc16 = torch.mv(X_g, q_g).masked_fill(m_g, -6e4)
        c_idx = torch.topk(sc16, cand_c).indices.cpu().numpy()
        # Tie-safe FP32 exact rerank on CPU master vectors (no full FP32 VRAM!)
        sc32 = X_cpu[c_idx] @ Q_cpu[i]
        ord_idx = c_idx[np.lexsort((c_idx, -sc32))[:10]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        topks[i] = ord_idx
        if np.any(rev[ord_idx]):
            disc += 1

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    set_ov = float(np.mean([len(set(ref_topk[i].tolist()) & set(topks[i].tolist())) / 10.0 for i in range(n_q)]) * 100.0)
    exact_ord = float(np.mean([np.array_equal(ref_topk[i], topks[i]) for i in range(n_q)]) * 100.0)
    del X_g
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "backend": f"gpu_fp16_rerank_c{cand_c}",
        "cand_c": cand_c,
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_set_pct": round(set_ov, 2),
        "exact_ordered_pct": round(exact_ord, 2),
        "mismatched_queries": int(sum(1 for i in range(n_q) if not np.array_equal(ref_topk[i], topks[i]))),
        "disclosures": disc,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(REAL_100K)
    key = "X" if "X" in npz.files else npz.files[0]
    base = np.asarray(npz[key], dtype=np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    Q = _load_real_queries(N_QUERIES)

    rng = np.random.default_rng(25002)
    scales = []
    for n_docs, prov in (
        (100_000, "real_100k_fiqa_tcov_minilm"),
        (1_000_000, "sign_flipped_augmentation_of_real_100k"),
    ):
        X = _build_corpus(base, n_docs, seed=25002 + n_docs)
        init_rev = rng.random(n_docs) < 0.20
        churn_idx = np.array([rng.choice(n_docs, size=CHURN_DOCS_PER_REQ, replace=False) for _ in range(N_QUERIES)], dtype=np.int32)
        ref = _exact_fp32_ref(X, Q, init_rev, churn_idx)
        ref_tk = ref.pop("_topks")
        runs = [ref]
        for c in CAND_SIZES:
            rr = _bench_mixed(X, Q, init_rev, churn_idx, c, ref_tk)
            runs.append(rr)
            print(
                f"  N={n_docs:>9,d} C={c:2d}: p50={rr['p50_ms']}ms p99={rr['p99_ms']}ms "
                f"vram={rr['peak_vram_mb']}MB set={rr['top10_set_pct']}% ord={rr['exact_ordered_pct']}% "
                f"(miss={rr['mismatched_queries']}/{N_QUERIES}, disc={rr['disclosures']})"
            )
        scales.append({"n_docs": n_docs, "corpus_provenance": prov, "runs": runs})
        del X
        gc.collect()

    total_disc = sum(rr["disclosures"] for s in scales for rr in s["runs"])
    best_ord = all(s["runs"][-1]["exact_ordered_pct"] == 100.0 for s in scales)
    payload: Dict[str, Any] = {
        "round": "250_part2_fp16_rerank",
        "commit": _git_head(),
        "review_commit": "a215434",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_disclosures": total_disc,
        "c50_exact_ordered_100pct": best_ord,
        "scales": scales,
        "all_ok": bool(total_disc == 0 and best_ord),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R250p2 ok={payload['all_ok']} disc={total_disc} c50_exact={best_ord} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
