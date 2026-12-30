#!/usr/bin/env python3
"""
research_round249_part7_1m_live_auth.py — Round 249 Part 7 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Authenticated GPU serving benchmark under LIVE per-request authorization
  churn, real MiniLM queries, explicit H2D transfer accounting, peak VRAM,
  and exact FP32 reference validation:
    - 100,000 docs: 100% real cached BEIR MiniLM (`real_100k_fiqa_tcov_minilm.npz`)
    - 1,000,000 docs: explicitly labeled sign-flipped augmentation of real 100k
    - Queries: 128 REAL `scifact` test queries encoded with `all-MiniLM-L6-v2`
    - Authorization churn: starts at 20% revoked; every query toggles 500 docs
      and transfers the updated mask H2D to GPU (measuring `mask_h2d_ms`,
      `compute_ms`, and `total_ms` p50/p99 separately)
    - Compares GPU FP16 vs GPU FP32 reference (exact ordered-ID % & top-10 set %)
    - Verifies 0 revoked disclosures across EVERY single request!

Writes runs_v3/research_round249_part7_1m_live_auth/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round249_part7_1m_live_auth"
REAL_100K = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

N_QUERIES = 128
CHURN_DOCS_PER_REQ = 500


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


def _bench_live_auth(
    X_cpu: np.ndarray,
    Q_cpu: np.ndarray,
    init_rev: np.ndarray,
    churn_idx: np.ndarray,
    dtype: torch.dtype,
    name: str,
    ref_topk: np.ndarray | None = None,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    X_gpu = torch.from_numpy(X_cpu).to(device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    resident_mb = float(X_gpu.numel() * X_gpu.element_size()) / (1024.0 * 1024.0)
    mask_mb = float(init_rev.nbytes) / (1024.0 * 1024.0)
    neg_inf = -1e9 if dtype == torch.float32 else -6e4

    # Warm-up
    _q0 = torch.from_numpy(Q_cpu[0]).to(device="cuda", dtype=dtype)
    _m0 = torch.from_numpy(init_rev).to(device="cuda")
    _ = torch.topk(torch.mv(X_gpu, _q0).masked_fill(_m0, neg_inf), 10)
    torch.cuda.synchronize()
    del _q0, _m0

    n_q = Q_cpu.shape[0]
    rev_cur = init_rev.copy()
    h2d_ms: List[float] = []
    cmp_ms: List[float] = []
    tot_ms: List[float] = []
    topks = np.empty((n_q, 10), dtype=np.int64)
    disclosures = 0

    for i in range(n_q):
        # Live authorization churn applied before request i
        rev_cur[churn_idx[i]] = ~rev_cur[churn_idx[i]]

        t0 = time.perf_counter()
        q_g = torch.from_numpy(Q_cpu[i]).to(device="cuda", dtype=dtype)
        m_g = torch.from_numpy(rev_cur).to(device="cuda")
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        sc = torch.mv(X_gpu, q_g).masked_fill(m_g, neg_inf)
        tk = torch.topk(sc, 10).indices
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        idx = tk.cpu().numpy()
        t3 = time.perf_counter()

        h2d_ms.append((t1 - t0) * 1000.0)
        cmp_ms.append((t2 - t1) * 1000.0)
        tot_ms.append((t3 - t0) * 1000.0)
        topks[i] = idx
        if np.any(rev_cur[idx]):
            disclosures += 1

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    set_ov = 100.0
    exact_ord = 100.0
    if ref_topk is not None:
        set_ov = float(np.mean([len(set(ref_topk[i].tolist()) & set(topks[i].tolist())) / 10.0 for i in range(n_q)]) * 100.0)
        exact_ord = float(np.mean([np.array_equal(ref_topk[i], topks[i]) for i in range(n_q)]) * 100.0)

    del X_gpu
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "backend": name,
        "resident_corpus_mb": round(resident_mb, 2),
        "auth_mask_mb": round(mask_mb, 3),
        "peak_vram_mb": round(peak_mb, 2),
        "h2d_p50_ms": round(float(np.median(h2d_ms)), 3),
        "h2d_p99_ms": round(float(np.quantile(h2d_ms, 0.99)), 3),
        "compute_p50_ms": round(float(np.median(cmp_ms)), 3),
        "compute_p99_ms": round(float(np.quantile(cmp_ms, 0.99)), 3),
        "total_p50_ms": round(float(np.median(tot_ms)), 3),
        "total_p99_ms": round(float(np.quantile(tot_ms, 0.99)), 3),
        "top10_set_overlap_pct": round(set_ov, 2),
        "exact_ordered_top10_pct": round(exact_ord, 2),
        "disclosures": disclosures,
        "_topks": topks,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(REAL_100K)
    key = "X" if "X" in npz.files else npz.files[0]
    base = np.asarray(npz[key], dtype=np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    Q = _load_real_queries(N_QUERIES)

    rng = np.random.default_rng(24907)
    scales: List[Dict[str, Any]] = []
    for n_docs, prov in (
        (100_000, "real_100k_fiqa_tcov_minilm"),
        (1_000_000, "sign_flipped_augmentation_of_real_100k"),
    ):
        X = _build_corpus(base, n_docs, seed=24907 + n_docs)
        init_rev = rng.random(n_docs) < 0.20
        churn_idx = np.array([rng.choice(n_docs, size=CHURN_DOCS_PER_REQ, replace=False) for _ in range(N_QUERIES)], dtype=np.int32)

        r32 = _bench_live_auth(X, Q, init_rev, churn_idx, torch.float32, "gpu_fp32")
        ref_tk = r32.pop("_topks")
        r16 = _bench_live_auth(X, Q, init_rev, churn_idx, torch.float16, "gpu_fp16", ref_topk=ref_tk)
        r16.pop("_topks")

        scales.append({
            "n_docs": n_docs,
            "corpus_provenance": prov,
            "initial_revoked_pct": 20.0,
            "churn_docs_per_req": CHURN_DOCS_PER_REQ,
            "n_queries": N_QUERIES,
            "runs": [r32, r16],
        })
        print(
            f"  N={n_docs:>9,d} ({prov}): "
            f"FP32 tot={r32['total_p50_ms']}/{r32['total_p99_ms']}ms (h2d={r32['h2d_p50_ms']}ms, vram={r32['peak_vram_mb']}MB, disc={r32['disclosures']}) | "
            f"FP16 tot={r16['total_p50_ms']}/{r16['total_p99_ms']}ms (h2d={r16['h2d_p50_ms']}ms, vram={r16['peak_vram_mb']}MB, set={r16['top10_set_overlap_pct']}%, ord={r16['exact_ordered_top10_pct']}%, disc={r16['disclosures']})"
        )
        del X
        gc.collect()

    total_disc = sum(rr["disclosures"] for s in scales for rr in s["runs"])
    payload: Dict[str, Any] = {
        "round": "249_part7_1m_live_auth",
        "commit": _git_head(),
        "review_commit": "942f048",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "query_provenance": f"first_{N_QUERIES}_scifact_queries_minilm_l6",
        "total_disclosures": total_disc,
        "scales": scales,
        "all_ok": bool(total_disc == 0),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R249p7 ok={payload['all_ok']} total_disclosures={total_disc} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
