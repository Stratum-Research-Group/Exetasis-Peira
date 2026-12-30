#!/usr/bin/env python3
"""
research_round241_part10_1m_frontier.py — Round 241 Part 10 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Authenticated retrieval frontier at 100k, 500k, and 1,000,000 documents
  (d=384, built from real cached `real_100k_fiqa_tcov_minilm.npz` with
  deterministic orthogonal sign flips for 500k/1M scale):
    - Live authorization mask (20% revoked documents, verifying 0 disclosures)
    - Compares GPU FP16 vs GPU FP32 (plus CPU FP32 at 100k)
    - Reports resident MB, peak VRAM MB, p50/p95/p99 ms per query, and
      Top-10 overlap vs GPU FP32.

Writes runs_v3/research_round241_part10_1m_frontier/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part10_1m_frontier"
REAL_100K = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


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


def _bench_gpu(X_cpu: np.ndarray, Q_cpu: np.ndarray, rev_mask_cpu: np.ndarray, dtype: torch.dtype, name: str, ref_topk: np.ndarray | None = None) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    X_gpu = torch.from_numpy(X_cpu).to(device="cuda", dtype=dtype, non_blocking=False)
    Q_gpu = torch.from_numpy(Q_cpu).to(device="cuda", dtype=dtype, non_blocking=False)
    rev_gpu = torch.from_numpy(rev_mask_cpu).to(device="cuda")
    torch.cuda.synchronize()
    resident_mb = float(X_gpu.numel() * X_gpu.element_size()) / (1024.0 * 1024.0)

    # Warm-up
    _ = torch.topk(torch.mv(X_gpu, Q_gpu[0]).masked_fill(rev_gpu, -1e9 if dtype == torch.float32 else -6e4), 10)
    torch.cuda.synchronize()

    n_q = Q_cpu.shape[0]
    neg_inf = -1e9 if dtype == torch.float32 else -6e4
    lats: List[float] = []
    topks = np.empty((n_q, 10), dtype=np.int64)
    disclosures = 0
    for i in range(n_q):
        t0 = time.perf_counter()
        sc = torch.mv(X_gpu, Q_gpu[i])
        sc = sc.masked_fill(rev_gpu, neg_inf)
        tk = torch.topk(sc, 10).indices
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        idx = tk.cpu().numpy()
        topks[i] = idx
        if np.any(rev_mask_cpu[idx]):
            disclosures += 1

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    ov = 100.0
    if ref_topk is not None:
        ov = float(np.mean([len(set(ref_topk[i].tolist()) & set(topks[i].tolist())) / 10.0 for i in range(n_q)]) * 100.0)

    del X_gpu, Q_gpu, rev_gpu
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "backend": name,
        "resident_mb": round(resident_mb, 2),
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_overlap_pct": round(ov, 2),
        "disclosures": disclosures,
        "_topks": topks,
    }


def _bench_cpu(X_cpu: np.ndarray, Q_cpu: np.ndarray, rev_mask_cpu: np.ndarray, ref_topk: np.ndarray) -> Dict[str, Any]:
    n_q = min(16, Q_cpu.shape[0])
    lats: List[float] = []
    ov = []
    disclosures = 0
    for i in range(n_q):
        t0 = time.perf_counter()
        sc = X_cpu @ Q_cpu[i]
        sc[rev_mask_cpu] = -1e9
        tk = np.argpartition(-sc, 10)[:10]
        tk = tk[np.argsort(-sc[tk])]
        lats.append((time.perf_counter() - t0) * 1000.0)
        if np.any(rev_mask_cpu[tk]):
            disclosures += 1
        ov.append(len(set(ref_topk[i].tolist()) & set(tk.tolist())) / 10.0)
    return {
        "backend": "cpu_fp32",
        "resident_mb": round(float(X_cpu.nbytes) / (1024.0 * 1024.0), 2),
        "peak_vram_mb": 0.0,
        "p50_ms": round(float(np.median(lats)), 3),
        "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_overlap_pct": round(float(np.mean(ov) * 100.0), 2),
        "disclosures": disclosures,
        "n_queries": n_q,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(REAL_100K)
    key = "X" if "X" in npz.files else npz.files[0]
    base = np.asarray(npz[key], dtype=np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(24115)
    Q = rng.standard_normal((64, base.shape[1])).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    results: List[Dict[str, Any]] = []
    for n_docs in (100_000, 500_000, 1_000_000):
        X = _build_corpus(base, n_docs, seed=24115 + n_docs)
        rev_mask = rng.random(n_docs) < 0.20
        r32 = _bench_gpu(X, Q, rev_mask, torch.float32, "gpu_fp32")
        ref_tk = r32.pop("_topks")
        r16 = _bench_gpu(X, Q, rev_mask, torch.float16, "gpu_fp16", ref_topk=ref_tk)
        r16.pop("_topks")
        row: Dict[str, Any] = {"n_docs": n_docs, "revoked_pct": 20.0, "runs": [r32, r16]}
        if n_docs == 100_000:
            row["runs"].append(_bench_cpu(X, Q, rev_mask, ref_tk))
        results.append(row)
        print(
            f"  N={n_docs:>9,d}: "
            f"FP32={r32['p50_ms']:.3f}ms(p99={r32['p99_ms']:.3f},{r32['resident_mb']:.0f}MB) "
            f"FP16={r16['p50_ms']:.3f}ms(p99={r16['p99_ms']:.3f},{r16['resident_mb']:.0f}MB,ov={r16['top10_overlap_pct']:.1f}%)"
        )
        del X
        gc.collect()

    total_disc = sum(rr["disclosures"] for row in results for rr in row["runs"])
    all_ok = bool(total_disc == 0)
    payload: Dict[str, Any] = {
        "round": "241_part10_1m_frontier",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_disclosures": total_disc,
        "scales": results,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p10 ok={all_ok} total_disclosures={total_disc} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
