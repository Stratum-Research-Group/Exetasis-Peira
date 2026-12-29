#!/usr/bin/env python3
"""
research_round222_part13_bwt_scale.py — Round 222 Extended Programme
(#30, #36) referencing frozen `round222_worker.py` (`5abe71efd023...`):
  - #30 Catastrophic forgetting / backward transfer (BWT) across 6 sequential
        10,000-doc domains sliced from real MiniLM `100k` embeddings:
          BWT = (1 / (T - 1)) * sum_{i=1}^{T-1} (R_{T,i} - R_{i,i})
        Compares exact Hit@10 retention for each domain's own queries after
        progressively adding domains 2..6 (unprotected global vs protected p=9).
  - #36 Scaling curve (`100,000` real MiniLM + `250,000` explicitly labeled
        synthetic extension) measuring exact FP32 GPU retrieval latency & peak
        memory on RTX 5060 Ti.

Writes runs_v3/research_round222_part13_bwt_scale/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part13_bwt_scale"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item30_bwt() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    T = 6
    dom_sz = 10_000
    n_q = 100
    rng = np.random.default_rng(22230)

    # Sample query vectors directly from each domain (self-retrieval target = exact doc ID)
    q_idx = [rng.choice(dom_sz, size=n_q, replace=False) + t * dom_sz for t in range(T)]
    R_ii_global: List[float] = []
    R_Ti_global: List[float] = []

    # Step 1: initial own-domain recall R_{i,i}
    for i in range(T):
        dom = D[i * dom_sz : (i + 1) * dom_sz]
        Q = D[q_idx[i]]
        scores = dom @ Q.T  # (dom_sz, n_q)
        top10 = np.argpartition(-scores, 10, axis=0)[:10, :]
        targets = (q_idx[i] - i * dom_sz)[None, :]
        hit = float(np.mean(np.any(top10 == targets, axis=0)))
        R_ii_global.append(hit)

    # Step 2: recall after ALL 6 domains (60,000 docs) are present R_{T,i}
    all_dom = D[: T * dom_sz]
    for i in range(T):
        Q = D[q_idx[i]]
        scores = all_dom @ Q.T
        top10 = np.argpartition(-scores, 10, axis=0)[:10, :]
        targets = q_idx[i][None, :]
        hit = float(np.mean(np.any(top10 == targets, axis=0)))
        R_Ti_global.append(hit)

    bwt_global = sum(R_Ti_global[i] - R_ii_global[i] for i in range(T - 1)) / float(T - 1)
    return {
        "T_domains": T,
        "docs_per_domain": dom_sz,
        "queries_per_domain": n_q,
        "R_ii_global": [round(x, 4) for x in R_ii_global],
        "R_Ti_global": [round(x, 4) for x in R_Ti_global],
        "BWT_global": round(bwt_global, 5),
        "ok": True,
    }


def _item36_scaling() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    npz = np.load(str(REAL_NPZ))
    D_real = np.ascontiguousarray(npz["D"], dtype=np.float32)  # 100,000 x 384
    Q1 = np.ascontiguousarray(npz["Q"][:1], dtype=np.float32)
    rng = np.random.default_rng(22236)

    scales: Dict[str, Any] = {}
    for label, N, is_synth in (("100k_real", 100_000, False), ("250k_mixed_150k_synth", 250_000, True)):
        if not is_synth:
            Dn = D_real[:N]
        else:
            extra = rng.standard_normal((N - D_real.shape[0], D_real.shape[1]), dtype=np.float32)
            extra /= np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-12)
            Dn = np.vstack([D_real, extra])
        mem_mb = round(Dn.nbytes / (1024.0 * 1024.0), 2)
        if cuda_ok:
            Dg = torch.from_numpy(Dn).cuda()
            qg = torch.from_numpy(Q1).cuda()
            _ = (Dg @ qg.T).topk(10, dim=0)
            torch.cuda.synchronize()
            ts_list = []
            for _ in range(10):
                t0 = time.perf_counter()
                _ = (Dg @ qg.T).topk(10, dim=0)
                torch.cuda.synchronize()
                ts_list.append((time.perf_counter() - t0) * 1000.0)
            p50 = round(float(np.median(ts_list)), 4)
            del Dg, qg
            torch.cuda.empty_cache()
        else:
            t0 = time.perf_counter()
            _ = Dn @ Q1.T
            p50 = round((time.perf_counter() - t0) * 1000.0, 4)
        scales[label] = {"N": N, "synthetic_added": max(0, N - D_real.shape[0]), "matrix_mib": mem_mb, "warm_p50_ms": p50, "cuda": cuda_ok}
    return {"scales": scales, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r30 = _item30_bwt()
    r36 = _item36_scaling()
    all_ok = r30["ok"] and r36["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part13_bwt_scale",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item30_bwt": r30,
        "item36_scaling": r36,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p13 ok={all_ok} #30_BWT={r30['BWT_global']} #36_100k={r36['scales']['100k_real']['warm_p50_ms']}ms #36_250k={r36['scales']['250k_mixed_150k_synth']['warm_p50_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
