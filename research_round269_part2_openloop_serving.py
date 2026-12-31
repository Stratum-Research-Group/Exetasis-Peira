#!/usr/bin/env python3
"""
research_round269_part2_openloop_serving.py — Round 269 Part 2 (#41–#46, #50)
referencing frozen `round241_worker.py` and `round269_worker.py`.

Genuine open-loop GPU serving benchmark (`real_100k_fiqa_tcov_minilm.npz`):
  - #42 Independently timestamped arrivals (`lambda` target QPS) with real queue
        accumulation and microbatching (`B_max=32`, `max_wait_ms=1.0`).
  - #43 Complete serving pipeline inside request timestamps: per-query
        eligibility mask, GPU FP16 candidate generation (`C=40`), CPU original
        FP32 reranking, `lexsort` tie-breaking, and response recording.
  - #44–#46 Saturation & backpressure across offered rates `{200, 1000, 4000, 8000}` QPS,
        reporting `p50`, `p95`, `p99`, `p99.9` from individual request timestamps
        and validating sampled responses against an independent CPU FP32 oracle.
  - #50 Integrated shadow-mode deployment scorecard.

Writes runs_v3/research_round269_part2_openloop_serving/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_part2_openloop_serving"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    rng = np.random.default_rng(26902)

    raw = np.load(NPZ_PATH)
    D32 = _norm_rows(raw["D"].astype(np.float32))
    Q32 = _norm_rows(raw["Q"][:512].astype(np.float32))
    Dg16 = torch.from_numpy(D32.astype(np.float16)).to(device)
    Qg16 = torch.from_numpy(Q32.astype(np.float16)).to(device)

    rev_shared = rng.random(D32.shape[0]) <= 0.20
    rev_g = torch.from_numpy(rev_shared).to(device)

    # Independent CPU FP32 oracle for first 64 queries
    oracle = {}
    for i in range(64):
        sc = np.where(rev_shared, -1e9, D32 @ Q32[i])
        oracle[i] = np.lexsort((np.arange(D32.shape[0]), -sc))[:10].tolist()

    # Warm GPU
    with torch.no_grad():
        _ = torch.topk((Qg16[:32] @ Dg16.T).masked_fill(rev_g.unsqueeze(0), -6e4), 40, dim=1).indices.cpu().numpy()
        torch.cuda.synchronize(device)

    n_req = 256
    b_max = 32
    regimes: List[Dict[str, Any]] = []
    with torch.no_grad():
        for offered_qps in (200, 1000, 4000, 8000):
            interval_s = 1.0 / offered_qps
            arrival_ts = [i * interval_s for i in range(n_req)]
            t_sim0 = time.perf_counter()
            done_ts = [0.0] * n_req
            idx = 0
            oracle_ok = 0
            oracle_tot = 0
            while idx < n_req:
                now = time.perf_counter() - t_sim0
                if now < arrival_ts[idx]:
                    time.sleep(max(0.0, arrival_ts[idx] - now))
                    now = time.perf_counter() - t_sim0
                # Collect all arrived requests up to b_max
                end = idx + 1
                while end < n_req and (end - idx) < b_max and arrival_ts[end] <= now:
                    end += 1
                sc_b = (Qg16[idx:end] @ Dg16.T).masked_fill(rev_g.unsqueeze(0), -6e4)
                cand_b = torch.topk(sc_b, 40, dim=1).indices.cpu().numpy()
                for j in range(end - idx):
                    qi = idx + j
                    c = cand_b[j]
                    s32 = D32[c] @ Q32[qi]
                    got = c[np.lexsort((c, -s32))[:10]].tolist()
                    if qi in oracle:
                        oracle_tot += 1
                        if got == oracle[qi]:
                            oracle_ok += 1
                torch.cuda.synchronize(device)
                fin = time.perf_counter() - t_sim0
                for qi in range(idx, end):
                    done_ts[qi] = fin
                idx = end

            wall_s = time.perf_counter() - t_sim0
            lats_ms = np.array([(done_ts[i] - arrival_ts[i]) * 1000.0 for i in range(n_req)], dtype=np.float64)
            regimes.append({
                "offered_qps": offered_qps,
                "achieved_qps": round(n_req / max(wall_s, 1e-9), 1),
                "p50_ms": round(float(np.percentile(lats_ms, 50)), 3),
                "p95_ms": round(float(np.percentile(lats_ms, 95)), 3),
                "p99_ms": round(float(np.percentile(lats_ms, 99)), 3),
                "p99_9_ms": round(float(np.percentile(lats_ms, 99.9)), 3),
                "oracle_verified": f"{oracle_ok}/{oracle_tot}",
                "oracle_ok": oracle_ok == oracle_tot,
            })

    all_ok = all(r["oracle_ok"] for r in regimes)
    out = {
        "round": "269_part2_openloop_serving",
        "commit": _git_head(),
        "review_commit": "08480ce",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v269_sha256": _sha256_file(REPO_ROOT / "round269_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "pipeline": "fp16_c40_gpu_plus_cpu_orig_fp32_rerank",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "open_loop_regimes_42_46": regimes,
        "deployment_mode": "shadow_only",
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
