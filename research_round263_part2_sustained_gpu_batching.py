#!/usr/bin/env python3
"""
research_round263_part2_sustained_gpu_batching.py — Round 263 Part 2 (#31, #34–#37)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Directly addresses ALL FOUR qualifications from Windows review 2f25116 on
Round 262 Part 1 GPU batching (`real_100k_fiqa_tcov_minilm.npz`, 100k x 384 FP32):
  - #31 Sustained throughput computed directly from `total_completed / wall_s`
        (not median batch duration).
  - #34 `1,000` timed batches per important batch size (`B in {1, 8, 16, 32, 64}`).
  - #35 Independent CPU FP32 reference validation (`100%` ordered agreement check).
  - #36 Compares shared fixed mask vs heterogeneous per-query masks (`B=32`).
  - #37 Tests sparse GPU retrieval with `0, 1, 4, 9, 10, 19, 20` eligible docs
        and confirms exact `min(10, eligible)` returned with ZERO ineligible IDs!

Writes runs_v3/research_round263_part2_sustained_gpu_batching/results.json
and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part2_sustained_gpu_batching"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

N_TIMED_BATCHES = 1000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _gpu_sparse_safe_topk(sc_row: torch.Tensor, rev_row: torch.Tensor, k: int = 10) -> List[int]:
    """Return exactly min(k, eligible_count) eligible indices in descending score order."""
    elig_cnt = int((~rev_row).sum().item())
    if elig_cnt == 0:
        return []
    take = min(k, elig_cnt)
    masked = sc_row.masked_fill(rev_row, -1e9)
    idx = torch.topk(masked, take).indices.cpu().numpy().tolist()
    return [int(i) for i in idx]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    raw = np.load(NPZ_PATH)
    D_np = _norm_rows(raw["D"].astype(np.float32))
    Q_np = _norm_rows(raw["Q"].astype(np.float32))
    N_DOCS = D_np.shape[0]
    rng = np.random.default_rng(26302)

    rev_shared_np = rng.random(N_DOCS) <= 0.20
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_shared_g = torch.from_numpy(rev_shared_np).to(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Independent CPU FP32 reference for first 64 queries under shared mask (#35)
    cpu_ref = np.empty((64, 10), dtype=np.int64)
    for i in range(64):
        sc = D_np @ Q_np[i]
        sc = np.where(rev_shared_np, -1e9, sc)
        cpu_ref[i] = np.argsort(-sc, kind="stable")[:10]

    # 1) Sustained 1,000-batch wall-clock throughput (#31, #34)
    sustained_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for bs in (1, 8, 16, 32, 64):
            # Warmup
            for _ in range(10):
                sc = (Qg[:bs] @ Dg.T).masked_fill(rev_shared_g.unsqueeze(0), -1e9)
                _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)

            lats = np.empty(N_TIMED_BATCHES, dtype=np.float64)
            t_wall0 = time.perf_counter()
            for bi in range(N_TIMED_BATCHES):
                off = (bi * bs) % (Q_np.shape[0] - bs)
                tb0 = time.perf_counter()
                sc = (Qg[off : off + bs] @ Dg.T).masked_fill(rev_shared_g.unsqueeze(0), -1e9)
                idx = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
                torch.cuda.synchronize(device)
                lats[bi] = (time.perf_counter() - tb0) * 1000.0
                if bi == 0:
                    # Validate against independent CPU FP32 oracle for off=0..min(bs,64)
                    chk_n = min(bs, 64)
                    oracle_ok = int(sum(1 for j in range(chk_n) if np.array_equal(idx[j], cpu_ref[off + j])))
            wall_s = time.perf_counter() - t_wall0
            total_reqs = N_TIMED_BATCHES * bs
            sustained_qps = total_reqs / max(wall_s, 1e-9)
            sustained_rows.append({
                "batch_size": bs,
                "timed_batches": N_TIMED_BATCHES,
                "total_completed_reqs": total_reqs,
                "wall_s": round(wall_s, 3),
                "sustained_wall_qps": round(sustained_qps, 1),
                "batch_p50_ms": round(float(np.percentile(lats, 50)), 3),
                "batch_p99_ms": round(float(np.percentile(lats, 99)), 3),
                "cpu_oracle_matches_b0": f"{oracle_ok}/{min(bs, 64)}",
                "cpu_oracle_ok": oracle_ok == min(bs, 64),
            })

    # 2) Shared mask vs heterogeneous per-query masks at B=32 (#36)
    bs_het = 32
    het_masks_np = rng.random((bs_het, N_DOCS)) <= 0.20
    het_masks_g = torch.from_numpy(het_masks_np).to(device)
    with torch.no_grad():
        for _ in range(5):
            sc = (Qg[:bs_het] @ Dg.T).masked_fill(het_masks_g, -1e9)
            _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
        torch.cuda.synchronize(device)
        t_h0 = time.perf_counter()
        het_iters = 200
        for _ in range(het_iters):
            sc = (Qg[:bs_het] @ Dg.T).masked_fill(het_masks_g, -1e9)
            _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)
        het_wall = time.perf_counter() - t_h0
        het_qps = (het_iters * bs_het) / max(het_wall, 1e-9)

    # 3) Sparse eligibility controls: 0, 1, 4, 9, 10, 19, 20 eligible docs (#37)
    sparse_controls = []
    all_sparse_ok = True
    with torch.no_grad():
        sc0 = Dg @ Qg[0]
        for elig_n in (0, 1, 4, 9, 10, 19, 20):
            rev_sp = torch.ones(N_DOCS, dtype=torch.bool, device=device)
            if elig_n > 0:
                chosen = rng.choice(N_DOCS, size=elig_n, replace=False)
                rev_sp[torch.from_numpy(chosen).to(device)] = False
                chosen_set = set(int(x) for x in chosen)
            else:
                chosen_set = set()
            got = _gpu_sparse_safe_topk(sc0, rev_sp, k=10)
            inelig = sum(1 for g in got if g not in chosen_set)
            ok = (len(got) == min(10, elig_n)) and (inelig == 0)
            all_sparse_ok = all_sparse_ok and ok
            sparse_controls.append({
                "eligible_count": elig_n,
                "returned_count": len(got),
                "expected_count": min(10, elig_n),
                "ineligible_returned": inelig,
                "ok": ok,
            })

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
    all_ok = all(r["cpu_oracle_ok"] for r in sustained_rows) and all_sparse_ok

    out = {
        "round": "263_part2_sustained_gpu_batching",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "n_docs": int(N_DOCS),
        "dim": 384,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sustained_1000_batch_31_34_35": sustained_rows,
        "heterogeneous_mask_b32_36": {
            "timed_batches": het_iters,
            "batch_size": bs_het,
            "wall_s": round(het_wall, 3),
            "sustained_wall_qps": round(het_qps, 1),
        },
        "sparse_eligibility_gpu_37": {
            "controls": sparse_controls,
            "all_7_ok": all_sparse_ok,
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
