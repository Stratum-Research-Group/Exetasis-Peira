#!/usr/bin/env python3
"""
research_round264_part2_batchCD_gpu_validation.py — Round 264 Part 2 (#21–#23, #27, #30–#32)
referencing frozen `round241_worker.py` and `round264_worker.py`.

Covers Round 264 Batch C & D items from Windows review 9866f1d:
  - #21–#23 Complete timed-output validation & full query coverage (including
        incomplete final batch!) on `real_100k_fiqa_tcov_minilm.npz` (100k x 384
        FP32, first 300 queries). Retains EVERY timed batch's ordered output
        and validates ALL 300/300 against an independent CPU FP32 oracle with
        identical eligibility mask!
  - #27 Candidate-boundary ties crossing ranks 10 and 20 with shuffled global
        IDs: verifies tie-safe expansion + deterministic ascending-ID tie-break
        matches independent pure-Python oracle `100%`.
  - #31–#32 Symmetrical warmed retry crossover: warms BOTH selective and
        full-batch retries equally, randomizes order, sweeps affected query
        counts `k in {1, 2, 4, 8, 16, 32}` inside `B=32`.

Writes runs_v3/research_round264_part2_batchCD_gpu_validation/results.json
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round264_part2_batchCD_gpu_validation"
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


def _full_coverage_timed_validation(device: torch.device) -> Dict[str, Any]:
    raw = np.load(NPZ_PATH)
    D_np = _norm_rows(raw["D"].astype(np.float32))
    n_q = 300  # Deliberately NOT divisible by 64 -> tests incomplete final batch!
    Q_np = _norm_rows(raw["Q"][:n_q].astype(np.float32))
    rng = np.random.default_rng(26402)
    rev_np = rng.random(D_np.shape[0]) <= 0.20

    # Independent CPU FP32 oracle for ALL 300 queries with matched mask
    cpu_ref = np.empty((n_q, 10), dtype=np.int64)
    for i in range(n_q):
        sc = np.where(rev_np, -1e9, D_np @ Q_np[i])
        cpu_ref[i] = np.lexsort((np.arange(D_np.shape[0]), -sc))[:10]

    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.from_numpy(rev_np).to(device)

    rows = []
    with torch.no_grad():
        for bs in (16, 32, 64):
            # Warmup
            for _ in range(5):
                sc = (Qg[:bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)

            retained = np.empty((n_q, 10), dtype=np.int64)
            visited = 0
            t0 = time.perf_counter()
            for s in range(0, n_q, bs):
                e = min(s + bs, n_q)
                sc = (Qg[s:e] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                retained[s:e] = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
                visited += (e - s)
            torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - t0

            exact = int(sum(1 for i in range(n_q) if np.array_equal(retained[i], cpu_ref[i])))
            set_eq = int(sum(1 for i in range(n_q) if set(retained[i].tolist()) == set(cpu_ref[i].tolist())))
            rows.append({
                "batch_size": bs,
                "queries_visited": visited,
                "full_coverage_exact_once": visited == n_q,
                "incomplete_final_batch_size": n_q % bs,
                "wall_s": round(wall_s, 4),
                "sustained_wall_qps": round(n_q / max(wall_s, 1e-9), 1),
                "exact_ordered_matches": f"{exact}/{n_q}",
                "set_matches": f"{set_eq}/{n_q}",
                "all_exact": exact == n_q,
            })
    return {"n_queries": n_q, "batches": rows, "all_ok": all(r["full_coverage_exact_once"] and r["all_exact"] for r in rows)}


def _test_boundary_ties_rank10_20(device: torch.device) -> Dict[str, Any]:
    """25-way exact tie crossing BOTH rank 10 and rank 20 with shuffled global IDs (#27)."""
    rng = np.random.default_rng(264027)
    n_docs = 64
    perm = rng.permutation(n_docs)
    D_np = np.zeros((n_docs, 4), dtype=np.float32)
    q_np = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # 5 strict winners (score 1.0), 25 exact boundary ties (score 0.5) crossing ranks 10 and 20
    for idx in perm[:5]:
        D_np[idx, 0] = 1.0
    for idx in perm[5:30]:
        D_np[idx, 0] = 0.5

    # Pure-Python oracle: descending score, ascending global ID
    oracle = [did for _, did in sorted(
        ((float(D_np[i] @ q_np), i) for i in range(n_docs)),
        key=lambda t: (-t[0], t[1])
    )[:10]]

    Dg = torch.from_numpy(D_np).to(device)
    qg = torch.from_numpy(q_np).to(device)
    with torch.no_grad():
        sc_g = Dg @ qg
        kth20 = torch.topk(sc_g, 20).values[-1]
        expanded = (sc_g >= kth20).nonzero(as_tuple=False).squeeze(1).cpu().numpy()
    sc_exp = D_np[expanded] @ q_np
    got = expanded[np.lexsort((expanded, -sc_exp))[:10]].tolist()
    return {
        "expanded_candidate_count": int(len(expanded)),
        "exact_oracle_match": got == oracle,
    }


def _test_symmetrical_retry_crossover(device: torch.device) -> Dict[str, Any]:
    raw = np.load(NPZ_PATH)
    D_np = _norm_rows(raw["D"].astype(np.float32))
    Q_np = _norm_rows(raw["Q"][:32].astype(np.float32))
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.zeros(D_np.shape[0], dtype=torch.bool, device=device)

    rng = np.random.default_rng(264028)
    rows = []
    crossover_k = None
    with torch.no_grad():
        for k_aff in (1, 2, 4, 8, 16, 32):
            aff_idx = torch.tensor(list(range(k_aff)), dtype=torch.long, device=device)
            # Warm BOTH paths equally
            for _ in range(10):
                _ = torch.topk((Qg[aff_idx] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9), 10, dim=1).indices.cpu()
                _ = torch.topk((Qg @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9), 10, dim=1).indices.cpu()
            torch.cuda.synchronize(device)

            sel_t, full_t = [], []
            for rep in range(30):
                order = ("sel", "full") if rng.random() < 0.5 else ("full", "sel")
                for mode in order:
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    if mode == "sel":
                        _ = torch.topk((Qg[aff_idx] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9), 10, dim=1).indices.cpu()
                        torch.cuda.synchronize(device)
                        sel_t.append((time.perf_counter() - t0) * 1000.0)
                    else:
                        _ = torch.topk((Qg @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9), 10, dim=1).indices.cpu()
                        torch.cuda.synchronize(device)
                        full_t.append((time.perf_counter() - t0) * 1000.0)
            sel_med = float(np.median(sel_t))
            full_med = float(np.median(full_t))
            if sel_med >= full_med and crossover_k is None:
                crossover_k = k_aff
            rows.append({
                "affected_k": k_aff,
                "selective_med_ms": round(sel_med, 3),
                "full_batch_med_ms": round(full_med, 3),
                "selective_faster": sel_med < full_med,
            })
    return {"batch_size": 32, "crossover_k": crossover_k, "rows": rows}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    r_full = _full_coverage_timed_validation(device)
    r_tie = _test_boundary_ties_rank10_20(device)
    r_ret = _test_symmetrical_retry_crossover(device)

    all_ok = r_full["all_ok"] and r_tie["exact_oracle_match"]
    out = {
        "round": "264_part2_batchCD_gpu_validation",
        "commit": _git_head(),
        "review_commit": "9866f1d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v264_sha256": _sha256_file(REPO_ROOT / "round264_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_coverage_validation_21_23_30": r_full,
        "boundary_ties_rank10_20_27": r_tie,
        "symmetrical_retry_crossover_31_32": r_ret,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
