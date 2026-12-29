#!/usr/bin/env python3
"""
research_round208_phaseB.py — Round 208 Phase B (#8-#10, review commit 717aa13):
  Uses FROZEN `round208_worker.py`:
    - #8  Long-duration memory stability: 10,000 populated lock/sidecar lifetimes
          checking weak-ref lock table reclamation (`retained=0`) and RSS growth.
    - #9  Selective precision fallback with Higham query-specific error bound:
          Compares 4 policies (`fixed_1e-5`, `fixed_1e-4`, `higham_bound`, `fp64_full`)
          on `10,000` synthetic near-tie cases + real `57,638`-doc MiniLM matrix
          (`n_queries=30`), requiring exact agreement with tie-safe FP64 oracle.
    - #10 Sparse retrieval correctness: sweeps eligibility densities from `0.001%`
          to `100%` with shuffled global IDs, exact ties, and empty channels.

Writes runs_v3/research_round208_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round208_worker import (
    _file_sha256,
    argpart_fp64_tiesafe_v206,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    rerank_uncertainty_bound_v208,
    weak_lock_table_size_v202,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round208_phaseB"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item8_memory_stability() -> Dict[str, Any]:
    rss_start_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(10_000):
            ck = root / f"c{i}.npz"
            ck.write_bytes(b"s")
            sha = _file_sha256(ck)
            assert write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": sha}, allow_create=True)["ok"]
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    rss_end_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "lifetimes": 10_000,
        "retained_lock_entries": retained,
        "rss_start_kb": int(rss_start_kb),
        "rss_end_kb": int(rss_end_kb),
        "rss_delta_kb": int(rss_end_kb - rss_start_kb),
        "ok": retained == 0,
    }


def _item9_precision_policies() -> Dict[str, Any]:
    # 1. 10,000 synthetic near-tie cases
    rng = np.random.default_rng(20809)
    n_syn = 10_000
    mm_1e5 = mm_1e4 = mm_higham = 0
    fb_higham = 0
    d = 16
    q = np.zeros(d, dtype=np.float32); q[0] = 1.0
    for _ in range(n_syn):
        D = np.zeros((24, d), dtype=np.float32)
        base = float(rng.uniform(0.2, 0.9))
        for j in range(24):
            D[j, 0] = np.float32(base + float(rng.uniform(-1e-6, 1e-6)))
        ref = argpart_fp64_tiesafe_v206(D, q, k=10)
        i5, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
        i4, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-4)
        ih, mh, _ = rerank_uncertainty_bound_v208(D, q, k=10)
        if i5 != ref: mm_1e5 += 1
        if i4 != ref: mm_1e4 += 1
        if ih != ref: mm_higham += 1
        if mh != "fp32_certified": fb_higham += 1

    # 2. Real 57,638-doc MiniLM matrix (30 queries)
    npz = np.load(str(REAL_NPZ))
    D57 = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    Q30 = np.ascontiguousarray(npz["Q"][:30], dtype=np.float32)
    pol_stats: Dict[str, Any] = {}
    for name in ("fixed_1e-5", "fixed_1e-4", "higham_bound", "fp64_ref"):
        times: List[float] = []
        mm = 0
        conv_rows: List[int] = []
        for qi in range(Q30.shape[0]):
            qr = Q30[qi]
            ref = argpart_fp64_tiesafe_v206(D57, qr, k=10)
            ts = time.perf_counter()
            if name == "fixed_1e-5":
                ids, _ = rerank_selective_fp64_v203(D57, qr, k=10, tau=1e-5)
                conv = 0
            elif name == "fixed_1e-4":
                ids, _ = rerank_selective_fp64_v203(D57, qr, k=10, tau=1e-4)
                conv = 0
            elif name == "higham_bound":
                ids, _, conv = rerank_uncertainty_bound_v208(D57, qr, k=10)
            else:
                ids = argpart_fp64_tiesafe_v206(D57, qr, k=10)
                conv = int(D57.shape[0])
            times.append((time.perf_counter() - ts) * 1000.0)
            conv_rows.append(conv)
            if ids != ref:
                mm += 1
        pol_stats[name] = {
            "mismatches": mm,
            "median_ms": round(float(np.median(times)), 3),
            "mean_rows_converted": round(float(np.mean(conv_rows)), 1),
        }

    ok = (mm_1e5 == 0 and mm_1e4 == 0 and mm_higham == 0 and all(v["mismatches"] == 0 for v in pol_stats.values()))
    return {
        "synthetic_10k_near_ties": {
            "n_cases": n_syn,
            "mm_1e5": mm_1e5, "mm_1e4": mm_1e4, "mm_higham": mm_higham,
            "higham_fallback_count": fb_higham,
        },
        "real_57638_policies": pol_stats,
        "ok": bool(ok),
    }


def _item10_sparse_densities() -> Dict[str, Any]:
    rng = np.random.default_rng(20810)
    n, d = 100_000, 8
    D = np.zeros((n, d), dtype=np.float32)
    D[:, 0] = 0.5  # exact ties across entire corpus
    q = np.zeros(d, dtype=np.float32); q[0] = 1.0
    gids = rng.permutation(n * 3)[:n].tolist()
    densities = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)
    rows: Dict[str, Any] = {}
    all_ok = True
    for dens in densities:
        if dens == 0.0:
            mask = np.zeros(n, dtype=bool)
        elif dens == 1.0:
            mask = np.ones(n, dtype=bool)
        else:
            mask = rng.random(n) < dens
        expected_n = min(10, int(mask.sum()))
        exp_ids = sorted(gids[int(i)] for i in np.flatnonzero(mask))[:expected_n]
        got_ids, _ = rerank_selective_fp64_eligible_v204(D, q, mask, gids, k=10)
        ok_d = (got_ids == exp_ids)
        rows[str(dens)] = {"eligible": int(mask.sum()), "returned": len(got_ids), "ok": ok_d}
        if not ok_d:
            all_ok = False
    return {"densities": rows, "ok": all_ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r8 = _item8_memory_stability()
    r9 = _item9_precision_policies()
    r10 = _item10_sparse_densities()
    all_ok = r8["ok"] and r9["ok"] and r10["ok"]
    payload = {
        "round": "208_phaseB",
        "commit": _git_head(),
        "review_commit": "717aa13",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round208_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_memory_stability": r8,
        "item9_precision_policies": r9,
        "item10_sparse_densities": r10,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R208B ok={all_ok} #8_ret={r8['retained_lock_entries']} #9_mm={r9['synthetic_10k_near_ties']['mm_higham']} #10={r10['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
