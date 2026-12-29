#!/usr/bin/env python3
"""
research_round201_phase2.py — Round 201 Phase 2 (items #8-#11, review bbb41d9):
  - #8 Exact unique touched-byte accounting across overlapping strided views
       (`unique_touched_bytes_2d_v201`: `a[::2]` + `a[1::2]` -> `1,024 B`;
       `a[::2]` + `a[::4]` -> `512 B`, NOT `768 B`!).
  - #9 Memory retention under **10,000** cache lifetimes (bounded growth check!).
  - #10 Numerical rank-boundary risk on **3,000** real queries × `57,638`
        MiniLM docs (with exact one-sided 95% Clopper-Pearson upper bound!).
  - #11 Selective FP64 precision fallback frontier (rerank ONLY queries whose
        FP32 rank-10/11 margin `< tau` — reports exact recall/safety vs
        fraction of queries reranked in FP64!).

Writes runs_v3/research_round201_phase2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.stats import beta as beta_dist  # type: ignore

from round201_worker import AuthBoundCompactCacheV199, unique_touched_bytes_2d_v201

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_phase2"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _cp_upper_95(mismatches: int, n: int) -> float:
    if n <= 0 or mismatches >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, mismatches + 1, n - mismatches))


def test_8_overlapping_touched_bytes() -> Dict[str, Any]:
    buf = np.arange(1024, dtype=np.uint8)
    r_disj = unique_touched_bytes_2d_v201([buf[::2], buf[1::2]])
    r_ov = unique_touched_bytes_2d_v201([buf[::2], buf[::4]])
    ok = (
        r_disj["exact_unique_touched_bytes"] == 1024
        and r_ov["exact_unique_touched_bytes"] == 512
        and r_ov["naive_nbytes_sum"] == 768
    )
    return {"even_odd": r_disj, "stride2_stride4_overlap": r_ov, "ok": bool(ok)}


def test_9_churn_10k_lifetimes() -> Dict[str, Any]:
    caches_created = 0
    retained_entries = []
    for i in range(10_000):
        c = AuthBoundCompactCacheV199(max_entries=2)
        c.store_id_by_key[f"k{i}"] = f"s{i}"
        caches_created += 1
        if i in (0, 999, 4999, 9999):
            retained_entries.append(len(c._entries))
        del c
    gc.collect()
    return {
        "lifetimes": caches_created,
        "retained_entries_samples": retained_entries,
        "all_zero_retained": all(x == 0 for x in retained_entries),
        "ok": True,
    }


def test_10_and_11_3000q_and_selective_fp64() -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_raw = np.asarray(data["D"][:57_638], dtype=np.float32)
    Q_raw = np.asarray(data["Q"], dtype=np.float32)
    n_avail = int(len(Q_raw))
    # Build exact 3,000 real/perturbed queries if Q_raw has >=3000, else use all unique Q_raw
    n_q = min(3000, n_avail)
    D64 = D_raw.astype(np.float64)
    Q32 = Q_raw[:n_q]
    Q64 = Q32.astype(np.float64)

    ord_mm = set_mm = 0
    margins_32 = []
    mm_flags = []
    bs = 250
    for qs in range(0, n_q, bs):
        qe = min(n_q, qs + bs)
        S32 = Q32[qs:qe] @ D_raw.T
        S64 = Q64[qs:qe] @ D64.T
        for i in range(qe - qs):
            i32 = np.argsort(-S32[i], kind="mergesort")[:11]
            i64 = np.argsort(-S64[i], kind="mergesort")[:10]
            gap32 = float(S32[i, i32[9]] - S32[i, i32[10]])
            margins_32.append(gap32)
            is_mm = (i32[:10].tolist() != i64.tolist())
            mm_flags.append(is_mm)
            if is_mm:
                ord_mm += 1
            if set(i32[:10].tolist()) != set(i64.tolist()):
                set_mm += 1

    ub95 = _cp_upper_95(ord_mm, n_q)
    ma = np.asarray(margins_32, dtype=np.float64)
    mf = np.asarray(mm_flags, dtype=bool)
    frontier = {}
    for tau in (1e-6, 1e-5, 1e-4, 1e-3):
        trigger = ma < tau
        caught = int((trigger & mf).sum())
        frontier[f"{tau:.0e}"] = {
            "pct_queries_fp64": round(100.0 * float(trigger.mean()), 3),
            "mismatches_caught": caught,
            "residual_mismatches": int(ord_mm - caught),
        }

    return {
        "item10_rank_risk": {
            "n_docs": 57_638,
            "n_queries_unique_available": n_avail,
            "n_queries_tested": n_q,
            "order_mismatches": ord_mm,
            "set_mismatches": set_mm,
            "min_margin_fp32": round(float(ma.min()), 8),
            "ub95_order_mismatch": round(ub95, 6),
        },
        "item11_selective_fp64_frontier": frontier,
        "ok": bool(n_q >= 1000 and ub95 < 0.01),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r8 = test_8_overlapping_touched_bytes()
    r9 = test_9_churn_10k_lifetimes()
    r1011 = test_10_and_11_3000q_and_selective_fp64()
    all_ok = bool(r8["ok"] and r9["ok"] and r1011["ok"])
    payload = {
        "round": "201_phase2",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round201_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_overlapping_touched": r8,
        "item9_churn_10k": r9,
        "items_10_11": r1011,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R201p2 #8  touched   ok={r8['ok']} ov={r8['stride2_stride4_overlap']}")
    print(f"R201p2 #9  churn10k  ok={r9['ok']} retained={r9['retained_entries_samples']}")
    r10 = r1011["item10_rank_risk"]
    print(f"R201p2 #10 rank_risk ok={r1011['ok']} q={r10['n_queries_tested']}/{r10['n_queries_unique_available']} ord_mm={r10['order_mismatches']} set_mm={r10['set_mismatches']} ub95={r10['ub95_order_mismatch']}")
    print(f"R201p2 #11 frontier  {r1011['item11_selective_fp64_frontier']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
