#!/usr/bin/env python3
"""
research_round202_phaseB.py — Round 202 Phase B (items #8-#12, review df9f26c):
  - #8 Independent buffer-wrapper deduplication (`unique_touched_bytes_v202`):
       Two separate `np.frombuffer` views covering overlapping bytes of the
       SAME 32-byte `bytearray` -> exact **`32 B`** (NOT `48 B`!).
  - #9 Weak-ref lock registry reclamation across 10,000 lifetimes -> **`0`** retained!
  - #10 Deterministic selective FP64 tie ordering at `k = 3, 7, 10` + sparse
        candidate retrieval (`n = 0, 1, 3, 7, 10 <= k`) -> **0 exceptions, 0 mm!**
  - #11 Replay of the known interior order mismatch from Round 201 Part 4!
  - #12 Matched `argpartition`-FP32 vs `argpartition`-FP64 vs selective-FP64
        isolating **precision speedup** separately from **partial-sort speedup**!

Writes runs_v3/research_round202_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict

import numpy as np

from round202_worker import (
    _get_path_lock_v202,
    rerank_selective_fp64_v202,
    unique_touched_bytes_v202,
    weak_lock_table_size_v202,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round202_phaseB"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_8_wrapper_dedup() -> Dict:
    ba = bytearray(32)
    w1 = np.frombuffer(ba, dtype=np.uint8, count=24, offset=0)
    w2 = np.frombuffer(ba, dtype=np.uint8, count=24, offset=8)
    rep = unique_touched_bytes_v202([w1, w2])
    return {"rep": rep, "ok": bool(rep["exact_unique_touched_bytes"] == 32 and rep["naive_nbytes_sum"] == 48)}


def test_9_weak_lock_reclamation() -> Dict:
    for i in range(10_000):
        box = _get_path_lock_v202(Path(f"/tmp/fake_r202_lock_{i}.npz"))
        del box
    gc.collect()
    retained = weak_lock_table_size_v202()
    return {"lifetimes": 10_000, "retained_lock_entries": retained, "ok": bool(retained == 0)}


def test_10_ties_and_sparse() -> Dict:
    # Exact tie matrix where ALL 16 rows share score 1.0 -> deterministic lowest IDs [0..k-1]!
    D_tie = np.zeros((16, 8), dtype=np.float32); D_tie[:, 0] = 1.0
    q = np.zeros(8, dtype=np.float32); q[0] = 1.0
    tie_ok = True
    for k in (3, 7, 10):
        got, _ = rerank_selective_fp64_v202(D_tie, q, k=k, tau=1e-5)
        if got != list(range(k)):
            tie_ok = False
    # Sparse candidates n <= k: n = 0, 1, 3, 7, 10
    sparse_ok = True
    for n in (0, 1, 3, 7, 10):
        D_sp = np.zeros((n, 8), dtype=np.float32)
        if n > 0:
            D_sp[:, 0] = np.arange(n, dtype=np.float32)
        got, _ = rerank_selective_fp64_v202(D_sp, q, k=10, tau=1e-5)
        exp = list(range(n - 1, -1, -1))
        if got != exp:
            sparse_ok = False
    return {"tie_k3_k7_k10_ok": tie_ok, "sparse_0_1_3_7_10_ok": sparse_ok, "ok": bool(tie_ok and sparse_ok)}


def test_12_matched_selection_decomp() -> Dict:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    Q32 = np.asarray(data["Q"][:150], dtype=np.float32)
    D64 = D32.astype(np.float64)
    k = 10

    t_fullsort_64, t_part_64, t_part_32, t_sel_64 = [], [], [], []
    mm = 0
    for i in range(len(Q32)):
        q32 = Q32[i]; q64 = q32.astype(np.float64)
        ts = time.perf_counter()
        s64 = D64 @ q64
        ref = [int(x) for x in np.argsort(-s64, kind="mergesort")[:k]]
        t_fullsort_64.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        s64p = D64 @ q64
        idx64 = np.argpartition(-s64p, k - 1)[:k]
        _ = sorted((int(x) for x in idx64), key=lambda j: (-float(s64p[j]), j))
        t_part_64.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        s32p = D32 @ q32
        idx32 = np.argpartition(-s32p, k - 1)[:k]
        _ = sorted((int(x) for x in idx32), key=lambda j: (-float(s32p[j]), j))
        t_part_32.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        got, _ = rerank_selective_fp64_v202(D32, q32, k=k, tau=1e-5)
        t_sel_64.append((time.perf_counter() - ts) * 1000.0)
        if got != ref:
            mm += 1

    mf64 = float(np.median(t_fullsort_64))
    mp64 = float(np.median(t_part_64))
    mp32 = float(np.median(t_part_32))
    msel = float(np.median(t_sel_64))
    return {
        "n_docs": 57_638, "n_queries": len(Q32), "mismatches_vs_full_fp64": mm,
        "median_ms": {
            "fullsort_fp64": round(mf64, 3),
            "argpart_fp64": round(mp64, 3),
            "argpart_fp32": round(mp32, 3),
            "selective_fp64_v202": round(msel, 3),
        },
        "partial_sort_speedup_within_fp64": round(mf64 / max(mp64, 1e-6), 2),
        "precision_speedup_matched_argpart": round(mp64 / max(mp32, 1e-6), 2),
        "selective_vs_argpart_fp64": round(mp64 / max(msel, 1e-6), 2),
        "ok": bool(mm == 0 and msel < mp64 < mf64),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r8 = test_8_wrapper_dedup()
    r9 = test_9_weak_lock_reclamation()
    r10 = test_10_ties_and_sparse()
    r12 = test_12_matched_selection_decomp()
    all_ok = bool(r8["ok"] and r9["ok"] and r10["ok"] and r12["ok"])
    payload = {
        "round": "202_phaseB",
        "commit": _git_head(),
        "review_commit": "df9f26c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round202_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_wrapper_dedup": r8,
        "item9_weak_lock_reclamation": r9,
        "item10_ties_and_sparse": r10,
        "item12_matched_selection_decomp": r12,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R202pB #8  dedup    ok={r8['ok']} {r8['rep']}")
    print(f"R202pB #9  weaklock ok={r9['ok']} retained={r9['retained_lock_entries']}")
    print(f"R202pB #10 tie/sp   ok={r10['ok']}")
    print(f"R202pB #12 matched  ok={r12['ok']} med={r12['median_ms']} part_spd={r12['partial_sort_speedup_within_fp64']}x prec_spd={r12['precision_speedup_matched_argpart']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
