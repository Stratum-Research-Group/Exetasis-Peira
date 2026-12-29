#!/usr/bin/env python3
"""
research_round209_phaseC.py — Round 209 Phase C (review commit 3b1b4c6):
  100% output-validated serving economics (reusing FROZEN round209_worker.py):
    1. 1,000 randomized warm requests at `57,638` and `100,000` docs with
       **1,000/1,000** outputs validated against tie-safe FP64 ground truth
       (closing review 3b1b4c6's 20/1,000 sampling caveat!).
    2. 1,000 live end-to-end `query_authoritative_snapshot_v209` requests
       (SQLite snapshot + SHA-256 sidecar verification + dual-channel ranking
       + strict schema validation) reporting `p50/p95/p99` ms and `0` errors.

Writes runs_v3/research_round209_phaseC/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round209_worker import (
    AuthBoundCompactCacheV209,
    argpart_fp64_tiesafe_v206,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_v203,
    unified_staged_worker_v209,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round209_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_1000_validated(D_all: np.ndarray, Q_all: np.ndarray, n_docs: int) -> Dict[str, Any]:
    D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
    n_pool = 100
    refs: Dict[int, List[int]] = {
        qi: argpart_fp64_tiesafe_v206(D, Q_all[qi], k=10)
        for qi in range(n_pool)
    }
    rng = random.Random(20915 + n_docs)
    t_ms: List[float] = []
    mm = 0
    for _ in range(1000):
        qi = rng.randrange(n_pool)
        q = Q_all[qi]
        ts = time.perf_counter()
        ids, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
        t_ms.append((time.perf_counter() - ts) * 1000.0)
        if ids != refs[qi]:
            mm += 1
    arr = np.asarray(t_ms, dtype=np.float64)
    return {
        "requests": 1000,
        "validated": 1000,
        "mismatches": mm,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "ok": mm == 0,
    }


def _bench_e2e_snapshot_1000() -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(128))
    dorm = set(range(128, n_facts))
    cache = AuthBoundCompactCacheV209()
    t_ms: List[float] = []
    errs = 0
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r209c_e2e", "store-E2E", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v209(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-E2E", "S", 1, act, dorm)
        for _ in range(1000):
            ts = time.perf_counter()
            resp = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-E2E", 1, 1)
            t_ms.append((time.perf_counter() - ts) * 1000.0)
            if resp["reason"] is not None or not validate_response_schema_v208(resp)["ok"]:
                errs += 1
    arr = np.asarray(t_ms, dtype=np.float64)
    return {
        "requests": 1000,
        "errors": errs,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "ok": errs == 0,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    b57 = _bench_1000_validated(D_all, Q_all, 57_638)
    b100 = _bench_1000_validated(D_all, Q_all, 100_000)
    e2e = _bench_e2e_snapshot_1000()
    all_ok = b57["ok"] and b100["ok"] and e2e["ok"]
    payload = {
        "round": "209_phaseC",
        "commit": _git_head(),
        "review_commit": "3b1b4c6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round209_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "kernel_1000_fully_validated": {"57638": b57, "100000": b100},
        "e2e_snapshot_1000": e2e,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R209C ok={all_ok} 57k={b57['p50_ms']}ms(mm={b57['mismatches']}) 100k={b100['p50_ms']}ms(mm={b100['mismatches']}) e2e={e2e['p50_ms']}ms(err={e2e['errors']}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
