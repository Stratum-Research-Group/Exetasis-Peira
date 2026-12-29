#!/usr/bin/env python3
"""
research_round216_part6_econ_frontier.py — Round 216 Part 6 (#13 & #15):
  Exercises FROZEN `round216_worker.py` (review baseline 146c86a) on:
    - #13 Bounded cache & authenticated serving economics:
          * Lock-table reclamation across 1,000 sidecar lifetimes (`retained=0`).
          * 1,000/1,000 FP64-validated warm requests at `57,638` and `100,000`
            real MiniLM docs (`p50/p95/p99`).
          * 1,000/1,000 schema-validated end-to-end `query_coherent_snapshot_v213`
            authenticated requests (`p50/p95/p99`).
    - #15 Complete protected-memory utility frontier `ΔU_p(w) = w*ΔH_D - ΔL_A`
          across `w in {0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0}` subject
          to `max_ub95 <= 0.05` and `mean_dormant_hit10 >= 0.20` on:
            - `quora_523k_0_2000`
            - `quora_523k_2000_4000`
            - `scidocs_25k`
            - `climate_fever_50k`

Writes runs_v3/research_round216_part6_econ_frontier/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round210_worker import argpart_fp64_tiesafe_v206, rerank_selective_fp64_v203
from round212_worker import weak_lock_table_size_v202, write_sidecar_v207
from round216_worker import (
    AuthBoundCompactCacheV213,
    _file_sha256,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_part6_econ_frontier"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item13_economics() -> Dict[str, Any]:
    # 13a. Bounded cache / weak-ref lock reclamation across 1,000 lifetimes
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(1000):
            ck = root / f"m{i}.npz"
            ck.write_bytes(b"z")
            write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": _file_sha256(ck)}, allow_create=True)
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mem_ok = (retained == 0)

    # 13b. Real MiniLM 57,638 & 100,000 docs (1,000 FP64-validated requests each)
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    scales: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
        refs = {qi: argpart_fp64_tiesafe_v206(D, Q_all[qi], k=10) for qi in range(100)}
        rng = random.Random(21613 + n_docs)
        t_ms: List[float] = []
        mm = 0
        for _ in range(1000):
            qi = rng.randrange(100)
            ts = time.perf_counter()
            ids, _ = rerank_selective_fp64_v203(D, Q_all[qi], k=10, tau=1e-5)
            t_ms.append((time.perf_counter() - ts) * 1000.0)
            if ids != refs[qi]:
                mm += 1
        arr = np.asarray(t_ms, dtype=np.float64)
        scales[str(n_docs)] = {
            "requests": 1000,
            "validated": 1000,
            "mismatches": mm,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ok": mm == 0,
        }

    # 13c. End-to-end authenticated coherent snapshot (1,000 requests on round216_worker)
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV213()
    t_e: List[float] = []
    errs = 0
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216p6_e2e", "store-216", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-216", "S", 1, set(range(128)), set(range(128, n_facts)))
        for _ in range(1000):
            ts = time.perf_counter()
            resp = cache.query_coherent_snapshot_v213(
                a[3], a[1], qv, "S", 7, 3, "store-216", 1, 1,
                expected_ckpt_sha256=r1["ckpt_sha256"],
            )
            t_e.append((time.perf_counter() - ts) * 1000.0)
            if resp.get("reason") is not None or not validate_response_schema_v212(resp)["ok"]:
                errs += 1
    ea = np.asarray(t_e, dtype=np.float64)
    e2e = {
        "requests": 1000,
        "errors": errs,
        "p50_ms": round(float(np.percentile(ea, 50)), 3),
        "p95_ms": round(float(np.percentile(ea, 95)), 3),
        "p99_ms": round(float(np.percentile(ea, 99)), 3),
        "ok": errs == 0,
    }
    return {
        "bounded_cache": {"lifetimes": 1000, "retained": retained, "rss_delta_kb": int(rss1 - rss0), "ok": mem_ok},
        "scales": scales,
        "e2e_authenticated_1000": e2e,
        "ok": mem_ok and all(v["ok"] for v in scales.values()) and e2e["ok"],
    }


def _item15_utility_frontier() -> Dict[str, Any]:
    w_grid = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0]
    sources = {
        "quora_523k_0_2000": (REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json", lambda d: d["item6_full_quora"]["policies"]),
        "quora_523k_2000_4000": (REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json", lambda d: d["policies"]),
        "scidocs_25k": (REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json", lambda d: d["policies"]),
        "climate_fever_50k": (REPO_ROOT / "runs_v3" / "research_round212_part3" / "results.json", lambda d: d["policies"]),
    }
    frontier: Dict[str, Any] = {}
    source_shas: Dict[str, str] = {}
    for ds_name, (path, getter) in sources.items():
        source_shas[ds_name] = _sha256_file(path)
        pols = getter(json.loads(path.read_text()))
        ao = pols["active_only_10_0"]
        ha0 = float(ao["mean_active_hit10"])
        hd0 = float(ao["mean_dormant_hit10"])
        by_w: Dict[str, Any] = {}
        for w in w_grid:
            best_pol = None
            best_du = -1e9
            for pname in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
                p = pols[pname]
                if float(p["max_ub95"]) <= 0.05 and float(p["mean_dormant_hit10"]) >= 0.20:
                    d_hd = float(p["mean_dormant_hit10"]) - hd0
                    d_la = ha0 - float(p["mean_active_hit10"])
                    du = w * d_hd - d_la
                    if du > best_du:
                        best_du = du
                        best_pol = pname
            by_w[str(w)] = {"optimal_policy": best_pol, "delta_u": round(best_du, 5) if best_pol else None}
        frontier[ds_name] = by_w
    return {"w_grid": w_grid, "max_ub95": 0.05, "min_dormant_hit10": 0.20, "source_shas": source_shas, "frontier_delta_u": frontier, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r13 = _item13_economics()
    r15 = _item15_utility_frontier()
    all_ok = r13["ok"] and r15["ok"]
    payload: Dict[str, Any] = {
        "round": "216_part6_econ_frontier",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item13_economics": r13,
        "item15_utility_frontier": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R216p6 ok={all_ok} ret={r13['bounded_cache']['retained']} 57k={r13['scales']['57638']['p50_ms']}ms 100k={r13['scales']['100000']['p50_ms']}ms e2e={r13['e2e_authenticated_1000']['p50_ms']}ms ds={len(r15['frontier_delta_u'])} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
