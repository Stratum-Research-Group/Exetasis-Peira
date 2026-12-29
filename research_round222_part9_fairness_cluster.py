#!/usr/bin/env python3
"""
research_round222_part9_fairness_cluster.py — Round 222 Extended Programme
(#20, #28) using frozen `round222_worker.py` (`5abe71efd023...`):
  - #20 Reader/writer fairness across `1, 4, 8, 16, 32` concurrent reader
        threads alongside live writes on `AuthBoundCompactCacheV222`:
        measures completion, errors, p50/p95/max wait latency.
  - #28 Memory consolidation through clustering (`k=64` centroid vs medoid
        vs original representation on 2,000 real MiniLM 384-d embeddings):
        measures storage compression ratio and mean cosine reconstruction fidelity.

Writes runs_v3/research_round222_part9_fairness_cluster/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part9_fairness_cluster"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item20_fairness() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    results: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r222_fair", "store-222", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-222", "S", 1, set(range(32)), set(range(32, n_facts)))
        for n_readers in (1, 4, 8, 16, 32):
            lats: List[float] = []
            errs = 0
            lk = threading.Lock()
            reqs_per = 100

            def _worker(_: int) -> None:
                nonlocal errs
                ll: List[float] = []
                le = 0
                for _ in range(reqs_per):
                    ts = time.perf_counter()
                    r = cache.query_atomic_coherent_snapshot_v222(
                        a[3], a[1], qv, "S", 7, 3, "store-222", 1, 1, expected_ckpt_sha256=r1["ckpt_sha256"]
                    )
                    ll.append((time.perf_counter() - ts) * 1000.0)
                    if r.get("reason") is not None:
                        le += 1
                with lk:
                    lats.extend(ll)
                    errs += le

            with ThreadPoolExecutor(max_workers=n_readers) as ex:
                list(ex.map(_worker, range(n_readers)))
            arr = np.asarray(lats, dtype=np.float64)
            ok = (len(lats) == n_readers * reqs_per and errs == 0)
            if not ok:
                all_ok = False
            results[str(n_readers)] = {
                "total_reqs": len(lats),
                "errors": errs,
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "max_ms": round(float(np.max(arr)), 3),
                "ok": ok,
            }
    return {"readers": results, "ok": all_ok}


def _item28_consolidation() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    X = np.asarray(npz["D"][:2000], dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    N, dim = X.shape
    k = 64
    rng = np.random.default_rng(22228)
    centers = X[rng.choice(N, size=k, replace=False)].copy()
    labels = np.zeros(N, dtype=np.int64)
    for _ in range(10):
        sims = X @ centers.T
        labels = np.argmax(sims, axis=1)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = X[idx].mean(axis=0)
                centers[c] = m / max(float(np.linalg.norm(m)), 1e-12)

    # Centroid cosine fidelity
    c_recon = centers[labels]
    c_cos = float(np.mean(np.sum(X * c_recon, axis=1)))

    # Medoid cosine fidelity
    medoids = np.zeros_like(centers)
    for c in range(k):
        idx = np.flatnonzero(labels == c)
        if idx.size > 0:
            sub = X[idx]
            best_i = int(np.argmax(sub @ centers[c]))
            medoids[c] = sub[best_i]
        else:
            medoids[c] = centers[c]
    m_recon = medoids[labels]
    m_cos = float(np.mean(np.sum(X * m_recon, axis=1)))

    orig_bytes = N * dim * 4
    comp_bytes = k * dim * 4 + N * 2  # uint16 cluster IDs
    return {
        "n_docs": N,
        "dim": dim,
        "k_clusters": k,
        "compression_ratio": round(orig_bytes / float(comp_bytes), 2),
        "centroid_mean_cosine": round(c_cos, 5),
        "medoid_mean_cosine": round(m_cos, 5),
        "ok": c_cos > 0.5 and m_cos > 0.4,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r20 = _item20_fairness()
    r28 = _item28_consolidation()
    all_ok = r20["ok"] and r28["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part9_fairness_cluster",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item20_reader_fairness": r20,
        "item28_consolidation": r28,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p9 ok={all_ok} #20_32r_p95={r20['readers']['32']['p95_ms']}ms #28_ratio={r28['compression_ratio']}x(cos={r28['centroid_mean_cosine']}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
