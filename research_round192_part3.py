#!/usr/bin/env python3
"""
research_round192_part3.py — Round 192 #7: Real authenticated live serving
benchmark at `57,638` and `100,000` documents (review commit 9062384) using
`AuthBoundCompactCacheV192.query_dual_channel_authoritative` with properly bound
`ImmutableIndexStoreV2` checkpoints, `bind_store_identity`, and
`record_store_ckpt_state` on real cached vectors (`real_100k_fiqa_tcov_minilm.npz`).

Writes runs_v3/research_round192_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import bind_store_identity, record_store_ckpt_state
from round192_worker import (
    AuthBoundCompactCacheV192,
    publish_membership_snapshot_v179,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round192_part3"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _build_bound_store(root: Path, tag: str, store_id: str, Y_mat: np.ndarray) -> tuple[str, str, str, int]:
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    stg_p = str(d / "stg.db")
    pub_p = str(d / "pub.db")
    ckpt_p = str(d / "idx.npz")
    n, dim = Y_mat.shape

    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Y32 = Y_mat.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y32, Y32.copy(), np.zeros(n, dtype=bool)).save_checkpoint(ckpt_p)
    bind_store_identity(ckpt_p, stg_p, "S", store_id)
    record_store_ckpt_state(ckpt_p, stg_p, 0)
    import sqlite3
    conn_s = sqlite3.connect(stg_p)
    try:
        with conn_s:
            conn_s.execute(
                "CREATE TABLE IF NOT EXISTS proposals "
                "(prop_id TEXT PRIMARY KEY, fact_id INT, target_rev INT, status TEXT)"
            )
    finally:
        conn_s.close()
    conn_p = sqlite3.connect(pub_p)
    try:
        with conn_p:
            conn_p.execute(
                "CREATE TABLE IF NOT EXISTS publications "
                "(idempotency_key TEXT PRIMARY KEY, fid INT, vid INT, record_json TEXT)"
            )
    finally:
        conn_p.close()
    ar = update_eligibility_atomic_v166(stg_p, "S", 0, 1, "eligible", "init")
    n_act = int(n * 0.65)
    publish_membership_snapshot_v179(stg_p, store_id, "S", 1, set(range(0, n_act)), set(range(n_act, n)))
    return ckpt_p, stg_p, pub_p, ar


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)

    results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for n_docs in (57_638, 100_000):
            sid = f"store-{n_docs}"
            ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r192_{n_docs}", sid, D_all[:n_docs])
            cache = AuthBoundCompactCacheV192(max_entries=2)
            # Warmup (1 cache load)
            w_act, w_dor, w_comb, w_gg, w_gar, w_gmv, w_gr, w_reason = cache.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            assert w_reason is None and len(w_comb) == 10, f"warmup failed: reason={w_reason} len={len(w_comb)}"

            n_q = 200
            lats: List[float] = []
            ok_cnt = 0
            t_run = time.perf_counter()
            for i in range(n_q):
                qv = Q_all[i % len(Q_all)]
                t1 = time.perf_counter()
                act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                    ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                    min_auth_rev=ar, expected_store_id=sid,
                    expected_membership_ver=1, expected_gen=0, score_merged=True,
                )
                lats.append((time.perf_counter() - t1) * 1000.0)
                if reason is None and len(comb) == 10 and int(gg) == 0 and int(gmv) == 1:
                    ok_cnt += 1
            wall_s = time.perf_counter() - t_run
            la = np.asarray(lats, dtype=np.float64)
            snap = cache.inspect_actual_cached_bytes()
            own_b = cache.backing_ownership_bytes()
            results[str(n_docs)] = {
                "n_docs": n_docs,
                "dim": 384,
                "n_queries": n_q,
                "ok_responses": ok_cnt,
                "wall_s": round(wall_s, 3),
                "throughput_qps": round(n_q / max(wall_s, 1e-9), 1),
                "p50_ms": round(float(np.percentile(la, 50)), 3),
                "p95_ms": round(float(np.percentile(la, 95)), 3),
                "p99_ms": round(float(np.percentile(la, 99)), 3),
                "y_cache_loads": snap["y_cache_loads"],
                "y_cache_hits": snap["y_cache_hits"],
                "unique_backing_bytes_v192": own_b,
                "owning_mib": round(own_b / (1024 * 1024), 2),
                "ok": bool(ok_cnt == n_q and snap["y_cache_loads"] == 1),
            }

    all_ok = all(v["ok"] for v in results.values())
    payload = {
        "round": "192_part3_auth_serving_57k_100k",
        "commit": _git_head(),
        "review_commit": "9062384",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round192_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": results,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for k, v in results.items():
        print(f"R192p3 #7 auth_{k}: ok={v['ok']} served={v['ok_responses']}/{v['n_queries']} qps={v['throughput_qps']} p50={v['p50_ms']}ms p99={v['p99_ms']}ms own={v['owning_mib']}MiB loads={v['y_cache_loads']} hits={v['y_cache_hits']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
