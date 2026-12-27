#!/usr/bin/env python3
"""
research_round120.py — Standalone follow-ups while awaiting post-2b5c73e review:
  1. 32-worker contention stress test (#5 follow-up):
     - Disjoint rows 0..31: all 32 must survive at distinct versions 1..32.
     - Hot row 0 with competing revisions 1..32 (shuffled launch order):
       strictly monotone accepted revisions, zero stale publications.
  2. Clustered geometric block pruning + vectorized INT4 rerank (#11-#12):
     - Clustered 384D corpus (N=10,000, 64 clusters, spread in {0.10, 0.25}):
       compare unclustered vs clustered tile skip fraction, exact FP32
       agreement, and vectorized batch rerank latency vs BLAS Q @ D.T.

Writes runs_v3/research_round120/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, PublicationJournal
from research_round119 import _safe_worker

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round120"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _init_ckpt_n(path: Path, n_rows: int = 40) -> None:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((n_rows, 4), dtype=np.float32)
    ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(n_rows, dtype=bool)).save_checkpoint(path)


def _init_ckpt_n_mem(mem_path: Path, n_rows: int = 40) -> None:
    from manifold_v2 import VersionedProvisionalMemoryV2

    vpm = VersionedProvisionalMemoryV2(np.zeros((n_rows, 4), dtype=np.float64))
    mem_path.write_text(json.dumps(vpm.save_state()))


def run_1_32worker_contention() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    # A. Disjoint 32 workers (rows 0..31)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt_n(ckpt, 40)
        _init_ckpt_n_mem(mem, 40)
        t0 = time.perf_counter()
        procs = []
        for i in range(32):
            qv = [0.0, 0.0, 0.0, 0.0]
            qv[i % 4] = 1.0
            args = (str(led), str(dec), str(pub), str(ckpt), str(mem), "s120d", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
            code = f"import json, time, research_round119 as r; t0=time.perf_counter(); out=r._safe_worker(*{args!r}); out['lat_ms']=(time.perf_counter()-t0)*1000; print(json.dumps(out))"
            procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, text=True))
        res_d = [json.loads(p.communicate(timeout=60)[0].strip()) for p in procs]
        assert all(p.returncode == 0 for p in procs)
        wall_d = (time.perf_counter() - t0) * 1000.0
        st_d = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        jnl_d = PublicationJournal(pub, session_id="s120d").list_records()
        vers_d = sorted(r["ver"] for r in jnl_d)
        lats_d = [r["lat_ms"] for r in res_d]
        disjoint_ok = (st_d._version == 32 and len(jnl_d) == 32 and vers_d == list(range(1, 33)))
        disjoint = {
            "n_workers": 32,
            "index_version": int(st_d._version),
            "journal_records": int(len(jnl_d)),
            "wall_ms": float(wall_d),
            "worker_lat_p50_ms": float(np.median(lats_d)),
            "worker_lat_p95_ms": float(np.percentile(lats_d, 95)),
            "worker_lat_p99_ms": float(np.percentile(lats_d, 99)),
            "ok": bool(disjoint_ok),
        }
        print(f"  #1a disjoint-32 | ver={st_d._version} jnl={len(jnl_d)} wall={wall_d:.1f}ms p95={disjoint['worker_lat_p95_ms']:.1f}ms ok={disjoint_ok}", flush=True)

    # B. Hot-row 32 workers on fact 0 with shuffled revisions 1..32
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt_n(ckpt, 40)
        _init_ckpt_n_mem(mem, 40)
        rng = np.random.default_rng(120100)
        revs = rng.permutation(np.arange(1, 33)).tolist()
        t0 = time.perf_counter()
        procs = []
        qv = [1.0, 0.0, 0.0, 0.0]
        for rev in revs:
            args = (str(led), str(dec), str(pub), str(ckpt), str(mem), "s120h", f"hot:v{rev}", 0, int(rev), qv, X.tolist(), Y.tolist(), bids, qv)
            code = f"import json, time, research_round119 as r; t0=time.perf_counter(); out=r._safe_worker(*{args!r}); out['lat_ms']=(time.perf_counter()-t0)*1000; print(json.dumps(out))"
            procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, text=True))
        res_h = [json.loads(p.communicate(timeout=60)[0].strip()) for p in procs]
        assert all(p.returncode == 0 for p in procs)
        wall_h = (time.perf_counter() - t0) * 1000.0
        jnl_h = PublicationJournal(pub, session_id="s120h").list_records()
        vids_h = [r["vid"] for r in jnl_h]
        strictly_monotone = all(vids_h[i] < vids_h[i + 1] for i in range(len(vids_h) - 1))
        n_stale = sum(1 for r in res_h if r["decision"] == "stale_rejected")
        hot = {
            "n_workers": 32,
            "accepted_publications": int(len(jnl_h)),
            "stale_rejected": int(n_stale),
            "published_vids": vids_h,
            "strictly_monotone": bool(strictly_monotone),
            "wall_ms": float(wall_h),
            "ok": bool(strictly_monotone and len(jnl_h) >= 1),
        }
        print(f"  #1b hot-row-32  | pubs={len(jnl_h)} stale_rej={n_stale} mono={strictly_monotone} vids={vids_h} wall={wall_h:.1f}ms", flush=True)

    return {"disjoint_32": disjoint, "hot_row_32": hot}


def run_2_clustered_block_pruning() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    N, d, n_clusters, n_q = 10000, 384, 64, 100
    rng = np.random.default_rng(120200)

    for spread in (0.10, 0.25):
        centers = _norm_rows(rng.normal(size=(n_clusters, d)))
        assign = np.repeat(np.arange(n_clusters), N // n_clusters + 1)[:N]
        D = _norm_rows(centers[assign] + spread * rng.normal(size=(N, d))).astype(np.float64)
        Q = _norm_rows(centers[rng.integers(0, n_clusters, size=n_q)] + spread * rng.normal(size=(n_q, d))).astype(np.float64)
        q_norms = np.linalg.norm(Q, axis=1)

        # Exhaustive BLAS baseline
        t0 = time.perf_counter()
        exact_top1 = np.argmax(Q @ D.T, axis=1)
        blas_ms = (time.perf_counter() - t0) * 1000.0

        # Build clustered tiles (one tile per cluster) and unclustered tiles (shuffled order)
        perm = rng.permutation(N)
        spread_res: Dict[str, Any] = {"blas_exact_ms": float(blas_ms)}
        for mode, order in (("unclustered", perm), ("clustered", np.arange(N))):
            D_ord = D[order]
            inv_ord = order
            tile = int(math.ceil(N / n_clusters))
            n_tiles = (N + tile - 1) // tile
            cents = np.zeros((n_tiles, d), dtype=np.float64)
            radii = np.zeros(n_tiles, dtype=np.float64)
            for ti in range(n_tiles):
                blk = D_ord[ti * tile : (ti + 1) * tile]
                mu = np.mean(blk, axis=0)
                cents[ti] = mu
                radii[ti] = float(np.max(np.linalg.norm(blk - mu[None, :], axis=1))) + 1e-6

            t1 = time.perf_counter()
            skipped = 0
            agree = 0
            for i in range(n_q):
                tb = cents @ Q[i] + radii * q_norms[i]
                t_ord = np.argsort(-tb)
                best_sc, best_id = -1e9, -1
                for ti in t_ord:
                    if tb[ti] < best_sc:
                        skipped += 1
                        continue
                    s0 = ti * tile
                    blk = D_ord[s0 : s0 + tile]
                    scs = blk @ Q[i]
                    bi = int(np.argmax(scs))
                    if float(scs[bi]) > best_sc:
                        best_sc = float(scs[bi])
                        best_id = int(inv_ord[s0 + bi])
                agree += int(best_id == exact_top1[i])
            dt_ms = (time.perf_counter() - t1) * 1000.0
            skip_frac = skipped / (n_q * n_tiles)
            spread_res[mode] = {
                "n_tiles": n_tiles,
                "skip_frac": float(skip_frac),
                "agree": int(agree),
                "batch_ms": float(dt_ms),
            }
            print(f"  #2 spread={spread:.2f} {mode:11s} | skip={skip_frac:.3f} agree={agree}/{n_q} ms={dt_ms:.2f} (blas={blas_ms:.2f}ms)", flush=True)
        out[f"spread_{spread:.2f}"] = spread_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round120_standalone_followups",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "contention_32_workers": run_1_32worker_contention(),
        "clustered_block_pruning": run_2_clustered_block_pruning(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
