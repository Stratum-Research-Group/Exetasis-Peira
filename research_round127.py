#!/usr/bin/env python3
"""
research_round127.py — Round 127 (Part 1) addressing review commit 31fbbe3:
  - #1 Critical: 30 paired concurrent reader + writer checkpoint runs verifying
        zero failed writes, zero reader errors, serially exact snapshot score
        matrices, distinct generations observed, and max reader stall.
  - #2 Critical: Exact round126_endpoint.py cached-state binding check across
        a in {0.0, 0.05, 0.1, 0.2, 0.8} plus legitimate cap-1 resume.
  - #6 High: Single contiguous packed index with tile offsets for learned
        imbalanced 384D clusters (row skip, tile skip, pack time, online vs
        exhaustive BLAS, 64/64 exact ID agreement).

Writes runs_v3/research_round127/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, verify_probe_only_interval_bound

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round127"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_concurrent_checkpoints_30_pairs() -> Dict[str, Any]:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    n_rows, d, n_writes = 64, 4, 24
    q_mat = np.eye(d, dtype=np.float32)

    total_write_errs = 0
    total_reader_errs = 0
    total_reads = 0
    max_stall_ms = 0.0
    min_distinct_gens = 10**9
    err_samples: List[str] = []

    for run_idx in range(30):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "idx.npz"
            store = ImmutableIndexStoreV2(
                mig, np.zeros((n_rows, d), dtype=np.float32),
                np.zeros((n_rows, d), dtype=np.float32), np.zeros(n_rows, dtype=bool),
            )
            store.save_checkpoint(ckpt)
            stop = threading.Event()
            seen_vers = set()
            r_errs = 0
            r_cnt = 0
            local_max_stall = 0.0

            def _reader():
                nonlocal r_errs, r_cnt, local_max_stall
                while not stop.is_set():
                    t0 = time.perf_counter()
                    try:
                        s = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                        ver, score = s.snapshot_and_score(q_mat, calibrated=False)
                        assert 0 <= ver <= n_writes
                        expected = np.zeros((d, n_rows), dtype=np.float32)
                        for j in range(ver):
                            expected[:, j] = 0.3
                        assert np.array_equal(score, expected), f"ver={ver} score mismatch"
                        seen_vers.add(int(ver))
                        r_cnt += 1
                    except Exception as ex:
                        r_errs += 1
                        if len(err_samples) < 5:
                            err_samples.append(f"{type(ex).__name__}: {ex}")
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if dt_ms > local_max_stall:
                        local_max_stall = dt_ms

            rt = threading.Thread(target=_reader, daemon=True)
            rt.start()
            for j in range(n_writes):
                try:
                    store.publish_batch(np.array([j]), np.full((1, d), 0.3, dtype=np.float32))
                    store.save_checkpoint(ckpt)
                except Exception as ex:
                    total_write_errs += 1
                    if len(err_samples) < 5:
                        err_samples.append(f"writer {type(ex).__name__}: {ex}")
            stop.set()
            rt.join(timeout=5)
            total_reader_errs += r_errs
            total_reads += r_cnt
            max_stall_ms = max(max_stall_ms, local_max_stall)
            min_distinct_gens = min(min_distinct_gens, len(seen_vers))

    ok = (total_write_errs == 0 and total_reader_errs == 0 and total_reads > 0)
    print(
        f"  #1 30-run concurrent checkpoints | ok={ok} w_err={total_write_errs} r_err={total_reader_errs} "
        f"reads={total_reads} min_gens={min_distinct_gens} max_stall={max_stall_ms:.2f}ms",
        flush=True,
    )
    return {
        "runs": 30,
        "writes_per_run": n_writes,
        "write_errors": total_write_errs,
        "reader_errors": total_reader_errs,
        "total_reads": total_reads,
        "min_distinct_generations": int(min_distinct_gens),
        "max_reader_stall_ms": float(max_stall_ms),
        "error_samples": err_samples,
        "ok": bool(ok),
    }


def run_2_endpoint_binding() -> Dict[str, Any]:
    ids = np.repeat(np.arange(9), [128] + [1] * 8)
    X = np.ones((len(ids), 1), dtype=np.float64)
    y = np.full_like(X, 0.8)

    def _v(Y_in, st=None, cap=1000):
        return verify_probe_only_interval_bound(
            np.ones(1), np.zeros(1), np.array([0.3]), X, Y_in, ids,
            alpha=0.025, max_evals=cap, two_sided_bound=True, state=st, return_state=True,
        )

    old = _v(y, cap=1)
    assert old[0] == "defer"
    rows = {}
    all_ok = True
    for a in (0.0, 0.05, 0.1, 0.2, 0.8):
        new = y.copy()
        new[ids == 0] = a
        clean = _v(new)
        reused = _v(new, old[-1])
        match = (clean[0] == reused[0])
        all_ok = all_ok and match
        rows[f"a={a:.2f}"] = {"clean": clean[0], "reused": reused[0], "match": bool(match)}
    legit = _v(y, old[-1], cap=1000)
    all_ok = all_ok and (legit[0] == "accept")
    print(f"  #2 endpoint binding | ok={all_ok} legit={legit[0]} rows={rows}", flush=True)
    return {"cases": rows, "legitimate_resume": legit[0], "state_hash_present": "state_hash" in old[-1], "ok": bool(all_ok)}


def run_6_contiguous_packed_routing() -> Dict[str, Any]:
    N, d, k, n_q = 4096, 384, 32, 64
    out: Dict[str, Any] = {}
    for sig in (0.50, 0.70, 0.74, 0.80):
        rng = np.random.default_rng(126600 + int(sig * 1000))
        true_c = _norm_rows(rng.normal(size=(k, d)))
        probs = rng.dirichlet(np.full(k, 1.5))
        true_a = rng.choice(k, size=N, p=probs)
        D = _norm_rows(true_c[true_a] + (sig / math.sqrt(d)) * rng.normal(size=(N, d)))
        Q = _norm_rows(true_c[rng.integers(0, k, size=n_q)] + (sig / math.sqrt(d)) * rng.normal(size=(n_q, d)))

        t_pack0 = time.perf_counter()
        cent = D[rng.choice(N, size=k, replace=False)].copy()
        for _ in range(3):
            lbl = np.argmax(D @ cent.T, axis=1)
            new_c = np.zeros_like(cent)
            for j in range(k):
                mask = lbl == j
                new_c[j] = D[mask].mean(0) if np.any(mask) else cent[j]
            cent = _norm_rows(new_c)
        lbl = np.argmax(D @ cent.T, axis=1)
        order = np.argsort(lbl, kind="stable")
        D_pack = np.ascontiguousarray(D[order])
        counts = np.bincount(lbl, minlength=k)
        nonempty = np.flatnonzero(counts > 0)
        offsets = np.zeros(len(nonempty) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts[nonempty])
        n_t = len(nonempty)
        axes = np.vstack([_norm_rows(D_pack[offsets[i]:offsets[i + 1]].mean(0)[None, :])[0] for i in range(n_t)])
        c_min = np.array([float(np.min(D_pack[offsets[i]:offsets[i + 1]] @ axes[i])) for i in range(n_t)])
        pack_ms = (time.perf_counter() - t_pack0) * 1000.0

        t0 = time.perf_counter()
        exact_ids = np.argmax(Q @ D.T, axis=1)
        blas_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        t_mat = Q @ axes.T
        bounds = np.where(
            t_mat >= c_min, 1.0,
            t_mat * c_min + np.sqrt(np.maximum(0.0, (1.0 - t_mat * t_mat) * (1.0 - c_min * c_min)))
        ) + 1e-6
        vis = 0
        rows_checked = 0
        got_ids = np.empty(n_q, dtype=np.int64)
        for i in range(n_q):
            q_i = Q[i]; u = bounds[i]
            ord_t = np.argsort(-u)
            t0_i = int(ord_t[0])
            s0, e0 = int(offsets[t0_i]), int(offsets[t0_i + 1])
            sc0 = D_pack[s0:e0] @ q_i
            h0 = int(np.argmax(sc0))
            best = float(sc0[h0]); win = int(order[s0 + h0]); vis += 1; rows_checked += (e0 - s0)
            for ti in ord_t[1:]:
                if u[ti] < best:
                    break
                ti_i = int(ti)
                s, e = int(offsets[ti_i]), int(offsets[ti_i + 1])
                sc = D_pack[s:e] @ q_i
                h = int(np.argmax(sc))
                vis += 1; rows_checked += (e - s)
                cand_id = int(order[s + h])
                if float(sc[h]) > best or (float(sc[h]) == best and cand_id < win):
                    best = float(sc[h]); win = cand_id
            got_ids[i] = win
        on_ms = (time.perf_counter() - t1) * 1000.0
        agree = int(np.sum(got_ids == exact_ids))
        assert agree == n_q, f"mismatch at sig={sig}: {agree}/{n_q}"
        tile_skip = 1.0 - vis / (n_q * n_t)
        row_skip = 1.0 - rows_checked / (n_q * N)
        out[f"r={sig:.2f}"] = {
            "n_tiles": n_t,
            "agree": agree,
            "n_queries": n_q,
            "tile_skip": float(tile_skip),
            "row_skip": float(row_skip),
            "pack_ms": float(pack_ms),
            "packed_online_ms": float(on_ms),
            "blas_ms": float(blas_ms),
        }
        print(
            f"  #6 packed r={sig:.2f} | tile_skip={tile_skip:.3f} row_skip={row_skip:.3f} "
            f"agree={agree}/{n_q} pack={pack_ms:.2f}ms on={on_ms:.2f}ms blas={blas_ms:.2f}ms",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round127_review_31fbbe3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_concurrent_checkpoints_30_runs": run_1_concurrent_checkpoints_30_pairs(),
        "item_2_endpoint_state_binding": run_2_endpoint_binding(),
        "item_6_contiguous_packed_routing": run_6_contiguous_packed_routing(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
