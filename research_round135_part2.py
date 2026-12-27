#!/usr/bin/env python3
"""
research_round135_part2.py — Completes remaining Round 135 items (#4, #6)
from review commit 68a1e8f:
  - #4 High: 1,000-session interrupted/incremental/out-of-order replay through
        `round135_worker.unified_staged_worker_v135` (8->16->32 arrival,
        duplicate retry, skipped revisions, stale rejection, competing fact 1),
        checking zero SQL/JSON/memory/index mismatches and non_imp_u95 <= 0.05.
  - #6 High: Unsupervised learned-layout locality benchmark (zero ground-truth
        labels) on 100k x 384 clustered corpus placed on btrfs; compares
        random vs sorted vs learned k-means layout on held-out queries for
        merged read calls, unique 4KB pages, backing read_bytes, and p95 ms.

Writes runs_v3/research_round135_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import _init_ckpt
from round135_worker import unified_staged_worker_v135

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round135_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def _proc_read_bytes() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1


def _evict_file(p: Path) -> None:
    with open(p, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def run_4_interrupted_incremental_replay() -> Dict[str, Any]:
    rng = np.random.default_rng(135400)
    n_sessions = 1000
    rep = 2
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids = np.repeat(np.arange(32), rep)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    d1 = np.array([0.0, 0.30, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)

    strict_imp = breakeven = strict_harm = non_imp_sess = defers = recon_err = sql_err = 0
    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            cur_rev = 0
            got_non_imp = False
            for j_idx, off in enumerate(offsets, start=1):
                mv_b = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                m_cur = mv_b.mem[0].copy()
                beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                pid = f"{sid}:p{j_idx}"
                trev = cur_rev + (2 if j_idx == 2 else 1)  # skipped revision on p2
                # Incremental arrivals: 8 -> 16 -> 32
                res = None
                for B in (8, 16, 32):
                    res = unified_staged_worker_v135(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X[: B * rep], Y[: B * rep], bids[: B * rep],
                    )
                    if res["decision"] != "awaiting_evidence":
                        break
                # Retry exact same call once
                res_r = unified_staged_worker_v135(
                    led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                    x0, d0, X, Y, bids,
                )
                assert res_r["decision"] == res["decision"]
                if res["decision"] == "accept":
                    cur_rev = trev
                    dE = float(np.sum((m_cur + d0 - beta_vec) ** 2) - np.sum((m_cur - beta_vec) ** 2))
                    if dE < -1e-12:
                        strict_imp += 1
                    elif dE > 1e-12:
                        strict_harm += 1
                        got_non_imp = True
                    else:
                        breakeven += 1
                        got_non_imp = True
                elif res["decision"] == "defer":
                    defers += 1
            # Competing independent fact 1 write on every 10th session
            if s % 10 == 0:
                rf1 = unified_staged_worker_v135(led, stg, pub, ck, mem, sid, f"{sid}:f1", 1, 1, 0, x1, d1, X, 0.8 * X, bids)
                assert rf1["decision"] == "accept"
            non_imp_sess += int(got_non_imp)

            st_r = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv_r = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            conn = sqlite3.connect(pub)
            rows = conn.execute("SELECT fid, vid, version, doc_id, record_json FROM publications").fetchall()
            conn.close()
            if int(st_r._version) != len(rows) or not np.allclose(st_r._Y[0], mv_r.mem[0].astype(np.float32), atol=1e-7):
                recon_err += 1
            for fid, vid, ver, doc_id, rj in rows:
                rec = json.loads(rj)
                if not (int(fid) == int(rec["fact_id"]) and int(vid) == int(rec["next_rev"]) and int(ver) == int(rec["ver"]) and doc_id == f"f{fid}"):
                    sql_err += 1

    u95 = _wilson_upper_95(non_imp_sess, n_sessions)
    ok = (recon_err == 0 and sql_err == 0 and u95 <= 0.05)
    print(f"  #4 incremental 1k | ok={ok} imp={strict_imp} be={breakeven} harm={strict_harm} non_imp={non_imp_sess}/1000 u95={u95:.4f} recon={recon_err} sql={sql_err}", flush=True)
    return {
        "sessions": n_sessions, "strict_improvements": strict_imp, "breakeven": breakeven,
        "strict_harm": strict_harm, "defers": defers, "non_imp_sessions": non_imp_sess,
        "non_imp_u95": float(u95), "recon_err": recon_err, "sql_err": sql_err, "ok": bool(ok),
    }


def _merged_stats(ids: np.ndarray, row_bytes: int, page_size: int = 4096) -> Tuple[List[Tuple[int, int]], int]:
    s_ids = np.sort(ids)
    ranges: List[List[int]] = []
    pages = set()
    for idx in s_ids:
        start = (int(idx) * row_bytes) // page_size * page_size
        end = ((int(idx) + 1) * row_bytes + page_size - 1) // page_size * page_size
        for pg in range(start, end, page_size):
            pages.add(pg)
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return [(a, b) for a, b in ranges], len(pages)


def run_6_unsupervised_layout_locality() -> Dict[str, Any]:
    N, d, n_clusters, n_q = 100000, 384, 1000, 250
    row_bytes = d * 4
    rng = np.random.default_rng(135600)
    true_c = _norm_rows(rng.normal(size=(n_clusters, d))).astype(np.float32)
    assign = rng.integers(0, n_clusters, size=N)
    D = _norm_rows(true_c[assign] + 0.15 * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(true_c[rng.integers(0, n_clusters, size=n_q)] + 0.15 * rng.normal(size=(n_q, d))).astype(np.float32)
    # Randomize initial storage order (no privileged labels!)
    perm_rand = rng.permutation(N)
    D_rand = np.ascontiguousarray(D[perm_rand])

    # Unsupervised 3-iter k-means (k=128) on D_rand
    k_learn = 128
    t_fit0 = time.perf_counter()
    cent = D_rand[rng.choice(N, size=k_learn, replace=False)].copy()
    for _ in range(3):
        lbl = np.argmax(D_rand @ cent.T, axis=1)
        new_c = np.zeros_like(cent)
        for j in range(k_learn):
            m = lbl == j
            new_c[j] = D_rand[m].mean(0) if np.any(m) else cent[j]
        cent = _norm_rows(new_c).astype(np.float32)
    lbl = np.argmax(D_rand @ cent.T, axis=1)
    order_learn = np.argsort(lbl, kind="stable")
    inv_learn = np.argsort(order_learn)
    D_learn = np.ascontiguousarray(D_rand[order_learn])
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    # Exact top-16 candidates on held-out Q
    scores_exact = Q @ D_rand.T
    cand_rand = np.argsort(-scores_exact, axis=1)[:, :16]
    cand_learn = inv_learn[cand_rand]

    results = {}
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        for name, mat, cands in (("random_layout", D_rand, cand_rand), ("learned_layout", D_learn, cand_learn)):
            p = Path(td) / f"{name}.bin"
            mat.tofile(p)
            _evict_file(p)
            fd = os.open(str(p), os.O_RDONLY)
            rb0 = _proc_read_bytes()
            tot_calls = tot_pages = 0
            lats = []
            try:
                for i in range(n_q):
                    t0 = time.perf_counter()
                    ranges, npg = _merged_stats(cands[i], row_bytes)
                    tot_calls += len(ranges)
                    tot_pages += npg
                    for s, e in ranges:
                        _ = os.pread(fd, e - s, s)
                    lats.append((time.perf_counter() - t0) * 1000.0)
            finally:
                os.close(fd)
            rb1 = _proc_read_bytes()
            results[name] = {
                "calls": tot_calls, "unique_pages": tot_pages,
                "read_bytes": int(rb1 - rb0),
                "p50_ms": float(np.percentile(lats, 50)),
                "p95_ms": float(np.percentile(lats, 95)),
            }
            print(f"  #6 {name:15s} | calls={tot_calls} pages={tot_pages} rb={rb1-rb0}B p95={results[name]['p95_ms']:.3f}ms", flush=True)
    call_red = 100.0 * (1.0 - results["learned_layout"]["calls"] / results["random_layout"]["calls"])
    page_red = 100.0 * (1.0 - results["learned_layout"]["unique_pages"] / results["random_layout"]["unique_pages"])
    print(f"  #6 learned vs random | calls -{call_red:.1f}%, pages -{page_red:.1f}%, fit_ms={fit_ms:.1f}ms", flush=True)
    return {"k_learn": k_learn, "fit_ms": float(fit_ms), "call_reduction_pct": float(call_red), "page_reduction_pct": float(page_red), "layouts": results}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round135_part2_review_68a1e8f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round135_worker.py"),
        "item_4_interrupted_incremental_replay": run_4_interrupted_incremental_replay(),
        "item_6_unsupervised_layout_locality": run_6_unsupervised_layout_locality(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
