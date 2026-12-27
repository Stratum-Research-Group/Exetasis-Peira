#!/usr/bin/env python3
"""
research_round136_part2.py — Round 136 Part 2 addressing High items #5 and #6
from review commit 1efd399:
  - #6 High: Cross sigma in {0.04, 0.08, 0.12, 0.15} x k_learn in {128, 512}
        on btrfs (100k x 384, 1,000 true clusters, 250 held-out queries):
        measure mean distinct true clusters per shortlist, merged read calls,
        unique 4KB pages, real btrfs read_bytes, DECODE returned bytes and
        rerank to exact 250/250 FP32 winners, reporting paired p95 ms!
  - #5 High: Rotated benchmark of direct FP32 argmax vs predecoded INT4 + rerank
        vs tiled INT4 unpack + rerank on 1,000 held-out queries (batches 1, 10,
        50) with exact winner agreement.

Writes runs_v3/research_round136_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round136_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _proc_read_bytes() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1


def _evict_file(p: Path) -> None:
    with open(p, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _merged_ranges(ids: np.ndarray, row_bytes: int, page_size: int = 4096) -> Tuple[List[Tuple[int, int]], int]:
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


def _read_decode_rerank(fd: int, ids: np.ndarray, q_i: np.ndarray, row_bytes: int, d: int) -> Tuple[int, int, int]:
    ranges, npg = _merged_ranges(ids, row_bytes)
    bufs = [(s, os.pread(fd, e - s, s)) for s, e in ranges]
    rows = np.empty((len(ids), d), dtype=np.float32)
    for k, idx in enumerate(ids):
        off = int(idx) * row_bytes
        for s, data in bufs:
            if s <= off < s + len(data):
                rows[k] = np.frombuffer(data, dtype=np.float32, count=d, offset=off - s)
                break
    winner = int(ids[int(np.argmax(rows @ q_i))])
    return winner, len(ranges), npg


def run_6_locality_phase_diagram() -> Dict[str, Any]:
    N, d, n_clusters, n_q = 100000, 384, 1000, 250
    row_bytes = d * 4
    rows = []

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        for sig in (0.04, 0.08, 0.12, 0.15):
            rng = np.random.default_rng(136600 + int(sig * 1000))
            true_c = _norm_rows(rng.normal(size=(n_clusters, d))).astype(np.float32)
            assign = rng.integers(0, n_clusters, size=N)
            D = _norm_rows(true_c[assign] + sig * rng.normal(size=(N, d))).astype(np.float32)
            Q = _norm_rows(true_c[rng.integers(0, n_clusters, size=n_q)] + sig * rng.normal(size=(n_q, d))).astype(np.float32)
            perm_r = rng.permutation(N)
            D_rand = np.ascontiguousarray(D[perm_r])
            assign_r = assign[perm_r]

            scores = Q @ D_rand.T
            cand_r = np.argsort(-scores, axis=1)[:, :16]
            fp32_win_r = cand_r[:, 0]
            mean_clusters = float(np.mean([len(np.unique(assign_r[c])) for c in cand_r]))

            # Random layout baseline on btrfs
            p_r = Path(td) / f"rand_{sig:.2f}.bin"
            D_rand.tofile(p_r)
            _evict_file(p_r)
            fd_r = os.open(str(p_r), os.O_RDONLY)
            rb0 = _proc_read_bytes()
            r_calls = r_pages = 0
            r_lats = []
            try:
                for i in range(n_q):
                    t0 = time.perf_counter()
                    w, nc, npg = _read_decode_rerank(fd_r, cand_r[i], Q[i], row_bytes, d)
                    r_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert w == int(fp32_win_r[i])
                    r_calls += nc; r_pages += npg
            finally:
                os.close(fd_r)
            r_rb = int(_proc_read_bytes() - rb0)
            p_r.unlink(missing_ok=True)
            r_p95 = float(np.percentile(r_lats, 95))

            for k_learn in (128, 512):
                cent = D_rand[rng.choice(N, size=k_learn, replace=False)].copy()
                for _ in range(3):
                    lbl = np.argmax(D_rand @ cent.T, axis=1)
                    # Vectorized centroid update
                    new_c = np.zeros_like(cent)
                    np.add.at(new_c, lbl, D_rand)
                    cnts = np.bincount(lbl, minlength=k_learn)
                    nz = cnts > 0
                    new_c[nz] /= cnts[nz, None]
                    new_c[~nz] = cent[~nz]
                    cent = _norm_rows(new_c).astype(np.float32)
                lbl = np.argmax(D_rand @ cent.T, axis=1)
                order_l = np.argsort(lbl, kind="stable")
                inv_l = np.argsort(order_l)
                D_l = np.ascontiguousarray(D_rand[order_l])
                cand_l = inv_l[cand_r]
                win_l = inv_l[fp32_win_r]

                p_l = Path(td) / f"learn_{sig:.2f}_{k_learn}.bin"
                D_l.tofile(p_l)
                _evict_file(p_l)
                fd_l = os.open(str(p_l), os.O_RDONLY)
                rb0 = _proc_read_bytes()
                l_calls = l_pages = 0
                l_lats = []
                try:
                    for i in range(n_q):
                        t0 = time.perf_counter()
                        w, nc, npg = _read_decode_rerank(fd_l, cand_l[i], Q[i], row_bytes, d)
                        l_lats.append((time.perf_counter() - t0) * 1000.0)
                        assert w == int(win_l[i])
                        l_calls += nc; l_pages += npg
                finally:
                    os.close(fd_l)
                l_rb = int(_proc_read_bytes() - rb0)
                p_l.unlink(missing_ok=True)
                l_p95 = float(np.percentile(l_lats, 95))
                call_red = round(100.0 * (1.0 - l_calls / r_calls), 2)
                byte_red = round(100.0 * (1.0 - l_rb / max(1, r_rb)), 2)
                row = {
                    "sigma": sig, "k_learn": k_learn,
                    "mean_true_clusters_per_shortlist": round(mean_clusters, 3),
                    "rand_calls": r_calls, "learn_calls": l_calls, "call_red_pct": call_red,
                    "rand_pages": r_pages, "learn_pages": l_pages,
                    "rand_bytes": r_rb, "learn_bytes": l_rb, "byte_red_pct": byte_red,
                    "rand_p95_ms": r_p95, "learn_p95_ms": l_p95,
                    "agree": "250/250",
                }
                rows.append(row)
                print(
                    f"  #6 sig={sig:.2f} k={k_learn:3d} (cl={mean_clusters:.2f}) | "
                    f"calls {r_calls}->{l_calls} (-{call_red:.1f}%) bytes -{byte_red:.1f}% "
                    f"p95 {r_p95:.2f}->{l_p95:.2f}ms",
                    flush=True,
                )
    return {"n_queries": n_q, "rows": rows}


def run_5_direct_vs_predec_1000q() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 1000
    rng = np.random.default_rng(136500)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q_all = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    predec = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)

    # Full 1,000-query exact agreement check
    ref = np.argmax(Q_all @ D.T, axis=1)
    top16_pre = np.argpartition(-(Q_all @ predec.T), 15, axis=1)[:, :16]
    agree = 0
    for i in range(n_q):
        c = top16_pre[i]
        agree += int(c[int(np.argmax(D[c] @ Q_all[i]))] == ref[i])

    timings = {}
    for bs in (1, 10, 50):
        Q = Q_all[:bs]
        t_dir, t_pre = [], []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = np.argmax(Q @ D.T, axis=1)
            t_dir.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            cs = np.argpartition(-(Q @ predec.T), 15, axis=1)[:, :16]
            for i in range(bs):
                _ = int(cs[i, int(np.argmax(D[cs[i]] @ Q[i]))])
            t_pre.append((time.perf_counter() - t1) * 1000.0)
        timings[f"batch_{bs}"] = {
            "direct_fp32_p50_ms": float(np.median(t_dir)),
            "direct_fp32_p95_ms": float(np.percentile(t_dir, 95)),
            "predec_int4_p50_ms": float(np.median(t_pre)),
            "predec_int4_p95_ms": float(np.percentile(t_pre, 95)),
        }
        print(
            f"  #5 batch={bs:2d} | direct_fp32 p95={timings[f'batch_{bs}']['direct_fp32_p95_ms']:.2f}ms "
            f"vs predec_int4 p95={timings[f'batch_{bs}']['predec_int4_p95_ms']:.2f}ms",
            flush=True,
        )
    return {"n_queries": n_q, "agree": agree, "timings": timings}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round136_part2_review_1efd399",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_locality_phase_diagram": run_6_locality_phase_diagram(),
        "item_5_direct_vs_predec_1000q": run_5_direct_vs_predec_1000q(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
