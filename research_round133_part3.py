#!/usr/bin/env python3
"""
research_round133_part3.py — Round 133 Part 3 addressing High item #6
from review commit 004baee with REAL physical backing-store reads on btrfs
(fixing the earlier tmpfs /tmp placement where POSIX_FADV_DONTNEED was a no-op).

Compares end-to-end (INT4 candidate construction + FP32 rerank) and rerank-only:
  - memmap_f16, memmap_f32, memmap_adapt (16->32, gap < 0.05)
  - coalesced_pread_f16, coalesced_pread_f32 (sorted 4KB page-coalesced pread)
  - direct_pread_f16 (per-candidate os.pread control)
Records real `/proc/self/io` `read_bytes`, `ru_majflt`, `ru_minflt`,
p50/p95/p99 ms, and 250/250 exact FP32 winner agreement.

Writes runs_v3/research_round133_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round133_part3"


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


def _coalesced_pread_rows(fd: int, ids: np.ndarray, row_bytes: int, d: int, page_size: int = 4096) -> np.ndarray:
    """Read `ids` via sorted, merged page-aligned os.pread calls."""
    s_ids = np.sort(ids)
    # Merge ranges that touch or overlap the same 4KB page
    ranges: List[List[int]] = []
    for idx in s_ids:
        start = (int(idx) * row_bytes) // page_size * page_size
        end = ((int(idx) + 1) * row_bytes + page_size - 1) // page_size * page_size
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    bufs = [(s, os.pread(fd, e - s, s)) for s, e in ranges]
    out = np.empty((len(ids), d), dtype=np.float32)
    for k, idx in enumerate(ids):
        off = int(idx) * row_bytes
        for s, data in bufs:
            if s <= off < s + len(data):
                rel = off - s
                out[k] = np.frombuffer(data, dtype=np.float32, count=d, offset=rel)
                break
    return out


def _direct_pread_rows(fd: int, ids: np.ndarray, row_bytes: int, d: int) -> np.ndarray:
    out = np.empty((len(ids), d), dtype=np.float32)
    for k, idx in enumerate(ids):
        data = os.pread(fd, row_bytes, int(idx) * row_bytes)
        out[k] = np.frombuffer(data, dtype=np.float32, count=d)
    return out


def run_6_real_storage_study() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    row_bytes = d * 4
    rng = np.random.default_rng(133600)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    # Measure candidate construction time (INT4 scan over 100k vectors)
    t_cand0 = time.perf_counter()
    cur_sc = np.full((n_q, 32), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, 32), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        part = np.argpartition(-scs, 31, axis=1)[:, :32]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, 31, axis=1)[:, :32]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_sc = np.take_along_axis(cur_sc, ord_f, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)
    cand_total_ms = (time.perf_counter() - t_cand0) * 1000.0
    cand_per_q_ms = cand_total_ms / n_q

    results: Dict[str, Any] = {}
    # Place temp file on btrfs (REPO_ROOT), NOT tmpfs (/tmp)!
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        p = Path(td) / "D_fp32.bin"
        D.tofile(p)

        def _bench(name: str, evict: bool, kind: str, k_mode: str):
            if evict:
                _evict_file(p)
            fd = os.open(str(p), os.O_RDONLY) if "pread" in kind else -1
            mm = np.memmap(p, dtype=np.float32, mode="r", shape=(N, d)) if kind == "memmap" else None
            rb0 = _proc_read_bytes()
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            lats: List[float] = []
            hits = 0
            try:
                for i in range(n_q):
                    q_i = Q[i]
                    t0 = time.perf_counter()
                    if k_mode == "16":
                        c = cand_id[i, :16]
                    elif k_mode == "32":
                        c = cand_id[i, :32]
                    else:
                        c = cand_id[i, :32] if float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05 else cand_id[i, :16]
                    if kind == "memmap":
                        rows = np.asarray(mm[c])
                    elif kind == "coalesced_pread":
                        rows = _coalesced_pread_rows(fd, c, row_bytes, d)
                    else:
                        rows = _direct_pread_rows(fd, c, row_bytes, d)
                    hits += int(c[int(np.argmax(rows @ q_i))] == fp32_top1[i])
                    lats.append((time.perf_counter() - t0) * 1000.0)
            finally:
                if fd >= 0:
                    os.close(fd)
                if mm is not None:
                    del mm
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            rb1 = _proc_read_bytes()
            p50, p95, p99 = [float(np.percentile(lats, q)) for q in (50, 95, 99)]
            rec = {
                "evicted": evict, "agree": hits,
                "rerank_p50_ms": p50, "rerank_p95_ms": p95, "rerank_p99_ms": p99,
                "e2e_p95_ms": float(cand_per_q_ms + p95),
                "minor_faults": int(r1.ru_minflt - r0.ru_minflt),
                "major_faults": int(r1.ru_majflt - r0.ru_majflt),
                "read_bytes": int(rb1 - rb0),
            }
            results[name] = rec
            print(
                f"  #6 {name:24s} | agree={hits}/250 rerank_p95={p95:.3f}ms e2e_p95={rec['e2e_p95_ms']:.3f}ms "
                f"maj={rec['major_faults']:4d} rb={rec['read_bytes']:>10d}B",
                flush=True,
            )

        _bench("evicted_memmap_f16", True, "memmap", "16")
        _bench("evicted_memmap_adapt", True, "memmap", "adapt")
        _bench("evicted_memmap_f32", True, "memmap", "32")
        _bench("evicted_coalesced_f16", True, "coalesced_pread", "16")
        _bench("evicted_coalesced_f32", True, "coalesced_pread", "32")
        _bench("evicted_direct_f16", True, "direct_pread", "16")
        _bench("warm_memmap_f16", False, "memmap", "16")
        _bench("warm_memmap_f32", False, "memmap", "32")

    real_io_observed = results["evicted_memmap_f16"]["read_bytes"] > 0
    return {
        "backing_fs": "btrfs (/home)",
        "file_bytes": int(N * d * 4),
        "n_queries": n_q,
        "cand_construction_total_ms": float(cand_total_ms),
        "cand_construction_per_q_ms": float(cand_per_q_ms),
        "real_backing_store_io_observed": bool(real_io_observed),
        "policies": results,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round133_part3_review_004baee",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_real_storage_study": run_6_real_storage_study(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
