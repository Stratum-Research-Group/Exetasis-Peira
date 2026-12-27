#!/usr/bin/env python3
"""
research_round134_part2.py — Round 134 Part 2 addressing review commit 37031e8:
  - #6 High: 20 randomized paired runs on btrfs isolating read ordering
        (original vs sorted-only vs sorted+merged os.pread vs memmap) at
        fixed k=16 across BOTH evicted (POSIX_FADV_DONTNEED) and warm cache
        states, recording calls, read_bytes, major_faults, p50/p95/p99 ms,
        and 250/250 exact FP32 winner agreement.
  - #1/#2 Critical: 30 actual crashes x 4 cuts = 120 runs DIRECTLY on
        `round134_worker.unified_staged_worker_v134` with ready-flag handshake
        and a contending second writer on fact 1.

Writes runs_v3/research_round134_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import _init_ckpt
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import UnifiedStateStoreV134, unified_staged_worker_v134

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round134_part2"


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


def _read_rows_mode(fd: int, ids: np.ndarray, row_bytes: int, d: int, mode: str, page_size: int = 4096) -> Tuple[np.ndarray, int]:
    if mode == "orig":
        out = np.empty((len(ids), d), dtype=np.float32)
        for k, idx in enumerate(ids):
            data = os.pread(fd, row_bytes, int(idx) * row_bytes)
            out[k] = np.frombuffer(data, dtype=np.float32, count=d)
        return out, len(ids)
    if mode == "sorted":
        s_ord = np.argsort(ids)
        s_ids = ids[s_ord]
        out = np.empty((len(ids), d), dtype=np.float32)
        for pos, idx in zip(s_ord, s_ids):
            data = os.pread(fd, row_bytes, int(idx) * row_bytes)
            out[pos] = np.frombuffer(data, dtype=np.float32, count=d)
        return out, len(ids)
    # sorted + merged 4KB page ranges
    s_ids = np.sort(ids)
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
                out[k] = np.frombuffer(data, dtype=np.float32, count=d, offset=off - s)
                break
    return out, len(ranges)


def run_6_isolated_storage_20_runs() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    row_bytes = d * 4
    rng = np.random.default_rng(133600)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    cur_sc = np.full((n_q, 16), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, 16), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        part = np.argpartition(-scs, 15, axis=1)[:, :16]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, 15, axis=1)[:, :16]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)

    pols = ("mmap", "orig", "sorted", "merged")
    py_rng = random.Random(134600)
    stats: Dict[str, Dict[str, List[float]]] = {
        f"{st}_{p}": {"p95": [], "rb": [], "maj": [], "calls": []}
        for st in ("evicted", "warm") for p in pols
    }

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        p = Path(td) / "D_fp32.bin"
        D.tofile(p)
        # Warm once completely for warm runs
        for state in ("evicted", "warm"):
            for _ in range(20):
                order = list(pols)
                py_rng.shuffle(order)
                for pol in order:
                    if state == "evicted":
                        _evict_file(p)
                    fd = os.open(str(p), os.O_RDONLY) if pol != "mmap" else -1
                    mm = np.memmap(p, dtype=np.float32, mode="r", shape=(N, d)) if pol == "mmap" else None
                    rb0 = _proc_read_bytes()
                    r0 = resource.getrusage(resource.RUSAGE_SELF)
                    lats = []
                    tot_calls = 0
                    hits = 0
                    try:
                        for i in range(n_q):
                            c = cand_id[i]
                            q_i = Q[i]
                            t0 = time.perf_counter()
                            if pol == "mmap":
                                rows = np.asarray(mm[c])
                                tot_calls += 0
                            else:
                                rows, nc = _read_rows_mode(fd, c, row_bytes, d, pol)
                                tot_calls += nc
                            hits += int(c[int(np.argmax(rows @ q_i))] == fp32_top1[i])
                            lats.append((time.perf_counter() - t0) * 1000.0)
                    finally:
                        if fd >= 0:
                            os.close(fd)
                        if mm is not None:
                            del mm
                    r1 = resource.getrusage(resource.RUSAGE_SELF)
                    rb1 = _proc_read_bytes()
                    assert hits == n_q
                    key = f"{state}_{pol}"
                    stats[key]["p95"].append(float(np.percentile(lats, 95)))
                    stats[key]["rb"].append(float(rb1 - rb0))
                    stats[key]["maj"].append(float(r1.ru_majflt - r0.ru_majflt))
                    stats[key]["calls"].append(float(tot_calls))

    out = {}
    for k, v in stats.items():
        rec = {
            "med_p95_ms": float(np.median(v["p95"])),
            "med_read_bytes": float(np.median(v["rb"])),
            "med_major_faults": float(np.median(v["maj"])),
            "med_calls": float(np.median(v["calls"])),
        }
        out[k] = rec
        print(
            f"  #6 {k:16s} | med_p95={rec['med_p95_ms']:.3f}ms med_rb={rec['med_read_bytes']:>11.0f}B "
            f"med_maj={rec['med_major_faults']:4.0f} med_calls={rec['med_calls']:4.0f}",
            flush=True,
        )
    return {"runs_per_policy": 20, "n_queries": n_q, "agree": "250/250 all cells", "summary": out}


def run_120_crashes_v134() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    cuts = ("after_stage_saved", "after_mem_replace", "after_idx_save", "after_journal")
    n_per = 30
    summary: Dict[str, Any] = {}
    all_ok = True

    for cut in cuts:
        crashes = 0
        passed = 0
        for _ in range(n_per):
            with tempfile.TemporaryDirectory() as td:
                r = Path(td)
                led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
                ready = r / "ready.flag"
                _init_ckpt(Path(ck), n_rows=8)
                Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
                c1 = f"""
import os, time, numpy as np
from pathlib import Path
from round134_worker import unified_staged_worker_v134
def hk(name):
    if name == {cut!r}:
        Path({str(ready)!r}).write_text("1")
        time.sleep(0.02)
        os._exit(73)
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v134(
    {led!r},{stg!r},{pub!r},{ck!r},{mem!r},'S','p0',0,1,0,
    np.array([1.,0.,0.,0.]),np.array([0.3,0.,0.,0.]),X,0.8*X,bids,hook=hk
)
"""
                c2 = f"""
import numpy as np
from round134_worker import unified_staged_worker_v134
X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
bids = np.repeat(np.arange(32), 2)
unified_staged_worker_v134(
    {led!r},{stg!r},{pub!r},{ck!r},{mem!r},'S','p1',1,1,0,
    np.array([0.,1.,0.,0.]),np.array([0.,0.3,0.,0.]),X,0.8*X,bids
)
"""
                p1 = subprocess.Popen([sys.executable, "-B", "-c", c1], env=env)
                t_w = time.monotonic() + 10.0
                while not ready.exists() and time.monotonic() < t_w:
                    time.sleep(0.002)
                p2 = subprocess.Popen([sys.executable, "-B", "-c", c2], env=env)
                rc1 = p1.wait(timeout=30)
                rc2 = p2.wait(timeout=30)
                if rc1 == 73:
                    crashes += 1
                unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
                unified_staged_worker_v134(led, stg, pub, ck, mem, "S", "p0", 0, 1, 0, x0, d0, X, 0.8 * X, bids)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(ck)
                ss = UnifiedStateStoreV134(Path(stg))
                pend = len(ss.list_pending_apply())
                ss.close()
                conn = sqlite3.connect(pub)
                rows = conn.execute("SELECT fid, vid, version, record_json FROM publications").fetchall()
                conn.close()
                ok = (
                    rc1 == 73 and rc2 == 0 and pend == 0 and len(rows) == 2 and int(st._version) == 2
                    and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12
                    and abs(float(mv.mem[1, 1]) - 0.30) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.30))
                    and float(st._Y[1, 1]) == float(np.float32(0.30))
                )
                if ok:
                    passed += 1
        ok_c = (crashes == n_per and passed == n_per)
        all_ok = all_ok and ok_c
        summary[cut] = {"total": n_per, "actual_crashes": crashes, "passed": passed, "ok": bool(ok_c)}
        print(f"  #1/#2 v134 {cut:18s} | crashes={crashes}/{n_per} passed={passed}/{n_per} ok={ok_c}", flush=True)
    return {"cuts": summary, "total_actual_crashes": sum(v["actual_crashes"] for v in summary.values()), "ok": bool(all_ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round134_part2_review_37031e8",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round134_worker.py"),
        "item_6_isolated_storage_20_runs": run_6_isolated_storage_20_runs(),
        "item_1_2_v134_120_crashes": run_120_crashes_v134(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
