#!/usr/bin/env python3
"""
research_round137_part2.py — Round 137 Part 2 addressing High items #4 and #6
from review commit 0a246b3:
  - #4 High: 10,000 randomized interrupted evidence sessions on
        `round137_worker.unified_staged_worker_v137` with preselected random
        interruption/prefix positions, delayed lower batch IDs, revision gaps,
        duplicate retries, competing fact-1 writes, and independent serial
        reconciliation (checkpoint version/values, exact FP64 memory, SQL/JSON
        journal attribution, non-improvement Wilson upper 95% bound <= 0.05).
  - #6 High: Physical storage locality on btrfs at k_learn = 1,000 across
        sigma in {0.04, 0.08, 0.15} (100k x 384, 1,000 true clusters, 250
        held-out queries), comparing random layout vs learned k=1000 layout
        with default readahead (POSIX_FADV_NORMAL) vs learned k=1000 layout
        with reduced readahead (POSIX_FADV_RANDOM).

Writes runs_v3/research_round137_part2/results.json and MANIFEST.sha256.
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
from round137_worker import unified_staged_worker_v137

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round137_part2"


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


def run_4_10k_interrupted_sessions() -> Dict[str, Any]:
    rng = np.random.default_rng(137400)
    n_sessions = 10000
    rep = 2
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    d1 = np.array([0.0, 0.30, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)

    strict_imp = breakeven = strict_harm = defers = non_imp_sess = 0
    crashes_injected = 0
    state_mismatches = sql_mismatches = recon_mismatches = total_records = 0

    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [
                str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")
            ]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            cur_rev = 0
            got_non_imp = False
            expected_mem: Dict[int, np.ndarray] = {
                0: np.zeros(4, dtype=np.float64),
                1: np.zeros(4, dtype=np.float64),
            }
            expected_pub: List[Tuple[int, int]] = []  # (fid, next_rev)

            # Preselect a random interruption position (proposal index 1..3, batch cutoff 1..15)
            crash_j = int(rng.integers(1, 4)) if (s % 4 == 0) else -1
            crash_b = int(rng.integers(1, 16)) if crash_j > 0 else -1

            for j_idx, off in enumerate(offsets, start=1):
                b_order = rng.permutation(32)
                bids = np.repeat(b_order, rep)
                X = np.eye(4, dtype=np.float64)[np.repeat(b_order % 4, rep)]
                mv_b = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                m_cur = mv_b.mem[0].copy()
                beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                pid = f"{sid}:p{j_idx}"
                trev = cur_rev + (2 if (j_idx == 2 and s % 3 == 0) else 1)

                # Simulate preselected random early partial-evidence interruption
                if j_idx == crash_j:
                    crashes_injected += 1
                    _ = unified_staged_worker_v137(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X[: crash_b * rep], Y[: crash_b * rep], bids[: crash_b * rep],
                    )

                res = None
                for B in (8, 16, 32):
                    if j_idx == crash_j and B < crash_b:
                        continue
                    res = unified_staged_worker_v137(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X[: B * rep], Y[: B * rep], bids[: B * rep],
                    )
                    if res["decision"] != "awaiting_evidence":
                        break

                if s % 5 == 0:
                    res_r = unified_staged_worker_v137(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X, Y, bids,
                    )
                    if res_r["decision"] != res["decision"]:
                        state_mismatches += 1

                if res["decision"] == "accept":
                    cur_rev = trev
                    expected_mem[0] = m_cur + d0
                    expected_pub.append((0, trev))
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

                if j_idx == 1 and s % 20 == 0:
                    rf1 = unified_staged_worker_v137(
                        led, stg, pub, ck, mem, sid, f"{sid}:f1", 1, 1, 0, x1, d1, X, 0.8 * X, bids
                    )
                    if rf1["decision"] != "accept":
                        state_mismatches += 1
                    else:
                        expected_mem[1] = expected_mem[1] + d1
                        expected_pub.append((1, 1))

            non_imp_sess += int(got_non_imp)

            # Independent serial reconciliation
            st_r = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv_r = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            conn = sqlite3.connect(pub)
            rows = conn.execute(
                "SELECT fid, vid, version, doc_id, record_json FROM publications ORDER BY version ASC"
            ).fetchall()
            conn.close()
            total_records += len(rows)

            if int(st_r._version) != len(rows) or len(rows) != len(expected_pub):
                recon_mismatches += 1
            if not np.allclose(mv_r.mem[0], expected_mem[0], rtol=0.0, atol=1e-12):
                recon_mismatches += 1
            if not np.allclose(mv_r.mem[1], expected_mem[1], rtol=0.0, atol=1e-12):
                recon_mismatches += 1
            if not np.allclose(st_r._Y[0], mv_r.mem[0].astype(np.float32), atol=1e-7):
                state_mismatches += 1

            for idx_row, ((fid, vid, ver, doc_id, rj), (efid, evid)) in enumerate(zip(rows, expected_pub), start=1):
                rec = json.loads(rj)
                if not (
                    int(fid) == int(rec["fact_id"]) == efid
                    and int(vid) == int(rec["next_rev"]) == evid
                    and int(ver) == int(rec["ver"]) == idx_row
                    and doc_id == f"f{fid}"
                ):
                    sql_mismatches += 1

    u95 = _wilson_upper_95(non_imp_sess, n_sessions)
    ok = (
        state_mismatches == 0
        and sql_mismatches == 0
        and recon_mismatches == 0
        and u95 <= 0.05
    )
    print(
        f"  #4 10k interrupted | ok={ok} crashes={crashes_injected} recs={total_records} "
        f"imp={strict_imp} be={breakeven} harm={strict_harm} non_imp={non_imp_sess}/10000 "
        f"u95={u95:.4f} st_err={state_mismatches} sql_err={sql_mismatches} recon_err={recon_mismatches}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "crashes_injected": crashes_injected,
        "total_records": total_records,
        "strict_improvements": strict_imp,
        "breakeven": breakeven,
        "strict_harm": strict_harm,
        "defers": defers,
        "non_imp_sessions": non_imp_sess,
        "non_imp_u95": float(u95),
        "state_mismatches": state_mismatches,
        "sql_mismatches": sql_mismatches,
        "recon_mismatches": recon_mismatches,
        "ok": bool(ok),
    }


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


def _bench_layout(path: Path, cand: np.ndarray, win: np.ndarray, Q: np.ndarray, row_bytes: int, d: int, fadvise_mode: int) -> Dict[str, Any]:
    _evict_file(path)
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, fadvise_mode)
        rb0 = _proc_read_bytes()
        calls = pages = 0
        lats = []
        for i in range(len(Q)):
            t0 = time.perf_counter()
            w, nc, npg = _read_decode_rerank(fd, cand[i], Q[i], row_bytes, d)
            lats.append((time.perf_counter() - t0) * 1000.0)
            assert w == int(win[i])
            calls += nc
            pages += npg
        rb = int(_proc_read_bytes() - rb0)
    finally:
        os.close(fd)
    return {
        "calls": calls,
        "pages": pages,
        "read_bytes": rb,
        "p95_ms": float(np.percentile(lats, 95)),
    }


def run_6_btrfs_k1000_readahead() -> Dict[str, Any]:
    N, d, n_clusters, n_q, k_learn = 100000, 384, 1000, 250, 1000
    row_bytes = d * 4
    rows = []

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        for sig in (0.04, 0.08, 0.15):
            rng = np.random.default_rng(137600 + int(sig * 1000))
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

            p_r = Path(td) / f"rand_{sig:.2f}.bin"
            D_rand.tofile(p_r)
            m_rand = _bench_layout(p_r, cand_r, fp32_win_r, Q, row_bytes, d, os.POSIX_FADV_NORMAL)
            p_r.unlink(missing_ok=True)

            # Learn k=1,000 spherical k-means (3 iterations)
            cent = D_rand[rng.choice(N, size=k_learn, replace=False)].copy()
            for _ in range(3):
                lbl = np.argmax(D_rand @ cent.T, axis=1)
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
            m_norm = _bench_layout(p_l, cand_l, win_l, Q, row_bytes, d, os.POSIX_FADV_NORMAL)
            m_fadv_rand = _bench_layout(p_l, cand_l, win_l, Q, row_bytes, d, os.POSIX_FADV_RANDOM)
            p_l.unlink(missing_ok=True)

            call_red = round(100.0 * (1.0 - m_norm["calls"] / max(1, m_rand["calls"])), 2)
            byte_red_norm = round(100.0 * (1.0 - m_norm["read_bytes"] / max(1, m_rand["read_bytes"])), 2)
            byte_red_fadv = round(100.0 * (1.0 - m_fadv_rand["read_bytes"] / max(1, m_rand["read_bytes"])), 2)
            row = {
                "sigma": sig,
                "k_learn": k_learn,
                "mean_true_clusters_per_shortlist": round(mean_clusters, 3),
                "rand_normal": m_rand,
                "learn_normal": m_norm,
                "learn_fadv_random": m_fadv_rand,
                "call_red_pct": call_red,
                "byte_red_normal_pct": byte_red_norm,
                "byte_red_fadv_random_pct": byte_red_fadv,
                "agree": "250/250",
            }
            rows.append(row)
            print(
                f"  #6 sig={sig:.2f} k={k_learn} (cl={mean_clusters:.2f}) | "
                f"calls {m_rand['calls']}->{m_norm['calls']} ({call_red:+.1f}% red) | "
                f"bytes norm={m_norm['read_bytes']/1e6:.2f}MB ({byte_red_norm:+.1f}% red) "
                f"fadv_rand={m_fadv_rand['read_bytes']/1e6:.2f}MB ({byte_red_fadv:+.1f}% red) | "
                f"p95 rand={m_rand['p95_ms']:.2f} norm={m_norm['p95_ms']:.2f} fadv={m_fadv_rand['p95_ms']:.2f}ms",
                flush=True,
            )
    return {"n_queries": n_q, "k_learn": k_learn, "rows": rows, "ok": True}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round137_part2_review_0a246b3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round137_worker.py"),
        "item_4_10k_interrupted_sessions": run_4_10k_interrupted_sessions(),
        "item_6_btrfs_k1000_readahead": run_6_btrfs_k1000_readahead(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
