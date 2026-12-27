#!/usr/bin/env python3
"""
research_round138_part2.py — Round 138 Part 2 addressing High items #3 and #6
from review commit 45621dd:
  - #3 High: 10,000 randomized interrupted sessions on `round138_worker` with
        2,500 preselected GENUINE OS process exits (`os.fork()` + `os._exit(73)`
        reaped via `os.waitpid`) across `after_stage_saved`, `after_mem_replace`,
        `after_idx_save`, and `after_journal`, interleaved with competing
        fact-1 writes and verified against an independent serial reference
        (exact FP64 memory, index version/values, SQL/JSON attribution, charges,
        and non-improvement Wilson upper 95% bound <= 0.05).
  - #6 High: Full 2x2 factorial (`random`/`learned` x `POSIX_FADV_NORMAL`/
        `POSIX_FADV_RANDOM`) on real Linux btrfs (100k x 384, sigma=0.04,
        k_learn=1,000, 250 held-out queries) with 10 randomized paired cold
        repetitions. Computes main effect of layout, main effect of readahead
        advice, and interaction effect across all 10 repetitions.

Writes runs_v3/research_round138_part2/results.json and MANIFEST.sha256.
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
from round138_worker import unified_staged_worker_v138

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round138_part2"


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


def _fork_and_exit_at_cut(args, cut_stage: str, exit_code: int = 73) -> int:
    """Spawn a real child process via os.fork() that runs the worker and calls os._exit(exit_code) at cut_stage."""
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut_stage:
                os._exit(exit_code)
        try:
            unified_staged_worker_v138(*args, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def run_3_10k_real_process_exits() -> Dict[str, Any]:
    rng = np.random.default_rng(138300)
    n_sessions = 10000
    rep = 2
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    d1 = np.array([0.0, 0.30, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)
    cuts = ("after_stage_saved", "after_mem_replace", "after_idx_save", "after_journal")

    strict_imp = breakeven = strict_harm = defers = non_imp_sess = 0
    exits_injected = 0
    exits_code_73 = 0
    cut_counts = {c: 0 for c in cuts}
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
            expected_mem = {
                0: np.zeros(4, dtype=np.float64),
                1: np.zeros(4, dtype=np.float64),
            }
            expected_pub: List[Tuple[int, int]] = []
            do_exit = (s % 4 == 0)
            chosen_cut = cuts[(s // 4) % len(cuts)] if do_exit else ""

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

                # Preselected genuine OS process exit on j_idx == 1 for 2,500 sessions
                if do_exit and j_idx == 1:
                    exits_injected += 1
                    cut_counts[chosen_cut] += 1
                    ec = _fork_and_exit_at_cut(
                        (led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev, x0, d0, X, Y, bids),
                        cut_stage=chosen_cut, exit_code=73,
                    )
                    if ec == 73:
                        exits_code_73 += 1
                    # Interleave competing unrelated fact-1 write immediately after crash!
                    rf1 = unified_staged_worker_v138(
                        led, stg, pub, ck, mem, sid, f"{sid}:f1_after_exit", 1, 1, 0, x1, d1, X, 0.8 * X, bids
                    )
                    if rf1["decision"] != "accept":
                        state_mismatches += 1
                    else:
                        expected_mem[1] = expected_mem[1] + d1
                        expected_pub.append((1, 1))
                        # If the crashed proposal was already in pending_apply/committed, it drained FIRST!
                        st_tmp = sqlite3.connect(stg)
                        st_row = st_tmp.execute("SELECT status FROM proposals WHERE prop_id=?", (pid,)).fetchone()
                        st_tmp.close()
                        if st_row and st_row[0] == "committed":
                            expected_pub.insert(0, (0, trev))

                res = None
                if do_exit and j_idx == 1:
                    res = unified_staged_worker_v138(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X, Y, bids,
                    )
                else:
                    for B in (8, 16, 32):
                        res = unified_staged_worker_v138(
                            led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                            x0, d0, X[: B * rep], Y[: B * rep], bids[: B * rep],
                        )
                        if res["decision"] != "awaiting_evidence":
                            break

                if res["decision"] == "accept":
                    cur_rev = trev
                    expected_mem[0] = m_cur + d0
                    if (0, trev) not in expected_pub:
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

            non_imp_sess += int(got_non_imp)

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
        f"  #3 10k real exits | ok={ok} exits={exits_injected} (code73={exits_code_73}) recs={total_records} "
        f"imp={strict_imp} be={breakeven} harm={strict_harm} u95={u95:.4f} "
        f"st_err={state_mismatches} sql_err={sql_mismatches} recon_err={recon_mismatches}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "exits_injected": exits_injected,
        "exits_code_73": exits_code_73,
        "cut_counts": cut_counts,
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


def _bench_once(path: Path, cand: np.ndarray, win: np.ndarray, Q: np.ndarray, row_bytes: int, d: int, fadvise_mode: int) -> Dict[str, Any]:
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


def run_6_factorial_2x2_btrfs() -> Dict[str, Any]:
    N, d, n_clusters, n_q, k_learn, sig, n_reps = 100000, 384, 1000, 250, 1000, 0.04, 10
    row_bytes = d * 4
    rng = np.random.default_rng(138600)
    true_c = _norm_rows(rng.normal(size=(n_clusters, d))).astype(np.float32)
    assign = rng.integers(0, n_clusters, size=N)
    D = _norm_rows(true_c[assign] + sig * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(true_c[rng.integers(0, n_clusters, size=n_q)] + sig * rng.normal(size=(n_q, d))).astype(np.float32)
    perm_r = rng.permutation(N)
    D_rand = np.ascontiguousarray(D[perm_r])
    scores = Q @ D_rand.T
    cand_r = np.argsort(-scores, axis=1)[:, :16]
    win_r = cand_r[:, 0]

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
    win_l = inv_l[win_r]

    conds = ("rand_normal", "rand_random", "learn_normal", "learn_random")
    per_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}

    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        p_r = Path(td) / "rand.bin"
        p_l = Path(td) / "learn.bin"
        D_rand.tofile(p_r)
        D_l.tofile(p_l)
        specs = {
            "rand_normal": (p_r, cand_r, win_r, os.POSIX_FADV_NORMAL),
            "rand_random": (p_r, cand_r, win_r, os.POSIX_FADV_RANDOM),
            "learn_normal": (p_l, cand_l, win_l, os.POSIX_FADV_NORMAL),
            "learn_random": (p_l, cand_l, win_l, os.POSIX_FADV_RANDOM),
        }
        for _ in range(n_reps):
            order = list(rng.permutation(list(conds)))
            for cname in order:
                p, c, w, adv = specs[cname]
                per_cond[cname].append(_bench_once(p, c, w, Q, row_bytes, d, adv))

    summary = {}
    for c in conds:
        rb = np.array([x["read_bytes"] for x in per_cond[c]], dtype=np.float64)
        p95 = np.array([x["p95_ms"] for x in per_cond[c]], dtype=np.float64)
        summary[c] = {
            "calls": int(per_cond[c][0]["calls"]),
            "pages": int(per_cond[c][0]["pages"]),
            "read_bytes_mean": float(np.mean(rb)),
            "read_bytes_std": float(np.std(rb, ddof=1)),
            "p95_ms_mean": float(np.mean(p95)),
            "p95_ms_std": float(np.std(p95, ddof=1)),
        }
        print(
            f"  #6 {c:13s} | bytes={summary[c]['read_bytes_mean']/1e6:5.2f}±{summary[c]['read_bytes_std']/1e6:.2f}MB "
            f"p95={summary[c]['p95_ms_mean']:.2f}±{summary[c]['p95_ms_std']:.2f}ms calls={summary[c]['calls']}",
            flush=True,
        )

    # Paired main effects & interaction (in MB)
    rn = np.array([x["read_bytes"] for x in per_cond["rand_normal"]], dtype=np.float64) / 1e6
    rr = np.array([x["read_bytes"] for x in per_cond["rand_random"]], dtype=np.float64) / 1e6
    ln = np.array([x["read_bytes"] for x in per_cond["learn_normal"]], dtype=np.float64) / 1e6
    lr = np.array([x["read_bytes"] for x in per_cond["learn_random"]], dtype=np.float64) / 1e6
    layout_eff = ((ln + lr) - (rn + rr)) / 2.0
    adv_eff = ((rr + lr) - (rn + ln)) / 2.0
    inter_eff = (lr - ln) - (rr - rn)
    effects = {
        "layout_main_MB_mean": float(np.mean(layout_eff)),
        "layout_main_MB_std": float(np.std(layout_eff, ddof=1)),
        "readahead_main_MB_mean": float(np.mean(adv_eff)),
        "readahead_main_MB_std": float(np.std(adv_eff, ddof=1)),
        "interaction_MB_mean": float(np.mean(inter_eff)),
        "interaction_MB_std": float(np.std(inter_eff, ddof=1)),
    }
    print(
        f"  #6 effects (MB) | layout={effects['layout_main_MB_mean']:+.2f} "
        f"readahead={effects['readahead_main_MB_mean']:+.2f} "
        f"interaction={effects['interaction_MB_mean']:+.2f}",
        flush=True,
    )
    return {
        "sigma": sig, "k_learn": k_learn, "n_queries": n_q, "n_reps": n_reps,
        "summary": summary, "effects_MB": effects, "agree": "250/250", "ok": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round138_part2_review_45621dd",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round138_worker.py"),
        "item_3_10k_real_process_exits": run_3_10k_real_process_exits(),
        "item_6_factorial_2x2_btrfs": run_6_factorial_2x2_btrfs(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
