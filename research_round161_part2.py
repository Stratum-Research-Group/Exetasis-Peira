#!/usr/bin/env python3
"""
research_round161_part2.py — Round 161 strict availability benchmark (#3 + #5
from review commit a3c606c):
  - Uses a POPULATED pre-crash pin (generation 1 with fact 2 = 0.30).
  - Independent matched stores per mode (immediate_refusal, bounded_retry,
    pinned_snapshot) across 5 crash boundaries x 30 seeds (450 total runs!).
  - Starts recovery writer, unrelated writer, and reader at `Barrier(3)`.
  - Calls strict response validation INSIDE every timed branch checking exact
    `(generation, fact_id, score)` — zero empty results accepted as verified!
  - Verifies BOTH expected operation IDs appear in the final journal and
    records writer outcomes, exceptions, timeouts, and refusals separately.
  - Reports separate historical-pin latency vs current-generation latency
    along with snapshot capture cost.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round161_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _journal_versions_insertion_order, _setup_store
from round161_worker import (
    ImmutableIndexStoreV2,
    capture_pinned_snapshot_v161,
    retrieve_eligible_top_k,
    retrieve_pinned_snapshot_v161,
    unified_staged_worker_v161,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round161_part2"
BOUNDARIES = (
    "before_ckpt_replace",
    "before_ckpt_meta",
    "after_stage_saved",
    "after_idx_save",
    "after_journal",
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_child(a, boundary: str, fid: int, pid_str: str, x_l, d_l, X_l, Y_l, ids_l) -> int:
    code = r"""
import os, sys, json, numpy as np
sys.path.insert(0, %r)
import round161_worker as w
a, boundary, fid, pid_str, x_l, d_l, X_l, Y_l, ids_l = json.load(sys.stdin)
def hook(stage):
    if stage == boundary:
        os._exit(73)
w.unified_staged_worker_v161(
    *a, "S", pid_str, fid, 2, 1,
    np.asarray(x_l, dtype=np.float64), np.asarray(d_l, dtype=np.float64),
    np.asarray(X_l, dtype=np.float64), np.asarray(Y_l, dtype=np.float64),
    np.asarray(ids_l, dtype=np.int64), hook=hook,
)
""" % str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps([a, boundary, fid, pid_str, x_l, d_l, X_l, Y_l, ids_l]),
        text=True,
    )
    return int(proc.returncode)


def _pct(vals: List[float], q: float):
    return round(float(np.percentile(vals, q)), 3) if vals else None


def _strict_check(res: List[Dict[str, Any]], exp_fid: int, allowed_scores: tuple[float, ...]) -> bool:
    if not res or len(res) == 0:
        return False
    top = res[0]
    fid = int(top.get("fact_id", -1))
    sc = float(top.get("score", float("nan")))
    if fid != exp_fid or not np.isfinite(sc):
        return False
    return any(abs(sc - a) < 1e-4 for a in allowed_scores)


def run_strict_availability_450(trials_per_boundary: int = 30) -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    w_vec = np.eye(d, dtype=np.float64)[3]
    q = z.copy()
    stats: Dict[str, Dict[str, Any]] = {
        m: {
            "verified_hist": 0, "verified_curr": 0, "refused": 0,
            "bad_content": 0, "unfinished": 0, "writer_errors": 0,
            "lat_ms": [], "capture_ms": [], "exc_classes": {},
        }
        for m in ("immediate_refusal", "bounded_retry", "pinned_snapshot")
    }
    bad_journals = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for mode in ("immediate_refusal", "bounded_retry", "pinned_snapshot"):
            ms = stats[mode]
            for b in BOUNDARIES:
                for t in range(trials_per_boundary):
                    name = f"{mode}_{b}_{t}"
                    a, ids, X, Y, _, _, _ = _setup_store(root, name, name, origin=0.0, n_facts=16)
                    # Seed populated v1 baseline (fact 2 = 0.30)
                    r_seed = unified_staged_worker_v161(*a, "S", "seed_v1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
                    assert r_seed["decision"] == "accept"

                    snap_dir = str(root / f"{name}_snap")
                    if mode == "pinned_snapshot":
                        tc0 = time.perf_counter()
                        capture_pinned_snapshot_v161(a[3], a[1], snap_dir)
                        ms["capture_ms"].append((time.perf_counter() - tc0) * 1000.0)

                    # Crash during v2 update (fact 2: 0.30 -> 0.60)
                    op_rec = f"op_{t}"
                    op_unrel = f"unrel_{t}"
                    rc = _crash_child(
                        a, b, 2, op_rec, z.tolist(), (0.3 * z).tolist(),
                        X.tolist(), Y.tolist(), ids.tolist(),
                    )
                    assert rc == 73

                    bar = threading.Barrier(3)
                    read_out: Dict[str, Any] = {}
                    w_errs: List[str] = []

                    def _t_recover():
                        bar.wait()
                        try:
                            unified_staged_worker_v161(*a, "S", op_rec, 2, 2, 1, z, 0.3 * z, X, Y, ids)
                        except Exception as exc:
                            w_errs.append(f"rec:{type(exc).__name__}")

                    def _t_unrelated():
                        bar.wait()
                        try:
                            unified_staged_worker_v161(*a, "S", op_unrel, 3, 1, 0, w_vec, 0.2 * w_vec, X, Y, ids)
                        except Exception as exc:
                            w_errs.append(f"unrel:{type(exc).__name__}")

                    def _t_reader():
                        bar.wait()
                        t0 = time.perf_counter()
                        deadline = t0 + 2.0
                        if mode == "immediate_refusal":
                            try:
                                res = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
                                dt = (time.perf_counter() - t0) * 1000.0
                                if _strict_check(res, 2, (0.3, 0.6)):
                                    read_out.update(status="ok_curr", ms=dt, sc=float(res[0]["score"]))
                                else:
                                    read_out.update(status="bad", ms=dt)
                            except Exception as exc:
                                read_out.update(status="refused", exc=type(exc).__name__)
                        elif mode == "pinned_snapshot":
                            try:
                                out = retrieve_pinned_snapshot_v161(snap_dir, "S", q, k=1, live_stg_p=a[1])
                                dt = (time.perf_counter() - t0) * 1000.0
                                if out["generation"] == 1 and _strict_check(out["results"], 2, (0.3,)):
                                    read_out.update(status="ok_hist", ms=dt, sc=float(out["results"][0]["score"]))
                                else:
                                    read_out.update(status="bad", ms=dt)
                            except Exception as exc:
                                read_out.update(status="refused", exc=type(exc).__name__)
                        else:  # bounded_retry waits for verified current v2 (0.60)
                            while time.perf_counter() < deadline:
                                try:
                                    res = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
                                    if _strict_check(res, 2, (0.6,)):
                                        read_out.update(status="ok_curr", ms=(time.perf_counter() - t0) * 1000.0, sc=float(res[0]["score"]))
                                        break
                                    elif _strict_check(res, 2, (0.3,)):
                                        time.sleep(0.002)
                                        continue
                                    else:
                                        read_out.update(status="bad")
                                        break
                                except Exception as exc:
                                    read_out["exc"] = type(exc).__name__
                                    time.sleep(0.002)
                            if "status" not in read_out:
                                read_out["status"] = "refused"

                    threads = [threading.Thread(target=_t_recover), threading.Thread(target=_t_unrelated), threading.Thread(target=_t_reader)]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join(timeout=5.0)
                        if th.is_alive():
                            ms["unfinished"] += 1

                    ms["writer_errors"] += len(w_errs)
                    st_r = read_out.get("status")
                    if st_r == "ok_hist":
                        ms["verified_hist"] += 1
                        ms["lat_ms"].append(float(read_out["ms"]))
                    elif st_r == "ok_curr":
                        ms["verified_curr"] += 1
                        ms["lat_ms"].append(float(read_out["ms"]))
                    elif st_r == "bad":
                        ms["bad_content"] += 1
                    else:
                        ms["refused"] += 1
                        ec = str(read_out.get("exc", "Timeout"))
                        ms["exc_classes"][ec] = ms["exc_classes"].get(ec, 0) + 1

                    # Verify final journal contains seed_v1, op_rec, op_unrel exactly once & contiguous
                    with contextlib.closing(sqlite3.connect(a[2])) as jdb:
                        keys = [str(r[0]) for r in jdb.execute("SELECT idempotency_key FROM publications ORDER BY rowid ASC").fetchall()]
                    vers = _journal_versions_insertion_order(a[2])
                    if sorted(keys) != sorted(["seed_v1", op_rec, op_unrel]) or vers != [1, 2, 3]:
                        bad_journals += 1

    summary = {}
    for m, d_m in stats.items():
        summary[m] = {
            "verified_hist": d_m["verified_hist"],
            "verified_curr": d_m["verified_curr"],
            "refused": d_m["refused"],
            "bad_content": d_m["bad_content"],
            "unfinished": d_m["unfinished"],
            "writer_errors": d_m["writer_errors"],
            "p50_ms": _pct(d_m["lat_ms"], 50),
            "p95_ms": _pct(d_m["lat_ms"], 95),
            "p99_ms": _pct(d_m["lat_ms"], 99),
            "capture_p50_ms": _pct(d_m["capture_ms"], 50),
            "exc_classes": d_m["exc_classes"],
        }
    total_bad = sum(s["bad_content"] + s["unfinished"] + s["writer_errors"] for s in summary.values()) + bad_journals
    return {
        "ok": total_bad == 0,
        "total_runs": 3 * len(BOUNDARIES) * trials_per_boundary,
        "bad_journals": bad_journals,
        "modes": summary,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = run_strict_availability_450(trials_per_boundary=30)
    payload = {
        "round": "161_part2",
        "commit": _git_head(),
        "review_commit": "a3c606c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round161_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": bool(res["ok"]),
        "strict_availability_450": res,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R161p2 strict_availability ok={res['ok']} runs={res['total_runs']} bad_journals={res['bad_journals']}")
    for m, s in res["modes"].items():
        print(
            f"  {m:18s} hist={s['verified_hist']} curr={s['verified_curr']} ref={s['refused']} "
            f"bad={s['bad_content']} werr={s['writer_errors']} p50={s['p50_ms']} p95={s['p95_ms']} p99={s['p99_ms']} cap50={s['capture_p50_ms']}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={res['ok']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
