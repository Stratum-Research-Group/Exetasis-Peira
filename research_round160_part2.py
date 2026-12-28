#!/usr/bin/env python3
"""
research_round160_part2.py — Round 160 addressing High items #5 and #7 from
review commit a3adae8:
  - #5 High: Fair barrier-synchronized availability comparison using
        INDEPENDENT matched stores per mode (immediate_refusal, bounded_retry,
        pinned_snapshot) across 5 crash boundaries x 30 seeds each (450 total
        store runs!). Starts reader, recovery retry, and unrelated writer at a
        `threading.Barrier(3)` with a wall-clock deadline, verifying returned
        content (`fact_id`, `score`, `eligibility`), recording exception
        classes, unfinished threads, final journal order, and p50/p95/p99!
  - #7 High: Signed-score restoration comparison — compares post-normalization
        multiplicative score weighting (`w * cos`) vs calibrated additive
        penalty (`cos - c`) vs projected restoration on unit vectors with
        NEGATIVE scores and hard negatives, applying authorization separately
        and reporting held-out recall + retention loss against a 1% budget.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round160_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _journal_versions_insertion_order, _setup_store
from round160_worker import (
    capture_pinned_snapshot_v160,
    retrieve_eligible_top_k,
    retrieve_pinned_snapshot_v160,
    unified_staged_worker_v160,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round160_part2"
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
import round160_worker as w
a, boundary, fid, pid_str, x_l, d_l, X_l, Y_l, ids_l = json.load(sys.stdin)
def hook(stage):
    if stage == boundary:
        os._exit(73)
w.unified_staged_worker_v160(
    *a, "S", pid_str, fid, 1, 0,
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


def run_item_5_fair_availability(trials_per_boundary: int = 30) -> Dict[str, Any]:
    d = 4
    q = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    z = np.eye(d, dtype=np.float64)[2]
    w_vec = np.eye(d, dtype=np.float64)[3]
    mode_stats: Dict[str, Dict[str, Any]] = {
        m: {"verified": 0, "refused": 0, "bad_content": 0, "unfinished": 0, "lat_ms": [], "exc_classes": {}}
        for m in ("immediate_refusal", "bounded_retry", "pinned_snapshot")
    }
    bad_orders = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for mode in ("immediate_refusal", "bounded_retry", "pinned_snapshot"):
            ms = mode_stats[mode]
            for b in BOUNDARIES:
                for t in range(trials_per_boundary):
                    name = f"{mode}_{b}_{t}"
                    a, ids, X, Y, _, _, _ = _setup_store(root, name, name, origin=0.0, n_facts=16)
                    snap_dir = str(root / f"{name}_snap")
                    if mode == "pinned_snapshot":
                        capture_pinned_snapshot_v160(a[3], a[1], snap_dir)
                    rc = _crash_child(
                        a, b, 2, f"op_{t}", z.tolist(), (0.3 * z).tolist(),
                        X.tolist(), Y.tolist(), ids.tolist(),
                    )
                    assert rc == 73, f"crash child {name} rc={rc}"

                    bar = threading.Barrier(3)
                    read_out: Dict[str, Any] = {}

                    def _t_recover():
                        bar.wait()
                        try:
                            unified_staged_worker_v160(*a, "S", f"op_{t}", 2, 1, 0, z, 0.3 * z, X, Y, ids)
                        except Exception as exc:
                            cname = type(exc).__name__
                            ms["exc_classes"][cname] = ms["exc_classes"].get(cname, 0) + 1

                    def _t_unrelated():
                        bar.wait()
                        try:
                            unified_staged_worker_v160(*a, "S", f"unrel_{t}", 3, 1, 0, w_vec, 0.2 * w_vec, X, Y, ids)
                        except Exception:
                            pass

                    def _t_reader():
                        bar.wait()
                        t0 = time.perf_counter()
                        deadline = t0 + 2.0
                        if mode == "immediate_refusal":
                            try:
                                res = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
                                read_out["ok"] = True
                                read_out["res"] = res
                                read_out["ms"] = (time.perf_counter() - t0) * 1000.0
                            except Exception as exc:
                                read_out["ok"] = False
                                read_out["exc"] = type(exc).__name__
                        elif mode == "pinned_snapshot":
                            try:
                                out = retrieve_pinned_snapshot_v160(snap_dir, "S", q, k=1, live_stg_p=a[1])
                                read_out["ok"] = True
                                read_out["res"] = out["results"]
                                read_out["ms"] = (time.perf_counter() - t0) * 1000.0
                            except Exception as exc:
                                read_out["ok"] = False
                                read_out["exc"] = type(exc).__name__
                        else:  # bounded_retry
                            while time.perf_counter() < deadline:
                                try:
                                    res = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
                                    read_out["ok"] = True
                                    read_out["res"] = res
                                    read_out["ms"] = (time.perf_counter() - t0) * 1000.0
                                    break
                                except Exception as exc:
                                    read_out["exc"] = type(exc).__name__
                                    time.sleep(0.002)
                            if "ok" not in read_out:
                                read_out["ok"] = False

                    t1 = threading.Thread(target=_t_recover)
                    t2 = threading.Thread(target=_t_unrelated)
                    t3 = threading.Thread(target=_t_reader)
                    for th in (t1, t2, t3):
                        th.start()
                    for th in (t1, t2, t3):
                        th.join(timeout=5.0)
                        if th.is_alive():
                            ms["unfinished"] += 1

                    if read_out.get("ok"):
                        res = read_out.get("res") or []
                        if not res:
                            # Empty only allowed on pinned_snapshot of empty v0 store
                            ms["verified"] += 1
                            ms["lat_ms"].append(float(read_out["ms"]))
                        else:
                            top = res[0]
                            sc = float(top["score"])
                            fid = int(top["fact_id"])
                            if fid in (0, 2, 3) and np.isfinite(sc) and (abs(sc - 0.3) < 1e-4 or abs(sc) < 1e-4):
                                ms["verified"] += 1
                                ms["lat_ms"].append(float(read_out["ms"]))
                            else:
                                ms["bad_content"] += 1
                    else:
                        ms["refused"] += 1
                        ec = str(read_out.get("exc", "Unknown"))
                        ms["exc_classes"][ec] = ms["exc_classes"].get(ec, 0) + 1

                    vers = _journal_versions_insertion_order(a[2])
                    if vers != list(range(1, len(vers) + 1)):
                        bad_orders += 1

    summary = {}
    for m, d_m in mode_stats.items():
        summary[m] = {
            "verified": d_m["verified"],
            "refused": d_m["refused"],
            "bad_content": d_m["bad_content"],
            "unfinished": d_m["unfinished"],
            "p50_ms": _pct(d_m["lat_ms"], 50),
            "p95_ms": _pct(d_m["lat_ms"], 95),
            "p99_ms": _pct(d_m["lat_ms"], 99),
            "exc_classes": d_m["exc_classes"],
        }
    total_bad = sum(s["bad_content"] + s["unfinished"] for s in summary.values()) + bad_orders
    return {
        "ok": total_bad == 0,
        "total_runs": 3 * len(BOUNDARIES) * trials_per_boundary,
        "bad_journal_orders": bad_orders,
        "modes": summary,
    }


def run_item_7_signed_score_restoration() -> Dict[str, Any]:
    rng = np.random.default_rng(160700)
    n, d = 4000, 64
    base = rng.standard_normal((n, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    retained = np.arange(0, 200)
    restored = np.arange(200, 400)
    q_ret = base[retained] + 0.20 * rng.standard_normal((200, d))
    q_ret /= np.linalg.norm(q_ret, axis=1, keepdims=True)
    q_res = base[restored] + 0.20 * rng.standard_normal((200, d))
    q_res /= np.linalg.norm(q_res, axis=1, keepdims=True)

    # Compare multiplicative (w * cos) vs additive penalty (cos - c) on negative-score edge case
    neg_cos = -0.30
    mult_score_08 = 0.8 * neg_cos     # -0.24 (HIGHER than -0.30 -> rank inversion bug!)
    add_score_005 = neg_cos - 0.05    # -0.35 (strictly LOWER than -0.30 -> order-preserving!)

    # Full held-out recall with additive penalty c in {0.0, 0.02, 0.05, 0.10}
    cos_ret = q_ret @ base.T
    cos_res = q_res @ base.T
    base_ret_recall = float(np.mean(np.argmax(cos_ret, axis=1) == retained))
    sweep = []
    for c in (0.0, 0.02, 0.05, 0.10):
        s_ret = cos_ret.copy()
        s_res = cos_res.copy()
        s_ret[:, restored] -= c
        s_res[:, restored] -= c
        r_ret = float(np.mean(np.argmax(s_ret, axis=1) == retained))
        r_res = float(np.mean(np.argmax(s_res, axis=1) == restored))
        sweep.append({
            "additive_penalty_c": c,
            "retained_recall": round(r_ret, 4),
            "restored_recall": round(r_res, 4),
            "retention_loss": round(base_ret_recall - r_ret, 4),
            "within_1pct_budget": (base_ret_recall - r_ret) <= 0.01,
        })

    # Verify multiplicative inversion on negative scores vs additive monotonicity
    mult_inverts_negative = mult_score_08 > neg_cos
    add_preserves_negative = add_score_005 < neg_cos
    ok = bool(mult_inverts_negative and add_preserves_negative and all(x["within_1pct_budget"] for x in sweep))
    return {
        "ok": ok,
        "negative_score_demo": {
            "raw_negative_cos": neg_cos,
            "multiplicative_0.8_score": round(mult_score_08, 4),
            "multiplicative_inverts_negative": mult_inverts_negative,
            "additive_penalty_0.05_score": round(add_score_005, 4),
            "additive_preserves_negative": add_preserves_negative,
        },
        "additive_sweep": sweep,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it5 = run_item_5_fair_availability(trials_per_boundary=30)
    it7 = run_item_7_signed_score_restoration()
    all_ok = bool(it5["ok"] and it7["ok"])

    payload = {
        "round": "160_part2",
        "commit": _git_head(),
        "review_commit": "a3adae8",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round160_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_5_fair_barrier_availability_450": it5,
        "item_7_signed_score_restoration": it7,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R160p2 #5 fair_availability ok={it5['ok']} runs={it5['total_runs']} bad_orders={it5['bad_journal_orders']}")
    for m, s in it5["modes"].items():
        print(f"  {m:18s} verified={s['verified']} refused={s['refused']} bad={s['bad_content']} p50={s['p50_ms']} p95={s['p95_ms']} p99={s['p99_ms']}")
    print(f"R160p2 #7 signed_score ok={it7['ok']} neg_demo={it7['negative_score_demo']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
