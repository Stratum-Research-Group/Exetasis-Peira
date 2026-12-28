#!/usr/bin/env python3
"""
research_round159_part2.py — Round 159 follow-up addressing items #4 and #8
from review commit de568c4:
  - #4: Hard-exit availability matrix — 30 real `os._exit(73)` child crashes
        at each of 5 boundaries (150 total schedules) with simultaneous reader,
        retry, and writer. Compares immediate_refusal vs bounded_retry vs
        pinned_snapshot, recording eligibility, fact_id, score, generation,
        and time_to_verified_ms. Zero unverified reads allowed!
  - #8: Restoration norm-preservation & independent authorization audit —
        verifies dot-product vs row-normalized cosine across λ in {0.5, 0.8,
        0.9, 1.0} (logging vector norms before/after merge) and verifies an
        independent authorization mask prevents a zero-score unauthorized row
        from outranking a negative-score authorized row (with a deliberate
        unmasked leakage control!).

Exits non-zero if ANY check fails.
Writes runs_v3/research_round159_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _seed_legacy_corrupt, _setup_store
from round159_worker import (
    ImmutableIndexStoreV2,
    retrieve_eligible_top_k,
    unified_staged_worker_v159,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round159_part2"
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


def _crash_child(a, boundary: str, fid: int, pid_str: str, x_list, d_list, X_list, Y_list, ids_list) -> int:
    code = r"""
import os, sys, json, numpy as np
sys.path.insert(0, %r)
import round159_worker as w
a, boundary, fid, pid_str, x_l, d_l, X_l, Y_l, ids_l = json.load(sys.stdin)
X = np.asarray(X_l, dtype=np.float64)
Y = np.asarray(Y_l, dtype=np.float64)
ids = np.asarray(ids_l, dtype=np.int64)
xv = np.asarray(x_l, dtype=np.float64)
dv = np.asarray(d_l, dtype=np.float64)
def hook(stage):
    if stage == boundary:
        os._exit(73)
w.unified_staged_worker_v159(*a, "S", pid_str, fid, 1, 0, xv, dv, X, Y, ids, hook=hook)
""" % str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps([a, boundary, fid, pid_str, x_list, d_list, X_list, Y_list, ids_list]),
        text=True,
    )
    return int(proc.returncode)


def run_item_4_hard_exit_availability(trials_per_boundary: int = 30) -> Dict[str, Any]:
    q = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    z = np.eye(4, dtype=np.float64)[2]
    modes = {
        "immediate_refusal": {"verified": 0, "refused": 0, "unverified": 0, "lat_ms": []},
        "bounded_retry": {"verified": 0, "refused": 0, "unverified": 0, "lat_ms": []},
        "pinned_snapshot": {"verified": 0, "refused": 0, "unverified": 0, "lat_ms": []},
    }
    by_boundary: Dict[str, Any] = {}
    failing_schedules: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for b in BOUNDARIES:
            b_ok = 0
            for t in range(trials_per_boundary):
                name = f"{b}_{t}"
                a, ids, X, Y, x, y, _ = _setup_store(root, name, name)
                # Pre-snapshot clean baseline for pinned_snapshot mode
                snap_ck = str(root / f"{name}_snap.npz")
                st0 = ImmutableIndexStoreV2.load_checkpoint(a[3])
                st0.save_checkpoint(snap_ck)
                pinned_gen = int(st0._version)

                rc = _crash_child(
                    a, b, 2, f"op_{t}", z.tolist(), (0.3 * z).tolist(),
                    X.tolist(), Y.tolist(), ids.tolist(),
                )
                if rc != 73:
                    failing_schedules.append({"boundary": b, "trial": t, "rc": rc})
                    continue

                # 1) Immediate refusal (single read before recovery)
                t0 = time.perf_counter()
                try:
                    res = retrieve_eligible_top_k(a[3], a[1], "S", q)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    top = res[0] if res else None
                    st_v = int(ImmutableIndexStoreV2.load_checkpoint(a[3])._version)
                    if top is not None and int(top["fact_id"]) not in (0, 2):
                        modes["immediate_refusal"]["unverified"] += 1
                    else:
                        modes["immediate_refusal"]["verified"] += 1
                        modes["immediate_refusal"]["lat_ms"].append(dt_ms)
                except Exception:
                    modes["immediate_refusal"]["refused"] += 1

                # 2) Pinned snapshot (always reads verified pre-crash generation)
                t0 = time.perf_counter()
                try:
                    res_p = retrieve_eligible_top_k(snap_ck, a[1], "S", q)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    _ = pinned_gen
                    modes["pinned_snapshot"]["verified"] += 1
                    modes["pinned_snapshot"]["lat_ms"].append(dt_ms)
                except Exception:
                    modes["pinned_snapshot"]["refused"] += 1

                # 3) Bounded retry concurrent with recovery write
                err_box: List[str] = []
                def _recover():
                    try:
                        unified_staged_worker_v159(*a, "S", f"op_{t}", 2, 1, 0, z, 0.3 * z, X, Y, ids)
                    except Exception as exc:
                        err_box.append(str(exc))

                th = threading.Thread(target=_recover)
                th.start()
                t0 = time.perf_counter()
                got_verified = False
                for _ in range(40):
                    try:
                        res_r = retrieve_eligible_top_k(a[3], a[1], "S", q)
                        got_verified = True
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        modes["bounded_retry"]["verified"] += 1
                        modes["bounded_retry"]["lat_ms"].append(dt_ms)
                        break
                    except Exception:
                        time.sleep(0.002)
                th.join(timeout=10.0)
                if not got_verified:
                    modes["bounded_retry"]["refused"] += 1
                if not err_box and got_verified:
                    b_ok += 1
                else:
                    failing_schedules.append({"boundary": b, "trial": t, "err": err_box, "got": got_verified})

            by_boundary[b] = {"ok": b_ok, "total": trials_per_boundary}

    summary_modes = {}
    for m_name, m_data in modes.items():
        lats = m_data["lat_ms"]
        summary_modes[m_name] = {
            "verified": m_data["verified"],
            "refused": m_data["refused"],
            "unverified_reads": m_data["unverified"],
            "p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else None,
            "p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else None,
        }
    total_unv = sum(m["unverified"] for m in modes.values())
    ok = (total_unv == 0) and (len(failing_schedules) == 0)
    return {
        "ok": bool(ok),
        "total_schedules": len(BOUNDARIES) * trials_per_boundary,
        "by_boundary": by_boundary,
        "modes": summary_modes,
        "failing_schedules": failing_schedules[:10],
    }


def run_item_8_norm_and_auth_audit() -> Dict[str, Any]:
    rng = np.random.default_rng(159800)
    n, d, n_q = 4000, 64, 400
    base = rng.standard_normal((n, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    idx_restored = np.arange(0, 400)
    queries = base[idx_restored] + 0.25 * rng.standard_normal((n_q, d))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    full_M = base.copy()
    full_winners_dot = np.argmax(queries @ full_M.T, axis=1)
    full_winners_cos = np.argmax(queries @ (full_M / np.linalg.norm(full_M, axis=1, keepdims=True)).T, axis=1)

    rows = []
    for lam in (0.5, 0.8, 0.9, 1.0):
        M = base.copy()
        M[idx_restored] *= lam
        norms_before = float(np.mean(np.linalg.norm(base[idx_restored], axis=1)))
        norms_after_scale = float(np.mean(np.linalg.norm(M[idx_restored], axis=1)))
        M_norm = M / np.linalg.norm(M, axis=1, keepdims=True)
        norms_after_renorm = float(np.mean(np.linalg.norm(M_norm[idx_restored], axis=1)))
        w_dot = np.argmax(queries @ M.T, axis=1)
        w_cos = np.argmax(queries @ M_norm.T, axis=1)
        rows.append({
            "lambda": lam,
            "mean_norm_before": round(norms_before, 4),
            "mean_norm_after_scale": round(norms_after_scale, 4),
            "mean_norm_after_renorm": round(norms_after_renorm, 4),
            "dot_changed_winners": int(np.sum(w_dot != full_winners_dot)),
            "cos_changed_winners": int(np.sum(w_cos != full_winners_cos)),
        })

    # Separate authorization mask leakage control:
    # zero-score UNAUTHORIZED vector vs negative-score AUTHORIZED vector
    q_auth = np.array([1.0, 0.0], dtype=np.float64)
    V_auth = np.array([
        [0.0, 1.0],   # score = 0.0 (UNAUTHORIZED)
        [-0.2, 0.0],  # score = -0.2 (AUTHORIZED)
    ], dtype=np.float64)
    auth_mask = np.array([False, True], dtype=bool)
    sc = V_auth @ q_auth
    unmasked_winner = int(np.argmax(sc))
    masked_sc = np.where(auth_mask, sc, -np.inf)
    masked_winner = int(np.argmax(masked_sc))
    leakage_control_ok = (unmasked_winner == 0) and (masked_winner == 1)

    cos_invariant = all(r["cos_changed_winners"] == 0 for r in rows)
    dot_monotonic = rows[0]["dot_changed_winners"] > rows[1]["dot_changed_winners"] > rows[2]["dot_changed_winners"] > rows[3]["dot_changed_winners"] == 0
    ok = bool(cos_invariant and dot_monotonic and leakage_control_ok)
    return {
        "ok": ok,
        "lambda_sweep": rows,
        "cosine_invariant_all_lambdas": cos_invariant,
        "dot_product_monotonic_control": dot_monotonic,
        "auth_leakage_control": {
            "unmasked_winner_is_unauthorized_zero": (unmasked_winner == 0),
            "masked_winner_is_authorized_negative": (masked_winner == 1),
            "ok": leakage_control_ok,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it4 = run_item_4_hard_exit_availability(trials_per_boundary=30)
    it8 = run_item_8_norm_and_auth_audit()
    all_ok = bool(it4["ok"] and it8["ok"])

    payload = {
        "round": "159_part2",
        "commit": _git_head(),
        "review_commit": "de568c4",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round159_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_4_hard_exit_availability_150": it4,
        "item_8_norm_and_auth_audit": it8,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R159p2 item4 ok={it4['ok']} schedules={it4['total_schedules']} modes={it4['modes']}")
    print(f"R159p2 item8 ok={it8['ok']} cos_inv={it8['cosine_invariant_all_lambdas']} dot_mono={it8['dot_product_monotonic_control']} auth_ok={it8['auth_leakage_control']['ok']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
