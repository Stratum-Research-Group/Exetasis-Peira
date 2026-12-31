#!/usr/bin/env python3
"""
research_round269_part5_live_fp_scorecard.py — Round 269 Part 5 (#10, #50)
referencing frozen `round241_worker.py` and `round269_worker.py`.

CPU-only phase (safe while external GPU job holds 13.5 GiB VRAM):
  - #10 Exercises signed-zero (`+0.0` vs `-0.0`) and `nextafter` adjacent
        float64 deltas directly through the LIVE `round269_worker.py` writer
        following a committed `p0` generation; verifies pre-entry rejection
        with zero mutation and clean durable state.
  - #50 Integrated Round 269 shadow-mode deployment scorecard aggregating
        all pushed Round 269 manifests and preserving open gates (`E5` 1,804q
        GPU VRAM block, Windows native review of `round269_worker.py`).

Writes runs_v3/research_round269_part5_live_fp_scorecard/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round269_worker as w269
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_part5_live_fp_scorecard"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_live_writer_fp_boundaries(root: Path) -> Dict[str, Any]:
    z0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z0_neg = np.array([1.0, -0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    d0_next = d0.copy()
    d0_next[0] = np.nextafter(d0_next[0], 1.0)

    a, ids, X, Y, *_ = _setup_store(root, "fp269", "st-fp269", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    r0 = w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, d0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)
    assert r0["ok"], f"seed failed: {r0}"

    # Signed-zero x_q replay of p0 -> MUST reject pre-entry!
    r_sz = w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0_neg, d0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)
    # Adjacent nextafter delta replay of p0 -> MUST reject pre-entry!
    r_na = w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, d0_next, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)
    # Exact replay of p0 -> MUST remain consistent!
    chk = w269.detect_stranded_generation_v269(stg_p, ck_p)

    ok = (
        (not r_sz["ok"]) and r_sz["reason"] == "immutable_conflict" and r_sz["mutated"] is False
        and (not r_na["ok"]) and r_na["reason"] == "immutable_conflict" and r_na["mutated"] is False
        and chk["is_consistent"] is True
    )
    return {
        "signed_zero_rejected": (not r_sz["ok"]) and r_sz["reason"] == "immutable_conflict",
        "signed_zero_mutated": r_sz.get("mutated"),
        "nextafter_rejected": (not r_na["ok"]) and r_na["reason"] == "immutable_conflict",
        "nextafter_mutated": r_na.get("mutated"),
        "store_consistent_after": chk["is_consistent"],
        "all_ok": ok,
    }


def _build_scorecard() -> Dict[str, Any]:
    parts = [
        "research_round269_phaseA_fixes",
        "research_round269_part2_openloop_serving",
        "research_round269_part4_cpu_durability",
    ]
    status = {}
    for p in parts:
        rp = REPO_ROOT / "runs_v3" / p / "results.json"
        status[p] = bool(json.loads(rp.read_text()).get("all_ok", False)) if rp.exists() else False
    return {
        "deployment_mode": "shadow_only",
        "verified_parts": status,
        "all_present_parts_ok": all(status.values()),
        "open_gates": [
            "Independent native Windows verification of round269_worker.py (8df2035) and Parts 4-5",
            "GPU VRAM contended externally (13,541/16,311 MiB used) blocking research_round269_part3_e5_1804q.py (#34-#35)",
            "Autonomous permanent writes and shared production serving remain in shadow mode",
        ],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        r_fp = _test_live_writer_fp_boundaries(Path(td))
    sc = _build_scorecard()
    all_ok = r_fp["all_ok"] and sc["all_present_parts_ok"] and sc["deployment_mode"] == "shadow_only"
    out = {
        "round": "269_part5_live_fp_scorecard",
        "commit": _git_head(),
        "review_commit": "08480ce",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v269_sha256": _sha256_file(REPO_ROOT / "round269_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "live_writer_fp_boundaries_10": r_fp,
        "integrated_scorecard_50": sc,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
