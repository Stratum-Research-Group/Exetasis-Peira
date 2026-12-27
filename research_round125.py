#!/usr/bin/env python3
"""
research_round125.py — Round 125 addressing review commit 72c648f:
  - #1 Critical: Exact rank-change retry reproducer through _worker_v124 in
        fresh OS subprocesses: (16, 2e-10) -> defer/defer (version=0, no
        saved empty queue); controls (1, 2e-10) and (16, 1e-8) -> reject/reject.
  - #2 Critical: Empty/corrupted saved pending queue guard returns defer,
        never silent accept.
  - #3 Critical: Re-verify all 6 Round 124 unified fault-matrix scenarios pass.
  - #4 Critical: Near-cutoff singular-value ratio sweep (eps in
        {5e-11, 1e-10, 2e-10, 5e-10, 1e-8}) confirming 0 false acceptances.

Writes runs_v3/research_round125/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    verify_probe_only_interval_bound,
)
from research_round124 import (
    _get_iv_state,
    _init_ckpt,
    run_1_2_3_fault_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round125"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_rank_change_worker() -> Dict[str, Any]:
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)
    out: Dict[str, Any] = {}
    for count, eps in ((16, 2e-10), (1, 2e-10), (16, 1e-8)):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            ids = np.repeat(np.arange(3), [count, 1, 1])
            X = np.array([[1.0, 0.0], [0.0, eps], [0.0, 0.0]], dtype=np.float64)[ids]
            Y = np.zeros((len(ids), 4), dtype=np.float64)
            q = [1.0, 0.0, 0.0, 0.0]
            args = (led, dec, pub, ckpt, mem, "A", "d:v1", 0, 1, q, X.tolist(), Y.tolist(), ids.tolist(), [1.0, 0.0])
            decs = []
            for _ in range(2):
                code = f"import json, research_round124 as r; print(json.dumps(r._worker_v124(*{args!r})))"
                p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
                assert p.returncode == 0, p.stderr
                decs.append(json.loads(p.stdout.strip())["decision"])
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            iv = _get_iv_state(DecisionStore(dec, session_id="A"), "d:v1")
            expected = ["defer", "defer"] if (count == 16 and eps == 2e-10) else ["reject", "reject"]
            ok = (decs == expected and st._version == 0 and abs(float(st._Y[0, 0])) == 0.0 and iv is None)
            out[f"c{count}_eps{eps:.0e}"] = {"decisions": decs, "version": int(st._version), "value": float(st._Y[0, 0]), "iv_cleared": bool(iv is None), "ok": bool(ok)}
            print(f"  #1 c={count:2d} eps={eps:.0e} | decs={decs} ver={st._version} iv_cleared={iv is None} ok={ok}", flush=True)
    return out


def run_2_empty_queue_guard() -> Dict[str, Any]:
    ids = np.repeat(np.arange(3), [16, 1, 1])
    X = np.array([[1.0, 0.0], [0.0, 2e-10], [0.0, 0.0]], dtype=np.float64)[ids]
    Y = np.zeros((len(ids), 4), dtype=np.float64)
    bad = {"cache": {}, "pending": [], "worst_rho": 0.0, "worst_bound": None}
    dec, _, _, _, st = verify_probe_only_interval_bound(
        np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
        X, Y, ids, alpha=0.025, two_sided_bound=True, state=bad, return_state=True,
    )
    ok = (dec == "defer" and st is None)
    print(f"  #2 empty_queue_guard | dec={dec} st={st} ok={ok}", flush=True)
    return {"decision": dec, "state_is_none": bool(st is None), "ok": bool(ok)}


def run_4_near_cutoff_sweep() -> Dict[str, Any]:
    ids = np.repeat(np.arange(3), [16, 1, 1])
    Y = np.zeros((len(ids), 4), dtype=np.float64)
    out: Dict[str, Any] = {}
    false_acc = 0
    for eps in (5e-11, 1e-10, 2e-10, 5e-10, 1e-8):
        X = np.array([[1.0, 0.0], [0.0, eps], [0.0, 0.0]], dtype=np.float64)[ids]
        dec, _, ev, _, st = verify_probe_only_interval_bound(
            np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Y, ids, alpha=0.025, two_sided_bound=True, return_state=True,
        )
        false_acc += int(dec == "accept")
        out[f"eps={eps:.0e}"] = {"decision": dec, "evals": int(ev), "has_state": bool(st is not None)}
    print(f"  #4 near_cutoff_sweep | false_accepts={false_acc}/5", flush=True)
    return {"false_accepts": false_acc, "cases": out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round125_review_72c648f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_rank_change_worker": run_1_rank_change_worker(),
        "item_2_empty_queue_guard": run_2_empty_queue_guard(),
        "item_3_fault_matrix_reverify": run_1_2_3_fault_matrix(),
        "item_4_near_cutoff_sweep": run_4_near_cutoff_sweep(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
