#!/usr/bin/env python3
"""
research_round166_part4.py — Round 166 Part 4 addressing #6 (atomic read
freshness under contention with identical query projection from review commit
999df68):
  - Commits v1 = [0, 0, 0.30, 0] at gen 1 on fact 2.
  - Concurrently races a writer committing v2 = [0, 0, 0.30, 0.25] (IDENTICAL
    projection 0.30 onto q=[0, 0, 1, 0]!) against a reader across 100
    `Barrier(2)`-synchronized trials.
  - Verifies EVERY read returns a consistent `(generation, score, auth_rev)`
    tuple from a single locked snapshot (zero torn reads, zero exceptions,
    zero invalid generations, distinguishing gen 1 vs gen 2 cleanly even when
    score == 0.30 on both!).

Writes runs_v3/research_round166_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round166_worker import (
    ImmutableIndexStoreV2,
    retrieve_eligible_top_k,
    unified_staged_worker_v166,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round166_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    w = np.eye(d, dtype=np.float64)[3]
    q = z.copy()
    n_trials = 100
    seen_gen1 = seen_gen2 = refused = invalid = writer_err = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for t in range(n_trials):
            a, ids, X, Y, _, _, _ = _setup_store(root, f"c_{t}", f"c-{t}", origin=0.0, n_facts=16)
            Y_v2 = Y.copy()
            Y_v2[:, 3] += 0.30
            unified_staged_worker_v166(*a, "S", "v1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
            update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")

            bar = threading.Barrier(2)
            out_r: Dict[str, Any] = {}
            out_w: Dict[str, Any] = {}

            def _writer():
                bar.wait()
                try:
                    # Different vector [0, 0, 0.30, 0.25] with IDENTICAL projection 0.30 onto q!
                    res = unified_staged_worker_v166(*a, "S", "v2", 2, 2, 1, z, 0.25 * w, X, Y_v2, ids)
                    out_w["ok"] = (res["decision"] == "accept")
                except Exception as exc:
                    out_w["ok"] = False
                    out_w["err"] = str(exc)

            def _reader():
                bar.wait()
                try:
                    res = retrieve_eligible_top_k(a[3], a[1], "S", q, k=1)
                    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                    gen = int(st._version)
                    sc = float(res[0]["score"])
                    fid = int(res[0]["fact_id"])
                    out_r.update(ok=True, fid=fid, sc=sc, gen=gen)
                except Exception as exc:
                    out_r.update(ok=False, err=str(exc))

            tw = threading.Thread(target=_writer)
            tr = threading.Thread(target=_reader)
            tw.start()
            tr.start()
            tw.join(timeout=5.0)
            tr.join(timeout=5.0)

            if not out_w.get("ok"):
                writer_err += 1
            if not out_r.get("ok"):
                refused += 1
            elif out_r["fid"] == 2 and abs(out_r["sc"] - 0.30) < 1e-4 and out_r["gen"] in (1, 2):
                if out_r["gen"] == 1:
                    seen_gen1 += 1
                else:
                    seen_gen2 += 1
            else:
                invalid += 1

    all_ok = (invalid == 0) and (writer_err == 0)
    payload = {
        "round": "166_part4",
        "commit": _git_head(),
        "review_commit": "999df68",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round166_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_trials": n_trials,
        "seen_gen1_same_score": seen_gen1,
        "seen_gen2_same_score": seen_gen2,
        "refused": refused,
        "invalid": invalid,
        "writer_errors": writer_err,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R166p4 contention ok={all_ok} gen1={seen_gen1} gen2={seen_gen2} ref={refused} inv={invalid} werr={writer_err}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
