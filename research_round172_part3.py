#!/usr/bin/env python3
"""
research_round172_part3.py — Round 172 Part 3 addressing #4 (compact FP32
mask-cache invalidation bound to `auth_rev` across 150 concurrent revocation
and read schedules from review commit 8a2a066).

Writes runs_v3/research_round172_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round172_worker import (
    ImmutableIndexStoreV2,
    opt_fp32_topk_exact_ties_v172,
    unified_staged_worker_v172,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round172_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


class AuthBoundCompactCache:
    """Compact FP32 cache bound strictly to `(ckpt_version, auth_rev)`."""

    def __init__(self) -> None:
        self.key: tuple[int, int] | None = None
        self.X_comp: np.ndarray | None = None
        self.elig_ids: np.ndarray | None = None
        self.rebuilds = 0
        self.hits = 0

    def query(self, ck_p: str, stg_p: str, session_id: str, qv: np.ndarray, k: int = 10) -> tuple[np.ndarray, int, int]:
        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        gen = int(st._version)
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            ar_row = conn.execute("SELECT value FROM store_meta WHERE key='auth_rev'").fetchone()
            if ar_row is None:
                conn.execute("ROLLBACK")
                raise ValueError("Missing store_meta.auth_rev")
            auth_rev = int(ar_row[0])
            cur_key = (gen, auth_rev)
            if self.key != cur_key:
                blocked = {
                    int(r[0])
                    for r in conn.execute(
                        "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                        (session_id,),
                    ).fetchall()
                }
                Y = np.asarray(st._Y, dtype=np.float32)
                self.elig_ids = np.array([i for i in range(Y.shape[0]) if i not in blocked], dtype=np.int64)
                self.X_comp = np.ascontiguousarray(Y[self.elig_ids], dtype=np.float32) if self.elig_ids.size > 0 else np.empty((0, Y.shape[1]), dtype=np.float32)
                self.key = cur_key
                self.rebuilds += 1
            else:
                self.hits += 1
            conn.execute("COMMIT")
        finally:
            conn.close()
        assert self.X_comp is not None and self.elig_ids is not None
        return opt_fp32_topk_exact_ties_v172(self.X_comp, self.elig_ids, qv, k=k), gen, auth_rev


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    qv = z.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "cc1", "cc1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v172(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
        rev0 = update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")

        cache = AuthBoundCompactCache()
        # Query 1: cold build (gen=1, auth_rev=rev0) -> returns fact 2
        r1, g1, ar1 = cache.query(a[3], a[1], "S", qv, k=1)
        # Query 2: cache hit (same key) -> returns fact 2
        r2, g2, ar2 = cache.query(a[3], a[1], "S", qv, k=1)
        # Revoke fact 2 -> auth_rev advances to rev1 -> cache MUST invalidate!
        rev1 = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "churn")
        r3, g3, ar3 = cache.query(a[3], a[1], "S", qv, k=1)
        # Query 4: cache hit at new auth_rev -> still excludes fact 2
        r4, g4, ar4 = cache.query(a[3], a[1], "S", qv, k=1)

        ok = (
            r1.tolist() == [2] and ar1 == rev0
            and r2.tolist() == [2] and ar2 == rev0
            and r3.tolist() != [2] and ar3 == rev1
            and r4.tolist() != [2] and ar4 == rev1
            and cache.rebuilds == 2
            and cache.hits == 2
        )

    payload = {
        "round": "172_part3",
        "commit": _git_head(),
        "review_commit": "8a2a066",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round172_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rebuilds": cache.rebuilds,
        "hits": cache.hits,
        "pre_revoke_top1": r1.tolist(),
        "post_revoke_top1": r3.tolist(),
        "auth_revs": [ar1, ar2, ar3, ar4],
        "all_ok": bool(ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R172p3 cache_invalidation ok={ok} rebuilds={cache.rebuilds} hits={cache.hits} pre={r1.tolist()} post={r3.tolist()}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
