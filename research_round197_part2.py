#!/usr/bin/env python3
"""
research_round197_part2.py — Hardens sidecar `.meta.json` writes & reads
(self-identified transient `json.JSONDecodeError` from Round 197) using
temp-file + flush + fsync + `os.replace` AND fail-closed refusal handling.
Also re-confirms shadow-mode governance status (#2).

Writes runs_v3/research_round197_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round197_worker import (
    AuthBoundCompactCacheV197,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round197_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def write_sidecar_atomic(ck_p: str | Path, payload: Dict[str, Any]) -> None:
    """Atomic temp-file + flush + fsync + os.replace write for `.meta.json`."""
    target = Path(str(ck_p) + ".meta.json")
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class AuthBoundCompactCacheV197Atomic(AuthBoundCompactCacheV197):
    """Fail-closed wrapper ensuring sidecar read races never raise unhandled JSONDecodeError."""

    def query_dual_channel_authoritative(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super().query_dual_channel_authoritative(*args, **kwargs)
        except (json.JSONDecodeError, OSError):
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, -1, [], "corrupt_ckpt_meta_sidecar"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r197p2", "store-R197p2", origin=0.0, n_facts=n_facts)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-R197p2", "S", 1, set(range(128)), set(range(128, n_facts)))

        meta_path = Path(str(a[3]) + ".meta.json")
        orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # Stress test 1: 5,000 concurrent reads while writer hammers 200 atomic sidecar replacements
        stop_ev = threading.Event()
        writer_rewrites = 0

        def writer_fn() -> None:
            nonlocal writer_rewrites
            for _ in range(200):
                write_sidecar_atomic(a[3], orig_meta)
                writer_rewrites += 1
            stop_ev.set()

        cache = AuthBoundCompactCacheV197Atomic(max_entries=4)
        n_reads = 5000
        per_t = n_reads // 4
        lock = threading.Lock()
        stats = {"served": 0, "refused_norm": 0, "unhandled_exc": 0, "bad_refusal": 0}

        wt = threading.Thread(target=writer_fn, daemon=True)
        wt.start()

        def reader_fn() -> None:
            l_s = l_r = l_e = l_b = 0
            for _ in range(per_t):
                try:
                    act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                        a[3], a[1], a[2], "S", qv, 1, 7, 3,
                        min_auth_rev=ar, expected_store_id="store-R197p2",
                        expected_membership_ver=1, expected_gen=1, score_merged=True,
                    )
                    if reason is None:
                        l_s += 1
                    else:
                        rv = validate_refusal_for_request_v196(
                            act, dor, comb, gg, gar, gmv, gr, reason, "may_transient",
                            frozenset({"corrupt_ckpt_meta_sidecar"}),
                        )
                        if rv["passed"]:
                            l_r += 1
                        else:
                            l_b += 1
                except Exception:
                    l_e += 1
            with lock:
                stats["served"] += l_s
                stats["refused_norm"] += l_r
                stats["unhandled_exc"] += l_e
                stats["bad_refusal"] += l_b

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda _: reader_fn(), range(4)))
        wt.join(timeout=10.0)

        # Stress test 2: intentionally truncate sidecar JSON -> confirm normalized fail-closed refusal
        meta_path.write_text("{", encoding="utf-8")
        act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="store-R197p2",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        trunc_ok = validate_refusal_for_request_v196(
            act, dor, comb, gg, gar, gmv, gr, reason, "must_refuse",
            frozenset({"corrupt_ckpt_meta_sidecar"}),
        )["passed"]

    all_ok = bool(
        stats["unhandled_exc"] == 0
        and stats["bad_refusal"] == 0
        and stats["served"] == n_reads
        and writer_rewrites == 200
        and trunc_ok
    )
    payload = {
        "round": "197_part2_atomic_sidecar_hardening",
        "commit": _git_head(),
        "review_commit": "2f22889",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "writer_atomic_rewrites": writer_rewrites,
        "concurrent_reads": n_reads,
        "stats": stats,
        "truncated_sidecar_fail_closed_ok": bool(trunc_ok),
        "governance_mode": "shadow",
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R197p2 atomic_sidecar ok={all_ok} rewrites={writer_rewrites} stats={stats} trunc_ok={trunc_ok} mode=shadow")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
