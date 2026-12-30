#!/usr/bin/env python3
"""
research_round229_part3_equiv_scale.py — Round 229 Part 3 (#6, #14)
against frozen `round229_worker.py` (`8d9f5a3812f5...`):
  - #6 Simultaneous independent store publications at scale: 2, 8, and 32
       concurrent stores + os.replace identity restored identically.
  - #14 Live-vs-offline 6-policy exact ordered-ID equivalence through
        `AuthBoundCompactCacheV229.query_single_lock_snapshot_v229` across
        populated, sparse, high-scoring dormant, and empty-dormant cases.

Writes runs_v3/research_round229_part3_equiv_scale/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
import round225_worker as w225
from round229_worker import (
    AuthBoundCompactCacheV229,
    publish_membership_snapshot_v179,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v229,
    update_eligibility_atomic_v166,
    validate_response_oracle_v229,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round229_part3_equiv_scale"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ref_protected(sc: np.ndarray, act: List[int], dor: List[int], p: int, k: int = 10) -> List[int]:
    a_s = sorted(act, key=lambda g: (-float(sc[g]), int(g)))
    a_p = a_s[: min(len(a_s), max(0, p), k)]
    a_p_set = set(a_p)
    rem = sorted((set(act) | set(dor)) - a_p_set, key=lambda g: (-float(sc[g]), int(g)))
    out = a_p + rem[: max(0, k - len(a_p))]
    out.sort(key=lambda g: (-float(sc[g]), int(g)))
    return out


def _item6_multi_store_concurrent() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    scales = {}
    all_ok = True
    for n_stores in (2, 8, 32):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stores = []
            for i in range(n_stores):
                a, ids, X, Y, *_ = _setup_store(tdp, f"s{i}", f"store-{i}", origin=0.0, n_facts=16)
                assert unified_staged_worker_v229(*a, f"S{i}", f"init_{i}", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
                stores.append((i, a, ids, X, Y))
            bar = threading.Barrier(n_stores)
            errs: List[str] = []
            t0 = time.perf_counter()
            def _worker(idx, a, ids, X, Y):
                try:
                    bar.wait(timeout=5.0)
                    r = unified_staged_worker_v229(*a, f"S{idx}", f"w2_{idx}", 2, 2, 1, z0, 0.1 * z0, X, Y, ids, ckpt_version=2, lock_timeout_s=5.0)
                    if not r.get("ok"):
                        errs.append(f"s{idx}:{r.get('reason')}")
                except Exception as exc:
                    errs.append(f"s{idx}:{exc}")
            ts = [threading.Thread(target=_worker, args=s) for s in stores]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=15.0)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            restored = (os.replace is w225._ORIG_OS_REPLACE)
            ok = (len(errs) == 0) and restored
            scales[f"n_{n_stores}"] = {"ok": ok, "elapsed_ms": elapsed_ms, "errors": len(errs), "os_replace_restored": restored}
            all_ok = all_ok and ok
    return {"ok": all_ok, "scales": scales}


def _item14_live_vs_offline() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV229()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "eq", "st-eq", origin=0.0, n_facts=24)
        # Put high-scoring doc in DORMANT (fid=15)!
        r0 = unified_staged_worker_v229(*a, "S", "p0", 15, 1, 0, z0, 0.90 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        with np.load(str(a[3])) as npz:
            sc = np.asarray(npz["Y"], dtype=np.float64) @ qv.astype(np.float64)

        configs = [
            ("populated", list(range(12)), list(range(12, 24))),
            ("empty_dormant", list(range(12)), []),
            ("sparse", [0, 1, 2], [14, 15]),
        ]
        policies = [
            ("active_only_p10", "protected", 10),
            ("fixed_7_3", "fixed_quota", 7),
            ("protected_p7", "protected", 7),
            ("protected_p8", "protected", 8),
            ("protected_p9", "protected", 9),
            ("unrestricted_p0", "protected", 0),
        ]
        checks = 0
        mismatches = 0
        mv = 0
        for cname, act, dor in configs:
            mv += 1
            publish_membership_snapshot_v179(a[1], "st-eq", "S", mv, set(act), set(dor))
            for pname, pol, pval in policies:
                checks += 1
                rl = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-eq", 1, mv, policy=pol, p_protect=pval)
                if pol == "fixed_quota":
                    ta = sorted(act, key=lambda g: (-float(sc[g]), int(g)))[:7]
                    td_l = sorted(dor, key=lambda g: (-float(sc[g]), int(g)))[:3]
                    ref = select_fixed_quota_tiesafe_v228(sc, ta, td_l, 7, 3)
                else:
                    ref = _ref_protected(sc, act, dor, pval, 10)
                orc = validate_response_oracle_v229(
                    rl, "st-eq", 1, mv,
                    expected_auth_rev=rl["auth_rev"],
                    expected_ckpt_sha256=r0["ckpt_sha256"],
                    expected_comb=ref,
                    expected_revs=rl["revs"],
                )
                if (rl["comb"] != ref) or (not orc["ok"]):
                    mismatches += 1
        return {"ok": mismatches == 0, "total_checks": checks, "mismatches": mismatches}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = _item6_multi_store_concurrent()
    r14 = _item14_live_vs_offline()
    all_ok = r6["ok"] and r14["ok"]
    payload: Dict[str, Any] = {
        "round": "229_part3_equiv_scale",
        "commit": _git_head(),
        "review_commit": "cf36a5a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round229_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_multi_store_concurrent": r6,
        "item14_live_vs_offline": r14,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R229p3 ok={all_ok} #6={r6['ok']} #14_mm={r14['mismatches']}/{r14['total_checks']} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
