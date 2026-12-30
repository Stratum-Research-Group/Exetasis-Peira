#!/usr/bin/env python3
"""
research_round227_part4_lifecycle.py — Round 227 Part 4 (#10, #11)
against frozen `round227_worker.py` (`556e99b15177...`):
  - #10 Three independent 64,000-request dual-store lifecycle runs
        (192,000 total requests) with concurrent publications, membership
        migrations, revocations, and reinstatements; every request validated
        against `validate_response_oracle_v227`.
  - #11 Storage exhaustion (`ENOSPC`) + backup/restore with post-restore
        revocation & authorization verification.

Writes runs_v3/research_round227_part4_lifecycle/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round227_worker import (
    AuthBoundCompactCacheV227,
    publish_membership_snapshot_v179,
    unified_staged_worker_v227,
    update_eligibility_atomic_v166,
    validate_response_oracle_v227,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round227_part4_lifecycle"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_64k(run_id: int) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    n_req = 64_000
    served = 0
    disclosures = 0
    errors = 0
    with tempfile.TemporaryDirectory() as td:
        aA, idsA, XA, YA, *_ = _setup_store(Path(td), f"r{run_id}A", f"st-{run_id}-A", origin=0.0, n_facts=16)
        aB, idsB, XB, YB, *_ = _setup_store(Path(td), f"r{run_id}B", f"st-{run_id}-B", origin=0.0, n_facts=16)
        st_map = {}
        for lbl, a, sid, ids, X, Y in (("A", aA, f"st-{run_id}-A", idsA, XA, YA), ("B", aB, f"st-{run_id}-B", idsB, XB, YB)):
            r0 = unified_staged_worker_v227(*a, "S", f"p0_{lbl}", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
            assert r0["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(8)), set(range(8, 16)))
            st_map[lbl] = {"a": a, "sid": sid, "ids": ids, "X": X, "Y": Y, "gen": 1, "sha": r0["ckpt_sha256"], "mv": 1, "arev": 1, "frev": 1, "rev": False}

        for i in range(1, n_req + 1):
            lbl = "A" if (i & 1) == 0 else "B"
            st = st_map[lbl]
            a = st["a"]
            if i % 8000 == 0:
                ng = st["gen"] + 1; nr = st["frev"] + 1
                rw = unified_staged_worker_v227(*a, "S", f"pw_{lbl}_{ng}", 2, nr, st["frev"], z0, 0.01 * z0, st["X"], st["Y"], st["ids"], ckpt_version=ng)
                assert rw["ok"]
                st["gen"], st["sha"], st["frev"] = ng, rw["ckpt_sha256"], nr
            elif i % 6000 == 0:
                st["mv"] += 1
                cut = 6 if (st["mv"] % 2 == 0) else 8
                publish_membership_snapshot_v179(a[1], st["sid"], "S", st["mv"], set(range(cut)), set(range(cut, 16)))
            elif i % 4000 == 0:
                st["arev"] += 1; st["rev"] = not st["rev"]
                update_eligibility_atomic_v166(a[1], "S", 2, st["arev"], "revoked" if st["rev"] else "eligible", f"lc_{i}")

            resp = cache.query_single_lock_snapshot_v227(
                a[3], a[1], qv, "S", 7, 3, st["sid"], st["gen"], st["mv"], expected_ckpt_sha256=st["sha"]
            )
            if st["rev"] and (2 in resp.get("comb", [])):
                disclosures += 1
            orc = validate_response_oracle_v227(
                resp, st["sid"], st["gen"], st["mv"],
                revoked_ids=[2] if st["rev"] else [],
                expected_ckpt_sha256=st["sha"],
            )
            if orc["ok"]:
                served += 1
            else:
                errors += 1

    ok = (served == n_req) and (disclosures == 0) and (errors == 0)
    return {"run_id": run_id, "requests": n_req, "served": served, "disclosures": disclosures, "errors": errors, "ok": ok}


def _item11_enospc_backup() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        a, ids, X, Y, *_ = _setup_store(tdp, "bk", "st-bk", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-bk", "S", 1, set(range(8)), set(range(8, 16)))

        # Backup store files
        bk_dir = tdp / "backup"; bk_dir.mkdir()
        for p in a:
            shutil.copy2(str(p), str(bk_dir / Path(p).name))
        shutil.copy2(str(a[3]) + ".meta.json", str(bk_dir / (Path(a[3]).name + ".meta.json")))

        # ENOSPC fault injection on gen 2 write (hook w225._ORIG_OS_REPLACE directly)
        import round225_worker as w225
        orig_rep = w225._ORIG_OS_REPLACE
        ck_abs = os.path.abspath(str(a[3]))
        def _enospc(src, dst):
            if os.path.abspath(os.fspath(dst)) == ck_abs:
                raise OSError(errno.ENOSPC, "No space left on device")
            orig_rep(src, dst)
        caught = False
        w225._ORIG_OS_REPLACE = _enospc  # type: ignore[assignment]
        try:
            unified_staged_worker_v227(*a, "S", "p1", 2, 2, 1, z0, 0.1 * z0, X, Y, ids, ckpt_version=2)
        except OSError as exc:
            caught = (exc.errno == errno.ENOSPC)
        finally:
            w225._ORIG_OS_REPLACE = orig_rep  # type: ignore[assignment]

        # Restore into fresh destination & verify post-restore revocation does NOT resurrect doc 2
        rst_dir = tdp / "restored"; rst_dir.mkdir()
        for f in bk_dir.iterdir():
            shutil.copy2(str(f), str(rst_dir / f.name))
        ra = tuple(str(rst_dir / Path(p).name) for p in a)
        update_eligibility_atomic_v166(ra[1], "S", 2, 2, "revoked", "post_restore_rev")
        q_rev = cache.query_single_lock_snapshot_v227(ra[3], ra[1], qv, "S", 7, 3, "st-bk", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"])
        rev_ok = validate_response_oracle_v227(q_rev, "st-bk", 1, 1, revoked_ids=[2], expected_ckpt_sha256=r0["ckpt_sha256"])["ok"] and (2 not in q_rev["comb"])
        return {"ok": caught and rev_ok, "caught_enospc": caught, "post_restore_revoked_ok": rev_ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [_run_64k(r) for r in (1, 2, 3)]
    r10_ok = all(r["ok"] for r in runs)
    r11 = _item11_enospc_backup()
    all_ok = r10_ok and r11["ok"]
    payload: Dict[str, Any] = {
        "round": "227_part4_lifecycle",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round227_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item10_3x64k_lifecycle": {"ok": r10_ok, "total_requests": 192_000, "runs": runs},
        "item11_enospc_backup": r11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R227p4 ok={all_ok} #10={r10_ok} (192k) #11={r11['ok']} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
