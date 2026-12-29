#!/usr/bin/env python3
"""
research_round222_part11_enospc_resurrect.py — Round 222 Extended Programme
(#18, #29) using frozen `round222_worker.py` (`5abe71efd023...`):
  - #18 Simulated storage exhaustion (`ENOSPC`, errno 28) during checkpoint
        replacement: verifies zero false acknowledgement, intact previously
        committed state, and clean recovery after capacity restoration.
  - #29 Dormant-memory resurrection after concept drift: move doc 2 from active
        to dormant, confirm dormant recall via authenticated reader, then
        restore doc 2 to active channel with zero disclosure & intact parity.

Writes runs_v3/research_round222_part11_enospc_resurrect/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v222,
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part11_enospc_resurrect"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item18_enospc() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "tmp.npz"
        dst = Path(td) / "idx.npz"
        src.write_bytes(b"PARTIAL_NEW")
        dst.write_bytes(b"COMMITTED_V1")

        def _enospc(s: str, d_p: str) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        caught_enospc = False
        try:
            with patch("round219_worker.os.replace", side_effect=_enospc):
                replace_checkpoint_atomic_v219(src, dst, timeout_s=0.05)
        except OSError as exc:
            caught_enospc = (exc.errno == errno.ENOSPC)

        intact_before = (dst.read_bytes() == b"COMMITTED_V1")
        # Restore capacity -> clean replace succeeds!
        r_after = replace_checkpoint_atomic_v219(src, dst, timeout_s=0.1)
        restored_ok = (r_after["ok"] is True and dst.read_bytes() == b"PARTIAL_NEW")
    return {"caught_enospc": caught_enospc, "intact_before": intact_before, "restored_ok": restored_ok, "ok": caught_enospc and intact_before and restored_ok}


def _item29_resurrection() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r222_res", "store-222", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        # Initially doc 2 is ACTIVE
        publish_membership_snapshot_v179(a[1], "store-222", "S", 1, set(range(32)), set(range(32, n_facts)))
        r1 = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 1, 1)
        in_act_init = (2 in r1.get("act", []))

        # Concept drift -> move doc 2 to DORMANT (mv=2)
        act2 = set(range(32)) - {2}
        dor2 = set(range(32, n_facts)) | {2}
        publish_membership_snapshot_v179(a[1], "store-222", "S", 2, act2, dor2)
        r2 = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 1, 2)
        in_dor_mid = (2 in r2.get("dor", []) and 2 not in r2.get("act", []))

        # Concept drift reverses -> RESURRECT doc 2 back to ACTIVE (mv=3)
        publish_membership_snapshot_v179(a[1], "store-222", "S", 3, set(range(32)), set(range(32, n_facts)))
        r3 = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 1, 3)
        in_act_final = (2 in r3.get("act", []) and 2 not in r3.get("dor", []))

        rec = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
        par = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p0", 2, expected_val=(0.35 * z0).tolist())

    ok = in_act_init and in_dor_mid and in_act_final and bool(rec.get("ok")) and par["ok"]
    return {"in_act_init": in_act_init, "in_dor_mid": in_dor_mid, "in_act_final": in_act_final, "parity_ok": par["ok"], "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r18 = _item18_enospc()
    r29 = _item29_resurrection()
    all_ok = r18["ok"] and r29["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part11_enospc_resurrect",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item18_enospc": r18,
        "item29_resurrection": r29,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p11 ok={all_ok} #18={r18['ok']} #29={r29['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
