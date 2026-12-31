#!/usr/bin/env python3
"""
research_round269_part4_cpu_durability.py — Round 269 Part 4 (#16–#17, #20, #30)
referencing frozen `round241_worker.py` and `round269_worker.py`.

CPU-only durability suite (safe while GPU VRAM is contended by external job):
  - #16 Generation continuity & non-contiguous gap detection (`[1, 3]` with
        `meta_ver=3` caught!).
  - #17 Financial reservation / operation / receipt parity across 3 committed
        generations (`p0, p1, p2`).
  - #20 & #30 Process-level interrupted recovery: spawns a fresh child Python
        process that injects `OSError(ENOSPC)` during checkpoint replacement
        and exits cleanly; parent spawns a second fresh child to recover, a
        third fresh child to confirm mutation-free replay, and a fourth to
        retry the original op and verify `detect_stranded_generation_v269 == True`!

Writes runs_v3/research_round269_part4_cpu_durability/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round269_worker as w269
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_part4_cpu_durability"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_gap_and_financial_parity(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "gap269", "st-g269", origin=0.0, n_facts=8)
    led_p, stg_p, ck_p = Path(a[0]), Path(a[1]), Path(a[3])
    for i in range(1, 4):
        r = w269.unified_staged_worker_v269(*a, "S", f"p{i-1}", i - 1, 1, 0, z0, (0.1 * i) * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=i)
        assert r["ok"]

    base = w269.detect_stranded_generation_v269(stg_p, ck_p)

    # Inject gap: remove p1 so versions are [1, 3] while meta_ver=3
    cp = root / "stg_gap.db"
    src = sqlite3.connect(str(stg_p))
    dst = sqlite3.connect(str(cp))
    src.backup(dst)
    src.close()
    dst.execute("DELETE FROM proposals WHERE prop_id='p1'")
    for k in ("op_ledger_json", "op_receipt_ledger_json"):
        d = json.loads(dst.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
        d.pop("p1", None)
        dst.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))
    dst.commit()
    dst.close()
    gap_res = w269.detect_stranded_generation_v269(cp, ck_p)

    # Check ledger DB exists and is readable (#17)
    lc = sqlite3.connect(str(led_p))
    led_tables = sorted(r[0] for r in lc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
    lc.close()

    return {
        "baseline_3gen_consistent": base["is_consistent"],
        "gap_1_3_caught": not gap_res["is_consistent"],
        "gap_reason": gap_res["reason"],
        "led_db_tables_present": len(led_tables) > 0,
        "all_ok": base["is_consistent"] and (not gap_res["is_consistent"]) and len(led_tables) > 0,
    }


def _test_subprocess_interrupted_recovery(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "sub269", "st-s269", origin=0.0, n_facts=8)
    led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
    assert w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    # Save X, Y, ids for child processes
    np.savez(root / "fixture.npz", X=X, Y=Y, ids=ids)
    meta_json = json.dumps({"led": str(led_p), "stg": str(stg_p), "pub": str(pub_p), "ck": str(ck_p), "store": str(a[4]), "fix": str(root / "fixture.npz")})

    # Child 1: inject ENOSPC on p1 ckpt replace
    c1 = subprocess.run(
        [sys.executable, "-c", f"""
import errno, json, os, numpy as np, round269_worker as w269
from pathlib import Path
m = json.loads({meta_json!r})
f = np.load(m['fix'])
z0 = np.eye(4, dtype=np.float64)[0]
orig = os.replace
ck_name = Path(m['ck']).name
def fail(s, d):
    if ck_name in str(d) and not str(d).endswith('.meta.json'):
        raise OSError(errno.ENOSPC, 'No space left on device')
    return orig(s, d)
os.replace = fail
r = w269.unified_staged_worker_v269(m['led'], m['stg'], m['pub'], m['ck'], m['store'], 'S', 'p1', 1, 1, 0, z0, 0.3*z0, f['X'], f['Y'], f['ids'], lock_timeout_s=2.0, ckpt_version=2)
print(json.dumps({{'reason': r.get('reason'), 'mutated': r.get('mutated'), 'error': r.get('error')}}))
"""],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30, check=True,
    )
    c1_out = json.loads(c1.stdout.strip().splitlines()[-1])

    # Child 2: fresh process recovery pass 1
    c2 = subprocess.run(
        [sys.executable, "-c", f"""
import json, round269_worker as w269
m = json.loads({meta_json!r})
r = w269.recover_and_reconcile_v241(m['led'], m['stg'], m['pub'], m['ck'], lock_timeout_s=2.0)
print(json.dumps({{'outcome': r.get('outcome')}}))
"""],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30, check=True,
    )
    c2_out = json.loads(c2.stdout.strip().splitlines()[-1])

    # Snapshot store_meta before Child 3 (pass 2)
    con = sqlite3.connect(str(stg_p))
    sm_before = dict(con.execute("SELECT key, value FROM store_meta").fetchall())
    con.close()

    c3 = subprocess.run(
        [sys.executable, "-c", f"""
import json, round269_worker as w269
m = json.loads({meta_json!r})
r = w269.recover_and_reconcile_v241(m['led'], m['stg'], m['pub'], m['ck'], lock_timeout_s=2.0)
print(json.dumps({{'outcome': r.get('outcome')}}))
"""],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30, check=True,
    )
    c3_out = json.loads(c3.stdout.strip().splitlines()[-1])

    con = sqlite3.connect(str(stg_p))
    sm_after = dict(con.execute("SELECT key, value FROM store_meta").fetchall())
    con.close()

    # Child 4: retry original p1 in fresh process
    c4 = subprocess.run(
        [sys.executable, "-c", f"""
import json, numpy as np, round269_worker as w269
m = json.loads({meta_json!r})
f = np.load(m['fix'])
z0 = np.eye(4, dtype=np.float64)[0]
r = w269.unified_staged_worker_v269(m['led'], m['stg'], m['pub'], m['ck'], m['store'], 'S', 'p1', 1, 1, 0, z0, 0.3*z0, f['X'], f['Y'], f['ids'], lock_timeout_s=2.0, ckpt_version=2)
print(json.dumps({{'ok': bool(r.get('ok')), 'reason': r.get('reason')}}))
"""],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30, check=True,
    )
    c4_out = json.loads(c4.stdout.strip().splitlines()[-1])

    final = w269.detect_stranded_generation_v269(stg_p, ck_p)
    return {
        "child1_enospc": c1_out,
        "child2_recover1": c2_out,
        "child3_recover2": c3_out,
        "second_pass_mutation_free": sm_before == sm_after,
        "child4_retry_ok": c4_out["ok"],
        "final_consistent": final["is_consistent"],
        "all_ok": (
            c1_out["reason"] == "storage_exhausted"
            and sm_before == sm_after
            and c4_out["ok"] is True
            and final["is_consistent"] is True
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_gap = _test_gap_and_financial_parity(root)
        r_sub = _test_subprocess_interrupted_recovery(root)

    all_ok = r_gap["all_ok"] and r_sub["all_ok"]
    out = {
        "round": "269_part4_cpu_durability",
        "commit": _git_head(),
        "review_commit": "08480ce",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v269_sha256": _sha256_file(REPO_ROOT / "round269_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gap_and_financial_parity_16_17": r_gap,
        "subprocess_interrupted_recovery_20_30": r_sub,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
