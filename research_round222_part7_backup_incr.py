#!/usr/bin/env python3
"""
research_round222_part7_backup_incr.py — Round 222 Extended Programme
(#19, #38) using frozen `round222_worker.py` (`5abe71efd023...`):
  - #19 Independent backup & restoration:
        1. Backup at gen 1, restore into empty destination -> verify 5-way parity & read OK.
        2. Restore followed by new write (gen 2) -> journal [1, 2], 5-way parity OK.
        3. Restore followed by winning-doc revocation -> revoked doc excluded.
  - #38 Incremental maintenance vs full index reconstruction crossover on real
        `57,638`-doc MiniLM matrix across changed fractions
        `{0.001%, 0.01%, 0.1%, 1%, 5%, 10%, 50%}`.

Writes runs_v3/research_round222_part7_backup_incr/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v222,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part7_backup_incr"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item19_backup_restore() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "src", "store-222", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-222", "S", 1, set(range(32)), set(range(32, n_facts)))

        # Backup all durable files into isolated backup dir
        bdir = root / "backup"
        bdir.mkdir()
        for p in a:
            shutil.copy2(p, bdir / Path(p).name)
        shutil.copy2(str(a[3]) + ".meta.json", bdir / (Path(a[3]).name + ".meta.json"))

        # Restore into brand-new empty destination
        rdir = root / "restored"
        rdir.mkdir()
        for item in bdir.iterdir():
            shutil.copy2(item, rdir / item.name)
        ra = tuple(str(rdir / Path(p).name) for p in a)

        rec = recover_and_reconcile_v222(ra[1], ra[3], journal_p=ra[2], mem_p=ra[4])
        par1 = verify_all_durable_parity_v220(ra[1], ra[2], ra[3], ra[4], "S", "p0", 2, expected_val=(0.35 * z0).tolist())
        r_read1 = cache.query_atomic_coherent_snapshot_v222(ra[3], ra[1], qv, "S", 7, 3, "store-222", 1, 1)
        s1_ok = bool(rec.get("ok") and par1["ok"] and validate_response_oracle_v218(r_read1, "store-222", 1, 1)["ok"])

        # New write after restore (gen 2)
        w2 = unified_staged_worker_v214(*ra, "S", "p1_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a, ckpt_version=2)
        par2 = verify_all_durable_parity_v220(ra[1], ra[2], ra[3], ra[4], "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())
        s2_ok = bool(w2.get("ok") and par2["ok"])

        # Revocation after restore
        update_eligibility_atomic_v166(ra[1], "S", 2, 2, "revoked", "post_restore_rev")
        r_rev = cache.query_atomic_coherent_snapshot_v222(ra[3], ra[1], qv, "S", 7, 3, "store-222", 2, 1)
        s3_ok = (r_rev.get("reason") is None and 2 not in r_rev.get("comb", []))

    return {"restore_empty_ok": s1_ok, "post_restore_write_ok": s2_ok, "post_restore_revoke_ok": s3_ok, "ok": s1_ok and s2_ok and s3_ok}


def _item38_incremental_crossover() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    N, dim = D.shape
    norms_full = np.linalg.norm(D, axis=1)
    rng = np.random.default_rng(22238)
    fracs = [0.00001, 0.0001, 0.001, 0.01, 0.05, 0.10, 0.50]

    # Full norm rebuild baseline
    t0 = time.perf_counter()
    for _ in range(5):
        _ = np.linalg.norm(D, axis=1)
    full_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    rows: Dict[str, Any] = {}
    for f in fracs:
        m = max(1, int(round(N * f)))
        idx = rng.choice(N, size=m, replace=False)
        patch_vecs = rng.standard_normal((m, dim), dtype=np.float32)
        t_s = time.perf_counter()
        for _ in range(5):
            nf = norms_full.copy()
            nf[idx] = np.linalg.norm(patch_vecs, axis=1)
        incr_ms = (time.perf_counter() - t_s) * 1000.0 / 5.0
        rows[f"{f * 100:.3f}%"] = {
            "n_changed": m,
            "incr_ms": round(incr_ms, 4),
            "full_ms": round(full_ms, 4),
            "speedup_x": round(full_ms / max(incr_ms, 1e-9), 2),
        }
    return {"n_docs": N, "dim": dim, "full_rebuild_ms": round(full_ms, 4), "sweep": rows, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r19 = _item19_backup_restore()
    r38 = _item38_incremental_crossover()
    all_ok = r19["ok"] and r38["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part7_backup_incr",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item19_backup_restore": r19,
        "item38_incremental_crossover": r38,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p7 ok={all_ok} #19={r19['ok']} #38_full={r38['full_rebuild_ms']}ms #38_0.001%={r38['sweep']['0.001%']['speedup_x']}x worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
