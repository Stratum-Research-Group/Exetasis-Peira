#!/usr/bin/env python3
"""
research_round222_part19_soak1m.py — Round 222 Extended Programme
(#16 FULL 1,000,000-op persistent mixed-operation soak):
  Runs 1,000,000 mixed operations against frozen `round222_worker.py`
  (`5abe71efd023...`):
    - Accepted writes (~2,000 contiguous generations), idempotent retries,
      revocations, reinstatements, membership migrations, periodic recovery
      checks (every 50,000 ops), and oracle-verified authenticated reads.
    - Full journal continuity check at the end of the soak.

Writes runs_v3/research_round222_part19_soak1m/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    _validate_journal_before_mutate_v217,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v222,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part19_soak1m"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    rng = random.Random(2221600)

    n_ops = 1_000_000
    counts = {
        "writes_ok": 0,
        "retries_ok": 0,
        "revocations": 0,
        "reinstatements": 0,
        "migrations": 0,
        "reads_ok": 0,
        "recoveries_ok": 0,
        "disclosures": 0,
        "errors": 0,
    }

    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "soak1m", "store-222-1m", origin=0.0, n_facts=n_facts)
        r0 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r0["ok"]
        cur_gen = 1
        cur_sha = r0["ckpt_sha256"]
        f_revs = {2: 1}
        last_w = ("p0", 2, 1, 0, 0.35 * z0, 1)
        auth_rev = 1
        mv = 1
        revoked = False
        update_eligibility_atomic_v166(a[1], "S", 0, auth_rev, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-222-1m", "S", mv, set(range(32)), set(range(32, n_facts)))

        for i in range(1, n_ops + 1):
            u = rng.random()
            if u < 0.002:
                # ~2,000 contiguous generations across 1M ops
                fid = 2 + (i % 10)
                prev_r = f_revs.get(fid, 0)
                new_r = prev_r + 1
                new_g = cur_gen + 1
                op_id = f"pw_{new_g}"
                delta = 0.0002 * z0
                rw = unified_staged_worker_v214(*a, "S", op_id, fid, new_r, prev_r, z0, delta, Xa, Ya, ids_a, ckpt_version=new_g)
                if rw.get("ok"):
                    cur_gen, cur_sha = new_g, rw["ckpt_sha256"]
                    f_revs[fid] = new_r
                    last_w = (op_id, fid, new_r, prev_r, delta, new_g)
                    counts["writes_ok"] += 1
                else:
                    counts["errors"] += 1
            elif u < 0.007:
                op_id, fid, nr, pr, dl, gg = last_w
                rr = unified_staged_worker_v214(*a, "S", op_id, fid, nr, pr, z0, dl, Xa, Ya, ids_a, ckpt_version=gg)
                if rr.get("ok") and rr.get("idempotent_replay"):
                    counts["retries_ok"] += 1
                else:
                    counts["errors"] += 1
            elif u < 0.010:
                auth_rev += 1
                revoked = not revoked
                update_eligibility_atomic_v166(a[1], "S", 2, auth_rev, "revoked" if revoked else "eligible", f"soak_{i}")
                if revoked:
                    counts["revocations"] += 1
                else:
                    counts["reinstatements"] += 1
            elif u < 0.013:
                mv += 1
                cut = 24 + (mv % 16)
                publish_membership_snapshot_v179(a[1], "store-222-1m", "S", mv, set(range(cut)), set(range(cut, n_facts)))
                counts["migrations"] += 1
            else:
                resp = cache.query_atomic_coherent_snapshot_v222(
                    a[3], a[1], qv, "S", 7, 3, "store-222-1m", cur_gen, mv, expected_ckpt_sha256=cur_sha
                )
                if revoked and (2 in resp.get("ids", [])):
                    counts["disclosures"] += 1
                orc = validate_response_oracle_v218(
                    resp, "store-222-1m", cur_gen, mv, revoked_ids=[2] if revoked else []
                )
                if orc["ok"]:
                    counts["reads_ok"] += 1
                else:
                    counts["errors"] += 1

            if i % 50_000 == 0:
                rec = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if rec.get("ok"):
                    counts["recoveries_ok"] += 1
                else:
                    counts["errors"] += 1

            if i % 100_000 == 0:
                print(
                    f"[soak1m] {i}/{n_ops} gens={cur_gen} reads={counts['reads_ok']} "
                    f"disc={counts['disclosures']} err={counts['errors']} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)

    all_ok = (
        counts["errors"] == 0
        and counts["disclosures"] == 0
        and jval["ok"]
        and jval["versions"] == list(range(1, cur_gen + 1))
    )
    payload: Dict[str, Any] = {
        "round": "222_part19_soak1m",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_ops": n_ops,
        "final_gen": cur_gen,
        "journal_len": len(jval["versions"]),
        "journal_ok": jval["ok"],
        "counts": counts,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R222p19 ok={all_ok} ops={n_ops} gens={cur_gen} reads={counts['reads_ok']} "
        f"disc={counts['disclosures']} errors={counts['errors']} elapsed={payload['elapsed_s']}s "
        f"worker={payload['worker_sha256'][:12]}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
