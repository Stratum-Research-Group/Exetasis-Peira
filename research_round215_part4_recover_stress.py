#!/usr/bin/env python3
"""
research_round215_part4_recover_stress.py — Round 215 Part 4:
  8-process concurrent stress test exercising `recover_and_reconcile_v215`
  across:
    1. Concurrent `after_idx_save` recovery (8 processes synchronized with
       `mp.Barrier(8)`) -> exactly 1 recovers, 7 idempotent no-ops, journal `[1, 2]`,
       exact `np.float64.tobytes()` `value_sha256`!
    2. Concurrent duplicate-version rejection (8 processes) -> ALL 8 return
       `duplicate_journal_version`!
    3. Concurrent `after_mem_replace` predecessor-intact safety (8 processes)
       -> ALL 8 return `predecessor_intact=True, requires_retry=True`, journal `[1]`!

Writes runs_v3/research_round215_part4_recover_stress/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round215_worker import (
    _file_sha256,
    _float64_value_sha256,
    _op_digest,
    recover_and_reconcile_v215,
    unified_staged_worker_v214,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round215_part4_recover_stress"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _rec_worker(stg_s: str, ck_s: str, pub_s: str, bar: Any, q: mp.Queue) -> None:
    bar.wait()
    q.put(recover_and_reconcile_v215(stg_s, ck_s, journal_p=pub_s, lock_timeout_s=5.0))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]

    def _run_8(a: tuple[Any, ...]) -> list[Dict[str, Any]]:
        bar = ctx.Barrier(8)
        q: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_rec_worker, args=(a[1], a[3], a[2], bar, q)) for _ in range(8)]
        for p in procs: p.start()
        for p in procs: p.join(timeout=15.0)
        return [q.get(timeout=2.0) for _ in procs]

    # 1. Concurrent after_idx_save recovery
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "s1", "S1", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        ck_sha = _file_sha256(Path(a[3]))
        orig_sha = _op_digest((*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a), {})
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (ck_sha,))
        conn.commit(); conn.close()
        res1 = _run_8(a)
        n_rec = sum(1 for r in res1 if r.get("recovered") is True)
        n_noop = sum(1 for r in res1 if r.get("idempotent_noop") is True)
        pconn = sqlite3.connect(a[2])
        j1 = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S' ORDER BY version ASC").fetchall()]
        r2 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE idempotency_key='p_v2'").fetchone()[0])
        pconn.close()
        ok1 = (n_rec == 1 and n_noop == 7 and j1 == [1, 2] and r2["value_sha256"] == _float64_value_sha256([0.55, 0.0, 0.0, 0.0]))

        # 2. Concurrent duplicate-version rejection
        pconn = sqlite3.connect(a[2])
        pconn.execute("INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) VALUES ('S', 'dup1', 'f2', 2, 1, 1, 'h', '{}')")
        pconn.commit(); pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (2, 'p_v3', 3, ?)", (ck_sha,))
        conn.commit(); conn.close()
        res2 = _run_8(a)
        n_dup_rej = sum(1 for r in res2 if r.get("reason") == "duplicate_journal_version")
        ok2 = (n_dup_rej == 8)

    # 3. Concurrent after_mem_replace predecessor-intact safety
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "s3", "S3", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.4,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')")
        conn.commit(); conn.close()
        res3 = _run_8(a)
        n_pred = sum(1 for r in res3 if r.get("predecessor_intact") is True and r.get("requires_retry") is True)
        pconn = sqlite3.connect(a[2])
        j3 = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S' ORDER BY version ASC").fetchall()]
        pconn.close()
        ok3 = (n_pred == 8 and j3 == [1])

    all_ok = ok1 and ok2 and ok3
    payload = {
        "round": "215_part4_8proc_recover_stress",
        "commit": _git_head(),
        "review_commit": "156722e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round215_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "after_idx_save_8proc": {"recovered": n_rec, "noop": n_noop, "journal": j1, "ok": bool(ok1)},
        "duplicate_version_8proc": {"rejected": f"{n_dup_rej}/8", "ok": bool(ok2)},
        "predecessor_intact_8proc": {"safe": f"{n_pred}/8", "journal": j3, "ok": bool(ok3)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R215p4 ok={all_ok} rec={n_rec}/noop={n_noop} dup={n_dup_rej}/8 pred={n_pred}/8 worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
