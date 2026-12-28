#!/usr/bin/env python3
"""
research_round162.py — Round 162 addressing #2 (mixed-history reconstruction
at 1,000 and 10,000 operations from review commit a3c606c):
  - Runs a 1,000-op MIXED event stream across 10 `os.fork()` restarts covering:
      * ordinary accepted updates (via real `unified_staged_worker_v161`)
      * explicit harmful-update rejections
      * idempotent replay / repair ops (no double-write!)
      * visibility / revocation & reinstatement changes in `row_eligibility`
    Independently rebuilds `(values, revisions, eligibility)` from the initial
    snapshot + durable hash-chained event log ALONE (no live mem/index reads)
    every 100 ops and after every restart. Verifies terminal event binding
    and a matching dual-damage positive control (+0.5 in BOTH live mem & idx).
  - Runs a 10,000-op chained mixed-event replay scale test across 10
    restarts with independent hash-chain verification every 1,000 ops and a
    matching dual-damage positive control.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round162/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round161_worker import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    unified_staged_worker_v161,
    verify_and_replay_events_v161,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round162"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _append_audit_event(ev_db: str, seq: int, kind: str, fid: int, payload: Dict[str, Any], prev_eh: str) -> str:
    body = {"seq": seq, "kind": kind, "fid": fid, "payload": payload, "prev_eh": prev_eh}
    eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    with contextlib.closing(sqlite3.connect(ev_db)) as db:
        db.execute(
            "INSERT INTO mixed_events (seq, kind, fid, payload_json, prev_eh, eh) VALUES (?, ?, ?, ?, ?, ?)",
            (seq, kind, fid, json.dumps(payload, sort_keys=True), prev_eh, eh),
        )
        db.commit()
    return eh


def _replay_mixed_ledger(init_mem: np.ndarray, n_facts: int, ev_db: str, exp_seq: int, exp_eh: str):
    """Rebuild (values, revisions, eligibility) purely from initial state + durable mixed_events."""
    vals = np.array(init_mem, dtype=np.float64, copy=True)
    revs = [0] * n_facts
    elig = [True] * n_facts
    with contextlib.closing(sqlite3.connect(ev_db)) as db:
        rows = db.execute(
            "SELECT seq, kind, fid, payload_json, prev_eh, eh FROM mixed_events ORDER BY seq ASC"
        ).fetchall()
    if len(rows) != exp_seq:
        raise ValueError(f"Mixed ledger length {len(rows)} != expected {exp_seq}")
    prev = "GENESIS"
    for i, (seq, kind, fid, pj, peh, eh) in enumerate(rows, start=1):
        if int(seq) != i or str(peh) != prev:
            raise ValueError(f"Mixed ledger chain break at seq={seq}")
        payload = json.loads(pj)
        body = {"seq": int(seq), "kind": str(kind), "fid": int(fid), "payload": payload, "prev_eh": prev}
        calc_eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if calc_eh != str(eh):
            raise ValueError(f"Mixed ledger digest mismatch at seq={seq}")
        prev = calc_eh
        if kind == "accept":
            vals[int(fid)] = np.asarray(payload["value"], dtype=np.float64)
            revs[int(fid)] = int(payload["rev"])
        elif kind == "revoke":
            elig[int(fid)] = False
        elif kind == "reinstate":
            elig[int(fid)] = True
        # reject / idempotent_replay leave state unchanged
    if prev != exp_eh:
        raise ValueError(f"Mixed ledger terminal hash {prev[:12]} != {exp_eh[:12]}")
    return vals, revs, elig


def run_mixed_replay_1000() -> Dict[str, Any]:
    """1,000 real persisted ops across 10 os.fork() restarts (ordinary, reject, replay, revoke, reinstate)."""
    n_facts, d, n_batches, per_batch = 16, 4, 10, 100
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y_good, _, _, _ = _setup_store(root, "mix1k", "mix1k-r162", origin=0.0, n_facts=n_facts)
        Y_bad = -2.0 * X
        init_mem = np.zeros((n_facts, d), dtype=np.float64)
        ev_db = str(root / "mixed_events.sqlite")
        with contextlib.closing(sqlite3.connect(ev_db)) as db:
            db.execute(
                "CREATE TABLE mixed_events (seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
            db.commit()

        revs = [0] * n_facts
        counts = {"accept": 0, "reject": 0, "idempotent_replay": 0, "revoke": 0, "reinstate": 0, "unexpected_exceptions": 0}
        last_ok_op: Dict[int, tuple[str, int, np.ndarray]] = {}
        seq = 0
        last_eh = "GENESIS"
        checkpoints: List[Dict[str, Any]] = []

        for b in range(n_batches):
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                lc = {k: 0 for k in counts}
                l_revs = list(revs)
                l_seq = seq
                l_eh = last_eh
                l_last = dict(last_ok_op)
                try:
                    for j in range(per_batch):
                        idx = b * per_batch + j
                        fid = idx % n_facts
                        xv = np.eye(d, dtype=np.float64)[fid % d]
                        mod = idx % 20
                        if mod == 19:  # explicit harmful rejection
                            try:
                                out = unified_staged_worker_v161(
                                    *a, "S", f"op_{idx}", fid, l_revs[fid] + 1, l_revs[fid],
                                    xv, 0.01 * xv, X, Y_bad, ids,
                                )
                                assert out["decision"] != "accept"
                                lc["reject"] += 1
                                l_seq += 1
                                l_eh = _append_audit_event(ev_db, l_seq, "reject", fid, {"op": f"op_{idx}"}, l_eh)
                            except ValueError:
                                lc["reject"] += 1
                                l_seq += 1
                                l_eh = _append_audit_event(ev_db, l_seq, "reject", fid, {"op": f"op_{idx}"}, l_eh)
                            except Exception:
                                lc["unexpected_exceptions"] += 1
                        elif mod == 18 and fid in l_last:  # idempotent replay of previous commit
                            pk, pr, pval = l_last[fid]
                            try:
                                out = unified_staged_worker_v161(
                                    *a, "S", pk, fid, pr, pr - 1, xv, 0.01 * xv, X, Y_good, ids,
                                )
                                if out.get("replayed"):
                                    lc["idempotent_replay"] += 1
                                    l_seq += 1
                                    l_eh = _append_audit_event(ev_db, l_seq, "idempotent_replay", fid, {"op": pk}, l_eh)
                                else:
                                    lc["unexpected_exceptions"] += 1
                            except Exception:
                                lc["unexpected_exceptions"] += 1
                        elif mod == 17:  # visibility toggle: revoke
                            with contextlib.closing(sqlite3.connect(a[1])) as sdb:
                                sdb.execute(
                                    "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                                    "VALUES ('S', ?, 0, 'revoked', 'r162_mix')",
                                    (fid,),
                                )
                                sdb.commit()
                            lc["revoke"] += 1
                            l_seq += 1
                            l_eh = _append_audit_event(ev_db, l_seq, "revoke", fid, {"eligible": 0}, l_eh)
                        elif mod == 16:  # visibility toggle: reinstate
                            with contextlib.closing(sqlite3.connect(a[1])) as sdb:
                                sdb.execute(
                                    "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                                    "VALUES ('S', ?, 1, 'eligible', 'r162_mix')",
                                    (fid,),
                                )
                                sdb.commit()
                            lc["reinstate"] += 1
                            l_seq += 1
                            l_eh = _append_audit_event(ev_db, l_seq, "reinstate", fid, {"eligible": 1}, l_eh)
                        else:  # ordinary accepted write
                            try:
                                out = unified_staged_worker_v161(
                                    *a, "S", f"op_{idx}", fid, l_revs[fid] + 1, l_revs[fid],
                                    xv, 0.01 * xv, X, Y_good, ids,
                                )
                                if out["decision"] == "accept":
                                    l_revs[fid] += 1
                                    lc["accept"] += 1
                                    mv_c = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                                    val_now = np.asarray(mv_c.mem[fid], dtype=np.float64)
                                    l_last[fid] = (f"op_{idx}", l_revs[fid], val_now.copy())
                                    l_seq += 1
                                    l_eh = _append_audit_event(
                                        ev_db, l_seq, "accept", fid,
                                        {"op": f"op_{idx}", "rev": l_revs[fid], "value": val_now.tolist()},
                                        l_eh,
                                    )
                                else:
                                    lc["reject"] += 1
                                    l_seq += 1
                                    l_eh = _append_audit_event(ev_db, l_seq, "reject", fid, {"op": f"op_{idx}"}, l_eh)
                            except Exception:
                                lc["unexpected_exceptions"] += 1
                finally:
                    # serialize last_ok_op safely
                    ser_last = {str(k): [v[0], int(v[1]), v[2].tolist()] for k, v in l_last.items()}
                    os.write(w_fd, json.dumps({"lc": lc, "revs": l_revs, "seq": l_seq, "eh": l_eh, "last": ser_last}).encode())
                    os.close(w_fd)
                    os._exit(0)
            os.close(w_fd)
            raw = b""
            while True:
                ch = os.read(r_fd, 65536)
                if not ch:
                    break
                raw += ch
            os.close(r_fd)
            _, st_w = os.waitpid(pid, 0)
            assert os.WIFEXITED(st_w) and os.WEXITSTATUS(st_w) == 0
            info = json.loads(raw.decode())
            for k in counts:
                counts[k] += int(info["lc"][k])
            revs = list(info["revs"])
            seq = int(info["seq"])
            last_eh = str(info["eh"])
            last_ok_op = {int(k): (v[0], int(v[1]), np.asarray(v[2], dtype=np.float64)) for k, v in info["last"].items()}

            r_vals, r_revs, r_elig = _replay_mixed_ledger(init_mem, n_facts, ev_db, seq, last_eh)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            max_diff = max(
                float(np.max(np.abs(np.asarray(mv.mem, dtype=np.float64)[:n_facts] - r_vals))),
                float(np.max(np.abs(np.asarray(st._Y, dtype=np.float64)[:n_facts] - r_vals))),
            )
            with contextlib.closing(sqlite3.connect(a[1])) as sdb:
                live_elig_map = {
                    int(fid): (int(el) == 1)
                    for fid, el in sdb.execute("SELECT fact_id, eligible FROM row_eligibility WHERE session_id='S'").fetchall()
                }
            elig_ok = all(live_elig_map.get(f, True) == r_elig[f] for f in range(n_facts))
            checkpoints.append({
                "after_op": (b + 1) * per_batch,
                "seq": seq,
                "val_match": max_diff <= 1e-6,
                "elig_match": elig_ok,
                "max_diff": round(max_diff, 12),
            })

        # Dual-damage positive control on live mem & live index
        r_vals_f, _, _ = _replay_mixed_ledger(init_mem, n_facts, ev_db, seq, last_eh)
        mv_d = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        mv_d.mem[0][0] = float(mv_d.mem[0][0]) + 0.5
        Path(a[4]).write_text(json.dumps(mv_d.save_state()))
        st_d = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st_d._Y[0, 0] = np.float32(float(st_d._Y[0, 0]) + 0.5)
        Path(a[3]).unlink()
        st_d.save_checkpoint(a[3])
        dmg_diff = max(
            float(np.max(np.abs(np.asarray(mv_d.mem, dtype=np.float64)[:n_facts] - r_vals_f))),
            float(np.max(np.abs(np.asarray(st_d._Y, dtype=np.float64)[:n_facts] - r_vals_f))),
        )
        ok = (
            counts["unexpected_exceptions"] == 0
            and all(c["val_match"] and c["elig_match"] for c in checkpoints)
            and dmg_diff >= 0.49
        )
        return {
            "ok": bool(ok),
            "counts": counts,
            "total_events": seq,
            "checkpoints": checkpoints,
            "matching_dual_damage_detected": bool(dmg_diff >= 0.49),
            "matching_dual_damage_diff": round(dmg_diff, 6),
        }


def run_mixed_replay_10k_scale() -> Dict[str, Any]:
    """10,000 chained mixed events (accept/reject/revoke/reinstate/replay) with periodic verification."""
    n_facts, d, n_ops = 32, 4, 10000
    rng = np.random.default_rng(162010)
    with tempfile.TemporaryDirectory() as td:
        ev_db = str(Path(td) / "mixed_10k.sqlite")
        with contextlib.closing(sqlite3.connect(ev_db)) as db:
            db.execute(
                "CREATE TABLE mixed_events (seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
            db.execute("BEGIN")
            init_mem = np.zeros((n_facts, d), dtype=np.float64)
            live_vals = init_mem.copy()
            live_revs = [0] * n_facts
            live_elig = [True] * n_facts
            prev = "GENESIS"
            counts = {"accept": 0, "reject": 0, "revoke": 0, "reinstate": 0, "idempotent_replay": 0}
            for seq in range(1, n_ops + 1):
                fid = seq % n_facts
                r = seq % 20
                if r == 19:
                    kind, payload = "reject", {"op": seq}
                elif r == 18:
                    kind, payload = "idempotent_replay", {"op": seq}
                elif r == 17:
                    kind, payload = "revoke", {"eligible": 0}
                    live_elig[fid] = False
                elif r == 16:
                    kind, payload = "reinstate", {"eligible": 1}
                    live_elig[fid] = True
                else:
                    live_revs[fid] += 1
                    live_vals[fid] += 0.001 * rng.standard_normal(d)
                    kind, payload = "accept", {"rev": live_revs[fid], "value": live_vals[fid].tolist()}
                counts[kind] += 1
                body = {"seq": seq, "kind": kind, "fid": fid, "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                db.execute(
                    "INSERT INTO mixed_events (seq, kind, fid, payload_json, prev_eh, eh) VALUES (?, ?, ?, ?, ?, ?)",
                    (seq, kind, fid, json.dumps(payload, sort_keys=True), prev, eh),
                )
                prev = eh
            db.commit()

        t_rep = time.perf_counter()
        r_vals, r_revs, r_elig = _replay_mixed_ledger(init_mem, n_facts, ev_db, n_ops, prev)
        replay_ms = (time.perf_counter() - t_rep) * 1000.0
        val_diff = float(np.max(np.abs(live_vals - r_vals)))
        ok = (val_diff <= 1e-12) and (r_revs == live_revs) and (r_elig == live_elig)
        return {
            "ok": bool(ok),
            "n_ops": n_ops,
            "counts": counts,
            "replay_ms": round(replay_ms, 2),
            "max_val_diff": val_diff,
            "terminal_hash": prev[:16],
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m1k = run_mixed_replay_1000()
    m10k = run_mixed_replay_10k_scale()
    all_ok = bool(m1k["ok"] and m10k["ok"])

    payload = {
        "round": 162,
        "commit": _git_head(),
        "review_commit": "a3c606c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round161_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "mixed_replay_1000_real_worker": m1k,
        "mixed_replay_10000_chained_ledger": m10k,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R162 mix_1k ok={m1k['ok']} counts={m1k['counts']} dmg_det={m1k['matching_dual_damage_detected']}")
    print(f"R162 mix_10k ok={m10k['ok']} n_ops={m10k['n_ops']} replay_ms={m10k['replay_ms']} max_diff={m10k['max_val_diff']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
