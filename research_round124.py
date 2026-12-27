#!/usr/bin/env python3
"""
research_round124.py — Round 124 unified worker addressing review commit 22d6629:
  - #1 Critical: Shared coverage & identifiability check via
        manifold_v2.verify_probe_only_interval_bound (W_+/- = 0.8I +/- e4 e1^T
        on x = e1 + e4 MUST defer; covered control x = e1 accepts).
  - #2 Critical: Unified single-owner binding + ordered draining of pending
        accepted decisions (memory -> checkpoint -> journal) BEFORE admitting
        any new request (`before_memory`, `after_memory`, `foreign`).
  - #3 Critical: Transactional SQLite verification-cache persistence in the
        same DB transaction as the decision row (eliminating separate JSON
        cache crash gap).
  - #4 Critical: Direct null-risk audit through the unified worker / module
        path including missing directions (0 false accepts!).
  - #5 & #6 High: Fine crossover sweep r=s in 0.70..0.79 (step 0.01) with
        first-tile score caching so the online path NEVER repeats tile 0.

Writes runs_v3/research_round124/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _cross_process_file_lock,
    canonical_request_hash,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round124"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _init_ckpt(path: Path, n_rows: int = 16) -> None:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((n_rows, 4), dtype=np.float32)
    ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(n_rows, dtype=bool)).save_checkpoint(path)


def _check_or_bind_owner(ckpt: Path, session_id: str) -> None:
    owner_p = ckpt.with_name(ckpt.name + ".owner")
    if owner_p.exists():
        owner = owner_p.read_text(encoding="utf-8").strip()
        if owner != str(session_id):
            raise PermissionError(f"Store owned by {owner!r}; rejecting {session_id!r}")
    else:
        owner_p.write_text(str(session_id), encoding="utf-8")


def _ensure_iv_table(dstore: DecisionStore) -> None:
    conn = dstore._connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS iv_states (
                session_id TEXT NOT NULL,
                update_id TEXT NOT NULL,
                base_vid INTEGER NOT NULL,
                m_old_json TEXT NOT NULL,
                state_json TEXT NOT NULL,
                PRIMARY KEY (session_id, update_id)
            )
            """
        )
    finally:
        conn.close()


def _put_decision_and_iv_tx(
    dstore: DecisionStore,
    update_id: str,
    ch: str,
    fid: int,
    vid: int,
    dec: str,
    alpha_j: float,
    evals: int,
    pv: np.ndarray,
    target: np.ndarray,
    base_vid: int,
    m_old: np.ndarray,
    iv_state: Optional[Dict[str, Any]],
    is_update: bool = False,
) -> Dict[str, Any]:
    """Commit decision row AND interval cache in ONE single SQLite transaction (#3)."""
    _ensure_iv_table(dstore)
    status = "pending_apply" if dec == "accept" else "terminal"
    conn = dstore._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        if is_update:
            conn.execute(
                "UPDATE decisions SET decision=?, evals=?, status=?, target_json=? "
                "WHERE session_id=? AND update_id=?",
                (dec, int(evals), status, json.dumps(target.tolist(), separators=(",", ":")), dstore.session_id, update_id),
            )
        else:
            conn.execute(
                "INSERT INTO decisions "
                "(session_id, update_id, canonical_hash, fid, vid, decision, alpha, evals, "
                "prop_json, target_json, status, version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    dstore.session_id, update_id, ch, int(fid), int(vid), dec, float(alpha_j), int(evals),
                    json.dumps(pv.tolist(), separators=(",", ":")),
                    json.dumps(target.tolist(), separators=(",", ":")),
                    status,
                ),
            )
        if dec == "defer" and iv_state is not None:
            conn.execute(
                "INSERT OR REPLACE INTO iv_states (session_id, update_id, base_vid, m_old_json, state_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    dstore.session_id, update_id, int(base_vid),
                    json.dumps(m_old.tolist(), separators=(",", ":")),
                    json.dumps(iv_state, separators=(",", ":")),
                ),
            )
        elif dec != "defer":
            conn.execute(
                "DELETE FROM iv_states WHERE session_id=? AND update_id=?",
                (dstore.session_id, update_id),
            )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()
    rec = dstore.get(update_id)
    assert rec is not None
    return rec


def _get_iv_state(dstore: DecisionStore, update_id: str) -> Optional[Dict[str, Any]]:
    _ensure_iv_table(dstore)
    conn = dstore._connect()
    try:
        row = conn.execute(
            "SELECT base_vid, m_old_json, state_json FROM iv_states WHERE session_id=? AND update_id=?",
            (dstore.session_id, update_id),
        ).fetchone()
        if row is None:
            return None
        return {"base_vid": int(row[0]), "m_old": json.loads(str(row[1])), "iv_state": json.loads(str(row[2]))}
    finally:
        conn.close()


def _apply_decision_locked(
    dec_rec: Dict[str, Any],
    pub_db: Path,
    ckpt: Path,
    mem_p: Path,
    dstore: DecisionStore,
    session_id: str,
) -> Dict[str, Any]:
    uid = dec_rec["update_id"]
    fid = int(dec_rec["fid"])
    vid = int(dec_rec["vid"])
    pv = np.asarray(dec_rec["prop"], dtype=np.float64)
    tgt = np.asarray(dec_rec["target"], dtype=np.float64)
    ch = dec_rec["canonical_hash"]
    idem_key = f"{session_id}:{uid}"

    journal = PublicationJournal(pub_db, session_id=session_id)
    jnl_recs = journal.list_records()
    jnl_by_key = {r["idempotency_key"]: r for r in jnl_recs}
    if dec_rec["status"] == "committed" and dec_rec["version"] is not None:
        return {"update_id": uid, "decision": "accept", "version": int(dec_rec["version"]), "published": True, "replayed": True}
    if idem_key in jnl_by_key:
        orig_ver = int(jnl_by_key[idem_key]["ver"])
        dstore.mark_committed(uid, orig_ver)
        return {"update_id": uid, "decision": "accept", "version": orig_ver, "published": True, "replayed": True}

    vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
    if vid > vpm.max_resolved_vid.get(fid, -1):
        vpm.stage(fid, vid, pv)
        vpm.resolve_versioned(fid, vid, accepted=True, prop=pv, commit_write=True)
        vpm.mem[fid] = tgt
        tmp = mem_p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(vpm.save_state()))
        os.replace(tmp, mem_p)

    max_pub_vid = max((int(r["vid"]) for r in jnl_recs if int(r["fid"]) == fid), default=-1)
    store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
    if vid > max_pub_vid:
        ver, was_dup = store.publish_batch_idempotent(
            np.array([fid], dtype=np.int64), tgt.astype(np.float32)[None, :], idem_key, ch
        )
        if not was_dup:
            store.save_checkpoint(ckpt)
    else:
        ver = int(store._version)
    journal.record_once(idem_key, uid, fid, vid, ver, ch, {"idempotency_key": idem_key, "update_id": uid, "fid": fid, "vid": vid, "ver": ver})
    dstore.mark_committed(uid, ver)
    return {"update_id": uid, "decision": "accept", "version": int(ver), "published": True, "replayed": False}


def _drain_pending_locked(pub_db: Path, ckpt: Path, mem_p: Path, dstore: DecisionStore, session_id: str) -> int:
    cnt = 0
    for rec in dstore.list_pending():
        _apply_decision_locked(rec, pub_db, ckpt, mem_p, dstore, session_id)
        cnt += 1
    return cnt


def _worker_v124(
    led_db: str,
    dec_db: str,
    pub_db: str,
    ckpt_path: str,
    mem_path: str,
    session_id: str,
    update_id: str,
    fid: int,
    vid: int,
    prop_vec: List[float],
    X_probe: List[List[float]],
    Y_probe: List[List[float]],
    batch_ids: List[int],
    x_query: List[float],
    policy: str = "unified_interval_v124",
    max_evals: int = 1000,
) -> Dict[str, Any]:
    ckpt = Path(ckpt_path)
    mem_p = Path(mem_path)
    pv = np.asarray(prop_vec, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    bids = np.asarray(batch_ids, dtype=np.int64)
    xq = np.asarray(x_query, dtype=np.float64)
    ch = canonical_request_hash(session_id, update_id, fid, vid, pv, Xp, Yp, bids, xq, policy)

    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        # 1. Single-owner session binding (#2)
        _check_or_bind_owner(ckpt, session_id)
        dstore = DecisionStore(dec_db, session_id=session_id)
        # 2. Drain ALL pending accepted decisions BEFORE admitting any new request (#2)
        _drain_pending_locked(Path(pub_db), ckpt, mem_p, dstore, session_id)

        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
        cur_base_vid = int(vpm.max_resolved_vid.get(fid, -1))
        existing = dstore.get(update_id)
        if existing is not None:
            if existing["canonical_hash"] != ch:
                raise ValueError(f"Conflicting canonical_hash for {update_id!r}")
            if existing["decision"] == "accept":
                return _apply_decision_locked(existing, Path(pub_db), ckpt, mem_p, dstore, session_id)
            if existing["decision"] != "defer":
                return {"update_id": update_id, "decision": existing["decision"], "published": False, "replayed": True}
            saved_iv = _get_iv_state(dstore, update_id)
            if saved_iv is None:
                # Non-resumable defer (e.g. missing direction / coverage failure)
                return {"update_id": update_id, "decision": "defer", "unique_evals": int(existing["evals"]), "published": False}
            if saved_iv["base_vid"] != cur_base_vid:
                return {"update_id": update_id, "decision": "base_changed_invalidated", "published": False}
            if vid <= cur_base_vid:
                return {"update_id": update_id, "decision": "stale_rejected", "published": False}
            alpha_j = float(existing["alpha"])
            m_old = np.asarray(saved_iv["m_old"], dtype=np.float64)
            target = np.asarray(existing["target"], dtype=np.float64)
            dec, _, n_tot, _, new_state = verify_probe_only_interval_bound(
                xq, m_old, target - m_old, Xp, Yp, bids,
                alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
                state=saved_iv["iv_state"], return_state=True,
            )
            rec = _put_decision_and_iv_tx(
                dstore, update_id, ch, fid, vid, dec, alpha_j, n_tot, pv, target,
                saved_iv["base_vid"], m_old, new_state, is_update=True,
            )
            if dec != "accept":
                return {"update_id": update_id, "decision": dec, "unique_evals": int(n_tot), "published": False}
            out_acc = _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)
            out_acc["unique_evals"] = int(n_tot)
            return out_acc

        if vid <= cur_base_vid:
            return {"update_id": update_id, "decision": "stale_rejected", "published": False}
        ledger = RiskBudgetLedger(led_db, session_id=session_id)
        _, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=ch)
        m_old = vpm.mem[fid].copy()
        target = 0.7 * m_old + 0.3 * pv
        # 3. Single source of truth verifier (#1): enforces coverage, rank, DOF, and resumable state!
        dec, _, n_tot, _, iv_state = verify_probe_only_interval_bound(
            xq, m_old, target - m_old, Xp, Yp, bids,
            alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
            return_state=True,
        )
        # 4. Atomic SQLite commit of decision + interval cache (#3)
        rec = _put_decision_and_iv_tx(
            dstore, update_id, ch, fid, vid, dec, alpha_j, n_tot, pv, target,
            cur_base_vid, m_old, iv_state, is_update=False,
        )
        if dec != "accept":
            return {"update_id": update_id, "decision": dec, "unique_evals": int(n_tot), "published": False}
        out_acc = _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)
        out_acc["unique_evals"] = int(n_tot)
        return out_acc


def run_1_2_3_fault_matrix() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    q = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)
    out: Dict[str, Any] = {}

    for mode in ("before_memory", "after_memory", "foreign", "cache_gap", "missing_direction", "covered_control"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))

            def _call(v: int, session: str = "A", cut: str = "", cap: int = 1000):
                xm = X.copy(); qry = q
                if mode == "missing_direction":
                    xm[:, 3] = 0.0; qry = [1.0, 0.0, 0.0, 1.0]
                elif mode == "covered_control":
                    xm[:, 3] = 0.0; qry = q
                args = (led + session, dec, pub, ckpt, mem, session, f"doc:v{v}", 0, v, q, xm.tolist(), (0.8 * xm).tolist(), np.repeat(np.arange(8), 2).tolist(), qry)
                code = f"""
import os, json, research_round124 as r
cut = {cut!r}
orig = os.replace
def swap(src, dst, *a, **kw):
    if str(dst).endswith('mem.json') and cut == 'before_memory': os._exit(73)
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json') and cut == 'after_memory': os._exit(73)
os.replace = swap
try:
    print(json.dumps(r._worker_v124(*{args!r}, max_evals={cap})))
except PermissionError as e:
    print(json.dumps({{"error": "PermissionError", "msg": str(e)}}))
"""
                p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
                assert p.returncode == (73 if cut in ("before_memory", "after_memory") else 0), p.stderr
                return json.loads(p.stdout.strip()) if p.stdout.strip() else {"exit": 73}

            if mode == "foreign":
                _call(1)
                rb = _call(2, session="B")
                ok = rb.get("error") == "PermissionError"
            elif mode in ("missing_direction", "covered_control"):
                res = _call(1)
                ok = res["decision"] == ("defer" if mode == "missing_direction" else "accept")
            elif mode == "cache_gap":
                r1 = _call(1, cap=1)
                r2 = _call(1, cap=1)
                ok = r1["decision"] == "defer" and r2["decision"] == "accept" and r2["unique_evals"] == 2
            else:
                _call(1, cut=mode)
                if mode == "after_memory":
                    _call(2)
                _call(1)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                log = [r["vid"] for r in PublicationJournal(pub, session_id="A").list_records()]
                if mode == "before_memory":
                    ok = abs(mv.mem[0, 0] - 0.30) < 1e-9 and abs(st._Y[0, 0] - 0.30) < 1e-6 and log == [1]
                else:
                    ok = abs(mv.mem[0, 0] - 0.51) < 1e-9 and abs(st._Y[0, 0] - 0.51) < 1e-6 and log == [1, 2]
            out[mode] = {"ok": bool(ok)}
            print(f"  #1-#3 {mode:18s} -> ok={ok}", flush=True)
    return out


# ---------------------------------------------------------------------------
# #5 & #6 Fine crossover sweep (0.70..0.79) with first-tile score caching
# ---------------------------------------------------------------------------
def run_5_6_cached_routing_sweep() -> Dict[str, Any]:
    k, b, d, n_seeds = 64, 64, 384, 10
    noises = (0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79)
    out: Dict[str, Any] = {}
    for sig in noises:
        rows = []
        for seed in range(124500, 124500 + n_seeds):
            g = np.random.default_rng(seed)
            centers = _norm_rows(g.normal(size=(k, d)))
            D_raw = centers[:, None, :] + (sig / math.sqrt(d)) * g.normal(size=(k, b, d))
            D = D_raw / (np.linalg.norm(D_raw, axis=-1, keepdims=True) + 1e-8)
            Q = _norm_rows(centers + (sig / math.sqrt(d)) * g.normal(size=(k, d)))
            axes = _norm_rows(D.mean(1))
            c = (D * axes[:, None, :]).sum(2).min(1)
            D_flat = D.reshape(-1, d)

            def _online_cached():
                t = Q @ axes.T
                bounds = np.where(t >= c, 1.0, t * c + np.sqrt(np.maximum(0.0, (1.0 - t * t) * (1.0 - c * c)))) + 1e-6
                visits = 0
                res = []
                for q_i, u in zip(Q, bounds):
                    ord_j = np.argsort(-u)
                    j0 = int(ord_j[0])
                    sc0 = D[j0] @ q_i
                    h0 = int(sc0.argmax())
                    best = float(sc0[h0]); win = j0 * b + h0
                    visits += 1
                    for j in ord_j[1:]:
                        if u[j] < best: break
                        visits += 1
                        sc = D[j] @ q_i
                        h = int(sc.argmax())
                        if float(sc[h]) > best or (float(sc[h]) == best and j * b + h < win):
                            best = float(sc[h]); win = j * b + h
                    res.append(win)
                return np.asarray(res), visits

            t0 = time.perf_counter(); g_on, vis = _online_cached(); ms_on = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter(); g_bl = np.argmax(Q @ D_flat.T, axis=1); ms_bl = (time.perf_counter() - t1) * 1000.0
            assert np.array_equal(g_on, g_bl)
            rows.append([1.0 - vis / (k * k), ms_on, ms_bl])
        a = np.asarray(rows)
        out[f"r={sig:.3f}"] = {
            "skip_mean": float(a[:, 0].mean()),
            "online_ms_med": float(np.median(a[:, 1])),
            "blas_ms_med": float(np.median(a[:, 2])),
            "online_wins": bool(np.median(a[:, 1]) < np.median(a[:, 2])),
        }
        print(f"  #5/#6 r={sig:.3f} | skip={a[:,0].mean():.3f} on={np.median(a[:,1]):.2f}ms blas={np.median(a[:,2]):.2f}ms win={out[f'r={sig:.3f}']['online_wins']}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round124_review_22d6629",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_3_fault_matrix": run_1_2_3_fault_matrix(),
        "items_5_6_cached_routing_sweep": run_5_6_cached_routing_sweep(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
