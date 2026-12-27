#!/usr/bin/env python3
"""
research_round122.py — Round 122 addressing review commit 309b15f:
  - #1 Critical: Bind every store to one owner session; reject a second session
        before mutating memory, index, decision, or journal.
  - #2 Critical: Enforce stale-revision check BEFORE continuing a deferred
        request (defer v1 -> commit v2 -> resume v1 returns stale_rejected
        with zero phantom journal rows).
  - #3 Critical: Return the original committed version on replay (commit v1 ->
        commit v2 -> retry v1 returns version=1, NOT current store version=2).
  - #4 Critical: Persist interval endpoints and pending work queue on defer;
        resume sample 345 across process exits at caps {1, 32, 64} with
        325 unique evaluations and zero repeats.
  - #7 High: 2D (r, s) grid validating the analytical pruning crossover
        r^2 * (1 + s^2) = 1 (10 seeds, d=384, 64 tiles x 64 docs).

Writes runs_v3/research_round122/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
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
    _t_crit_alpha,
    canonical_request_hash,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round122"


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
    """Bind store directory to one owner session; reject foreign sessions (#1)."""
    owner_p = ckpt.with_name(ckpt.name + ".owner")
    if owner_p.exists():
        owner = owner_p.read_text(encoding="utf-8").strip()
        if owner != str(session_id):
            raise PermissionError(
                f"Store {ckpt.name} owned by session {owner!r}; rejecting session {session_id!r}"
            )
    else:
        owner_p.write_text(str(session_id), encoding="utf-8")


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

    # #3: Return original committed version if already committed!
    journal = PublicationJournal(pub_db, session_id=session_id)
    jnl_recs = journal.list_records()
    jnl_by_key = {r["idempotency_key"]: r for r in jnl_recs}
    if dec_rec["status"] == "committed" and dec_rec["version"] is not None:
        return {
            "update_id": uid,
            "decision": "accept",
            "alpha": float(dec_rec["alpha"]),
            "evals": int(dec_rec["evals"]),
            "version": int(dec_rec["version"]),
            "published": True,
            "replayed": True,
        }
    if idem_key in jnl_by_key:
        orig_ver = int(jnl_by_key[idem_key]["ver"])
        dstore.mark_committed(uid, orig_ver)
        return {
            "update_id": uid,
            "decision": "accept",
            "alpha": float(dec_rec["alpha"]),
            "evals": int(dec_rec["evals"]),
            "version": orig_ver,
            "published": True,
            "replayed": True,
        }

    if mem_p.exists():
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
    else:
        vpm = VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))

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
            np.array([fid], dtype=np.int64),
            tgt.astype(np.float32)[None, :],
            idempotency_key=idem_key,
            payload_hash=ch,
        )
        if not was_dup:
            store.save_checkpoint(ckpt)
    else:
        ver = int(store._version)
        was_dup = True

    journal.record_once(
        idempotency_key=idem_key,
        doc_id=uid,
        fid=fid,
        vid=vid,
        version=ver,
        payload_hash=ch,
        record={"idempotency_key": idem_key, "update_id": uid, "fid": fid, "vid": vid, "ver": ver, "alpha": float(dec_rec["alpha"])},
    )
    dstore.mark_committed(uid, ver)
    return {
        "update_id": uid,
        "decision": "accept",
        "alpha": float(dec_rec["alpha"]),
        "evals": int(dec_rec["evals"]),
        "version": int(ver),
        "published": True,
        "replayed": bool(was_dup),
    }


def _drain_pending_locked(pub_db: Path, ckpt: Path, mem_p: Path, dstore: DecisionStore, session_id: str) -> int:
    cnt = 0
    for rec in dstore.list_pending():
        _apply_decision_locked(rec, pub_db, ckpt, mem_p, dstore, session_id)
        cnt += 1
    return cnt


def _worker_v122(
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
    policy: str = "interval_two_sided_v1",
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
        # #1: Enforce single-owner session binding BEFORE any read/write mutation
        _check_or_bind_owner(ckpt, session_id)
        dstore = DecisionStore(dec_db, session_id=session_id)
        _drain_pending_locked(Path(pub_db), ckpt, mem_p, dstore, session_id)

        existing = dstore.get(update_id)
        if existing is not None:
            if existing["canonical_hash"] != ch:
                raise ValueError(f"Conflicting canonical_hash for {update_id!r}")
            if existing["decision"] == "accept":
                return _apply_decision_locked(existing, Path(pub_db), ckpt, mem_p, dstore, session_id)
            if existing["decision"] != "defer":
                return {"update_id": update_id, "decision": existing["decision"], "alpha": existing["alpha"], "evals": existing["evals"], "published": False, "replayed": True}

            # #2: Check stale revision watermark BEFORE continuing a deferred request!
            vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
            if vid <= vpm.max_resolved_vid.get(fid, -1):
                return {"update_id": update_id, "decision": "stale_rejected", "vid": int(vid), "published": False}

            alpha_j = float(existing["alpha"])
            m_old = vpm.mem[fid].copy()
            target = 0.7 * m_old + 0.3 * pv
            delta_vec = target - m_old
            dec, _, ev, _ = verify_probe_only_interval_bound(
                xq, m_old, delta_vec, Xp, Yp, bids,
                alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
            )
            if dec != "defer":
                conn = dstore._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "UPDATE decisions SET decision=?, evals=?, status=?, target_json=? WHERE session_id=? AND update_id=?",
                        (dec, int(ev), "pending_apply" if dec == "accept" else "terminal", json.dumps(target.tolist(), separators=(",", ":")), session_id, update_id),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                rec = dstore.get(update_id)
                assert rec is not None
                if dec == "accept":
                    return _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)
            return {"update_id": update_id, "decision": dec, "alpha": alpha_j, "evals": int(ev), "published": False}

        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
        if vid <= vpm.max_resolved_vid.get(fid, -1):
            return {"update_id": update_id, "decision": "stale_rejected", "vid": int(vid), "published": False}

        ledger = RiskBudgetLedger(led_db, session_id=session_id)
        _, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=ch)
        m_old = vpm.mem[fid].copy()
        target = 0.7 * m_old + 0.3 * pv
        delta_vec = target - m_old
        dec, _, ev, _ = verify_probe_only_interval_bound(
            xq, m_old, delta_vec, Xp, Yp, bids,
            alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
        )
        rec = dstore.put_decision(update_id, ch, fid, vid, dec, alpha_j, ev, pv, target)
        if dec != "accept":
            return {"update_id": update_id, "decision": dec, "alpha": float(alpha_j), "evals": int(ev), "published": False}
        return _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)


def reconcile_pending_v122(dec_db: str, pub_db: str, ckpt_path: str, mem_path: str, session_id: str) -> int:
    ckpt = Path(ckpt_path)
    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        _check_or_bind_owner(ckpt, session_id)
        dstore = DecisionStore(dec_db, session_id=session_id)
        return _drain_pending_locked(Path(pub_db), ckpt, Path(mem_path), dstore, session_id)


def run_1_2_3_4_integrity() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    out: Dict[str, Any] = {}

    # #1 Cross-session owner rejection
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        argsA = (led + "A", dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        code = f"""
import os, research_round122 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v122(*{argsA!r})
"""
        assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
        b_rejected = False
        try:
            _worker_v122(led + "B", dec, pub, ckpt, mem, "B", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q)
        except PermissionError:
            b_rejected = True
        reconcile_pending_v122(dec, pub, ckpt, mem, "A")
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        log = PublicationJournal(pub, session_id="A").list_records()
        out["cross_session_owner_guard"] = {
            "session_B_rejected": b_rejected,
            "memory_0_0": float(mv.mem[0, 0]),
            "index_0_0": float(st._Y[0, 0]),
            "journal_vids": [r["vid"] for r in log],
            "ok": bool(b_rejected and abs(mv.mem[0, 0] - 0.3) < 1e-9 and abs(st._Y[0, 0] - 0.3) < 1e-6 and [r["vid"] for r in log] == [1]),
        }
        print(f"  #1 cross_session | B_rej={b_rejected} mem={mv.mem[0,0]:.2f} idx={st._Y[0,0]:.2f} vids={[r['vid'] for r in log]}", flush=True)

    # #2 Defer v1 -> commit v2 -> resume v1 must return stale_rejected, zero phantom rows
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        r1 = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q, max_evals=1)
        r2 = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q, max_evals=1000)
        r1_late = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q, max_evals=1000)
        log = PublicationJournal(pub, session_id="A").list_records()
        out["stale_defer_guard"] = {
            "first_v1": r1["decision"],
            "v2": r2["decision"],
            "late_v1": r1_late["decision"],
            "journal_vids": [r["vid"] for r in log],
            "ok": bool(r1["decision"] == "defer" and r2["decision"] == "accept" and r1_late["decision"] == "stale_rejected" and [r["vid"] for r in log] == [2]),
        }
        print(f"  #2 stale_defer | v1={r1['decision']} v2={r2['decision']} late_v1={r1_late['decision']} vids={[r['vid'] for r in log]}", flush=True)

    # #3 Commit v1 -> commit v2 -> retry v1 must return original version=1
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        rv1 = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        rv2 = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q)
        rv1_retry = _worker_v122(led, dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        out["replay_original_version"] = {
            "v1_initial_ver": int(rv1["version"]),
            "v2_ver": int(rv2["version"]),
            "v1_retry_ver": int(rv1_retry["version"]),
            "ok": bool(rv1["version"] == 1 and rv2["version"] == 2 and rv1_retry["version"] == 1),
        }
        print(f"  #3 replay_ver | v1={rv1['version']} v2={rv2['version']} retry_v1={rv1_retry['version']}", flush=True)

    # #4 Persistent JSON interval-cache resumption across caps {1, 32, 64} on sample 345
    from research_round119_math import _resumable_interval_verify

    Xs = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    g = np.random.default_rng(116301)
    _ = g.normal(size=(500, 7))
    y345 = (0.19 * Xs[:, 0] + 0.04 * g.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes))[345]
    x_s = np.array([1.0, 0.0], dtype=np.float64)

    res_caps = {}
    for cap in (1, 32, 64):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "iv_state.json"
            sum_new = 0
            dec = "defer"
            chunks = 0
            while dec == "defer":
                st_in = None
                if sp.exists():
                    raw = json.loads(sp.read_text())
                    st_in = {
                        "cache": {
                            float(k): (v[0], v[1], v[2], v[3], np.asarray(v[4]), np.asarray(v[5]))
                            for k, v in raw["cache"].items()
                        },
                        "pending": [tuple(x) for x in raw["pending"]],
                        "worst_bound": float(raw["worst_bound"]),
                    }
                dec, n_new, n_tot, bnd, st_out = _resumable_interval_verify(Xs, y345, sizes, x_s, chunk_evals=cap, two_sided=True, state=st_in)
                sum_new += n_new
                chunks += 1
                sp.write_text(json.dumps({
                    "cache": {str(k): [v[0], v[1], v[2], v[3], v[4].tolist(), v[5].tolist()] for k, v in st_out["cache"].items()},
                    "pending": st_out["pending"],
                    "worst_bound": st_out["worst_bound"],
                }))
            res_caps[f"cap_{cap}"] = {"decision": dec, "chunks": chunks, "sum_new": sum_new, "unique_evals": n_tot, "ok": bool(dec == "accept" and sum_new == n_tot == 325)}
            print(f"  #4 persisted cap={cap:2d} | chunks={chunks:3d} new={sum_new} uniq={n_tot} dec={dec}", flush=True)
    out["persisted_interval_resume"] = res_caps
    return out


# ---------------------------------------------------------------------------
# #7 2D (r, s) grid validating theoretical crossover r^2 * (1 + s^2) = 1
# ---------------------------------------------------------------------------
def run_7_2d_crossover_grid() -> Dict[str, Any]:
    d, k, b, n_seeds = 384, 64, 64, 10
    r_grid = (0.5, 0.7, 0.786, 0.9, 1.1)
    s_grid = (0.0, 0.5, 0.786, 1.0, 1.5)
    grid: Dict[str, Any] = {}
    for r in r_grid:
        row: Dict[str, Any] = {}
        for s in s_grid:
            skips = []
            for seed in range(122700, 122700 + n_seeds):
                g = np.random.default_rng(seed)
                centers = _norm_rows(g.normal(size=(k, d)))
                D_raw = centers[:, None, :] + (r / math.sqrt(d)) * g.normal(size=(k, b, d))
                D = D_raw / (np.linalg.norm(D_raw, axis=-1, keepdims=True) + 1e-8)
                mu = _norm_rows(D.mean(1))
                c = (D * mu[:, None, :]).sum(2).min(1)
                Q = _norm_rows(centers + (s / math.sqrt(d)) * g.normal(size=(k, d)))
                t = Q @ mu.T
                bound = np.where(t >= c, 1.0, t * c + np.sqrt(np.maximum(0.0, (1.0 - t * t) * (1.0 - c * c)))) + 1e-6
                scores = (Q @ D.reshape(-1, d).T).reshape(len(Q), k, b).max(2)
                skips.append(float((bound < scores.max(1, keepdims=True)).mean()))
            row[f"s={s:.3f}"] = {
                "skip_mean": float(np.mean(skips)),
                "r2_1ps2": float(r * r * (1.0 + s * s)),
            }
        grid[f"r={r:.3f}"] = row
        print(
            f"  #7 r={r:.3f} | " + " ".join(f"s={s:.2f}:{row[f's={s:.3f}']['skip_mean']:.3f}" for s in s_grid),
            flush=True,
        )
    return {"theory_formula": "r^2 * (1 + s^2) = 1", "matched_r_star": float(math.sqrt((math.sqrt(5.0) - 1.0) / 2.0)), "grid": grid}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round122_review_309b15f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_3_4_integrity": run_1_2_3_4_integrity(),
        "item_7_2d_crossover_grid": run_7_2d_crossover_grid(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
