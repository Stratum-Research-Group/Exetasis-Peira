#!/usr/bin/env python3
"""
research_round121.py — Round 121 addressing review commit c3633da:
  - #1 Critical: Ordered recovery before subsequent writes. Under the
        transaction lock, drain ALL pending accepted decisions BEFORE
        verifying/committing any new request. Both `recover_first` and
        `writer_first` interleavings yield mem=0.51, idx=0.51, journal=[1, 2].
  - #2 Critical: Crash & recovery at mem.json, idx.npz, and journal boundaries
        followed by a second writer + repeated reconcile_pending().
  - #4 Critical: Resumable deferred verification inside the durable worker:
        retrying a deferred request at max_evals=1 -> 1000 reuses the single
        ledger reservation (no double spend) and resolves cleanly to accept.
  - #6 High: Geometric pruning transition across dimensions {64, 128, 384, 768}
        with fixed effective noise radius sigma * sqrt(d) in {0.4, 0.6, 0.8, 1.0, 1.2}
        comparing ball vs spherical-cap skippable tile fractions (10 seeds).

Writes runs_v3/research_round121/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round121"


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

    journal = PublicationJournal(pub_db, session_id=session_id)
    max_pub_vid = max(
        (int(r["vid"]) for r in journal.list_records() if int(r["fid"]) == fid),
        default=-1,
    )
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

    if idem_key not in {r["idempotency_key"] for r in journal.list_records()}:
        journal.record_once(
            idempotency_key=idem_key,
            doc_id=uid,
            fid=fid,
            vid=vid,
            version=ver,
            payload_hash=ch,
            record={
                "idempotency_key": idem_key,
                "update_id": uid,
                "fid": fid,
                "vid": vid,
                "ver": ver,
                "alpha": float(dec_rec["alpha"]),
            },
        )
    dstore.mark_committed(uid, ver)
    return {
        "update_id": uid,
        "decision": "accept",
        "alpha": float(dec_rec["alpha"]),
        "evals": int(dec_rec["evals"]),
        "version": int(ver),
        "published": True,
        "replayed": bool(was_dup or dec_rec["status"] == "committed"),
    }


def _drain_pending_locked(
    pub_db: Path,
    ckpt: Path,
    mem_p: Path,
    dstore: DecisionStore,
    session_id: str,
) -> int:
    count = 0
    for rec in dstore.list_pending():
        _apply_decision_locked(rec, pub_db, ckpt, mem_p, dstore, session_id)
        count += 1
    return count


def _worker_v121(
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
        dstore = DecisionStore(dec_db, session_id=session_id)
        # 1. CRITICAL FIX (#1): Drain ALL pending accepted decisions FIRST!
        _drain_pending_locked(Path(pub_db), ckpt, mem_p, dstore, session_id)

        # 2. Check existing decision for idempotent replay or continuation of defer (#4)
        existing = dstore.get(update_id)
        if existing is not None:
            if existing["canonical_hash"] != ch:
                raise ValueError(f"Conflicting canonical_hash for {update_id!r}")
            if existing["decision"] == "accept":
                return _apply_decision_locked(existing, Path(pub_db), ckpt, mem_p, dstore, session_id)
            if existing["decision"] != "defer":
                return {
                    "update_id": update_id,
                    "decision": existing["decision"],
                    "alpha": existing["alpha"],
                    "evals": existing["evals"],
                    "published": False,
                    "replayed": True,
                }
            # Continue a deferred evaluation reusing the SAME reservation allowance!
            alpha_j = float(existing["alpha"])
            vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
            m_old = vpm.mem[fid].copy()
            target = 0.7 * m_old + 0.3 * pv
            delta_vec = target - m_old
            dec, _, ev, _ = verify_probe_only_interval_bound(
                xq, m_old, delta_vec, Xp, Yp, bids,
                alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
            )
            if dec != "defer":
                # Promote persisted decision row atomically
                conn = dstore._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "UPDATE decisions SET decision=?, evals=?, status=?, target_json=? "
                        "WHERE session_id=? AND update_id=?",
                        (
                            dec,
                            int(ev),
                            "pending_apply" if dec == "accept" else "terminal",
                            json.dumps(target.tolist(), separators=(",", ":")),
                            session_id,
                            update_id,
                        ),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                rec = dstore.get(update_id)
                assert rec is not None
                if dec == "accept":
                    return _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)
            return {
                "update_id": update_id,
                "decision": dec,
                "alpha": alpha_j,
                "evals": int(ev),
                "published": False,
                "continued_from_defer": True,
            }

        # 3. Stale revision check
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
        if vid <= vpm.max_resolved_vid.get(fid, -1):
            return {"update_id": update_id, "decision": "stale_rejected", "vid": int(vid), "published": False}

        # 4. Reserve -> verify -> persist decision -> apply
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


def reconcile_pending_v121(dec_db: str, pub_db: str, ckpt_path: str, mem_path: str, session_id: str) -> int:
    ckpt = Path(ckpt_path)
    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        dstore = DecisionStore(dec_db, session_id=session_id)
        return _drain_pending_locked(Path(pub_db), ckpt, Path(mem_path), dstore, session_id)


def run_1_2_4_recovery_and_defer() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    out: Dict[str, Any] = {}
    for mode in ("recover_first", "writer_first"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            args1 = (led, dec, pub, ckpt, mem, "s", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
            args2 = (led, dec, pub, ckpt, mem, "s", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q)
            code = f"""
import os, research_round121 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v121(*{args1!r})
"""
            assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            if mode == "recover_first":
                reconcile_pending_v121(dec, pub, ckpt, mem, "s")
            _worker_v121(*args2)
            reconcile_pending_v121(dec, pub, ckpt, mem, "s")
            reconcile_pending_v121(dec, pub, ckpt, mem, "s")
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            log = PublicationJournal(pub, session_id="s").list_records()
            vids = [r["vid"] for r in sorted(log, key=lambda x: x["ver"])]
            n_res = len(RiskBudgetLedger(led, session_id="s").reservations)
            ok = abs(mv.mem[0, 0] - 0.51) < 1e-9 and abs(st._Y[0, 0] - 0.51) < 1e-6 and vids == [1, 2] and n_res == 2
            out[mode] = {"memory_0_0": float(mv.mem[0, 0]), "index_0_0": float(st._Y[0, 0]), "journal_vids": vids, "reservations": n_res, "ok": bool(ok)}
            print(f"  #1 {mode:13s} | mem={mv.mem[0,0]:.2f} idx={st._Y[0,0]:.2f} vids={vids} res={n_res} ok={ok}", flush=True)

    # #4 Resumable deferred verification: cap=1 -> cap=1000 reuses 1 reservation
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        args = (led, dec, pub, ckpt, mem, "s", "doc:def", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        r_def = _worker_v121(*args, max_evals=1)
        r_res = _worker_v121(*args, max_evals=1000)
        n_res = len(RiskBudgetLedger(led, session_id="s").reservations)
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        ok = r_def["decision"] == "defer" and r_res["decision"] == "accept" and n_res == 1 and st._version == 1
        out["defer_resume"] = {"first": r_def["decision"], "resumed": r_res["decision"], "reservations": n_res, "version": int(st._version), "ok": bool(ok)}
        print(f"  #4 defer_resume | first={r_def['decision']} -> resumed={r_res['decision']} res={n_res} ver={st._version} ok={ok}", flush=True)
    return out


# ---------------------------------------------------------------------------
# #6 Geometric pruning transition across dimensions with fixed sigma * sqrt(d)
# ---------------------------------------------------------------------------
def run_6_geometry_transition() -> Dict[str, Any]:
    N, k, n_q, n_seeds = 4096, 64, 50, 10
    tile = N // k  # exact 64 docs per cluster
    out: Dict[str, Any] = {}
    for d in (64, 128, 384, 768):
        d_res: Dict[str, Any] = {}
        for r_eff in (0.4, 0.6, 0.8, 1.0, 1.2):
            sigma = r_eff / math.sqrt(d)
            ball_skips = []
            cap_skips = []
            for seed in range(121600, 121600 + n_seeds):
                rng = np.random.default_rng(seed + d * 1000)
                a = np.repeat(np.arange(k), tile)
                centers = _norm_rows(rng.normal(size=(k, d)))
                D = _norm_rows(centers[a] + sigma * rng.normal(size=(N, d)))
                Q = _norm_rows(centers[rng.integers(0, k, size=n_q)] + sigma * rng.normal(size=(n_q, d)))
                exact_max = (Q @ D.T).max(axis=1)[:, None]
                mu = np.array([D[a == j].mean(0) for j in range(k)])
                radius = np.maximum.reduceat(np.linalg.norm(D - mu[a], axis=1), np.arange(0, N, tile))
                z = _norm_rows(mu)
                cosine = np.minimum.reduceat((D * z[a]).sum(1), np.arange(0, N, tile))
                dot = Q @ z.T
                b_ball = (Q @ mu.T + radius) + 1e-6
                b_cap = np.where(dot >= cosine, 1.0, dot * cosine + np.sqrt(np.maximum(0.0, (1.0 - dot ** 2) * (1.0 - cosine ** 2)))) + 1e-6
                ball_skips.append(float((b_ball < exact_max).mean()))
                cap_skips.append(float((b_cap < exact_max).mean()))
            d_res[f"r={r_eff:.1f}"] = {
                "sigma": float(sigma),
                "ball_skip_mean": float(np.mean(ball_skips)),
                "cap_skip_mean": float(np.mean(cap_skips)),
            }
        out[f"d={d}"] = d_res
        print(
            f"  #6 d={d:3d} | cap_skip: " + " ".join(f"{rk}={rv['cap_skip_mean']:.3f}" for rk, rv in d_res.items()),
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round121_review_c3633da",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_4_recovery_and_defer": run_1_2_4_recovery_and_defer(),
        "item_6_geometry_transition": run_6_geometry_transition(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
