#!/usr/bin/env python3
"""
research_round119.py — Round 119 addressing Critical items #1–#4 (plus #5)
from review commit 2b5c73e:
  - #1 Durable decision persistence: persist accepted target, canonical hash,
        and alpha BEFORE mutating memory/index; replay after mem.json crash,
        idx.npz crash, and normal completion returns identical response,
        1 reservation, 1 version, 1 journal row.
  - #2 Stale revision protection: check DecisionStore first and enforce
        per-fact revision watermark under cross-process lock BEFORE reserving
        or verifying new requests; zero stale publications on [v2, v1] and
        shuffled [v5, v2, v4, v1, v3] with duplicates.
  - #3 Autonomous crash recovery: reconcile_pending() finishes interrupted
        writes BEFORE serving reads with zero client retries.
  - #4 Canonical request identity: derive canonical SHA-256 hash inside the
        worker from typed inputs; varying any of 8 fields under a reused
        update_id raises ValueError before mutation.
  - #5 Multi-process contention: 2 and 8 concurrent OS workers publishing
        disjoint rows survive at distinct versions 1..N with zero lost keys.

Writes runs_v3/research_round119/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import RollingIndexMigrator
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round119"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _apply_decision_locked(
    dec_rec: Dict[str, Any],
    pub_db: Path,
    ckpt: Path,
    mem_p: Path,
    dstore: DecisionStore,
    session_id: str,
) -> Dict[str, Any]:
    """Idempotently apply an already-persisted accepted decision (caller holds tx lock)."""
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
        # Ensure exact committed target from the durable decision record
        vpm.mem[fid] = tgt
        tmp = mem_p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(vpm.save_state()))
        os.replace(tmp, mem_p)

    store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
    ver, was_dup = store.publish_batch_idempotent(
        np.array([fid], dtype=np.int64),
        tgt.astype(np.float32)[None, :],
        idempotency_key=idem_key,
        payload_hash=ch,
    )
    if not was_dup:
        store.save_checkpoint(ckpt)

    journal = PublicationJournal(pub_db, session_id=session_id)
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


def _safe_worker(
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
        # 1. Check existing decision FIRST (idempotent replay & conflict guard)
        existing = dstore.get(update_id)
        if existing is not None:
            if existing["canonical_hash"] != ch:
                raise ValueError(
                    f"Conflicting canonical request for {update_id!r}: "
                    f"{existing['canonical_hash'][:12]} != {ch[:12]}"
                )
            if existing["decision"] == "accept":
                return _apply_decision_locked(existing, Path(pub_db), ckpt, mem_p, dstore, session_id)
            return {
                "update_id": update_id,
                "decision": existing["decision"],
                "alpha": existing["alpha"],
                "evals": existing["evals"],
                "published": False,
                "replayed": True,
            }

        # 2. Enforce per-fact revision watermark BEFORE reserving or verifying
        if mem_p.exists():
            vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
        else:
            vpm = VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
        if vid <= vpm.max_resolved_vid.get(fid, -1):
            return {
                "update_id": update_id,
                "decision": "stale_rejected",
                "vid": int(vid),
                "max_resolved_vid": int(vpm.max_resolved_vid.get(fid, -1)),
                "published": False,
            }

        # 3. Reserve alpha BEFORE evaluating exact committed delta
        ledger = RiskBudgetLedger(led_db, session_id=session_id)
        _, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=ch)
        m_old = vpm.mem[fid].copy()
        target = 0.7 * m_old + 0.3 * pv
        delta_vec = target - m_old
        dec, _, ev, _ = verify_probe_only_interval_bound(
            xq, m_old, delta_vec, Xp, Yp, bids,
            alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
        )

        # 4. Persist durable decision BEFORE mutating memory or index
        rec = dstore.put_decision(update_id, ch, fid, vid, dec, alpha_j, ev, pv, target)
        if dec != "accept":
            return {
                "update_id": update_id,
                "decision": dec,
                "alpha": float(alpha_j),
                "evals": int(ev),
                "published": False,
                "replayed": False,
            }
        return _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)


def reconcile_pending(
    dec_db: str,
    pub_db: str,
    ckpt_path: str,
    mem_path: str,
    session_id: str,
) -> int:
    """Autonomous startup recovery reconciling all pending accepted decisions."""
    ckpt = Path(ckpt_path)
    mem_p = Path(mem_path)
    reconciled = 0
    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        dstore = DecisionStore(dec_db, session_id=session_id)
        for rec in dstore.list_pending():
            _apply_decision_locked(rec, Path(pub_db), ckpt, mem_p, dstore, session_id)
            reconciled += 1
    return reconciled


def _init_ckpt(path: Path) -> None:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((16, 4), dtype=np.float32)
    ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(16, dtype=bool)).save_checkpoint(path)


def run_1_durable_decision_and_3_recovery() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    q = [1.0, 0.0, 0.0, 0.0]
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.3 * X
    bids = np.repeat(np.arange(8), 2).tolist()

    for cut in ("mem.json", "idx.npz", "normal"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
            _init_ckpt(ckpt)
            worker_code = """
import os, sys, json, research_round119 as r
cut = sys.argv[1]
orig = os.replace
def rep(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith(cut):
        os._exit(73)
os.replace = rep
import numpy as np
q = [1., 0., 0., 0.]
X = np.eye(4)[np.repeat(np.arange(8) % 4, 2)]
Y = 0.3 * X
print(json.dumps(r._safe_worker('led.db', 'dec.db', 'pub.db', 'idx.npz', 'mem.json', 's', 'doc:v1', 0, 1, q, X.tolist(), Y.tolist(), np.repeat(np.arange(8), 2).tolist(), q)))
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            p0 = subprocess.run([sys.executable, "-B", "-c", worker_code, cut], cwd=root, env=env, stdout=subprocess.PIPE, text=True)
            assert p0.returncode == (73 if cut != "normal" else 0)
            r1 = _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
            r2 = _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(mem.read_text()))
            jnl = PublicationJournal(pub, session_id="s").list_records()
            n_res = len(RiskBudgetLedger(led, session_id="s").reservations)
            ok = (
                r1["decision"] == "accept"
                and r2["decision"] == "accept"
                and abs(mv.mem[0, 0] - 0.3) < 1e-9
                and abs(st._Y[0, 0] - 0.3) < 1e-6
                and st._version == 1
                and len(jnl) == 1
                and n_res == 1
            )
            out[cut] = {
                "first_rc": int(p0.returncode),
                "retry1_decision": r1["decision"],
                "retry2_decision": r2["decision"],
                "memory_0_0": float(mv.mem[0, 0]),
                "index_0_0": float(st._Y[0, 0]),
                "version": int(st._version),
                "journal_records": int(len(jnl)),
                "reservations": int(n_res),
                "ok": bool(ok),
            }
            print(f"  #1 cut={cut:8s} | ver={st._version} jnl={len(jnl)} res={n_res} mem={mv.mem[0,0]:.1f} idx={st._Y[0,0]:.1f} ok={ok}", flush=True)

    # #3 Autonomous startup recovery WITHOUT client retries
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dec, pub, ckpt, mem = root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt(ckpt)
        worker_code = """
import os, numpy as np, research_round119 as r
orig = os.replace
def rep(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'):
        os._exit(73)
os.replace = rep
q = [1., 0., 0., 0.]
X = np.eye(4)[np.repeat(np.arange(8) % 4, 2)]
Y = 0.3 * X
r._safe_worker('led.db', 'dec.db', 'pub.db', 'idx.npz', 'mem.json', 's', 'doc:v1', 0, 1, q, X.tolist(), Y.tolist(), np.repeat(np.arange(8), 2).tolist(), q)
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        p0 = subprocess.run([sys.executable, "-B", "-c", worker_code], cwd=root, env=env)
        assert p0.returncode == 73
        n_rec = reconcile_pending(str(dec), str(pub), str(ckpt), str(mem), "s")
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(mem.read_text()))
        jnl = PublicationJournal(pub, session_id="s").list_records()
        out["autonomous_recovery"] = {
            "reconciled_count": int(n_rec),
            "memory_0_0": float(mv.mem[0, 0]),
            "index_0_0": float(st._Y[0, 0]),
            "version": int(st._version),
            "journal_records": int(len(jnl)),
            "pending_after": int(len(DecisionStore(dec, session_id="s").list_pending())),
            "ok": bool(n_rec == 1 and st._version == 1 and len(jnl) == 1 and abs(st._Y[0, 0] - 0.3) < 1e-6),
        }
        print(f"  #3 auto_recover | reconciled={n_rec} ver={st._version} jnl={len(jnl)} pending={out['autonomous_recovery']['pending_after']}", flush=True)
    return out


def run_2_stale_revisions() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt(ckpt)
        q = [1.0, 0.0, 0.0, 0.0]
        X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        Y = 0.8 * X
        bids = np.repeat(np.arange(8), 2).tolist()
        r_v2 = _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q)
        r_v1 = _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        vids = [r["vid"] for r in PublicationJournal(pub, session_id="s").list_records()]
        # Shuffled v5, v2, v4, v1, v3 with duplicates on fact 1
        seq = [5, 2, 4, 5, 1, 3, 2]
        res_seq = []
        for v_i in seq:
            qv = [0.0, 1.0, 0.0, 0.0]
            res_seq.append(
                _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", f"f1:v{v_i}", 1, v_i, qv, X.tolist(), Y.tolist(), bids, qv)["decision"]
            )
        f1_vids = [r["vid"] for r in PublicationJournal(pub, session_id="s").list_records() if r["fid"] == 1]
        ok = (vids == [2] and r_v1["decision"] == "stale_rejected" and f1_vids == [5])
        print(f"  #2 v2->v1 vids={vids} v1={r_v1['decision']} | shuffled f1_vids={f1_vids} ok={ok}", flush=True)
        return {
            "v2_decision": r_v2["decision"],
            "v1_decision": r_v1["decision"],
            "journal_vids_fact0": vids,
            "shuffled_order": seq,
            "shuffled_decisions": res_seq,
            "journal_vids_fact1": f1_vids,
            "ok": bool(ok),
        }


def run_4_canonical_identity() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt(ckpt)
        q = [1.0, 0.0, 0.0, 0.0]
        X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        Y = 0.8 * X
        bids = np.repeat(np.arange(8), 2).tolist()
        _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s", "u1", 0, 1, q, X.tolist(), Y.tolist(), bids, q, "pol_v1")

        mutations = {
            "fid": dict(fid=1),
            "vid": dict(vid=2),
            "prop_vec": dict(prop_vec=[0.9, 0.0, 0.0, 0.0]),
            "X_probe": dict(X_probe=(X * 1.01).tolist()),
            "Y_probe": dict(Y_probe=(Y * 1.01).tolist()),
            "batch_ids": dict(batch_ids=[0] * 16),
            "x_query": dict(x_query=[0.0, 1.0, 0.0, 0.0]),
            "policy": dict(policy="pol_v2"),
        }
        rejected = 0
        for name, kw in mutations.items():
            base = dict(
                led_db=str(led), dec_db=str(dec), pub_db=str(pub), ckpt_path=str(ckpt), mem_path=str(mem),
                session_id="s", update_id="u1", fid=0, vid=1, prop_vec=q,
                X_probe=X.tolist(), Y_probe=Y.tolist(), batch_ids=bids, x_query=q, policy="pol_v1",
            )
            base.update(kw)
            try:
                _safe_worker(**base)
            except ValueError:
                rejected += 1
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        print(f"  #4 canonical conflicts rejected={rejected}/{len(mutations)} | ver={st._version}", flush=True)
        return {"fields_tested": len(mutations), "conflicts_rejected": rejected, "index_version": int(st._version), "ok": bool(rejected == len(mutations) and st._version == 1)}


def run_5_multiprocess_contention() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    for n_workers in (2, 8):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
            _init_ckpt(ckpt)
            t0 = time.perf_counter()
            procs = []
            for i in range(n_workers):
                qv = [0.0, 0.0, 0.0, 0.0]
                qv[i % 4] = 1.0
                args = (str(led), str(dec), str(pub), str(ckpt), str(mem), "s119", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
                env = dict(os.environ)
                env["PYTHONPATH"] = str(REPO_ROOT)
                code = f"import json, research_round119 as r; print(json.dumps(r._safe_worker(*{args!r})))"
                procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, text=True))
            results = [json.loads(p.communicate(timeout=30)[0].strip()) for p in procs]
            assert all(p.returncode == 0 for p in procs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            jnl = PublicationJournal(pub, session_id="s119").list_records()
            n_acc = sum(1 for r in results if r["decision"] == "accept")
            vers = sorted(r["ver"] for r in jnl)
            ok = (st._version == n_acc and len(jnl) == n_acc and vers == list(range(1, n_acc + 1)))
            out[f"workers_{n_workers}"] = {
                "accepted": n_acc,
                "index_version": int(st._version),
                "journal_versions": vers,
                "wall_ms": float(dt_ms),
                "ok": bool(ok),
            }
            print(f"  #5 workers={n_workers} | acc={n_acc} ver={st._version} vers={vers} wall={dt_ms:.1f}ms ok={ok}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round119_review_2b5c73e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_and_3_durable_decision_and_recovery": run_1_durable_decision_and_3_recovery(),
        "item_2_stale_revisions": run_2_stale_revisions(),
        "item_4_canonical_identity": run_4_canonical_identity(),
        "item_5_multiprocess_contention": run_5_multiprocess_contention(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
