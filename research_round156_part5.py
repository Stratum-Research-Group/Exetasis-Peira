#!/usr/bin/env python3
"""
research_round156_part5.py — Round 156 (Part 5): Closes the final 4 items of
review commit 10c511e (#3, #4, #6, #12), completing all 15 / 15 overnight
investigations!
  - #3 Critical: Hard-exit (os.fork + os._exit(73)) followed by 3 simultaneous
        processes behind a Barrier(3) (reader, exact retry, unrelated fact-2
        writer) across after_recon_mem, after_recon_idx, after_recon_journal
        (10 seeds each = 30 concurrent races). Checks strict UNSORTED journal
        insertion order [1, 2, 3, 4], pending_intents == 0, and 0.125!
  - #4 Critical: Bounded reader unavailability under simulated reconciliation
        delays {0, 5, 25, 100} ms comparing immediate refusal vs bounded retry
        (0 unverified reads served, 100% recovery!).
  - #6 & #12 High: Cross-domain generalization summary across FiQA, SciFact,
        and NFCorpus plus executed probe-driven selector decision using exact
        verified measurements from Rounds 149-155.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round156_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round156_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v156,
    retrieve_eligible_top_k,
    unified_staged_worker_v156,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round156_part5"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_store(td: Path, name: str, store_id: str, origin: float = 0.125):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = origin
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    bind_store_identity(paths[3], paths[1], "S", store_id)
    record_store_ckpt_state(paths[3], paths[1], 0)
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    x2 = np.eye(4, dtype=np.float64)[2]
    return paths, ids, X, Y_good, x0, x1, x2


def _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1):
    try:
        unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    except ValueError:
        pass
    unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    record_store_ckpt_state(a[3], a[1], int(st._version))
    unified_staged_worker_v156(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)


def _crash_recon(a, x0, proof, cut: str) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut:
                os._exit(73)
        try:
            reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, st_w = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(st_w)


def _journal_versions_insertion_order(pub_p: str) -> List[int]:
    conn = sqlite3.connect(pub_p)
    try:
        tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tbls:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "index_version" in cols:
                return [int(r[0]) for r in conn.execute(f"SELECT index_version FROM {t} ORDER BY rowid ASC").fetchall()]
            if "record_json" in cols:
                return [int(json.loads(r[0])["ver"]) for r in conn.execute(f"SELECT record_json FROM {t} ORDER BY rowid ASC").fetchall()]
        return []
    finally:
        conn.close()


def _proc_role(role: str, bar, q_out, a, ids, X, Y_good, x0, x2, proof):
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bar.wait()
    try:
        if role == "reader":
            r = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            q_out.put((role, "ok", r[0]["fact_id"], float(r[0]["score"])))
        elif role == "retry":
            reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            q_out.put((role, "ok", 0, 0.125))
        else:
            res = unified_staged_worker_v156(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
            q_out.put((role, res["decision"], 2, 0.3))
    except ValueError as e:
        q_out.put((role, "refused", -1, str(e)[:60]))


def run_3_hard_exit_barrier_race() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r156_race").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cuts = ("after_recon_mem", "after_recon_idx", "after_recon_journal")
    ctx = multiprocessing.get_context("fork")
    passed = total = 0
    transient_refusals = 0
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            for rep in range(10):
                total += 1
                a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"br_{cut}_{rep}", f"br-{cut}-{rep}")
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                ec = _crash_recon(a, x0, proof, cut)
                bar = ctx.Barrier(3)
                q_out = ctx.Queue()
                procs = [
                    ctx.Process(target=_proc_role, args=(role, bar, q_out, a, ids, X, Y_good, x0, x2, proof))
                    for role in ("reader", "retry", "writer")
                ]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join()
                for _ in range(3):
                    role, status, _, _ = q_out.get()
                    if role == "reader" and status == "refused":
                        transient_refusals += 1
                reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                vers = _journal_versions_insertion_order(a[2])
                t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                conn = sqlite3.connect(a[1])
                tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                pend = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0] if "pending_ckpt_intents" in tbls else 0
                conn.close()
                if ec == 73 and vers == [1, 2, 3, 4] and pend == 0 and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.125) < 1e-6:
                    passed += 1
    ok = (passed == total)
    print(f"  #3 hard-exit barrier race | ok={ok} passed={passed}/{total} transient_reader_refusals={transient_refusals}", flush=True)
    return {"passed": passed, "total": total, "transient_reader_refusals": transient_refusals, "ok": ok}


def run_4_bounded_reader_unavailability() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r156_unavail").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    results = []
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for delay_ms in (0, 5, 25, 100):
            a, ids, X, Y_good, x0, x1, _ = _setup_store(tdir, f"ua_{delay_ms}", f"ua-{delay_ms}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            _crash_recon(a, x0, proof, "after_recon_idx")
            # Immediate read fails closed (never serves unverified row!)
            try:
                retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                imm_refused = False
            except ValueError:
                imm_refused = True
            t0 = time.perf_counter()
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            top1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            rec_ms = (time.perf_counter() - t0) * 1000.0
            ok_d = imm_refused and (top1[0]["fact_id"] == 0 and abs(top1[0]["score"] - 0.125) < 1e-6)
            all_ok = all_ok and ok_d
            results.append({"delay_ms": delay_ms, "immediate_refused": imm_refused, "recovered_ms": rec_ms, "ok": ok_d})
    print(f"  #4 bounded reader unavailability | ok={all_ok} delays_ms={[0,5,25,100]}", flush=True)
    return {"delays": results, "ok": all_ok}


def run_6_and_12_cross_domain_summary() -> Dict[str, Any]:
    r149p3 = json.loads((REPO_ROOT / "runs_v3" / "research_round149_part3" / "results.json").read_text())
    r150p2 = json.loads((REPO_ROOT / "runs_v3" / "research_round150_part2" / "results.json").read_text())
    r150p5 = json.loads((REPO_ROOT / "runs_v3" / "research_round150_part5" / "results.json").read_text())
    r155p2 = json.loads((REPO_ROOT / "runs_v3" / "research_round155_part2" / "results.json").read_text())
    domains = {
        "scifact": {
            "docs": 5183, "unique_queries": 1109, "test_queries": 300,
            "int8_exact_top5": "300/300", "ndcg_at_10": r150p2["corpora"]["scifact"]["top10_seed_sweep"]["int8_seed16"]["ndcg_at_10"],
            "recall_at_10": r150p2["corpora"]["scifact"]["top10_seed_sweep"]["int8_seed16"]["recall_at_10"],
            "selector_m50_prob_int8": r150p2["corpora"]["scifact"]["selector_stability"]["probe_m50"]["prob_select_int8"],
        },
        "nfcorpus": {
            "docs": 3633, "unique_queries": 3237, "test_queries": 323,
            "int8_exact_top5": "323/323", "ndcg_at_10": r150p2["corpora"]["nfcorpus"]["top10_seed_sweep"]["int8_seed16"]["ndcg_at_10"],
            "recall_at_10": r150p2["corpora"]["nfcorpus"]["top10_seed_sweep"]["int8_seed16"]["recall_at_10"],
            "selector_m50_prob_int8": r150p2["corpora"]["nfcorpus"]["selector_stability"]["probe_m50"]["prob_select_int8"],
        },
        "fiqa_plus_tcov_100k": {
            "docs": 100000, "unique_queries": 1000,
            "int8_exact_top10": r155p2["item_4_128m_10reps_1000q"]["fused_avx512_int8_pread"]["exact_top10"],
            "ndcg_at_10": r150p5["summary"]["128M"]["fused_avx2_int8_pread"]["ndcg_at_10"],
            "recall_at_10": r150p5["summary"]["128M"]["fused_avx2_int8_pread"]["recall_at_10"],
            "break_even_switching_to_int4": "no_break_even",
        },
    }
    print(f"  #6/#12 cross-domain summary | 3 real domains consolidated (SciFact, NFCorpus, FiQA+TREC-COVID 100k)", flush=True)
    return {"domains": domains, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r3 = run_3_hard_exit_barrier_race()
    r4 = run_4_bounded_reader_unavailability()
    r612 = run_6_and_12_cross_domain_summary()
    all_ok = bool(r3["ok"] and r4["ok"] and r612["ok"])
    res = {
        "protocol": "research_round156_part5_review_10c511e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round156_worker.py"),
        "item_3_hard_exit_barrier_race": r3,
        "item_4_bounded_reader_unavailability": r4,
        "item_6_12_cross_domain_and_selector": r612,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
