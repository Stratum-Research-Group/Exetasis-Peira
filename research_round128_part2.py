#!/usr/bin/env python3
"""
research_round128_part2.py — Completes remaining Round 128 Critical items
(#2, #3) from review commit c1cd9e1:
  - #2 Critical: Waiting second writer ALREADY spawned and contending behind
        the lock before writer 1 crashes (post_mem_replace, post_idx_replace),
        followed by double recovery of writer 1 and full serial equivalence
        check (index, memory, journal, ledger spend, pending decisions).
  - #3 Critical: Multi-reader (3 concurrent snapshot readers) + delayed stale
        retry / superseded proposal on the 102-write stream, asserting serially
        exact score matrices, recording p99 wait ms, max stall ms, distinct
        generations, and zero reader errors.

Writes runs_v3/research_round128_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round128_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_2_waiting_writer_tx_boundaries() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    with tempfile.TemporaryDirectory() as td_ref:
        rr = Path(td_ref)
        led_r, dec_r, pub_r, ck_r, mem_r = [str(rr / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck_r), n_rows=8)
        Path(mem_r).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
        _worker_v124(led_r, dec_r, pub_r, ck_r, mem_r, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        _worker_v124(led_r, dec_r, pub_r, ck_r, mem_r, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
        ref_Y = ImmutableIndexStoreV2.load_checkpoint(ck_r)._Y.copy()
        ref_M = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_r).read_text())).mem.copy()
        ref_J = PublicationJournal(pub_r, session_id="S").list_records()
        ref_S = float(RiskBudgetLedger(led_r, session_id="S").total_spent)
        ref_V = int(ImmutableIndexStoreV2.load_checkpoint(ck_r)._version)

    cases: Dict[str, Any] = {}
    all_ok = True
    for name, hook in (
        ("post_mem_replace", "if str(dst).endswith('mem.json'): os._exit(73)"),
        ("post_idx_replace", "if str(dst).endswith('idx.npz'): os._exit(73)"),
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
            a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            a2 = (led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            code1 = f"""
import os, time, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith({'mem.json' if 'mem' in name else 'idx.npz'!r}):
        time.sleep(0.05)
        os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
            code2 = f"import research_round124 as r; r._worker_v124(*{a2!r})"
            p1 = subprocess.Popen([sys.executable, "-B", "-c", code1], env=env)
            time.sleep(0.01)
            # Second writer spawned BEFORE writer 1 exits (contends behind lock)
            p2 = subprocess.Popen([sys.executable, "-B", "-c", code2], env=env)
            rc1 = p1.wait(timeout=30)
            rc2 = p2.wait(timeout=30)
            # Double recovery of writer 1
            _worker_v124(*a1)
            _worker_v124(*a1)
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
            pend = len(DecisionStore(dec, session_id="S").list_pending())
            ok = (
                rc1 == 73 and rc2 == 0
                and np.array_equal(st._Y, ref_Y) and np.array_equal(mv.mem, ref_M)
                and jnl == ref_J and int(st._version) == ref_V == 2
                and abs(spent - ref_S) < 1e-12 and pend == 0
            )
            all_ok = all_ok and ok
            cases[name] = {
                "rc1": rc1, "rc2": rc2,
                "index_equal": bool(np.array_equal(st._Y, ref_Y)),
                "memory_equal": bool(np.array_equal(mv.mem, ref_M)),
                "journal_equal": bool(jnl == ref_J),
                "version": int(st._version),
                "ledger_spent_equal": bool(abs(spent - ref_S) < 1e-12),
                "pending_after": pend,
                "ok": bool(ok),
            }
            print(f"  #2 {name} | rc1={rc1} rc2={rc2} ok={ok} ver={st._version} pend={pend}", flush=True)
    return {"cases": cases, "ok": bool(all_ok)}


def run_3_multi_reader_and_stale_correction() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt), n_rows=105)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))

        stop = threading.Event()
        q_mat = np.eye(4, dtype=np.float32)
        n_readers = 3
        counts = [0] * n_readers
        errs = [0] * n_readers
        gens = [set() for _ in range(n_readers)]
        waits: List[List[float]] = [[] for _ in range(n_readers)]

        def _reader(rid: int):
            while not stop.is_set():
                t0 = time.perf_counter()
                try:
                    s = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                    ver, score = s.snapshot_and_score(q_mat, calibrated=False)
                    assert 0 <= ver <= 102
                    expected = np.zeros((4, 105), dtype=np.float32)
                    if ver >= 1:
                        expected[0, 0] = 0.3 if ver == 1 else 0.51
                    for j in range(2, ver):
                        expected[j % 4, j] = 0.3
                    assert np.array_equal(score, expected), f"ver={ver} mismatch"
                    gens[rid].add(int(ver))
                    counts[rid] += 1
                except Exception:
                    errs[rid] += 1
                waits[rid].append((time.perf_counter() - t0) * 1000.0)

        threads = [threading.Thread(target=_reader, args=(i,), daemon=True) for i in range(n_readers)]
        for t in threads:
            t.start()

        _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
        # Delayed stale retry of superseded f0:v1 midway through stream
        for i in range(2, 102):
            if i == 50:
                _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            qv = [0., 0., 0., 0.]
            qv[i % 4] = 1.0
            _worker_v124(led, dec, pub, ckpt, mem, "S", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
        # Late stale retry after stream completes
        _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)

        stop.set()
        for t in threads:
            t.join(timeout=5)

        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        pend = len(DecisionStore(dec, session_id="S").list_pending())
        all_w = [w for wl in waits for w in wl]
        p99_ms = float(np.percentile(all_w, 99))
        max_ms = float(np.max(all_w))
        ok = (
            sum(errs) == 0 and all(c > 0 for c in counts)
            and int(st._version) == 102 and abs(float(mv.mem[0, 0]) - 0.51) < 1e-12
            and float(st._Y[0, 0]) == float(np.float32(0.51)) and pend == 0
        )
        print(
            f"  #3 3-reader + stale retries | ok={ok} counts={counts} gens={[len(g) for g in gens]} "
            f"errs={errs} p99={p99_ms:.2f}ms max={max_ms:.2f}ms",
            flush=True,
        )
        return {
            "n_readers": n_readers,
            "reader_counts": counts,
            "distinct_generations": [len(g) for g in gens],
            "reader_errors": errs,
            "wait_p99_ms": p99_ms,
            "max_stall_ms": max_ms,
            "final_version": int(st._version),
            "fact0_mem": float(mv.mem[0, 0]),
            "fact0_index": float(st._Y[0, 0]),
            "pending_after": pend,
            "ok": bool(ok),
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round128_part2_review_c1cd9e1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_2_waiting_writer_tx_boundaries": run_2_waiting_writer_tx_boundaries(),
        "item_3_multi_reader_and_stale_correction": run_3_multi_reader_and_stale_correction(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
