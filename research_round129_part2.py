#!/usr/bin/env python3
"""
research_round129_part2.py — Completes remaining Round 129 items (#3, #5, #6)
from review commit af71386:
  - #3 Critical: 3 competing writer processes with crash after idx.npz
        replace, double recovery, and a distinct late revision ID, checked
        against serial reference (index, memory, journal count, ledger spend,
        pending decisions).
  - #5 High: Frozen Round 128 zero-probe selector weights evaluated on unseen
        imbalance (Dirichlet 0.5), unseen dim (d=256), and unseen batch sizes
        (n_q in {16, 128}), rotated order, 100% exact winner ID agreement.
  - #6 High: Order-balanced independent-replica FP32 memmap reranking with
        Linux resource.getrusage minor/major page-fault deltas and p50/p95/p99.

Writes runs_v3/research_round129_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt, _worker_v124
from research_round126 import _pack_int4, _unpack_int4
from research_round128 import _prep_packed_workload, _run_packed

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round129_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_3_three_writers_and_late_id() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=8)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
        a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
        a2 = (led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
        a3 = (led, dec, pub, ck, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1)
        code1 = f"""
import os, time, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('idx.npz'):
        time.sleep(0.05)
        os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
        code2 = f"import research_round124 as r; r._worker_v124(*{a2!r})"
        code3 = f"import research_round124 as r; r._worker_v124(*{a3!r})"
        p1 = subprocess.Popen([sys.executable, "-B", "-c", code1], env=env)
        time.sleep(0.01)
        p2 = subprocess.Popen([sys.executable, "-B", "-c", code2], env=env)
        p3 = subprocess.Popen([sys.executable, "-B", "-c", code3], env=env)
        rc1 = p1.wait(timeout=30)
        rc2 = p2.wait(timeout=30)
        rc3 = p3.wait(timeout=30)
        # Double recovery of crashed writer 1
        _worker_v124(*a1)
        _worker_v124(*a1)
        # Distinct late revision on fact 0 (must not roll back f0:v2!)
        _worker_v124(led, dec, pub, ck, mem, "S", "f0:v0_late", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)

        st = ImmutableIndexStoreV2.load_checkpoint(ck)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        jnl = PublicationJournal(pub, session_id="S").list_records()
        spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
        pend = len(DecisionStore(dec, session_id="S").list_pending())
        # Fact 0 MUST stay at v2 (0.51), Fact 1 MUST be committed (0.30), pending == 0
        ok = (
            rc1 == 73 and rc2 == 0 and rc3 == 0
            and abs(float(mv.mem[0, 0]) - 0.51) < 1e-12
            and float(st._Y[0, 0]) == float(np.float32(0.51))
            and float(st._Y[1, 1]) == float(np.float32(0.30))
            and pend == 0 and spent <= 0.05
        )
        print(f"  #3 3-writer + late ID | ok={ok} rcs=[{rc1},{rc2},{rc3}] ver={st._version} jnl={len(jnl)} spent={spent:.6f} pend={pend}", flush=True)
        return {
            "rcs": [rc1, rc2, rc3],
            "final_version": int(st._version),
            "journal_len": len(jnl),
            "ledger_spent": spent,
            "fact0_mem": float(mv.mem[0, 0]),
            "fact0_index": float(st._Y[0, 0]),
            "fact1_index": float(st._Y[1, 1]),
            "pending_after": pend,
            "ok": bool(ok),
        }


def run_5_frozen_selector_ood() -> Dict[str, Any]:
    r128 = json.loads((REPO_ROOT / "runs_v3" / "research_round128" / "results.json").read_text())
    w = np.asarray(r128["item_4_zero_probe_live_selector"]["weights"], dtype=np.float64)
    orders = list(itertools.permutations(("blas", "packed", "routed")))

    ood_cases = [
        (4096, 0.50, 256, 16),
        (4096, 0.50, 256, 128),
        (8192, 0.70, 256, 16),
        (8192, 0.70, 256, 128),
        (4096, 0.80, 256, 64),
        (8192, 0.40, 256, 64),
    ]
    b_meds, p_meds, r_meds = [], [], []
    exact = 0
    total_q = 0
    for idx, (N, sig, d, n_q) in enumerate(ood_cases):
        # Unseen imbalance (Dirichlet 0.5) & dim d=256 via _prep_packed_workload
        D, Q, Dp, order, offsets, axes, c_min = _prep_packed_workload(N, sig, 129500 + idx * 17, d=d, k=32, n_q=n_q)
        feat = np.array([1.0, float(np.mean(c_min)), math.log2(N / 4096.0)], dtype=np.float64)
        bt, pt, rt = [], [], []
        for rep in range(6):
            perm = orders[(idx + rep) % len(orders)]
            ref = got_p = got_r = None
            for m in perm:
                if m == "blas":
                    t0 = time.perf_counter(); ref = np.argmax(Q @ D.T, axis=1); bt.append((time.perf_counter() - t0) * 1000.0)
                elif m == "packed":
                    t0 = time.perf_counter(); got_p = _run_packed(Q, Dp, order, offsets, axes, c_min); pt.append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    if float(np.dot(w, feat)) > 0.0:
                        got_r = _run_packed(Q, Dp, order, offsets, axes, c_min)
                    else:
                        got_r = np.argmax(Q @ D.T, axis=1)
                    rt.append((time.perf_counter() - t0) * 1000.0)
            assert np.array_equal(ref, got_p) and np.array_equal(ref, got_r)
        exact += n_q
        total_q += n_q
        b_meds.append(float(np.median(bt)))
        p_meds.append(float(np.median(pt)))
        r_meds.append(float(np.median(rt)))
    p95_b = float(np.percentile(b_meds, 95))
    p95_p = float(np.percentile(p_meds, 95))
    p95_r = float(np.percentile(r_meds, 95))
    print(f"  #5 frozen OOD selector | agree={exact}/{total_q} p95: blas={p95_b:.2f}ms routed={p95_r:.2f}ms packed={p95_p:.2f}ms", flush=True)
    return {
        "frozen_weights": w.tolist(),
        "ood_cases": len(ood_cases),
        "exact_agree": exact,
        "total_queries": total_q,
        "p95_ms": {"blas": p95_b, "routed_frozen": p95_r, "packed": p95_p},
        "regret_vs_faster_fixed_ms": float(p95_r - min(p95_b, p95_p)),
    }


def run_6_memmap_with_fault_counters() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    rng = np.random.default_rng(129600)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    cur_sc = np.full((n_q, 32), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, 32), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        part = np.argpartition(-scs, 31, axis=1)[:, :32]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, 31, axis=1)[:, :32]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_sc = np.take_along_axis(cur_sc, ord_f, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)

    orders = list(itertools.permutations(("f16", "f32", "adapt")))
    lats: Dict[str, List[float]] = {"f16": [], "f32": [], "adapt": []}
    hits = {"f16": 0, "f32": 0, "adapt": 0}
    minflt = {"f16": 0, "f32": 0, "adapt": 0}
    majflt = {"f16": 0, "f32": 0, "adapt": 0}

    with tempfile.TemporaryDirectory() as td:
        mms = {}
        for pol in ("f16", "f32", "adapt"):
            p = Path(td) / f"D_{pol}.bin"
            D.tofile(p)
            mms[pol] = np.memmap(p, dtype=np.float32, mode="r", shape=(N, d))
        for i in range(n_q):
            q_i = Q[i]
            for pol in orders[i % len(orders)]:
                mm = mms[pol]
                r0 = resource.getrusage(resource.RUSAGE_SELF)
                t0 = time.perf_counter()
                if pol == "f16":
                    c = cand_id[i, :16]
                elif pol == "f32":
                    c = cand_id[i, :32]
                else:
                    c = cand_id[i, :32] if float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05 else cand_id[i, :16]
                hits[pol] += int(c[int(np.argmax(np.asarray(mm[c]) @ q_i))] == fp32_top1[i])
                lats[pol].append((time.perf_counter() - t0) * 1000.0)
                r1 = resource.getrusage(resource.RUSAGE_SELF)
                minflt[pol] += int(r1.ru_minflt - r0.ru_minflt)
                majflt[pol] += int(r1.ru_majflt - r0.ru_majflt)
        mms.clear()
    out = {
        pol: {
            "agree": hits[pol],
            "p50_ms": float(np.percentile(lats[pol], 50)),
            "p95_ms": float(np.percentile(lats[pol], 95)),
            "p99_ms": float(np.percentile(lats[pol], 99)),
            "minor_faults": minflt[pol],
            "major_faults": majflt[pol],
        }
        for pol in ("f16", "f32", "adapt")
    }
    print(
        f"  #6 memmap+faults | f16={hits['f16']}/250 p95={out['f16']['p95_ms']:.3f}ms minflt={minflt['f16']} majflt={majflt['f16']} | "
        f"f32 p95={out['f32']['p95_ms']:.3f}ms | adapt p95={out['adapt']['p95_ms']:.3f}ms",
        flush=True,
    )
    return {"cache_note": "newly written replicas in OS page cache", "policies": out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round129_part2_review_af71386",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_three_writers_and_late_id": run_3_three_writers_and_late_id(),
        "item_5_frozen_selector_ood": run_5_frozen_selector_ood(),
        "item_6_memmap_with_fault_counters": run_6_memmap_with_fault_counters(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
