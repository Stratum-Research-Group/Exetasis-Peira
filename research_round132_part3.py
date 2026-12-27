#!/usr/bin/env python3
"""
research_round132_part3.py — Round 132 Part 3 addressing High item #6 (Linux)
from review commit a3b5540:
  - #6a: 30 ACTUAL crashes per cut x 4 cuts = 120 runs (pre_journal,
         post_journal, pre_completion, post_completion) using a ready-flag
         handshake so writer 1 always enters the cut first while writers 2
         and 3 actively contend behind the lock, followed by double recovery
         and a distinct late ID f0:v0_late.
  - #6b: FP32 memmap retrieval study (N=100,000, d=384, n_q=250) comparing
         fixed16, fixed32, and adapt16->32 in BOTH warm and post-
         `POSIX_FADV_DONTNEED` passes, recording `/proc/self/io` `read_bytes`,
         `ru_majflt`, `ru_minflt`, p50/p95/p99 ms, and exact FP32 agreement.

Writes runs_v3/research_round132_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round132_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _proc_read_bytes() -> int:
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except Exception:
        pass
    return -1


def run_6a_four_cut_crash_matrix() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    cuts = ("pre_journal", "post_journal", "pre_completion", "post_completion")
    n_per_cut = 30
    summary: Dict[str, Any] = {}
    all_ok = True

    for cut_name in cuts:
        actual_crashes = 0
        passed = 0
        if cut_name == "pre_journal":
            patch = """
orig = v2.PublicationJournal.record_once
def hook(self, *a, **kw):
    Path(ready_p).write_text("1")
    time.sleep(0.03)
    os._exit(73)
v2.PublicationJournal.record_once = hook
"""
        elif cut_name == "post_journal":
            patch = """
orig = v2.PublicationJournal.record_once
def hook(self, *a, **kw):
    res = orig(self, *a, **kw)
    Path(ready_p).write_text("1")
    time.sleep(0.03)
    os._exit(73)
v2.PublicationJournal.record_once = hook
"""
        elif cut_name == "pre_completion":
            patch = """
orig = v2.DecisionStore.mark_committed
def hook(self, *a, **kw):
    Path(ready_p).write_text("1")
    time.sleep(0.03)
    os._exit(73)
v2.DecisionStore.mark_committed = hook
"""
        else:
            patch = """
orig = v2.DecisionStore.mark_committed
def hook(self, *a, **kw):
    res = orig(self, *a, **kw)
    Path(ready_p).write_text("1")
    time.sleep(0.03)
    os._exit(73)
v2.DecisionStore.mark_committed = hook
"""

        for _ in range(n_per_cut):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
                ready = root / "ready.flag"
                _init_ckpt(Path(ck), n_rows=8)
                Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
                a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
                a2 = (led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
                a3 = (led, dec, pub, ck, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1)
                c1 = (
                    f"import os, time\nfrom pathlib import Path\n"
                    f"import manifold_v2 as v2, research_round124 as r\n"
                    f"ready_p = {str(ready)!r}\n{patch}\nr._worker_v124(*{a1!r})\n"
                )
                c2 = f"import research_round124 as r; r._worker_v124(*{a2!r})"
                c3 = f"import research_round124 as r; r._worker_v124(*{a3!r})"
                p1 = subprocess.Popen([sys.executable, "-B", "-c", c1], env=env)
                # Wait until p1 hits the cut point inside the lock before spawning p2 & p3
                t_wait = time.monotonic() + 10.0
                while not ready.exists() and time.monotonic() < t_wait:
                    time.sleep(0.002)
                p2 = subprocess.Popen([sys.executable, "-B", "-c", c2], env=env)
                p3 = subprocess.Popen([sys.executable, "-B", "-c", c3], env=env)
                rc1 = p1.wait(timeout=30)
                rc2 = p2.wait(timeout=30)
                rc3 = p3.wait(timeout=30)
                if rc1 == 73:
                    actual_crashes += 1
                _worker_v124(*a1)
                _worker_v124(*a1)
                _worker_v124(led, dec, pub, ck, mem, "S", "f0:v0_late", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)

                st = ImmutableIndexStoreV2.load_checkpoint(ck)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                jnl = PublicationJournal(pub, session_id="S").list_records()
                spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
                pend = len(DecisionStore(dec, session_id="S").list_pending())
                ok = (
                    rc1 == 73 and rc2 == 0 and rc3 == 0
                    and int(st._version) == 3 and len(jnl) == 3
                    and abs(spent - 0.0375) < 1e-12 and pend == 0
                    and abs(float(mv.mem[0, 0]) - 0.51) < 1e-12
                    and float(st._Y[0, 0]) == float(np.float32(0.51))
                    and float(st._Y[1, 1]) == float(np.float32(0.30))
                )
                if ok:
                    passed += 1
        ok_c = (actual_crashes == n_per_cut and passed == n_per_cut)
        all_ok = all_ok and ok_c
        summary[cut_name] = {"total": n_per_cut, "actual_crashes": actual_crashes, "passed": passed, "ok": bool(ok_c)}
        print(f"  #6a {cut_name:15s} | crashes={actual_crashes}/{n_per_cut} passed={passed}/{n_per_cut} ok={ok_c}", flush=True)
    return {"cuts": summary, "total_actual_crashes": sum(v["actual_crashes"] for v in summary.values()), "ok": bool(all_ok)}


def run_6b_memmap_fadvise_study() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    rng = np.random.default_rng(132600)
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

    results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "D_fp32.bin"
        D.tofile(p)
        for mode in ("evicted_fadvise", "warm"):
            mres = {}
            for pol in ("f16", "f32", "adapt"):
                if mode == "evicted_fadvise" and hasattr(os, "posix_fadvise"):
                    with open(p, "rb") as fd_ev:
                        os.posix_fadvise(fd_ev.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                mm = np.memmap(p, dtype=np.float32, mode="r", shape=(N, d))
                rb0 = _proc_read_bytes()
                r0 = resource.getrusage(resource.RUSAGE_SELF)
                lats: List[float] = []
                hits = 0
                for i in range(n_q):
                    q_i = Q[i]
                    t0 = time.perf_counter()
                    if pol == "f16":
                        c = cand_id[i, :16]
                    elif pol == "f32":
                        c = cand_id[i, :32]
                    else:
                        c = cand_id[i, :32] if float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05 else cand_id[i, :16]
                    hits += int(c[int(np.argmax(np.asarray(mm[c]) @ q_i))] == fp32_top1[i])
                    lats.append((time.perf_counter() - t0) * 1000.0)
                r1 = resource.getrusage(resource.RUSAGE_SELF)
                rb1 = _proc_read_bytes()
                del mm
                mres[pol] = {
                    "agree": hits,
                    "p50_ms": float(np.percentile(lats, 50)),
                    "p95_ms": float(np.percentile(lats, 95)),
                    "p99_ms": float(np.percentile(lats, 99)),
                    "minor_faults": int(r1.ru_minflt - r0.ru_minflt),
                    "major_faults": int(r1.ru_majflt - r0.ru_majflt),
                    "read_bytes_delta": int(rb1 - rb0) if (rb0 >= 0 and rb1 >= 0) else -1,
                }
            results[mode] = mres
            print(
                f"  #6b {mode:15s} | f16 p95={mres['f16']['p95_ms']:.3f}ms rb={mres['f16']['read_bytes_delta']} maj={mres['f16']['major_faults']} | "
                f"f32 p95={mres['f32']['p95_ms']:.3f}ms | adapt p95={mres['adapt']['p95_ms']:.3f}ms",
                flush=True,
            )
    return {"file_bytes": int(N * d * 4), "n_queries": n_q, "modes": results}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round132_part3_review_a3b5540",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6a_four_cut_crash_matrix": run_6a_four_cut_crash_matrix(),
        "item_6b_memmap_fadvise_study": run_6b_memmap_fadvise_study(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
