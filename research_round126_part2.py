#!/usr/bin/env python3
"""
research_round126_part2.py — Completes remaining Round 126 High items (#6, #7)
from review commit 70ec04d:
  - #6 High: Learned imbalanced clusters (k-means) on 384D vectors returning
        exact winner IDs from BOTH online spherical-cap search and exhaustive
        BLAS across r in {0.50, 0.70, 0.74, 0.80} (100% ID agreement).
  - #7 High: 102-write lifecycle with concurrent snapshot readers + full
        parity across index rows, memory rows, journal, ledger total spent,
        and decision store between uninterrupted and interrupted runs.

Writes runs_v3/research_round126_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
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
)
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round126_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_6_learned_imbalanced_routing() -> Dict[str, Any]:
    N, d, k, n_q = 4096, 384, 32, 64
    out: Dict[str, Any] = {}
    for sig in (0.50, 0.70, 0.74, 0.80):
        rng = np.random.default_rng(126600 + int(sig * 1000))
        true_c = _norm_rows(rng.normal(size=(k, d)))
        # Imbalanced Dirichlet cluster sizes
        probs = rng.dirichlet(np.full(k, 1.5))
        true_a = rng.choice(k, size=N, p=probs)
        D = _norm_rows(true_c[true_a] + (sig / math.sqrt(d)) * rng.normal(size=(N, d)))
        Q = _norm_rows(true_c[rng.integers(0, k, size=n_q)] + (sig / math.sqrt(d)) * rng.normal(size=(n_q, d)))

        # 3-iteration learned k-means clustering (no ground-truth labels!)
        cent = D[rng.choice(N, size=k, replace=False)].copy()
        for _ in range(3):
            lbl = np.argmax(D @ cent.T, axis=1)
            new_c = np.zeros_like(cent)
            for j in range(k):
                mask = lbl == j
                new_c[j] = D[mask].mean(0) if np.any(mask) else cent[j]
            cent = _norm_rows(new_c)
        lbl = np.argmax(D @ cent.T, axis=1)
        tiles = [np.flatnonzero(lbl == j) for j in range(k) if np.any(lbl == j)]
        axes = np.vstack([_norm_rows(D[idx].mean(0)[None, :])[0] for idx in tiles])
        c_min = np.array([float(np.min(D[idx] @ axes[ti])) for ti, idx in enumerate(tiles)])
        n_t = len(tiles)

        t0 = time.perf_counter()
        exact_ids = np.argmax(Q @ D.T, axis=1)
        blas_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        t_mat = Q @ axes.T
        bounds = np.where(t_mat >= c_min, 1.0, t_mat * c_min + np.sqrt(np.maximum(0.0, (1.0 - t_mat * t_mat) * (1.0 - c_min * c_min)))) + 1e-6
        vis = 0
        got_ids = np.empty(n_q, dtype=np.int64)
        for i in range(n_q):
            q_i = Q[i]; u = bounds[i]
            ord_t = np.argsort(-u)
            t0_i = int(ord_t[0])
            sc0 = D[tiles[t0_i]] @ q_i
            h0 = int(np.argmax(sc0))
            best = float(sc0[h0]); win = int(tiles[t0_i][h0]); vis += 1
            for ti in ord_t[1:]:
                if u[ti] < best:
                    break
                vis += 1
                idx_t = tiles[int(ti)]
                sc = D[idx_t] @ q_i
                h = int(np.argmax(sc))
                if float(sc[h]) > best or (float(sc[h]) == best and int(idx_t[h]) < win):
                    best = float(sc[h]); win = int(idx_t[h])
            got_ids[i] = win
        on_ms = (time.perf_counter() - t1) * 1000.0
        agree = int(np.sum(got_ids == exact_ids))
        assert agree == n_q, f"mismatch at sig={sig}: {agree}/{n_q}"
        skip = 1.0 - vis / (n_q * n_t)
        out[f"r={sig:.2f}"] = {"n_tiles": n_t, "agree": agree, "n_queries": n_q, "skip_frac": float(skip), "online_ms": float(on_ms), "blas_ms": float(blas_ms)}
        print(f"  #6 learned imbalanced r={sig:.2f} | tiles={n_t} skip={skip:.3f} agree={agree}/{n_q} on={on_ms:.2f}ms blas={blas_ms:.2f}ms", flush=True)
    return out


def run_7_complete_lifecycle_parity() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)

    def _run(interrupt: bool):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=105)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))

            # Concurrent snapshot reader exercising immutable reads during writes
            stop = threading.Event()
            reads = [0]
            read_errs = [0]
            q_mat = np.eye(4, dtype=np.float32)

            def _reader():
                while not stop.is_set():
                    try:
                        s = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                        ver, _ = s.snapshot_and_score(q_mat, calibrated=False)
                        assert ver >= 0
                        reads[0] += 1
                    except Exception:
                        read_errs[0] += 1
                    time.sleep(0.005)

            rt = threading.Thread(target=_reader, daemon=True)
            rt.start()
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if interrupt:
                code = f"""
import os, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v124(*a1)
            _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            for i in range(2, 102):
                qv = [0., 0., 0., 0.]; qv[i % 4] = 1.0
                _worker_v124(led, dec, pub, ckpt, mem, "S", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
            stop.set()
            rt.join(timeout=5)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
            pend = len(DecisionStore(dec, session_id="S").list_pending())
            return st._Y.copy(), mv.mem.copy(), jnl, int(st._version), spent, pend, reads[0], read_errs[0]

    Yu, Mu, Ju, Vu, Su, Pu, ru, eu = _run(interrupt=False)
    Yi, Mi, Ji, Vi, Si, Pi, ri, ei = _run(interrupt=True)
    ok = (
        np.array_equal(Yu, Yi) and np.array_equal(Mu, Mi)
        and Ju == Ji and Vu == Vi == 102
        and abs(Su - Si) < 1e-12 and Pu == Pi == 0
        and eu == 0 and ei == 0
    )
    print(f"  #7 complete parity | ok={ok} ver={Vu} spent={Su:.6f} reads={ru}/{ri} errs={eu}/{ei}", flush=True)
    return {
        "index_equal": bool(np.array_equal(Yu, Yi)),
        "memory_equal": bool(np.array_equal(Mu, Mi)),
        "journal_equal": bool(Ju == Ji),
        "version_equal": bool(Vu == Vi == 102),
        "ledger_spent_equal": bool(abs(Su - Si) < 1e-12),
        "ledger_spent": Su,
        "pending_after": Pi,
        "reader_counts": [ru, ri],
        "reader_errors": [eu, ei],
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round126_part2_review_70ec04d",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_learned_imbalanced_routing": run_6_learned_imbalanced_routing(),
        "item_7_complete_lifecycle_parity": run_7_complete_lifecycle_parity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
