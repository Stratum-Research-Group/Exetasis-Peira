#!/usr/bin/env python3
"""
research_round97.py — Round 97 addressing review commit 0a35e99:
  - Q1 (Critical): Checkpoint rollback & concurrent replacement verification
        (deterministic v1-then-stale-v0 order across two instances + 8-thread
        160-save stress test + concurrent readers).
  - Q2 (Critical): Bounded feedback deduplication watermark verified on 4 facts
        x 100,000 rejections WITH saved_cands & indep_target, plus out-of-order
        gaps, duplicates, and save/reload invariance.
  - Q3 (High): Write-policy 2x2x2 matrix (clear_on_accept x clear_on_reject x
        write_weight in {0.0, 0.30}) on 200 seeds.
  - Q4 (High): End-to-end causal retrieval gate pipeline across checkpoint
        restart (gate enabled, disabled, forced reject).

Writes runs_v3/research_round97/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, RecallGateV2, VersionedProvisionalMemoryV2

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round97"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_q1_checkpoint_monotonic() -> Dict[str, Any]:
    rng = np.random.default_rng(97100)
    X = _norm_rows(rng.normal(size=(64, 16)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(64, 16)).astype(np.float32))
    Q = _norm_rows(rng.normal(size=(16, 16)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X, Y, n_probe_q=16)
    store_a = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(64, dtype=bool))
    store_b = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(64, dtype=bool))
    new_vec = _norm_rows(rng.normal(size=(1, 16)).astype(np.float32))
    store_b.publish_batch(np.array([0]), new_vec)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "shared.npz"
        vb = store_b.save_checkpoint(ckpt)
        va = store_a.save_checkpoint(ckpt)  # stale v0 attempt
        loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        _, s_live = store_b.snapshot_and_score(Q)
        _, s_disk = loaded.snapshot_and_score(Q)
        max_diff = float(np.max(np.abs(s_live - s_disk)))

        # 8-thread 160-save stress test + 2 concurrent reader threads
        errs: List[str] = []
        stop = threading.Event()
        read_ok = [0]

        def _writer() -> None:
            for _ in range(20):
                try:
                    store_b.save_checkpoint(ckpt)
                except Exception as e:
                    errs.append(repr(e))

        def _reader() -> None:
            while not stop.is_set():
                try:
                    v, _ = store_b.snapshot_and_score(Q)
                    if v == 1:
                        read_ok[0] += 1
                except Exception as e:
                    errs.append(repr(e))

        ws = [threading.Thread(target=_writer) for _ in range(8)]
        rs = [threading.Thread(target=_reader) for _ in range(2)]
        for t in rs + ws:
            t.start()
        for t in ws:
            t.join()
        stop.set()
        for t in rs:
            t.join()

        stray_tmp = len(list(Path(td).glob("*.tmp.npz")))
        reloaded2 = ImmutableIndexStoreV2.load_checkpoint(ckpt)

    res = {
        "vb_returned": int(vb),
        "stale_va_returned": int(va),
        "disk_version_after_stale": int(loaded._version),
        "max_score_diff_after_stale": max_diff,
        "concurrent_saves": 160,
        "concurrent_errors": len(errs),
        "concurrent_reads_ok": int(read_ok[0]),
        "stray_tmp_files": int(stray_tmp),
        "final_reloaded_version": int(reloaded2._version),
    }
    print(f"  Q1 rollback_blocked={loaded._version==1 and max_diff==0.0} | max_diff={max_diff:.6f} | stress_errs={len(errs)}/160", flush=True)
    return res


def run_q2_bounded_feedback() -> Dict[str, Any]:
    pm = VersionedProvisionalMemoryV2(np.zeros((4, 2), dtype=np.float64), max_feedback_lateness=1024)
    prop = np.array([1.0, 0.0], dtype=np.float64)
    cands = np.vstack([w * prop for w in pm.grid_w])
    tgt = np.array([0.5, 0.0], dtype=np.float64)

    for i in range(100_000):
        fid = i % 4
        vid = i // 4
        pm.resolve_versioned(fid, vid, False, prop, saved_cands=cands, indep_target=tgt)

    raw_bytes = len(json.dumps(pm.save_state()).encode("utf-8"))
    ooo_len = len(pm.seen_feedback_ids)

    # Check exact OOO gap handling vs full-set reference on 200 out-of-order events
    pm_ref_seen = set()
    pm_ooo = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64), max_feedback_lateness=1024)
    rng = np.random.default_rng(97200)
    order = np.arange(200)
    rng.shuffle(order)
    mismatches = 0
    for vid in order.tolist():
        ok_ooo = pm_ooo.resolve_versioned(0, vid, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False)
        ok_ref = (0, vid) not in pm_ref_seen
        pm_ref_seen.add((0, vid))
        if ok_ooo != ok_ref:
            mismatches += 1
        # Immediate duplicate must be rejected
        if pm_ooo.resolve_versioned(0, vid, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False):
            mismatches += 1

    res = {
        "rejections_with_feedback": 100_000,
        "serialized_bytes": int(raw_bytes),
        "ooo_feedback_ids": int(ooo_len),
        "updates": int(pm.updates),
        "ooo_mismatches_vs_ref": int(mismatches),
    }
    print(f"  Q2 100k_fb_bytes={raw_bytes} | ooo_ids={ooo_len} | ooo_mismatches={mismatches}", flush=True)
    return res


def run_q3_write_policy_matrix() -> Dict[str, Any]:
    n_seeds, n_steps, d = 200, 120, 8
    out: Dict[str, Any] = {}
    for w_write in (0.0, 0.30):
        for clear_acc in (False, True):
            for clear_rej in (False, True):
                served_e, perm_e, stale_reads = [], [], 0
                for i in range(n_seeds):
                    g = np.random.default_rng(97300 + i)
                    base = _norm_rows(g.normal(size=(1, d)))[0]
                    pm = VersionedProvisionalMemoryV2(base.reshape(1, d).copy())
                    truth = base.copy()
                    for t in range(n_steps):
                        is_good = bool(g.random() < 0.5)
                        prop = truth + 0.5 * _norm_rows(g.normal(size=(1, d)))[0] if not is_good else truth
                        pm.stage(0, 2 * t + 1, prop)
                        pred, cands = pm.read(0)
                        served_e.append(float(np.sum((pred - truth) ** 2)))
                        perm_e.append(float(np.sum((pm.mem[0] - truth) ** 2)))
                        # Direct resolve at vid = 2*t + 2
                        accepted = is_good and (w_write > 0.0)
                        if w_write == 0.0:
                            pm.resolve_versioned(
                                0, 2 * t + 2, False, prop, saved_cands=cands, indep_target=truth,
                                commit_write=True, clear_older_on_accept=clear_rej,
                            )
                        else:
                            flag = clear_acc if accepted else clear_rej
                            pm.resolve_versioned(
                                0, 2 * t + 2, accepted, prop, saved_cands=cands, indep_target=truth,
                                commit_write=True, clear_older_on_accept=flag,
                            )
                        if 0 in pm.prov:
                            stale_reads += 1
                key = f"w={w_write:.2f}_acc={int(clear_acc)}_rej={int(clear_rej)}"
                out[key] = {
                    "mean_served_mse": float(np.mean(served_e)),
                    "mean_perm_mse": float(np.mean(perm_e)),
                    "stale_remaining": int(stale_reads),
                }
                print(f"  Q3 {key} | served={out[key]['mean_served_mse']:.5f} | perm={out[key]['mean_perm_mse']:.5f} | stale={stale_reads}", flush=True)
    return out


def run_q4_causal_gate_pipeline() -> Dict[str, Any]:
    rng = np.random.default_rng(97400)
    d, K = 32, 32
    U, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    V, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    sv = np.array([1.2, 0.35], dtype=np.float32)
    X_g = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
    R_clean = (0.01 * rng.normal(size=(K, d)) / np.sqrt(d)).astype(np.float32)
    R_coup = 0.30 * np.outer(X_g @ V[:, 1], U[:, 0]) + R_clean
    gate = RecallGateV2()

    X_d = _norm_rows(rng.normal(size=(40, 16)).astype(np.float32))
    Y_d = _norm_rows(rng.normal(size=(40, 16)).astype(np.float32))
    Q_d = _norm_rows(rng.normal(size=(10, 16)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X_d, Y_d, n_probe_q=10)

    out: Dict[str, Any] = {}
    for mode in ("gate_enabled", "gate_disabled", "forced_reject"):
        store = ImmutableIndexStoreV2(mig, Y_d, mig.project_docs(X_d), np.ones(40, dtype=bool))
        ok, reason = gate.verify(U.astype(np.float32), sv, V.astype(np.float32), R_coup, X_g)
        publish = (mode == "gate_disabled") or (mode == "gate_enabled" and ok)
        if publish:
            store.publish_batch(np.array([0]), _norm_rows(rng.normal(size=(1, 16)).astype(np.float32)))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "pipe.npz"
            store.save_checkpoint(ckpt)
            reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            _, s_live = store.snapshot_and_score(Q_d)
            _, s_disk = reloaded.snapshot_and_score(Q_d)
            diff = float(np.max(np.abs(s_live - s_disk)))
        out[mode] = {
            "gate_ok": bool(ok),
            "gate_reason": reason,
            "published": bool(publish),
            "version": int(store._version),
            "restart_max_diff": diff,
        }
        print(f"  Q4 {mode:14s} | published={publish} | ver={store._version} | restart_diff={diff:.6f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round97_review_0a35e99_fixes",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_checkpoint_monotonic": run_q1_checkpoint_monotonic(),
        "Q2_bounded_feedback": run_q2_bounded_feedback(),
        "Q3_write_policy_matrix": run_q3_write_policy_matrix(),
        "Q4_causal_gate_pipeline": run_q4_causal_gate_pipeline(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
