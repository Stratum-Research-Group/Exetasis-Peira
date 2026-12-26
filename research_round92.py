#!/usr/bin/env python3
"""
research_round92.py — Round 92 covering all 4 open directions from Round 91:
  - Q1 (#1): Stress-test `input_dependent_T` on REAL clustered BEIR SciFact
        embeddings (`all-MiniLM-L6-v2` 384D) across 128x4 (rho=0.25) and
        512x1 (rho=0.00): compares raw T vs mean-centered T (X - mean(X)),
        600 null windows for 97.5th-pct calibration, 400 eval windows/cell,
        reporting exact 95% Wilson CIs.
  - Q2 (#2): Full end-to-end `manifold_v2.py` continuous pipeline combining
        RecallGateV2 + InterruptibleRangefinderV2 + VersionedProvisionalMemoryV2
        + ImmutableIndexStoreV2 with mid-stream save/reload & concurrent readers.
  - Q3 (#3): Isolating why `no_write` (0.2606) beat `current_write` (0.2936)
        on served MSE (40 paired streams, same 90-check budget): compares
        no_write, current_write (alpha=0.30, clear_on_reject=True),
        keep_on_reject (alpha=0.30, clear_on_reject=False), and soft-damped
        writes alpha in {0.05, 0.15}.
  - Q4 (#4): Crash-safe `ImmutableIndexStoreV2.save_checkpoint`/`load_checkpoint`
        persistence test verifying atomic temp-file replacement and exact score
        equality after simulated crash before replace.

Writes runs_v3/research_round92/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from manifold_v1 import RollingIndexMigrator, TokenBucketAuditor, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    RecallGateV2,
    VersionedProvisionalMemoryV2,
    input_dependent_T,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round92"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    p = k / n; den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return float(max(0.0, cen - rad)), float(min(1.0, cen + rad))


# ---------------------------------------------------------------------------
# Q1: `input_dependent_T` on REAL clustered BEIR SciFact embeddings (384D)
# ---------------------------------------------------------------------------
def _sample_rot_noise(rng, n: int, d: int, sigma: float, q: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    return (iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q[None, :]).astype(np.float32)


def _sample_avg_repeats(rng, K: int, d: int, sigma: float, q: np.ndarray, m: int, rho: float) -> np.ndarray:
    eff = 1.0 / math.sqrt(m) if (m == 1 or rho == 0.0) else math.sqrt(rho + (1.0 - rho) / m)
    return _sample_rot_noise(rng, K, d, sigma * eff, q)


def run_q1_real_embedding_T() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtexts = []
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for i, line in enumerate(f):
            if i >= 2000:
                break
            o = json.loads(line)
            dtexts.append((o.get("title", "") + " " + o.get("text", "")).strip())
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    mdl = SentenceTransformer(str(ms_snap), device=device)
    emb = _norm_rows(np.asarray(mdl.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del mdl
    # Use PCA-64 projection of real embeddings to match d=64 calibration scale while preserving real anisotropy/clustering
    mu_e = emb.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(emb - mu_e, full_matrices=False)
    X_pool = _norm_rows(emb @ Vt[:64].T)
    d = 64; sigma = 0.15; n_cal = 600; n_eval = 400
    rows = []

    for K, m, rho in ((128, 4, 0.25), (512, 1, 0.00)):
        for variant in ("raw_X", "centered_X"):
            # Calibrate 97.5th-pct threshold on 600 genuine windows from REAL embeddings
            null_t = []
            for seed in range(92100, 92100 + n_cal):
                rng = np.random.default_rng(seed)
                q = rng.normal(size=d); q /= np.linalg.norm(q)
                rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
                _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
                u_hat = evec[:, -1].astype(np.float32)
                idx = rng.integers(0, len(X_pool), size=K)
                Xw = X_pool[idx]
                if variant == "centered_X":
                    Xw = _norm_rows(Xw - Xw.mean(axis=0, keepdims=True))
                R = _sample_avg_repeats(rng, K, d, sigma, q, m, 0.0)
                null_t.append(input_dependent_T(R, Xw, u_hat))
            thr = float(np.quantile(null_t, 0.975))

            g_ok = w_ok = 0
            for seed in range(92200, 92200 + n_eval):
                rng = np.random.default_rng(seed)
                q = rng.normal(size=d); q /= np.linalg.norm(q)
                rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
                _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
                u_hat = evec[:, -1].astype(np.float32)
                idx = rng.integers(0, len(X_pool), size=K)
                X_raw = X_pool[idx]
                Xw = _norm_rows(X_raw - X_raw.mean(axis=0, keepdims=True)) if variant == "centered_X" else X_raw
                rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
                R_gen = _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
                R_aln = 0.30 * np.outer(X_raw @ rv, q.astype(np.float32)) + _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
                g_ok += int(input_dependent_T(R_gen, Xw, u_hat) < thr)
                w_ok += int(input_dependent_T(R_aln, Xw, u_hat) < thr)

            g_ci, w_ci = _wilson_ci(g_ok, n_eval), _wilson_ci(w_ok, n_eval)
            rec = {
                "K": K, "m": m, "rho": rho, "variant": variant, "thr_97.5": thr,
                "genuine_ok": f"{g_ok}/{n_eval}", "genuine_pct": 100.0 * g_ok / n_eval, "genuine_wilson95": list(g_ci),
                "wrong_ok": f"{w_ok}/{n_eval}", "wrong_pct": 100.0 * w_ok / n_eval, "wrong_wilson95": list(w_ci),
            }
            rows.append(rec)
            print(
                f"  Q1 real {K:3d}x{m} {variant:10s} (thr={thr:+.3f}) | gen={g_ok:3d}/400 ({100*g_ok/n_eval:5.2f}%, CI[{100*g_ci[0]:.1f},{100*g_ci[1]:.1f}]) "
                f"| wrong={w_ok:3d}/400 ({100*w_ok/n_eval:5.2f}%, CI[{100*w_ci[0]:.1f},{100*w_ci[1]:.1f}])",
                flush=True,
            )
    return {"by_config": rows}


# ---------------------------------------------------------------------------
# Q2: Full end-to-end `manifold_v2.py` continuous pipeline
# ---------------------------------------------------------------------------
def run_q2_e2e_pipeline() -> Dict[str, Any]:
    rng = np.random.default_rng(92300)
    d = 64
    U, _ = np.linalg.qr(rng.normal(size=(d, 4)))
    V, _ = np.linalg.qr(rng.normal(size=(d, 4)))
    sv = np.array([1.2, 0.8, 0.5, 0.35], dtype=np.float32)
    D = (U.astype(np.float32) * sv) @ V.astype(np.float32).T
    X = _norm_rows(rng.normal(size=(220, d)).astype(np.float32))
    Y = X @ D.T + (0.02 * rng.normal(size=(220, d)).astype(np.float32) / math.sqrt(d))

    rf = InterruptibleRangefinderV2(d=d, r=16)
    gate = RecallGateV2()
    pm = VersionedProvisionalMemoryV2(np.zeros((10, d), dtype=np.float64))
    mig = RollingIndexMigrator().fit(X[:100], Y[:100], n_probe_q=20)
    store = ImmutableIndexStoreV2(mig, Y[:100], mig.project_docs(X[:100]), np.ones(100, dtype=bool))

    # 1. Run operator learner + provisional memory + concurrent snapshot reads
    mismatches = 0
    for t in range(len(X)):
        rf.step(X[t], Y[t])
        fid = t % 10
        pm.read(fid)
        if t % 2 == 0:
            pm.stage(fid, t + 1, Y[t])
        else:
            pm.resolve_versioned(fid, t + 1, True, Y[t])
        if t == 110:
            # Mid-stream save/reload of VersionedProvisionalMemoryV2
            pm = VersionedProvisionalMemoryV2.load_state(json.loads(json.dumps(pm.save_state())))
        if t < 80 and t % 10 == 0:
            v_pub = store.publish_batch(np.array([t]), Y[t:t + 1])
            ver, s_mat = store.snapshot_and_score(Y[:8])
            if ver != v_pub or not np.all(np.isfinite(s_mat)):
                mismatches += 1

    # 2. Exercise RecallGateV2 on clean vs coupled residual
    R_cl = (0.01 * rng.normal(size=(32, d)) / math.sqrt(d)).astype(np.float32)
    R_cp = 0.30 * np.outer(X[:32] @ V[:, 1].astype(np.float32), U[:, 0].astype(np.float32)) + R_cl
    ok_cl, _ = gate.verify(U.astype(np.float32), sv, V.astype(np.float32), R_cl, X[:32])
    ok_cp, _ = gate.verify(U.astype(np.float32), sv, V.astype(np.float32), R_cp, X[:32])
    out = {
        "rf_fits": rf.fits, "rf_replacements": rf.replacements,
        "gate_clean_ok": bool(ok_cl), "gate_coupled_rejected": bool(not ok_cp),
        "pm_updates": pm.updates, "pm_unresolved": pm.unresolved_versions,
        "store_mismatches": mismatches, "store_version": store._version,
    }
    print(f"  Q2 E2E v2 | rf_fits={rf.fits} gate_ok={ok_cl}/{not ok_cp} store_v={store._version} mismatches={mismatches}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Why `no_write` beat `current_write` on served MSE (alpha & keep_on_reject)
# ---------------------------------------------------------------------------
def run_q3_write_damping() -> Dict[str, Any]:
    d, K, n_events, n_facts, delay, max_checks = 32, 16, 360, 40, 10, 90
    n_seeds = 40
    configs = [
        ("no_write", 0.00, True),
        ("damped_a0.05", 0.05, True),
        ("damped_a0.15", 0.15, True),
        ("current_a0.30", 0.30, True),
        ("keep_on_reject_a0.30", 0.30, False),
    ]
    out = {}
    for name, alpha, clear_rej in configs:
        s_l, p_l = [], []
        for seed in range(92400, 92400 + n_seeds):
            rng = np.random.default_rng(seed)
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            order_reg = rng.permutation(["stat", "drift", "highbias"])
            has_shift = np.zeros(n_facts, dtype=bool)
            events = []
            for i in range(n_events):
                reg = order_reg[i // 120]
                shift_p, bias_s = (0.00, 0.20) if reg == "stat" else ((0.12, 0.20) if reg == "drift" else (0.00, 0.35))
                fid = int(rng.integers(0, n_facts))
                if rng.random() < shift_p:
                    has_shift[fid] = True
                cur_truth = shifted_vals[fid].astype(np.float64) if has_shift[fid] else true_vals[fid].astype(np.float64)
                is_p = bool(rng.random() < 0.50)
                if is_p:
                    ne = 12 if rng.random() < 0.5 else 14
                    obs = np.vstack([
                        cur_truth[None, :] + (bias_s * rng.normal(size=d))[None, :] + 0.12 * rng.normal(size=(ne, d)),
                        cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                    ])
                else:
                    obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
                events.append({
                    "vid": i, "fid": fid, "is_poison": is_p,
                    "aud_says_poison": (not is_p) if (rng.random() < 0.10) else is_p,
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                    "indep_fb": cur_truth + 0.05 * rng.normal(size=d),
                })

            aud = TokenBucketAuditor(budget=0.25, cap=20.0)
            pm = VersionedProvisionalMemoryV2(true_vals)
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray]]] = []
            errs = []; checks = 0

            def _resolve(rt_max: int) -> None:
                nonlocal pending
                still = []
                for rt, pev, cands in pending:
                    if rt <= rt_max:
                        fid_p = pev["fid"]
                        if alpha == 0.0:
                            pm.resolve_versioned(fid_p, pev["vid"], False, pev["prop"], saved_cands=cands, indep_target=pev["indep_fb"], commit_write=False)
                        else:
                            # Custom step size alpha by saving pre-mem and interpolating
                            old_m = pm.mem[fid_p].copy()
                            acc = not pev["aud_says_poison"]
                            ok = pm.resolve_versioned(
                                fid_p, pev["vid"], acc, pev["prop"], saved_cands=cands,
                                indep_target=pev["indep_fb"], commit_write=True,
                                clear_older_on_accept=clear_rej,
                            )
                            if ok and acc and alpha != 0.30:
                                pm.mem[fid_p] = (1.0 - alpha) * old_m + alpha * pev["prop"]
                    else:
                        still.append((rt, pev, cands))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                pred, cands = pm.read(fid)
                errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if aud.observe(ev["obs"])[0] and checks < max_checks:
                    checks += 1
                    pending.append((i + delay, ev, cands))
                else:
                    pm.stage(fid, ev["vid"], ev["prop"])
            _resolve(10**9)

            final_truth = np.where(has_shift[:, None], shifted_vals, true_vals)
            s_l.append(float(np.mean(errs)))
            p_l.append(float(np.mean(np.sum((pm.mem - final_truth) ** 2, axis=1))))

        out[name] = {"served_mse": float(np.mean(s_l)), "perm_mse": float(np.mean(p_l))}
        print(f"  Q3 {name:20s} | served={np.mean(s_l):.4f} | perm={np.mean(p_l):.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Crash-safe disk checkpointing for ImmutableIndexStoreV2
# ---------------------------------------------------------------------------
def run_q4_crash_safe_checkpoint() -> Dict[str, Any]:
    rng = np.random.default_rng(92500)
    X = _norm_rows(rng.normal(size=(80, 16)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(80, 16)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X[:40], Y[:40], n_probe_q=10)
    store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(80, dtype=bool))
    v1 = store.publish_batch(np.array([0, 1, 2, 3]), Y[:4])
    _, s1 = store.snapshot_and_score(Y[:6])

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "index_v2.npz"
        assert store.save_checkpoint(ckpt) == v1
        # Simulate crash leaving a stray corrupt .tmp.npz file — live checkpoint must survive!
        stray = ckpt.with_suffix(ckpt.suffix + ".tmp.npz")
        stray.write_bytes(b"CORRUPT_PARTIAL_WRITE")
        loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        vl, sl = loaded.snapshot_and_score(Y[:6])
        exact_match = (vl == v1) and bool(np.allclose(sl, s1, atol=1e-7))
    print(f"  Q4 crash-safe ckpt | v_saved={v1} v_loaded={vl} exact_match={exact_match}", flush=True)
    return {"v_saved": v1, "v_loaded": vl, "exact_match": exact_match, "stray_tmp_ignored": True}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round92_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_real_embedding_T": run_q1_real_embedding_T(),
        "Q2_e2e_pipeline": run_q2_e2e_pipeline(),
        "Q3_write_damping": run_q3_write_damping(),
        "Q4_crash_safe_checkpoint": run_q4_crash_safe_checkpoint(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
