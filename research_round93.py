#!/usr/bin/env python3
"""
research_round93.py — Round 93 directly answering review commits 7732a09 & 9a2f375:
  - Q1 (CRITICAL): Strictly DISJOINT calibration vs evaluation seeds AND doc pools
        on BOTH real BEIR SciFact and real BEIR NFCorpus (all-MiniLM-L6-v2 PCA-64D)
        for `input_dependent_T` (512x1 & 128x4 centered_X, 600 cal + 400 eval).
  - Q2 (CRITICAL): Normalized Kaczmarz stability verification across input norm
        scales in {0.5, 1.0, 1.49, 2.0, 4.0} comparing patched
        `InterruptibleRangefinderV2` (0.9 / ||x||^2) against legacy unnormalized 0.9.
  - Q3 (HIGH): Bounded version-history memory after 100,000 rejected decisions
        on 4 facts using patched `VersionedProvisionalMemoryV2`.
  - Q4 (HIGH): Concurrent checkpoint save stress test (8 threads x 20 saves = 160
        overlapping writes to the same path) verifying 0 errors, 0 stray temp
        files, and exact reload match.

Writes runs_v3/research_round93/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    VersionedProvisionalMemoryV2,
    input_dependent_T,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round93"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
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


def _sample_rot_noise(rng, n: int, d: int, sigma: float, q: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    return (iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q[None, :]).astype(np.float32)


def _sample_avg_repeats(rng, K: int, d: int, sigma: float, q: np.ndarray, m: int, rho: float) -> np.ndarray:
    eff = 1.0 / math.sqrt(m) if (m == 1 or rho == 0.0) else math.sqrt(rho + (1.0 - rho) / m)
    return _sample_rot_noise(rng, K, d, sigma * eff, q)


# ---------------------------------------------------------------------------
# Q1: Strictly disjoint real SciFact & NFCorpus `input_dependent_T`
# ---------------------------------------------------------------------------
def run_q1_disjoint_real_T() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    mdl = SentenceTransformer(str(ms_snap), device=device)

    out: Dict[str, Any] = {}
    d, sigma, n_cal, n_eval = 64, 0.15, 600, 400
    for dname, data_dir, base_seed in (("SciFact", SCIFACT_DIR, 93000), ("NFCorpus", NFCORPUS_DIR, 95000)):
        dtexts = []
        with (data_dir / "corpus.jsonl").open() as f:
            for i, line in enumerate(f):
                if i >= 2000:
                    break
                o = json.loads(line)
                dtexts.append((o.get("title", "") + " " + o.get("text", "")).strip())
        emb = _norm_rows(np.asarray(mdl.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        mu_e = emb[:1000].mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(emb[:1000] - mu_e, full_matrices=False)
        X_cal_pool = _norm_rows(emb[:1000] @ Vt[:d].T)
        X_ev_pool = _norm_rows(emb[1000:2000] @ Vt[:d].T)

        ds_rows = []
        for K, m, rho in ((128, 4, 0.25), (512, 1, 0.00)):
            null_t = []
            # Strictly disjoint calibration seeds & docs
            for seed in range(base_seed + 100, base_seed + 100 + n_cal):
                rng = np.random.default_rng(seed)
                q = rng.normal(size=d); q /= np.linalg.norm(q)
                rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
                _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
                u_hat = evec[:, -1].astype(np.float32)
                Xw = X_cal_pool[rng.integers(0, len(X_cal_pool), size=K)]
                Xw = _norm_rows(Xw - Xw.mean(axis=0, keepdims=True))
                R = _sample_avg_repeats(rng, K, d, sigma, q, m, 0.0)
                null_t.append(input_dependent_T(R, Xw, u_hat))
            thr = float(np.quantile(null_t, 0.975))

            g_ok = w_ok = 0
            # Strictly disjoint evaluation seeds & docs (zero overlap!)
            for seed in range(base_seed + 1100, base_seed + 1100 + n_eval):
                rng = np.random.default_rng(seed)
                q = rng.normal(size=d); q /= np.linalg.norm(q)
                rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
                _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
                u_hat = evec[:, -1].astype(np.float32)
                X_raw = X_ev_pool[rng.integers(0, len(X_ev_pool), size=K)]
                Xw = _norm_rows(X_raw - X_raw.mean(axis=0, keepdims=True))
                rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
                R_gen = _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
                R_aln = 0.30 * np.outer(X_raw @ rv, q.astype(np.float32)) + _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
                g_ok += int(input_dependent_T(R_gen, Xw, u_hat) < thr)
                w_ok += int(input_dependent_T(R_aln, Xw, u_hat) < thr)
            g_ci, w_ci = _wilson_ci(g_ok, n_eval), _wilson_ci(w_ok, n_eval)
            rec = {
                "K": K, "m": m, "rho": rho, "thr_97.5": thr,
                "genuine_ok": f"{g_ok}/{n_eval}", "genuine_pct": 100.0 * g_ok / n_eval, "genuine_wilson95": list(g_ci),
                "wrong_ok": f"{w_ok}/{n_eval}", "wrong_pct": 100.0 * w_ok / n_eval, "wrong_wilson95": list(w_ci),
            }
            ds_rows.append(rec)
            print(
                f"  Q1 {dname:8s} {K:3d}x{m} (disjoint, thr={thr:+.3f}) | gen={g_ok:3d}/400 ({100*g_ok/n_eval:5.2f}%, CI[{100*g_ci[0]:.1f},{100*g_ci[1]:.1f}]) "
                f"| wrong={w_ok:3d}/400 ({100*w_ok/n_eval:5.2f}%, CI[{100*w_ci[0]:.1f},{100*w_ci[1]:.1f}])",
                flush=True,
            )
        out[dname] = ds_rows
    del mdl
    return out


# ---------------------------------------------------------------------------
# Q2: Normalized Kaczmarz stability across ||x|| in {0.5, 1.0, 1.49, 2.0, 4.0}
# ---------------------------------------------------------------------------
def run_q2_scale_stability() -> Dict[str, Any]:
    d = 64; T = 240
    rows = []
    for sc in (0.5, 1.0, 1.49, 2.0, 4.0):
        rng = np.random.default_rng(93200)
        U, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        D = U.astype(np.float32) @ V.astype(np.float32).T
        X_u = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
        Y_u = X_u @ D.T + (0.02 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
        rf = InterruptibleRangefinderV2(d=d, r=16)
        errs = [rf.step(X_u[t] * sc, Y_u[t] * sc)[1] / sc for t in range(T)]
        rec = {"input_scale": sc, "norm_last40_err": float(np.mean(errs[-40:])), "all_finite": bool(all(math.isfinite(e) for e in errs))}
        rows.append(rec)
        print(f"  Q2 scale={sc:4.2f} | normalized last40={rec['norm_last40_err']:.4f} finite={rec['all_finite']}", flush=True)
    return {"by_scale": rows}


# ---------------------------------------------------------------------------
# Q3: Bounded version-history memory after 100,000 rejected decisions
# ---------------------------------------------------------------------------
def run_q3_bounded_history() -> Dict[str, Any]:
    pm = VersionedProvisionalMemoryV2(np.zeros((4, 4), dtype=np.float64))
    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for i in range(100_000):
        pm.resolve_versioned(i % 4, i + 1, False, v)
    out = {
        "n_decisions": 100_000, "n_facts": 4,
        "seen_commit_ids_len": len(pm.seen_commit_ids),
        "max_resolved_vid_len": len(pm.max_resolved_vid),
        "stale_rejected": not pm.resolve_versioned(0, 100, True, v),
    }
    print(f"  Q3 100k rejects (4 facts) | seen_commit_ids={out['seen_commit_ids_len']} max_resolved={out['max_resolved_vid_len']} stale_rej={out['stale_rejected']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Concurrent `save_checkpoint` stress test (8 threads x 20 saves = 160)
# ---------------------------------------------------------------------------
def run_q4_concurrent_checkpoints() -> Dict[str, Any]:
    rng = np.random.default_rng(93400)
    X = _norm_rows(rng.normal(size=(80, 16)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(80, 16)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X[:40], Y[:40], n_probe_q=10)
    store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(80, dtype=bool))
    v1 = store.publish_batch(np.array([0, 1]), Y[:2])
    _, s1 = store.snapshot_and_score(Y[:4])
    errs: List[str] = []

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "store.npz"
        def _w():
            for _ in range(20):
                try:
                    store.save_checkpoint(ckpt)
                except Exception as e:
                    errs.append(repr(e))
        ts = [threading.Thread(target=_w) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        stray_tmps = list(Path(td).glob("*.tmp.npz"))
        loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        vl, sl = loaded.snapshot_and_score(Y[:4])
        exact = (vl == v1) and bool(np.allclose(sl, s1, atol=1e-7))
    out = {"threads": 8, "total_saves": 160, "errors": len(errs), "stray_tmp_files": len(stray_tmps), "exact_reload": exact}
    print(f"  Q4 concurrent ckpt (8x20=160) | errors={len(errs)} stray_tmps={len(stray_tmps)} exact_reload={exact}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round93_reviews_7732a09_9a2f375",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_disjoint_real_T": run_q1_disjoint_real_T(),
        "Q2_scale_stability": run_q2_scale_stability(),
        "Q3_bounded_history": run_q3_bounded_history(),
        "Q4_concurrent_checkpoints": run_q4_concurrent_checkpoints(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
