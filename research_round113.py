#!/usr/bin/env python3
"""
research_round113.py — Round 113 addressing review commit 5dcd89b:
  - Q1 (Critical): Continuous correlation minimization over [0, 1] on rotated
        7-batch designs [1,2,3,4,8,16,32] — counts cases where endpoints
        {0.0, 1.0} both accept while an interior correlation rho in (0, 1)
        rejects (caught by verify_probe_only_minimax_corr!).
  - Q2 (Critical): Non-overridable alpha allowance test (passing weaker
        t_margin=1.746 alongside alpha=0.00008333) + marginal threshold
        sensitivity.
  - Q3 (High): Report-disjoint real 384D MiniLM compressed retrieval across
        dimensions d in {16, 32, 64, 384} comparing original vs normalized
        adapter (top-1, mean rank, MRR, and float32 index bytes).
  - Q4 (High): Watermarked decay_250 vs watermarked disc_bins (40 paired
        streams, irregular delays U[20, 180]) separating ordering correctness
        from prediction quality.
  - Q5 (Medium): Independent OPENBLAS_NUM_THREADS x OMP_NUM_THREADS sweep at
        d=384 with decision parity verification vs 1 thread.

Writes runs_v3/research_round113/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    verify_probe_only,
    verify_probe_only_minimax_corr,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round113"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Endpoint-only vs continuous correlation minimization
# ---------------------------------------------------------------------------
def run_q1_interior_corr_search() -> Dict[str, Any]:
    sizes = [1, 2, 3, 4, 8, 16, 32]
    bids = np.concatenate([np.full(sz, k, dtype=np.int64) for k, sz in enumerate(sizes)])
    n_trials = 800
    g = np.random.default_rng(113300)
    Q, _ = np.linalg.qr(g.normal(size=(7, 2)))
    X_rows = np.vstack([np.repeat(Q[k : k + 1], sz, axis=0) for k, sz in enumerate(sizes)])
    x = Q[0]; m = np.zeros(2); delta = 0.3 * x; y_true = 0.15 * x
    sig = 0.04

    ep_acc = 0; mm_acc = 0; missed_interior = 0
    example = None
    for idx in range(n_trials):
        parts = []
        for k, sz in enumerate(sizes):
            sh = sig * math.sqrt(0.25) * g.normal(size=(1, 2))
            ind = sig * math.sqrt(0.75) * g.normal(size=(sz, 2))
            parts.append((y_true[None, :] if k == 0 else np.zeros((1, 2))) + sh + ind)
        Y_rows = np.vstack(parts)
        ok0 = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=0.0)[0]
        ok1 = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=1.0)[0]
        both_ep = ok0 and ok1
        ok_mm, worst_r, worst_m = verify_probe_only_minimax_corr(x, m, delta, X_rows, Y_rows, bids)
        ep_acc += int(both_ep); mm_acc += int(ok_mm)
        if both_ep and not ok_mm:
            missed_interior += 1
            if example is None:
                example = {"sample_idx": idx, "worst_rho": worst_r, "worst_margin": worst_m}

    res = {
        "n_trials": n_trials,
        "endpoint_accept": ep_acc,
        "continuous_minimax_accept": mm_acc,
        "endpoints_missed_interior": missed_interior,
        "example": example,
    }
    print(f"  Q1 ep_acc={ep_acc} | cont_mm_acc={mm_acc} | missed_interior={missed_interior} | ex={example}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q2: Non-overridable alpha allowance check
# ---------------------------------------------------------------------------
def run_q2_non_overridable_alpha() -> Dict[str, Any]:
    g = np.random.default_rng(113200)
    d, n = 16, 32
    Xv = _norm_rows(g.normal(size=(n, d)))
    x = _norm_rows(g.normal(size=(1, d)))[0]
    m = np.zeros(d); delta = 0.3 * x
    U, sv, Vt = np.linalg.svd(Xv, full_matrices=False)
    h = x @ ((Vt.T / sv[None, :]) @ U.T)
    w = g.normal(size=n); w -= U @ (U.T @ w); w /= np.linalg.norm(w)
    se_tgt = 0.05
    e_norm = se_tgt * math.sqrt(n - d) / (2.0 * float(np.linalg.norm(h)) * float(np.linalg.norm(delta)))
    E = np.outer(w, delta / float(np.linalg.norm(delta)) * e_norm)
    y_hat = (2.0 * se_tgt + float(np.dot(delta, delta))) * (delta / (2.0 * float(np.dot(delta, delta))))
    Yv = Xv @ (np.outer(y_hat, x) / float(np.dot(x, x))).T + E

    ok_a05 = verify_write_with_coverage(x, m, delta, Xv, Yv, alpha=0.05)[0]
    ok_a24 = verify_write_with_coverage(x, m, delta, Xv, Yv, alpha=0.00008333)[0]
    ok_ovr = verify_write_with_coverage(x, m, delta, Xv, Yv, t_margin=1.746, alpha=0.00008333)[0]
    res = {"alpha_0.05": bool(ok_a05), "alpha_dec24": bool(ok_a24), "weak_override_blocked": bool(not ok_ovr)}
    print(f"  Q2 alpha_0.05={ok_a05} | alpha_dec24={ok_a24} | weak_override_blocked={not ok_ovr}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q3: Report-disjoint real 384D MiniLM compressed retrieval
# ---------------------------------------------------------------------------
def run_q3_report_disjoint_compression() -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    # Track source report ID for strict report-disjoint split
    rows: List[Tuple[str, str]] = []
    seen = set()
    for p in sorted((REPO_ROOT / "docs").glob("research-round*.md")):
        for block in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            s = " ".join(block.strip().split())
            if 90 <= len(s) <= 500 and s not in seen:
                seen.add(s)
                rows.append((p.name, s))
    reports = sorted({r for r, _ in rows})
    fit_reps = set(reports[: len(reports) // 2])
    fit_texts = [s for r, s in rows if r in fit_reps][:160]
    ev_texts = [s for r, s in rows if r not in fit_reps][:160]
    fit_trunc = [t[: max(45, int(0.6 * len(t)))] for t in fit_texts]
    ev_trunc = [t[: max(45, int(0.6 * len(t)))] for t in ev_texts]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    Ef_full = np.asarray(model.encode(fit_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    Ef_tr = np.asarray(model.encode(fit_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    Ee_full = np.asarray(model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    Ee_tr = np.asarray(model.encode(ev_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

    mu = np.mean(Ef_full, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ef_full - mu, full_matrices=False)
    out: Dict[str, Any] = {"n_fit": len(fit_texts), "n_eval": len(ev_texts), "by_dim": {}}

    def _ret_stats(Q: np.ndarray, D: np.ndarray) -> Dict[str, float]:
        sims = _norm_rows(Q) @ _norm_rows(D).T
        ranks = [int(np.sum(sims[i] > sims[i, i])) + 1 for i in range(len(D))]
        return {
            "top1": int(sum(r == 1 for r in ranks)),
            "mean_rank": float(np.mean(ranks)),
            "mrr": float(np.mean([1.0 / r for r in ranks])),
            "index_bytes_fp32": int(D.shape[0] * D.shape[1] * 4),
        }

    for dim in (16, 32, 64):
        P = Vt[:dim].T
        Xf = _norm_rows(Ef_tr @ P); Yf = _norm_rows(Ef_full @ P)
        Xe = _norm_rows(Ee_tr @ P); Ye = _norm_rows(Ee_full @ P)
        D_hat = np.linalg.lstsq(Xf, Yf, rcond=None)[0].T
        Ya = _norm_rows(Xe @ D_hat.T)
        out["by_dim"][f"d={dim}"] = {"orig": _ret_stats(Xe, Ye), "adapter_norm": _ret_stats(Ya, Ye)}
        print(
            f"  Q3 d={dim:3d} | orig top1={out['by_dim'][f'd={dim}']['orig']['top1']}/{len(ev_texts)} (rk={out['by_dim'][f'd={dim}']['orig']['mean_rank']:.3f}) "
            f"| adap top1={out['by_dim'][f'd={dim}']['adapter_norm']['top1']}/{len(ev_texts)} (rk={out['by_dim'][f'd={dim}']['adapter_norm']['mean_rank']:.3f})",
            flush=True,
        )
    out["by_dim"]["d=384"] = {"orig": _ret_stats(Ee_tr, Ee_full)}
    print(f"  Q3 d=384 | orig top1={out['by_dim']['d=384']['orig']['top1']}/{len(ev_texts)} (rk={out['by_dim']['d=384']['orig']['mean_rank']:.3f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Watermarked decay_250 vs watermarked disc_bins (U[20, 180] delays)
# ---------------------------------------------------------------------------
def run_q4_watermarked_temporal() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare = 40, 1800, 50, 50
    n_facts, n_bins = n_hot + n_rare, 16
    disc = math.exp(-1.0 / 250.0)
    out: Dict[str, Any] = {}
    for mode in ("wm_decay_250", "wm_disc_bins"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(113400 + s)
            rel0 = np.zeros(n_facts, dtype=bool)
            rel0[: n_hot // 2] = True; rel0[n_hot : n_hot + n_rare // 2] = True
            periods = g.choice([250, 750, 100_000], size=n_facts)
            phases = g.integers(0, 750, size=n_facts)
            last_z = np.full(n_facts, 0.5); last_t = np.full(n_facts, -1, dtype=np.int64)
            b_sum = np.zeros(n_bins); b_cnt = np.zeros(n_bins); scores = np.zeros(3)
            pending: List[Tuple[int, int, int, float, int, float, np.ndarray]] = []
            hot_e, rare_e = [], []
            for t in range(n_steps):
                scores *= disc; b_sum *= disc; b_cnt *= disc
                if pending:
                    due = [x for x in pending if x[0] <= t]
                    if due:
                        pending = [x for x in pending if x[0] > t]
                        for _, pf, pt, oz, pb, zo, ex_p in due:
                            if pb >= 0:
                                b_sum[pb] += (2.0 * zo - 1.0) * (2.0 * oz - 1.0); b_cnt[pb] += 1.0
                                scores -= (ex_p - oz) ** 2; scores -= np.max(scores)
                            if pt > last_t[pf]:
                                last_z[pf] = oz; last_t[pf] = pt
                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                truth = float((not rel0[fid]) if (((t + int(phases[fid])) // int(periods[fid])) % 2) else rel0[fid])
                age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                b = min(age // 100, n_bins - 1) if age >= 0 else -1
                if b < 0: ws = wd = 0.5
                else:
                    ws = 0.5 + (last_z[fid] - 0.5) * (b_sum[b] / (8.0 + b_cnt[b]))
                    wd = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                ex = np.array([ws, wd, 0.5])
                if mode == "wm_decay_250": w = wd
                else:
                    pw = np.exp(np.clip(scores, -30.0, 0.0)); pw /= np.sum(pw)
                    w = float(np.dot(pw, ex))
                (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                if g.random() < 0.25:
                    pending.append((t + int(g.integers(20, 181)), fid, t, truth, b, float(last_z[fid]), ex))
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        out[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
        print(f"  Q4 {mode:14s} | hot={np.mean(eh):.5f} | rare={np.mean(er):.5f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Independent OPENBLAS_NUM_THREADS x OMP_NUM_THREADS sweep at d=384
# ---------------------------------------------------------------------------
def run_q5_independent_thread_sweep() -> Dict[str, Any]:
    code = (
        "import json, time, numpy as np\n"
        "from manifold_v1 import _norm_rows\n"
        "from manifold_v2 import verify_write_with_coverage\n"
        "g = np.random.default_rng(113500)\n"
        "X = _norm_rows(g.normal(size=(400, 384)))\n"
        "Y = g.normal(size=(400, 384))\n"
        "xq = _norm_rows(g.normal(size=(1, 384)))[0]\n"
        "mq = np.zeros(384); dq = 0.3 * xq\n"
        "ref = verify_write_with_coverage(xq, mq, dq, X, Y)\n"
        "ts = []\n"
        "for _ in range(10):\n"
        "    t0 = time.perf_counter()\n"
        "    verify_write_with_coverage(xq, mq, dq, X, Y)\n"
        "    ts.append((time.perf_counter() - t0) * 1000.0)\n"
        "print(json.dumps({'med_ms': float(np.median(ts)), 'p95_ms': float(np.percentile(ts, 95)), 'ok': bool(ref[0])}))\n"
    )
    out: Dict[str, Any] = {}
    for ob in ("1", "2", "4"):
        for omp in ("1", "4"):
            env = os.environ.copy()
            env["OPENBLAS_NUM_THREADS"] = ob
            env["OMP_NUM_THREADS"] = omp
            raw = subprocess.check_output([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, text=True)
            rec = json.loads(raw.strip().splitlines()[-1])
            out[f"ob={ob}_omp={omp}"] = rec
            print(f"  Q5 ob={ob} omp={omp} | med={rec['med_ms']:.1f}ms p95={rec['p95_ms']:.1f}ms", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round113_review_5dcd89b",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_interior_corr_search": run_q1_interior_corr_search(),
        "Q2_non_overridable_alpha": run_q2_non_overridable_alpha(),
        "Q3_report_disjoint_compression": run_q3_report_disjoint_compression(),
        "Q4_watermarked_temporal": run_q4_watermarked_temporal(),
        "Q5_independent_thread_sweep": run_q5_independent_thread_sweep(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
