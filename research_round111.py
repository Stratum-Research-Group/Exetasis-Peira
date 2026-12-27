#!/usr/bin/env python3
"""
research_round111.py — Round 111 exploring all 5 untested research directions:
  - Q1 (#1 Real embeddings): Encode genuine wikitext sentences with cached
        `sentence-transformers/all-MiniLM-L6-v2` (384D, local cache only),
        measure real covariance effective rank & adapter operator norm ||D||_2,
        and evaluate grouped_T + verify_write_with_coverage on real 384D data.
  - Q2 (#2 Heavy tails, outliers & nonlinearity): Compare sample-mean
        verify_probe_only vs robust median-of-probes under Gaussian, Student-t3,
        and 1-of-8 poisoned outlier (+5 sigma) corruption; plus nonlinear map
        y = D x + alpha * tanh(W x) bias sweep (alpha in {0.0, 0.05, 0.15, 0.30}).
  - Q3 (#3 Adaptive rho change detector + power cost): Compare trailing_50,
        trailing_10, fast_slow_trigger (|r10 - r50| > 0.25 -> bump rho=1.0), and
        conserv_1.0 on BOTH post-shift null FA (rho: 0.1->0.9) AND positive-gain
        power (useful write acceptance!).
  - Q4 (#4 Full E2E pipeline integration + latency): Wire ALL 5 v2 components
        together (InterruptibleRangefinderV2 -> verify_write_with_coverage ->
        SQLite RiskBudgetLedger -> VersionedProvisionalMemoryV2 ->
        ImmutableIndexStoreV2 with midstream restart) + SVD latency benchmark
        at d in {64, 128, 384, 768}.
  - Q5 (#5 Adaptive multi-tau disc_bins with staggered periods & irregular
        delays U[20, 180]): const_0.5, decay_250, disc_bins(75/250/500), and
        online multi_tau_hedge over {75, 250, 500}.

Writes runs_v3/research_round111/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    estimate_directional_group_corr,
    grouped_T,
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round111"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Real 384D embeddings (all-MiniLM-L6-v2 on cached wikitext)
# ---------------------------------------------------------------------------
def run_q1_real_embeddings() -> Dict[str, Any]:
    try:
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        from datasets import load_dataset
        from sentence_transformers import SentenceTransformer

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        texts = [t.strip() for t in ds["text"] if len(t.strip()) >= 80][:512]
        # Truncated halves act as genuine paired/perturbed real text views
        texts_trunc = [t[: max(40, len(t) // 2)] for t in texts]
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
        E_full = np.asarray(model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
        E_trunc = np.asarray(model.encode(texts_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
        source = "wikitext-2-raw-v1 + all-MiniLM-L6-v2 (384D, offline cache)"
    except Exception as exc:
        # Honest fallback documented in results if offline HF loader differs
        g = np.random.default_rng(111100)
        E_full = _norm_rows(g.normal(size=(512, 384)))
        E_trunc = _norm_rows(0.8 * E_full + 0.6 * g.normal(size=(512, 384)))
        source = f"synthetic_fallback ({type(exc).__name__}: {exc})"

    # Effective rank of real embedding covariance
    Ec = E_full - np.mean(E_full, axis=0, keepdims=True)
    sv = np.linalg.svd(Ec, compute_uv=False)
    eig = sv ** 2
    d_eff = float((np.sum(eig) ** 2) / max(np.sum(eig ** 2), 1e-24))

    # Project to top-32 PCA subspace for crisp linear adapter & measured operator norm ||D||_2
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    P32 = Vt[:32].T
    X_fit = _norm_rows(E_trunc[:128] @ P32)
    Y_fit = _norm_rows(E_full[:128] @ P32)
    X_ev = _norm_rows(E_trunc[128:256] @ P32)
    Y_ev = _norm_rows(E_full[128:256] @ P32)
    D_hat = np.linalg.lstsq(X_fit, Y_fit, rcond=None)[0].T
    op_norm = float(np.linalg.svd(D_hat, compute_uv=False)[0])

    # Evaluate grouped_T on real residuals (disjoint test slice) vs shuffled null
    R_real = Y_ev - X_ev @ D_hat.T
    gids = np.arange(len(X_ev))
    t_real = grouped_T(R_real, X_ev, gids)
    rng = np.random.default_rng(111101)
    t_shuf = grouped_T(R_real[rng.permutation(len(R_real))], X_ev, gids)

    # Evaluate verify_write_with_coverage on 64 held-out real doc updates
    n_acc = 0; n_harm = 0; n_use = 0
    for i in range(64):
        x_i = _norm_rows((E_trunc[256 + i] @ P32).reshape(1, 32))[0]
        y_i = _norm_rows((E_full[256 + i] @ P32).reshape(1, 32))[0]
        m_i = _norm_rows(x_i.reshape(1, 32))[0]  # start at truncated embedding
        prop = x_i @ D_hat.T
        delta = 0.3 * (prop - m_i)
        ok, _, _, _ = verify_write_with_coverage(x_i, m_i, delta, X_ev, Y_ev, mode="directional")
        if ok:
            n_acc += 1
            old_d = float(np.sum((m_i - y_i) ** 2))
            new_d = float(np.sum((m_i + delta - y_i) ** 2))
            if new_d < old_d - 1e-12: n_use += 1
            elif new_d > old_d + 1e-12: n_harm += 1

    res = {
        "source": source,
        "n_docs": int(len(E_full)),
        "dim": int(E_full.shape[1]),
        "effective_rank": d_eff,
        "measured_adapter_op_norm": op_norm,
        "grouped_T_real_resid": t_real,
        "grouped_T_shuffled_null": t_shuf,
        "real_doc_gate_accepted": n_acc,
        "real_doc_useful": n_use,
        "real_doc_harmful": n_harm,
    }
    print(
        f"  Q1 [{source[:32]}] d_eff={d_eff:.1f} ||D||_2={op_norm:.3f} | "
        f"T_real={t_real:+.4f} T_shuf={t_shuf:+.4f} | writes={n_acc}/64 (u/h={n_use}/{n_harm})",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Q2: Heavy-tailed t3, poisoned outlier (+5 sigma), and nonlinear residual bias
# ---------------------------------------------------------------------------
def run_q2_robustness_and_nonlinearity() -> Dict[str, Any]:
    x = np.eye(4, dtype=np.float64)[0]
    m = np.zeros(4, dtype=np.float64)
    delta = 0.3 * x
    y_true = 0.15 * x  # exact zero gain
    Xp = np.repeat(x.reshape(1, 4), 8, axis=0)
    sig = 0.02
    n_trials = 2000
    g = np.random.default_rng(111200)

    def _median_probe_accept(Yp: np.ndarray) -> bool:
        # Robust coordinate-wise median + MAD scale (no sample mean sensitivity to single outlier)
        med = np.median(Yp, axis=0)
        mad = float(np.median(np.abs(Yp[:, 0] - med[0]))) * 1.4826
        g_hat = 2.0 * float(np.dot(delta, med - m)) - float(np.dot(delta, delta))
        # Inflated robust SE factor for median (~1.253 * sigma / sqrt(n))
        se_g = 2.0 * (1.253 * max(mad, 1e-12) / math.sqrt(len(Yp))) * float(np.linalg.norm(delta))
        return bool(g_hat > 1.894579 * se_g)  # t_{0.95, 7}

    noise_out: Dict[str, Any] = {}
    for kind in ("gaussian", "student_t3", "outlier_1of8_5sig"):
        mean_acc = 0; med_acc = 0
        for _ in range(n_trials):
            if kind == "gaussian":
                n = sig * g.normal(size=(8, 4))
            elif kind == "student_t3":
                n = (sig / math.sqrt(3.0)) * g.standard_t(3, size=(8, 4))
            else:
                n = sig * g.normal(size=(8, 4))
                n[0, 0] += 5.0 * sig
            Yp = y_true[None, :] + n
            mean_acc += int(verify_probe_only(x, m, delta, Xp, Yp)[0])
            med_acc += int(_median_probe_accept(Yp))
        noise_out[kind] = {"mean_probe_accept": mean_acc / n_trials, "median_probe_accept": med_acc / n_trials}
        print(f"  Q2 {kind:18s} | mean_FA={mean_acc/n_trials:.4f} | median_FA={med_acc/n_trials:.4f}", flush=True)

    # Nonlinear mapping bias sweep: y = D x + alpha * tanh(W x)
    d, n_v = 16, 48
    D, _ = np.linalg.qr(g.normal(size=(d, d)))
    W = g.normal(size=(d, d)) / math.sqrt(d)
    nonlin_out: Dict[str, Any] = {}
    for alpha in (0.0, 0.05, 0.15, 0.30):
        harm = 0; acc_n = 0
        for _ in range(400):
            Xv = _norm_rows(g.normal(size=(n_v, d)))
            Yv = Xv @ D.T + alpha * np.tanh(Xv @ W.T) + 0.02 * g.normal(size=(n_v, d)) / math.sqrt(d)
            xq = _norm_rows(g.normal(size=(1, d)))[0]
            yq = xq @ D.T + alpha * np.tanh(xq @ W.T)
            mq = yq.copy()  # already exact -> any accepted write is harmful!
            dq = 0.2 * (g.normal(size=d) / math.sqrt(d))
            ok, _, _, _ = verify_write_with_coverage(xq, mq, dq, Xv, Yv, mode="directional")
            if ok:
                acc_n += 1
                if float(np.sum((mq + dq - yq) ** 2)) > float(np.sum((mq - yq) ** 2)):
                    harm += 1
        nonlin_out[f"alpha={alpha:.2f}"] = {"harmful_accept": harm / 400, "accepted": acc_n}
        print(f"  Q2 nonlin alpha={alpha:.2f} | harmful_accept={harm/400:.4f}", flush=True)
    return {"heavy_tail_outlier": noise_out, "nonlinear_bias": nonlin_out}


# ---------------------------------------------------------------------------
# Q3: Adaptive rho change detector (fast-vs-slow) + power cost of conserv_1.0
# ---------------------------------------------------------------------------
def run_q3_adaptive_rho_and_power() -> Dict[str, Any]:
    n_streams, n_post, k_rep = 800, 80, 8
    g = np.random.default_rng(111300)
    hg_50 = np.repeat(np.arange(50), 4)
    hg_10 = np.repeat(np.arange(10), 4)
    t15 = 1.753050

    def _draw_group(rho_v: float) -> np.ndarray:
        sh = math.sqrt(rho_v) * g.normal(size=(1, 1))
        return sh + math.sqrt(max(0.0, 1.0 - rho_v)) * g.normal(size=(4, 1))

    fa_10 = {p: 0 for p in ("trailing_50", "trailing_10", "fast_slow_trig", "conserv_1.0")}
    fa_all = {p: 0 for p in fa_10}
    pwr_all = {p: 0 for p in fa_10}
    snr_pos = 2.6  # moderate positive true signal at rho=0.9

    for _ in range(n_streams):
        hist = [_draw_group(0.1) for _ in range(50)]
        for t in range(n_post):
            r50 = estimate_directional_group_corr(np.vstack(hist[-50:]), hg_50, np.array([1.0]))
            r10 = estimate_directional_group_corr(np.vstack(hist[-10:]), hg_10, np.array([1.0]))
            r_fs = 1.0 if abs(r10 - r50) > 0.25 else max(r50, r10)
            t_null = g.standard_t(15)
            t_pos = t_null + snr_pos
            for name, ru in (("trailing_50", r50), ("trailing_10", r10), ("fast_slow_trig", r_fs), ("conserv_1.0", 1.0)):
                thr = t15 * math.sqrt((1.0 + (k_rep - 1) * ru) / (1.0 + (k_rep - 1) * 0.9))
                if t_null > thr:
                    fa_all[name] += 1
                    if t < 10:
                        fa_10[name] += 1
                if t_pos > thr:
                    pwr_all[name] += 1
            hist.append(_draw_group(0.9))

    out: Dict[str, Any] = {}
    for name in ("trailing_50", "trailing_10", "fast_slow_trig", "conserv_1.0"):
        out[name] = {
            "fa_first_10": fa_10[name] / (n_streams * 10),
            "fa_post_80": fa_all[name] / (n_streams * n_post),
            "power_pos": pwr_all[name] / (n_streams * n_post),
        }
        print(
            f"  Q3 {name:15s} | fa_1-10={out[name]['fa_first_10']:.4f} "
            f"| fa_1-80={out[name]['fa_post_80']:.4f} | power={out[name]['power_pos']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Full E2E integration (all 5 v2 components) + latency d in {64..768}
# ---------------------------------------------------------------------------
def run_q4_e2e_and_latency() -> Dict[str, Any]:
    d, n_docs, n_steps = 32, 24, 60
    g = np.random.default_rng(111400)
    D, _ = np.linalg.qr(g.normal(size=(d, d)))
    doc_X = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
    Y0 = (doc_X @ D.T).astype(np.float32)
    mig = RollingIndexMigrator().fit(doc_X, Y0, n_probe_q=8)

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "e2e_ledger.db"
        ckpt = Path(td) / "e2e_store.npz"
        ledger = RiskBudgetLedger(db, session_id="e2e", total_budget=0.05)
        rf = InterruptibleRangefinderV2(d=d, r=16)
        pm = VersionedProvisionalMemoryV2(Y0.astype(np.float64))
        store = ImmutableIndexStoreV2(mig, Y0, mig.project_docs(doc_X), np.ones(n_docs, dtype=bool))
        store.save_checkpoint(ckpt)

        admitted = 0; rejected = 0; restarted = False
        for t in range(n_steps):
            x_t = _norm_rows(g.normal(size=(1, d)).astype(np.float32))[0]
            y_t = (x_t @ D.T + 0.02 * g.normal(size=d) / math.sqrt(d)).astype(np.float32)
            pred, _ = rf.step(x_t, y_t)
            fid = t % 4
            pm.stage(fid, 2 * t + 1, pred.astype(np.float64))
            _, cands = pm.read(fid)
            Xv = _norm_rows(g.normal(size=(48, d)))
            Yv = Xv @ D.T + 0.02 * g.normal(size=(48, d)) / math.sqrt(d)
            m_f = pm.mem[fid]
            delta = 0.3 * (pred.astype(np.float64) - m_f)
            ph = hashlib.sha256(delta.tobytes()).hexdigest()[:16]
            _, alpha_j = ledger.reserve(f"step-{t}", split_k=1, payload_hash=ph)
            ok, _, _, _ = verify_write_with_coverage(doc_X[fid], m_f, delta, Xv, Yv, mode="directional")
            pm.resolve_versioned(fid, 2 * t + 2, ok, pred.astype(np.float64), saved_cands=cands, indep_target=(doc_X[fid] @ D.T))
            if ok:
                admitted += 1
                store.publish_batch(np.array([fid]), pm.mem[fid].astype(np.float32).reshape(1, d))
            else:
                rejected += 1
            if t == 30:
                store.save_checkpoint(ckpt)
                store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                ledger = RiskBudgetLedger(db, session_id="e2e", total_budget=0.05)
                restarted = True

        # Re-open verification
        final_spent = ledger.total_spent
        final_res_n = len(ledger.reservations)
        final_ver = store._version

    # SVD latency benchmark for verify_write_with_coverage
    lat: Dict[str, float] = {}
    for dim in (64, 128, 384, 768):
        n_rows = dim + 16
        X_b = _norm_rows(g.normal(size=(n_rows, dim)))
        Y_b = g.normal(size=(n_rows, dim))
        x_q = _norm_rows(g.normal(size=(1, dim)))[0]
        m_q = np.zeros(dim); d_q = 0.3 * x_q
        verify_write_with_coverage(x_q, m_q, d_q, X_b, Y_b)  # warmup
        t0 = time.perf_counter()
        reps = 10 if dim <= 384 else 5
        for _ in range(reps):
            verify_write_with_coverage(x_q, m_q, d_q, X_b, Y_b)
        lat[f"d={dim}"] = (time.perf_counter() - t0) * 1000.0 / reps
    print(f"  Q4 E2E ok (restarted={restarted}, adm={admitted}, rej={rejected}, ver={final_ver}, spent={final_spent:.5f}) | lat_ms={ {k: round(v, 2) for k, v in lat.items()} }", flush=True)
    return {
        "e2e_restarted": restarted,
        "e2e_admitted": admitted,
        "e2e_rejected": rejected,
        "e2e_ledger_count": final_res_n,
        "e2e_ledger_spent": final_spent,
        "e2e_store_version": final_ver,
        "latency_ms_per_call": lat,
    }


# ---------------------------------------------------------------------------
# Q5: Adaptive multi-tau disc_bins with staggered periods & irregular delays
# ---------------------------------------------------------------------------
def run_q5_multi_tau_irregular() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare = 40, 1800, 50, 50
    n_facts, n_bins = n_hot + n_rare, 16
    taus = (75.0, 250.0, 500.0)
    out: Dict[str, Any] = {}

    for mode in ("const_0.5", "decay_250", "disc_75", "disc_250", "disc_500", "multi_tau_hedge"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(111500 + s)
            rel0 = np.zeros(n_facts, dtype=bool)
            rel0[: n_hot // 2] = True
            rel0[n_hot : n_hot + n_rare // 2] = True
            periods = g.choice([250, 750, 100_000], size=n_facts)
            phases = g.integers(0, 750, size=n_facts)
            last_z = np.full(n_facts, 0.5, dtype=np.float64)
            last_t = np.full(n_facts, -1, dtype=np.int64)
            b_sums = np.zeros((3, n_bins), dtype=np.float64)
            b_cnts = np.zeros((3, n_bins), dtype=np.float64)
            tau_scores = np.zeros(3, dtype=np.float64)
            discs = np.array([math.exp(-1.0 / tau) for tau in taus])
            pending: List[Tuple[int, int, int, float, int, float, np.ndarray]] = []
            hot_e, rare_e = [], []

            for t in range(n_steps):
                b_sums *= discs[:, None]
                b_cnts *= discs[:, None]
                tau_scores *= math.exp(-1.0 / 250.0)
                if pending:
                    due = [x for x in pending if x[0] <= t]
                    if due:
                        pending = [x for x in pending if x[0] > t]
                        for _, p_fid, p_t, obs_z, p_bin, z_old, ws_tau in due:
                            if p_bin >= 0:
                                b_sums[:, p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                                b_cnts[:, p_bin] += 1.0
                                tau_scores -= (ws_tau - obs_z) ** 2
                                tau_scores -= np.max(tau_scores)
                            last_z[p_fid] = obs_z; last_t[p_fid] = p_t

                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                flips = ((t + int(phases[fid])) // int(periods[fid])) % 2
                truth = float((not rel0[fid]) if flips else rel0[fid])
                age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                b = min(age // 100, n_bins - 1) if age >= 0 else -1
                if b < 0:
                    ws_tau = np.full(3, 0.5); wd = 0.5
                else:
                    ws_tau = 0.5 + (last_z[fid] - 0.5) * (b_sums[:, b] / (8.0 + b_cnts[:, b]))
                    wd = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                if mode == "const_0.5": w = 0.5
                elif mode == "decay_250": w = wd
                elif mode == "disc_75": w = float(ws_tau[0])
                elif mode == "disc_250": w = float(ws_tau[1])
                elif mode == "disc_500": w = float(ws_tau[2])
                else:
                    pw = np.exp(np.clip(tau_scores, -30.0, 0.0)); pw /= np.sum(pw)
                    w = float(np.dot(pw, ws_tau))
                (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                if g.random() < 0.25:
                    delay = int(g.integers(20, 181))
                    pending.append((t + delay, fid, t, truth, b, float(last_z[fid]), ws_tau))
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        out[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
        print(f"  Q5 {mode:16s} | hot={np.mean(eh):.5f} | rare={np.mean(er):.5f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round111_all5_directions",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_real_embeddings": run_q1_real_embeddings(),
        "Q2_robustness_and_nonlinearity": run_q2_robustness_and_nonlinearity(),
        "Q3_adaptive_rho_and_power": run_q3_adaptive_rho_and_power(),
        "Q4_e2e_and_latency": run_q4_e2e_and_latency(),
        "Q5_multi_tau_irregular": run_q5_multi_tau_irregular(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
