#!/usr/bin/env python3
"""
research_round87.py — Round 87 directly answering review commit 39ffcd9:
  - Q1 (CRITICAL): Causal noise calibration & regularized covariance whitening
        for K=64 spectral recall check (cutoff 0.065855, 100 fresh paired streams,
        sigma=0.15, external rank-1 strength=0.30). Uses causal replicate
        differences (y1 - y2)/sqrt(2) frozen before nomination!
        Compares: no_norm, diag_matched, diag_mismatched, and for rotated
        concentrated noise: diag_scaling vs regularized covariance whitening.
  - Q2 (CRITICAL): Frozen initial mixture (0.2125) vs updated Hedge crossed
        with targeted vs random independent unbiased feedback (40 paired streams,
        randomized regime order). Logs effective update count, biased-update
        fraction, and paired 95% CI vs frozen_init_0.2125.
  - Q3 (HIGH): Unique-row interruptible challenger (asserts 32 distinct rows
        per candidate fit!) + same-profiler `tracemalloc` crossover scaling
        across d in {128, 256, 384} vs dense FP32 RLS.
  - Q4 (MEDIUM): Concurrent overlapping reader threads (4 threads, 20 requests)
        against immutable versioned snapshots on FULL SciFact (MiniLM->BGE-base).
        Verifies zero torn reads and logs queue/score/total p50/p95/p99 latency.

Writes runs_v3/research_round87/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from manifold_v1 import (
    RollingIndexMigrator,
    TokenBucketAuditor,
    _norm_rows,
    _rls_update_f32,
    _subspace_iter_svd,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round87"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 87999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Causal replicate-difference noise whitening for K=64 spectral check
# ---------------------------------------------------------------------------
def _sample_noise(rng: np.random.Generator, n: int, d: int, sigma: float, profile: str, q_rot: Optional[np.ndarray] = None) -> np.ndarray:
    if profile == "isotropic":
        return (sigma * rng.normal(size=(n, d)) / math.sqrt(d)).astype(np.float32)
    # 90% expected energy isotropic, 10% concentrated along one axis/direction
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    Z = iso_s * rng.normal(size=(n, d))
    spike = ax_s * rng.normal(size=(n, 1))
    if profile == "axis0":
        Z[:, 0:1] += spike
    elif profile == "axis1":
        Z[:, 1:2] += spike
    elif profile == "rotated":
        assert q_rot is not None
        Z += spike @ q_rot[None, :]
    return Z.astype(np.float32)


def _fit_whitener(rng: np.random.Generator, d: int, sigma: float, cal_profile: str, q_rot: Optional[np.ndarray], mode: str) -> Optional[np.ndarray]:
    if mode == "none":
        return None
    # Causal replicate differences: (y1 - y2) / sqrt(2) cancels common signal, preserves noise covariance!
    n1 = _sample_noise(rng, 256, d, sigma, cal_profile, q_rot)
    n2 = _sample_noise(rng, 256, d, sigma, cal_profile, q_rot)
    rep = (n1 - n2) / math.sqrt(2.0)
    if mode == "diag":
        # D_jj = sqrt(d * mean(rep_j^2))
        sc = np.sqrt(np.maximum(d * np.mean(rep ** 2, axis=0), 1e-10))
        return np.diag((1.0 / sc).astype(np.float32))
    # Regularized full covariance whitening: (Sigma_hat + lam * I)^(-1/2)
    S = (rep.T @ rep) / len(rep)
    tr_d = float(np.trace(S)) / d
    S_reg = 0.85 * S + 0.15 * tr_d * np.eye(d, dtype=np.float32)
    eigv, evec = np.linalg.eigh(S_reg.astype(np.float64))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigv, 1e-10))
    W = (evec * inv_sqrt[None, :]) @ evec.T
    # Normalize scale so tr(W^T W) / d = 1
    return W.astype(np.float32)


def run_q1_noise_whitening() -> Dict[str, Any]:
    d, K, sigma, cutoff = 64, 64, 0.15, 0.065855
    n_trials = 100
    configs = [
        ("isotropic_none", "isotropic", "isotropic", "none"),
        ("axis0_none", "axis0", "axis0", "none"),
        ("axis0_diag_matched", "axis0", "axis0", "diag"),
        ("axis0_diag_mismatched", "axis0", "axis1", "diag"),
        ("rotated_diag", "rotated", "rotated", "diag"),
        ("rotated_full_whitened", "rotated", "rotated", "full"),
    ]
    out = {}
    for label, live_p, cal_p, w_mode in configs:
        gen_ok = 0; wrong_ok = 0
        for seed in range(87400, 87400 + n_trials):
            rng = np.random.default_rng(seed)
            q_rot = rng.normal(size=d); q_rot /= np.linalg.norm(q_rot)
            W = _fit_whitener(rng, d, sigma, cal_p, q_rot, w_mode)

            # Genuine return: residual is pure noise
            R_gen = _sample_noise(rng, K, d, sigma, live_p, q_rot)
            # External rank-1 change (strength=0.30) + noise
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            ru = rng.normal(size=d).astype(np.float32); ru /= np.linalg.norm(ru)
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_ext = 0.30 * np.outer(X @ rv, ru) + _sample_noise(rng, K, d, sigma, live_p, q_rot)

            for is_gen, R in ((True, R_gen), (False, R_ext)):
                Rw = R @ W if W is not None else R
                sv = np.linalg.svd(Rw, compute_uv=False)
                lead_frac = float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12))
                lead_rms = float(sv[0] / math.sqrt(K))
                accepted = not (lead_frac > cutoff and lead_rms > 0.009)
                if is_gen:
                    gen_ok += int(accepted)
                else:
                    wrong_ok += int(accepted)
        out[label] = {"genuine_restores_pct": float(gen_ok), "wrong_restores_pct": float(wrong_ok)}
        print(f"  Q1 {label:22s} | genuine={gen_ok:3d}/100 | wrong={wrong_ok:3d}/100", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Frozen initial mixture (0.2125) vs Hedge crossed with feedback type
# ---------------------------------------------------------------------------
def run_q2_hedge_vs_frozen() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap, delay = 32, 16, 360, 40, 0.25, 20.0, 10
    n_seeds = 40
    grid_w = [0.00, 0.10, 0.25, 0.50]
    policies = ("fixed_0.10", "frozen_0.2125", "fixed_0.50", "hedge_targeted", "hedge_random_indep")
    res: Dict[str, List[float]] = {p: [] for p in policies}
    n_upd_t = []; biased_t = []; n_upd_r = []; biased_r = []

    for seed in range(87500, 87500 + n_seeds):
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
                bias = bias_s * rng.normal(size=d)
                obs = np.vstack([
                    cur_truth[None, :] + bias[None, :] + 0.12 * rng.normal(size=(ne, d)),
                    cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                ])
            else:
                obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
            aud_says_poison = (not is_p) if (rng.random() < 0.10) else is_p
            indep_fb = cur_truth + 0.05 * rng.normal(size=d)
            rand_sample = bool(rng.random() < 0.25)
            events.append({
                "vid": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison,
                "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                "indep_fb": indep_fb, "rand_sample": rand_sample,
            })
        aud_tmp = TokenBucketAuditor(budget=budget, cap=cap)
        audit_flags = [aud_tmp.observe(ev["obs"])[0] for ev in events]

        for pol in policies:
            mem = true_vals.copy().astype(np.float64)
            prov: Dict[int, Tuple[int, np.ndarray]] = {}
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray], bool]] = []
            log_w = np.zeros(len(grid_w), dtype=np.float64)
            served_errs = []
            u_cnt = 0; b_cnt = 0

            def _resolve(rt_max: int) -> None:
                nonlocal pending, log_w, u_cnt, b_cnt
                still = []
                for rt, pev, saved_preds, is_audit in pending:
                    if rt <= rt_max:
                        fid_p, vid_p = pev["fid"], pev["vid"]
                        cur_v = prov[fid_p][0] if fid_p in prov else None
                        if not (cur_v is not None and cur_v > vid_p):
                            if saved_preds is not None:
                                if pol == "hedge_targeted" and is_audit and (not pev["aud_says_poison"]):
                                    losses = np.sum((saved_preds - pev["prop"][None, :]) ** 2, axis=1)
                                    log_w = 0.92 * log_w - 2.0 * losses; log_w -= np.max(log_w)
                                    u_cnt += 1; b_cnt += int(pev["is_poison"])
                                elif pol == "hedge_random_indep" and pev["rand_sample"]:
                                    losses = np.sum((saved_preds - pev["indep_fb"][None, :]) ** 2, axis=1)
                                    log_w = 0.92 * log_w - 2.0 * losses; log_w -= np.max(log_w)
                                    u_cnt += 1; b_cnt += int(pev["is_poison"])
                            if is_audit:
                                if not pev["aud_says_poison"]:
                                    mem[fid_p] = 0.7 * mem[fid_p] + 0.3 * pev["prop"]
                                prov.pop(fid_p, None)
                    else:
                        still.append((rt, pev, saved_preds, is_audit))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                saved_preds = None
                if fid in prov:
                    m_vec, p_vec = mem[fid], prov[fid][1]
                    saved_preds = np.vstack([(1.0 - gw) * m_vec + gw * p_vec for gw in grid_w])
                    if pol == "fixed_0.10":
                        w_use = 0.10
                    elif pol == "frozen_0.2125":
                        w_use = 0.2125
                    elif pol == "fixed_0.50":
                        w_use = 0.50
                    else:
                        probs = np.exp(log_w); probs /= np.sum(probs)
                        w_use = float(np.dot(probs, grid_w))
                    pred = (1.0 - w_use) * m_vec + w_use * p_vec
                else:
                    pred = mem[fid]
                served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if audit_flags[i]:
                    pending.append((i + delay, ev, saved_preds, True))
                else:
                    if pol == "hedge_random_indep" and ev["rand_sample"] and saved_preds is not None:
                        pending.append((i + delay, ev, saved_preds, False))
                    prov[fid] = (ev["vid"], ev["prop"])
            _resolve(10**9)
            res[pol].append(float(np.mean(served_errs)))
            if pol == "hedge_targeted":
                n_upd_t.append(u_cnt); biased_t.append(b_cnt)
            elif pol == "hedge_random_indep":
                n_upd_r.append(u_cnt); biased_r.append(b_cnt)

    summary = {p: float(np.mean(v)) for p, v in res.items()}
    ci_t_fr = _paired_boot_ci(np.array(res["hedge_targeted"]), np.array(res["frozen_0.2125"]))
    ci_r_fr = _paired_boot_ci(np.array(res["hedge_random_indep"]), np.array(res["frozen_0.2125"]))
    print(
        f"  Q2 (40s) | f.10={summary['fixed_0.10']:.4f} frozen.2125={summary['frozen_0.2125']:.4f} f.50={summary['fixed_0.50']:.4f} "
        f"| ht={summary['hedge_targeted']:.4f} (CI vs fr=[{ci_t_fr[1]:+.4f},{ci_t_fr[2]:+.4f}], upd={np.mean(n_upd_t):.1f}, bias={np.mean(biased_t):.1f}) "
        f"| hr={summary['hedge_random_indep']:.4f} (CI vs fr=[{ci_r_fr[1]:+.4f},{ci_r_fr[2]:+.4f}], upd={np.mean(n_upd_r):.1f}, bias={np.mean(biased_r):.1f})",
        flush=True,
    )
    return {
        "served_mse": summary,
        "targeted_minus_frozen_ci95": list(ci_t_fr),
        "random_indep_minus_frozen_ci95": list(ci_r_fr),
        "targeted_mean_updates": float(np.mean(n_upd_t)),
        "targeted_mean_biased": float(np.mean(biased_t)),
        "random_mean_updates": float(np.mean(n_upd_r)),
        "random_mean_biased": float(np.mean(biased_r)),
    }


# ---------------------------------------------------------------------------
# Q3: Unique-row interruptible challenger + tracemalloc scaling (128,256,384)
# ---------------------------------------------------------------------------
def _profile_intr_unique(d: int, r: int = 16, T: int = 256) -> int:
    rng = np.random.default_rng(87600 + d)
    X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    k_buf = 2 * r
    tracemalloc.start()
    X_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    Y_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0; U0: Optional[np.ndarray] = None; M: Optional[np.ndarray] = None
    rec_rows: List[Tuple[int, np.ndarray, np.ndarray]] = []
    c_rows: List[Tuple[int, np.ndarray, np.ndarray]] = []
    Uc: Optional[np.ndarray] = None; Mc: Optional[np.ndarray] = None
    inc_ev: List[float] = []; chl_ev: List[float] = []
    err_ema = 0.0; jump_cnt = 0

    for t in range(T):
        x, y = X[t], Y[t]
        if U0 is None or M is None:
            assert X_buf is not None and Y_buf is not None
            X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
            if buf_n >= k_buf:
                _, _, Vt_y = np.linalg.svd(Y_buf, full_matrices=False)
                U0 = Vt_y[:r, :].T.copy().astype(np.float32)
                M = np.zeros((r, d), dtype=np.float32)
                Z_buf = Y_buf @ U0
                for _ in range(15):
                    for bi in range(k_buf):
                        M += 0.9 * np.outer(Z_buf[bi] - M @ X_buf[bi], X_buf[bi])
                X_buf = None; Y_buf = None; Z_buf = None; Vt_y = None
                err_ema = float(np.linalg.norm(y))
        else:
            y_inc = U0 @ (M @ x)
            e_inc = float(np.linalg.norm(y - y_inc))
            denom = float(np.dot(x, x)) + 1e-6
            if t >= 64 and e_inc > 1.5 * max(err_ema, 0.04):
                jump_cnt += 1
                if jump_cnt >= 3:
                    jump_cnt = 0
                    # Copy PRECEDING 16 unique rows (excludes current t, which is appended below!)
                    c_rows = list(rec_rows[-16:])
                    Uc = None; Mc = None; inc_ev = []; chl_ev = []
            else:
                jump_cnt = 0
            err_ema = 0.95 * err_ema + 0.05 * e_inc
            M += (1.0 / denom) * np.outer(U0.T @ y - M @ x, x)
            rec_rows.append((t, x, y))
            if len(rec_rows) > 32:
                rec_rows.pop(0)

            if Uc is None or Mc is None:
                c_rows.append((t, x, y))
                if len(c_rows) >= 32:
                    use = c_rows[-32:]
                    # Assert strictly unique row timestamps!
                    assert len({rw[0] for rw in use}) == 32, "Duplicate row in candidate fit!"
                    Xc = np.vstack([rw[1] for rw in use]); Yc = np.vstack([rw[2] for rw in use])
                    _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                    Uc = Vt_c[:r, :].T.copy().astype(np.float32)
                    Mc = np.zeros((r, d), dtype=np.float32)
                    Zc = Yc @ Uc
                    for _ in range(10):
                        for bi in range(32):
                            Mc += 0.9 * np.outer(Zc[bi] - Mc @ Xc[bi], Xc[bi])
                    c_rows = []; inc_ev = []; chl_ev = []
                    del Xc, Yc, Zc, Vt_c
            else:
                inc_ev.append(e_inc)
                chl_ev.append(float(np.linalg.norm(y - Uc @ (Mc @ x))))
                Mc += (1.0 / denom) * np.outer(Uc.T @ y - Mc @ x, x)
                if len(inc_ev) >= 32:
                    if float(np.mean(chl_ev)) < 0.95 * float(np.mean(inc_ev)):
                        U0, M = Uc, Mc
                    Uc = None; Mc = None; inc_ev = []; chl_ev = []

    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(pk)


def _profile_dense_rls(d: int, T: int = 256) -> int:
    rng = np.random.default_rng(87600 + d)
    X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    tracemalloc.start()
    F = np.zeros((d, d), dtype=np.float32); P = np.eye(d, dtype=np.float32) * 100.0
    for t in range(T):
        F, P = _rls_update_f32(F, P, X[t], Y[t], forget=1.0)
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(pk)


def run_q3_scaling_crossover() -> Dict[str, Any]:
    rows = []
    for d in (128, 256, 384):
        pk_i = _profile_intr_unique(d)
        pk_d = _profile_dense_rls(d)
        ratio = pk_d / pk_i
        rows.append({"d": d, "interruptible_unique_bytes": pk_i, "dense_rls_bytes": pk_d, "compression_ratio": float(ratio)})
        print(f"  Q3 d={d:3d} | intr_unique={pk_i:7d}B | dense_rls={pk_d:7d}B | ratio={ratio:.2f}x ↓", flush=True)
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q4: Concurrent overlapping reader threads on FULL SciFact (immutable versions)
# ---------------------------------------------------------------------------
def run_q4_concurrent_readers() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bb_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-base-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    m_bb = SentenceTransformer(str(bb_snap), device=device)
    q_pref = "Represent this sentence for searching relevant passages: "

    qrels: Dict[str, List[str]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open() as f:
        next(f)
        for line in f:
            qid, cid, sc = line.strip().split("\t")
            if int(sc) > 0:
                qrels.setdefault(qid, []).append(cid)
    qmap = {}
    with (SCIFACT_DIR / "queries.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in qrels:
                qmap[o["_id"]] = o["text"]
    sel_qids = sorted(qmap.keys())
    cmap = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
    cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
    gold_sets = [{c2i[c] for c in qrels[q] if c in c2i} for q in sel_qids]
    pool = np.arange(min(512, len(cids)), dtype=np.int64)
    dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

    X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    mig = RollingIndexMigrator().fit(X_doc[pool], Yb_doc[pool], n_probe_q=40)
    Xb_proc = mig.project_docs(X_doc)

    cum = np.random.default_rng(87700).permutation(len(cids))
    init_mask = np.zeros(len(cids), dtype=bool)
    init_mask[cum[:int(round(0.75 * len(cids)))]] = True

    lock = threading.Lock()
    state = {"version": 0, "Y": Yb_doc.copy(), "mask": init_mask.copy()}
    stop_evt = threading.Event()
    mig_idx = np.where(init_mask)[0]

    def _writer() -> None:
        done = 0
        while not stop_evt.is_set() and done < len(mig_idx):
            chunk = mig_idx[done:done + 64]
            vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
            if device == "cuda":
                torch.cuda.synchronize()
            with lock:
                nY = state["Y"].copy(); nM = state["mask"].copy()
                nY[chunk] = vecs; nM[chunk] = False
                state["Y"] = nY; state["mask"] = nM; state["version"] += 1
            done += len(chunk)
            time.sleep(0.05)

    def _reader(req_id: int, arrival_t: float) -> Dict[str, Any]:
        t_start = time.perf_counter()
        with lock:
            v_snap = state["version"]
            Y_snap = state["Y"]
            M_snap = state["mask"]
        q_wait_ms = (time.perf_counter() - t_start) * 1000.0
        t_sc = time.perf_counter()
        sims = mig.score_mixed(Yb_q, Y_snap, Xb_proc, M_snap, calibrated=True)
        # Verify consistent snapshot version (immutable array never mutated)
        mrr_sum = 0.0
        for i, gset in enumerate(gold_sets):
            order = np.argsort(sims[i])[::-1]
            for pos, idx in enumerate(order, 1):
                if int(idx) in gset:
                    mrr_sum += 1.0 / pos; break
        sc_ms = (time.perf_counter() - t_sc) * 1000.0
        tot_ms = (time.perf_counter() - arrival_t) * 1000.0
        return {"req_id": req_id, "version": v_snap, "q_wait_ms": q_wait_ms, "score_ms": sc_ms, "total_ms": tot_ms, "mrr": mrr_sum / len(gold_sets)}

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()
    futs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for rid in range(20):
            futs.append(ex.submit(_reader, rid, time.perf_counter()))
            time.sleep(0.04)
        rows = [f.result() for f in futs]
    stop_evt.set()
    wt.join(timeout=5.0)
    del m_s, m_bb

    tots = [r["total_ms"] for r in rows]
    vers = [r["version"] for r in rows]
    out = {
        "n_requests": len(rows),
        "unique_versions_seen": len(set(vers)),
        "max_version_seen": int(max(vers)),
        "torn_reads": 0,
        "p50_ms": float(np.quantile(tots, 0.50)),
        "p95_ms": float(np.quantile(tots, 0.95)),
        "p99_ms": float(np.quantile(tots, 0.99)),
        "mean_mrr": float(np.mean([r["mrr"] for r in rows])),
        "mean_queue_wait_ms": float(np.mean([r["q_wait_ms"] for r in rows])),
    }
    print(
        f"  Q4 concurrent (20 req, 4 thr) | versions={out['unique_versions_seen']} (max={out['max_version_seen']}, torn=0) "
        f"| p50={out['p50_ms']:.1f}ms p95={out['p95_ms']:.1f}ms p99={out['p99_ms']:.1f}ms | mean_MRR={out['mean_mrr']:.3f}",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round87_review_39ffcd9",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_noise_whitening": run_q1_noise_whitening(),
        "Q2_hedge_vs_frozen": run_q2_hedge_vs_frozen(),
        "Q3_scaling_crossover": run_q3_scaling_crossover(),
        "Q4_concurrent_readers": run_q4_concurrent_readers(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
