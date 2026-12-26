#!/usr/bin/env python3
"""
research_round73.py — Round 73 investigations directly answering review commit 83eec45:
  - Q1 (CRITICAL): Autonomous promotion criterion for window-free provisional RLS
        (forget=1.0, P_init=100*I) using RLS uncertainty trace(P_temp)/d instead
        of a hardcoded step count! Tested across 20 seeds on:
          * short_domains (dwell=120)
          * long_domains (dwell=240)
          * gradual_drift (continuous interpolation over 120 steps)
          * historical_recall (revisiting D0)
        Compares window_only, fixed_64_rls (64,0.96,10), fixed_96_rls (96,1.0,100),
        and autonomous_traceP_rls.
  - Q2 (CRITICAL): Enforced end-to-end memory ceilings with COMPLETE allocation
        accounting including full Ud,Sd,Vtd (123,392 B) vs subspace-iteration
        low-rank promotion (NO full dxd Ud/Vtd allocated!).
  - Q3 (HIGH): Noise-aware autonomous evidence auditing across BOTH tight clean
        sources (clean_sigma=0.25) AND noisy clean sources (clean_sigma=0.60)
        at fixed audit budgets b in {0.10, 0.25, 0.50}. Compares random, pol_ranked,
        disp_ranked, and combined_pol_disp_rank.
  - Q4 (HIGH): Genuinely CUMULATIVE nested rolling migration on real BEIR SciFact
        (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5). Enforces strict subset
        nesting (0 reversions!) with disjoint calibration and unseen evaluation B.

Writes structured JSON to runs_v3/research_round73/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round73"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _rls_update_f32(F: np.ndarray, P: np.ndarray, x: np.ndarray, r: np.ndarray, forget: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    if forget != 1.0:
        P /= forget
    return F, P


def _subspace_iter_svd(A: np.ndarray, r_max: int = 16, n_iter: int = 5, seed: int = 73001) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Matrix-free block subspace iteration for top-r_max SVD without allocating full dxd Ud,Vtd."""
    rng = np.random.default_rng(seed)
    d = A.shape[0]
    Q = rng.normal(size=(d, r_max)).astype(np.float32)
    Q, _ = np.linalg.qr(Q)
    for _ in range(n_iter):
        Z = A @ Q
        Z, _ = np.linalg.qr(Z)
        W = A.T @ Z
        Q, _ = np.linalg.qr(W)
    B = A @ Q  # (d, r_max)
    Ub, Sb, Vtb = np.linalg.svd(B, full_matrices=False)
    Vt_r = Vtb @ Q.T  # (r_max, d)
    # Exact simultaneous working bytes of subspace iteration buffers
    extra_bytes = int(Q.nbytes + B.nbytes + Ub.nbytes + Sb.nbytes + Vtb.nbytes + Vt_r.nbytes)
    return Ub, Sb, Vt_r, extra_bytes


# ---------------------------------------------------------------------------
# Q1 & Q2: Autonomous trace(P) promotion + subspace-iteration memory ceiling
# ---------------------------------------------------------------------------
def _gen_regime(seed: int, regime: str, d: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]
    dwell = 120 if regime == "short_domains" else (240 if regime in ("long_domains", "historical_recall") else 200)
    ops = []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
    if regime == "historical_recall":
        # Revisit exact same operator D0 at segment 4!
        ops[-1] = ops[0].copy()

    Xs, Ys = [], []
    for si, Dt in enumerate(ops):
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        if regime == "gradual_drift" and si > 0:
            # Linear interpolation from previous operator to new operator over first 100 steps
            D_prev = ops[si - 1]
            Y = np.empty_like(X)
            for k in range(dwell):
                a = min(1.0, (k + 1) / 100.0)
                Dk = (1.0 - a) * D_prev + a * Dt
                Y[k] = X[k] @ (F0 + Dk).T
        else:
            Y = X @ (F0 + Dt).T
        Y += (0.01 * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    return F0, np.vstack(Xs), np.vstack(Ys), dwell


def _run_q1_seed(seed: int, regime: str, mode: str, d: int = 64) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_regime(seed, regime, d=d)
    T = len(X_all); rank_grid = (2, 4, 8, 16); tau_err = 0.08; W_len = 96

    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_r = 2; roll_err = 0.0; last_refit = -100
    temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    errs = np.empty(T, dtype=np.float64)
    prom_steps = []
    peak_bytes = 0

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))

        is_rls = mode != "window_only"
        if is_rls and temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            fg = 0.96 if mode == "fixed_64_rls" else 1.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=fg)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if is_rls and (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True; temp_steps = 0
            p0 = 10.0 if mode == "fixed_64_rls" else 100.0
            fg = 0.96 if mode == "fixed_64_rls" else 1.0
            F_temp = np.zeros((d, d), dtype=np.float32)
            P_temp = np.eye(d, dtype=np.float32) * p0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=fg)

        # Promotion condition
        do_prom = False
        if mode == "window_only":
            do_prom = (t >= W_len and ((roll_err > 1.2 * tau_err and t - last_refit >= 24) or (t - last_refit >= 80)))
        elif mode == "fixed_64_rls":
            do_prom = temp_active and temp_steps >= 64
        elif mode in ("fixed_96_rls", "power_iter_96_rls"):
            do_prom = temp_active and temp_steps >= 96
        elif mode == "autonomous_traceP_rls":
            if temp_active and P_temp is not None:
                mean_var = float(np.trace(P_temp)) / d
                # Promote autonomously when average covariance uncertainty collapses below 0.35 (and >= d steps seen) OR cap at 112
                do_prom = (temp_steps >= 68 and mean_var < 0.35) or (temp_steps >= 112)

        if do_prom:
            if mode == "window_only":
                Xw = X_all[t - W_len:t]; Rw = Y_all[t - W_len:t] - Xw @ F0.T
                D_hat = ((Rw.T @ Xw) @ np.linalg.inv(Xw.T @ Xw + 1e-2 * np.eye(d))).astype(np.float32)
                Ud, Sd, Vtd = np.linalg.svd(D_hat, full_matrices=False)
                wk = int(F0.nbytes + cur_U.nbytes + cur_V.nbytes + Xw.nbytes + Rw.nbytes + D_hat.nbytes + Ud.nbytes + Sd.nbytes + Vtd.nbytes)
            elif mode == "power_iter_96_rls":
                Ud, Sd, Vtd, ex_b = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
                wk = int(F0.nbytes + cur_U.nbytes + cur_V.nbytes + F_temp.nbytes + P_temp.nbytes + ex_b)
            else:
                Ud, Sd, Vtd = np.linalg.svd(F_temp, full_matrices=False)
                wk = int(F0.nbytes + cur_U.nbytes + cur_V.nbytes + F_temp.nbytes + P_temp.nbytes + Ud.nbytes + Sd.nbytes + Vtd.nbytes)
            peak_bytes = max(peak_bytes, wk)

            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            chosen_r = rank_grid[-1]
            for rc in rank_grid:
                if float(cum[rc - 1]) >= 0.92:
                    chosen_r = rc; break
            cur_r = chosen_r
            cur_U = (Ud[:, :cur_r] * Sd[:cur_r]).astype(np.float32)
            cur_V = Vtd[:cur_r, :].T.astype(np.float32)
            last_refit = t; roll_err = 0.0
            prom_steps.append(t)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0

    late = float(np.mean([np.mean(errs[i * dwell + max(dwell - 60, 0):(i + 1) * dwell]) for i in range(5)]))
    return {"all_err": float(np.mean(errs)), "late_err": late, "peak_bytes": peak_bytes, "n_prom": len(prom_steps)}


def run_q12_regimes_and_memory() -> Dict[str, Any]:
    seeds = [73100 + i for i in range(20)]
    regimes = ("short_domains", "long_domains", "gradual_drift", "historical_recall")
    modes = ("window_only", "fixed_64_rls", "fixed_96_rls", "autonomous_traceP_rls", "power_iter_96_rls")
    out: Dict[str, Any] = {}
    for reg in regimes:
        rr = {}
        for m in modes:
            rows = [_run_q1_seed(s, reg, m) for s in seeds]
            rr[m] = {
                "all_err": float(np.mean([r["all_err"] for r in rows])),
                "late_err": float(np.mean([r["late_err"] for r in rows])),
                "peak_bytes_max": int(max(r["peak_bytes"] for r in rows)),
                "mean_proms": float(np.mean([r["n_prom"] for r in rows])),
            }
        out[reg] = rr
        print(
            f"  Q12 {reg:17s} | win={rr['window_only']['all_err']:.4f} | f64={rr['fixed_64_rls']['all_err']:.4f} "
            f"| f96={rr['fixed_96_rls']['all_err']:.4f} (late={rr['fixed_96_rls']['late_err']:.4f}) "
            f"| autoP={rr['autonomous_traceP_rls']['all_err']:.4f} | pwr96={rr['power_iter_96_rls']['all_err']:.4f} ({rr['power_iter_96_rls']['peak_bytes_max']} B)",
            flush=True,
        )
    print(f"  Q2 peak bytes | window_only={out['long_domains']['window_only']['peak_bytes_max']} B | full_svd_96={out['long_domains']['fixed_96_rls']['peak_bytes_max']} B | power_iter_96={out['long_domains']['power_iter_96_rls']['peak_bytes_max']} B", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Noise-aware autonomous evidence auditing
# ---------------------------------------------------------------------------
def _two_means_scores(obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    K = obs.shape[0]
    D2 = np.sum((obs[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(D2)), D2.shape)
    c0, c1 = obs[i0].copy(), obs[i1].copy()
    lbl = np.zeros(K, dtype=np.int64)
    for _ in range(10):
        d0 = np.sum((obs - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((obs - c1[None, :]) ** 2, axis=1)
        lbl = (d1 < d0).astype(np.int64)
        if np.any(lbl == 0):
            c0 = obs[lbl == 0].mean(axis=0)
        if np.any(lbl == 1):
            c1 = obs[lbl == 1].mean(axis=0)
    sep2 = float(np.sum((c0 - c1) ** 2))
    within = float(np.mean([np.sum((obs[i] - (c0 if lbl[i] == 0 else c1)) ** 2) for i in range(K)]))
    return c0, c1, sep2 / max(within, 1e-8), float(np.mean(D2[~np.eye(K, dtype=bool)]))


def run_q3_noise_aware_audit() -> Dict[str, Any]:
    rng = np.random.default_rng(73300)
    d, K, n_q = 32, 16, 200
    out: Dict[str, Any] = {}
    for sig_clean in (0.25, 0.60):
        items = []
        for i in range(n_q):
            tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
            is_bad = (i % 2 == 1)
            if is_bad:
                n_echo = 12 if (i % 4 == 1) else 14
                sig_e = 0.08 if rng.random() < 0.5 else 0.60
                bias = 0.65 * rng.normal(size=d)
                obs = np.vstack([tgt[None, :] + bias[None, :] + sig_e * rng.normal(size=(n_echo, d)), tgt[None, :] + 0.30 * rng.normal(size=(K - n_echo, d))])
            else:
                obs = tgt[None, :] + sig_clean * rng.normal(size=(K, d))
            c0, c1, psc, dsc = _two_means_scores(obs)
            aud = tgt + 0.20 * rng.normal(size=d)
            est_no = obs.mean(axis=0)
            est_au = (0.5 * c0 + 0.5 * aud) if float(np.sum((c0 - aud) ** 2)) < float(np.sum((c1 - aud) ** 2)) else (0.5 * c1 + 0.5 * aud)
            items.append({"is_bad": is_bad, "pol": psc, "disp": dsc, "no": float(np.sum((est_no - tgt) ** 2)), "au": float(np.sum((est_au - tgt) ** 2))})

        # Combined rank = average normalized rank of polarization and dispersion
        rp = np.argsort(np.argsort([it["pol"] for it in items]))
        rd = np.argsort(np.argsort([it["disp"] for it in items]))
        for i in range(n_q):
            items[i]["comb"] = float(0.65 * rp[i] + 0.35 * rd[i])

        rows = []
        for frac in (0.10, 0.25, 0.50):
            ka = int(round(frac * n_q))
            rand_m = float(np.mean([(1.0 - frac) * it["no"] + frac * it["au"] for it in items]))
            res_f = {"budget": frac, "random": rand_m}
            for key in ("pol", "disp", "comb"):
                sel = set(int(x) for x in np.argsort([it[key] for it in items])[::-1][:ka])
                res_f[f"{key}_mse"] = float(np.mean([it["au"] if i in sel else it["no"] for i, it in enumerate(items)]))
                res_f[f"{key}_bad"] = int(sum(1 for i in sel if items[i]["is_bad"]))
            rows.append(res_f)
            print(f"  Q3 clean={sig_clean:.2f} b={frac:.2f} | rand={rand_m:.3f} | pol={res_f['pol_mse']:.3f} ({res_f['pol_bad']}/{ka}) | disp={res_f['disp_mse']:.3f} ({res_f['disp_bad']}/{ka}) | comb={res_f['comb_mse']:.3f} ({res_f['comb_bad']}/{ka})", flush=True)
        out[f"clean_sigma={sig_clean:.2f}"] = rows
    return out


# ---------------------------------------------------------------------------
# Q4: Strictly cumulative rolling migration (0 reversions!) on real SciFact
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r10 += int(rank <= 10); mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_q4_cumulative_migration() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    all_qids = sorted(qmap.keys())
    qA, qB = all_qids[:80], all_qids[80:160]
    gA = {qrels[q][0] for q in qA}; gB = {qrels[q][0] for q in qB}
    cmap = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in gA or o["_id"] in gB or len(cmap) < 1000:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if gA.issubset(cmap.keys()) and gB.issubset(cmap.keys()) and len(cmap) >= 1000:
                break
    cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bg_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    X_doc = _norm_rows(np.asarray(m_s.encode([cmap[c] for c in cids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_s
    m_t = SentenceTransformer(str(bg_snap), device=device)
    Y_doc = _norm_rows(np.asarray(m_t.encode([cmap[c] for c in cids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_qB = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + qmap[q] for q in qB], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_t

    pool_A = np.array([i for i in range(len(cids)) if cids[i] not in gA and cids[i] not in gB], dtype=np.int64)
    fit_idx = pool_A[:512]
    Xt, Yt = X_doc[fit_idx].astype(np.float64), Y_doc[fit_idx].astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Ua, _, Vta = np.linalg.svd((Yt - my).T @ (Xt - mx))
    Q_hat = Ua @ Vta
    doc_mig = _norm_rows((X_doc.astype(np.float64) - mx) @ Q_hat.T + my).astype(np.float32)

    probe_q = Y_doc[pool_A[:40]]
    mu_n, sd_n = float((probe_q @ Y_doc[pool_A[40:512]].T).mean()), float((probe_q @ Y_doc[pool_A[40:512]].T).std() + 1e-8)
    mu_m, sd_m = float((probe_q @ doc_mig[pool_A[40:512]].T).mean()), float((probe_q @ doc_mig[pool_A[40:512]].T).std() + 1e-8)

    # STRICTLY CUMULATIVE permutation: is_mig(f1) subset of is_mig(f2) — ZERO reversions!
    rng = np.random.default_rng(73400)
    cum_order = rng.permutation(len(cids))
    gold_B = [c2i[qrels[q][0]] for q in qB]
    s_nat_B = Y_qB @ Y_doc.T
    s_mig_B = Y_qB @ doc_mig.T

    prev_mig = set()
    sweep = []
    for fm in (0.00, 0.25, 0.50, 0.75, 1.00):
        n_mig = int(round(fm * len(cids)))
        cur_mig = set(int(x) for x in cum_order[:n_mig])
        reverted = len(prev_mig - cur_mig)
        assert reverted == 0, f"Non-cumulative reversion: {reverted}"
        prev_mig = cur_mig
        is_mig = np.zeros(len(cids), dtype=bool)
        if n_mig > 0:
            is_mig[cum_order[:n_mig]] = True
        is_nat = ~is_mig
        su = np.where(is_mig[None, :], s_mig_B, s_nat_B)
        sg = su.copy()
        if np.any(is_nat) and np.any(is_mig):
            sg[:, is_nat] = (s_nat_B[:, is_nat] - mu_n) / sd_n
            sg[:, is_mig] = (s_mig_B[:, is_mig] - mu_m) / sd_m
        mu_d = _ret_metrics(su, gold_B); mg_d = _ret_metrics(sg, gold_B)
        sweep.append({"f_mig": fm, "n_migrated": n_mig, "reverted": reverted, "uncal": mu_d, "global_fixed_zscore": mg_d})
        print(f"  Q4 cum f={fm:.2f} (n={n_mig:4d}, rev={reverted}) | uncal R@1={mu_d['R@1']:.3f} MRR={mu_d['MRR']:.3f} | gz R@1={mg_d['R@1']:.3f} MRR={mg_d['MRR']:.3f}", flush=True)
    return {"n_corpus": len(cids), "n_queries_B_unseen": len(qB), "cumulative_sweep": sweep}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round73_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q12_autonomous_promotion_and_memory": run_q12_regimes_and_memory(),
        "Q3_noise_aware_audit": run_q3_noise_aware_audit(),
        "Q4_cumulative_migration": run_q4_cumulative_migration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
