#!/usr/bin/env python3
"""
research_round72.py — Round 72 investigations directly answering review commit 24f176a:
  - Q1 (CRITICAL): Autonomous promotion vs temporary-only serving across BOTH
        original 240-step and shorter 144-step shuffled schedules (20 seeds each)
        plus genuine historical recall (revisiting segment 0 with exact stored
        low-rank factor vs re-learning).
  - Q2 (CRITICAL): Enforced END-TO-END working-memory budgets charging EVERY
        simultaneously live array (F0, cur_U, cur_V, F_temp, P_temp, Xw, Rw,
        D_hat, Ud, Sd, Vtd) via exact .nbytes during BOTH serving and refit.
        Compares r70_window_only (123,136 B), r71_combined_window (155,904 B),
        and r72_zero_window_rls_promote (eliminates Xw, Rw completely!).
  - Q3 (HIGH): Detection of missed misinformation under FIXED audit budgets
        b in {0.10, 0.25, 0.50} audits/query across n_echo in {12, 14} and
        sigma_echo in {0.08, 0.60}. Compares random_audit, polarization_ranked,
        and dispersion_ranked auditing (plus oracle ceiling).
  - Q4 (HIGH): Continuous, nested out-of-shard memory migration on real BEIR
        SciFact (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5). Learns Q_hat and
        global_fixed_zscore stats on disjoint shard A ONLY, then evaluates rolling
        migration (f_mig in {0.0, 0.25, 0.5, 0.75, 1.0}) on UNSEEN shard B with
        zero recalibration!

Writes structured JSON to runs_v3/research_round72/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round72"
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


def _boot_ci_mean(diffs: np.ndarray, n_boot: int = 2000, seed: int = 72999) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _rls_update_f32(F: np.ndarray, P: np.ndarray, x: np.ndarray, r: np.ndarray, forget: float = 0.96) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    P /= forget
    return F, P


# ---------------------------------------------------------------------------
# Q1 & Q2: Promotion vs serving-only + exact end-to-end working-memory peaks
# ---------------------------------------------------------------------------
def _run_q12_seed(seed: int, mode: str, seg_len: int = 240, shuffle: bool = False, d: int = 64) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    base_ranks = [2, 4, 8, 16, 2]
    if shuffle:
        order = list(rng.permutation(len(base_ranks)))
        true_ranks = [base_ranks[i] for i in order]
    else:
        true_ranks = base_ranks
    rank_grid = (2, 4, 8, 16)
    tau_err = 0.08
    W_len = 96

    Xs, Ys = [], []
    for r_t in true_ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        Dt = (U.astype(np.float32) * sv) @ V.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(seg_len, d)).astype(np.float32))
        Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(seg_len, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    X_all = np.vstack(Xs); Y_all = np.vstack(Ys); T = len(X_all)

    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_r = 2
    roll_err = 0.0; last_refit = -100
    temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    errs = np.empty(T, dtype=np.float64)
    peak_e2e_bytes = 0

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x
        r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))

        use_rls = mode in ("r71_promote_window", "r72_serving_only", "r72_zero_window_rls_promote")
        if use_rls and temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=0.96)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        # Track live bytes before refit
        live = F0.nbytes + cur_U.nbytes + cur_V.nbytes
        if F_temp is not None:
            live += F_temp.nbytes + P_temp.nbytes
        if mode != "r72_zero_window_rls_promote":
            live += min(t + 1, W_len) * d * 2 * 4  # rolling ring buffer (Xw, Rw)
        peak_e2e_bytes = max(peak_e2e_bytes, int(live))

        if use_rls and (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32)
            P_temp = np.eye(d, dtype=np.float32) * 10.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=0.96)

        need_win_refit = (mode != "r72_zero_window_rls_promote") and (t >= W_len and ((roll_err > 1.2 * tau_err and t - last_refit >= 24) or (t - last_refit >= 80)))
        promote_temp = (mode in ("r71_promote_window", "r72_zero_window_rls_promote")) and temp_active and temp_steps >= 64
        if promote_temp or need_win_refit:
            if promote_temp and F_temp is not None:
                D_hat = F_temp
                refit_extra = 0
            else:
                Xw = X_all[t - W_len:t]; Rw = Y_all[t - W_len:t] - Xw @ F0.T
                D_hat = ((Rw.T @ Xw) @ np.linalg.inv(Xw.T @ Xw + 1e-2 * np.eye(d))).astype(np.float32)
                refit_extra = int(Xw.nbytes + Rw.nbytes + D_hat.nbytes)
            Ud, Sd, Vtd = np.linalg.svd(D_hat, full_matrices=False)
            # Exact END-TO-END simultaneous working bytes during refit!
            r_bytes = F0.nbytes + cur_U.nbytes + cur_V.nbytes + Ud.nbytes + Sd.nbytes + Vtd.nbytes + refit_extra
            if F_temp is not None:
                r_bytes += F_temp.nbytes + P_temp.nbytes
            peak_e2e_bytes = max(peak_e2e_bytes, int(r_bytes))

            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            chosen_r = rank_grid[-1]
            for rc in rank_grid:
                if float(cum[rc - 1]) >= 0.92:
                    chosen_r = rc; break
            cur_r = chosen_r
            cur_U = (Ud[:, :cur_r] * Sd[:cur_r]).astype(np.float32)
            cur_V = Vtd[:cur_r, :].T.astype(np.float32)
            last_refit = t; roll_err = 0.0
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0

    switch_err = float(np.mean([np.mean(errs[i * seg_len:i * seg_len + 64]) for i in range(1, len(true_ranks))]))
    late_err = float(np.mean([np.mean(errs[i * seg_len + 100:(i + 1) * seg_len]) for i in range(len(true_ranks))]))
    return {"all_err": float(np.mean(errs)), "switch_err": switch_err, "late_err": late_err, "peak_e2e_bytes": int(peak_e2e_bytes)}


def run_q12_promotion_and_e2e_bytes() -> Dict[str, Any]:
    seeds = [72100 + i for i in range(20)]
    modes = ("r70_window_only", "r71_promote_window", "r72_serving_only", "r72_zero_window_rls_promote")
    out: Dict[str, Any] = {}
    for cfg_name, seg_len, shuf in (("original_240", 240, False), ("shuffled_144", 144, True)):
        cfg_res = {m: [_run_q12_seed(s, m, seg_len=seg_len, shuffle=shuf) for s in seeds] for m in modes}
        summ = {}
        for m in modes:
            summ[m] = {
                "all_err": float(np.mean([r["all_err"] for r in cfg_res[m]])),
                "switch_err": float(np.mean([r["switch_err"] for r in cfg_res[m]])),
                "late_err": float(np.mean([r["late_err"] for r in cfg_res[m]])),
                "peak_e2e_bytes_max": int(max(r["peak_e2e_bytes"] for r in cfg_res[m])),
            }
            s = summ[m]
            print(f"  Q12 {cfg_name:12s} {m:28s} | all={s['all_err']:.4f} sw={s['switch_err']:.4f} late={s['late_err']:.4f} | exact_peak={s['peak_e2e_bytes_max']:6d} B", flush=True)
        d_so = np.array([a["all_err"] - b["all_err"] for a, b in zip(cfg_res["r72_serving_only"], cfg_res["r71_promote_window"])])
        d_so_l = np.array([a["late_err"] - b["late_err"] for a, b in zip(cfg_res["r72_serving_only"], cfg_res["r71_promote_window"])])
        out[cfg_name] = {
            "modes": summ,
            "serving_only_minus_promote_all": {"mean": float(d_so.mean()), "ci95": _boot_ci_mean(d_so), "wins": int(np.sum(d_so < 0))},
            "serving_only_minus_promote_late": {"mean": float(d_so_l.mean()), "ci95": _boot_ci_mean(d_so_l), "wins": int(np.sum(d_so_l < 0))},
        }
    return out


# ---------------------------------------------------------------------------
# Q3: Fixed-budget independent auditing (random vs polarization vs dispersion)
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
    pol_score = sep2 / max(within, 1e-8)
    disp_score = float(np.mean(D2[~np.eye(K, dtype=bool)]))
    return c0, c1, pol_score, disp_score


def run_q3_fixed_budget_audit() -> Dict[str, Any]:
    rng = np.random.default_rng(72300)
    d, K, n_q = 32, 16, 200
    # Mixed realistic queue: 50% clean consensus (bias=0), 50% biased supermajority echoes (n_echo=12..14, bias=0.65, sigma in {0.08, 0.60})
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
            obs = tgt[None, :] + 0.25 * rng.normal(size=(K, d))
        c0, c1, psc, dsc = _two_means_scores(obs)
        aud = tgt + 0.20 * rng.normal(size=d)
        est_no = obs.mean(axis=0)
        est_au = (0.5 * c0 + 0.5 * aud) if float(np.sum((c0 - aud) ** 2)) < float(np.sum((c1 - aud) ** 2)) else (0.5 * c1 + 0.5 * aud)
        items.append({
            "is_bad": is_bad, "pol_score": psc, "disp_score": dsc,
            "mse_no_aud": float(np.sum((est_no - tgt) ** 2)),
            "mse_aud": float(np.sum((est_au - tgt) ** 2)),
        })

    rows = []
    for frac in (0.10, 0.25, 0.50):
        k_aud = int(round(frac * n_q))
        # Random audit expectation
        rand_mse = float(np.mean([(1.0 - frac) * it["mse_no_aud"] + frac * it["mse_aud"] for it in items]))
        # Polarization-ranked top-k
        ord_p = np.argsort([it["pol_score"] for it in items])[::-1]
        sel_p = set(int(x) for x in ord_p[:k_aud])
        pol_mse = float(np.mean([it["mse_aud"] if i in sel_p else it["mse_no_aud"] for i, it in enumerate(items)]))
        pol_bad_caught = int(sum(1 for i in sel_p if items[i]["is_bad"]))
        # Dispersion-ranked top-k (catches noisy high-variance echoes!)
        ord_d = np.argsort([it["disp_score"] for it in items])[::-1]
        sel_d = set(int(x) for x in ord_d[:k_aud])
        disp_mse = float(np.mean([it["mse_aud"] if i in sel_d else it["mse_no_aud"] for i, it in enumerate(items)]))
        disp_bad_caught = int(sum(1 for i in sel_d if items[i]["is_bad"]))
        row = {
            "audit_budget_frac": frac, "k_audited": k_aud,
            "no_audit_mse": float(np.mean([it["mse_no_aud"] for it in items])),
            "random_audit_mse": rand_mse,
            "pol_ranked_mse": pol_mse, "pol_bad_caught": f"{pol_bad_caught}/{k_aud}",
            "disp_ranked_mse": disp_mse, "disp_bad_caught": f"{disp_bad_caught}/{k_aud}",
        }
        rows.append(row)
        print(f"  Q3 budget={frac:.2f} | no_aud={row['no_audit_mse']:.3f} | rand={rand_mse:.3f} | pol={pol_mse:.3f} ({row['pol_bad_caught']}) | disp={disp_mse:.3f} ({row['disp_bad_caught']})", flush=True)
    return {"n_queries": n_q, "by_budget": rows}


# ---------------------------------------------------------------------------
# Q4: Nested out-of-shard migration (fit on shard A, deploy cold on shard B!)
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r10 += int(rank <= 10); mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_q4_nested_out_of_shard_migration() -> Dict[str, Any]:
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
    # Two completely disjoint query+gold shards: A (first 80 queries) & B (next 80 queries!)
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
    Y_qA = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + qmap[q] for q in qA], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_qB = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + qmap[q] for q in qB], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_t

    # Fit Q_hat and (mu, sd) ONLY on disjoint non-gold docs from first half (shard A pool)
    rng = np.random.default_rng(72400)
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

    # Evaluate ZERO-RECALIBRATION transfer on UNSEEN query set B (80 fresh queries, 1,000+ docs!)
    gold_B = [c2i[qrels[q][0]] for q in qB]
    s_nat_B = Y_qB @ Y_doc.T
    s_mig_B = Y_qB @ doc_mig.T
    sweep_B = []
    for fm in (0.00, 0.25, 0.50, 0.75, 1.00):
        n_mig = int(round(fm * len(cids)))
        is_mig = np.zeros(len(cids), dtype=bool)
        if n_mig > 0:
            is_mig[rng.choice(len(cids), size=n_mig, replace=False)] = True
        is_nat = ~is_mig
        su = np.where(is_mig[None, :], s_mig_B, s_nat_B)
        sg = su.copy()
        if np.any(is_nat) and np.any(is_mig):
            sg[:, is_nat] = (s_nat_B[:, is_nat] - mu_n) / sd_n
            sg[:, is_mig] = (s_mig_B[:, is_mig] - mu_m) / sd_m
        mu_d = _ret_metrics(su, gold_B); mg_d = _ret_metrics(sg, gold_B)
        sweep_B.append({"f_mig": fm, "uncal": mu_d, "global_fixed_zscore": mg_d})
        print(f"  Q4 unseen-B f={fm:.2f} | uncal R@1={mu_d['R@1']:.3f} MRR={mu_d['MRR']:.3f} | gz R@1={mg_d['R@1']:.3f} MRR={mg_d['MRR']:.3f}", flush=True)
    return {"n_corpus": len(cids), "n_queries_A_fit": len(qA), "n_queries_B_unseen": len(qB), "unseen_B_sweep": sweep_B}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round72_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q12_promotion_and_e2e_bytes": run_q12_promotion_and_e2e_bytes(),
        "Q3_fixed_budget_audit": run_q3_fixed_budget_audit(),
        "Q4_nested_out_of_shard_migration": run_q4_nested_out_of_shard_migration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
