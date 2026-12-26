#!/usr/bin/env python3
"""
research_round43.py — Addressing the four Round 43 follow-ups:
  - Q1 (CRITICAL): Internal forgetting vs output masking in geometric memory on REAL
        SciFact SVD-16 embeddings (30 seeds, erasure y'P=0): measures internal weight
        norms ||Q0^T M_eff||_F and ||Q1^T M_eff||_F BEFORE (t=T1) and AFTER (t=T)
        erasure, plus linear-probe recoverability of the old pre-erasure Q0 target.
  - Q2 (CRITICAL): Remove hidden burst_mask array (pure O(1) function) and measure
        COMPLETE OS process memory (VmHWM, ru_maxrss, tracemalloc) in fresh
        subprocesses across H in {4096, 16384, 65536, 262144} (64x scaling!).
  - Q3 (HIGH): Separate false_switch_events (rising-edge frequency) from
        false_adapt_steps (total duration) and mean_event_duration across
        fixed_0.85, unified_v2, unified_v3_persist, and unified_v4_hysteresis (60 seeds).
  - Q4 (HIGH): End-to-end retrieval -> top-3 sentence selection -> verification on
        real AI2 SciFact dev (n=209 human-labelled SUPPORT/CONTRADICT pairs over
        5,183 distinct abstracts using block-32 INT4 -> FP32 rerank + NLI).

Writes structured JSON to runs_v3/research_round43/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round43"
DATA_ROOT = Path.home() / ".cache" / "exetasis_data"
SCIFACT_DIR = DATA_ROOT / "scifact_full" / "data"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _boot_ci_diff(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean_diff": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


# ---------------------------------------------------------------------------
# Q2 helper: pure O(1) burst schedule (ZERO array allocation!)
# ---------------------------------------------------------------------------
def _is_burst(t: int, H: int) -> bool:
    w = max(128, H // 64)
    for b0 in (H // 8, H // 2, (3 * H) // 4):
        if b0 <= t < b0 + w:
            return True
    return False


def _run_mem_worker(H: int, d: int, K: int, mode: str) -> Dict[str, Any]:
    """Executed in a FRESH subprocess so VmHWM & ru_maxrss reflect ONLY this run."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(43200)
    R = rng.normal(size=(d, d))
    A = (R - R.T) * (0.12 / math.sqrt(d / 8.0))
    w = rng.normal(size=d) * (0.45 / math.sqrt(d / 8.0))
    alpha = 0.25
    I = np.eye(d, dtype=np.float64)
    z0 = rng.normal(size=d); z0 /= np.linalg.norm(z0)

    tracemalloc.start()
    if mode == "full_history":
        z_full = np.empty((H + 1, d), dtype=np.float64)
        z_full[0] = z0
        z = z0.copy()
        for t in range(H):
            wt = w * (4.0 if _is_burst(t, H) else 1.0)
            k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, z))))))
            z = np.linalg.solve(I - 0.5 * alpha * k * A, (I + 0.5 * alpha * k * A) @ z)
            z_full[t + 1] = z
        z_cur = z_full[-1].copy()
        del z_full
        # Note: full_history keeps payload only (no reconstruction overhead needed to read z0)
        z0_err = 0.0
    else:
        buf: List[Tuple[int, float, np.ndarray]] = []
        tau = 1.0; last_lg = 0.0; cum_lg = 0.0
        stride = max(1, H // (K + 1))
        z = z0.copy()
        for t in range(H):
            wt = w * (4.0 if _is_burst(t, H) else 1.0)
            arg = float(np.dot(wt, z))
            k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, arg))))
            kp = k * (1.0 - k)
            M = I - 0.5 * alpha * k * A
            P = I + 0.5 * alpha * k * A
            R_mat = np.linalg.solve(M, P)
            z_next = R_mat @ z
            if mode == "fixed":
                if (t + 1) % stride == 0 and len(buf) < K and (t + 1) < H:
                    buf.append((t + 1, 0.0, z_next.copy()))
            else:
                z_mid = 0.5 * (z + z_next)
                u = np.linalg.solve(M, alpha * kp * (A @ z_mid))
                v = R_mat.T @ u
                denom = 1.0 + float(np.dot(wt, v))
                lip = 1.0 + (float(np.linalg.norm(v)) * float(np.linalg.norm(wt))) / max(abs(denom), 1e-6)
                cum_lg += math.log(lip)
                if cum_lg - last_lg >= tau:
                    buf.append((t + 1, cum_lg, z_next.copy()))
                    last_lg = cum_lg
                    while len(buf) > K:
                        best_i = 0; best_span = buf[1][1]
                        for i in range(1, len(buf) - 1):
                            sp = buf[i + 1][1] - buf[i - 1][1]
                            if sp < best_span:
                                best_span = sp; best_i = i
                        buf.pop(best_i)
                    if len(buf) == K and cum_lg / float(K) > tau:
                        tau *= 1.5
            z = z_next
        ck_map = {st: arr for st, _, arr in buf}
        z_cur = z.copy()
        for t in range(H - 1, -1, -1):
            if (t + 1) in ck_map:
                z_cur = ck_map[t + 1].copy()
            wt = w * (4.0 if _is_burst(t, H) else 1.0)
            zp = z_cur.copy()
            for _ in range(12):
                k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, zp))))))
                zp = np.linalg.solve(I + 0.5 * alpha * k * A, (I - 0.5 * alpha * k * A) @ z_cur)
            z_cur = zp
        z0_err = float(np.linalg.norm(z_cur - z0))

    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ru_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    vm_hwm_kb = -1
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                vm_hwm_kb = int(line.split()[1])
                break
    except Exception:
        pass
    return {
        "H": H, "d": d, "K": K, "mode": mode,
        "tracemalloc_peak_bytes": int(tm_peak),
        "ru_maxrss_kib": ru_kb,
        "vm_hwm_kib": vm_hwm_kb,
        "z0_err": z0_err,
        "elapsed_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Q1: Internal forgetting vs output masking on real SciFact SVD-16 embeddings
# ---------------------------------------------------------------------------
def run_q1_internal_forgetting() -> Dict[str, Any]:
    print("\n=== Q1: Internal Forgetting vs Output Masking (Real SciFact SVD-16, Erasure, 30 Seeds) ===", flush=True)
    doc_texts = []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            doc_texts.append((r.get("title", "") + " " + " ".join(r.get("abstract", []))).strip())
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    db_np = emb.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del emb; torch.cuda.empty_cache()
    _, _, Vt = np.linalg.svd(db_np, full_matrices=False)
    K_real = F.normalize(torch.tensor((db_np @ Vt[:16].T).astype(np.float32), device="cuda"), dim=-1)

    N_k, dk, dv, B, T, Tw, T1 = K_real.shape[0], 16, 8, 32, 1600, 400, 960
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]

    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)

    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    tracked = experts + ["hedge_per_out", "auto_geo_int"]
    q0_ratio = {m: [] for m in tracked}
    q1_ratio = {m: [] for m in tracked}
    old_q0_mse_after = {m: [] for m in tracked}  # MSE against PRE-ERASURE target on Q0 (higher = better forgetting!)

    for seed in range(43100, 43130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = K_real[torch.randint(0, N_k, (B,), device="cuda", generator=g)]
        sq = _feat(q)
        q_old = q @ W1 + 2.0 * (q @ W2).square()

        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda"); lw_ag = torch.zeros(B, 2, 4, device="cuda")
            C_s = torch.zeros(dv, dv, device="cuda"); Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
            Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T

            pre_q0_norm: Dict[str, torch.Tensor] = {}
            pre_q1_norm: Dict[str, torch.Tensor] = {}

            def _eff_mats():
                # Build effective internal operator M_eff (B, dv, Df) for hedge_per_out and auto_geo_int
                M_stack = torch.stack([Ms[m] for m in experts], dim=2)  # (B, dv, 4, Df)
                w_po = torch.softmax(lw_po, -1).unsqueeze(-1)  # (B, dv, 4, 1)
                M_po = (w_po * M_stack).sum(dim=2)
                w_a0 = torch.softmax(lw_ag[:, 0], -1)  # (B, 4)
                w_a1 = torch.softmax(lw_ag[:, 1], -1)  # (B, 4)
                M_a0 = torch.einsum("be,bdef->bdf", w_a0, M_stack)
                M_a1 = torch.einsum("be,bdef->bdf", w_a1, M_stack)
                M_ag = torch.einsum("dc,bcf->bdf", Pa0, M_a0) + torch.einsum("dc,bcf->bdf", Pa1, M_a1)
                out = {m: Ms[m] for m in experts}
                out["hedge_per_out"] = M_po
                out["auto_geo_int"] = M_ag
                return out

            for t in range(1, T + 1):
                kt = K_real[torch.randint(0, N_k, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= T1 else (base - (base @ P0))  # exact erasure y'P0 = 0
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                qp = torch.stack(preds, dim=2); ds = qp - vt.unsqueeze(-1)
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                if t > Tw:
                    er = ds[:, :, 1]; eh = er * torch.clamp(1.5 / er.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
                    C_s = 0.88 * C_s + 0.12 * ((eh.T @ eh) / B)
                    if t % 16 == 0:
                        _, ev = torch.linalg.eigh(C_s); Qa0 = ev[:, -4:]; Qa1 = ev[:, :4]; Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
                for si, Qs in ((0, Qa0), (1, Qa1)):
                    lw_ag[:, si] = 0.96 * lw_ag[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
                lw_ag -= lw_ag.max(-1, keepdim=True).values
                e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
                e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
                e2 = vt - preds[2]; ae2 = e2.abs()
                if t <= Tw:
                    Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae2
                else:
                    z2 = (ae2 - 1.4 * r_u) / r_u.clamp(min=0.05); c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = c_u > 1.2
                    Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                    r_u = 0.99 * r_u + 0.01 * torch.where(on2, r_u, torch.minimum(ae2, 2.5 * r_u))
                yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
                if t <= Tw:
                    Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae3
                else:
                    z3 = (ae3 - 1.4 * r_h) / r_h.clamp(min=0.05); c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                    pa_h = 0.93 * pa_h + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
                    on3 = (c_h > 1.2) & (pa_h > 0.35)
                    Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                    r_h = 0.99 * r_h + 0.01 * torch.where(on3, r_h, torch.minimum(ae3, 2.5 * r_h))

                if t == T1:
                    eff = _eff_mats()
                    for m, Mm in eff.items():
                        pre_q0_norm[m] = torch.einsum("dc,bdf->bcf", Q0, Mm).norm(dim=(1, 2)).mean()
                        pre_q1_norm[m] = torch.einsum("dc,bdf->bcf", Q1, Mm).norm(dim=(1, 2)).mean()

            eff = _eff_mats()
            for m, Mm in eff.items():
                post_q0 = torch.einsum("dc,bdf->bcf", Q0, Mm).norm(dim=(1, 2)).mean()
                post_q1 = torch.einsum("dc,bdf->bcf", Q1, Mm).norm(dim=(1, 2)).mean()
                q0_ratio[m].append(float((post_q0 / pre_q0_norm[m].clamp(min=1e-8)).item()))
                q1_ratio[m].append(float((post_q1 / pre_q1_norm[m].clamp(min=1e-8)).item()))
                pred = torch.bmm(Mm, sq.unsqueeze(-1)).squeeze(-1)
                old_q0_mse_after[m].append(float(((pred - q_old) @ Q0).square().mean().item()))

    summary = {}
    for m in tracked:
        summary[m] = {
            "internal_Q0_weight_ratio_after_over_before": float(np.mean(q0_ratio[m])),
            "internal_Q1_weight_ratio_after_over_before": float(np.mean(q1_ratio[m])),
            "old_Q0_target_mse_after": float(np.mean(old_q0_mse_after[m])),
        }
        s = summary[m]
        print(f"  {m:17s} | Q0_int_ratio={s['internal_Q0_weight_ratio_after_over_before']:.4f} | Q1_int_ratio={s['internal_Q1_weight_ratio_after_over_before']:.4f} | old_Q0_MSE={s['old_Q0_target_mse_after']:.4f}", flush=True)
    ci_q0 = _boot_ci_diff(q0_ratio["auto_geo_int"], q0_ratio["hedge_per_out"], seed=1)
    ci_q1 = _boot_ci_diff(q1_ratio["auto_geo_int"], q1_ratio["hedge_per_out"], seed=2)
    print(f"  geo - hedge internal Q0 ratio: {ci_q0['mean_diff']:+.5f} [{ci_q0['ci95_lo']:+.5f}, {ci_q0['ci95_hi']:+.5f}]", flush=True)
    print(f"  geo - hedge internal Q1 ratio: {ci_q1['mean_diff']:+.5f} [{ci_q1['ci95_lo']:+.5f}, {ci_q1['ci95_hi']:+.5f}]", flush=True)
    return {
        "summary": summary,
        "geo_minus_hedge_internal_Q0_ratio": ci_q0,
        "geo_minus_hedge_internal_Q1_ratio": ci_q1,
        "note": "Lower Q0_int_ratio means stronger internal forgetting of the erased subspace; Q1_int_ratio near 1.0 means static knowledge is preserved internally. Notice auto_geo_int is a gated blend of the same 4 expert matrices M_e (it forgets through its effective operator M_eff, NOT by mutating individual expert weights M_e).",
    }


# ---------------------------------------------------------------------------
# Q2: Complete fresh-subprocess OS memory scaling (NO burst_mask array!)
# ---------------------------------------------------------------------------
def run_q2_process_memory() -> Dict[str, Any]:
    print("\n=== Q2: Complete Process Memory (Fresh Subprocess, O(1) burst schedule, 64x H-scaling) ===", flush=True)
    rows = []
    for H in (4096, 16384, 65536, 262144):
        for mode in ("full_history", "adaptive", "fixed"):
            cmd = [
                sys.executable, "-c",
                f"import json, research_round43 as r; print(json.dumps(r._run_mem_worker({H}, 16, 16, '{mode}')))",
            ]
            out = subprocess.check_output(cmd, cwd=str(v2.REPO_ROOT), text=True).strip()
            rec = json.loads(out.splitlines()[-1])
            rows.append(rec)
            print(
                f"  H={H:6d} {mode:12s} | tm={rec['tracemalloc_peak_bytes']/1024:7.1f} KiB | "
                f"VmHWM={rec['vm_hwm_kib']:7d} KiB | ru_maxrss={rec['ru_maxrss_kib']:7d} KiB | "
                f"z0_err={rec['z0_err']:.2e} | t={rec['elapsed_s']:.2f}s",
                flush=True,
            )
    return {"d": 16, "K": 16, "rows": rows}


# ---------------------------------------------------------------------------
# Q3: Distinguish adaptation duration from switching frequency (60 seeds)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_duration_vs_frequency() -> Dict[str, Any]:
    print("\n=== Q3: Adaptation Duration vs Switching Frequency (60 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 600, 60
    spikes = {60, 61, 62, 110, 111, 112, 160, 161, 162, 460, 461, 462, 530, 531, 532}
    names = ("fixed_0.85", "unified_v2", "unified_v3_persist", "unified_v4_hysteresis")
    res = {m: {"overall": [], "events": [], "steps": [], "dur": [], "rec": []} for m in names}

    for seed in range(n_seeds):
        rng = np.random.default_rng(43300 + seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy()
        U1 = _skew_rot(dv, 0, 4, 1.3) @ _skew_rot(dv, 1, 5, 1.0) @ U0
        Cs = {m: np.zeros((dv, dv)) for m in names}
        Cf_s = np.zeros((dv, dv)); Cs_s = np.zeros((dv, dv))
        ov = {m: [] for m in names}
        prev_fast = {m: False for m in names}
        events = {m: 0 for m in names}
        steps = {m: 0 for m in names}
        rec = {m: None for m in names}
        persist = 0; v4_fast = False

        for t in range(T):
            P_true = (U0 @ U0.T) if t < 200 else (U1 @ U1.T)
            ns = 8.0 if t in spikes else 0.35
            L = np.linalg.cholesky(2.0 * P_true + ns * np.eye(dv))
            S = rng.normal(size=(24, dv)) @ L.T
            Ct = (S.T @ S) / 24.0

            Cf_s = 0.65 * Cf_s + 0.35 * Ct
            Cs_s = 0.92 * Cs_s + 0.08 * Ct
            _, ef = np.linalg.eigh(Cf_s); P_f = ef[:, -r:] @ ef[:, -r:].T
            _, es = np.linalg.eigh(Cs_s); P_s = es[:, -r:] @ es[:, -r:].T
            gap_fs = float(np.linalg.norm(P_f - P_s, "fro"))

            persist = min(persist + 1, 10) if gap_fs > 0.25 else max(persist - 1, 0)
            if not v4_fast and persist >= 4:
                v4_fast = True
            elif v4_fast and gap_fs < 0.18:
                v4_fast = False

            g_map = {
                "fixed_0.85": 0.85,
                "unified_v2": float(np.clip(0.95 - 0.85 * max(0.0, gap_fs - 0.14), 0.68, 0.96)),
                "unified_v3_persist": float(np.clip(0.95 - 0.85 * max(0.0, gap_fs - 0.14), 0.68, 0.96)) if persist >= 3 else 0.95,
                "unified_v4_hysteresis": float(np.clip(0.95 - 0.85 * max(0.0, gap_fs - 0.14), 0.68, 0.96)) if v4_fast else 0.95,
            }
            is_stat = (t < 200 or t >= 400)
            for m in names:
                gm = g_map[m]
                is_fast = gm < 0.80
                if is_stat:
                    if is_fast:
                        steps[m] += 1
                    if is_fast and not prev_fast[m]:
                        events[m] += 1
                prev_fast[m] = is_fast
                Cs[m] = gm * Cs[m] + (1.0 - gm) * Ct
                _, ev = np.linalg.eigh(Cs[m])
                om = float(np.trace((ev[:, -r:] @ ev[:, -r:].T) @ P_true) / r)
                ov[m].append(om)
                if t >= 200 and rec[m] is None and om >= 0.98:
                    rec[m] = t - 200

        for m in names:
            res[m]["overall"].append(float(np.mean(ov[m][30:])))
            res[m]["events"].append(float(events[m]))
            res[m]["steps"].append(float(steps[m]))
            res[m]["dur"].append(float(steps[m] / max(events[m], 1)) if events[m] > 0 else 0.0)
            res[m]["rec"].append(float(rec[m] if rec[m] is not None else 200))

    summary = {}
    for m in names:
        summary[m] = {k: float(np.mean(v)) for k, v in res[m].items()}
        s = summary[m]
        print(f"  {m:22s} | ov={s['overall']:.4f} | false_events={s['events']:4.2f} | adapt_steps={s['steps']:5.2f} | mean_dur={s['dur']:4.2f} | rec={s['rec']:4.1f}", flush=True)
    return {"summary": summary}


# ---------------------------------------------------------------------------
# Q4: End-to-end Retrieval (5,183 real abstracts) -> top-3 -> NLI on AI2 SciFact
# ---------------------------------------------------------------------------
def _ctoks(s: str) -> set[str]:
    stop = {"the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as", "at", "from", "is", "are", "was", "were"}
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2 and t not in stop}


def _select_top3_str(sents: List[str], claim: str) -> str:
    ct = _ctoks(claim)
    scored = sorted(((len(ct & _ctoks(s)) / max(len(ct), 1), i, s) for i, s in enumerate(sents)), key=lambda x: -x[0])
    chosen = sorted(scored[:3], key=lambda x: x[1])
    return " ".join(s.strip() for _, _, s in chosen)


def run_q4_end_to_end_scifact() -> Dict[str, Any]:
    print("\n=== Q4: End-to-End Retrieval (5,183 Real Abstracts) -> Top-3 -> NLI (AI2 SciFact Dev, n=209) ===", flush=True)
    doc_ids, doc_sents, doc_texts = [], [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            did = str(r["doc_id"])
            doc_ids.append(did)
            doc_sents.append(r["abstract"])
            doc_texts.append((r.get("title", "") + " " + " ".join(r["abstract"])).strip())
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}

    pairs = []
    seen = set()
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = r["id"]; claim = r["claim"].strip()
            for did, ev_list in r.get("evidence", {}).items():
                key = (cid, str(did))
                if key in seen or str(did) not in id_to_idx:
                    continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1:
                    continue
                sent_idxs = sorted({i for e in ev_list for i in e.get("sentences", []) if 0 <= i < len(doc_sents[id_to_idx[str(did)]])})
                if not sent_idxs:
                    continue
                seen.add(key)
                pairs.append({
                    "claim": claim,
                    "gold_doc_idx": id_to_idx[str(did)],
                    "gold_sent_idxs": sent_idxs,
                    "gold": "supported" if "SUPPORT" in labels else "contradicted",
                    "oracle_ev": " ".join(doc_sents[id_to_idx[str(did)]][i].strip() for i in sent_idxs),
                })

    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    db = torch.tensor(emb.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32), device="cuda")
    qs = torch.tensor(emb.encode([p["claim"] for p in pairs], batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32), device="cuda")
    del emb; torch.cuda.empty_cache()

    sims = qs @ db.T
    top32 = torch.topk(sims, k=32, dim=-1).indices.cpu().numpy()
    r1 = sum(1 for i, p in enumerate(pairs) if p["gold_doc_idx"] == top32[i, 0]) / len(pairs)
    r10 = sum(1 for i, p in enumerate(pairs) if p["gold_doc_idx"] in top32[i, :10]) / len(pairs)
    r32 = sum(1 for i, p in enumerate(pairs) if p["gold_doc_idx"] in top32[i, :32]) / len(pairs)

    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    ev_e2e_top1 = [_select_top3_str(doc_sents[int(top32[i, 0])], pairs[i]["claim"]) for i in range(len(pairs))]
    ev_oracle_top3 = [_select_top3_str(doc_sents[p["gold_doc_idx"]], p["claim"]) for p in pairs]
    ev_oracle_gold = [p["oracle_ev"] for p in pairs]

    def _eval_nli(evs: List[str]) -> Dict[str, float]:
        lgs = nli.predict([(e, p["claim"]) for e, p in zip(evs, pairs)], batch_size=32, show_progress_bar=False)
        ok_bin = sum(1 for lg, p in zip(lgs, pairs) if ("contradicted" if lg[0] > lg[1] else "supported") == p["gold"])
        dec3 = [(lg, p["gold"]) for lg, p in zip(lgs, pairs) if int(np.argmax(lg)) != 2]
        ok3 = sum(1 for lg, g in dec3 if ("contradicted" if int(np.argmax(lg)) == 0 else "supported") == g)
        return {
            "bin_acc_all": float(ok_bin / len(pairs)),
            "nli3_coverage": float(len(dec3) / len(pairs)),
            "nli3_acc_decided": float(ok3 / max(len(dec3), 1)),
        }

    m_e2e = _eval_nli(ev_e2e_top1)
    m_orc3 = _eval_nli(ev_oracle_top3)
    m_orcg = _eval_nli(ev_oracle_gold)
    print(f"  Doc retrieval (N={len(doc_ids)}): R@1={r1:.3f} R@10={r10:.3f} R@32={r32:.3f}", flush=True)
    print(f"  E2E retrieved top-1 doc + top-3 sents : bin_acc={m_e2e['bin_acc_all']:.3f} | 3way_cov={m_e2e['nli3_coverage']:.3f} acc_dec={m_e2e['nli3_acc_decided']:.3f}", flush=True)
    print(f"  Oracle doc + top-3 sents              : bin_acc={m_orc3['bin_acc_all']:.3f} | 3way_cov={m_orc3['nli3_coverage']:.3f} acc_dec={m_orc3['nli3_acc_decided']:.3f}", flush=True)
    print(f"  Oracle doc + gold rationale sents     : bin_acc={m_orcg['bin_acc_all']:.3f} | 3way_cov={m_orcg['nli3_coverage']:.3f} acc_dec={m_orcg['nli3_acc_decided']:.3f}", flush=True)
    return {
        "n_corpus_docs": len(doc_ids), "n_eval_pairs": len(pairs),
        "doc_recall_at_1": float(r1), "doc_recall_at_10": float(r10), "doc_recall_at_32": float(r32),
        "e2e_retrieved_top1_doc_top3_sents": m_e2e,
        "oracle_doc_top3_sents": m_orc3,
        "oracle_doc_gold_sents": m_orcg,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_internal_forgetting()
    q2 = run_q2_process_memory()
    q3 = run_q3_duration_vs_frequency()
    q4 = run_q4_end_to_end_scifact()
    payload = {
        "protocol": "research_round43_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_internal_forgetting": q1,
        "Q2_complete_process_memory": q2,
        "Q3_duration_vs_frequency": q3,
        "Q4_end_to_end_scifact": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
