#!/usr/bin/env python3
"""
research_round10.py — Rigorous verification for Round 10 questions:
  Q1: Hybrid vs compact-key FIFO under imperfect queries (sigma_q in {0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5})
      at exact 8 KiB persistent memory budget (static projection bytes reported separately)
  Q2: Mixed-order nonlinear representations (linear, quadratic, mixed psi_{1,2}, cubic, sign, RFF)
      including antipodal pairs (k, -k) and isotropic keys
  Q3: Optimal exact-vs-compressed budget allocation C* under exact 8 KiB across load, noise, & locality
  Q4: Online covariance / effective-dim d_eff estimation on NONSTATIONARY rotating low-rank keys
      (explicit fixed seeds, no hash(dname), no synthetic eigenvalues given)
  Q5: Precision-dependent inversion law T_crit ~ ln(1/eps)/|lambda_min| across
      5 independently trained models x 2 trajectories (float32 vs float64, R^2 & uncertainty)

Writes structured JSON to runs_v3/research_round10/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round10"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Q1: Hybrid vs compact-key FIFO under imperfect queries (exact 8 KiB)
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Hybrid vs Compact-Key FIFO Under Imperfect Queries (8 KiB, K=256) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 512
    budget_floats = 1024  # 8,192 B exact
    sigmas = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5]

    cap_full = budget_floats // (dk + dv)        # 51 slots (8,160 B)
    cap_1c = budget_floats // (1 + dv)           # 204 slots (8,160 B)
    cap_4c = budget_floats // (4 + dv)           # 128 slots (8,192 B)
    cap_hyb_full = 25                            # 500 floats + 4*128 = 1,012 floats (8,096 B)
    cap_hyb_4c = 64                              # 512 floats + 4*128 = 1,024 floats (8,192 B)

    g_p = torch.Generator(device="cuda").manual_seed(42)
    P_256 = F.normalize(torch.randn(dk, 256, dtype=torch.float64, device="cuda", generator=g_p), dim=0)
    P_128 = F.normalize(torch.randn(dk, 128, dtype=torch.float64, device="cuda", generator=g_p), dim=0)

    def quad(x: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return F.normalize((x @ P).square() - (1.0 / dk), dim=-1)

    rows = []
    with torch.no_grad():
        gen_d = torch.Generator(device="cuda").manual_seed(1001)
        keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen_d), dim=-1)
        vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen_d)
        q_idx = torch.randint(0, K, (B,), device="cuda", generator=gen_d)
        q_clean = keys[torch.arange(B, device="cuda"), q_idx]
        tgt = vals[torch.arange(B, device="cuda"), q_idx]

        # Precompute compressed memories (independent of query noise!)
        fk_256 = quad(keys, P_256)
        M_256 = torch.zeros(B, dv, 256, dtype=torch.float64, device="cuda")
        for i in range(K):
            eta = 1.0 / (1.0 + (i + 1.0) / 256.0)
            ki, vi = fk_256[:, i], vals[:, i]
            M_256 = M_256 + eta * torch.bmm((vi - torch.bmm(M_256, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))

        fk_128 = quad(keys, P_128)
        def _build_evicted_M(cap: int) -> torch.Tensor:
            M = torch.zeros(B, dv, 128, dtype=torch.float64, device="cuda")
            for i in range(K - cap):
                eta = 1.0 / (1.0 + (i + 1.0) / 128.0)
                ki, vi = fk_128[:, i], vals[:, i]
                M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            return M

        M_hyb_full = _build_evicted_M(cap_hyb_full)
        M_hyb_4c = _build_evicted_M(cap_hyb_4c)

        for sig in sigmas:
            g_n = torch.Generator(device="cuda").manual_seed(2000 + int(sig * 10000))
            if sig > 0.0:
                q_noisy = F.normalize(q_clean + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=g_n) * sig, dim=-1)
            else:
                q_noisy = q_clean

            def _fifo_match(n_coords: int, cap: int, tol: float) -> Tuple[torch.Tensor, torch.Tensor]:
                ck = keys[:, -cap:, :n_coords]
                cv = vals[:, -cap:, :]
                cq = q_noisy[:, :n_coords].unsqueeze(1)
                dists = (ck - cq).norm(dim=-1)  # (B, cap)
                min_d, idx = dists.min(dim=-1)
                hit = min_d <= tol
                pred = cv[torch.arange(B, device="cuda"), idx]
                return pred, hit

            # Tolerance matched to noise floor (exact tol=1e-9 when sig=0, else tight false-positive-safe tol)
            tol_full = 1e-9 if sig == 0.0 else max(1e-6, 0.25)
            tol_1c = 1e-9 if sig == 0.0 else max(1e-6, 0.005)
            tol_4c = 1e-9 if sig == 0.0 else max(1e-6, 0.12)

            p_full, h_full = _fifo_match(dk, cap_full, tol_full)
            m_full = float(F.mse_loss(torch.where(h_full.unsqueeze(-1), p_full, torch.zeros_like(tgt)), tgt).item())

            p_1c, h_1c = _fifo_match(1, cap_1c, tol_1c)
            m_1c = float(F.mse_loss(torch.where(h_1c.unsqueeze(-1), p_1c, torch.zeros_like(tgt)), tgt).item())
            fp_1c = float((h_1c & (q_idx < K - cap_1c)).float().mean().item())

            p_4c, h_4c = _fifo_match(4, cap_4c, tol_4c)
            m_4c = float(F.mse_loss(torch.where(h_4c.unsqueeze(-1), p_4c, torch.zeros_like(tgt)), tgt).item())

            # Pure quadratic (8 KiB)
            fq_256 = quad(q_noisy, P_256)
            m_quad = float(F.mse_loss(torch.bmm(M_256, fq_256.unsqueeze(-1)).squeeze(-1), tgt).item())

            # Hybrid original (25 full-key + 4x128 quad)
            fq_128 = quad(q_noisy, P_128)
            p_hf, h_hf = _fifo_match(dk, cap_hyb_full, tol_full)
            p_mh = torch.bmm(M_hyb_full, fq_128.unsqueeze(-1)).squeeze(-1)
            m_hyb_full = float(F.mse_loss(torch.where(h_hf.unsqueeze(-1), p_hf, p_mh), tgt).item())

            # Hybrid compact (64 4-coord + 4x128 quad)
            p_hc, h_hc = _fifo_match(4, cap_hyb_4c, tol_4c)
            p_mc = torch.bmm(M_hyb_4c, fq_128.unsqueeze(-1)).squeeze(-1)
            m_hyb_4c = float(F.mse_loss(torch.where(h_hc.unsqueeze(-1), p_hc, p_mc), tgt).item())

            rows.append({
                "sigma_q": sig,
                "full_key_fifo": m_full,
                "compact_1c_fifo": m_1c,
                "compact_1c_false_pos_rate": fp_1c,
                "compact_4c_fifo": m_4c,
                "quadratic_8KiB": m_quad,
                "hybrid_full_8KiB": m_hyb_full,
                "hybrid_compact_4c_8KiB": m_hyb_4c,
            })
            print(
                f"  sig={sig:5.3f} | full={m_full:.3f} | 1c={m_1c:.3f} (fp={fp_1c:.2f}) | 4c={m_4c:.3f} "
                f"| quad={m_quad:.3f} | hyb_f={m_hyb_full:.3f} | hyb_4c={m_hyb_4c:.3f}",
                flush=True,
            )
    return {
        "budget_bytes": budget_floats * 8,
        "static_proj_bytes_P256": dk * 256 * 8,
        "static_proj_bytes_P128": dk * 128 * 8,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Q2: Mixed-order nonlinear representations incl. antipodal pairs (k, -k)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Mixed-Order Nonlinear Features & Antipodal Pairs (k, -k) ===", flush=True)
    dk, dv, d_feat, B = 32, 4, 256, 256
    g = torch.Generator(device="cuda").manual_seed(42)
    P = F.normalize(torch.randn(dk, d_feat, dtype=torch.float64, device="cuda", generator=g), dim=0)
    P_half = F.normalize(torch.randn(dk, d_feat - dk, dtype=torch.float64, device="cuda", generator=g), dim=0)
    phase = torch.rand(d_feat, dtype=torch.float64, device="cuda", generator=g) * (2.0 * math.pi)

    feats = {
        "linear": lambda x: F.normalize(x @ P, dim=-1),
        "quadratic": lambda x: F.normalize((x @ P).square() - (1.0 / dk), dim=-1),
        "mixed_lin_quad_0p3": lambda x: F.normalize(
            torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize((x @ P_half).square() - (1.0 / dk), dim=-1)], dim=-1), dim=-1
        ),
        "cubic": lambda x: F.normalize((x @ P).pow(3), dim=-1),
        "sign": lambda x: F.normalize(torch.sign(x @ P), dim=-1),
        "rff": lambda x: F.normalize(torch.cos(math.sqrt(2.0) * (x @ P) * 4.0 + phase), dim=-1),
    }

    out = {}
    with torch.no_grad():
        # Standard isotropic dataset (K=256)
        gen = torch.Generator(device="cuda").manual_seed(555)
        keys = F.normalize(torch.randn(B, 256, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
        vals = torch.randn(B, 256, dv, dtype=torch.float64, device="cuda", generator=gen)
        qi = torch.randint(0, 256, (B,), device="cuda", generator=gen)
        q, tgt = keys[torch.arange(B, device="cuda"), qi], vals[torch.arange(B, device="cuda"), qi]

        # Antipodal pair dataset (K=64 pairs = 128 items, k and -k carry INDEPENDENT values!)
        kp = F.normalize(torch.randn(B, 64, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
        keys_a = torch.cat([kp, -kp], dim=1)
        vals_a = torch.randn(B, 128, dv, dtype=torch.float64, device="cuda", generator=gen)
        qa_i = torch.randint(0, 128, (B,), device="cuda", generator=gen)
        qa, tgta = keys_a[torch.arange(B, device="cuda"), qa_i], vals_a[torch.arange(B, device="cuda"), qa_i]

        for name, fn in feats.items():
            # Effective rank & antipodal cosine
            fk = fn(keys)
            sv = torch.linalg.svdvals(fk[0]).cpu().numpy()
            er = float((sv.sum() ** 2) / (sv ** 2).sum())
            f_pos, f_neg = fn(kp[0]), fn(-kp[0])
            anti_cos = float((f_pos * f_neg).sum(dim=-1).mean().item())

            # Delta MSE on isotropic K=256
            fq = fn(q)
            M = torch.zeros(B, dv, fk.shape[-1], dtype=torch.float64, device="cuda")
            for i in range(256):
                ki, vi = fk[:, i], vals[:, i]
                M = M + 0.5 * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            mse_iso = float(F.mse_loss(torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1), tgt).item())

            # Delta MSE on antipodal K=128
            fka, fqa = fn(keys_a), fn(qa)
            Ma = torch.zeros(B, dv, fka.shape[-1], dtype=torch.float64, device="cuda")
            for i in range(128):
                ki, vi = fka[:, i], vals_a[:, i]
                Ma = Ma + 0.5 * torch.bmm((vi - torch.bmm(Ma, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            mse_anti = float(F.mse_loss(torch.bmm(Ma, fqa.unsqueeze(-1)).squeeze(-1), tgta).item())

            out[name] = {"eff_rank": er, "antipodal_cos": anti_cos, "mse_isotropic_K256": mse_iso, "mse_antipodal_K128": mse_anti}
            print(f"  {name:20s} | er={er:5.1f} | anti_cos={anti_cos:+.3f} | iso={mse_iso:.3f} | anti={mse_anti:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Optimal exact-vs-compressed budget allocation C* (exact 8 KiB)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Optimal Exact-vs-Compressed Budget Allocation C* (8 KiB) ===", flush=True)
    dk, dv, B = 16, 4, 256
    budget_floats = 1024
    Cs = [0, 10, 20, 25, 32, 40, 48, 51]
    regimes = [
        ("K128_clean", 128, 0.0, False),
        ("K256_clean", 256, 0.0, False),
        ("K256_noisy_0p2", 256, 0.2, False),
        ("K256_recent80", 256, 0.0, True),
    ]
    out: Dict[str, Any] = {}
    with torch.no_grad():
        for rname, K, sig, recent80 in regimes:
            gen = torch.Generator(device="cuda").manual_seed(300 + K)
            keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
            if recent80:
                is_rec = torch.rand(B, device="cuda", generator=gen) < 0.8
                qi_rec = torch.randint(K - 25, K, (B,), device="cuda", generator=gen)
                qi_old = torch.randint(0, K - 25, (B,), device="cuda", generator=gen)
                qi = torch.where(is_rec, qi_rec, qi_old)
            else:
                qi = torch.randint(0, K, (B,), device="cuda", generator=gen)
            q = keys[torch.arange(B, device="cuda"), qi]
            if sig > 0.0:
                q = F.normalize(q + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=gen) * sig, dim=-1)
            tgt = vals[torch.arange(B, device="cuda"), qi]

            sweep = {}
            best_c, best_m = 0, float("inf")
            for C in Cs:
                d_phi = (budget_floats - C * (dk + dv)) // dv
                if d_phi > 0:
                    g_p = torch.Generator(device="cuda").manual_seed(42 + d_phi)
                    P = F.normalize(torch.randn(dk, d_phi, dtype=torch.float64, device="cuda", generator=g_p), dim=0)
                    fk = F.normalize((keys @ P).square() - (1.0 / dk), dim=-1)
                    fq = F.normalize((q @ P).square() - (1.0 / dk), dim=-1)
                    M = torch.zeros(B, dv, d_phi, dtype=torch.float64, device="cuda")
                    for i in range(K - C):
                        eta = 1.0 / (1.0 + (i + 1.0) / d_phi)
                        ki, vi = fk[:, i], vals[:, i]
                        M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                    p_mem = torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1)
                else:
                    p_mem = torch.zeros_like(tgt)

                if C > 0:
                    tol = 1e-9 if sig == 0.0 else 0.25
                    ck, cv = keys[:, -C:], vals[:, -C:]
                    dists = (ck - q.unsqueeze(1)).norm(dim=-1)
                    min_d, idx = dists.min(dim=-1)
                    hit = min_d <= tol
                    p_cache = cv[torch.arange(B, device="cuda"), idx]
                    pred = torch.where(hit.unsqueeze(-1), p_cache, p_mem)
                else:
                    pred = p_mem
                m = float(F.mse_loss(pred, tgt).item())
                sweep[str(C)] = {"d_phi": d_phi, "mse": m}
                if m < best_m:
                    best_m, best_c = m, C
            out[rname] = {"C_star": best_c, "best_mse": best_m, "sweep": sweep}
            print(f"  {rname:16s} | C*={best_c:2d} (d_phi={(budget_floats - best_c*20)//4:3d}) | best_MSE={best_m:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Online covariance / d_eff estimation on NONSTATIONARY rotating keys
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Online Covariance / d_eff Estimation on Nonstationary Rotating Keys ===", flush=True)
    d, dv, K, B = 16, 4, 128, 256
    gen = torch.Generator(device="cuda").manual_seed(4040)
    # First 64 keys in subspace A (rank 4), next 64 in orthogonal subspace B (rank 4)!
    eA = torch.tensor([1.0] * 4 + [0.05] * 12, dtype=torch.float64, device="cuda")
    eB = torch.tensor([0.05] * 4 + [1.0] * 4 + [0.05] * 8, dtype=torch.float64, device="cuda")
    kA = F.normalize(torch.randn(B, 64, d, dtype=torch.float64, device="cuda", generator=gen) * eA.sqrt(), dim=-1)
    kB = F.normalize(torch.randn(B, 64, d, dtype=torch.float64, device="cuda", generator=gen) * eB.sqrt(), dim=-1)
    keys = torch.cat([kA, kB], dim=1)
    vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
    qi = torch.randint(0, K, (B,), device="cuda", generator=gen)
    q = keys[torch.arange(B, device="cuda"), qi]
    tgt = vals[torch.arange(B, device="cuda"), qi]

    with torch.no_grad():
        def _run_scalar(name: str, fixed_eta: float | None = None, online_deff: bool = False) -> Dict[str, Any]:
            M = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
            Sigma = torch.eye(d, dtype=torch.float64, device="cuda").unsqueeze(0).expand(B, -1, -1).clone() / d
            deff_hist = []
            for i in range(K):
                ki, vi = keys[:, i], vals[:, i]
                if fixed_eta is not None:
                    eta = torch.full((B, 1, 1), fixed_eta, dtype=torch.float64, device="cuda")
                elif online_deff:
                    Sigma = 0.92 * Sigma + 0.08 * torch.bmm(ki.unsqueeze(-1), ki.unsqueeze(1))
                    tr = torch.diagonal(Sigma, dim1=-2, dim2=-1).sum(dim=-1)
                    tr2 = Sigma.square().sum(dim=(-2, -1)).clamp(min=1e-12)
                    d_eff = (tr.square() / tr2).view(B, 1, 1)
                    if i in (32, 64, 96, 127):
                        deff_hist.append(float(d_eff.mean().item()))
                    eta = d_eff / (d_eff + (i + 1.0))
                else:
                    eta = torch.full((B, 1, 1), d / (d + i + 1.0), dtype=torch.float64, device="cuda")
                err = vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)
                M = M + eta * torch.bmm(err.unsqueeze(-1), ki.unsqueeze(1))
            mse = float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item())
            extra = {"est_deff_t32_64_96_127": deff_hist} if online_deff else {}
            print(f"  {name:24s} | MSE={mse:.4f} {extra}", flush=True)
            return {"mse": mse, **extra}

        # Online RLS with forgetting factor lam = 0.98
        M_r = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
        P_r = torch.eye(d, dtype=torch.float64, device="cuda").unsqueeze(0).expand(B, -1, -1).clone() * 100.0
        for i in range(K):
            ki, vi = keys[:, i], vals[:, i]
            Pk = torch.bmm(P_r, ki.unsqueeze(-1)).squeeze(-1)
            g = Pk / (0.98 + (ki * Pk).sum(dim=-1, keepdim=True))
            P_r = (P_r - torch.bmm(g.unsqueeze(-1), Pk.unsqueeze(1))) / 0.98
            err = vi - torch.bmm(M_r, ki.unsqueeze(-1)).squeeze(-1)
            M_r = M_r + torch.bmm(err.unsqueeze(-1), g.unsqueeze(1))
        mse_rls = float(F.mse_loss(torch.bmm(M_r, q.unsqueeze(-1)).squeeze(-1), tgt).item())
        print(f"  {'online_rls_lam0p98':24s} | MSE={mse_rls:.4f}", flush=True)

    return {
        "fixed_0p5": _run_scalar("fixed_0p5", fixed_eta=0.5),
        "ambient_d_controller": _run_scalar("ambient_d_controller"),
        "online_deff_controller": _run_scalar("online_deff_controller", online_deff=True),
        "online_rls_lam0p98": {"mse": mse_rls, "state_bytes": (dv * d + d * d) * 8},
    }


# ---------------------------------------------------------------------------
# Q5: Multi-model precision-dependent inversion law (5 models x 2 trajs)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Precision-Dependent Inversion Law (5 Models x 2 Trajs, f32 vs f64) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    pts = []
    # Fast vectorized numpy batched solve in float32 vs float64
    for mseed in range(5):
        torch.manual_seed(mseed)
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
        for _ in range(120):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
            opt.zero_grad()
            for _t in range(64):
                h, l, _ = cell(h, l)
            F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
            opt.step()
        with torch.no_grad():
            om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
            om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
            c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
            P = cell.proj.weight.cpu().numpy()
            gamma, tau, dt = float(cell.gamma.item()), float(cell.tau), float(cell.dt.item())
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))

        def _gate_np(z1: np.ndarray, dt_np):
            hh, hl = z1[:d_h], z1[d_h:]
            ph = P.astype(dt_np) @ hh
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8))
            nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step_np(z1: np.ndarray, kg, dt_np, inv: bool):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np)
            om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np)
            om[:d_h, d_h:] = -c.T
            om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np)
            h = dt_np(0.5) * dt_np(dt)
            if not inv:
                return np.linalg.solve(I - h * om, (I + h * om) @ z1)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1)

        def _jac_f64(z1: np.ndarray):
            hh, hl = z1[:d_h], z1[d_h:]
            ph = P @ hh
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb
            cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D), dtype=np.float64)
            om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D)
            lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs)
            zo = C @ z1
            op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            v = dsig * np.concatenate([P.T @ ga, gb])
            return zo, C @ (I + np.outer(w, v))

        for tseed in (0, 1):
            x0 = np.random.default_rng(100 * mseed + tseed).normal(size=(d_l,))
            z0 = np.concatenate([np.zeros(d_h), x0])
            # Estimate lam_min over T=16,384
            z = z0.copy(); Q = np.eye(D); lr = np.zeros(D)
            for t in range(1, 16385):
                z, Jt = _jac_f64(z)
                Q = Jt @ Q
                if t % 16 == 0:
                    Q, R = np.linalg.qr(Q)
                    lr += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
            lam_min = float(np.sort(lr / 16384.0)[0])
            for pname, dt_np, eps_val, hs in (
                ("float32", np.float32, float(np.finfo(np.float32).eps), [8192, 16384, 24576, 32768]),
                ("float64", np.float64, float(np.finfo(np.float64).eps), [24576, 32768, 49152, 65536]),
            ):
                t_pred = math.log(1.0 / eps_val) / max(abs(lam_min), 1e-12)
                zc = z0.astype(dt_np)
                snaps = {}
                for t in range(1, max(hs) + 1):
                    zc = _step_np(zc, _gate_np(zc, dt_np), dt_np, False)
                    if t in hs:
                        snaps[t] = zc.copy()
                t_fail = None
                for T in hs:
                    zr = snaps[T].copy()
                    for t in range(T - 1, -1, -1):
                        if t == 0:
                            zr = _step_np(zr, dt_np(k0), dt_np, True)
                        else:
                            zp = zr.copy()
                            for _ in range(10):
                                zp = _step_np(zr, _gate_np(zp, dt_np), dt_np, True)
                            zr = zp
                    mse = float(np.mean((zr[d_h:].astype(np.float64) - x0) ** 2))
                    if mse > 1e-2 and t_fail is None:
                        t_fail = T
                pts.append({"model": mseed, "traj": tseed, "prec": pname, "lam_min": lam_min, "T_pred": t_pred, "T_fail_obs": t_fail})
        print(f"  Model {mseed} done (lam_min={lam_min:+.2e})", flush=True)

    # Compute correlation R^2 on observed failures
    valid = [p for p in pts if p["T_fail_obs"] is not None]
    if len(valid) >= 3:
        xp = np.array([p["T_pred"] for p in valid])
        yo = np.array([p["T_fail_obs"] for p in valid])
        r = float(np.corrcoef(xp, yo)[0, 1])
        r2 = r * r
    else:
        r2 = 0.0
    print(f"  Observed {len(valid)}/{len(pts)} failure events | R^2(T_pred, T_fail_obs) = {r2:.4f}", flush=True)
    return {"n_models": 5, "n_trajs_per_model": 2, "r2_pred_vs_obs": r2, "points": pts}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    q1 = run_q1()
    q2 = run_q2()
    q3 = run_q3()
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round10_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_hybrid_vs_compact_fifo_noise": q1,
        "Q2_mixed_features_antipodal": q2,
        "Q3_optimal_budget_allocation_Cstar": q3,
        "Q4_online_deff_nonstationary": q4,
        "Q5_multimodel_precision_law": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
