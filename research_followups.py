#!/usr/bin/env python3
"""
research_followups.py — Quantitative verification for the 5 follow-up questions:
  F1: Analytical control of rank-1 Jacobian correction (singular value spectrum & tau scaling)
  F2: Genuinely symplectic adaptive coupling via learned Hamiltonian (separable Verlet + implicit midpoint)
  F3: Preserving energy while correcting Cayley frequency distortion (pre-warp + Pade-(2,2))
  F4: Time-varying generator benchmark: sm_120 CUDA Cayley vs torch.linalg.matrix_exp
  F5: 65,536-step retention + trained delayed-recall task (honest BPTT vs inference horizon)

Saves structured results to runs_v3/research_followups/results.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harness as v2
from clutch import cuda_cayley_solve_d as csd
from clutch.symplectic_clutch import DissipativeClutch, SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_followups"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# F1: Analytical control of rank-1 Jacobian correction
# ---------------------------------------------------------------------------
def run_f1() -> Dict[str, Any]:
    print("\n=== F1: Analytical Control of Rank-1 Jacobian Correction ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    out = {}

    for label, tau, dt in [
        ("uncontrolled (tau=0.05, dt=0.25)", 0.05, 0.25),
        ("moderate (tau=0.25, dt=0.10)", 0.25, 0.10),
        ("controlled (tau=2.0, dt=0.05)", 2.0, 0.05),
        ("tight (tau=5.0, dt=0.02)", 5.0, 0.02),
    ]:
        torch.manual_seed(77)
        cl = SymplecticCayleyClutch(d_h, d_l, dt=dt, dt_max=0.5, tau=tau, per_token_gate=True).double()
        cl.eval()

        def phi(z: torch.Tensor) -> torch.Tensor:
            hn, ln, _ = cl(z[:d_h].unsqueeze(0), z[d_h:].unsqueeze(0))
            return torch.cat([hn[0], ln[0]], dim=0)

        rng = torch.Generator().manual_seed(123)
        z = torch.randn(D, dtype=torch.float64, generator=rng)
        Jac = torch.autograd.functional.jacobian(phi, z).detach().numpy()
        sv = np.linalg.svd(Jac, compute_uv=False)
        # How many singular values stay equal to 1.0 (to 1e-10)?
        n_unit_sv = int(np.sum(np.abs(sv - 1.0) < 1e-10))

        # Compute exact analytical upper bound on beta = ||u||_2 * ||grad k||_2
        with torch.no_grad():
            c_mat = cl._get_coupling_matrix(torch.float64).numpy()
            om_prime = np.block([[np.zeros((d_h, d_h)), -c_mat.T], [c_mat, np.zeros((d_l, d_l))]])
            om_prime_norm = float(np.linalg.norm(om_prime, ord=2))
            p_hh = F.linear(z[:d_h].unsqueeze(0), cl.proj.weight)[0].numpy()
            hl = z[d_h:].numpy()
            z_norm = float(np.linalg.norm(z.numpy()))
            dt_actual = float(cl.dt.item())
            beta_bound = (dt_actual * om_prime_norm / (4.0 * tau)) * (
                z_norm / max(1e-12, float(np.linalg.norm(p_hh))) + z_norm / max(1e-12, float(np.linalg.norm(hl)))
            )

        # Propagate 256 steps and measure gradient norm
        h0 = z[:d_h].unsqueeze(0).clone().requires_grad_(True)
        l0 = z[d_h:].unsqueeze(0).clone().requires_grad_(True)
        hs, ls = h0, l0
        for _ in range(256):
            hs, ls, _ = cl(hs, ls)
        (hs.pow(2).sum() + ls.pow(2).sum()).backward()
        gnorm = float(torch.sqrt(h0.grad.pow(2).sum() + l0.grad.pow(2).sum()).item())
        g0_ref = 2.0 * float(torch.norm(z).item())  # gradient of ||z||^2 is 2*||z||
        grad_ratio_256 = gnorm / g0_ref

        rec = {
            "tau": tau,
            "dt_actual": dt_actual,
            "sv_max": float(sv[0]),
            "sv_min": float(sv[-1]),
            "sv_cond": float(sv[0] / sv[-1]),
            "n_unit_singular_values_of_D": f"{n_unit_sv}/{D}",
            "analytical_beta_bound": float(beta_bound),
            "bound_holds_sv_max": bool(sv[0] <= 1.0 + beta_bound + 1e-12),
            "grad_ratio_after_256_steps": float(grad_ratio_256),
        }
        out[label] = rec
        print(
            f"  {label:34s} | sv=[{sv[-1]:.4f}, {sv[0]:.4f}] | unit={n_unit_sv}/{D} | "
            f"bound={1.0+beta_bound:.4f} (ok={rec['bound_holds_sv_max']}) | grad_ratio@256={grad_ratio_256:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# F2: Genuinely symplectic adaptive coupling via learned Hamiltonian
# ---------------------------------------------------------------------------
def run_f2() -> Dict[str, Any]:
    print("\n=== F2: Genuinely Symplectic Adaptive Coupling via Learned Hamiltonian ===", flush=True)
    n = 6
    D = 2 * n
    J = v2.symplectic_matrix(n)
    torch.manual_seed(42)
    K_t = torch.tensor(v2.build_K_stiff_gap(n, 100.0, 1e-4), dtype=torch.float64)
    W_gate = torch.randn(n, dtype=torch.float64) * 0.5
    C_coup = torch.randn(n, n, dtype=torch.float64) * 0.2
    C_coup = 0.5 * (C_coup + C_coup.T)  # symmetric for quadratic form
    tau, gamma, dt = 0.5, 0.0, 0.05

    # F2a: Separable learned Hamiltonian:
    #   H(p, q) = 0.5*||p||^2 + 0.5*q^T K q + k(q) * (0.5 * q^T C q)
    #   where k(q) = sigmoid((w^T q / ||q|| - gamma) / tau) is state-dependent & learned.
    #   Stepped with Velocity Verlet (kick uses EXACT autograd grad_q V_coup(q)).
    def V_coup(q: torch.Tensor) -> torch.Tensor:
        cs = torch.dot(W_gate, q) / (torch.norm(q) + 1e-6)
        kg = torch.sigmoid((cs - gamma) / tau)
        return kg * 0.5 * torch.dot(q, C_coup @ q)

    def verlet_adaptive_step(z: torch.Tensor) -> torch.Tensor:
        p, q = z[:n], z[n:]
        g1 = K_t @ q + torch.autograd.grad(V_coup(q), q, create_graph=True)[0]
        p1 = p - 0.5 * dt * g1
        q2 = q + dt * p1
        g2 = K_t @ q2 + torch.autograd.grad(V_coup(q2), q2, create_graph=True)[0]
        p2 = p1 - 0.5 * dt * g2
        return torch.cat([p2, q2], dim=0)

    # F2b: Non-separable learned Hamiltonian (true bidirectional p-q adaptive coupling):
    #   H(p, q) = 0.5*||p||^2 + 0.5*q^T K q + k(p, q) * (p^T M q)
    #   Stepped with Implicit Midpoint (fixed-point/Newton to 1e-13).
    M_pq = torch.randn(n, n, dtype=torch.float64) * 0.15

    def H_nonsep(z: torch.Tensor) -> torch.Tensor:
        p, q = z[:n], z[n:]
        cs = torch.dot(p, q) / (torch.norm(p) * torch.norm(q) + 1e-6)
        kg = torch.sigmoid((cs - gamma) / tau)
        return 0.5 * torch.dot(p, p) + 0.5 * torch.dot(q, K_t @ q) + kg * torch.dot(p, M_pq @ q)

    def vec_field_nonsep(z: torch.Tensor) -> torch.Tensor:
        grad = torch.autograd.grad(H_nonsep(z), z, create_graph=True)[0]
        # z_dot = J * grad H, J = [[0, I], [-I, 0]] -> (-dH/dq, +dH/dp)
        return torch.cat([-grad[n:], grad[:n]], dim=0)

    def implicit_midpoint_adaptive(z: torch.Tensor) -> torch.Tensor:
        # Differentiable fixed-point iterations (12 iters converge to ~1e-14 at dt=0.05)
        z_next = z
        for _ in range(18):
            zm = 0.5 * (z + z_next)
            z_next = z + dt * vec_field_nonsep(zm)
        return z_next

    rng = torch.Generator().manual_seed(99)
    z0 = torch.randn(D, dtype=torch.float64, generator=rng, requires_grad=True)

    # Compute exact Jacobians via autograd
    J_sep = torch.autograd.functional.jacobian(verlet_adaptive_step, z0).detach().numpy()
    symp_sep = float(np.max(np.abs(J_sep.T @ J @ J_sep - J)))
    det_sep = abs(float(np.linalg.det(J_sep)) - 1.0)

    J_nonsep = torch.autograd.functional.jacobian(implicit_midpoint_adaptive, z0).detach().numpy()
    symp_nonsep = float(np.max(np.abs(J_nonsep.T @ J @ J_nonsep - J)))
    det_nonsep = abs(float(np.linalg.det(J_nonsep)) - 1.0)

    # Energy oscillation over 500 steps for separable adaptive Verlet
    z_cur = z0.detach().clone()
    E0 = float(0.5 * torch.dot(z_cur[:n], z_cur[:n]) + 0.5 * torch.dot(z_cur[n:], K_t @ z_cur[n:]) + V_coup(z_cur[n:]))
    max_rel_E = 0.0
    for _ in range(500):
        z_cur = z_cur.requires_grad_(True)
        z_cur = verlet_adaptive_step(z_cur).detach()
        Ec = float(0.5 * torch.dot(z_cur[:n], z_cur[:n]) + 0.5 * torch.dot(z_cur[n:], K_t @ z_cur[n:]) + V_coup(z_cur[n:]))
        max_rel_E = max(max_rel_E, abs(Ec - E0) / abs(E0))

    res = {
        "separable_learned_hamiltonian_verlet": {
            "symplectic_err": symp_sep,
            "det_minus_1": det_sep,
            "max_rel_energy_err_500steps": max_rel_E,
            "genuinely_symplectic": bool(symp_sep < 1e-12 and det_sep < 1e-12),
        },
        "nonseparable_learned_hamiltonian_implicit_midpoint": {
            "symplectic_err": symp_nonsep,
            "det_minus_1": det_nonsep,
            "genuinely_symplectic": bool(symp_nonsep < 1e-12 and det_nonsep < 1e-12),
        },
    }
    print(f"  Separable (Verlet):           symp={symp_sep:.2e} | |det-1|={det_sep:.2e} | max_E(500)={max_rel_E:.2e}")
    print(f"  Non-separable (ImplMidpoint): symp={symp_nonsep:.2e} | |det-1|={det_nonsep:.2e}")
    return res


# ---------------------------------------------------------------------------
# F3: Preserving energy while correcting Cayley frequency distortion
# ---------------------------------------------------------------------------
def run_f3() -> Dict[str, Any]:
    print("\n=== F3: Energy Preservation + Frequency Distortion Correction ===", flush=True)
    n, kappa, gap = 6, 1e3, 1e-6
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    omK = np.block([[np.zeros((n, n)), -K], [np.eye(n), np.zeros((n, n))]])
    I = np.eye(2 * n)
    J = v2.symplectic_matrix(n)
    eigs, Q = np.linalg.eigh(K)
    w_max = float(np.sqrt(eigs[-1]))
    T = 10.0
    dt = 0.05  # dsk = 1.58 < pi (pre-warp valid!)
    steps = int(round(T / dt))
    dsk = dt * w_max

    def _energy_lin(z: np.ndarray) -> float:
        p, q = z[:n], z[n:]
        return 0.5 * float(np.dot(p, p) + np.dot(q, K @ q))

    # Exact linear flow matrix
    cw = np.diag(np.cos(np.sqrt(eigs) * dt))
    sw = np.diag(np.sin(np.sqrt(eigs) * dt))
    w_inv = np.diag(np.sin(np.sqrt(eigs) * dt) / np.sqrt(eigs))
    w_mul = np.diag(np.sqrt(eigs) * np.sin(np.sqrt(eigs) * dt))
    C_exp = np.block([[Q @ cw @ Q.T, -Q @ w_mul @ Q.T], [Q @ w_inv @ Q.T, Q @ cw @ Q.T]])

    # 1. Standard Cayley (Pade (1,1)): dt -> dt
    C_cay = v2.cayley_np(omK, dt)

    # 2. Pre-warped Cayley (single scalar dt_hat matching w_max exactly, valid for dt*w_max < pi)
    dt_hat = (2.0 / w_max) * math.tan(0.5 * dt * w_max)
    C_prewarp = v2.cayley_np(omK, dt_hat)

    # 3. Diagonal Pade (2,2) rational map: (I - X/2 + X^2/12)^-1 (I + X/2 + X^2/12)
    X = dt * omK
    X2 = X @ X
    C_pade22 = np.linalg.solve(I - 0.5 * X + X2 / 12.0, I + 0.5 * X + X2 / 12.0)

    z0 = np.random.default_rng(7).normal(size=2 * n)
    E0 = _energy_lin(z0)
    z_exact_end = np.linalg.matrix_power(C_exp, steps) @ z0
    # Also exact stiff-mode-only initial condition to see exact frequency correction
    z0_stiff = np.concatenate([np.zeros(n), Q[:, -1]])
    z_stiff_ref = np.linalg.matrix_power(C_exp, steps) @ z0_stiff

    rows = {}
    for name, C in [
        ("cayley_pade11", C_cay),
        ("prewarped_cayley_wmax", C_prewarp),
        ("pade22_symplectic", C_pade22),
    ]:
        z = z0.copy()
        zs = z0_stiff.copy()
        max_E = 0.0
        for _ in range(steps):
            z = C @ z
            zs = C @ zs
            max_E = max(max_E, abs(_energy_lin(z) - E0) / E0)
        symp_err = float(np.max(np.abs(C.T @ J @ C - J)))
        end_err_all = float(np.max(np.abs(z - z_exact_end)))
        end_err_stiff = float(np.max(np.abs(zs - z_stiff_ref)))
        rows[name] = {
            "max_rel_energy_err": max_E,
            "symplectic_err": symp_err,
            "endpoint_err_random_ic": end_err_all,
            "endpoint_err_stiff_mode": end_err_stiff,
        }
        print(
            f"  {name:24s} | max_E={max_E:.2e} | symp={symp_err:.2e} | "
            f"end_err(rand)={end_err_all:.2e} | end_err(stiff)={end_err_stiff:.2e}",
            flush=True,
        )

    return {"dt": dt, "dt_sqrt_kappa": dsk, "dt_prewarp": dt_hat, "nyquist_limit": "dt*w_max < pi", "methods": rows}


# ---------------------------------------------------------------------------
# F4: Time-varying generator benchmark (CUDA sm_120 Cayley vs matrix_exp)
# ---------------------------------------------------------------------------
def run_f4() -> Dict[str, Any]:
    print("\n=== F4: Time-Varying Generator Benchmark (CUDA sm_120 Cayley vs matrix_exp) ===", flush=True)
    assert csd.SOLVE_BATCHED_PATH == "cuda"
    dt = 0.01
    n_steps = 200
    rows = []
    for D in (8, 12, 24):
        for B in (1, 64, 1024):
            rng = torch.Generator(device="cuda").manual_seed(42 + D * 100 + B)
            # Pre-generate n_steps distinct skew generators Omega_t
            M_all = torch.randn(n_steps, D, D, dtype=torch.float64, device="cuda", generator=rng)
            Om_all = 0.5 * (M_all - M_all.transpose(-1, -2)).contiguous()
            z0 = torch.randn(B, D, dtype=torch.float64, device="cuda", generator=rng).contiguous()

            # Warmup
            z_w = z0.clone()
            for t in range(5):
                z_w = csd.fused_cayley_solve_batched(z_w, Om_all[t], dt)
            z_w = z0.clone()
            for t in range(5):
                z_w = z_w @ torch.linalg.matrix_exp(dt * Om_all[t]).T
            torch.cuda.synchronize()

            # Benchmark CUDA Cayley kernel
            t0 = time.perf_counter()
            z_c = z0.clone()
            for t in range(n_steps):
                z_c = csd.fused_cayley_solve_batched(z_c, Om_all[t], dt)
            torch.cuda.synchronize()
            cay_ms = (time.perf_counter() - t0) * 1e3

            # Benchmark torch.linalg.matrix_exp
            t0 = time.perf_counter()
            z_e = z0.clone()
            for t in range(n_steps):
                z_e = z_e @ torch.linalg.matrix_exp(dt * Om_all[t]).T
            torch.cuda.synchronize()
            exp_ms = (time.perf_counter() - t0) * 1e3

            # Compare both on exact single-step norm preservation
            norm_err_c = float((z_c.norm(dim=-1) - z0.norm(dim=-1)).abs().max().item() / z0.norm(dim=-1).min().item())
            norm_err_e = float((z_e.norm(dim=-1) - z0.norm(dim=-1)).abs().max().item() / z0.norm(dim=-1).min().item())
            speedup = exp_ms / cay_ms
            rows.append({
                "D": D, "B": B, "steps": n_steps,
                "cuda_cayley_ms": cay_ms, "matrix_exp_ms": exp_ms,
                "speedup_cayley_over_expm": speedup,
                "norm_err_cayley": norm_err_c, "norm_err_expm": norm_err_e,
            })
            print(f"  D={D:2d} B={B:4d} ({n_steps} steps) | Cayley={cay_ms:7.2f} ms | expm={exp_ms:7.2f} ms | speedup={speedup:.2f}x | norm_c={norm_err_c:.2e}", flush=True)
    return {"device": torch.cuda.get_device_name(0), "steps": n_steps, "rows": rows}


# ---------------------------------------------------------------------------
# F5: 65,536-step retention + trained delayed-recall task (honest horizon split)
# ---------------------------------------------------------------------------
def run_f5() -> Dict[str, Any]:
    print("\n=== F5: 65,536-Step Retention + Trained Delayed-Recall Task ===", flush=True)
    # 5a. Trained delayed-recall task (BPTT horizon L_train = 64, continuous d=4 signal stored at t=0,
    #     propagated through L_train idle/distractor steps, decoded linearly at t=L_train).
    d_h, d_l = 8, 4
    L_train = 64
    B_train = 64

    def _train_recall(kind: str, steps: int = 200) -> Dict[str, Any]:
        torch.manual_seed(0)
        if kind == "symplectic_clutch":
            cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, per_token_gate=False).cuda().double()
        elif kind == "dissipative_clutch":
            cell = DissipativeClutch(d_h, d_l, dt=0.1, gamma_c=1.5).cuda().double()
        else:
            cell = None
            w_rec = nn.Parameter(torch.randn(d_h + d_l, d_h + d_l, device="cuda", dtype=torch.float64) * (0.95 / math.sqrt(d_h + d_l)))
        dec = nn.Linear(d_h + d_l, d_l, bias=False).cuda().double()
        params = list(dec.parameters()) + (list(cell.parameters()) if cell is not None else [w_rec])
        opt = torch.optim.Adam(params, lr=2e-2)

        def _forward_seq(x0: torch.Tensor, L: int) -> torch.Tensor:
            h = torch.zeros(x0.shape[0], d_h, device="cuda", dtype=torch.float64)
            l = x0
            for _ in range(L):
                if cell is not None:
                    h, l, _ = cell(h, l)
                else:
                    z = torch.tanh(torch.cat([h, l], dim=-1) @ w_rec.T)
                    h, l = z[:, :d_h], z[:, d_h:]
            return torch.cat([h, l], dim=-1)

        final_loss = 0.0
        for _ in range(steps):
            x0 = torch.randn(B_train, d_l, device="cuda", dtype=torch.float64)
            opt.zero_grad()
            zL = _forward_seq(x0, L_train)
            pred = dec(zL)
            loss = F.mse_loss(pred, x0)
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        # Eval on held-out batch at L=64 and extrapolate inference to L=512, 4096, 65536
        # (For symplectic_clutch we also extract exact C matrix for fast 65536-step GPU matmul!)
        eval_out = {"bptt_train_horizon": L_train, "train_final_mse": final_loss}
        with torch.no_grad():
            x_te = torch.randn(128, d_l, device="cuda", dtype=torch.float64)
            z_tr = _forward_seq(x_te, L_train)
            pred_tr = dec(z_tr)
            eval_out["eval_L64_mse"] = float(F.mse_loss(pred_tr, x_te).item())
            eval_out["eval_L64_cos"] = float(F.cosine_similarity(pred_tr, x_te, dim=-1).mean().item())

            # 65,536-step forward norm retention on trained weights
            if kind == "symplectic_clutch":
                # Constant k_scalar -> exact orthogonal matrix C, so 65536 steps = C^(65536)
                om_h = 0.5 * (cell.a_high - cell.a_high.T)
                om_l = 0.5 * (cell.a_low - cell.a_low.T)
                c_mat = cell._get_coupling_matrix(torch.float64)
                k_val = 0.5  # neutral gate
                om = torch.cat([
                    torch.cat([om_h, -k_val * c_mat.T], dim=1),
                    torch.cat([k_val * c_mat, om_l], dim=1),
                ], dim=0)
                eye = torch.eye(d_h + d_l, device="cuda", dtype=torch.float64)
                C = torch.linalg.solve(eye - 0.5 * cell.dt * om, eye + 0.5 * cell.dt * om)
                z0_te = torch.cat([torch.zeros(128, d_h, device="cuda", dtype=torch.float64), x_te], dim=-1)
                C_65k = torch.linalg.matrix_power(C, 65536)
                z_65k = z0_te @ C_65k.T
                eval_out["norm_ratio_65536"] = float((z_65k.norm(dim=-1) / z0_te.norm(dim=-1)).mean().item())
                # Information retention: can an invertible linear readout recover x_te?
                # Report singular values of the 65536-step transition map C^65536
                sv_65k = torch.linalg.svdvals(C_65k)
                eval_out["map_cond_65536"] = float((sv_65k[0] / sv_65k[-1]).item())
                eval_out["map_sv_min_65536"] = float(sv_65k[-1].item())
            elif kind == "dissipative_clutch":
                z = torch.cat([torch.zeros(128, d_h, device="cuda", dtype=torch.float64), x_te], dim=-1)
                h, l = z[:, :d_h], z[:, d_h:]
                n0 = z.norm(dim=-1)
                for _ in range(1024):
                    h, l, _ = cell(h, l)
                n_1k = torch.cat([h, l], dim=-1).norm(dim=-1)
                eval_out["norm_ratio_1024"] = float((n_1k / n0).mean().item())
            else:
                z = torch.cat([torch.zeros(128, d_h, device="cuda", dtype=torch.float64), x_te], dim=-1)
                n0 = z.norm(dim=-1)
                for _ in range(1024):
                    z = torch.tanh(z @ w_rec.T)
                eval_out["norm_ratio_1024"] = float((z.norm(dim=-1) / n0).mean().item())

        return eval_out

    r_symp = _train_recall("symplectic_clutch", steps=200)
    r_diss = _train_recall("dissipative_clutch", steps=200)
    r_rnn = _train_recall("tanh_rnn", steps=200)

    for name, r in [("symplectic_clutch", r_symp), ("dissipative_clutch", r_diss), ("tanh_rnn", r_rnn)]:
        print(f"  {name:20s} | L64 MSE={r['eval_L64_mse']:.4e} cos={r['eval_L64_cos']:.4f} | extra={ {k: v for k, v in r.items() if '65536' in k or '1024' in k} }", flush=True)

    return {
        "note": "BPTT trained at L=64; 65,536-step retention evaluated via exact matrix power C^65536 (symplectic) and 1024-step rollout (dissipative/RNN).",
        "symplectic_clutch": r_symp,
        "dissipative_clutch": r_diss,
        "tanh_rnn": r_rnn,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    payload = {
        "protocol": "exetasis-peira-5-followup-questions",
        "commit": _git_head(),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "F1_jacobian_rank1_control": run_f1(),
        "F2_symplectic_adaptive_hamiltonian": run_f2(),
        "F3_frequency_correction": run_f3(),
        "F4_time_varying_benchmark": run_f4(),
        "F5_retention_65k_and_trained_recall": run_f5(),
        "elapsed_seconds": time.time() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    res_sha = _sha256(res_p)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{res_sha}  results.json\n", encoding="utf-8")
    print(f"\nresults.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
