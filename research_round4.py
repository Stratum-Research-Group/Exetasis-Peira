#!/usr/bin/env python3
"""
research_round4.py — Rigorous verification for Round 4 questions:
  1. Training across randomized retrieval horizons (fixed L=64 vs uniform [16,128] vs log-uniform [8,256])
  2. Time-aware and phase-aware decoding on the unfrozen adaptive clutch
  3. Learned retrieval operations compensating for accumulated rotations (+ exact inverse benchmark)
  4. Separate per-horizon diagnostic decoders (linear ridge & MLP) at L=64..65,536 (clean & distractor)
  5. Combining the exact O(D) singular-value monitor with adaptive clutch & adaptive Hamiltonian training

Writes structured JSON to runs_v3/research_round4/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round4"
HORIZONS = [64, 256, 1024, 4096, 16384, 65536]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Shared exact numpy forward for unfrozen SymplecticCayleyClutch
# ---------------------------------------------------------------------------
def _export_clutch(cell: SymplecticCayleyClutch, dec: nn.Linear | None = None) -> Dict[str, Any]:
    with torch.no_grad():
        out: Dict[str, Any] = {
            "d_h": cell.d_high,
            "d_l": cell.d_low,
            "om_h": (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy(),
            "om_l": (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy(),
            "c_mat": cell._get_coupling_matrix(torch.float64).cpu().numpy(),
            "P": cell.proj.weight.cpu().numpy(),
            "gamma": float(cell.gamma.item()),
            "tau": float(cell.tau),
            "dt_val": float(cell.dt.item()),
        }
        if dec is not None:
            out["W_dec"] = dec.weight.cpu().numpy()
    return out


def _np_adaptive_step(z: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
    d_h = p["d_h"]
    D = d_h + p["d_l"]
    hh, hl = z[:, :d_h], z[:, d_h:]
    p_hh = hh @ p["P"].T
    na = np.linalg.norm(p_hh, axis=1) + 1e-12
    nb = np.linalg.norm(hl, axis=1) + 1e-12
    cs = np.sum(p_hh * hl, axis=1) / (na * nb)
    kg = 1.0 / (1.0 + np.exp(-np.clip((cs - p["gamma"]) / p["tau"], -40.0, 40.0)))
    B = z.shape[0]
    I = np.eye(D, dtype=np.float64)[None, :, :]
    om = np.zeros((B, D, D), dtype=np.float64)
    om[:, :d_h, :d_h] = p["om_h"]
    om[:, d_h:, d_h:] = p["om_l"]
    c_b = kg[:, None, None] * p["c_mat"][None, :, :]
    om[:, :d_h, d_h:] = -np.transpose(c_b, (0, 2, 1))
    om[:, d_h:, :d_h] = c_b
    dt = p["dt_val"]
    rhs = (I + 0.5 * dt * om) @ z[:, :, None]
    return np.linalg.solve(I - 0.5 * dt * om, rhs)[:, :, 0]


def _np_mean_cayley(p: Dict[str, Any], k_eff: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    d_h = p["d_h"]
    D = d_h + p["d_l"]
    om = np.zeros((D, D), dtype=np.float64)
    om[:d_h, :d_h] = p["om_h"]
    om[d_h:, d_h:] = p["om_l"]
    c = k_eff * p["c_mat"]
    om[:d_h, d_h:] = -c.T
    om[d_h:, :d_h] = c
    I = np.eye(D, dtype=np.float64)
    dt = p["dt_val"]
    C = np.linalg.solve(I - 0.5 * dt * om, I + 0.5 * dt * om)
    return om, C


def _mse_cos(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    mse = float(np.mean((pred - target) ** 2))
    np_ = np.linalg.norm(pred, axis=1) + 1e-12
    nt = np.linalg.norm(target, axis=1) + 1e-12
    cos = float(np.mean(np.sum(pred * target, axis=1) / (np_ * nt)))
    return mse, cos


def _train_clutch(
    seed: int,
    mode: str,
    steps: int = 180,
    d_h: int = 8,
    d_l: int = 4,
    tau: float = 1.0,
    dt: float = 0.1,
    distractor_std: float = 0.0,
) -> Tuple[SymplecticCayleyClutch, nn.Linear, Dict[str, Any]]:
    torch.manual_seed(seed)
    D = d_h + d_l
    cell = SymplecticCayleyClutch(d_h, d_l, dt=dt, dt_max=0.25, tau=tau, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    rng = np.random.default_rng(1000 + seed)

    train_losses = []
    for _ in range(steps):
        if mode == "fixed_64":
            L = 64
        elif mode == "uniform_16_128":
            L = int(rng.integers(16, 129))
        elif mode == "loguniform_8_256":
            L = int(round(math.exp(rng.uniform(math.log(8), math.log(256)))))
        else:
            raise ValueError(mode)
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h = torch.zeros(32, d_h, device="cuda", dtype=torch.float64)
        l = x0
        opt.zero_grad()
        for _t in range(L):
            if distractor_std > 0.0:
                h = h + torch.randn_like(h) * distractor_std
            h, l, _ = cell(h, l)
        loss = F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0)
        loss.backward()
        opt.step()
        train_losses.append(float(loss.item()))

    p = _export_clutch(cell, dec)
    p["final_train_loss"] = float(np.mean(train_losses[-10:]))
    return cell, dec, p


def _rollout_snapshots(
    p: Dict[str, Any],
    x0: np.ndarray,
    horizons: List[int],
    distractor_std: float = 0.0,
    seed: int = 777,
) -> Dict[int, np.ndarray]:
    B = x0.shape[0]
    d_h = p["d_h"]
    z = np.concatenate([np.zeros((B, d_h), dtype=np.float64), x0], axis=1)
    hset = set(horizons)
    max_h = max(horizons)
    rng = np.random.default_rng(seed)
    snaps: Dict[int, np.ndarray] = {}
    for t in range(1, max_h + 1):
        if distractor_std > 0.0:
            z[:, :d_h] += rng.normal(scale=distractor_std, size=(B, d_h))
        z = _np_adaptive_step(z, p)
        if t in hset:
            snaps[t] = z.copy()
    return snaps


# ---------------------------------------------------------------------------
# Item 1: Training across randomized retrieval horizons
# ---------------------------------------------------------------------------
def run_item1() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== Item 1: Randomized Retrieval Horizon Training ===", flush=True)
    modes = ["fixed_64", "uniform_16_128", "loguniform_8_256"]
    results: Dict[str, Any] = {}
    saved_base_p: Dict[str, Any] = {}

    for mode in modes:
        mode_res = {}
        for seed in (0, 1):
            _, _, p = _train_clutch(seed=seed, mode=mode, steps=180)
            if mode == "fixed_64" and seed == 0:
                saved_base_p = p
            rng = np.random.default_rng(9000 + seed)
            x_te = rng.normal(size=(32, p["d_l"]))
            n0 = np.linalg.norm(np.concatenate([np.zeros((32, p["d_h"])), x_te], axis=1), axis=1)
            snaps = _rollout_snapshots(p, x_te, HORIZONS, distractor_std=0.0, seed=777 + seed)
            W_dec = p["W_dec"]
            h_metrics = {}
            for t in HORIZONS:
                z = snaps[t]
                mse, cos = _mse_cos(z @ W_dec.T, x_te)
                n_ratio = float(np.mean(np.linalg.norm(z, axis=1) / n0))
                h_metrics[str(t)] = {"mse": mse, "cos": cos, "norm_ratio": n_ratio}
            # Effective angular drift speed of trained generator
            om_eff, _ = _np_mean_cayley(p, k_eff=0.5)
            eig_im = np.sort(np.abs(np.imag(np.linalg.eigvals(om_eff))))
            mode_res[f"seed_{seed}"] = {
                "final_train_loss": p["final_train_loss"],
                "dt_learned": p["dt_val"],
                "max_eig_imag": float(eig_im[-1]),
                "mean_eig_imag": float(np.mean(eig_im)),
                "horizons": h_metrics,
            }
            print(
                f"  {mode:18s} s{seed} | train={p['final_train_loss']:.2e} dt={p['dt_val']:.4f} "
                f"| L=64: {h_metrics['64']['mse']:.2e} ({h_metrics['64']['cos']:+.3f}) "
                f"| L=256: {h_metrics['256']['mse']:.2e} ({h_metrics['256']['cos']:+.3f}) "
                f"| L=65536: {h_metrics['65536']['mse']:.2e} ({h_metrics['65536']['cos']:+.3f})",
                flush=True,
            )
        results[mode] = mode_res
    return results, saved_base_p


# ---------------------------------------------------------------------------
# Item 2: Time-aware and phase-aware decoding
# ---------------------------------------------------------------------------
def run_item2(base_p: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Item 2: Time-Aware & Phase-Aware Decoding ===", flush=True)
    d_h, d_l = base_p["d_h"], base_p["d_l"]
    D = d_h + d_l

    # Collect train & test trajectories from the SAME unfrozen adaptive clutch
    rng_tr = np.random.default_rng(2026)
    rng_te = np.random.default_rng(9000)
    x_tr = rng_tr.normal(size=(128, d_l))
    x_te = rng_te.normal(size=(64, d_l))

    train_t = [16, 32, 48, 64, 96, 128]
    all_t = sorted(set(train_t + HORIZONS))
    snaps_tr = _rollout_snapshots(base_p, x_tr, all_t, seed=301)
    snaps_te = _rollout_snapshots(base_p, x_te, all_t, seed=302)

    # 2a. Time-aware decoder (Fourier time features concatenated with state -> MLP)
    om_mean, C_mean = _np_mean_cayley(base_p, k_eff=0.5)
    eigvals = np.linalg.eigvals(C_mean)
    # Exact eigen-angles (positive half) for phase features
    angles = np.sort(np.unique(np.round(np.abs(np.angle(eigvals)), 10)))
    angles = angles[angles > 1e-8]
    if len(angles) == 0:
        angles = np.array([base_p["dt_val"]])

    def time_feats(t_val: int) -> np.ndarray:
        t = float(t_val)
        return np.concatenate([np.cos(angles * t), np.sin(angles * t)])

    # Build training tensors for time-aware MLP decoder
    tf_dim = 2 * len(angles)
    X_list, T_list, Y_list = [], [], []
    for t in train_t:
        X_list.append(snaps_tr[t])
        T_list.append(np.tile(time_feats(t), (x_tr.shape[0], 1)))
        Y_list.append(x_tr)
    Xt = torch.tensor(np.concatenate(X_list, axis=0), dtype=torch.float64, device="cuda")
    Tt = torch.tensor(np.concatenate(T_list, axis=0), dtype=torch.float64, device="cuda")
    Yt = torch.tensor(np.concatenate(Y_list, axis=0), dtype=torch.float64, device="cuda")

    torch.manual_seed(42)
    t_dec = nn.Sequential(
        nn.Linear(D + tf_dim, 64),
        nn.SiLU(),
        nn.Linear(64, d_l),
    ).cuda().double()
    opt = torch.optim.Adam(t_dec.parameters(), lr=1e-2)
    for _ in range(400):
        opt.zero_grad()
        pred = t_dec(torch.cat([Xt, Tt], dim=-1))
        loss = F.mse_loss(pred, Yt)
        loss.backward()
        opt.step()

    # 2b. Phase-aware decoder: counter-rotate z_t by C_mean^{-t} (using exact eigendecomposition of C_mean)
    # Since C_mean is orthogonal, C_mean^{-t} = (C_mean^T)^t computed cleanly via real Schur/power
    def counter_rotate_mean(z: np.ndarray, t_val: int) -> np.ndarray:
        C_inv_t = np.linalg.matrix_power(C_mean.T, t_val)
        return z @ C_inv_t.T

    # Fit single linear readout W_phase on t=64 after counter-rotation (which just extracts the low slice!)
    z64_rot_tr = counter_rotate_mean(snaps_tr[64], 64)
    W_phase, _, _, _ = np.linalg.lstsq(z64_rot_tr, x_tr, rcond=None)
    # Also test pure analytical slice z_rot[:, d_h:] (zero learned params!)
    # 2c. Time-aware linear readout: z_t projected using phase-matched basis trained on t in train_t
    out_time, out_phase_learned, out_phase_slice, out_fixed = {}, {}, {}, {}
    W_fixed = base_p["W_dec"]
    for t in HORIZONS:
        z_t = snaps_te[t]
        m_f, c_f = _mse_cos(z_t @ W_fixed.T, x_te)
        out_fixed[str(t)] = {"mse": m_f, "cos": c_f}

        tf = torch.tensor(np.tile(time_feats(t), (x_te.shape[0], 1)), dtype=torch.float64, device="cuda")
        with torch.no_grad():
            pt = t_dec(torch.cat([torch.tensor(z_t, dtype=torch.float64, device="cuda"), tf], dim=-1)).cpu().numpy()
        m_t, c_t = _mse_cos(pt, x_te)
        out_time[str(t)] = {"mse": m_t, "cos": c_t}

        zr = counter_rotate_mean(z_t, t)
        m_pl, c_pl = _mse_cos(zr @ W_phase, x_te)
        m_ps, c_ps = _mse_cos(zr[:, d_h:], x_te)
        out_phase_learned[str(t)] = {"mse": m_pl, "cos": c_pl}
        out_phase_slice[str(t)] = {"mse": m_ps, "cos": c_ps}

        print(
            f"  L={t:5d} | fixed={m_f:.2e} ({c_f:+.3f}) | time_mlp={m_t:.2e} ({c_t:+.3f}) "
            f"| phase_mean_C={m_pl:.2e} ({c_pl:+.3f}) | phase_slice={m_ps:.2e} ({c_ps:+.3f})",
            flush=True,
        )

    return {
        "train_horizons": train_t,
        "eigen_angles_rad": [float(a) for a in angles],
        "fixed_decoder": out_fixed,
        "time_aware_fourier_mlp": out_time,
        "phase_aware_mean_cayley_linear": out_phase_learned,
        "phase_aware_mean_cayley_slice": out_phase_slice,
    }


# ---------------------------------------------------------------------------
# Item 3: Learned retrieval operations compensating for accumulated rotations
# ---------------------------------------------------------------------------
def run_item3(base_p: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Item 3: Learned Retrieval Operations & Exact Inverse Benchmark ===", flush=True)
    d_h, d_l = base_p["d_h"], base_p["d_l"]
    D = d_h + d_l

    rng_tr = np.random.default_rng(3026)
    rng_te = np.random.default_rng(9000)
    x_tr = rng_tr.normal(size=(96, d_l))
    x_te = rng_te.normal(size=(64, d_l))

    train_t = [16, 32, 64, 96, 128]
    all_t = sorted(set(train_t + HORIZONS))
    snaps_tr = _rollout_snapshots(base_p, x_tr, all_t, seed=401)
    snaps_te = _rollout_snapshots(base_p, x_te, all_t, seed=402)

    # 3a. Learned skew-symmetric compensation generator: z_ret = exp(-t * Omega_ret) z_t
    # Initialized near mean Omega to test whether gradient descent locks onto the exact rotation rate
    om_mean, C_mean = _np_mean_cayley(base_p, k_eff=0.5)
    om_init = om_mean + np.random.default_rng(7).normal(scale=0.05, size=(D, D))
    om_init = 0.5 * (om_init - om_init.T)

    torch.manual_seed(0)
    A_ret = nn.Parameter(torch.tensor(om_init * base_p["dt_val"], dtype=torch.float64, device="cuda"))
    # Pure orthogonal readout slice + learned small residual linear head
    W_ret = nn.Linear(D, d_l, bias=False).cuda().double()
    with torch.no_grad():
        W_ret.weight.zero_()
        W_ret.weight[:, d_h:] = torch.eye(d_l, dtype=torch.float64, device="cuda")

    opt = torch.optim.Adam([A_ret, *W_ret.parameters()], lr=1e-2)
    Zt_tr = {t: torch.tensor(snaps_tr[t], dtype=torch.float64, device="cuda") for t in train_t}
    x_tr_t = torch.tensor(x_tr, dtype=torch.float64, device="cuda")

    for _ in range(300):
        opt.zero_grad()
        S = 0.5 * (A_ret - A_ret.T)
        loss = 0.0
        for t in train_t:
            R_inv = torch.linalg.matrix_exp(-float(t) * S)
            z_comp = Zt_tr[t] @ R_inv.T
            loss = loss + F.mse_loss(W_ret(z_comp), x_tr_t)
        loss = loss / len(train_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        S_learned = (0.5 * (A_ret - A_ret.T)).cpu().numpy()
        om_err = float(np.linalg.norm(S_learned - om_mean * base_p["dt_val"]) / np.linalg.norm(om_mean * base_p["dt_val"]))

    # 3b. Evaluate learned exp(-t*S_learned) compensator vs exact inverse step-reversal on test
    # For exact inverse benchmark: reverse the actual nonlinear adaptive step using the exact
    # midpoint implicit relation! Because z_n = C(z_{n-1}) z_{n-1} depends on z_{n-1},
    # we solve z_{n-1} = C(z_{n-1})^{-1} z_n with 12 fixed-point iterations (Wait: test if it converges!)
    def _np_exact_inverse_check(x0: np.ndarray, horizon: int) -> Dict[str, float]:
        z0 = np.concatenate([np.zeros((x0.shape[0], d_h), dtype=np.float64), x0], axis=1)
        z = z0.copy()
        for _ in range(horizon):
            z = _np_adaptive_step(z, base_p)
        # Reconstruct backwards by solving C(z_prev) z_prev = z_curr via fixed-point
        zr = z.copy()
        for _ in range(horizon):
            z_prev = zr.copy()
            for _it in range(8):
                # Compute C(z_prev)^{-1} z_curr
                hh, hl = z_prev[:, :d_h], z_prev[:, d_h:]
                p_hh = hh @ base_p["P"].T
                na = np.linalg.norm(p_hh, axis=1) + 1e-12
                nb = np.linalg.norm(hl, axis=1) + 1e-12
                cs = np.sum(p_hh * hl, axis=1) / (na * nb)
                kg = 1.0 / (1.0 + np.exp(-np.clip((cs - base_p["gamma"]) / base_p["tau"], -40.0, 40.0)))
                B = zr.shape[0]
                I = np.eye(D, dtype=np.float64)[None, :, :]
                om = np.zeros((B, D, D), dtype=np.float64)
                om[:, :d_h, :d_h] = base_p["om_h"]
                om[:, d_h:, d_h:] = base_p["om_l"]
                c_b = kg[:, None, None] * base_p["c_mat"][None, :, :]
                om[:, :d_h, d_h:] = -np.transpose(c_b, (0, 2, 1))
                om[:, d_h:, :d_h] = c_b
                dt = base_p["dt_val"]
                rhs = (I - 0.5 * dt * om) @ zr[:, :, None]
                z_prev = np.linalg.solve(I + 0.5 * dt * om, rhs)[:, :, 0]
            zr = z_prev
        mse, cos = _mse_cos(zr[:, d_h:], x0)
        return {"mse": mse, "cos": cos, "max_state_err": float(np.max(np.abs(zr - z0)))}

    learned_res = {}
    with torch.no_grad():
        S_t = torch.tensor(S_learned, dtype=torch.float64, device="cuda")
        for t in HORIZONS:
            R_inv = torch.linalg.matrix_exp(-float(t) * S_t)
            z_t = torch.tensor(snaps_te[t], dtype=torch.float64, device="cuda")
            pred = W_ret(z_t @ R_inv.T).cpu().numpy()
            mse, cos = _mse_cos(pred, x_te)
            learned_res[str(t)] = {"mse": mse, "cos": cos}
            print(f"  Learned compensator L={t:5d} | MSE={mse:.2e} cos={cos:+.4f}", flush=True)

    # Exact fixed-point inverse tested at L=64, 256, 1024 (cheap and clear)
    inv_res = {}
    for t in (64, 256, 1024):
        inv_res[str(t)] = _np_exact_inverse_check(x_te[:16], t)
        print(
            f"  Exact fixed-point inverse L={t:4d} | MSE={inv_res[str(t)]['mse']:.2e} "
            f"cos={inv_res[str(t)]['cos']:+.6f} max_err={inv_res[str(t)]['max_state_err']:.2e}",
            flush=True,
        )

    return {
        "train_horizons": train_t,
        "relative_omega_err_vs_mean": om_err,
        "learned_exp_compensator": learned_res,
        "exact_fixed_point_inverse": inv_res,
    }


# ---------------------------------------------------------------------------
# Item 4: Separate diagnostic decoders at each horizon (information survival!)
# ---------------------------------------------------------------------------
def run_item4(base_p: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Item 4: Separate Per-Horizon Diagnostic Decoders ===", flush=True)
    d_l = base_p["d_l"]
    D = base_p["d_h"] + d_l

    def _eval_condition(distractor_std: float, label: str) -> Dict[str, Any]:
        rng_tr = np.random.default_rng(4026)
        rng_te = np.random.default_rng(5026)
        x_tr = rng_tr.normal(size=(256, d_l))
        x_te = rng_te.normal(size=(128, d_l))
        snaps_tr = _rollout_snapshots(base_p, x_tr, HORIZONS, distractor_std=distractor_std, seed=601)
        snaps_te = _rollout_snapshots(base_p, x_te, HORIZONS, distractor_std=distractor_std, seed=602)

        res = {}
        for t in HORIZONS:
            Ztr, Zte = snaps_tr[t], snaps_te[t]
            # 1. Linear ridge decoder (closed-form, zero overfitting risk)
            reg = 1e-6 * np.eye(D)
            W_lin = np.linalg.solve(Ztr.T @ Ztr + reg, Ztr.T @ x_tr)
            lin_mse, lin_cos = _mse_cos(Zte @ W_lin, x_te)

            # 2. Compact 2-layer MLP diagnostic decoder (checks nonlinearly accessible info)
            torch.manual_seed(11)
            mlp = nn.Sequential(nn.Linear(D, 64), nn.SiLU(), nn.Linear(64, d_l)).cuda().double()
            opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
            Ztr_t = torch.tensor(Ztr, dtype=torch.float64, device="cuda")
            Xtr_t = torch.tensor(x_tr, dtype=torch.float64, device="cuda")
            Zte_t = torch.tensor(Zte, dtype=torch.float64, device="cuda")
            for _ in range(250):
                opt.zero_grad()
                F.mse_loss(mlp(Ztr_t), Xtr_t).backward()
                opt.step()
            with torch.no_grad():
                mlp_pred = mlp(Zte_t).cpu().numpy()
            mlp_mse, mlp_cos = _mse_cos(mlp_pred, x_te)

            # 3. Effective singular-value rank of Zte
            sv = np.linalg.svd(Zte, compute_uv=False)
            eff_rank = float(np.sum(sv) ** 2 / np.sum(sv ** 2))
            res[str(t)] = {
                "linear_ridge_mse": lin_mse,
                "linear_ridge_cos": lin_cos,
                "mlp_mse": mlp_mse,
                "mlp_cos": mlp_cos,
                "state_effective_rank": eff_rank,
            }
            print(
                f"  {label:16s} L={t:5d} | ridge MSE={lin_mse:.2e} cos={lin_cos:+.4f} "
                f"| MLP MSE={mlp_mse:.2e} cos={mlp_cos:+.4f} | eff_rank={eff_rank:.2f}",
                flush=True,
            )
        return res

    return {
        "clean": _eval_condition(0.0, "clean"),
        "distractor_0p05": _eval_condition(0.05, "distractor=0.05"),
    }


# ---------------------------------------------------------------------------
# Item 5: Exact O(D) singular-value monitor combined with adaptive clutch & Hamiltonian
# ---------------------------------------------------------------------------
def _exact_sv_torch(w: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable batched O(D) exact singular values of I + w v^T."""
    alpha = (w * v).sum(dim=-1)
    beta = w.norm(dim=-1) * v.norm(dim=-1)
    tr2 = 2.0 + 2.0 * alpha + beta * beta
    det_abs = (1.0 + alpha).abs()
    s_plus = torch.sqrt(torch.clamp(tr2 + 2.0 * det_abs, min=1e-30))
    s_minus = torch.sqrt(torch.clamp(tr2 - 2.0 * det_abs, min=0.0))
    return 0.5 * (s_plus + s_minus), 0.5 * (s_plus - s_minus)


def _clutch_exact_sv(cell: SymplecticCayleyClutch, h_h: torch.Tensor, h_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact batched O(D) singular values (sigma_max, sigma_min) of DPhi for SymplecticCayleyClutch."""
    B = h_h.shape[0]
    d_h, d_l = cell.d_high, cell.d_low
    D = d_h + d_l
    dtype = h_h.dtype
    device = h_h.device
    P = cell.proj.weight
    p_hh = h_h @ P.T
    na = p_hh.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    nb = h_l.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    cs = (p_hh * h_l).sum(dim=-1, keepdim=True) / (na * nb)
    kg = torch.sigmoid((cs - cell.gamma) / cell.tau)
    om_h = 0.5 * (cell.a_high - cell.a_high.T)
    om_l = 0.5 * (cell.a_low - cell.a_low.T)
    c_mat = cell._get_coupling_matrix(dtype)
    dt = cell.dt

    om = torch.zeros(B, D, D, dtype=dtype, device=device)
    om[:, :d_h, :d_h] = om_h
    om[:, d_h:, d_h:] = om_l
    c_b = kg.unsqueeze(-1) * c_mat.unsqueeze(0)
    om[:, :d_h, d_h:] = -c_b.transpose(-1, -2)
    om[:, d_h:, :d_h] = c_b

    om_prime = torch.zeros(D, D, dtype=dtype, device=device)
    om_prime[:d_h, d_h:] = -c_mat.T
    om_prime[d_h:, :d_h] = c_mat

    I = torch.eye(D, dtype=dtype, device=device).unsqueeze(0)
    lhs = I - 0.5 * dt * om
    rhs_m = I + 0.5 * dt * om
    z = torch.cat([h_h, h_l], dim=-1)
    z_out = torch.linalg.solve(lhs, torch.bmm(rhs_m, z.unsqueeze(-1))).squeeze(-1)
    u = 0.5 * dt * torch.linalg.solve(lhs, (z + z_out) @ om_prime.T).unsqueeze(-1)
    # w = C^T u  (using C = lhs^{-1} rhs_m -> C^T = rhs_m^T lhs^{-T})
    tmp = torch.linalg.solve(lhs.transpose(-1, -2), u)
    w = torch.bmm(rhs_m.transpose(-1, -2), tmp).squeeze(-1)

    dsig = (kg * (1.0 - kg)) / cell.tau
    g_a = (h_l / (na * nb)) - (cs / (na * na)) * p_hh
    g_b = (p_hh / (na * nb)) - (cs / (nb * nb)) * h_l
    v = dsig * torch.cat([g_a @ P, g_b], dim=-1)
    return _exact_sv_torch(w, v)


def run_item5() -> Dict[str, Any]:
    print("\n=== Item 5: Exact O(D) SV Monitor + Adaptive Clutch & Adaptive Hamiltonian ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l

    # 5a. Differentiable O(D) SV monitor regulating SymplecticCayleyClutch (tau=0.25, sharp gate!)
    clutch_out = {}
    for label, lam_sv in (("unmonitored", 0.0), ("sv_regularized_0p5", 0.5), ("sv_regularized_5p0", 5.0)):
        torch.manual_seed(42)
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)

        t0 = time.perf_counter()
        peak_sv_spread = 0.0
        for _ in range(120):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h = torch.zeros(32, d_h, device="cuda", dtype=torch.float64)
            l = x0
            opt.zero_grad()
            sv_pen = torch.tensor(0.0, device="cuda", dtype=torch.float64)
            for _t in range(32):
                if lam_sv > 0.0:
                    sp, sm = _clutch_exact_sv(cell, h, l)
                    sv_pen = sv_pen + ((sp - sm) ** 2).mean()
                h, l, _ = cell(h, l)
            loss = F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0)
            if lam_sv > 0.0:
                loss = loss + lam_sv * (sv_pen / 32.0)
            loss.backward()
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        # Measure full J_32 cond and mean per-step exact SV spread on held-out
        x_te = torch.randn(16, d_l, device="cuda", dtype=torch.float64, generator=torch.Generator(device="cuda").manual_seed(555))
        h, l = torch.zeros(16, d_h, device="cuda", dtype=torch.float64), x_te
        spreads = []
        with torch.no_grad():
            for _t in range(32):
                sp, sm = _clutch_exact_sv(cell, h, l)
                spreads.append(float((sp - sm).max().item()))
                h, l, _ = cell(h, l)
            pred = dec(torch.cat([h, l], dim=-1))
            ev_mse = float(F.mse_loss(pred, x_te).item())
            ev_cos = float(F.cosine_similarity(pred, x_te, dim=-1).mean().item())
        peak_sv_spread = float(np.max(spreads))

        # Full J_32 condition number on sample 0
        z0 = torch.cat([torch.zeros(d_h, device="cuda", dtype=torch.float64), x_te[0]], dim=0).requires_grad_(True)
        def roll32(zv: torch.Tensor) -> torch.Tensor:
            hc, lc = zv[:d_h].unsqueeze(0), zv[d_h:].unsqueeze(0)
            for _t in range(32):
                hc, lc, _ = cell(hc, lc)
            return torch.cat([hc[0], lc[0]], dim=0)
        J32 = torch.autograd.functional.jacobian(roll32, z0).detach().cpu().numpy()
        sv32 = np.linalg.svd(J32, compute_uv=False)
        j32_cond = float(sv32[0] / max(sv32[-1], 1e-30))

        clutch_out[label] = {
            "lambda_sv": lam_sv,
            "train_time_ms": elapsed_ms,
            "eval_L32_mse": ev_mse,
            "eval_L32_cos": ev_cos,
            "peak_step_sv_spread": peak_sv_spread,
            "mean_step_sv_spread": float(np.mean(spreads)),
            "jacobian_32_cond": j32_cond,
        }
        print(
            f"  Clutch {label:20s} | MSE={ev_mse:.2e} cos={ev_cos:.4f} "
            f"| peak(sp-sm)={peak_sv_spread:.4f} | cond(J32)={j32_cond:.3f} | {elapsed_ms:.0f} ms",
            flush=True,
        )

    # 5b. Separable Verlet adaptive Hamiltonian + exact rank-1 gate Hessian monitor
    # In the separable Verlet kick, the gating force is g_gate(q) = k'(q) * qCq + k(q) * Cq.
    # Its non-symmetric perturbation over the symmetric baseline is a rank-1 outer product
    # proportional to (Cq) @ (dk/dq)^T — monitored in O(D) via _exact_sv_torch!
    n = 6
    Dh = 2 * n
    J_np = v2.symplectic_matrix(n)
    K_base = torch.tensor(v2.build_K_stiff_gap(n, 20.0, 1e-3), dtype=torch.float64)

    ham_out = {}
    for label, lam_sv in (("verlet_unmonitored", 0.0), ("verlet_sv_monitored_1p0", 1.0)):
        torch.manual_seed(42)
        dt = 0.05
        w_gate = nn.Parameter(torch.randn(n, dtype=torch.float64) * 0.4)
        gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        c_raw = nn.Parameter(torch.randn(n, n, dtype=torch.float64) * 0.15)
        dec = nn.Linear(Dh, n, bias=False).double()
        opt = torch.optim.Adam([w_gate, gamma, c_raw, *dec.parameters()], lr=2e-2)

        def step_and_monitor(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            C_sym = 0.5 * (c_raw + c_raw.T)

            def V_and_sv(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                nq = q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                wn = (q @ w_gate.unsqueeze(-1)) / nq
                kg = torch.sigmoid((wn - gamma) / 0.5)
                Cq = q @ C_sym
                qCq = 0.5 * (Cq * q).sum(dim=-1, keepdim=True)
                qKq = 0.5 * ((q @ K_base) * q).sum(dim=-1, keepdim=True)
                # Rank-1 gate sensitivity vectors for the Verlet kick perturbation I - (dt/2) w v^T
                dsig = (kg * (1.0 - kg)) / 0.5
                dk_dq = dsig * (w_gate.unsqueeze(0) / nq - (wn / (nq * nq)) * q)
                w_vec = -dt * Cq
                sp, sm = _exact_sv_torch(w_vec, dk_dq)
                return (qKq + kg * qCq).sum(), ((sp - sm) ** 2).mean()

            p, q = z[:, :n], z[:, n:]
            v1, pen1 = V_and_sv(q)
            g1 = torch.autograd.grad(v1, q, create_graph=True)[0]
            p1 = p - 0.5 * dt * g1
            q2 = q + dt * p1
            v2_, pen2 = V_and_sv(q2)
            g2 = torch.autograd.grad(v2_, q2, create_graph=True)[0]
            p2 = p1 - 0.5 * dt * g2
            return torch.cat([p2, q2], dim=-1), 0.5 * (pen1 + pen2)

        t0 = time.perf_counter()
        for _ in range(80):
            x0 = torch.randn(16, n, dtype=torch.float64)
            z = torch.cat([torch.zeros(16, n, dtype=torch.float64), x0], dim=-1).requires_grad_(True)
            opt.zero_grad()
            pen_acc = torch.tensor(0.0, dtype=torch.float64)
            for _t in range(32):
                z, pen = step_and_monitor(z)
                pen_acc = pen_acc + pen
            loss = F.mse_loss(dec(z), x0)
            if lam_sv > 0.0:
                loss = loss + lam_sv * (pen_acc / 32.0)
            loss.backward()
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        # Check symplecticity, eval MSE, and cond(J16)
        z_s = torch.randn(1, Dh, dtype=torch.float64, generator=torch.Generator().manual_seed(99), requires_grad=True)
        Jac1 = torch.autograd.functional.jacobian(lambda zv: step_and_monitor(zv.unsqueeze(0))[0][0], z_s[0]).detach().numpy()
        symp_err = float(np.max(np.abs(Jac1.T @ J_np @ Jac1 - J_np)))

        x_te = torch.randn(32, n, dtype=torch.float64, generator=torch.Generator().manual_seed(555))
        zt = torch.cat([torch.zeros(32, n, dtype=torch.float64), x_te], dim=-1).requires_grad_(True)
        pens = []
        for _t in range(32):
            zt, pen = step_and_monitor(zt)
            pens.append(float(pen.detach().item()))
        pred_te = dec(zt)
        ev_mse = float(F.mse_loss(pred_te, x_te).item())
        ev_cos = float(F.cosine_similarity(pred_te, x_te, dim=-1).mean().item())

        z_j = torch.cat([torch.zeros(n, dtype=torch.float64), x_te[0]], dim=0).requires_grad_(True)
        def roll16(zv: torch.Tensor) -> torch.Tensor:
            zc = zv.unsqueeze(0)
            for _t in range(16):
                zc, _ = step_and_monitor(zc)
            return zc[0]
        J16 = torch.autograd.functional.jacobian(roll16, z_j).detach().numpy()
        sv16 = np.linalg.svd(J16, compute_uv=False)
        j16_cond = float(sv16[0] / max(sv16[-1], 1e-30))

        ham_out[label] = {
            "lambda_sv": lam_sv,
            "train_time_ms": elapsed_ms,
            "eval_L32_mse": ev_mse,
            "eval_L32_cos": ev_cos,
            "symp_err_end": symp_err,
            "mean_gate_sv_pen": float(np.mean(pens)),
            "jacobian_16_cond": j16_cond,
        }
        print(
            f"  Ham    {label:24s} | MSE={ev_mse:.2e} cos={ev_cos:.4f} "
            f"| symp={symp_err:.2e} | pen={np.mean(pens):.2e} | cond(J16)={j16_cond:.3f} | {elapsed_ms:.0f} ms",
            flush=True,
        )

    return {"adaptive_clutch_exact_sv": clutch_out, "adaptive_hamiltonian_verlet_sv": ham_out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    item1, base_p = run_item1()
    item2 = run_item2(base_p)
    item3 = run_item3(base_p)
    item4 = run_item4(base_p)
    item5 = run_item5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round4_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "horizons": HORIZONS,
        "item1_randomized_horizon_training": item1,
        "item2_time_and_phase_aware_decoding": item2,
        "item3_learned_retrieval_compensation": item3,
        "item4_per_horizon_diagnostic_decoders": item4,
        "item5_exact_sv_monitor_integration": item5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
