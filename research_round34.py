#!/usr/bin/env python3
"""
research_round34.py — ONLY the genuinely new items from Round 33 recommendations:
  - Q1: Algebraic exactness verification proving C_t + M_t Q M_t^T (right-mult forward)
        equals exact reverse-time propagation P_rev to machine precision!
  - Q3: Accumulated projector velocity estimator A_t = beta*A_{t-1} + (1-beta)*(P_t - P_{t-1})
        across 5 regimes (incl. periodic & reversing rotation!), 40 deterministic seeds.
  - Q4: Causal blended controller z_hat = lambda_t * z_geo + (1 - lambda_t) * z_per_out
        vs hedge_per_out and auto_geo_int across 30 seeds with paired 95% bootstrap CIs.

Writes structured JSON to runs_v3/research_round34/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round34"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Exact algebraic proof check: forward right_accum == reverse propagation
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Exact Equivalence Check: Forward right_accum vs Reverse Propagation ===", flush=True)
    rng = np.random.default_rng(3401)
    D, T = 12, 64
    J_inv = [np.eye(D) + 0.05 * rng.normal(size=(D, D)) for _ in range(T)]
    Q = 1e-6 * np.eye(D)
    P_term = 2e-6 * np.eye(D)

    # Exact reverse propagation: e_0 = J_1^{-1} ... J_T^{-1} e_T
    P_rev = P_term.copy()
    for t in range(T - 1, -1, -1):
        Ji = J_inv[t]
        P_rev = Ji @ P_rev @ Ji.T + Q

    # Exact causal forward right-multiplication: C_{t+1} = C_t + M_t Q M_t^T, M_{t+1} = M_t J_t^{-1}
    M = np.eye(D)
    C = np.zeros((D, D))
    for t in range(T):
        C = C + M @ Q @ M.T
        M = M @ J_inv[t]
    P_fwd = C + M @ P_term @ M.T

    max_abs = float(np.max(np.abs(P_fwd - P_rev)))
    rel_err = float(np.linalg.norm(P_fwd - P_rev) / max(np.linalg.norm(P_rev), 1e-30))
    print(f"  T={T}, D={D} | max_abs_diff={max_abs:.3e} | rel_err={rel_err:.3e}", flush=True)
    return {"D": D, "T": T, "max_abs_diff": max_abs, "rel_err": rel_err, "exact_match": rel_err < 1e-12}


# ---------------------------------------------------------------------------
# Q3: Accumulated projector velocity A_t = beta*A_{t-1} + (1-beta)*(P_t - P_{t-1})
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Projector Velocity A_t Across 5 Regimes (40 Deterministic Seeds) ===", flush=True)
    dv = 8
    regimes = [
        (0, "noisy_stationary", "static", 0.0, 1.5),
        (1, "gradual_2deg", "gradual", 2.0, 0.3),
        (2, "abrupt_90deg", "abrupt", 90.0, 0.1),
        (3, "periodic_rot", "periodic", 20.0, 0.3),
        (4, "reversing_rot", "reversing", 2.5, 0.3),
    ]
    out = {}
    for rid, rname, mode, ang_deg, noise in regimes:
        th = math.radians(ang_deg)
        ovs = {k: [] for k in ("g_0p85", "g_0p95", "adapt_smooth", "adapt_eigengap", "adapt_proj_vel")}
        for seed in range(40):
            g = torch.Generator(device="cuda").manual_seed(34300 + rid * 1000 + seed)
            Q, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
            Q0 = Q[:, :4]; Qo = Q[:, 4:]
            def _rot(a_rad):
                Qt = Q0.clone()
                Qt[:, 0] = math.cos(a_rad) * Q0[:, 0] + math.sin(a_rad) * Qo[:, 0]
                Qt, _ = torch.linalg.qr(Qt)
                return Qt
            seq_E, seq_Qt = [], []
            for t in range(60):
                if mode == "static": Qt = Q0
                elif mode == "gradual": Qt = _rot(math.radians(ang_deg * t))
                elif mode == "abrupt": Qt = Q0 if t < 30 else _rot(th)
                elif mode == "periodic": Qt = _rot(th * math.sin(2.0 * math.pi * t / 30.0))
                else: Qt = _rot(math.radians(ang_deg * (t if t < 30 else 60 - t)))
                seq_E.append((torch.randn(32, dv, device="cuda", generator=g) @ Qt @ Qt.T) + noise * torch.randn(32, dv, device="cuda", generator=g))
                seq_Qt.append(Qt)
            Q_tgt = seq_Qt[-1]

            for key in ovs:
                C = torch.zeros(dv, dv, device="cuda"); Cf = torch.zeros(dv, dv, device="cuda")
                A = torch.zeros(dv, dv, device="cuda"); P_prev = Q0 @ Q0.T
                for t in range(60):
                    Cb = (seq_E[t].T @ seq_E[t]) / 32.0
                    if key == "g_0p85": gam = 0.85
                    elif key == "g_0p95": gam = 0.95
                    else:
                        Cf = 0.60 * Cf + 0.40 * Cb
                        if t < 5: gam = 0.50
                        else:
                            _, ef = torch.linalg.eigh(Cf); evs, es = torch.linalg.eigh(C)
                            Qf, Qs = ef[:, -4:], es[:, -4:]
                            d_sm = 1.0 - float((Qf.T @ Qs).square().sum().item() / 4.0)
                            nu_s = float(evs[:4].mean().item() / max(evs[4:].mean().item(), 1e-6))
                            gap = float((evs[4] - evs[3]).item() / max((evs[4] + evs[3]).item(), 1e-6))
                            if key == "adapt_smooth":
                                gam = max(0.25, min(0.96, 0.90 + 0.10 * nu_s - 2.2 * max(0.0, d_sm - 0.15)))
                            elif key == "adapt_eigengap":
                                gam = max(0.25, min(0.97, 0.95 + 0.08 * nu_s - 2.8 * gap * max(0.0, d_sm - 0.12)))
                            else:
                                # Projector velocity A_t: signed matrix diff cancels noise, preserves coherent rotation!
                                P_now = Qf @ Qf.T
                                A = 0.75 * A + 0.25 * (P_now - P_prev)
                                P_prev = P_now
                                vel = float(torch.linalg.norm(A, ord="fro").item())
                                gam = max(0.25, min(0.97, 0.95 + 0.06 * nu_s - 2.4 * max(0.0, vel - 0.10)))
                    C = gam * C + (1.0 - gam) * Cb
                _, ev = torch.linalg.eigh(C)
                ovs[key].append(float((ev[:, -4:].T @ Q_tgt).square().sum().item() / 4.0))
        out[rname] = {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in ovs.items()}
        m = {k: out[rname][k]["mean"] for k in ovs}
        print(f"  {rname:18s} | 0.85:{m['g_0p85']:.4f} 0.95:{m['g_0p95']:.4f} | sm:{m['adapt_smooth']:.4f} eg:{m['adapt_eigengap']:.4f} | VEL:{m['adapt_proj_vel']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Causal blended controller z_hat = lambda_t * z_geo + (1 - lambda_t) * z_po
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Causal Blended Controller lambda_t*z_geo + (1-lambda_t)*z_po (30 Seeds) ===", flush=True)
    dk, dv, B, T, Tw, Tshift = 16, 8, 32, 2048, 512, 1280
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)
    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    res = {k: {"chg": [], "sta": []} for k in ("hedge_per_out", "auto_geo_int", "blended_geo_po")}
    lam_finals = []
    for seed in range(34400, 34430):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        sq = _feat(q); q_tgt = q @ W1 + 2.0 * (q @ W2).square(); q_tgt = q_tgt - 2.0 * (q_tgt @ P0)

        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda")
            lw_ag = torch.zeros(B, 2, 4, device="cuda")
            lw_blend = torch.zeros(B, 2, device="cuda")  # causal Hedge over [z_geo, z_po]
            C_s = torch.zeros(dv, dv, device="cuda")
            Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
            Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T

            for t in range(1, T + 1):
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= Tshift else (base - 2.0 * (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.10).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                qp = torch.stack(preds, dim=2)  # (B, dv, 4)
                ds = qp - vt.unsqueeze(-1)

                # Meta-predictions BEFORE updating weights (strictly causal!)
                p_po = (torch.softmax(lw_po, -1) * qp).sum(-1)
                p_geo = (torch.softmax(lw_ag[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa0).transpose(1, 2) + torch.softmax(lw_ag[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa1).transpose(1, 2)).sum(-1)
                l_geo = _huber(p_geo - vt, 0.5).mean(dim=-1)
                l_po = _huber(p_po - vt, 0.5).mean(dim=-1)
                lw_blend[:, 0] = 0.95 * lw_blend[:, 0] - 4.0 * l_geo
                lw_blend[:, 1] = 0.95 * lw_blend[:, 1] - 4.0 * l_po
                lw_blend -= lw_blend.max(-1, keepdim=True).values

                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                if t > Tw:
                    er = ds[:, :, 1]; en = er.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    eh = er * torch.clamp(1.5 / en, max=1.0)
                    C_s = 0.88 * C_s + 0.12 * ((eh.T @ eh) / B)
                    if t % 16 == 0:
                        _, ev = torch.linalg.eigh(C_s); Qa0 = ev[:, -4:]; Qa1 = ev[:, :4]
                        Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
                for si, Qs in ((0, Qa0), (1, Qa1)):
                    lw_ag[:, si] = 0.96 * lw_ag[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
                lw_ag -= lw_ag.max(-1, keepdim=True).values

                e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
                e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
                e2 = vt - preds[2]; ae2 = e2.abs()
                if t <= Tw: Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae2
                else:
                    z2 = (ae2 - 1.4 * r_u) / r_u.clamp(min=0.05); c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = c_u > 1.2
                    Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                    r_u = 0.99 * r_u + 0.01 * torch.where(on2, r_u, torch.minimum(ae2, 2.5 * r_u))
                yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
                if t <= Tw: Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae3
                else:
                    z3 = (ae3 - 1.4 * r_h) / r_h.clamp(min=0.05); c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                    pa_h = 0.93 * pa_h + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
                    on3 = (c_h > 1.2) & (pa_h > 0.35)
                    Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                    r_h = 0.99 * r_h + 0.01 * torch.where(on3, r_h, torch.minimum(ae3, 2.5 * r_h))

            qp = torch.stack([torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1) for m in experts], dim=2)
            p_po = (torch.softmax(lw_po, -1) * qp).sum(-1)
            p_ag = (torch.softmax(lw_ag[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa0).transpose(1, 2) + torch.softmax(lw_ag[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa1).transpose(1, 2)).sum(-1)
            lam = torch.softmax(lw_blend, -1)[:, 0:1]
            p_bl = lam * p_ag + (1.0 - lam) * p_po
            lam_finals.append(float(lam.mean().item()))
            for k, p in (("hedge_per_out", p_po), ("auto_geo_int", p_ag), ("blended_geo_po", p_bl)):
                res[k]["chg"].append(float(((p - q_tgt) @ Q0).square().mean().item()))
                res[k]["sta"].append(float(((p - q_tgt) @ Q1).square().mean().item()))

    out = {"mean_lambda_geo": float(np.mean(lam_finals))}
    for k in res:
        c, s = float(np.mean(res[k]["chg"])), float(np.mean(res[k]["sta"]))
        out[k] = {"chg": c, "sta": s, "overall": 0.5 * (c + s), "chg_per_seed": res[k]["chg"], "sta_per_seed": res[k]["sta"]}
        print(f"  {k:16s} | chg={c:.4f} sta={s:.4f} overall={0.5*(c+s):.4f}", flush=True)
    print(f"  mean causal lambda_geo = {out['mean_lambda_geo']:.3f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round34_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_exact_equivalence_proof": run_q1(),
        "Q3_projector_velocity_At": run_q3(),
        "Q4_causal_blended_geo_po": run_q4(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
