#!/usr/bin/env python3
"""
harness_v3.py — Exetasis Peira protocol v3 validation harness.

Implements the gate fixes specified in exetasis-peira-protocol-v3.txt while
keeping harness.py (v2) and runs/ (v2 artifacts) completely untouched.

Key differences from v2:
  - G1 (A1): multi-step norm2 drift bound restated as 10 * N * eps (explicit per arm:
             A1 N=100,000 -> 2.220e-10; A2/A3 N=10,000 -> 2.220e-11; A5 N=2,000 -> 4.441e-12),
             paired with a separate single-step map assertion at <= 1e-15.
  - G2 (A2): replaces the invalid monotone running-max slope with the two-half ratio
             R = max_{t >= T/2} |E(t) - E(0)| / max_{t < T/2} |E(t) - E(0)| <= 2.0.
  - G4 (A3): raises kappa to 1e5 at dt=0.01 (dt*sqrt(kappa) = 3.16 > 2.0; 10x dt = 31.6),
             crossing the Stormer-Verlet stability limit cleanly.
  - G6 (A5): extends kappa to [1e-3, 1e5] at dt=0.01 and runs a mandatory pilot check
             at the grid corners to verify the transition boundary is bracketed before
             the full 10x10 sweep runs.
  - G5 (A4): stays BLOCKED / INCONCLUSIVE (exit 4) until the batched GPU kernel exists.

Usage:
  python3 harness_v3.py --arm A1 --out runs_v3/A1 --seeds 0-9
  python3 harness_v3.py --arm A2 --out runs_v3/A2 --seeds 0-9 --dt 0.01,0.005,0.0025
  python3 harness_v3.py --arm A3 --out runs_v3/A3 --seeds 0-9
  python3 harness_v3.py --arm A4 --out runs_v3/A4 --seeds 0-9 --backend gpu
  python3 harness_v3.py --arm A5 --out runs_v3/A5 --seeds 0-2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import harness as v2

PROTOCOL_VERSION_V3 = "exetasis-peira-protocol-v3"
EPS_F64 = float(np.finfo(np.float64).eps)  # 2.220446049250313e-16
C_DRIFT = 10.0
SINGLE_STEP_MAP_TOL = 1e-15
TWO_HALF_RATIO_MAX = 2.0
A3_KAPPA_V3 = 1e5
A5_KAPPA_MIN_V3 = 1e-3
A5_KAPPA_MAX_V3 = 1e5


def g1_bound_for_steps(steps: int) -> float:
    return C_DRIFT * float(steps) * EPS_F64


def two_half_ratio(series: np.ndarray) -> Dict[str, Any]:
    """Compute R = max_{t >= T/2} |x(t) - x(0)| / max_{t < T/2} |x(t) - x(0)|."""
    if series.size < 4 or not np.all(np.isfinite(series)):
        return {"ratio": None, "first_half_max": None, "second_half_max": None, "reason": "non-finite or too short"}
    err = np.abs(series - series[0])
    mid = err.size // 2
    first = float(np.max(err[:mid]))
    second = float(np.max(err[mid:]))
    if first == 0.0:
        return {
            "ratio": 1.0 if second == 0.0 else None,
            "first_half_max": first,
            "second_half_max": second,
            "reason": None if second == 0.0 else "zero first-half error with nonzero second-half error",
        }
    return {
        "ratio": float(second / first),
        "first_half_max": first,
        "second_half_max": second,
        "reason": None,
    }


def run_arm_a1_v3(cls, seeds: List[int], n: int, dt: float, steps: int, out_dir: Path, log) -> Dict[str, Any]:
    K = np.eye(n, dtype=np.float64)
    om_unit = v2.omega_matrix(n, "unit")
    pre_sym = v2.check_symplecticity(om_unit)
    Cn = v2.cayley_np(om_unit, dt)
    map_struct = v2.check_map_structure(Cn)
    time_sym = v2.check_time_symmetry(om_unit, dt)
    cond_info = v2.cayley_conditioning(om_unit, dt)
    expected_angle = 2.0 * math.atan(dt / 2.0)
    drift_bound = g1_bound_for_steps(steps)

    per_seed = []
    saved_arrays: Dict[str, np.ndarray] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)
        cl = v2.build_clutch(cls, n, dt, mode="unit", seed=seed)

        with torch.no_grad():
            po, qo, gate_val = cl(
                torch.from_numpy(z0[:n]).reshape(1, n),
                torch.from_numpy(z0[n:]).reshape(1, n),
            )
        got = np.concatenate([po.reshape(n).numpy(), qo.reshape(n).numpy()])
        map_err = float(np.max(np.abs(got - Cn @ z0)))

        p_c, q_c, c_err = v2.run_clutch(cl, z0, dt, steps, K, lam=0.0)
        m_c, arr_c = v2.compute_trajectory_metrics(p_c, q_c, K, 0.0, dt, clutch_norm_rel_err=c_err, include_series=(seed == seeds[0]))

        p_pos, q_pos = v2.run_exact_linear(z0, dt, steps, substeps=100)
        m_pos, _ = v2.compute_trajectory_metrics(p_pos, q_pos, K, 0.0, dt, include_series=False)

        p_neg, q_neg = v2.run_euler(z0, dt, steps, K, lam=0.0)
        m_neg, _ = v2.compute_trajectory_metrics(p_neg, q_neg, K, 0.0, dt, include_series=False)

        if seed == seeds[0]:
            for k, v in arr_c.items():
                saved_arrays[f"seed{seed}_clutch_{k}"] = v

        ang_ref = np.array([math.cos(expected_angle), -math.sin(expected_angle), math.sin(expected_angle), math.cos(expected_angle)])
        ang_got = Cn[np.ix_([0, n], [0, n])].reshape(4)
        ang_err = float(np.max(np.abs(ang_ref - ang_got)))

        n_rel = m_c["norm2"]["max_rel_err"]
        pos_rel = m_pos["norm2"]["max_rel_err"]
        neg_rel = m_neg["norm2"]["max_rel_err"]

        per_seed.append({
            "seed": seed,
            "map_err": map_err,
            "angle_err": ang_err,
            "gate_k": float(gate_val),
            "clutch": m_c,
            "positive_control_exact_dt100": m_pos,
            "negative_control_euler": m_neg,
            "g1_drift_pass": bool(n_rel is not None and n_rel <= drift_bound),
            "g1_map_pass": bool(map_err <= SINGLE_STEP_MAP_TOL),
            "pos_pass": bool(pos_rel is not None and pos_rel <= v2.NORM_TOL_A1),
            "neg_fail": bool(neg_rel is None or neg_rel > drift_bound),
        })
        log(
            f"  A1v3 seed {seed}: norm_rel={n_rel:.3e} (<={drift_bound:.3e}) "
            f"map={map_err:.3e} (<={SINGLE_STEP_MAP_TOL:.1e}) "
            f"pos={pos_rel:.3e} neg={'inf' if neg_rel is None else f'{neg_rel:.3e}'}"
        )

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    g1_max_drift = max((p["clutch"]["norm2"]["max_rel_err"] or float("inf")) for p in per_seed)
    g1_max_map = max(p["map_err"] for p in per_seed)
    g1_drift_ok = all(p["g1_drift_pass"] for p in per_seed)
    g1_map_ok = all(p["g1_map_pass"] for p in per_seed)
    pos_ok = all(p["pos_pass"] for p in per_seed)
    neg_ok = all(p["neg_fail"] for p in per_seed)
    g7_ok = pos_ok and neg_ok

    gates = {
        "G1_drift": {
            "outcome": "PASS" if (g1_drift_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "max_rel_norm2_err",
            "value": g1_max_drift,
            "threshold": drift_bound,
            "steps_N": steps,
            "formula": f"10 * {steps} * {EPS_F64}",
            "control": "main",
        },
        "G1_map": {
            "outcome": "PASS" if (g1_map_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "single_step_map_err",
            "value": g1_max_map,
            "threshold": SINGLE_STEP_MAP_TOL,
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_max_rel_norm2_err",
            "value": max((p["positive_control_exact_dt100"]["norm2"]["max_rel_err"] or float("inf")) for p in per_seed),
            "threshold": v2.NORM_TOL_A1,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_euler_failed_as_expected",
            "value": sum(1 for p in per_seed if p["neg_fail"]) / len(per_seed),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A1",
        "protocol": PROTOCOL_VERSION_V3,
        "symplecticity_precondition": pre_sym,
        "map_structure": map_struct,
        "time_symmetry": time_sym,
        "conditioning": cond_info,
        "per_seed": per_seed,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": v2.sha256_file(metrics_path),
    }


def run_arm_a2_v3(cls, seeds: List[int], n: int, dt_list: List[float], steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    K = v2.build_K_a2(n)
    om_unit = v2.omega_matrix(n, "unit")
    pre_unit = v2.check_symplecticity(om_unit)
    om_skew0 = v2.omega_matrix(n, "skew", seed=seeds[0])
    pre_skew = v2.check_symplecticity(om_skew0)
    time_sym = v2.check_time_symmetry(om_unit, dt_list[0])
    z_probe = np.random.default_rng(seeds[0]).normal(size=2 * n)
    tangent_unit = v2.check_map_structure(v2.kick_clutch_kick_jacobian(om_unit, dt_list[0], K, lam, z_probe))
    tangent_skew = v2.check_map_structure(v2.kick_clutch_kick_jacobian(om_skew0, dt_list[0], K, lam, z_probe))

    per_dt: Dict[str, Any] = {}
    saved_arrays: Dict[str, np.ndarray] = {}

    for dt in dt_list:
        dt_key = f"{dt:g}"
        per_seed = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            z0 = rng.normal(size=2 * n)
            cl_unit = v2.build_clutch(cls, n, dt, mode="unit", seed=seed)
            cl_skew = v2.build_clutch(cls, n, dt, mode="skew", seed=seed)

            p_c, q_c, c_err = v2.run_clutch(cl_unit, z0, dt, steps, K, lam)
            m_c, arr_c = v2.compute_trajectory_metrics(p_c, q_c, K, lam, dt, clutch_norm_rel_err=c_err, include_series=True)
            th_c = two_half_ratio(arr_c["energy_full"])
            if seed == seeds[0] and dt == dt_list[0]:
                for k, v in arr_c.items():
                    saved_arrays[f"seed{seed}_dt{dt_key}_clutch_{k}"] = v

            p_m, q_m, m_conv = v2.run_midpoint(z0, dt, steps, K, lam)
            m_m, arr_m = v2.compute_trajectory_metrics(p_m, q_m, K, lam, dt, include_series=True)
            m_m["converged"] = m_conv
            th_m = two_half_ratio(arr_m["energy_full"])

            p_v, q_v = v2.run_verlet(z0, dt, steps, K, lam)
            m_v, arr_v = v2.compute_trajectory_metrics(p_v, q_v, K, lam, dt, include_series=True)
            th_v = two_half_ratio(arr_v["energy_full"])

            p_sk, q_sk, sk_c_err = v2.run_clutch(cl_skew, z0, dt, steps, K, lam)
            m_sk, _ = v2.compute_trajectory_metrics(p_sk, q_sk, K, lam, dt, clutch_norm_rel_err=sk_c_err, include_series=False)

            p_neg, q_neg = v2.run_euler(z0, dt, steps, K, lam)
            m_neg, arr_neg = v2.compute_trajectory_metrics(p_neg, q_neg, K, lam, dt, include_series=True)
            th_neg = two_half_ratio(arr_neg["energy_full"])

            c_e_rel = m_c["energy_full"]["max_rel_err"]
            c_n_err = m_c["clutch_step_norm"]["max_rel_err"]
            v_e_rel = m_v["energy_full"]["max_rel_err"]
            neg_e_rel = m_neg["energy_full"]["max_rel_err"]
            sk_e_rel = m_sk["energy_full"]["max_rel_err"]

            g2_seed_ok = bool(
                m_c["finite"]
                and th_c["ratio"] is not None
                and th_c["ratio"] <= TWO_HALF_RATIO_MAX
                and c_n_err is not None
                and c_n_err <= v2.NORM_TOL_A1
            )
            pos_pass = bool(m_v["finite"] and v_e_rel is not None and v_e_rel <= 1e-2 and th_v["ratio"] is not None and th_v["ratio"] <= TWO_HALF_RATIO_MAX)
            neg_fail = bool(
                not m_neg["finite"]
                or neg_e_rel is None
                or (th_neg["ratio"] is not None and th_neg["ratio"] > TWO_HALF_RATIO_MAX)
                or (c_e_rel is not None and neg_e_rel > 10.0 * max(c_e_rel, 1e-12))
            )
            skew_fail = bool(
                not m_sk["finite"]
                or sk_e_rel is None
                or (c_e_rel is not None and sk_e_rel > 10.0 * max(c_e_rel, 1e-12))
            )

            per_seed.append({
                "seed": seed,
                "clutch": m_c,
                "clutch_two_half_ratio": th_c,
                "midpoint": m_m,
                "midpoint_two_half_ratio": th_m,
                "verlet": m_v,
                "verlet_two_half_ratio": th_v,
                "control_skew": m_sk,
                "negative_control_euler": m_neg,
                "euler_two_half_ratio": th_neg,
                "g2_seed_pass": g2_seed_ok,
                "pos_pass": pos_pass,
                "neg_fail": neg_fail,
                "skew_energy_failed": skew_fail,
            })

            def _fmt(v: Optional[float]) -> str:
                return "None" if v is None else f"{v:.3f}"

            log(
                f"  A2v3 dt={dt_key} seed {seed}: "
                f"clutch_E={c_e_rel:.3e} R={_fmt(th_c['ratio'])} norm_step={c_n_err:.2e} "
                f"| mid_R={_fmt(th_m['ratio'])} | verlet_R={_fmt(th_v['ratio'])} "
                f"| euler_R={_fmt(th_neg['ratio'])} | skew_fail={skew_fail}"
            )
        per_dt[dt_key] = per_seed

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    primary = per_dt[f"{dt_list[0]:g}"]
    g2_ratios = [p["clutch_two_half_ratio"]["ratio"] for p in primary if p["clutch_two_half_ratio"]["ratio"] is not None]
    g2_max_ratio = max(g2_ratios) if g2_ratios else float("inf")
    g2_ok = all(p["g2_seed_pass"] for p in primary)

    orders_per_seed = []
    if len(dt_list) >= 2:
        log_dt = np.log(np.array(dt_list, dtype=np.float64))
        for idx, _seed in enumerate(seeds):
            errs = []
            for dt in dt_list:
                e = per_dt[f"{dt:g}"][idx]["clutch"]["energy_full"]["max_abs_err"]
                errs.append(e if e is not None and e > 0 else float("nan"))
            ea = np.array(errs, dtype=np.float64)
            if np.all(np.isfinite(ea)):
                orders_per_seed.append(float(np.polyfit(log_dt, np.log(ea), 1)[0]))
            else:
                orders_per_seed.append(float("nan"))
    valid_orders = [o for o in orders_per_seed if math.isfinite(o)]
    order_mean = float(np.mean(valid_orders)) if valid_orders else None
    order_std = float(np.std(valid_orders)) if valid_orders else None

    pos_ok = all(p["pos_pass"] for runs in per_dt.values() for p in runs)
    neg_ok = all(p["neg_fail"] for runs in per_dt.values() for p in runs)
    skew_ok = all(p["skew_energy_failed"] for runs in per_dt.values() for p in runs)
    g7_ok = pos_ok and neg_ok
    g3_ok = bool(order_mean is not None and v2.ORDER_LOW <= order_mean <= v2.ORDER_HIGH)
    g3_valid = bool(g7_ok and time_sym["is_palindromic"] and order_mean is not None)

    gates = {
        "G2": {
            "outcome": "PASS" if (g2_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "two_half_energy_error_ratio_max",
            "value": g2_max_ratio,
            "threshold": TWO_HALF_RATIO_MAX,
            "clutch_step_norm_max_rel_err": max((p["clutch"]["clutch_step_norm"]["max_rel_err"] or float("inf")) for p in primary),
            "control": "main",
        },
        "G3": {
            "outcome": "INCONCLUSIVE" if not g3_valid else ("PASS" if g3_ok else "FAIL"),
            "metric": "order_estimate",
            "value": order_mean,
            "std": order_std,
            "expected_range": [v2.ORDER_LOW, v2.ORDER_HIGH],
            "is_palindromic": time_sym["is_palindromic"],
            "direct_symplectic_form_err": tangent_unit["symplectic_form_err"],
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_verlet_bounded_fraction",
            "value": sum(1 for runs in per_dt.values() for p in runs if p["pos_pass"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_euler_failed_as_expected",
            "value": sum(1 for runs in per_dt.values() for p in runs if p["neg_fail"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "negative",
        },
        "G7_skew_ctrl": {
            "outcome": "PASS" if skew_ok else "FAIL",
            "metric": "non_hamiltonian_skew_energy_failed_as_expected",
            "value": sum(1 for runs in per_dt.values() for p in runs if p["skew_energy_failed"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "negative_skew",
        },
    }
    return {
        "arm": "A2",
        "protocol": PROTOCOL_VERSION_V3,
        "K": K.tolist(),
        "symplecticity_precondition_unit": pre_unit,
        "symplecticity_precondition_skew_ctrl": pre_skew,
        "time_symmetry": time_sym,
        "tangent_map_structure_unit": tangent_unit,
        "tangent_map_structure_skew_ctrl": tangent_skew,
        "order_per_seed": orders_per_seed,
        "per_dt": per_dt,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": v2.sha256_file(metrics_path),
    }


def run_arm_a3_v3(cls, seeds: List[int], n: int, dt: float, steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    kappa = A3_KAPPA_V3
    gap = 1e-6
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    max_eig = float(np.max(np.linalg.eigvalsh(K)))
    max_omega = math.sqrt(max(max_eig, 1.0))
    # Target h_sub * max_omega <= 0.25 (well below Stormer-Verlet limit 2.0)
    n_sub = max(2, int(math.ceil(max_omega * dt / 0.25)))
    dt_neg = 10.0 * dt
    eigs = np.sort(np.linalg.eigvalsh(K))
    log(f"  A3v3 setup: kappa={kappa:.1e} omega_max={max_omega:.2f} dt*omega={dt*max_omega:.2f} dt_neg*omega={dt_neg*max_omega:.2f} n_sub={n_sub}")

    per_seed = []
    saved_arrays: Dict[str, np.ndarray] = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)

        cl_unreg = v2.build_clutch(cls, n, dt, mode="unit", seed=seed)
        cl_reg = v2.build_clutch(cls, n, dt / n_sub, mode="unit", seed=seed)
        cl_neg = v2.build_clutch(cls, n, dt_neg, mode="unit", seed=seed)

        p_cu, q_cu, c_cu = v2.run_clutch(cl_unreg, z0, dt, steps, K, lam, substeps=1)
        m_cu, _ = v2.compute_trajectory_metrics(p_cu, q_cu, K, lam, dt, clutch_norm_rel_err=c_cu, include_series=False)

        p_vu, q_vu = v2.run_verlet(z0, dt, steps, K, lam, substeps=1)
        m_vu, _ = v2.compute_trajectory_metrics(p_vu, q_vu, K, lam, dt, include_series=False)

        p_cr, q_cr, c_cr = v2.run_clutch(cl_reg, z0, dt, steps, K, lam, substeps=n_sub)
        m_cr, arr_cr = v2.compute_trajectory_metrics(p_cr, q_cr, K, lam, dt, clutch_norm_rel_err=c_cr, include_series=(seed == seeds[0]))

        p_vr, q_vr = v2.run_verlet(z0, dt, steps, K, lam, substeps=n_sub)
        m_vr, _ = v2.compute_trajectory_metrics(p_vr, q_vr, K, lam, dt, include_series=False)

        p_neg, q_neg, c_neg = v2.run_clutch(cl_neg, z0, dt_neg, max(steps // 10, 500), K, lam, substeps=1)
        m_neg, _ = v2.compute_trajectory_metrics(p_neg, q_neg, K, lam, dt_neg, clutch_norm_rel_err=c_neg, include_series=False)

        if seed == seeds[0]:
            for k, v in arr_cr.items():
                saved_arrays[f"seed{seed}_clutch_reg_{k}"] = v

        cr_e = m_cr["energy_full"]["max_rel_err"]
        vr_e = m_vr["energy_full"]["max_rel_err"]
        cu_e = m_cu["energy_full"]["max_rel_err"]
        vu_e = m_vu["energy_full"]["max_rel_err"]
        neg_e = m_neg["energy_full"]["max_rel_err"]

        within_2x = bool(cr_e is not None and vr_e is not None and cr_e <= 2.0 * max(vr_e, 1e-12) + 1e-8)
        pos_pass = bool(m_cr["finite"] and cr_e is not None and cr_e <= 5e-2)
        neg_fail = bool((not m_neg["finite"]) or neg_e is None or neg_e > 1e-1)
        unreg_step_fail = bool((not m_cu["finite"]) or cu_e is None or cu_e > 5e-2)

        per_seed.append({
            "seed": seed,
            "clutch_unreg": m_cu,
            "verlet_unreg": m_vu,
            "clutch_reg": m_cr,
            "verlet_reg": m_vr,
            "negative_control_dt10x": m_neg,
            "within_2x_verlet": within_2x,
            "unreg_stepping_failure": unreg_step_fail,
            "pos_pass": pos_pass,
            "neg_fail": neg_fail,
        })

        def _fmt(v: Optional[float]) -> str:
            return "inf" if v is None else f"{v:.3e}"

        log(
            f"  A3v3 seed {seed}: reg clutch={_fmt(cr_e)} verlet={_fmt(vr_e)} (<=2x:{within_2x}) "
            f"| unreg clutch={_fmt(cu_e)} verlet={_fmt(vu_e)} | neg_10x={_fmt(neg_e)}"
        )

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    pos_ok = all(p["pos_pass"] for p in per_seed)
    neg_ok = all(p["neg_fail"] for p in per_seed)
    g7_ok = pos_ok and neg_ok
    g4_ok = all(p["pos_pass"] and p["within_2x_verlet"] for p in per_seed)

    gates = {
        "G4": {
            "outcome": "PASS" if (g4_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "reg_max_rel_energy_err_within_2x_verlet",
            "value": max((p["clutch_reg"]["energy_full"]["max_rel_err"] or float("inf")) for p in per_seed),
            "substeps": n_sub,
            "unreg_stepping_failures": sum(1 for p in per_seed if p["unreg_stepping_failure"]),
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_regularized_max_rel_energy_err",
            "value": max((p["clutch_reg"]["energy_full"]["max_rel_err"] or float("inf")) for p in per_seed),
            "threshold": 5e-2,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_dt10x_failed_as_expected",
            "value": sum(1 for p in per_seed if p["neg_fail"]) / len(per_seed),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A3",
        "protocol": PROTOCOL_VERSION_V3,
        "kappa": kappa,
        "gap": gap,
        "dt_omega_max": dt * max_omega,
        "dt_neg_omega_max": dt_neg * max_omega,
        "cond_K": float(np.linalg.cond(K)),
        "achieved_min_gap": float(np.min(np.diff(eigs))) if eigs.size >= 2 else None,
        "regularization_type": "uniform_fixed_substepping_from_max_eigenvalue_of_K",
        "substeps": n_sub,
        "per_seed": per_seed,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": v2.sha256_file(metrics_path),
    }


def _classify_a5_run(m_c: Dict[str, Any], m_v: Dict[str, Any]) -> str:
    e_c = m_c["energy_full"]["max_rel_err"]
    e_v = m_v["energy_full"]["max_rel_err"]
    if not m_c["finite"] or e_c is None:
        return "fail"
    if e_c <= 5e-2 and (e_v is None or e_c <= 2.0 * max(e_v, 1e-12) + 1e-8):
        return "pass"
    if e_c <= 1.0:
        return "degrade"
    return "fail"


def run_arm_a5_v3(cls, seeds: List[int], n: int, dt: float, steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    kappas = np.geomspace(A5_KAPPA_MIN_V3, A5_KAPPA_MAX_V3, 10)
    gaps = np.geomspace(1e-8, 1e-1, 10)

    # Mandatory pilot check: verify the 4 corners bracket a pass -> fail/degrade transition
    pilot_results = []
    pilot_statuses = []
    for ik, ig in [(0, 0), (0, 9), (9, 0), (9, 9)]:
        kappa_f, gap_f = float(kappas[ik]), float(gaps[ig])
        K = v2.build_K_stiff_gap(n, kappa=kappa_f, gap=gap_f)
        rng = np.random.default_rng(7777 + ik * 10 + ig)
        z0 = rng.normal(size=2 * n)
        cl = v2.build_clutch(cls, n, dt, mode="unit", seed=0)
        p_c, q_c, c_err = v2.run_clutch(cl, z0, dt, min(steps, 500), K, lam)
        m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, lam, dt, clutch_norm_rel_err=c_err, include_series=False)
        p_v, q_v = v2.run_verlet(z0, dt, min(steps, 500), K, lam)
        m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, lam, dt, include_series=False)
        st = _classify_a5_run(m_c, m_v)
        pilot_statuses.append(st)
        pilot_results.append({
            "ik": ik, "ig": ig, "kappa": kappa_f, "gap": gap_f,
            "dt_sqrt_kappa": dt * math.sqrt(kappa_f),
            "status": st,
            "clutch_energy_max_rel": m_c["energy_full"]["max_rel_err"],
            "finite": m_c["finite"],
        })
    brackets = ("pass" in pilot_statuses) and any(s in ("fail", "degrade") for s in pilot_statuses)
    log(f"  A5v3 pilot: statuses={pilot_statuses} brackets_transition={brackets}")
    if not brackets:
        return {
            "arm": "A5",
            "protocol": PROTOCOL_VERSION_V3,
            "pilot": {"results": pilot_results, "brackets_transition": False},
            "gates": {
                "G6": {
                    "outcome": "INCONCLUSIVE",
                    "metric": "pilot_brackets_transition",
                    "value": 0,
                    "reason": "grid does not bracket a pass->fail/degrade transition",
                    "control": "main",
                },
            },
        }

    # Full 10x10 sweep
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    boundary_points = []
    for ik, kappa in enumerate(kappas):
        kappa_f = float(kappa)
        row_statuses = []
        for ig, gap in enumerate(gaps):
            gap_f = float(gap)
            K = v2.build_K_stiff_gap(n, kappa=kappa_f, gap=gap_f)
            seed_outcomes = []
            seed_records = []
            for seed in seeds:
                rng = np.random.default_rng(1000 * ik + 100 * ig + seed)
                z0 = rng.normal(size=2 * n)
                cl = v2.build_clutch(cls, n, dt, mode="unit", seed=seed)
                p_c, q_c, c_err = v2.run_clutch(cl, z0, dt, steps, K, lam)
                m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, lam, dt, clutch_norm_rel_err=c_err, include_series=False)
                p_v, q_v = v2.run_verlet(z0, dt, steps, K, lam)
                m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, lam, dt, include_series=False)
                status = _classify_a5_run(m_c, m_v)
                seed_outcomes.append(status)
                seed_records.append({
                    "seed": seed, "status": status,
                    "clutch_energy_max_rel": m_c["energy_full"]["max_rel_err"],
                    "verlet_energy_max_rel": m_v["energy_full"]["max_rel_err"],
                    "clutch_norm_step_max_rel": m_c["clutch_step_norm"]["max_rel_err"],
                    "finite": m_c["finite"],
                })
            if all(s == "pass" for s in seed_outcomes):
                cell_status = "pass"
            elif any(s == "fail" for s in seed_outcomes):
                cell_status = "fail"
            else:
                cell_status = "degrade"
            cond_info = v2.cayley_conditioning(v2.omega_matrix(n, "unit"), dt)
            cell_payload = {
                "ik": ik, "ig": ig, "kappa": kappa_f, "gap": gap_f,
                "dt_sqrt_kappa": dt * math.sqrt(kappa_f),
                "cond_K": float(np.linalg.cond(K)),
                "cond_lhs": cond_info["cond_lhs"],
                "min_dist_to_minus_one": cond_info["min_dist_to_minus_one"],
                "status": cell_status,
                "runs": seed_records,
            }
            cell_path = cells_dir / f"cell_{ik:02d}_{ig:02d}.json"
            cell_sha = v2.write_json(cell_path, cell_payload)
            cell_payload["artifact"] = f"cells/{cell_path.name}"
            cell_payload["artifact_sha256"] = cell_sha
            cells.append(cell_payload)
            row_statuses.append(cell_status)
        log(f"  A5v3 kappa={kappa_f:.3e} (dt*sqrt(k)={dt*math.sqrt(kappa_f):.2f}): " + " ".join(s[0].upper() for s in row_statuses))

    # Corner controls (regularized positive, 10x Euler negative)
    corners = []
    for ik, ig in [(0, 0), (0, 9), (9, 0), (9, 9)]:
        kappa_f, gap_f = float(kappas[ik]), float(gaps[ig])
        K = v2.build_K_stiff_gap(n, kappa=kappa_f, gap=gap_f)
        max_eig = float(np.max(np.linalg.eigvalsh(K)))
        n_sub = max(2, int(math.ceil(math.sqrt(max(max_eig, 1.0)) * dt / 0.25)))
        rng = np.random.default_rng(9000 + ik * 10 + ig)
        z0 = rng.normal(size=2 * n)
        cl_pos = v2.build_clutch(cls, n, dt / n_sub, mode="unit", seed=0)
        p_pos, q_pos, c_pos = v2.run_clutch(cl_pos, z0, dt, steps, K, lam, substeps=n_sub)
        m_pos, _ = v2.compute_trajectory_metrics(p_pos, q_pos, K, lam, dt, clutch_norm_rel_err=c_pos, include_series=False)
        p_neg, q_neg = v2.run_euler(z0, 10.0 * dt, max(steps // 10, 200), K, lam)
        m_neg, _ = v2.compute_trajectory_metrics(p_neg, q_neg, K, lam, 10.0 * dt, include_series=False)
        pos_e = m_pos["energy_full"]["max_rel_err"]
        neg_e = m_neg["energy_full"]["max_rel_err"]
        corners.append({
            "kappa": kappa_f, "gap": gap_f, "pos_substeps": n_sub,
            "pos_energy_max_rel": pos_e,
            "pos_pass": bool(m_pos["finite"] and pos_e is not None and pos_e <= 5e-2),
            "neg_energy_max_rel": neg_e,
            "neg_fail": bool((not m_neg["finite"]) or neg_e is None or neg_e > 1e-1),
        })

    # Fit boundary curve
    for ig, gap in enumerate(gaps):
        col = sorted([c for c in cells if c["ig"] == ig], key=lambda c: c["kappa"])
        pass_k = [c["kappa"] for c in col if c["status"] == "pass"]
        nonpass_k = [c["kappa"] for c in col if c["status"] != "pass"]
        if pass_k and nonpass_k:
            k_lo = max(pass_k)
            above = [k for k in nonpass_k if k > k_lo]
            k_hi = min(above) if above else max(nonpass_k)
            k_mid = math.sqrt(k_lo * k_hi)
            boundary_points.append({
                "gap": float(gap),
                "log10_gap": math.log10(float(gap)),
                "log10_kappa_crit": math.log10(k_mid),
                "dt_sqrt_kappa_crit": dt * math.sqrt(k_mid),
            })

    if len(boundary_points) >= 2:
        x = np.array([b["log10_gap"] for b in boundary_points], dtype=np.float64)
        y = np.array([b["log10_kappa_crit"] for b in boundary_points], dtype=np.float64)
        coef, cov = np.polyfit(x, y, 1, cov=True)
        fit = {
            "model": "log10(kappa_crit) = slope * log10(gap) + intercept",
            "slope": float(coef[0]),
            "slope_stderr": float(math.sqrt(max(cov[0, 0], 0.0))),
            "intercept": float(coef[1]),
            "intercept_stderr": float(math.sqrt(max(cov[1, 1], 0.0))),
            "n_points": len(boundary_points),
            "points": boundary_points,
        }
    else:
        fit = {"model": "log10(kappa_crit) = slope * log10(gap) + intercept", "slope": None, "intercept": None, "n_points": len(boundary_points), "points": boundary_points}

    bmap_csv = out_dir / "boundary_map.csv"
    cols = ["ik", "ig", "kappa", "gap", "dt_sqrt_kappa", "cond_K", "cond_lhs", "min_dist_to_minus_one", "status", "artifact", "artifact_sha256"]
    with open(bmap_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in cells:
            w.writerow({k: c[k] for k in cols})

    all_hashed = all(bool(c.get("artifact_sha256")) for c in cells) and len(cells) == 100
    pos_ok = all(c["pos_pass"] for c in corners)
    neg_ok = all(c["neg_fail"] for c in corners)
    g7_ok = pos_ok and neg_ok
    g6_ok = all_hashed and len(boundary_points) >= 2 and g7_ok

    gates = {
        "G6": {
            "outcome": "PASS" if g6_ok else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "grid_cells_completed_with_transition_fit",
            "value": len(cells),
            "expected": 100,
            "boundary_n_points": len(boundary_points),
            "pilot_brackets_transition": True,
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "corner_pos_controls_passed",
            "value": sum(1 for c in corners if c["pos_pass"]) / len(corners),
            "threshold": 1.0,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "corner_neg_controls_failed_as_expected",
            "value": sum(1 for c in corners if c["neg_fail"]) / len(corners),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A5",
        "protocol": PROTOCOL_VERSION_V3,
        "pilot": {"results": pilot_results, "brackets_transition": True},
        "kappas": kappas.tolist(),
        "gaps": gaps.tolist(),
        "cells": cells,
        "boundary_fit": fit,
        "corner_controls": corners,
        "boundary_map_csv": bmap_csv.name,
        "boundary_map_csv_sha256": v2.sha256_file(bmap_csv),
        "gates": gates,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exetasis Peira protocol v3 harness")
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4", "A5", "a1", "a2", "a3", "a4", "a5"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--dt", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--dim", type=int, default=v2.DEFAULT_DIM)
    ap.add_argument("--lam", type=float, default=v2.DEFAULT_LAM)
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    args = ap.parse_args(argv)

    arm = args.arm.upper()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "run.log", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    seeds_spec = args.seeds if args.seeds is not None else ("0-2" if arm == "A5" else "0-9")
    seeds = v2.parse_seeds(seeds_spec)
    dt_list = v2.parse_dt_list(args.dt, v2.DEFAULT_DT_SCALING if arm == "A2" else [v2.DEFAULT_DT_SINGLE])
    steps = args.steps if args.steps is not None else {
        "A1": v2.DEFAULT_STEPS_A1,
        "A2": v2.DEFAULT_STEPS_A2,
        "A3": v2.DEFAULT_STEPS_A3,
        "A4": 1,
        "A5": v2.DEFAULT_STEPS_A5,
    }[arm]

    g8 = v2.verify_provenance()
    script_sha = v2.sha256_file(Path(__file__).resolve())
    commit = v2.git_commit(v2.REPO_ROOT)
    cmd = v2.exact_command()
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    settings = {
        "protocol": PROTOCOL_VERSION_V3,
        "arm": arm,
        "frozen_before_run": True,
        "seeds": seeds,
        "dtype": "float64",
        "eps_f64": EPS_F64,
        "g1_c": C_DRIFT,
        "g1_explicit_bounds": {
            "A1_N100000": g1_bound_for_steps(100_000),
            "A2_N10000": g1_bound_for_steps(10_000),
            "A3_N10000": g1_bound_for_steps(10_000),
            "A5_N2000": g1_bound_for_steps(2_000),
        },
        "g1_single_step_map_tol": SINGLE_STEP_MAP_TOL,
        "g2_two_half_ratio_max": TWO_HALF_RATIO_MAX,
        "a3_kappa": A3_KAPPA_V3,
        "a5_kappa_range": [A5_KAPPA_MIN_V3, A5_KAPPA_MAX_V3],
        "dim_oscillators": args.dim,
        "dt_list": dt_list,
        "steps": steps,
        "lam": args.lam,
        "backend": args.backend,
        "provenance": g8,
        "script_sha256": script_sha,
        "commit": commit,
        "command": cmd,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "started_utc": utc,
    }
    settings_sha = v2.write_json(out_dir / "settings.json", settings)
    with open(out_dir / "settings.sha256", "w", encoding="utf-8") as fh:
        fh.write(f"{settings_sha}  settings.json\n")

    log(f"{PROTOCOL_VERSION_V3} | arm={arm} dim={args.dim} seeds={seeds_spec} dt={dt_list} steps={steps}")
    log(f"settings_sha256 {settings_sha}")
    log(f"script_sha256   {script_sha}")
    log(f"G8 provenance check: {g8['outcome']}")
    if g8["outcome"] != "PASS":
        log("ABORTING: G8 failed.")
        logf.close()
        return 2

    cls = v2.load_clutch()
    t0 = time.time()
    if arm == "A1":
        res = run_arm_a1_v3(cls, seeds, args.dim, dt_list[0], steps, out_dir, log)
    elif arm == "A2":
        res = run_arm_a2_v3(cls, seeds, args.dim, dt_list, steps, args.lam, out_dir, log)
    elif arm == "A3":
        res = run_arm_a3_v3(cls, seeds, args.dim, dt_list[0], steps, args.lam, out_dir, log)
    elif arm == "A4":
        res = v2.run_arm_a4(args.dim, dt_list[0], out_dir, args.backend, log)
        res["protocol"] = PROTOCOL_VERSION_V3
    elif arm == "A5":
        res = run_arm_a5_v3(cls, seeds, args.dim, dt_list[0], steps, args.lam, out_dir, log)
    else:
        logf.close()
        return 3

    elapsed = time.time() - t0
    res["elapsed_seconds"] = elapsed
    res["settings_sha256"] = settings_sha
    res["script_sha256"] = script_sha
    res["provenance_sha256"] = g8["provenance_sha256"]
    res["source_commit"] = g8["source_commit"]
    res["commit"] = commit
    res["command"] = cmd
    res["gates"]["G8"] = {"outcome": "PASS", "metric": "provenance_sha256_match", "value": 1, "control": "integrity"}

    results_sha = v2.write_json(out_dir / "results.json", res)
    ledger_rows = []
    for gname, gdata in res["gates"].items():
        g_art = out_dir / f"gate_{gname}.json"
        g_sha = v2.write_json(g_art, gdata)
        ledger_rows.append({
            "arm": arm, "gate": gname, "control": gdata.get("control", "main"),
            "seed_set": seeds_spec, "outcome": gdata["outcome"],
            "metric": gdata.get("metric", ""), "value": gdata.get("value", ""),
            "artifact": g_art.name, "artifact_sha256": g_sha,
            "script_sha256": script_sha, "provenance_sha256": g8["provenance_sha256"],
            "source_commit": g8["source_commit"], "commit": commit, "command": cmd,
            "settings_sha256": settings_sha,
        })
    v2.append_ledger(out_dir / "ledger.csv", ledger_rows)

    log(f"results.json sha256: {results_sha}")
    for gname, gdata in res["gates"].items():
        log(f"  gate {gname:12s}: {gdata['outcome']} ({gdata.get('metric')}={gdata.get('value')})")
    log(f"elapsed: {elapsed:.2f}s")
    logf.close()

    with open(out_dir / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")

    if arm == "A4" and res.get("status") == "BLOCKED":
        return 4
    return 0 if all(g["outcome"] == "PASS" for g in res["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
