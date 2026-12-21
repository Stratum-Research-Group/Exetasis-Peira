#!/usr/bin/env python3

# =============================================================================
# CANDIDATE — NEVER RUN
#
# This file has not been executed. Not once, on any machine. It is a starting
# point for whoever builds Exetasis Peira, not a working harness and not
# evidence of anything.
#
# Provenance: written against imf/symplectic_clutch.py as shipped at
# imf@334d889. The clutch is vendored into this repo at that commit (see
# vendor/VENDORED.json). This file differs from its original in exactly one
# respect: it installs the vendored import path so it loads
# vendor/symplectic_clutch.py instead of a checkout of IMF. Nothing else was
# touched.
#
# Its imports of imf.cuda_clutch_op will fail until a batched Cayley solve
# exists. That is expected: the arm needing it reports BLOCKED and exits 4,
# which is the correct answer today.
#
# Known gap against protocol v2: this candidate predates the vendoring, the
# control matrix in G7 and the widened metric set in section 2. Treat it as a
# head start on the mechanics, not as a compliant implementation.
# =============================================================================
"""
symplectic_cayley_protocol.py
=============================
Validation harness for the Symplectic Cayley Clutch (imf/symplectic_clutch.py).
Companion to symplectic-cayley-clutch-validation-protocol-<hash>.txt.

CPU, float64, dense solves only in A1-A4. A5 is the batched GPU Cayley-solve
kernel and runs only after the A1-A4 gates pass.

Usage (from the repo root, in the clutch venv):
  PYTHONPATH=. ~/clutch-venv/bin/python symplectic_cayley_protocol.py \
      --arm all --seeds 10 --out "$HOME/symplectic-clutch-run-01"
  PYTHONPATH=. ~/clutch-venv/bin/python symplectic_cayley_protocol.py \
      --arm a5 --numpy-run "$HOME/symplectic-clutch-run-01" \
      --out "$HOME/symplectic-clutch-run-01/a5"

Exit codes: 0 every gate passed, 1 one or more gates failed,
            2 blocked (import/environment), 3 bad arguments,
            4 A5 blocked (kernel or CUDA missing, or numpy gates not passed).
"""
from __future__ import annotations

# --- Exetasis Peira: load the vendored clutch, not an IMF checkout -------------
try:
    from vendor._shim import install as _install_vendor_shim
    _install_vendor_shim()
except Exception:  # fall back to an IMF checkout on PYTHONPATH
    pass

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time

import numpy as np
import torch


# ----------------------------------------------------------------------------
# 0. Frozen settings. Hashed before the run, never edited afterwards.
# ----------------------------------------------------------------------------
TOL = {
    "a1_map": 1e-13,
    "a1_norm": 1e-12,
    "a1_angle": 1e-13,
    "a2_bounded_factor": 5.0,
    "a2_bounded_abs": 1e-2,
    "a2_drift_frac": 0.10,
    "a2_drift_rel": 1e-3,
    "a2_power": 10.0,
    "a3_order": 0.8,
    "a3_explicit_factor": 2.0,
    "a3_explicit_abs": 1e-6,
    "a3_bounded_factor": 5.0,
    "a3_bounded_abs": 1e-2,
    "a3_shared_abs": 1e-1,
    "a4_r2": 0.9,
    "a5_parity_f64": 1e-12,
    "a5_parity_f32": 1e-5,
    "a5_trajectory_factor": 5.0,
    "a5_trajectory_abs": 1e-6,
}

K_A2 = "all k_i = 0 (pure quartic nonlinearity)"
K_A3 = [0.0, 0.0, 100.0, 101.0, 400.0, 404.0, 25.0, 402.0]


# ----------------------------------------------------------------------------
# 1. The object under test
# ----------------------------------------------------------------------------
def load_clutch():
    try:
        from imf.symplectic_clutch import SymplecticCayleyClutch
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({
            "status": "BLOCKED",
            "reason": "cannot import imf.symplectic_clutch: %r" % (exc,),
            "hint": "run from the repo root with PYTHONPATH=. inside ~/clutch-venv",
        }))
        sys.exit(2)
    return SymplecticCayleyClutch


def build_clutch(cls, n: int, h: float, mode: str, seed: int = 0):
    """Pin the generator exactly.

    mode="unit":  Omega = [[0, -I], [I, 0]] = J. The exact flow of 1/2||z||^2 is a
                  rotation; the clutch's Cayley step reproduces it at the re-timed
                  angle 2*atan(h/2). This is the linear propagator of every arm.
    mode="skew":  Omega built from generic skew blocks and a generic coupling.
                  Orthogonal, not Hamiltonian. Used as the non-symplectic control.
    """
    m = cls(d_high=n, d_low=n, dt=h, dt_max=h, tau=0.25,
            per_token_gate=False, solver_mode="exact").double()
    with torch.no_grad():
        m.raw_dt.fill_(60.0)          # sigmoid(60) == 1.0 -> dt == dt_max exactly
        m.gamma.fill_(-60.0)          # gate k = sigmoid((cos + 60)/0.25) == 1.0
        m.proj.weight.copy_(torch.eye(n, dtype=torch.float64))
        if mode == "unit":
            m.a_high.zero_()
            m.a_low.zero_()
            m.c_coupling.copy_(torch.eye(n, dtype=torch.float64))
        elif mode == "skew":
            rng = np.random.default_rng(10_000 + seed)
            a_h = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            a_l = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            c = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            m.a_high.copy_(torch.tensor(0.5 * (a_h - a_h.T), dtype=torch.float64))
            m.a_low.copy_(torch.tensor(0.5 * (a_l - a_l.T), dtype=torch.float64))
            m.c_coupling.copy_(torch.tensor(c, dtype=torch.float64))
        else:
            raise ValueError("mode must be 'unit' or 'skew'")
    m.eval()
    return m


def omega_matrix(n: int, mode: str, seed: int = 0) -> np.ndarray:
    """The same generator as a plain numpy matrix, for the independent check."""
    om = np.zeros((2 * n, 2 * n))
    if mode == "unit":
        om[:n, n:] = -np.eye(n)
        om[n:, :n] = np.eye(n)
    else:
        rng = np.random.default_rng(10_000 + seed)
        a_h = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        a_l = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        c = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        om[:n, :n] = 0.5 * (a_h - a_h.T)
        om[n:, n:] = 0.5 * (a_l - a_l.T)
        om[:n, n:] = -c.T
        om[n:, :n] = c
    return om


def cayley_np(om: np.ndarray, h: float) -> np.ndarray:
    eye = np.eye(om.shape[0])
    return np.linalg.solve(eye - 0.5 * h * om, eye + 0.5 * h * om)


# ----------------------------------------------------------------------------
# 2. The nonlinear system
# ----------------------------------------------------------------------------
def potential(q: np.ndarray, lam: float, k: np.ndarray) -> float:
    """lam * V(q), V = 1/4 sum q_i^4 + 1/2 sum k_i q_i^2."""
    return lam * (0.25 * float((q ** 4).sum()) + 0.5 * float((k * q * q).sum()))


def grad_potential(q: np.ndarray, lam: float, k: np.ndarray) -> np.ndarray:
    return lam * (q ** 3 + k * q)


def energy(z: np.ndarray, lam: float, k: np.ndarray) -> float:
    n = k.size
    p, q = z[:n], z[n:]
    return 0.5 * float((p ** 2).sum()) + 0.5 * float((q ** 2).sum()) + potential(q, lam, k)


def force(z: np.ndarray, lam: float, k: np.ndarray) -> np.ndarray:
    """dz/dt = F(z) for H = 1/2||z||^2 + lam*V(q)."""
    n = k.size
    p, q = z[:n], z[n:]
    out = np.empty_like(z)
    out[:n] = -q - grad_potential(q, lam, k)
    out[n:] = p
    return out


# ----------------------------------------------------------------------------
# 3. Integrators
# ----------------------------------------------------------------------------
def step_clutch(clutch, z: np.ndarray, h: float, lam: float, k: np.ndarray):
    """Kick-clutch-kick. The clutch supplies the linear propagator."""
    n = k.size
    p, q = z[:n].copy(), z[n:].copy()
    p = p - 0.5 * h * grad_potential(q, lam, k)
    tp = torch.tensor(p, dtype=torch.float64).reshape(1, n)
    tq = torch.tensor(q, dtype=torch.float64).reshape(1, n)
    with torch.no_grad():
        po, qo, _ = clutch(tp, tq)
    p = po.reshape(n).numpy()
    q = qo.reshape(n).numpy()
    p = p - 0.5 * h * grad_potential(q, lam, k)
    return np.concatenate([p, q])


def step_verlet(z: np.ndarray, h: float, lam: float, k: np.ndarray):
    n = k.size
    p, q = z[:n].copy(), z[n:].copy()
    p = p - 0.5 * h * (q + grad_potential(q, lam, k))
    q = q + h * p
    p = p - 0.5 * h * (q + grad_potential(q, lam, k))
    return np.concatenate([p, q])


def step_midpoint(z: np.ndarray, h: float, lam: float, k: np.ndarray,
                  tol=1e-15, itmax=60):
    z1 = z.copy()
    for _ in range(itmax):
        zmid = 0.5 * (z + z1)
        z_new = z + h * force(zmid, lam, k)
        if np.max(np.abs(z_new - z1)) <= tol * (1.0 + np.max(np.abs(z1))):
            return z_new, True
        z1 = z_new
    return z1, False


# ----------------------------------------------------------------------------
# 4. Measurement
# ----------------------------------------------------------------------------
def measure(H: np.ndarray, t: np.ndarray) -> dict:
    H0 = float(H[0])
    if not np.all(np.isfinite(H)):
        return {"H0": H0, "max_abs_rel": float("inf"), "drift_total": float("inf"),
                "drift_rel": float("inf"), "slope": float("inf"), "finite": False}
    d = np.abs(H - H0)
    slope = float(np.polyfit(t, H, 1)[0]) if H.size > 2 else 0.0
    horizon = float(t[-1] - t[0])
    return {
        "H0": H0,
        "max_abs_rel": float(d.max() / abs(H0)),
        "drift_total": float(abs(slope) * horizon),
        "drift_rel": float(abs(slope) * horizon / abs(H0)),
        "slope": slope,
        "finite": True,
    }


def run(integrator, z0, h, N, lam, k, clutch=None):
    z = z0.copy()
    H = np.empty(N + 1)
    H[0] = energy(z, lam, k)
    conv = True
    t0 = time.time()
    for i in range(1, N + 1):
        if integrator == "clutch":
            z = step_clutch(clutch, z, h, lam, k)
        elif integrator == "verlet":
            z = step_verlet(z, h, lam, k)
        elif integrator == "midpoint":
            z, ok = step_midpoint(z, h, lam, k)
            conv = conv and ok
        else:
            raise ValueError(integrator)
        H[i] = energy(z, lam, k)
    t = np.arange(N + 1) * h
    out = measure(H, t)
    out["seconds"] = time.time() - t0
    out["midpoint_converged"] = conv
    return out


# ----------------------------------------------------------------------------
# 5. Arms A1-A4
# ----------------------------------------------------------------------------
def arm_a1(cls, seeds, n, h, N, log):
    """A1: quadratic sanity. Linear skew generator, closed form known."""
    per = []
    for seed in seeds:
        res = {}
        for mode in ("unit", "skew"):
            cl = build_clutch(cls, n, h, mode, seed=seed)
            om = omega_matrix(n, mode, seed=seed)
            Cn = cayley_np(om, h)
            rng = np.random.default_rng(seed)
            z = rng.normal(size=2 * n)
            tp = torch.tensor(z[:n], dtype=torch.float64).reshape(1, n)
            tq = torch.tensor(z[n:], dtype=torch.float64).reshape(1, n)
            with torch.no_grad():
                zp, zq, gate = cl(tp, tq)
            got = np.concatenate([zp.reshape(n).numpy(), zq.reshape(n).numpy()])
            map_err = float(np.max(np.abs(got - Cn @ z)))
            zz = z.copy()
            n0 = float(np.linalg.norm(zz))
            nd = 0.0
            kk = np.zeros(n)
            for _ in range(N):
                zz = step_clutch(cl, zz, h, 0.0, kk)
                nd = max(nd, abs(float(np.linalg.norm(zz)) - n0) / n0)
            ang = 2.0 * math.atan(h / 2.0)
            pred = np.array([math.cos(ang), -math.sin(ang), math.sin(ang), math.cos(ang)])
            ref = Cn[np.ix_([0, n], [0, n])].reshape(4)
            res[mode] = {"map_err": map_err, "norm_drift": nd,
                         "angle_err": float(np.max(np.abs(pred - ref))),
                         "gate": float(gate)}
        per.append(res)
    gates = {
        "A1.map": all(r[m]["map_err"] <= TOL["a1_map"] for r in per for m in r),
        "A1.norm": all(r[m]["norm_drift"] <= TOL["a1_norm"] for r in per for m in r),
        "A1.angle": all(r["unit"]["angle_err"] <= TOL["a1_angle"] for r in per),
    }
    return {"per_seed": per, "gates": gates}


def arm_a2(cls, seeds, n, h, N, lam, log):
    """A2: nonlinear (quartic only). Clutch vs Verlet vs implicit midpoint."""
    k = np.zeros(n)
    per = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)
        r = {}
        r["clutch"] = run("clutch", z0, h, N, lam, k, clutch=build_clutch(cls, n, h, "unit", seed))
        r["verlet"] = run("verlet", z0, h, N, lam, k)
        r["midpoint"] = run("midpoint", z0, h, N, lam, k)
        r["control_skew"] = run("clutch", z0, h, N, lam, k,
                                clutch=build_clutch(cls, n, h, "skew", seed))
        ref_max = max(r["verlet"]["max_abs_rel"], r["midpoint"]["max_abs_rel"])
        gates = {
            "A2.bounded": (r["clutch"]["max_abs_rel"] <= TOL["a2_bounded_factor"] * ref_max
                           and r["clutch"]["max_abs_rel"] <= TOL["a2_bounded_abs"]),
            "A2.no_drift": (r["clutch"]["drift_total"]
                            <= TOL["a2_drift_frac"] * r["clutch"]["max_abs_rel"]
                            and r["clutch"]["drift_rel"] <= TOL["a2_drift_rel"]),
            "A2.power": (r["control_skew"]["drift_total"]
                         >= TOL["a2_power"] * max(r["clutch"]["drift_total"], 1e-14)),
            "A2.midpoint_converged": r["midpoint"]["midpoint_converged"],
        }
        per.append({"seed": seed, "metrics": r, "gates": gates})
        log("  A2 seed %d: clutch max %.3e drift %.3e | verlet %.3e | mid %.3e | ctrl drift %.3e"
            % (seed, r["clutch"]["max_abs_rel"], r["clutch"]["drift_total"],
               r["verlet"]["max_abs_rel"], r["midpoint"]["max_abs_rel"],
               r["control_skew"]["drift_total"]))
    need = max(1, len(per) - 1)
    agg = {g: sum(1 for p in per if p["gates"][g]) >= need for g in per[0]["gates"]}
    return {"per_seed": per, "gates": agg,
            "seeds_passing": {g: sum(1 for p in per if p["gates"][g]) for g in per[0]["gates"]}}


def arm_a3(cls, seeds, n, h0, N0, lam, log):
    """A3: stiff / near-degenerate local curvature, three step sizes."""
    k = np.array(K_A3[:n], dtype=float)
    per = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)
        sweep = []
        for fac in (1, 2, 4):
            h = h0 / fac
            N = N0 * fac
            rc = run("clutch", z0, h, N, lam, k, clutch=build_clutch(cls, n, h, "unit", seed))
            rv = run("verlet", z0, h, N, lam, k)
            rm = run("midpoint", z0, h, N, lam, k)
            sweep.append({"h": h, "clutch": rc, "verlet": rv, "midpoint": rm})
            log("  A3 seed %d h=%.4f: clutch %.3e verlet %.3e mid %.3e"
                % (seed, h, rc["max_abs_rel"], rv["max_abs_rel"], rm["max_abs_rel"]))
        errs = np.array([s["clutch"]["max_abs_rel"] for s in sweep])
        hs = np.array([s["h"] for s in sweep])
        fin = np.isfinite(errs)
        order = float(np.polyfit(np.log(hs[fin]), np.log(np.maximum(errs[fin], 1e-300)), 1)[0]) \
            if fin.sum() >= 2 else float("nan")
        finest, coarse = sweep[-1], sweep[0]
        refs_fin = [x for x in (finest["verlet"]["max_abs_rel"],
                                finest["midpoint"]["max_abs_rel"]) if np.isfinite(x)]
        best_ref = min(refs_fin) if refs_fin else float("inf")
        shared_bad = any((not np.isfinite(x)) or x > TOL["a3_shared_abs"]
                         for x in (coarse["verlet"]["max_abs_rel"],
                                   coarse["midpoint"]["max_abs_rel"]))
        gates = {
            "A3.finite_clutch": bool(np.all(fin)),
            "A3.order": bool(np.isfinite(order) and order >= TOL["a3_order"]),
            "A3.matches_explicit": bool(all(
                np.isfinite(x["clutch"]["max_abs_rel"]) and np.isfinite(x["verlet"]["max_abs_rel"])
                and x["clutch"]["max_abs_rel"] <= TOL["a3_explicit_factor"] * x["verlet"]["max_abs_rel"]
                + TOL["a3_explicit_abs"]
                and x["clutch"]["drift_total"] <= TOL["a3_explicit_factor"] * x["verlet"]["drift_total"]
                + TOL["a3_explicit_abs"]
                for x in sweep)),
            "A3.shared_degradation": bool(coarse["clutch"]["max_abs_rel"] <= TOL["a3_shared_abs"]
                                          or shared_bad
                                          or (np.isfinite(order) and order >= TOL["a3_order"])),
        }
        per.append({"seed": seed, "order": order, "sweep": sweep, "gates": gates})
    need = max(1, len(per) - 1)
    agg = {g: sum(1 for p in per if p["gates"][g]) >= need for g in per[0]["gates"]}
    return {"per_seed": per, "gates": agg}


def arm_a4(cls, seeds, n, h, N, lam, log):
    """A4: horizon. Exponential separation of nearby trajectories."""
    k = np.zeros(n)
    per = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)
        d0 = 1e-10
        z1 = z0.copy()
        z1[0] += d0
        cl = build_clutch(cls, n, h, "unit", seed)
        sep = np.empty(N + 1)
        sep[0] = d0
        a, b = z0.copy(), z1.copy()
        scale = float(np.linalg.norm(z0))
        for i in range(1, N + 1):
            a = step_clutch(cl, a, h, lam, k)
            b = step_clutch(cl, b, h, lam, k)
            sep[i] = float(np.linalg.norm(a - b))
        t = np.arange(N + 1) * h
        mask = (sep > 1e-12) & (sep < 0.5 * scale)
        if mask.sum() >= 20:
            lam_hat, icpt = np.polyfit(t[mask], np.log(sep[mask]), 1)
            pred = lam_hat * t[mask] + icpt
            ss_res = float(((np.log(sep[mask]) - pred) ** 2).sum())
            ss_tot = float(((np.log(sep[mask]) - np.log(sep[mask]).mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        else:
            lam_hat, r2 = 0.0, 0.0
        t_p = (math.log(1e-2) - math.log(d0)) / lam_hat if lam_hat > 1e-9 else float("inf")
        per.append({"seed": seed, "lambda_hat": float(lam_hat), "r2": float(r2),
                    "T_pointwise": t_p, "horizon": float(t[-1]),
                    "gates": {"A4.measured": bool(r2 >= TOL["a4_r2"] and lam_hat > 1e-9)}})
        log("  A4 seed %d: lambda %.3e r2 %.3f T_p %.1f (horizon %.1f)"
            % (seed, lam_hat, r2, t_p, t[-1]))
    need = max(1, len(per) - 1)
    agg = {g: sum(1 for p in per if p["gates"][g]) >= need for g in per[0]["gates"]}
    return {"per_seed": per, "gates": agg}


# ----------------------------------------------------------------------------
# 4b. A5: batched GPU Cayley-solve kernel (declared stage, runs last)
# ----------------------------------------------------------------------------
def load_kernel_entry():
    """The kernel contract the protocol names. Returns (callable, source_or_error)."""
    try:
        from imf.cuda_clutch_op import fused_cayley_solve_batched as fn  # type: ignore
        return fn, inspect.getsourcefile(fn)
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)


def kernel_artifact_hashes(module_file):
    out = {"kernel_module": "unknown", "kernel_module_sha256": "unknown",
           "kernel_so": "unknown", "kernel_so_sha256": "unknown"}
    if module_file and os.path.isfile(module_file):
        out["kernel_module"] = module_file
        out["kernel_module_sha256"] = sha256_file(module_file)
    try:
        import imf.cuda_clutch_op as m  # type: ignore
        for attr in ("_LIB_PATH", "LIB_PATH", "_lib_path"):
            p = getattr(m, attr, None)
            if isinstance(p, str) and os.path.isfile(p):
                out["kernel_so"] = p
                out["kernel_so_sha256"] = sha256_file(p)
                break
    except Exception:  # noqa: BLE001
        pass
    return out


def arm_a5(cls, seeds, n, h, N, lam, numpy_run, batch, log):
    """A5: parity of the batched GPU Cayley solve against the numpy path, then
    the A2 measurement with the kernel supplying the linear step."""
    res = {"precondition": {}, "parity": {}, "trajectories": {}, "gates": {}}

    # --- precondition: the numpy gates passed, in this exact configuration ---
    summ = os.path.join(numpy_run, "summary.json")
    ok_pre = os.path.isfile(summ)
    verdict = None
    settings_sha_np = None
    if ok_pre:
        with open(summ, "r", encoding="utf-8") as fh:
            s = json.load(fh)
        verdict = s.get("verdict")
        settings_sha_np = s.get("settings_sha256")
    res["precondition"] = {
        "numpy_run": numpy_run,
        "summary_present": ok_pre,
        "summary_sha256": sha256_file(summ) if ok_pre else "missing",
        "numpy_verdict": verdict,
        "numpy_settings_sha256": settings_sha_np,
        "numpy_imf_module_sha256": (s.get("imf_module_sha256") if ok_pre else None),
        "passed": bool(ok_pre and verdict == "PASS"),
    }
    res["gates"]["A5.numpy_gates_passed_first"] = res["precondition"]["passed"]
    cur_mod = sha256_file(inspect.getsourcefile(cls))
    res["precondition"]["current_imf_module_sha256"] = cur_mod
    res["gates"]["A5.same_imf_module"] = bool(
        res["precondition"]["numpy_imf_module_sha256"] == cur_mod)

    # --- kernel present and CUDA available ---
    fn, src = load_kernel_entry()
    res["kernel"] = kernel_artifact_hashes(src if fn else None)
    res["kernel"]["entry"] = "imf.cuda_clutch_op.fused_cayley_solve_batched"
    res["kernel"]["resolved"] = bool(fn is not None)
    res["kernel"]["resolution_error"] = None if fn else str(src)
    cuda_ok = bool(torch.cuda.is_available())
    res["kernel"]["cuda_available"] = cuda_ok
    res["kernel"]["device"] = torch.cuda.get_device_name(0) if cuda_ok else "none"
    present = bool(fn is not None and cuda_ok)
    res["gates"]["A5.kernel_present"] = present
    if not present:
        res["status"] = "BLOCKED"
        log("  A5 blocked: kernel entry %s; cuda %s"
            % ("missing" if fn is None else "present", cuda_ok))
        return res

    # --- parity on identical inputs, one step ---
    om = omega_matrix(n, "unit")
    Cn = cayley_np(om, h)
    rng = np.random.default_rng(4242)
    Z = rng.normal(size=(batch, 2 * n))
    Z_np = Z @ Cn.T
    dev = torch.device("cuda")
    dtype = None
    parity = {}
    for dt_name, torch_dtype, tol in (("float64", torch.float64, TOL["a5_parity_f64"]),
                                      ("float32", torch.float32, TOL["a5_parity_f32"])):
        try:
            zt = torch.tensor(Z, dtype=torch_dtype, device=dev)
            ot = torch.tensor(om, dtype=torch_dtype, device=dev)
            with torch.no_grad():
                out = fn(zt, ot, float(h))
            got = out.detach().to(torch.float64).cpu().numpy()
            rel = float(np.max(np.abs(got - Z_np)) / max(np.max(np.abs(Z_np)), 1e-300))
            parity[dt_name] = {"max_rel_err": rel, "tolerance": tol,
                               "pass": bool(rel <= tol), "dtype_returned": str(out.dtype)}
            if rel <= tol and dtype is None:
                dtype = torch_dtype
        except Exception as exc:  # noqa: BLE001
            parity[dt_name] = {"error": repr(exc), "tolerance": tol, "pass": False}
    res["parity"] = parity
    res["gates"]["A5.parity"] = bool(any(v.get("pass") for v in parity.values()))
    log("  A5 parity: %s" % json.dumps({k: v.get("max_rel_err", v.get("error"))
                                        for k, v in parity.items()}))
    if not res["gates"]["A5.parity"]:
        return res

    # --- the A2 measurement with the kernel supplying the linear step ---
    numpy_arm2 = {}
    try:
        with open(os.path.join(numpy_run, "arm_A2.json"), "r", encoding="utf-8") as fh:
            numpy_arm2 = json.load(fh)
        numpy_arm2 = {p["seed"]: p["metrics"]["clutch"] for p in numpy_arm2["per_seed"]}
    except Exception as exc:  # noqa: BLE001
        res["trajectories"]["numpy_reference_error"] = repr(exc)

    kvec = np.zeros(n)
    Zc = torch.tensor(rng.normal(size=(len(seeds), 2 * n)), dtype=dtype, device=dev)
    ot = torch.tensor(om, dtype=dtype, device=dev)
    Hs = np.empty((len(seeds), N + 1))
    for b in range(len(seeds)):
        Hs[b, 0] = energy(Zc[b].to(torch.float64).cpu().numpy(), lam, kvec)
    for k in range(1, N + 1):
        with torch.no_grad():
            g = np.stack([grad_potential(z[n:].to(torch.float64).cpu().numpy(), lam, kvec)
                          for z in Zc])
            Zc[:, :n] = Zc[:, :n] - 0.5 * h * torch.tensor(g, dtype=dtype, device=dev)
            Zc = fn(Zc, ot, float(h))
            g = np.stack([grad_potential(z[n:].to(torch.float64).cpu().numpy(), lam, kvec)
                          for z in Zc])
            Zc[:, :n] = Zc[:, :n] - 0.5 * h * torch.tensor(g, dtype=dtype, device=dev)
        for b in range(len(seeds)):
            Hs[b, k] = energy(Zc[b].to(torch.float64).cpu().numpy(), lam, kvec)
    t = np.arange(N + 1) * h
    per = []
    for b, seed in enumerate(seeds):
        m = measure(Hs[b], t)
        ref = numpy_arm2.get(seed)
        same = None
        if ref:
            same = bool(m["max_abs_rel"] <= TOL["a5_trajectory_factor"] * ref["max_abs_rel"]
                        + TOL["a5_trajectory_abs"])
        per.append({"seed": seed, "metrics": m, "numpy_clutch": ref,
                    "matches_numpy": same,
                    "no_drift": bool(np.isfinite(m["drift_total"])
                                     and m["drift_total"] <= TOL["a2_drift_frac"] * m["max_abs_rel"])})
        log("  A5 seed %d: kernel max %.3e drift %.3e | numpy max %s"
            % (seed, m["max_abs_rel"], m["drift_total"],
               "n/a" if not ref else "%.3e" % ref["max_abs_rel"]))
    res["trajectories"] = {"per_seed": per, "dtype": str(dtype), "batch": len(seeds),
                           "steps": N, "dt": h}
    need = max(1, len(per) - 1)
    res["gates"]["A5.matches_numpy"] = bool(sum(1 for p in per if p["matches_numpy"]) >= need)
    res["gates"]["A5.no_drift"] = bool(sum(1 for p in per if p["no_drift"]) >= need)
    return res


# ----------------------------------------------------------------------------
# 6. Preconditions
# ----------------------------------------------------------------------------
def preconditions(cls, n, h, lam):
    out = {}
    J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    om = omega_matrix(n, "unit")
    S = J @ om
    out["P0.unit_is_hamiltonian"] = bool(np.max(np.abs(S - S.T)) <= 1e-14)
    oms = omega_matrix(n, "skew", seed=0)
    Ss = J @ oms
    out["P0.skew_is_not_hamiltonian"] = bool(np.max(np.abs(Ss - Ss.T)) > 1e-3)
    cl = build_clutch(cls, n, h, "unit", seed=0)
    with torch.no_grad():
        out["P0.dt_pinned"] = bool(abs(float(cl.dt.detach()) - h) <= 1e-15)
        zp, zq, g = cl(torch.randn(3, n, dtype=torch.float64),
                       torch.randn(3, n, dtype=torch.float64))
        out["P0.gate_is_one"] = bool(abs(float(g) - 1.0) <= 1e-15)
    z = np.random.default_rng(0).normal(size=2 * n)
    zz = step_clutch(cl, z, h, 0.0, np.zeros(n))
    out["P0.one_step_norm"] = bool(abs(np.linalg.norm(zz) / np.linalg.norm(z) - 1.0) <= 1e-14)
    z0 = np.random.default_rng(0).normal(size=2 * n)
    out["P0.h0_nonzero"] = bool(abs(energy(z0, lam, np.zeros(n))) > 0.1)
    return out


# ----------------------------------------------------------------------------
# 7. Provenance
# ----------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo_root):
    try:
        r = subprocess.run(["git", "-C", repo_root, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            return r.stdout.strip()
        return "unknown: %s" % (r.stderr.strip()[:200],)
    except Exception as exc:  # noqa: BLE001
        return "unknown: %r" % (exc,)


def exact_command():
    parts = ["PYTHONPATH=.", os.path.basename(sys.argv[0])] + sys.argv[1:]
    return " ".join(shlex.quote(p) if (" " in p or p == "") else p for p in parts)


def write_settings(path, payload):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return sha256_file(path)


def append_ledger(path, rows, header_needed):
    fields = ["arm", "gate", "result", "artifact", "artifact_sha256",
              "settings_sha256", "commit", "script_sha256",
              "kernel_module_sha256", "kernel_so_sha256", "utc"]
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if header_needed:
            w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------
# 8. Main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="all", choices=["a1", "a2", "a3", "a4", "a5", "all"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--numpy-run", default=None,
                    help="A5 only: output directory of the completed A1-A4 run")
    ap.add_argument("--kernel-batch", type=int, default=256,
                    help="A5 only: batch size for the parity check")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "run.log"), "w", encoding="utf-8")

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    cls = load_clutch()
    module_file = inspect.getsourcefile(cls)
    imf_module_sha = sha256_file(module_file)
    imf_commit = git_commit(os.path.dirname(os.path.dirname(os.path.abspath(module_file))))

    script_sha = sha256_file(os.path.abspath(__file__))
    commit = git_commit(os.path.dirname(os.path.abspath(__file__)))
    cmd = exact_command()
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    settings = {
        "protocol": "symplectic-cayley-clutch-validation-protocol-v1",
        "frozen_before_run": True,
        "settings": {
            "arm": args.arm, "seeds": args.seeds, "dim": args.dim,
            "steps": args.steps, "dt": args.dt, "lam": args.lam,
            "arm_a1_steps": min(args.steps, 5000),
            "arm_a4_steps": min(args.steps, 5000),
            "arm_a3_steps": max(args.steps // 4, 1000),
            "arm_a3_dt_factors": [1, 2, 4],
            "k_a2": K_A2,
            "k_a3": K_A3[:args.dim],
            "potential": "lam * (0.25*sum q^4 + 0.5*sum k_i q_i^2)",
            "linear_generator": "Omega = J (unit rotation); exact flow of 0.5*||z||^2",
            "dtype": "float64",
            "device": "cpu for A1-A4; cuda for A5",
            "solver_mode": "exact (dense LU per step); no kernel in A1-A4",
            "gate": "frozen at 1 (gamma=-60, tau=0.25, per_token_gate=False)",
            "arm_a5_batch": args.kernel_batch,
            "numpy_run": args.numpy_run,
            "arm_a5_entry": "imf.cuda_clutch_op.fused_cayley_solve_batched",
        },
        "tolerances": TOL,
        "command": cmd,
        "argv": sys.argv,
        "script_path": os.path.abspath(__file__),
        "script_sha256": script_sha,
        "repo_commit": commit,
        "imf_module": os.path.abspath(module_file),
        "imf_module_sha256": imf_module_sha,
        "imf_commit": imf_commit,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "started_utc": utc,
    }
    settings_sha = write_settings(os.path.join(args.out, "settings.json"), settings)
    with open(os.path.join(args.out, "settings.sha256"), "w", encoding="utf-8") as fh:
        fh.write("%s  settings.json\n" % settings_sha)

    seeds = list(range(args.seeds))
    t_start = time.time()
    log("protocol v1 | dim=%d steps=%d dt=%g lam=%g seeds=%d arm=%s"
        % (args.dim, args.steps, args.dt, args.lam, args.seeds, args.arm))
    log("settings_sha256 %s" % settings_sha)
    log("script_sha256   %s" % script_sha)
    log("repo_commit     %s" % commit)
    log("imf_commit      %s" % imf_commit)
    log("imf_module_sha  %s" % imf_module_sha)
    log("command         %s" % cmd)

    pre = preconditions(cls, args.dim, args.dt, args.lam)
    for k, v in pre.items():
        log("  %-34s %s" % (k, "PASS" if v else "FAIL"))

    ledger = os.path.join(args.out, "ledger.csv")
    if not os.path.exists(ledger):
        append_ledger(ledger, [], True)

    def record(arm, arm_result):
        art = os.path.join(args.out, "arm_%s.json" % arm)
        with open(art, "w", encoding="utf-8") as fh:
            json.dump(arm_result, fh, indent=2, default=float)
        art_sha = sha256_file(art)
        kern = arm_result.get("kernel", {}) or {}
        rows = [{
            "arm": arm, "gate": g, "result": "PASS" if ok else "FAIL",
            "artifact": os.path.basename(art), "artifact_sha256": art_sha,
            "settings_sha256": settings_sha, "commit": commit,
            "script_sha256": script_sha,
            "kernel_module_sha256": kern.get("kernel_module_sha256", ""),
            "kernel_so_sha256": kern.get("kernel_so_sha256", ""),
            "utc": utc,
        } for g, ok in arm_result["gates"].items()]
        append_ledger(ledger, rows, False)
        return art_sha

    artifacts = {"settings.json": settings_sha}
    results = {"preconditions": pre, "settings_sha256": settings_sha,
               "script_sha256": script_sha, "repo_commit": commit,
               "imf_commit": imf_commit, "imf_module_sha256": imf_module_sha,
               "command": cmd}

    if args.arm in ("a1", "all"):
        log("A1 quadratic sanity")
        results["A1"] = arm_a1(cls, seeds, args.dim, args.dt, min(args.steps, 5000), log)
        artifacts["arm_A1.json"] = record("A1", results["A1"])
    if args.arm in ("a2", "all"):
        log("A2 nonlinear")
        results["A2"] = arm_a2(cls, seeds, args.dim, args.dt, args.steps, args.lam, log)
        artifacts["arm_A2.json"] = record("A2", results["A2"])
    if args.arm in ("a3", "all"):
        log("A3 stiff")
        results["A3"] = arm_a3(cls, seeds, args.dim, args.dt,
                               max(args.steps // 4, 1000), args.lam, log)
        artifacts["arm_A3.json"] = record("A3", results["A3"])
    if args.arm in ("a4", "all"):
        log("A4 horizon")
        results["A4"] = arm_a4(cls, seeds, args.dim, args.dt,
                               min(args.steps, 5000), args.lam, log)
        artifacts["arm_A4.json"] = record("A4", results["A4"])
    if args.arm == "a5":
        if not args.numpy_run:
            print(json.dumps({"status": "BLOCKED",
                              "reason": "--arm a5 requires --numpy-run DIR"}))
            return 3
        log("A5 batched GPU Cayley solve (parity, then trajectories)")
        results["A5"] = arm_a5(cls, seeds, args.dim, args.dt, args.steps,
                               args.lam, args.numpy_run, args.kernel_batch, log)
        artifacts["arm_A5.json"] = record("A5", results["A5"])

    gates = dict(pre)
    for arm in ("A1", "A2", "A3", "A4", "A5"):
        if arm in results:
            for g, ok in results[arm]["gates"].items():
                gates[g] = bool(ok)
    verdict = "PASS" if all(gates.values()) else "FAIL"
    results["gates"] = gates
    results["verdict"] = verdict
    results["artifacts"] = artifacts
    results["elapsed_seconds"] = time.time() - t_start
    results["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)
    log("verdict: %s  (%.1fs)" % (verdict, results["elapsed_seconds"]))
    logf.close()

    files = sorted(os.listdir(args.out))
    with open(os.path.join(args.out, "MANIFEST.sha256"), "w", encoding="utf-8") as fh:
        for name in files:
            p = os.path.join(args.out, name)
            if name == "MANIFEST.sha256" or not os.path.isfile(p):
                continue
            fh.write("%s  %s\n" % (sha256_file(p), name))
    print("manifest: %s" % os.path.join(args.out, "MANIFEST.sha256"))

    if args.arm == "a5" and results.get("A5", {}).get("status") == "BLOCKED":
        print("A5 status: BLOCKED (kernel or CUDA missing, or numpy gates not passed)"
              " - this is not a pass")
        return 4
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
