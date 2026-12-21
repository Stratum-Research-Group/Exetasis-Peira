"""Tests T1-T8 for cuda_cayley_solve_d.fused_cayley_solve_batched."""
from __future__ import annotations

import unittest

import numpy as np
import torch

import clutch.cuda_cayley_solve_d as op
import harness as v2


def _make_cases(n: int, dt: float = 0.01):
    om_unit = v2.omega_matrix(n, "unit")
    K3 = v2.build_K_stiff_gap(n, 1e3, 1e-6)
    K4 = v2.build_K_stiff_gap(n, 1e4, 1e-6)
    K5 = v2.build_K_stiff_gap(n, 1e5, 1e-8)
    z = np.zeros((n, n), dtype=np.float64)
    eye = np.eye(n, dtype=np.float64)
    return [
        ("unit", om_unit, True),
        ("stiff_1e3", np.block([[z, -K3], [eye, z]]), False),
        ("stiff_1e4", np.block([[z, -K4], [eye, z]]), False),
        ("stiff_1e5", np.block([[z, -K5], [eye, z]]), False),
    ]


class TestCayleySolveBatched(unittest.TestCase):
    def _dev(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_t1_contract_and_guards(self) -> None:
        dev = self._dev()
        rng = np.random.default_rng(1)
        z = torch.tensor(rng.normal(size=(7, 12)), dtype=torch.float64, device=dev)
        om = torch.tensor(v2.omega_matrix(6, "unit"), dtype=torch.float64, device=dev)
        z_copy = z.clone()
        om_copy = om.clone()
        with torch.no_grad():
            out = op.fused_cayley_solve_batched(z, om, 0.01)
        self.assertEqual(tuple(out.shape), (7, 12))
        self.assertEqual(out.dtype, torch.float64)
        self.assertTrue(out.is_contiguous())
        self.assertEqual(out.device, z.device)
        self.assertTrue(torch.equal(z, z_copy))
        self.assertTrue(torch.equal(om, om_copy))

        # Guards: float32 -> TypeError, D > 32 -> ValueError
        with self.assertRaises(TypeError):
            op.fused_cayley_solve_batched(z.float(), om.float(), 0.01)
        with self.assertRaises(ValueError):
            op.fused_cayley_solve_batched(
                torch.zeros((2, 34), dtype=torch.float64, device=dev),
                torch.zeros((34, 34), dtype=torch.float64, device=dev),
                0.01,
            )

    def test_t2_parity_four_conditioning_levels(self) -> None:
        dev = self._dev()
        dt = 0.01
        rng = np.random.default_rng(2026)
        for n in (4, 6):  # D = 8 and D = 12
            D = 2 * n
            Z = rng.normal(size=(256, D))
            zt = torch.tensor(Z, dtype=torch.float64, device=dev)
            for name, om, _is_skew in _make_cases(n, dt):
                Cn = v2.cayley_np(om, dt)
                expected = Z @ Cn.T
                cond = float(np.linalg.cond(np.eye(D) - 0.5 * dt * om))
                ot = torch.tensor(om, dtype=torch.float64, device=dev)
                with torch.no_grad():
                    got = op.fused_cayley_solve_batched(zt, ot, dt).cpu().numpy()
                err = float(np.max(np.abs(got - expected)))
                print(f"  T2 D={D:2d} {name:10s} cond={cond:10.3e} max_abs_err={err:.3e}")
                self.assertLessEqual(err, 1e-10, f"D={D} {name} err={err}")

    def test_t3_multistep_stiff_1e5(self) -> None:
        dev = self._dev()
        dt = 0.01
        n = 6
        K5 = v2.build_K_stiff_gap(n, 1e5, 1e-8)
        om = np.block([[np.zeros((n, n)), -K5], [np.eye(n), np.zeros((n, n))]])
        Cn = v2.cayley_np(om, dt)
        rng = np.random.default_rng(303)
        z_np = rng.normal(size=(10, 2 * n))
        z_dev = torch.tensor(z_np, dtype=torch.float64, device=dev)
        ot = torch.tensor(om, dtype=torch.float64, device=dev)
        max_err = 0.0
        with torch.no_grad():
            for step in range(1000):
                z_np = z_np @ Cn.T
                z_dev = op.fused_cayley_solve_batched(z_dev, ot, dt)
                err = float(np.max(np.abs(z_dev.cpu().numpy() - z_np)))
                max_err = max(max_err, err)
                self.assertLessEqual(err, 1e-10, f"step {step} err={err}")
        print(f"  T3 stiff_1e5 1000-step max_abs_err={max_err:.3e}")

    def test_t4_defining_properties_and_sensitivity(self) -> None:
        dev = self._dev()
        dt = 0.01
        n = 6
        D = 2 * n
        eye = np.eye(D)
        J = v2.symplectic_matrix(n)
        eye_t = torch.tensor(eye, dtype=torch.float64, device=dev)
        for name, om, is_skew in _make_cases(n, dt):
            ot = torch.tensor(om, dtype=torch.float64, device=dev)
            with torch.no_grad():
                R = op.fused_cayley_solve_batched(eye_t, ot, dt).cpu().numpy().T
            X = 0.5 * dt * om
            res_def = float(np.max(np.abs((eye - X) @ R - (eye + X))))
            self.assertLessEqual(res_def, 1e-12, f"{name} def={res_def}")
            R_pert = R + 1e-8
            self.assertGreater(float(np.max(np.abs((eye - X) @ R_pert - (eye + X)))), 1e-12)
            if is_skew:
                res_orth = float(np.max(np.abs(R.T @ R - eye)))
                self.assertLessEqual(res_orth, 1e-12, f"{name} orth={res_orth}")
                self.assertGreater(float(np.max(np.abs(R_pert.T @ R_pert - eye))), 1e-12)
            else:
                res_symp = float(np.max(np.abs(R.T @ J @ R - J)))
                self.assertLessEqual(res_symp, 1e-12, f"{name} symp={res_symp}")
                self.assertGreater(float(np.max(np.abs(R_pert.T @ J @ R_pert - J))), 1e-12)

    def test_t5_negative_control_negated_dt(self) -> None:
        dev = self._dev()
        dt = 0.01
        om = v2.omega_matrix(6, "unit")
        Z = np.random.default_rng(5).normal(size=(32, 12))
        expected = Z @ v2.cayley_np(om, dt).T
        with torch.no_grad():
            neg = op.fused_cayley_solve_batched(
                torch.tensor(Z, dtype=torch.float64, device=dev),
                torch.tensor(om, dtype=torch.float64, device=dev),
                -dt,
            ).cpu().numpy()
        diff = float(np.max(np.abs(neg - expected)))
        self.assertGreater(diff, 1e-10)

    def test_t6_kernel_path_cuda(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.assertEqual(op.SOLVE_BATCHED_PATH, "cuda")

    def test_t7_fallback_parity_stiff_1e5(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dt = 0.01
        n = 6
        K5 = v2.build_K_stiff_gap(n, 1e5, 1e-8)
        om = np.block([[np.zeros((n, n)), -K5], [np.eye(n), np.zeros((n, n))]])
        Z = np.random.default_rng(7).normal(size=(64, 2 * n))
        zt = torch.tensor(Z, dtype=torch.float64, device="cuda")
        ot = torch.tensor(om, dtype=torch.float64, device="cuda")
        with torch.no_grad():
            out_cuda = op.fused_cayley_solve_batched(zt, ot, dt)
            out_fb = op.fused_cayley_solve_batched_torch_fallback(zt, ot, dt)
        diff = float((out_cuda - out_fb).abs().max().item())
        print(f"  T7 cuda vs torch-fallback stiff_1e5 max_abs_diff={diff:.3e}")
        self.assertLessEqual(diff, 1e-12)

    def test_t8_pivot_stress_forces_row_swap(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dt = 0.01
        n = 6
        # Scale omega so sub-diagonal entry 0.5*dt*250 = 1.25 > diagonal 1.0,
        # forcing partial pivoting to swap every row pair (0..5 <-> 6..11).
        om = 250.0 * v2.omega_matrix(n, "unit")
        ot = torch.tensor(om, dtype=torch.float64, device="cuda")
        _LU, piv, _Bm = op.factor_cayley_a(ot, dt)
        piv_np = piv.cpu().numpy()
        swapped = bool(np.any(piv_np != np.arange(2 * n)))
        print(f"  T8 piv={piv_np.tolist()} swapped={swapped}")
        self.assertTrue(swapped, "expected partial pivoting to swap at least one row")
        Z = np.random.default_rng(8).normal(size=(64, 2 * n))
        expected = Z @ v2.cayley_np(om, dt).T
        with torch.no_grad():
            got = op.fused_cayley_solve_batched(
                torch.tensor(Z, dtype=torch.float64, device="cuda"), ot, dt
            ).cpu().numpy()
        err = float(np.max(np.abs(got - expected)))
        print(f"  T8 max_abs_err={err:.3e}")
        self.assertLessEqual(err, 1e-10)

    def test_t9_singular_matrix_raises(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        # Construct omega so A = I - 0.5*dt*omega has a zero row/column (singular)
        dt = 0.01
        D = 4
        om = np.zeros((D, D), dtype=np.float64)
        om[0, 0] = 2.0 / dt   # A[0, 0] = 1 - 1 = 0, entire row/col 0 is zero
        z = torch.ones((2, D), dtype=torch.float64, device="cuda")
        ot = torch.tensor(om, dtype=torch.float64, device="cuda")
        with self.assertRaisesRegex(ValueError, "singular matrix"):
            op.fused_cayley_solve_batched(z, ot, dt)


if __name__ == "__main__":
    unittest.main()
