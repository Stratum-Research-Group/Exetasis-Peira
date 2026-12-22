"""Tests for Stage 2 arbitrary-generator probe (generator_probe.py)."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import generator_probe as gp
from build_invariant_ledger import SCHEMA_FIELDS


class TestGeneratorProbe(unittest.TestCase):
    def test_reference_J_so12(self) -> None:
        r = gp.probe_generator(gp.make_reference_J(12), dt=0.01, generator_id="J_so12")
        self.assertEqual(r["invariants"]["symmetry_class"], "skew_symplectic")
        self.assertEqual(r["invariants"]["spectrum_class"], "pure_imaginary")
        self.assertFalse(r["invariants"]["is_defective"])
        for g in ("G_def", "G_sym", "G_orth", "G_symp", "G_neg_flipped_dt"):
            self.assertEqual(r["gates"][g]["outcome"], "PASS", f"{g} failed: {r['gates'][g]}")
        if r["gates"]["G_cuda_parity"]["outcome"] != "SKIPPED":
            self.assertEqual(r["gates"]["G_cuda_parity"]["outcome"], "PASS")

    def test_indefinite_hamiltonian(self) -> None:
        r = gp.probe_generator(gp.make_indefinite_hamiltonian(12), dt=0.01, generator_id="indef_h")
        self.assertEqual(r["invariants"]["symmetry_class"], "indefinite_hamiltonian")
        self.assertEqual(r["invariants"]["spectrum_class"], "mixed_real_imag")
        self.assertEqual(r["gates"]["G_def"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_symp"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_orth"]["outcome"], "NOT_APPLICABLE")
        if r["gates"]["G_cuda_parity"]["outcome"] != "SKIPPED":
            self.assertEqual(r["gates"]["G_cuda_parity"]["outcome"], "PASS")

    def test_defective_jordan(self) -> None:
        r = gp.probe_generator(gp.make_defective_jordan(12), dt=0.01, generator_id="def_j")
        self.assertTrue(r["invariants"]["is_defective"])
        self.assertEqual(r["invariants"]["spectrum_class"], "repeated_defective")
        self.assertGreater(r["invariants"]["cond_eigvecs"], 1e20)
        self.assertEqual(r["gates"]["G_def"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_sym"]["outcome"], "PASS")
        if r["gates"]["G_cuda_parity"]["outcome"] != "SKIPPED":
            self.assertEqual(r["gates"]["G_cuda_parity"]["outcome"], "PASS")

    def test_complex_skew_hermitian(self) -> None:
        r = gp.probe_generator(gp.make_complex_spectrum(12), dt=0.01, generator_id="cplx_sh")
        self.assertTrue(r["invariants"]["is_complex"])
        self.assertEqual(r["invariants"]["symmetry_class"], "complex_skew_hermitian")
        self.assertEqual(r["gates"]["G_def"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_sym"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_orth"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_cuda_parity"]["outcome"], "SKIPPED")
        self.assertEqual(r["gates"]["G_cuda_parity"]["reason"], "complex_generator")

    def test_non_skew_general(self) -> None:
        r = gp.probe_generator(gp.make_non_skew(12), dt=0.01, generator_id="non_skew")
        self.assertEqual(r["invariants"]["symmetry_class"], "general_non_skew")
        self.assertEqual(r["gates"]["G_def"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_sym"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_orth"]["outcome"], "NOT_APPLICABLE")
        self.assertEqual(r["gates"]["G_symp"]["outcome"], "NOT_APPLICABLE")
        if r["gates"]["G_cuda_parity"]["outcome"] != "SKIPPED":
            self.assertEqual(r["gates"]["G_cuda_parity"]["outcome"], "PASS")

    def test_schema_v1_ledger_rows(self) -> None:
        r = gp.probe_generator(gp.make_indefinite_hamiltonian(12), dt=0.01, generator_id="indef_h")
        self.assertTrue(r["invariant_key_sha256"])
        numeric_cols = [
            "dim", "kappa", "gap", "lam_quartic", "cond_omega", "cond_lhs",
            "cond_eigvecs", "min_dist_to_minus_one", "dt", "steps_N", "dt_sqrt_kappa", "physical_T",
        ]
        for row in r["ledger_rows"]:
            self.assertEqual(list(row.keys()), SCHEMA_FIELDS)
            self.assertEqual(row["invariant_key_sha256"], r["invariant_key_sha256"])
            for col in numeric_cols:
                if row[col] != "":
                    float(row[col])

    # ---- Negative controls: every gate must be observed FAIL / WARN ----

    def test_j_so12_large_dt_scaled_def_budget(self) -> None:
        # cond_lhs is 1.0 at all dt, but rounding in (I - dt/2*Omega)C - (I + dt/2*Omega)
        # scales with ||dt*Omega||/2; G_def must PASS at dt=1e5 (not false-FAIL).
        r = gp.probe_generator(gp.make_reference_J(12), dt=1e5, generator_id="J_so12_dt1e5", use_cuda=False)
        self.assertAlmostEqual(r["invariants"]["cond_lhs"], 1.0, places=12)
        self.assertEqual(r["gates"]["G_def"]["outcome"], "PASS")
        self.assertEqual(r["gates"]["G_pole_guard"]["outcome"], "WARN")

    def test_neg_cond_guard_warns_above_1e12(self) -> None:
        # Diagonal-scaled skew pair giving cond_lhs > 1e12
        n = 6
        K = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1e14])
        Z = np.zeros((n, n), dtype=np.float64)
        I = np.eye(n, dtype=np.float64)
        om = np.block([[Z, -K], [I, Z]])
        r = gp.probe_generator(om, dt=0.01, generator_id="cond_over_1e12", use_cuda=False)
        self.assertGreaterEqual(r["invariants"]["cond_lhs"], 1e12)
        self.assertEqual(r["gates"]["G_cond_guard"]["outcome"], "WARN")

    def test_neg_pole_guard_warns_near_minus_one(self) -> None:
        # J * 5000 at dt=1.0 puts eigenvalues of Cayley(Omega, dt) within 1e-3 of -1
        om = gp.make_reference_J(12) * 5000.0
        r = gp.probe_generator(om, dt=1.0, generator_id="pole_near_m1", use_cuda=False)
        self.assertLess(r["invariants"]["min_dist_to_minus_one"], 1e-3)
        self.assertEqual(r["gates"]["G_pole_guard"]["outcome"], "WARN")

    def test_neg_zero_generator_fails_flipped_dt_control(self) -> None:
        om = np.zeros((12, 12), dtype=np.float64)
        r = gp.probe_generator(om, dt=0.01, generator_id="zero_gen", use_cuda=False)
        self.assertEqual(r["gates"]["G_neg_flipped_dt"]["outcome"], "FAIL")

    def test_neg_almost_skew_breaks_precondition(self) -> None:
        # Symmetric 1e-6 perturbation breaks skew-symmetry and Hamiltonian structure
        rng = np.random.default_rng(123)
        S = rng.standard_normal((12, 12))
        S = 0.5 * (S + S.T)
        om = gp.make_reference_J(12) + 1e-6 * S
        r = gp.probe_generator(om, dt=0.01, generator_id="almost_skew_1e6", use_cuda=False)
        self.assertFalse(r["invariants"]["is_skew"])
        self.assertFalse(r["invariants"]["is_hamiltonian"])
        self.assertEqual(r["invariants"]["symmetry_class"], "general_non_skew")
        self.assertEqual(r["gates"]["G_orth"]["outcome"], "NOT_APPLICABLE")
        self.assertEqual(r["gates"]["G_symp"]["outcome"], "NOT_APPLICABLE")

    def test_neg_corrupted_map_fails_def_sym_orth_symp(self) -> None:
        real_cayley = gp.cayley_exact

        def bad_cayley(om: np.ndarray, dt: float) -> np.ndarray:
            C = real_cayley(om, dt)
            return C + 1e-6 * np.eye(C.shape[0], dtype=C.dtype)

        with mock.patch.object(gp, "cayley_exact", side_effect=bad_cayley):
            r = gp.probe_generator(gp.make_reference_J(12), dt=0.01, generator_id="corrupted_map", use_cuda=False)
        self.assertEqual(r["gates"]["G_def"]["outcome"], "FAIL")
        self.assertEqual(r["gates"]["G_sym"]["outcome"], "FAIL")
        self.assertEqual(r["gates"]["G_orth"]["outcome"], "FAIL")
        self.assertEqual(r["gates"]["G_symp"]["outcome"], "FAIL")


if __name__ == "__main__":
    unittest.main()
