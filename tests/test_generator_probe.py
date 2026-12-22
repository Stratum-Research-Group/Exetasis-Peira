"""Tests for Stage 2 arbitrary-generator probe (generator_probe.py)."""
from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
