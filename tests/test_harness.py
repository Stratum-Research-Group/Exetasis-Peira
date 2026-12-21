"""Unit tests for Exetasis Peira protocol v2 harness."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import harness


class TestHarnessCore(unittest.TestCase):
    def test_g8_passes_on_vendored_files(self) -> None:
        g8 = harness.verify_vendored()
        self.assertEqual(g8["outcome"], "PASS", g8)
        self.assertEqual(len(g8["files"]), 5)
        for entry in g8["files"]:
            self.assertTrue(entry["match"], entry)

    def test_symplecticity_precondition(self) -> None:
        om_unit = harness.omega_matrix(6, "unit")
        res_unit = harness.check_symplecticity(om_unit)
        self.assertTrue(res_unit["is_skew"])
        self.assertTrue(res_unit["is_symplectic"])

        om_skew = harness.omega_matrix(6, "skew", seed=0)
        res_skew = harness.check_symplecticity(om_skew)
        self.assertTrue(res_skew["is_skew"])
        self.assertFalse(res_skew["is_symplectic"])

    def test_parse_seeds_and_dt(self) -> None:
        self.assertEqual(harness.parse_seeds("0-9"), list(range(10)))
        self.assertEqual(harness.parse_seeds("0-2"), [0, 1, 2])
        self.assertEqual(harness.parse_seeds("1,3,5"), [1, 3, 5])
        with self.assertRaises(ValueError):
            harness.parse_seeds("5-2")
        self.assertEqual(harness.parse_dt_list("0.01,0.005,0.0025", [0.1]), [0.01, 0.005, 0.0025])
        with self.assertRaises(ValueError):
            harness.parse_dt_list("-0.01", [0.1])

    def test_stiff_gap_matrix(self) -> None:
        K = harness.build_K_stiff_gap(6, kappa=100.0, gap=1e-6)
        self.assertTrue(np.allclose(K, K.T, atol=1e-12))
        eigs = np.sort(np.linalg.eigvalsh(K))
        self.assertTrue(np.all(eigs > 0))
        min_gap = float(np.min(np.diff(eigs)))
        self.assertAlmostEqual(min_gap, 1e-6, places=10)

    def test_angular_momentum_null_when_anisotropic(self) -> None:
        p = np.ones((32, 6))
        q = np.ones((32, 6))
        K_aniso = harness.build_K_a2(6)
        summary, arrays = harness.compute_trajectory_metrics(p, q, K_aniso, 1.0, 0.01)
        self.assertIsNone(summary["angular_momentum"]["max_abs_err"])
        self.assertIsNotNone(summary["angular_momentum"]["reason"])
        self.assertNotIn("angular_momentum", arrays)

        K_iso = np.eye(6)
        summary_iso, arrays_iso = harness.compute_trajectory_metrics(p, q, K_iso, 0.0, 0.01)
        self.assertIsNotNone(summary_iso["angular_momentum"]["max_abs_err"])
        self.assertIsNone(summary_iso["angular_momentum"]["reason"])
        self.assertIn("angular_momentum", arrays_iso)

    def test_a4_reports_blocked_with_exit_4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = harness.main(["--arm", "A4", "--out", td, "--seeds", "0-1", "--backend", "gpu"])
            self.assertEqual(rc, 4)
            res = json.loads((Path(td) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(res["gates"]["G5"]["outcome"], "INCONCLUSIVE")
            self.assertEqual(res["gates"]["G7_pos"]["outcome"], "PASS")
            self.assertEqual(res["gates"]["G7_neg"]["outcome"], "PASS")
            self.assertEqual(res["gates"]["G8"]["outcome"], "PASS")

    def test_nonfinite_metrics_return_none_not_zero(self) -> None:
        p = np.array([[1.0, 0.0], [np.nan, 0.0]])
        q = np.array([[0.0, 1.0], [0.0, np.inf]])
        summary, _ = harness.compute_trajectory_metrics(p, q, np.eye(2), 0.0, 0.01)
        self.assertFalse(summary["finite"])
        self.assertIsNone(summary["norm2"]["max_rel_err"])
        self.assertIsNotNone(summary["norm2"]["reason"])

    def test_map_structure_and_time_symmetry(self) -> None:
        om_unit = harness.omega_matrix(6, "unit")
        C_unit = harness.cayley_np(om_unit, 0.01)
        st_unit = harness.check_map_structure(C_unit)
        self.assertTrue(st_unit["is_orthogonal"])
        self.assertTrue(st_unit["is_symplectic_map"])
        self.assertGreater(st_unit["min_dist_to_minus_one"], 1.0)

        # Generic skew generator is orthogonal, NOT symplectic!
        om_skew = harness.omega_matrix(6, "skew", seed=0)
        C_skew = harness.cayley_np(om_skew, 0.01)
        st_skew = harness.check_map_structure(C_skew)
        self.assertTrue(st_skew["is_orthogonal"])
        self.assertFalse(st_skew["is_symplectic_map"])

        ts = harness.check_time_symmetry(om_unit, 0.01)
        self.assertTrue(ts["is_palindromic"])

        cond = harness.cayley_conditioning(om_unit, 0.01)
        self.assertGreaterEqual(cond["cond_lhs"], 1.0)
        self.assertLess(cond["cond_lhs"], 10.0)

    def test_kick_clutch_kick_jacobian_symplectic(self) -> None:
        n = 6
        K = harness.build_K_a2(n)
        z = np.random.default_rng(0).normal(size=2 * n)
        J_unit = harness.kick_clutch_kick_jacobian(harness.omega_matrix(n, "unit"), 0.01, K, 1.0, z)
        self.assertTrue(harness.check_map_structure(J_unit)["is_symplectic_map"])
        J_skew = harness.kick_clutch_kick_jacobian(harness.omega_matrix(n, "skew", seed=0), 0.01, K, 1.0, z)
        self.assertFalse(harness.check_map_structure(J_skew)["is_symplectic_map"])


if __name__ == "__main__":
    unittest.main()
