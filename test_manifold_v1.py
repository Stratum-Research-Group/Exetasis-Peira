#!/usr/bin/env python3
"""Unit tests for manifold_v1.py covering all 5 integrated mechanisms."""
from __future__ import annotations

import math
import unittest

import numpy as np

from manifold_v1 import (
    AdaptiveManifoldOperator,
    ManifoldV1,
    RollingIndexMigrator,
    TokenBucketAuditor,
)


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


class TestManifoldV1(unittest.TestCase):
    def test_scale_invariant_leverage_readiness(self) -> None:
        d = 32
        rng = np.random.default_rng(101)
        F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
        U, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        Dt = (U.astype(np.float32) * np.linspace(1.2, 0.4, 4).astype(np.float32)) @ V.astype(np.float32).T
        X_unit = _norm_rows(rng.normal(size=(260, d)).astype(np.float32))
        Y_unit = X_unit @ (F0 + Dt).T + (0.01 * rng.normal(size=(260, d)).astype(np.float32) / math.sqrt(d))

        norm_errs = []
        non_to = []
        for sc in (0.10, 1.00, 4.00):
            op = AdaptiveManifoldOperator(F0=F0, seed=78001)
            errs = [op.step(X_unit[t] * sc, Y_unit[t] * sc)[1] / sc for t in range(len(X_unit))]
            norm_errs.append(float(np.mean(errs)))
            self.assertIsNone(op.F_temp)
            self.assertIsNone(op.P_temp)
            tot = op.promotions_by_leverage + op.promotions_by_timeout
            self.assertGreaterEqual(tot, 1)
            non_to.append(op.promotions_by_leverage / tot)

        self.assertAlmostEqual(norm_errs[0], norm_errs[1], delta=1e-4)
        self.assertAlmostEqual(norm_errs[1], norm_errs[2], delta=1e-4)
        self.assertTrue(all(f == 1.0 for f in non_to))

    def test_semi_orthogonal_migrator_unequal_dims(self) -> None:
        rng = np.random.default_rng(202)
        Q_true, _ = np.linalg.qr(rng.normal(size=(64, 32)))
        X = _norm_rows(rng.normal(size=(160, 32)).astype(np.float32))
        Y = _norm_rows((X @ Q_true.T).astype(np.float32))
        mig = RollingIndexMigrator().fit(X[:100], Y[:100], n_probe_q=20)
        self.assertLess(mig.orth_err, 1e-12)
        X_proj = mig.project_docs(X[100:])
        self.assertEqual(X_proj.shape, (60, 64))
        cos_diag = np.sum(X_proj * Y[100:], axis=1)
        self.assertGreater(float(np.mean(cos_diag)), 0.99)

        mask = np.zeros(60, dtype=bool)
        mask[:30] = True
        s = mig.score_mixed(Y[100:], Y[100:], X_proj, mask, calibrated=True)
        self.assertEqual(s.shape, (60, 60))

    def test_token_bucket_budget_enforced(self) -> None:
        rng = np.random.default_rng(303)
        aud = TokenBucketAuditor(budget=0.25, cap=10.0)
        for _ in range(100):
            obs = rng.normal(size=(12, 16))
            aud.observe(obs)
        # Budget * total + cap upper bound
        self.assertLessEqual(aud.used, int(math.ceil(0.25 * 100)) + 1)

    def test_facade_telemetry_keys(self) -> None:
        F0 = np.eye(16, dtype=np.float32)
        m = ManifoldV1(F0=F0)
        t = m.telemetry()
        for k in (
            "idle_bytes",
            "peak_dynamic_bytes",
            "peak_total_bytes",
            "byte_breakdown",
            "cache_hits",
            "non_timeout_frac",
            "migrator_orth_err",
        ):
            self.assertIn(k, t)
        bd = t["byte_breakdown"]
        self.assertEqual(bd["F0_bytes"], 16 * 16 * 4)
        self.assertGreaterEqual(t["peak_total_bytes"], bd["F0_bytes"] + bd["idle_dynamic_bytes"])

    def test_gapped_match_resets_pending(self) -> None:
        # Reviewer 7ae55da repro: zero base, e1 input, cached map -> 0.5 e1,
        # target multipliers [0.5, 0, 0, 0, 0, 0, 0.5]
        d = 4
        e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        F0 = np.zeros((d, d), dtype=np.float32)
        cu = np.array([[0.5], [0.0], [0.0], [0.0]], dtype=np.float32)
        cv = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float32)
        mults = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]

        op_fixed = AdaptiveManifoldOperator(F0=F0, wait_rel=0.096, trigger_rel=99.0, reset_pending_on_gap=True)
        op_fixed.cur_U = np.zeros((d, 1), dtype=np.float32)
        op_fixed.cur_V = np.zeros((d, 1), dtype=np.float32)
        op_fixed.cache = [(cu.copy(), cv.copy())]
        for mv in mults:
            op_fixed.step(e1, mv * e1)
        self.assertEqual(op_fixed.hits, 0)

        op_old = AdaptiveManifoldOperator(F0=F0, wait_rel=0.096, trigger_rel=99.0, reset_pending_on_gap=False)
        op_old.cur_U = np.zeros((d, 1), dtype=np.float32)
        op_old.cur_V = np.zeros((d, 1), dtype=np.float32)
        op_old.cache = [(cu.copy(), cv.copy())]
        for mv in mults:
            op_old.step(e1, mv * e1)
        self.assertEqual(op_old.hits, 1)

    def test_migrator_small_pool_and_atomic_refit(self) -> None:
        rng = np.random.default_rng(404)
        X = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=40)
        Q_saved = mig.Q.copy()
        mu_saved = mig.mu_nat

        # 32 and 40 pairs with default n_probe_q=40 must raise & preserve prior fit
        for n_bad in (32, 40):
            with self.assertRaises(ValueError):
                mig.fit(X[:n_bad], Y[:n_bad], n_probe_q=40)
            np.testing.assert_array_equal(mig.Q, Q_saved)
            self.assertEqual(mig.mu_nat, mu_saved)

        # Constant vectors must raise & preserve prior fit
        const_X = np.ones((50, 16), dtype=np.float32)
        with self.assertRaises(ValueError):
            mig.fit(const_X, Y[:50], n_probe_q=20)
        np.testing.assert_array_equal(mig.Q, Q_saved)

        # 41 pairs with n_probe_q=40 succeeds cleanly with finite scores
        mig41 = RollingIndexMigrator().fit(X[:41], Y[:41], n_probe_q=40)
        mask = np.zeros(41, dtype=bool)
        mask[:20] = True
        s = mig41.score_mixed(Y[:10], Y[:41], mig41.project_docs(X[:41]), mask, calibrated=True)
        self.assertTrue(np.all(np.isfinite(s)))

    def test_auditor_single_source_guard(self) -> None:
        rng = np.random.default_rng(505)
        aud_clean = TokenBucketAuditor(budget=0.25, cap=10.0)
        aud_dirty = TokenBucketAuditor(budget=0.25, cap=10.0)
        valid_obs = rng.normal(size=(12, 8))

        # Feed single-source group to dirty auditor: must return NaN & mutate nothing
        do_aud, _, _, sc = aud_dirty.observe(rng.normal(size=(1, 8)))
        self.assertFalse(do_aud)
        self.assertTrue(math.isnan(sc))
        self.assertEqual(aud_dirty.total, 0)
        self.assertEqual(aud_dirty.used, 0)
        self.assertEqual(len(aud_dirty.hist), 0)
        self.assertEqual(aud_dirty.tokens, 0.0)

        # Next valid observation must behave identically to clean control
        c_res = aud_clean.observe(valid_obs)
        d_res = aud_dirty.observe(valid_obs)
        self.assertEqual(c_res[0], d_res[0])
        self.assertAlmostEqual(c_res[3], d_res[3], places=12)


if __name__ == "__main__":
    unittest.main()
