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
        for k in ("idle_bytes", "peak_dynamic_bytes", "cache_hits", "non_timeout_frac", "migrator_orth_err"):
            self.assertIn(k, t)


if __name__ == "__main__":
    unittest.main()
