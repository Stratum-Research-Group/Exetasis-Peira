#!/usr/bin/env python3
"""Unit tests for manifold_v2.py."""
from __future__ import annotations

import math
import unittest

import numpy as np

from manifold_v1 import RollingIndexMigrator
from manifold_v2 import (
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    RecallGateV2,
    VersionedProvisionalMemoryV2,
    fit_replicate_whitener,
)


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


class TestManifoldV2(unittest.TestCase):
    def test_recall_gate_rejects_coupling_and_accepts_clean(self) -> None:
        rng = np.random.default_rng(11)
        d, K = 32, 32
        U, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        sv = np.array([1.2, 0.35], dtype=np.float32)
        X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
        R_clean = (0.01 * rng.normal(size=(K, d)) / math.sqrt(d)).astype(np.float32)
        R_coup = 0.30 * np.outer(X @ V[:, 1], U[:, 0]) + R_clean
        gate = RecallGateV2()
        ok_c, _ = gate.verify(U.astype(np.float32), sv, V.astype(np.float32), R_clean, X)
        ok_b, reason = gate.verify(U.astype(np.float32), sv, V.astype(np.float32), R_coup, X)
        self.assertTrue(ok_c)
        self.assertFalse(ok_b)
        self.assertEqual(reason, "interaction_matrix")

    def test_interruptible_rangefinder_unique_rows(self) -> None:
        rng = np.random.default_rng(22)
        d = 64
        U, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        D = U.astype(np.float32) @ V.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(200, d)).astype(np.float32))
        Y = X @ D.T
        rf = InterruptibleRangefinderV2(d=d, r=16)
        errs = [rf.step(X[t], Y[t])[1] for t in range(len(X))]
        self.assertLess(float(np.mean(errs[-20:])), 0.15)
        self.assertGreaterEqual(rf.fits, 1)

    def test_versioned_provisional_memory(self) -> None:
        rng = np.random.default_rng(33)
        init = _norm_rows(rng.normal(size=(5, 8)).astype(np.float32))
        pm = VersionedProvisionalMemoryV2(init)
        p1 = init[0] + 0.5
        pm.stage(0, 1, p1)
        _, cands = pm.read(0)
        self.assertIsNotNone(cands)
        # Supersede with newer version 2; resolving stale version 1 must be ignored
        pm.stage(0, 2, init[0] + 0.8)
        ok_stale = pm.resolve_versioned(0, 1, True, p1, saved_cands=cands, indep_target=p1)
        self.assertFalse(ok_stale)
        self.assertEqual(pm.unresolved_versions, 1)
        ok_fresh = pm.resolve_versioned(0, 2, True, init[0] + 0.8, saved_cands=cands, indep_target=init[0] + 0.8)
        self.assertTrue(ok_fresh)
        self.assertEqual(pm.updates, 1)

    def test_whitener_shape_and_snapshot_store(self) -> None:
        rng = np.random.default_rng(44)
        rep = rng.normal(size=(128, 16))
        W = fit_replicate_whitener(rep, shrinkage=0.03)
        self.assertEqual(W.shape, (16, 16))
        X = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=20)
        mask = np.zeros(60, dtype=bool); mask[:30] = True
        store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), mask)
        v0, s0 = store.snapshot_and_score(Y[:4])
        self.assertEqual(v0, 0)
        v1 = store.publish_batch(np.array([0, 1]), Y[:2])
        self.assertEqual(v1, 1)
        v_after, s1 = store.snapshot_and_score(Y[:4])
        self.assertEqual(v_after, 1)
        self.assertEqual(s0.shape, s1.shape)


if __name__ == "__main__":
    unittest.main()
