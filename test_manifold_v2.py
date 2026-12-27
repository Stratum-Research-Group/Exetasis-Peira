#!/usr/bin/env python3
"""Unit tests for manifold_v2.py."""
from __future__ import annotations

import math
import unittest

import numpy as np

from manifold_v1 import RollingIndexMigrator
from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    PublicationJournal,
    RecallGateV2,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _student_t_upper_tail,
    _t_crit_alpha,
    canonical_request_hash,
    estimate_directional_group_corr,
    estimate_group_corr,
    estimate_update_gain,
    fit_replicate_whitener,
    grouped_T,
    input_dependent_T,
    pooled_T,
    verify_probe_only,
    verify_probe_only_interval_bound,
    verify_probe_only_minimax_corr,
    verify_write_with_coverage,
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
        self.assertTrue(pm.stage(0, 1, p1))
        _, cands = pm.read(0)
        self.assertIsNotNone(cands)
        # Supersede with newer version 2; resolving stale version 1 must be ignored
        self.assertTrue(pm.stage(0, 2, init[0] + 0.8))
        ok_stale = pm.resolve_versioned(0, 1, True, p1, saved_cands=cands, indep_target=p1)
        self.assertFalse(ok_stale)
        ok_fresh = pm.resolve_versioned(0, 2, True, init[0] + 0.8, saved_cands=cands, indep_target=init[0] + 0.8)
        self.assertTrue(ok_fresh)
        self.assertEqual(pm.updates, 1)

    def test_post_commit_stale_retry_and_mutation_isolation(self) -> None:
        # Exact bbf4cb6 repro: scalar memory 0 -> stage v2 (+1), commit -> 0.30;
        # stale v1 (-1) and retry v1 (-1) MUST be rejected, leaving 0.30!
        pm = VersionedProvisionalMemoryV2(np.array([[0.0]], dtype=np.float64))
        p2 = np.array([1.0], dtype=np.float64)
        self.assertTrue(pm.stage(0, 2, p2))
        p2[0] = 999.0  # mutate caller buffer after stage
        pred_after_mut, _ = pm.read(0)
        self.assertAlmostEqual(float(pred_after_mut[0]), pm.current_weight() * 1.0, places=12)

        self.assertTrue(pm.resolve_versioned(0, 2, True, np.array([1.0])))
        self.assertAlmostEqual(float(pm.mem[0, 0]), 0.30, places=12)
        # Stale stage and stale/duplicate resolve must all fail
        self.assertFalse(pm.stage(0, 1, np.array([-1.0])))
        self.assertFalse(pm.resolve_versioned(0, 1, True, np.array([-1.0])))
        self.assertFalse(pm.resolve_versioned(0, 1, True, np.array([-1.0])))
        self.assertFalse(pm.resolve_versioned(0, 2, True, np.array([5.0])))
        self.assertAlmostEqual(float(pm.mem[0, 0]), 0.30, places=12)

    def test_rangefinder_recycled_buffer_isolation(self) -> None:
        rng = np.random.default_rng(55)
        d = 32
        X = _norm_rows(rng.normal(size=(120, d)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(120, d)).astype(np.float32))
        rf_fresh = InterruptibleRangefinderV2(d=d, r=8)
        rf_recyc = InterruptibleRangefinderV2(d=d, r=8)
        bx = np.empty(d, dtype=np.float32)
        by = np.empty(d, dtype=np.float32)
        e_f, e_r = [], []
        for t in range(len(X)):
            e_f.append(rf_fresh.step(X[t], Y[t])[1])
            bx[:] = X[t]; by[:] = Y[t]
            e_r.append(rf_recyc.step(bx, by)[1])
        np.testing.assert_allclose(e_f, e_r, rtol=1e-6, atol=1e-6)

    def test_direct_accept_clears_older_stage(self) -> None:
        # Exact 7ae7400 repro: start at 0, stage v1=+1, directly accept v2=-1 ->
        # read(0) MUST be -0.30 (NOT -0.02375 from stale v1 stage!)
        pm = VersionedProvisionalMemoryV2(np.array([[0.0]], dtype=np.float64))
        self.assertTrue(pm.stage(0, 1, np.array([1.0])))
        self.assertTrue(pm.resolve_versioned(0, 2, True, np.array([-1.0])))
        self.assertAlmostEqual(float(pm.mem[0, 0]), -0.30, places=12)
        pred, cands = pm.read(0)
        self.assertAlmostEqual(float(pred[0]), -0.30, places=12)
        self.assertIsNone(cands)

    def test_direct_reject_clears_older_stage(self) -> None:
        # Exact 453e41d repro: start at [0,0], stage v1=[1,1], directly reject v2,
        # save/reload -> read(0) MUST be [0,0] (NOT [0.2125, 0.2125]!)
        import json
        pm = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64))
        self.assertTrue(pm.stage(0, 1, np.array([1.0, 1.0])))
        self.assertTrue(pm.resolve_versioned(0, 2, False, np.array([0.0, 0.0])))
        pm2 = VersionedProvisionalMemoryV2.load_state(json.loads(json.dumps(pm.save_state())))
        pred, cands = pm2.read(0)
        np.testing.assert_allclose(pred, [0.0, 0.0], atol=1e-12)
        self.assertIsNone(cands)
        self.assertNotIn(0, pm2.prov)

    def test_publish_batch_atomic_failure_leaves_version_intact(self) -> None:
        rng = np.random.default_rng(77)
        X = _norm_rows(rng.normal(size=(40, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(40, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=10)
        mask = np.ones(40, dtype=bool)
        store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), mask)
        v0, s0 = store.snapshot_and_score(Y[:2])
        with self.assertRaises(ValueError):
            store.publish_batch(np.array([0, 1]), np.zeros((3, 8), dtype=np.float32))
        with self.assertRaises(ValueError):
            store.publish_batch(np.array([0]), np.full((1, 8), np.nan, dtype=np.float32))
        with self.assertRaises(IndexError):
            store.publish_batch(np.array([99]), np.zeros((1, 8), dtype=np.float32))
        v_after, s_after = store.snapshot_and_score(Y[:2])
        self.assertEqual(v0, v_after)
        np.testing.assert_allclose(s0, s_after, atol=1e-7)

    def test_invalid_shape_does_not_consume_retry_id(self) -> None:
        # Exact 7ae7400 repro: 3-elem vector for 2-elem fact raises ValueError
        # without recording (0, 1) in seen_commit_ids, so valid retry succeeds!
        pm = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64))
        with self.assertRaises(ValueError):
            pm.resolve_versioned(0, 1, True, np.array([1.0, 2.0, 3.0]))
        self.assertNotIn((0, 1), pm.seen_commit_ids)
        self.assertTrue(pm.resolve_versioned(0, 1, True, np.array([1.0, 2.0])))
        np.testing.assert_allclose(pm.mem[0], [0.3, 0.6], atol=1e-12)

    def test_save_reload_preserves_version_guards(self) -> None:
        import json
        pm = VersionedProvisionalMemoryV2(np.zeros((2, 2), dtype=np.float64))
        self.assertTrue(pm.stage(0, 1, np.array([1.0, 1.0])))
        self.assertTrue(pm.resolve_versioned(0, 2, True, np.array([2.0, 0.0])))
        blob = json.dumps(pm.save_state())
        pm2 = VersionedProvisionalMemoryV2.load_state(json.loads(blob))
        np.testing.assert_allclose(pm2.mem, pm.mem)
        self.assertFalse(pm2.resolve_versioned(0, 1, True, np.array([-5.0, -5.0])))
        self.assertFalse(pm2.resolve_versioned(0, 2, True, np.array([-5.0, -5.0])))
        self.assertNotIn(0, pm2.prov)

    def test_whitener_shape_and_snapshot_store(self) -> None:
        from manifold_v2 import fit_pooled_whitener
        rng = np.random.default_rng(44)
        rep = rng.normal(size=(128, 16))
        W = fit_replicate_whitener(rep, shrinkage=0.03)
        Wp = fit_pooled_whitener(rep)
        self.assertEqual(W.shape, (16, 16))
        self.assertEqual(Wp.shape, (16, 16))
        np.testing.assert_allclose(Wp, Wp.T, atol=1e-5)

        X = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(60, 16)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=20)
        X_mig = mig.project_docs(X)
        mask = np.zeros(60, dtype=bool); mask[:30] = True
        store = ImmutableIndexStoreV2(mig, Y, X_mig, mask)
        v0, s0 = store.snapshot_and_score(Y[:4])
        # External mutation of caller's migrator & X_mig must NOT affect store scores!
        mig.mu_nat = 999.0
        X_mig[:] = 0.0
        v0b, s0b = store.snapshot_and_score(Y[:4])
        self.assertEqual(v0, v0b)
        np.testing.assert_allclose(s0, s0b, atol=1e-7)
        v1 = store.publish_batch(np.array([0, 1]), Y[:2])
        self.assertEqual(v1, 1)
        v_after, s1 = store.snapshot_and_score(Y[:4])
        self.assertEqual(v_after, 1)
        self.assertEqual(s0.shape, s1.shape)

    def test_snapshot_checkpoint_roundtrip(self) -> None:
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(88)
        X = _norm_rows(rng.normal(size=(50, 12)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(50, 12)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=15)
        mask = np.ones(50, dtype=bool); mask[:10] = False
        store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), mask)
        v1 = store.publish_batch(np.array([10, 11]), Y[10:12])
        _, s1 = store.snapshot_and_score(Y[:5])
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "store.npz"
            self.assertEqual(store.save_checkpoint(ckpt), v1)
            loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            vl, sl = loaded.snapshot_and_score(Y[:5])
            self.assertEqual(vl, v1)
            np.testing.assert_allclose(sl, s1, atol=1e-7)

    def test_rangefinder_scale_stability(self) -> None:
        # Regression for 9a2f375: ||x|| > sqrt(2/0.9) ~ 1.491 previously exploded!
        rng = np.random.default_rng(93)
        d = 32
        U, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 4)))
        D = U.astype(np.float32) @ V.astype(np.float32).T
        X_u = _norm_rows(rng.normal(size=(160, d)).astype(np.float32))
        Y_u = X_u @ D.T
        for sc in (0.5, 1.0, 2.0, 4.0):
            rf = InterruptibleRangefinderV2(d=d, r=8)
            errs = [rf.step(X_u[t] * sc, Y_u[t] * sc)[1] / sc for t in range(len(X_u))]
            self.assertTrue(all(math.isfinite(e) for e in errs))
            self.assertLess(float(np.mean(errs[-20:])), 0.30)

    def test_bounded_version_history(self) -> None:
        pm = VersionedProvisionalMemoryV2(np.zeros((4, 2), dtype=np.float64))
        for i in range(2000):
            fid = i % 4
            pm.resolve_versioned(fid, i + 1, False, np.array([1.0, 0.0]))
        self.assertLessEqual(len(pm.seen_commit_ids), 16)
        self.assertFalse(pm.resolve_versioned(0, 10, True, np.array([5.0, 5.0])))

    def test_concurrent_save_checkpoint_no_race(self) -> None:
        import tempfile, threading
        from pathlib import Path
        rng = np.random.default_rng(94)
        X = _norm_rows(rng.normal(size=(40, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(40, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=10)
        store = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(40, dtype=bool))
        errs: list[Exception] = []
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "shared.npz"
            def _save():
                for _ in range(10):
                    try:
                        store.save_checkpoint(ckpt)
                    except Exception as e:
                        errs.append(e)
            ts = [threading.Thread(target=_save) for _ in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(errs, [])
            loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            self.assertEqual(loaded._version, store._version)

    def test_input_dependent_T_scale_guard_floor(self) -> None:
        rng = np.random.default_rng(95)
        X = _norm_rows(rng.normal(size=(128, 64)))
        u = np.eye(64)[0]
        R = np.outer(X[:, 0], u)
        t_ref = input_dependent_T(R, X, u)
        self.assertGreater(t_ref, 1.0)
        self.assertAlmostEqual(input_dependent_T(1e-7 * R, X, u), t_ref, places=6)
        self.assertAlmostEqual(input_dependent_T(1e-10 * R, X, u), t_ref, places=6)
        self.assertEqual(input_dependent_T(0.0 * R, X, u), 0.0)

    def test_checkpoint_monotonic_no_rollback(self) -> None:
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(97)
        X = _norm_rows(rng.normal(size=(24, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(24, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=8)
        store_old = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(24, dtype=bool))
        store_new = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(24, dtype=bool))
        new_vec = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        v1 = store_new.publish_batch(np.array([0]), new_vec)
        self.assertEqual(v1, 1)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.npz"
            self.assertEqual(store_new.save_checkpoint(ckpt), 1)
            # Attempting to save stale v0 from another instance must NOT roll back disk
            self.assertEqual(store_old.save_checkpoint(ckpt), 1)
            loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            self.assertEqual(loaded._version, 1)
            Q = _norm_rows(rng.normal(size=(6, 8)).astype(np.float32))
            _, s_live = store_new.snapshot_and_score(Q)
            _, s_disk = loaded.snapshot_and_score(Q)
            self.assertEqual(float(np.max(np.abs(s_live - s_disk))), 0.0)

    def test_bounded_feedback_watermark_and_ooo(self) -> None:
        import json
        pm = VersionedProvisionalMemoryV2(np.zeros((4, 2), dtype=np.float64), max_feedback_lateness=32)
        prop = np.array([1.0, 0.0], dtype=np.float64)
        cands = np.vstack([w * prop for w in pm.grid_w])
        tgt = np.array([0.5, 0.0], dtype=np.float64)
        for i in range(10000):
            fid = i % 4
            vid = i // 4
            pm.resolve_versioned(fid, vid, False, prop, saved_cands=cands, indep_target=tgt)
        raw = json.dumps(pm.save_state())
        self.assertLess(len(raw), 4096)
        self.assertEqual(len(pm.seen_feedback_ids), 0)
        # Duplicate inside watermark must be ignored
        u_before = pm.updates
        self.assertFalse(pm.resolve_versioned(0, 10, False, prop, saved_cands=cands, indep_target=tgt))
        self.assertEqual(pm.updates, u_before)
        # Reload preserves watermark
        reloaded = VersionedProvisionalMemoryV2.load_state(json.loads(raw))
        self.assertFalse(reloaded.resolve_versioned(0, 10, False, prop, saved_cands=cands, indep_target=tgt))

    def test_equal_version_checkpoint_conflict_rejected(self) -> None:
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(98)
        X = _norm_rows(rng.normal(size=(24, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(24, 8)).astype(np.float32))
        Q = _norm_rows(rng.normal(size=(6, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=8)
        v_a = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        v_b = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        for first_idx, second_idx in ((0, 1), (1, 0)):
            sa = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(24, dtype=bool))
            sb = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(24, dtype=bool))
            sa.publish_batch(np.array([first_idx]), v_a)
            sb.publish_batch(np.array([second_idx]), v_b)
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / "ckpt.npz"
                self.assertEqual(sa.save_checkpoint(ckpt), 1)
                # Identical retry succeeds
                self.assertEqual(sa.save_checkpoint(ckpt), 1)
                # Divergent sibling at same version 1 raises ValueError
                with self.assertRaises(ValueError):
                    sb.save_checkpoint(ckpt)
                loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                _, s_a = sa.snapshot_and_score(Q)
                _, s_disk = loaded.snapshot_and_score(Q)
                self.assertEqual(float(np.max(np.abs(s_a - s_disk))), 0.0)

    def test_feedback_duplicate_vs_expired_late_counters(self) -> None:
        pm = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64), max_feedback_lateness=4)
        prop = np.array([1.0, 0.0], dtype=np.float64)
        cands = np.vstack([w * prop for w in pm.grid_w])
        tgt = np.array([0.5, 0.0], dtype=np.float64)
        self.assertTrue(pm.resolve_versioned(0, 0, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        # Immediate duplicate of contiguous vid=0 increments duplicate_feedback ONLY
        self.assertFalse(pm.resolve_versioned(0, 0, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        self.assertEqual(pm.duplicate_feedback, 1)
        self.assertEqual(pm.expired_late_feedback, 0)
        # Jump far ahead to force watermark past unseen vid=2
        self.assertTrue(pm.resolve_versioned(0, 20, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        self.assertFalse(pm.resolve_versioned(0, 2, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        self.assertEqual(pm.expired_late_feedback, 1)
        self.assertEqual(pm.duplicate_feedback, 1)

    def test_stale_branch_higher_version_rejected(self) -> None:
        # Exact 671733e repro: load A and B from v0; A edits row 0 & saves v1;
        # B edits row 1 (fails v1), then edits row 2..5 (v2..v5) -> ALL rejected!
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(99)
        X = _norm_rows(rng.normal(size=(16, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(16, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=6)
        v_a = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        v_b = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "branch.npz"
            base = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(16, dtype=bool))
            base.save_checkpoint(ckpt)
            sa = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            sb = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            sa.publish_batch(np.array([0]), v_a)
            self.assertEqual(sa.save_checkpoint(ckpt), 1)
            # B diverges and advances past A's version -> MUST raise ValueError
            sb.publish_batch(np.array([1]), v_b)
            with self.assertRaises(ValueError):
                sb.save_checkpoint(ckpt)
            for row in (2, 4, 5):
                sb.publish_batch(np.array([row]), v_b)
                with self.assertRaises(ValueError):
                    sb.save_checkpoint(ckpt)
            # Valid child edit from A succeeds
            sa.publish_batch(np.array([3]), v_a)
            self.assertEqual(sa.save_checkpoint(ckpt), 2)
            reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            self.assertEqual(reloaded._version, 2)
            np.testing.assert_array_equal(reloaded._Y[0], v_a[0])

    def test_feedback_gap_retry_classified_as_duplicate(self) -> None:
        # Exact 671733e repro: lateness=4, send 1, 2, 3, 4, 5, 5 (missing 0)
        pm = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64), max_feedback_lateness=4)
        prop = np.array([1.0, 0.0], dtype=np.float64)
        cands = np.vstack([w * prop for w in pm.grid_w])
        tgt = np.array([0.5, 0.0], dtype=np.float64)
        for vid in (1, 2, 3, 4, 5):
            self.assertTrue(pm.resolve_versioned(0, vid, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        self.assertFalse(pm.resolve_versioned(0, 5, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False))
        self.assertEqual(pm.duplicate_feedback, 1)
        self.assertEqual(pm.expired_late_feedback, 0)

    def test_pooled_T_basic_and_zero_guard(self) -> None:
        rng = np.random.default_rng(100)
        X = _norm_rows(rng.normal(size=(128, 32)))
        u = np.eye(32)[0]
        R = np.outer(X[:, 0], u)
        self.assertGreater(pooled_T(R, X), 1.0)
        self.assertAlmostEqual(pooled_T(1e-10 * R, X), pooled_T(R, X), places=6)
        self.assertEqual(pooled_T(0.0 * R, X), 0.0)

    def test_grouped_T_singletons_and_zero_guard(self) -> None:
        rng = np.random.default_rng(101)
        X = _norm_rows(rng.normal(size=(64, 16)))
        R = rng.normal(size=(64, 16))
        gids = np.arange(64)
        self.assertAlmostEqual(grouped_T(R, X, gids), pooled_T(R, X), places=12)
        self.assertEqual(grouped_T(0.0 * R, X, gids), 0.0)
        # Inconsistent merged inputs must raise ValueError
        X_bad = X.copy()
        X_bad[1] = -X_bad[0]
        g_bad = gids.copy()
        g_bad[1] = g_bad[0]
        with self.assertRaises(ValueError):
            grouped_T(R, X_bad, g_bad)

    def test_uninitialized_store_cannot_overwrite_existing_checkpoint(self) -> None:
        # Exact 87ad1f2 repro: two fresh stores (parent_digest=None);
        # A edits row 0 & saves v1; B edits rows 1 & 2 (v2) -> MUST raise ValueError!
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(102)
        X = _norm_rows(rng.normal(size=(16, 8)).astype(np.float32))
        Y = _norm_rows(rng.normal(size=(16, 8)).astype(np.float32))
        mig = RollingIndexMigrator().fit(X, Y, n_probe_q=6)
        v_a = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        v_b = _norm_rows(rng.normal(size=(1, 8)).astype(np.float32))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "fresh.npz"
            sa = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(16, dtype=bool))
            sb = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(16, dtype=bool))
            sa.publish_batch(np.array([0]), v_a)
            self.assertEqual(sa.save_checkpoint(ckpt), 1)
            sb.publish_batch(np.array([1]), v_b)
            sb.publish_batch(np.array([2]), v_b)
            with self.assertRaises(ValueError):
                sb.save_checkpoint(ckpt)
            reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            self.assertEqual(reloaded._version, 1)
            np.testing.assert_array_equal(reloaded._Y[0], v_a[0])

    def test_grouped_T_permutation_invariant_diameter(self) -> None:
        # Exact 2a682aa repro: unit vectors at 0, 8, 16 microradians with tol=1e-5
        import itertools
        angs = (0.0, 8e-6, 16e-6)
        vecs = np.array([[math.cos(a), math.sin(a), 0.0] for a in angs], dtype=np.float64)
        R = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float64)
        gids = np.zeros(3, dtype=np.int64)
        for perm in itertools.permutations((0, 1, 2)):
            with self.assertRaises(ValueError):
                grouped_T(R[list(perm)], vecs[list(perm)], gids, input_tol=1e-5)

    def test_estimate_update_gain_identity(self) -> None:
        m = np.array([1.0, 0.0, 0.0])
        y = np.array([0.0, 1.0, 0.0])
        delta = 0.3 * (y - m)
        exact = float(np.sum((m - y) ** 2) - np.sum((m + delta - y) ** 2))
        g_hat, se_g, ok = estimate_update_gain(m, delta, y, se_y=0.0, z_margin=1.645)
        self.assertAlmostEqual(g_hat, exact, places=12)
        self.assertEqual(se_g, 0.0)
        self.assertTrue(ok)
        _, _, ok_high_se = estimate_update_gain(m, delta, y, se_y=10.0, z_margin=1.645)
        self.assertFalse(ok_high_se)

    def test_verify_write_with_coverage_missing_direction(self) -> None:
        # Exact 288e3f1 repro: X = I[:15], Y = X, x = m = e_16, delta = -0.3*m
        # Must ABSTAIN with "insufficient_coverage" instead of accepting G_hat=+0.51!
        I16 = np.eye(16, dtype=np.float64)
        Xv = np.vstack([I16[:15], I16[:15]])  # nu = 30 - 15 = 15 > 0
        Yv = Xv.copy()
        x_miss = I16[15]
        ok_m, reason_m, _, _ = verify_write_with_coverage(x_miss, x_miss, -0.3 * x_miss, Xv, Yv)
        self.assertFalse(ok_m)
        self.assertEqual(reason_m, "insufficient_coverage")
        # Estimable direction e_1 inside the same rank-deficient design MUST be allowed
        x_ok = I16[0]
        m_bad = np.zeros(16, dtype=np.float64)
        ok_e, reason_e, g_e, _ = verify_write_with_coverage(x_ok, m_bad, 0.3 * x_ok, Xv, Yv)
        self.assertTrue(ok_e)
        self.assertEqual(reason_e, "ok")
        self.assertAlmostEqual(g_e, 0.51, places=12)

    def test_verify_write_rescaling_and_partial_bias(self) -> None:
        # Exact a581ed4 repro 1: square identity scaled by 1e-12 must still return insufficient_dof
        I16 = np.eye(16, dtype=np.float64)
        ok_s, r_s, _, _ = verify_write_with_coverage(I16[0], np.zeros(16), 0.3 * I16[0], 1e-12 * I16, 1e-12 * I16)
        self.assertFalse(ok_s)
        self.assertEqual(r_s, "insufficient_dof")
        # Exact a581ed4 repro 2: epsilon=0.0009 partial unobserved component rejected with L=1.0
        eps = 0.0009
        Xv = np.vstack([I16[:15], I16[:15]])
        Yv = Xv.copy()
        x = math.sqrt(1.0 - eps * eps) * I16[0] + eps * I16[15]
        ok_b, r_b, _, _ = verify_write_with_coverage(
            x, x, -0.3 * eps * I16[15], Xv, Yv, operator_norm_bound=1.0
        )
        self.assertFalse(ok_b)
        self.assertEqual(r_b, "coverage_bias")

    def test_verify_write_group_ids_and_bound_validation(self) -> None:
        rng = np.random.default_rng(105)
        X0 = _norm_rows(rng.normal(size=(20, 16)))
        Y1 = X0 + 0.05 * rng.normal(size=(20, 16))
        X_dup = np.vstack([X0, X0])
        Y_dup = np.vstack([Y1, Y1])
        gids = np.concatenate([np.arange(20), np.arange(20)])
        x = X0[0]
        m = np.zeros(16)
        delta = 0.3 * x
        # Grouped duplicates must agree with un-duplicated 20-row call
        r_single = verify_write_with_coverage(x, m, delta, X0, Y1, mode="directional")
        r_group = verify_write_with_coverage(x, m, delta, X_dup, Y_dup, mode="directional", group_ids=gids)
        self.assertEqual(r_single[0], r_group[0])
        self.assertAlmostEqual(r_single[2], r_group[2], places=12)
        self.assertAlmostEqual(r_single[3], r_group[3], places=12)
        # Negative or non-finite operator_norm_bound must raise ValueError
        with self.assertRaises(ValueError):
            verify_write_with_coverage(x, m, delta, X0, Y1, operator_norm_bound=-1.0)
        with self.assertRaises(ValueError):
            verify_write_with_coverage(x, m, delta, X0, Y1, operator_norm_bound=float("inf"))

    def test_exact_t_crit_alpha_tail_accuracy(self) -> None:
        # Exact aec3498 checks: P(T_16 > t) matches 0.05/K to < 1e-8
        for K, expected in ((1, 1.745884), (5, 2.583487), (20, 3.251993), (100, 4.014996)):
            alpha = 0.05 / K
            t_val = _t_crit_alpha(16, alpha)
            self.assertAlmostEqual(t_val, expected, places=5)
            self.assertLess(abs(_student_t_upper_tail(t_val, 16) - alpha), 1e-8)

    def test_large_nu_t_tail_and_probe_only_abstention(self) -> None:
        # At nu=16384, upper tail at normal z_95 matches ~0.05 to < 1e-4
        t_large = _t_crit_alpha(16384, 0.05)
        self.assertLess(abs(_student_t_upper_tail(t_large, 16384) - 0.05), 1e-9)
        self.assertAlmostEqual(t_large, 1.6449, places=3)
        # Single noisy probe MUST abstain
        x = np.eye(4)[0]
        ok1, r1, _, _ = verify_probe_only(x, np.zeros(4), 0.3 * x, x.reshape(1, 4), x.reshape(1, 4))
        self.assertFalse(ok1)
        self.assertEqual(r1, "insufficient_probe_dof")

    def test_estimate_group_corr_bounds(self) -> None:
        rng = np.random.default_rng(107)
        gids = np.repeat(np.arange(50), 4)
        base = rng.normal(size=(50, 8))
        Y_perf = np.repeat(base, 4, axis=0)
        self.assertGreater(estimate_group_corr(Y_perf, gids), 0.999)
        Y_ind = rng.normal(size=(200, 8))
        self.assertLess(estimate_group_corr(Y_ind, gids), 0.15)

    def test_verify_probe_only_partial_coverage_pair(self) -> None:
        # Exact e9ce389 repro: x=(1, 0.0009), m=0, delta=(0.3, 0), measure (1,0) x4
        x = np.array([1.0, 0.0009], dtype=np.float64)
        m = np.zeros(2, dtype=np.float64)
        delta = np.array([0.3, 0.0], dtype=np.float64)
        Xp = np.repeat(np.array([[1.0, 0.0]], dtype=np.float64), 4, axis=0)
        Yp = np.repeat(np.array([[0.1504, 0.0]], dtype=np.float64), 4, axis=0)
        ok_d, r_d, _, _ = verify_probe_only(x, m, delta, Xp, Yp)
        self.assertFalse(ok_d)
        self.assertEqual(r_d, "insufficient_coverage")
        # Adding one exact row on the second axis resolves D_- (reject) vs D_+ (accept)
        Xp2 = np.vstack([Xp, [[0.0, 1.0]]])
        Yp_minus = np.vstack([Yp, [[-1.0, 0.0]]])
        Yp_plus = np.vstack([Yp, [[+1.0, 0.0]]])
        self.assertFalse(verify_probe_only(x, m, delta, Xp2, Yp_minus)[0])
        self.assertTrue(verify_probe_only(x, m, delta, Xp2, Yp_plus)[0])

    def test_directional_icc_and_risk_budget_ledger(self) -> None:
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(108)
        gids = np.repeat(np.arange(50), 4)
        # Only coord 0 correlated (rho=0.9); coords 1..15 pure independent noise
        sh = math.sqrt(0.9) * rng.normal(size=(50, 1))
        y0 = np.repeat(sh, 4, axis=0) + math.sqrt(0.1) * rng.normal(size=(200, 1))
        Y = np.hstack([y0, rng.normal(size=(200, 15))])
        rho_pool = estimate_group_corr(Y, gids)
        rho_dir = estimate_directional_group_corr(Y, gids, np.eye(16)[0])
        self.assertLess(rho_pool, 0.15)
        self.assertGreater(rho_dir, 0.75)
        # Crash/restart idempotency & monotonicity
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.db"
            l1 = RiskBudgetLedger(p, session_id="s1", total_budget=0.05)
            j1, a1 = l1.reserve("d1", split_k=20)
            self.assertEqual((j1, a1), (1, 0.025 / 20))
            # Family allocation accounted in full (0.025), NOT 0.00125
            self.assertAlmostEqual(l1.total_spent, 0.025, places=15)
            # Identical retry returns same (j, alpha); conflicting split_k raises
            self.assertEqual(l1.reserve("d1", split_k=20), (j1, a1))
            with self.assertRaises(ValueError):
                l1.reserve("d1", split_k=1)
            # Separate instance opened BEFORE l1 commits gets distinct index 2
            l2 = RiskBudgetLedger(p, session_id="s1", total_budget=0.05)
            j2, _ = l2.reserve("d2")
            self.assertEqual(j2, 2)
            # Simulated failed commit MUST leave zero phantom reservation
            orig_commit = l2._commit_tx
            def _boom(_conn):
                raise IOError("disk full")
            l2._commit_tx = _boom
            with self.assertRaises(IOError):
                l2.reserve("d_fail")
            l2._commit_tx = orig_commit
            self.assertNotIn("d_fail", l2.reservations)
            # Next valid reserve still gets 3 (no skipped/phantom allocation)
            self.assertEqual(l2.reserve("d3")[0], 3)
            # Session/budget mismatch rejected
            with self.assertRaises(ValueError):
                RiskBudgetLedger(p, session_id="other", total_budget=0.05)
            self.assertLessEqual(l2.total_spent, 0.05)

    def test_verify_probe_only_batch_ids(self) -> None:
        rng = np.random.default_rng(109)
        x = np.eye(4)[0]
        m = np.zeros(4)
        delta = 0.3 * x
        Xp = np.repeat(x.reshape(1, 4), 8, axis=0)
        bids = np.repeat(np.arange(4), 2)
        Yp = 0.15 * Xp + 0.02 * rng.normal(size=(8, 4))
        ok_b, _, g_b, se_b = verify_probe_only(x, m, delta, Xp, Yp, batch_ids=bids)
        self.assertIsInstance(ok_b, bool)
        self.assertGreater(se_b, 0.0)
        # Single batch collapses to 1 row -> MUST abstain
        ok_1, r_1, _, _ = verify_probe_only(x, m, delta, Xp, Yp, batch_ids=np.zeros(8, dtype=int))
        self.assertFalse(ok_1)
        self.assertEqual(r_1, "insufficient_probe_dof")

    def test_ledger_strict_split_int_and_payload_hash(self) -> None:
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            led = RiskBudgetLedger(Path(td) / "strict.db", session_id="s", total_budget=0.05)
            for bad in (1.5, True, False, 0, -2):
                with self.assertRaises(ValueError):
                    led.reserve("bad", split_k=bad)  # type: ignore[arg-type]
            j1, a1 = led.reserve("d1", split_k=2, payload_hash="abc123")
            self.assertEqual(led.reserve("d1", split_k=2, payload_hash="abc123"), (j1, a1))
            with self.assertRaises(ValueError):
                led.reserve("d1", split_k=2, payload_hash="different_payload")

    def test_verify_write_enforces_alpha_allowance(self) -> None:
        # Constructed t-statistic ~2.0 at nu=16: passes alpha=0.05 (t=1.746),
        # MUST fail tighter ledger alpha=0.025 (t=2.120)!
        rng = np.random.default_rng(112)
        d, n = 16, 32
        Xv = _norm_rows(rng.normal(size=(n, d)))
        x = _norm_rows(rng.normal(size=(1, d)))[0]
        m = np.zeros(d)
        delta = 0.3 * x
        # Construct deterministic residual with exact known norm
        U, _, Vt = np.linalg.svd(Xv, full_matrices=False)
        h = x @ ((Vt.T / np.linalg.svd(Xv, compute_uv=False)[None, :]) @ U.T)
        h_norm = float(np.linalg.norm(h))
        # Find orthogonal residual direction u_perp
        w = rng.normal(size=n)
        w -= U @ (U.T @ w)
        w /= np.linalg.norm(w)
        # Set g_hat = 2.0 * se_g by adjusting y_hat along delta
        se_target = 0.05
        e_norm = se_target * math.sqrt(n - d) / (2.0 * h_norm * float(np.linalg.norm(delta)))
        E = np.outer(w, delta / float(np.linalg.norm(delta)) * e_norm)
        y_hat = (2.0 * se_target + float(np.dot(delta, delta))) * (delta / (2.0 * float(np.dot(delta, delta))))
        # Construct Yv whose projection onto U gives y_hat at x and residual E
        M_fit = np.outer(y_hat, x) / float(np.dot(x, x))
        Yv = Xv @ M_fit.T + E
        ok_loose, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, mode="directional", alpha=0.05)
        ok_tight, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, mode="directional", alpha=0.025)
        self.assertTrue(ok_loose)
        self.assertFalse(ok_tight)
        # Explicit weaker t_margin=1.746 MUST NOT weaken a stricter alpha=0.00008333!
        ok_override, _, _, _ = verify_write_with_coverage(
            x, m, delta, Xv, Yv, t_margin=1.746, mode="directional", alpha=0.00008333
        )
        self.assertFalse(ok_override)

    def test_verify_probe_only_minimax_corr_catches_interior(self) -> None:
        # Smoke & API check on 7 unequal rotated batches
        rng = np.random.default_rng(113)
        sizes = [1, 2, 3, 4, 8, 16, 32]
        Q, _ = np.linalg.qr(rng.normal(size=(7, 2)))
        X_rows = np.vstack([np.repeat(Q[k : k + 1], sz, axis=0) for k, sz in enumerate(sizes)])
        bids = np.concatenate([np.full(sz, k, dtype=np.int64) for k, sz in enumerate(sizes)])
        x = Q[0]
        Y_rows = 0.15 * X_rows + 0.02 * rng.normal(size=X_rows.shape)
        ok_mm, worst_r, worst_m = verify_probe_only_minimax_corr(
            x, np.zeros(2), 0.3 * x, X_rows, Y_rows, bids
        )
        self.assertIsInstance(ok_mm, bool)
        self.assertGreaterEqual(worst_r, 0.0)
        self.assertLessEqual(worst_r, 1.0)
        self.assertTrue(math.isfinite(worst_m))

    def test_verify_probe_only_minimax_zero_padding_invariant(self) -> None:
        # Exact fb36530 repro: adding 5 unused zero columns MUST yield identical
        # decision AND identical margin (uses retained rank, NOT input width!).
        rng = np.random.default_rng(114)
        X1 = np.ones((7, 1), dtype=np.float64)
        bids = np.arange(7, dtype=np.int64)
        Y1 = 0.30 * np.ones((7, 1), dtype=np.float64) + 0.05 * rng.normal(size=(7, 1))
        x1 = np.array([1.0], dtype=np.float64)
        m1 = np.array([0.0], dtype=np.float64)
        d1 = np.array([0.3], dtype=np.float64)

        X6 = np.hstack([X1, np.zeros((7, 5), dtype=np.float64)])
        Y6 = np.hstack([Y1, np.zeros((7, 5), dtype=np.float64)])
        x6 = np.concatenate([x1, np.zeros(5)])
        m6 = np.zeros(6)
        d6 = np.concatenate([d1, np.zeros(5)])

        ok1, r1, mg1 = verify_probe_only_minimax_corr(x1, m1, d1, X1, Y1, bids)
        ok6, r6, mg6 = verify_probe_only_minimax_corr(x6, m6, d6, X6, Y6, bids)
        self.assertEqual(ok1, ok6)
        self.assertAlmostEqual(r1, r6, places=10)
        self.assertAlmostEqual(mg1, mg6, places=12)

    def test_verify_probe_only_interval_bound_catches_narrow_dip(self) -> None:
        # Exact 8484e76 counterexample: default 101-pt grid accepts at rho=1.0,
        # while direct evaluation at rho=0.002 rejects.
        sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
        ids = np.arange(7).repeat(sizes)
        X = np.array([
            [-0.2843378943407018, -0.4636814543779446],
            [0.5675192466981325, 0.19116927557255728],
            [0.15978522780023102, -0.19832052689309898],
            [-0.2209270895342556, 0.8270056719843382],
            [0.5030724341259835, -0.07262800890495873],
            [-0.46933447281081064, 0.0412963497339447],
            [0.22220946696706714, 0.13492289606566943],
        ], dtype=np.float64)
        y = np.array([
            -0.07056431641598762,
            0.09818757390339868,
            0.053310279992583115,
            -0.00725525669423762,
            0.13254141069931752,
            -0.0758916620894828,
            0.04305490029399702,
        ], dtype=np.float64)[:, None]
        x = np.array([1.0, 0.0], dtype=np.float64)
        m = np.zeros(1, dtype=np.float64)
        delta = np.array([0.3], dtype=np.float64)

        ok_mm, _, _ = verify_probe_only_minimax_corr(x, m, delta, X[ids], y[ids], ids)
        self.assertTrue(ok_mm)
        decision, worst_r, evals, bound = verify_probe_only_interval_bound(
            x, m, delta, X[ids], y[ids], ids
        )
        self.assertEqual(decision, "reject")
        self.assertLessEqual(bound, 0.0)
        self.assertGreaterEqual(worst_r, 0.0)
        self.assertLessEqual(worst_r, 1.0)
        self.assertLessEqual(evals, 20)

    def test_verify_probe_only_interval_bound_zero_padding_invariant(self) -> None:
        rng = np.random.default_rng(115)
        X1 = np.ones((7, 1), dtype=np.float64)
        bids = np.arange(7, dtype=np.int64)
        Y1 = 0.30 * np.ones((7, 1), dtype=np.float64) + 0.02 * rng.normal(size=(7, 1))
        x1 = np.array([1.0], dtype=np.float64)
        m1 = np.array([0.0], dtype=np.float64)
        d1 = np.array([0.3], dtype=np.float64)

        X6 = np.hstack([X1, np.zeros((7, 5), dtype=np.float64)])
        Y6 = np.hstack([Y1, np.zeros((7, 5), dtype=np.float64)])
        x6 = np.concatenate([x1, np.zeros(5)])
        m6 = np.zeros(6)
        d6 = np.concatenate([d1, np.zeros(5)])

        dec1, r1, e1, b1 = verify_probe_only_interval_bound(x1, m1, d1, X1, Y1, bids)
        dec6, r6, e6, b6 = verify_probe_only_interval_bound(x6, m6, d6, X6, Y6, bids)
        self.assertEqual(dec1, dec6)
        self.assertEqual(e1, e6)
        self.assertAlmostEqual(r1, r6, places=12)
        self.assertAlmostEqual(b1, b6, places=12)

    def test_verify_probe_only_interval_bound_defers_on_coverage_and_budget(self) -> None:
        X = np.array([[1.0, 0.0]] * 7, dtype=np.float64)
        Y = np.full((7, 1), 0.3, dtype=np.float64)
        bids = np.arange(7, dtype=np.int64)
        dec_cov, _, _, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.1]), np.zeros(1), np.array([0.3]), X, Y, bids
        )
        self.assertEqual(dec_cov, "defer")
        # Budget of 1 eval cannot certify an interval with two endpoints
        sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
        ids = np.arange(7).repeat(sizes)
        rng = np.random.default_rng(1152)
        Xr, _ = np.linalg.qr(rng.normal(size=(7, 2)))
        Yr = (0.25 * Xr[:, 0])[:, None]
        dec_bud, _, ev, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.0]), np.zeros(1), np.array([0.3]), Xr[ids], Yr[ids], ids, max_evals=1
        )
        self.assertEqual(dec_bud, "defer")
        self.assertEqual(ev, 1)

    def test_verify_probe_only_interval_bound_tight_mode(self) -> None:
        sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
        ids = np.arange(7).repeat(sizes)
        X = np.array([
            [-0.2843378943407018, -0.4636814543779446],
            [0.5675192466981325, 0.19116927557255728],
            [0.15978522780023102, -0.19832052689309898],
            [-0.2209270895342556, 0.8270056719843382],
            [0.5030724341259835, -0.07262800890495873],
            [-0.46933447281081064, 0.0412963497339447],
            [0.22220946696706714, 0.13492289606566943],
        ], dtype=np.float64)
        y = np.array([
            -0.07056431641598762,
            0.09818757390339868,
            0.053310279992583115,
            -0.00725525669423762,
            0.13254141069931752,
            -0.0758916620894828,
            0.04305490029399702,
        ], dtype=np.float64)[:, None]
        x = np.array([1.0, 0.0], dtype=np.float64)
        d_orig, _, ev_orig, _ = verify_probe_only_interval_bound(
            x, np.zeros(1), np.array([0.3]), X[ids], y[ids], ids, tight_bound=False
        )
        d_tight, _, ev_tight, _ = verify_probe_only_interval_bound(
            x, np.zeros(1), np.array([0.3]), X[ids], y[ids], ids, tight_bound=True
        )
        d_two, _, ev_two, _ = verify_probe_only_interval_bound(
            x, np.zeros(1), np.array([0.3]), X[ids], y[ids], ids, tight_bound=True, two_sided_bound=True
        )
        self.assertEqual(d_orig, "reject")
        self.assertEqual(d_tight, "reject")
        self.assertEqual(d_two, "reject")
        self.assertLessEqual(ev_tight, ev_orig)
        self.assertLessEqual(ev_two, ev_tight)

    def test_publish_batch_idempotent_persists_across_reload(self) -> None:
        import tempfile
        from pathlib import Path

        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        z = np.zeros((4, 3), dtype=np.float32)
        store = ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(4, dtype=bool))
        v1, dup1 = store.publish_batch_idempotent(
            np.array([0], dtype=np.int64),
            np.array([[0.3, 0.0, 0.0]], dtype=np.float32),
            idempotency_key="s1:doc_0",
            payload_hash="abc123",
        )
        self.assertEqual(v1, 1)
        self.assertFalse(dup1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "idx.npz"
            store.save_checkpoint(p)
            reloaded = ImmutableIndexStoreV2.load_checkpoint(p)
            v2, dup2 = reloaded.publish_batch_idempotent(
                np.array([0], dtype=np.int64),
                np.array([[0.3, 0.0, 0.0]], dtype=np.float32),
                idempotency_key="s1:doc_0",
                payload_hash="abc123",
            )
            self.assertEqual(v2, 1)
            self.assertTrue(dup2)
            self.assertEqual(reloaded._version, 1)
            with self.assertRaises(ValueError):
                reloaded.publish_batch_idempotent(
                    np.array([0], dtype=np.int64),
                    np.array([[0.9, 0.0, 0.0]], dtype=np.float32),
                    idempotency_key="s1:doc_0",
                    payload_hash="DIFFERENT",
                )

    def test_equal_array_different_key_checkpoint_conflict(self) -> None:
        # Exact 6d785b9 reproducer: identical arrays under distinct keys A vs B
        # from the same parent MUST conflict instead of silently dropping key B.
        import tempfile
        from pathlib import Path

        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        z = np.zeros((4, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "branches.npz"
            ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(4, dtype=bool)).save_checkpoint(p)
            a = ImmutableIndexStoreV2.load_checkpoint(p)
            b = ImmutableIndexStoreV2.load_checkpoint(p)
            a.publish_batch_idempotent(np.array([0]), np.ones((1, 3), dtype=np.float32), "A", "hA")
            b.publish_batch_idempotent(np.array([0]), np.ones((1, 3), dtype=np.float32), "B", "hB")
            self.assertEqual(a.save_checkpoint(p), 1)
            with self.assertRaises(ValueError):
                b.save_checkpoint(p)
            reloaded = ImmutableIndexStoreV2.load_checkpoint(p)
            self.assertEqual(sorted(reloaded._committed_keys), ["A"])

    def test_publication_journal_dedup_and_conflict(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            j = PublicationJournal(Path(td) / "pub.db", session_id="s1")
            rec = {"idempotency_key": "s1:doc_0", "ver": 1}
            ins1, r1 = j.record_once("s1:doc_0", "doc_0", 0, 1, 1, "h1", rec)
            ins2, r2 = j.record_once("s1:doc_0", "doc_0", 0, 1, 1, "h1", rec)
            self.assertTrue(ins1)
            self.assertFalse(ins2)
            self.assertEqual(r1, r2)
            self.assertEqual(len(j.list_records()), 1)
            with self.assertRaises(ValueError):
                j.record_once("s1:doc_0", "doc_0", 0, 1, 1, "CONFLICT", rec)

    def test_decision_store_and_canonical_request_hash(self) -> None:
        import tempfile
        from pathlib import Path

        X = np.eye(2, dtype=np.float64)
        Y = 0.5 * X
        bids = np.array([0, 1], dtype=np.int64)
        p = np.array([1.0, 0.0], dtype=np.float64)
        t = np.array([0.3, 0.0], dtype=np.float64)
        h0 = canonical_request_hash("s1", "u1", 0, 1, p, X, Y, bids, p, "pol_v1")
        # Changing any field changes the canonical hash
        self.assertNotEqual(h0, canonical_request_hash("s1", "u1", 1, 1, p, X, Y, bids, p, "pol_v1"))
        self.assertNotEqual(h0, canonical_request_hash("s1", "u1", 0, 2, p, X, Y, bids, p, "pol_v1"))
        self.assertNotEqual(h0, canonical_request_hash("s1", "u1", 0, 1, p, X, Y, bids, p, "pol_v2"))
        self.assertNotEqual(h0, canonical_request_hash("s1", "u1", 0, 1, 2.0 * p, X, Y, bids, p, "pol_v1"))

        with tempfile.TemporaryDirectory() as td:
            ds = DecisionStore(Path(td) / "dec.db", session_id="s1")
            rec1 = ds.put_decision("u1", h0, 0, 1, "accept", 0.025, 2, p, t)
            self.assertEqual(rec1["status"], "pending_apply")
            self.assertEqual(len(ds.list_pending()), 1)
            # Identical retry returns saved decision without conflict
            rec2 = ds.put_decision("u1", h0, 0, 1, "accept", 0.025, 2, p, t)
            self.assertEqual(rec1, rec2)
            # Conflicting hash raises ValueError
            with self.assertRaises(ValueError):
                ds.put_decision("u1", "DIFFERENT_HASH", 0, 1, "accept", 0.025, 2, p, t)
            ds.mark_committed("u1", 1)
            self.assertEqual(len(ds.list_pending()), 0)
            self.assertEqual(ds.get("u1")["version"], 1)

    def test_interval_bound_missing_direction_and_resumable_state(self) -> None:
        # Exact 22d6629 W_+/- = 0.8*I +/- e_4 e_1^T counterexample:
        # unobserved x = e_1 + e_4 MUST defer, covered control x = e_1 accepts.
        X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        X[:, 3] = 0.0
        ids = np.repeat(np.arange(8), 2)
        dec_amb, _, _, _, st_amb = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, 0.8 * X, ids, alpha=0.025, two_sided_bound=True, return_state=True,
        )
        self.assertEqual(dec_amb, "defer")
        self.assertIsNone(st_amb)
        # Covered control with max_evals=1 resumes cleanly in exactly 2 calls
        d1, _, e1, _, st1 = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, 0.8 * X, ids, alpha=0.025, max_evals=1, two_sided_bound=True, return_state=True,
        )
        self.assertEqual(d1, "defer")
        self.assertEqual(e1, 1)
        d2, _, e2, _, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, 0.8 * X, ids, alpha=0.025, max_evals=1, two_sided_bound=True, state=st1, return_state=True,
        )
        self.assertEqual(d2, "accept")
        self.assertEqual(e2, 2)

    def test_interval_bound_rank_change_and_empty_queue_never_accept(self) -> None:
        # Exact 72c648f reproducer: (16, 2e-10) changes rank at rho=0.0;
        # MUST return state=None and NEVER accept on retry or empty queue.
        ids = np.repeat(np.arange(3), [16, 1, 1])
        X = np.array([[1.0, 0.0], [0.0, 2e-10], [0.0, 0.0]], dtype=np.float64)[ids]
        Y = np.zeros((len(ids), 4), dtype=np.float64)
        dec, _, _, _, st = verify_probe_only_interval_bound(
            np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Y, ids, alpha=0.025, two_sided_bound=True, return_state=True,
        )
        self.assertEqual(dec, "defer")
        self.assertIsNone(st)
        # Caller supplying a corrupted/empty pending queue MUST defer, never accept!
        bad_state = {"cache": {}, "pending": [], "worst_rho": 0.0, "worst_bound": None}
        dec_bad, _, _, _, st_bad = verify_probe_only_interval_bound(
            np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Y, ids, alpha=0.025, two_sided_bound=True, state=bad_state, return_state=True,
        )
        self.assertEqual(dec_bad, "defer")
        self.assertIsNone(st_bad)
        # Both controls MUST reject
        for count, eps in ((1, 2e-10), (16, 1e-8)):
            ic = np.repeat(np.arange(3), [count, 1, 1])
            Xc = np.array([[1.0, 0.0], [0.0, eps], [0.0, 0.0]], dtype=np.float64)[ic]
            Yc = np.zeros((len(ic), 4), dtype=np.float64)
            dc, _, _, _ = verify_probe_only_interval_bound(
                np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
                Xc, Yc, ic, alpha=0.025, two_sided_bound=True,
            )
            self.assertEqual(dc, "reject")

    def test_interval_bound_shortened_queue_reconstructs_full_coverage(self) -> None:
        # Exact 70ec04d reproducer: shortening saved pending queue to [0, 1/64]
        # or [0, 0] MUST still reject by reconstructing [rho_lo, rho_hi].
        ids = np.repeat(np.arange(9), [128] + [1] * 8)
        X = np.ones((len(ids), 1), dtype=np.float64)
        Y = np.zeros((len(ids), 4), dtype=np.float64)
        Y[ids == 0, 0] = 0.8
        d1, _, _, _, st = verify_probe_only_interval_bound(
            np.array([1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Y, ids, alpha=0.025, max_evals=1, two_sided_bound=True, return_state=True,
        )
        self.assertEqual(d1, "defer")
        self.assertIsNotNone(st)
        for bad_pending in ([[0.0, 0.015625]], [[0.0, 0.0]]):
            tampered = dict(st)
            tampered["pending"] = bad_pending
            dec, _, _, _, _ = verify_probe_only_interval_bound(
                np.array([1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
                X, Y, ids, alpha=0.025, max_evals=1000, two_sided_bound=True,
                state=tampered, return_state=True,
            )
            self.assertEqual(dec, "reject")
        # Positive control (all 0.8) MUST still accept
        Yp = np.zeros_like(Y)
        Yp[:, 0] = 0.8
        _, _, _, _, stp = verify_probe_only_interval_bound(
            np.array([1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Yp, ids, alpha=0.025, max_evals=1, two_sided_bound=True, return_state=True,
        )
        dp, _, _, _, _ = verify_probe_only_interval_bound(
            np.array([1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X, Yp, ids, alpha=0.025, max_evals=1000, two_sided_bound=True,
            state=stp, return_state=True,
        )
        self.assertEqual(dp, "accept")

    def test_interval_bound_rejects_mismatched_cached_state(self) -> None:
        # Exact 31fbbe3 round126_endpoint.py reproducer: reusing saved endpoint
        # state after changing underlying evidence MUST discard stale state and
        # match clean verification (never accept when clean rejects).
        ids = np.repeat(np.arange(9), [128] + [1] * 8)
        X = np.ones((len(ids), 1), dtype=np.float64)
        y = np.full_like(X, 0.8)

        def _v(Y_in, st=None, cap=1000):
            return verify_probe_only_interval_bound(
                np.ones(1), np.zeros(1), np.array([0.3]), X, Y_in, ids,
                alpha=0.025, max_evals=cap, two_sided_bound=True, state=st, return_state=True,
            )

        old = _v(y, cap=1)
        self.assertEqual(old[0], "defer")
        self.assertIsNotNone(old[-1])
        self.assertIn("state_hash", old[-1])
        for a in (0.0, 0.05, 0.1, 0.2, 0.8):
            new = y.copy()
            new[ids == 0] = a
            clean = _v(new)
            reused = _v(new, old[-1])
            self.assertEqual(reused[0], clean[0], msg=f"a={a}: reused={reused[:4]} clean={clean[:4]}")
        # Legitimate cap-1 resume on unchanged evidence still reuses cache and accepts
        resumed = _v(y, old[-1], cap=1000)
        self.assertEqual(resumed[0], "accept")

    def test_load_checkpoint_concurrent_with_save_zero_errors(self) -> None:
        import tempfile
        import threading
        from pathlib import Path

        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        z = np.zeros((16, 4), dtype=np.float32)
        q = np.eye(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "idx.npz"
            store = ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(16, dtype=bool))
            store.save_checkpoint(ckpt)
            stop = threading.Event()
            errs: list[str] = []
            reads = [0]

            def _reader():
                while not stop.is_set():
                    try:
                        s = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                        ver, _ = s.snapshot_and_score(q, calibrated=False)
                        assert 0 <= ver <= 16
                        reads[0] += 1
                    except Exception as ex:
                        errs.append(f"{type(ex).__name__}: {ex}")

            rt = threading.Thread(target=_reader, daemon=True)
            rt.start()
            for i in range(16):
                store.publish_batch(np.array([i]), np.full((1, 4), 0.3, dtype=np.float32))
                store.save_checkpoint(ckpt)
            stop.set()
            rt.join(timeout=5)
            self.assertEqual(errs, [])
            self.assertGreater(reads[0], 0)


if __name__ == "__main__":
    unittest.main()
