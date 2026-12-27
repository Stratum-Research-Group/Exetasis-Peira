#!/usr/bin/env python3
"""
manifold_v2.py — Integrated v2 reference module incorporating the validated
Round 83–87 upgrades on top of manifold_v1.py:

  1. `RecallGateV2`: dimension-scaled unbiased S = d^2 * T (nomination sample
     excluded) + all-direction slope test + projected interaction matrix check
     (||B_hat||_2 < 0.175, cond(Z) <= 100) + optional replicate-difference
     regularized covariance whitener.
  2. `InterruptibleRangefinderV2`: O(dr) two-phase rangefinder learner with
     unique-row interruptible fair challenger (32-fit / 32-eval, zero duplicate
     rows, explicit buffer release).
  3. `VersionedProvisionalMemoryV2`: version-matched delayed audit resolution
     with causal Hedge blend over {0.00, 0.10, 0.25, 0.50} fed by unbiased
     random-sample independent checks.
  4. `ImmutableIndexStoreV2`: lock-free-read atomic snapshot publisher wrapping
     `RollingIndexMigrator` for zero-torn-read concurrent retrieval.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import tempfile
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows


def _scaled_unbiased_S(R_m: np.ndarray, X_m: np.ndarray, d: int) -> float:
    K = R_m.shape[0]
    G = (R_m @ R_m.T) * (X_m @ X_m.T)
    np.fill_diagonal(G, 0.0)
    return float((d * d) * np.sum(G) / max(K * (K - 1), 1))


def fit_replicate_whitener(
    rep_diffs: np.ndarray,
    shrinkage: float = 0.03,
) -> np.ndarray:
    """Fit regularized inverse-square-root covariance whitener W from
    causal replicate differences (y1 - y2) / sqrt(2).
    """
    rep = np.asarray(rep_diffs, dtype=np.float64)
    n, d = rep.shape
    S = (rep.T @ rep) / max(n, 1)
    tr_d = float(np.trace(S)) / max(d, 1)
    S_reg = (1.0 - shrinkage) * S + shrinkage * tr_d * np.eye(d, dtype=np.float64)
    eigv, evec = np.linalg.eigh(S_reg)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigv, 1e-10))
    W = (evec * inv_sqrt[None, :]) @ evec.T
    return W.astype(np.float32)


def fit_pooled_whitener(rep_diffs: np.ndarray) -> np.ndarray:
    """Pooled-eigenvalue covariance whitener from bbf4cb6:
    preserves dominant empirical eigenvalue lambda_1 and its unit eigenvector u,
    pooling the remaining (d - 1) eigenvalues into their mean b:
        W = b^(-1/2) I + (lambda_1^(-1/2) - b^(-1/2)) u u^T
    """
    rep = np.asarray(rep_diffs, dtype=np.float64)
    n, d = rep.shape
    S = (rep.T @ rep) / max(n, 1)
    eigv, evec = np.linalg.eigh(S)
    lam1 = max(float(eigv[-1]), 1e-10)
    u = evec[:, -1]
    b = max(float(np.mean(eigv[:-1])) if d > 1 else lam1, 1e-10)
    b_is = 1.0 / math.sqrt(b)
    l_is = 1.0 / math.sqrt(lam1)
    W = b_is * np.eye(d, dtype=np.float64) + (l_is - b_is) * np.outer(u, u)
    return W.astype(np.float32)


def input_dependent_T(R_m: np.ndarray, X_m: np.ndarray, u_hat: np.ndarray) -> float:
    """Input-dependent residual statistic along dominant noise direction u_hat (453e41d):
        T = ||X^T e||^2 / ||e||^2 - 1,  e = R u_hat
    Returns 0.0 on zero/negligible residuals.
    """
    e = np.asarray(R_m, dtype=np.float64) @ np.asarray(u_hat, dtype=np.float64)
    ee = float(np.dot(e, e))
    if ee < 1e-24:
        return 0.0
    xe = np.asarray(X_m, dtype=np.float64).T @ e
    return float(np.dot(xe, xe) / ee - 1.0)


def pooled_T(R_m: np.ndarray, X_m: np.ndarray) -> float:
    """Pooled Frobenius normalized cross-moment statistic (671733e):
        T_pool = ||X^T R||_F^2 / ||R||_F^2 - 1
    Direction-free across all output coordinates. Returns 0.0 on zero/negligible residuals.
    """
    R = np.asarray(R_m, dtype=np.float64)
    rr = float(np.sum(R * R))
    if rr < 1e-24:
        return 0.0
    XR = np.asarray(X_m, dtype=np.float64).T @ R
    return float(np.sum(XR * XR) / rr - 1.0)


def grouped_T(
    R_m: np.ndarray,
    X_m: np.ndarray,
    group_ids: np.ndarray,
    input_tol: float = 1e-5,
) -> float:
    """Grouped pooled Frobenius normalized cross-moment statistic (87ad1f2):
        T_group = ||sum_g x_g s_g^T||_F^2 / sum_g ||s_g||^2 - 1
    where s_g = sum_{i in g} r_i and x_g is the permutation-invariant group
    centroid. Validates per-coordinate group diameter <= `input_tol` so
    decisions are strictly row-order invariant (2a682aa). Returns 0.0 on zero energy.
    """
    R = np.asarray(R_m, dtype=np.float64)
    X = np.asarray(X_m, dtype=np.float64)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(X))):
        raise ValueError("grouped_T inputs must be finite")
    gids = np.asarray(group_ids)
    if gids.ndim != 1 or gids.shape[0] != X.shape[0] or X.shape[0] != R.shape[0]:
        raise ValueError("grouped_T shape mismatch between R_m, X_m, and group_ids")
    uniq, inv = np.unique(gids, return_inverse=True)
    G = len(uniq)
    if input_tol >= 0.0 and X.shape[0] > G:
        g_min = np.full((G, X.shape[1]), np.inf, dtype=np.float64)
        g_max = np.full((G, X.shape[1]), -np.inf, dtype=np.float64)
        np.minimum.at(g_min, inv, X)
        np.maximum.at(g_max, inv, X)
        max_diam = float(np.max(g_max - g_min))
        if max_diam > input_tol:
            raise ValueError(f"Inconsistent inputs within group_ids: max_diam={max_diam:.3e} > tol={input_tol:.3e}")
    # Permutation-invariant centroid input x_g and residual sum s_g
    counts = np.bincount(inv, minlength=G).astype(np.float64)
    Xg = np.zeros((G, X.shape[1]), dtype=np.float64)
    np.add.at(Xg, inv, X)
    Xg /= counts[:, None]
    S = np.zeros((G, R.shape[1]), dtype=np.float64)
    np.add.at(S, inv, R)
    ss = float(np.sum(S * S))
    if ss < 1e-24:
        return 0.0
    XS = Xg.T @ S
    return float(np.sum(XS * XS) / ss - 1.0)


def estimate_update_gain(
    m: np.ndarray,
    delta: np.ndarray,
    y_hat: np.ndarray,
    se_y: float = 0.0,
    z_margin: float = 1.645,
) -> Tuple[float, float, bool]:
    """Estimated squared-error reduction for proposed memory update `delta` (2a682aa):
        G_hat = 2 * delta^T (y_hat - m) - ||delta||^2
        SE(G_hat) = 2 * se_y * ||delta||
    Returns `(g_hat, se_g, accept)` where `accept = g_hat > z_margin * se_g`.
    """
    m_v = np.asarray(m, dtype=np.float64)
    d_v = np.asarray(delta, dtype=np.float64)
    y_v = np.asarray(y_hat, dtype=np.float64)
    d_norm_sq = float(np.dot(d_v, d_v))
    g_hat = 2.0 * float(np.dot(d_v, y_v - m_v)) - d_norm_sq
    se_g = 2.0 * max(float(se_y), 0.0) * math.sqrt(d_norm_sq)
    return g_hat, se_g, bool(g_hat > z_margin * se_g)


_T95_TABLE = {
    1: 6.313752, 2: 2.919986, 3: 2.353363, 4: 2.131847, 5: 2.015048,
    6: 1.943180, 7: 1.894579, 8: 1.859548, 9: 1.833113, 10: 1.812461,
    11: 1.795885, 12: 1.782288, 13: 1.770933, 14: 1.761310, 15: 1.753050,
    16: 1.745884, 17: 1.739607, 18: 1.734064, 19: 1.729133, 20: 1.724718,
    24: 1.710882, 30: 1.697261, 32: 1.693889, 40: 1.683851, 48: 1.677224,
    60: 1.670649, 64: 1.669013, 120: 1.657651,
}


def _student_t_upper_tail(t: float, nu: int) -> float:
    """Exact upper-tail probability P(T_nu > t) via Simpson integration over
    t = sqrt(nu) * tan(theta), truncating the integrand where cos(theta)^(nu-1) < 1e-30
    for accuracy across small and very large `nu` (aec3498, fc4bb85).
    """
    if t <= 0.0:
        return 0.5
    a = math.atan(t / math.sqrt(nu))
    b = math.pi / 2.0
    # For large nu, mass concentrates tightly above a; truncate where cos(th)^(nu-1) < e^-70
    if nu > 4:
        ca = math.cos(a)
        if ca <= 0.0:
            return 0.0
        target_cos = ca * math.exp(-70.0 / (nu - 1))
        if target_cos > 0.0 and target_cos < 1.0:
            b = min(b, math.acos(target_cos))
    if b <= a:
        return 0.0
    n = 1024
    h = (b - a) / n
    log_c = math.lgamma((nu + 1) / 2.0) - math.lgamma(nu / 2.0) - math.log(math.sqrt(math.pi))
    c = math.exp(log_c)
    s = (math.cos(a) ** (nu - 1)) if nu > 1 else 1.0
    s += (math.cos(b) ** (nu - 1)) if nu > 1 else 1.0
    for i in range(1, n):
        th = a + i * h
        val = (math.cos(th) ** (nu - 1)) if nu > 1 else 1.0
        s += (4.0 if (i & 1) else 2.0) * val
    return float(c * s * h / 3.0)


def estimate_group_corr(Y_groups: np.ndarray, group_ids: np.ndarray) -> float:
    """One-way ICC intraclass correlation estimator from independent historical
    groups, clipped to [0, 1] (fc4bb85). Uses mean across output coordinates.
    """
    Y = np.asarray(Y_groups, dtype=np.float64)
    gids = np.asarray(group_ids)
    uniq, inv = np.unique(gids, return_inverse=True)
    G = len(uniq)
    N = Y.shape[0]
    cnts = np.bincount(inv, minlength=G).astype(np.float64)
    if G < 2 or N <= G:
        return 0.0
    grand = np.mean(Y, axis=0)
    sums = np.zeros((G, Y.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, Y)
    means = sums / cnts[:, None]
    ssb = float(np.sum(cnts[:, None] * (means - grand[None, :]) ** 2))
    ssw = float(np.sum((Y - means[inv]) ** 2))
    msb = ssb / (G - 1)
    msw = ssw / (N - G)
    n0 = (N - float(np.sum(cnts ** 2)) / N) / (G - 1)
    denom = msb + (n0 - 1.0) * msw
    if denom <= 1e-24:
        return 0.0
    return float(max(0.0, min(1.0, (msb - msw) / denom)))


def estimate_directional_group_corr(
    Y_groups: np.ndarray,
    group_ids: np.ndarray,
    direction: np.ndarray,
) -> float:
    """One-way ICC intraclass correlation estimated along unit `direction`
    (delta / ||delta||), avoiding dilution from uncorrelated coordinates (e9ce389).
    """
    d_v = np.asarray(direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d_v))
    if d_norm < 1e-12:
        return 0.0
    proj = (np.asarray(Y_groups, dtype=np.float64) @ (d_v / d_norm)).reshape(-1, 1)
    return estimate_group_corr(proj, group_ids)


class RiskBudgetLedger:
    """Transactional multi-process anytime alpha-spending ledger backed by SQLite (2a9087d).

    Uses `BEGIN IMMEDIATE` transactions with `UNIQUE(session_id, decision_id)` and
    `UNIQUE(session_id, alloc_j)`. Holds NO mutable in-memory reservation cache, so
    failed commits leave zero phantom state and independent processes never receive
    duplicate allocation indices. Records both `family_alpha` and `per_test_alpha`;
    `total_spent` sums `family_alpha` (bounded by `total_budget`).
    """

    def __init__(self, path: Path | str, session_id: str = "default", total_budget: float = 0.05) -> None:
        import sqlite3 as _sqlite3
        self._sqlite3 = _sqlite3
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = str(session_id)
        self.total_budget = float(total_budget)
        if not math.isfinite(self.total_budget) or self.total_budget <= 0.0:
            raise ValueError(f"total_budget must be finite and > 0, got {total_budget}")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta ("
                "session_id TEXT PRIMARY KEY, total_budget REAL NOT NULL, next_j INTEGER NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reservations ("
                "session_id TEXT NOT NULL, decision_id TEXT NOT NULL, alloc_j INTEGER NOT NULL, "
                "split_k INTEGER NOT NULL, family_alpha REAL NOT NULL, per_test_alpha REAL NOT NULL, "
                "payload_hash TEXT NOT NULL DEFAULT '', "
                "PRIMARY KEY (session_id, decision_id), UNIQUE (session_id, alloc_j))"
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(reservations)").fetchall()}
            if "payload_hash" not in cols:
                conn.execute("ALTER TABLE reservations ADD COLUMN payload_hash TEXT NOT NULL DEFAULT ''")
            row = conn.execute("SELECT session_id, total_budget FROM meta LIMIT 1").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta (session_id, total_budget, next_j) VALUES (?, ?, 1)",
                    (self.session_id, self.total_budget),
                )
            else:
                if str(row[0]) != self.session_id:
                    raise ValueError(f"Ledger session mismatch: disk={row[0]} != arg={self.session_id}")
                if not math.isclose(float(row[1]), self.total_budget, rel_tol=0.0, abs_tol=1e-15):
                    raise ValueError(f"Ledger budget mismatch: disk={row[1]} != arg={self.total_budget}")
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _connect(self):
        conn = self._sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def _commit_tx(self, conn) -> None:
        conn.execute("COMMIT")

    def reserve(self, decision_id: str, split_k: int = 1, payload_hash: str = "") -> Tuple[int, float]:
        """Atomically reserve alpha allocation for `decision_id`.
        Rejects non-integer/bool `split_k` (62e0346). Binds reservation to
        `payload_hash`; identical retry succeeds, conflicting split_k or
        payload_hash raises ValueError.
        """
        if isinstance(split_k, bool) or not isinstance(split_k, int) or split_k < 1:
            raise ValueError(f"split_k must be a positive int, got {split_k!r}")
        p_hash = str(payload_hash)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT alloc_j, split_k, per_test_alpha, payload_hash FROM reservations "
                "WHERE session_id = ? AND decision_id = ?",
                (self.session_id, decision_id),
            ).fetchone()
            if existing is not None:
                if int(existing[1]) != split_k:
                    raise ValueError(
                        f"Conflicting retry for {decision_id}: split_k {existing[1]} != {split_k}"
                    )
                if str(existing[3]) != p_hash:
                    raise ValueError(
                        f"Conflicting payload_hash for {decision_id}: {existing[3][:12]} != {p_hash[:12]}"
                    )
                conn.execute("ROLLBACK")
                return int(existing[0]), float(existing[2])
            row = conn.execute(
                "SELECT next_j FROM meta WHERE session_id = ?", (self.session_id,)
            ).fetchone()
            j = int(row[0])
            family_alpha = self.total_budget / (j * (j + 1))
            per_test_alpha = family_alpha / split_k
            conn.execute(
                "UPDATE meta SET next_j = ? WHERE session_id = ?", (j + 1, self.session_id)
            )
            conn.execute(
                "INSERT INTO reservations "
                "(session_id, decision_id, alloc_j, split_k, family_alpha, per_test_alpha, payload_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (self.session_id, decision_id, j, split_k, family_alpha, per_test_alpha, p_hash),
            )
            self._commit_tx(conn)
            return j, per_test_alpha
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    @property
    def reservations(self) -> Dict[str, Tuple[int, float]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT decision_id, alloc_j, per_test_alpha FROM reservations WHERE session_id = ?",
                (self.session_id,),
            ).fetchall()
            return {str(r[0]): (int(r[1]), float(r[2])) for r in rows}
        finally:
            conn.close()

    @property
    def total_spent(self) -> float:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(family_alpha), 0.0) FROM reservations WHERE session_id = ?",
                (self.session_id,),
            ).fetchone()
            return float(row[0])
        finally:
            conn.close()


class PublicationJournal:
    """Authoritative SQLite publication journal ensuring exactly-once logical
    publication records under concurrent multi-process recovery (6d785b9).
    """

    def __init__(self, db_path: Path | str, session_id: str = "default") -> None:
        import sqlite3

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = str(session_id)
        self._sqlite3 = sqlite3
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS publications (
                    session_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    fid INTEGER NOT NULL,
                    vid INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    payload_hash TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, idempotency_key)
                )
                """
            )
        finally:
            conn.close()

    def _connect(self):
        conn = self._sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def record_once(
        self,
        idempotency_key: str,
        doc_id: str,
        fid: int,
        vid: int,
        version: int,
        payload_hash: str,
        record: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        """Atomically insert a publication record if absent.

        Returns `(inserted, stored_record)`:
        - If absent: inserts and returns `(True, record)`.
        - If present with matching `payload_hash`: returns `(False, stored_record)`.
        - If present with conflicting `payload_hash`: raises `ValueError`.
        """
        key = str(idempotency_key)
        p_hash = str(payload_hash)
        rec_json = json.dumps(record, separators=(",", ":"), sort_keys=True)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload_hash, record_json FROM publications "
                "WHERE session_id = ? AND idempotency_key = ?",
                (self.session_id, key),
            ).fetchone()
            if row is not None:
                if str(row[0]) != p_hash:
                    raise ValueError(
                        f"Conflicting publication payload for {key!r}: {str(row[0])[:12]} != {p_hash[:12]}"
                    )
                conn.execute("ROLLBACK")
                return False, json.loads(str(row[1]))
            conn.execute(
                "INSERT INTO publications "
                "(session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self.session_id, key, str(doc_id), int(fid), int(vid), int(version), p_hash, rec_json),
            )
            conn.execute("COMMIT")
            return True, record
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def list_records(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT record_json FROM publications WHERE session_id = ? ORDER BY version ASC, idempotency_key ASC",
                (self.session_id,),
            ).fetchall()
            return [json.loads(str(r[0])) for r in rows]
        finally:
            conn.close()


def canonical_request_hash(
    session_id: str,
    update_id: str,
    fid: int,
    vid: int,
    prop_vec: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    batch_ids: np.ndarray,
    x_query: np.ndarray,
    policy: str = "interval_two_sided_v1",
) -> str:
    """Derive canonical SHA-256 request identity from typed inputs (2b5c73e #4)."""
    payload = {
        "session_id": str(session_id),
        "update_id": str(update_id),
        "fid": int(fid),
        "vid": int(vid),
        "prop_vec": np.asarray(prop_vec, dtype=np.float64).tolist(),
        "X_probe": np.asarray(X_probe, dtype=np.float64).tolist(),
        "Y_probe": np.asarray(Y_probe, dtype=np.float64).tolist(),
        "batch_ids": np.asarray(batch_ids, dtype=np.int64).tolist(),
        "x_query": np.asarray(x_query, dtype=np.float64).tolist(),
        "policy": str(policy),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class DecisionStore:
    """Durable SQLite decision intent log for crash-safe idempotent replay
    and autonomous recovery before serving reads (2b5c73e #1-#4).
    """

    def __init__(self, db_path: Path | str, session_id: str = "default") -> None:
        import sqlite3

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = str(session_id)
        self._sqlite3 = sqlite3
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    session_id TEXT NOT NULL,
                    update_id TEXT NOT NULL,
                    canonical_hash TEXT NOT NULL,
                    fid INTEGER NOT NULL,
                    vid INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    alpha REAL NOT NULL,
                    evals INTEGER NOT NULL,
                    prop_json TEXT NOT NULL,
                    target_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    version INTEGER,
                    PRIMARY KEY (session_id, update_id)
                )
                """
            )
        finally:
            conn.close()

    def _connect(self):
        conn = self._sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def get(self, update_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT update_id, canonical_hash, fid, vid, decision, alpha, evals, "
                "prop_json, target_json, status, version FROM decisions "
                "WHERE session_id = ? AND update_id = ?",
                (self.session_id, str(update_id)),
            ).fetchone()
            if row is None:
                return None
            return {
                "update_id": str(row[0]),
                "canonical_hash": str(row[1]),
                "fid": int(row[2]),
                "vid": int(row[3]),
                "decision": str(row[4]),
                "alpha": float(row[5]),
                "evals": int(row[6]),
                "prop": json.loads(str(row[7])),
                "target": json.loads(str(row[8])),
                "status": str(row[9]),
                "version": int(row[10]) if row[10] is not None else None,
            }
        finally:
            conn.close()

    def put_decision(
        self,
        update_id: str,
        canonical_hash: str,
        fid: int,
        vid: int,
        decision: str,
        alpha: float,
        evals: int,
        prop: np.ndarray,
        target: np.ndarray,
    ) -> Dict[str, Any]:
        """Persist a verified decision BEFORE mutating memory or index."""
        uid = str(update_id)
        ch = str(canonical_hash)
        status = "pending_apply" if decision == "accept" else "terminal"
        prop_j = json.dumps(np.asarray(prop, dtype=np.float64).tolist(), separators=(",", ":"))
        tgt_j = json.dumps(np.asarray(target, dtype=np.float64).tolist(), separators=(",", ":"))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT canonical_hash FROM decisions WHERE session_id = ? AND update_id = ?",
                (self.session_id, uid),
            ).fetchone()
            if existing is not None:
                conn.execute("ROLLBACK")
                if str(existing[0]) != ch:
                    raise ValueError(
                        f"Conflicting canonical_hash for {uid!r}: {str(existing[0])[:12]} != {ch[:12]}"
                    )
                rec = self.get(uid)
                assert rec is not None
                return rec
            conn.execute(
                "INSERT INTO decisions "
                "(session_id, update_id, canonical_hash, fid, vid, decision, alpha, evals, "
                "prop_json, target_json, status, version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (self.session_id, uid, ch, int(fid), int(vid), str(decision), float(alpha), int(evals), prop_j, tgt_j, status),
            )
            conn.execute("COMMIT")
            rec = self.get(uid)
            assert rec is not None
            return rec
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def mark_committed(self, update_id: str, version: int) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE decisions SET status = 'committed', version = ? "
                "WHERE session_id = ? AND update_id = ?",
                (int(version), self.session_id, str(update_id)),
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def list_pending(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT update_id FROM decisions "
                "WHERE session_id = ? AND decision = 'accept' AND status != 'committed' "
                "ORDER BY fid ASC, vid ASC, update_id ASC",
                (self.session_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                rec = self.get(str(r[0]))
                if rec is not None:
                    out.append(rec)
            return out
        finally:
            conn.close()


def _eval_probe_only(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    alpha: float = 0.05,
    rcond: float = 1e-10,
    max_unobserved_frac: float = 1e-10,
    operator_norm_bound: Optional[float] = None,
    batch_ids: Optional[np.ndarray] = None,
    batch_corr: Optional[float] = None,
) -> Tuple[bool, str, float, float, float]:
    """Single source of truth for rank, DOF, coverage, cutoff, and signed margin (fb36530)."""
    x_v = np.asarray(x, dtype=np.float64)
    m_v = np.asarray(m, dtype=np.float64)
    d_v = np.asarray(delta, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    if batch_corr is not None:
        rho_b = float(batch_corr)
        if not math.isfinite(rho_b) or rho_b < 0.0 or rho_b > 1.0:
            raise ValueError(f"batch_corr must be in [0, 1], got {batch_corr}")
    if batch_ids is not None:
        bids = np.asarray(batch_ids)
        if bids.ndim != 1 or bids.shape[0] != Xp.shape[0] or Xp.shape[0] != Yp.shape[0]:
            raise ValueError("batch_ids shape mismatch with X_probe/Y_probe")
        uniq, inv = np.unique(bids, return_inverse=True)
        B = len(uniq)
        cnts = np.bincount(inv, minlength=B).astype(np.float64)
        Xb = np.zeros((B, Xp.shape[1]), dtype=np.float64)
        Yb = np.zeros((B, Yp.shape[1]), dtype=np.float64)
        np.add.at(Xb, inv, Xp)
        np.add.at(Yb, inv, Yp)
        Xp = Xb / cnts[:, None]
        Yp = Yb / cnts[:, None]
        if batch_corr is not None:
            w_b = 1.0 / np.sqrt(float(batch_corr) + (1.0 - float(batch_corr)) / cnts)
            Xp = Xp * w_b[:, None]
            Yp = Yb / cnts[:, None] * w_b[:, None]
    if operator_norm_bound is not None:
        L = float(operator_norm_bound)
        if not math.isfinite(L) or L < 0.0:
            raise ValueError(f"operator_norm_bound must be finite and >= 0, got {operator_norm_bound}")
    if Xp.shape[0] < 2:
        return False, "insufficient_probe_dof", 0.0, 0.0, -math.inf
    U, sv, Vt = np.linalg.svd(Xp, full_matrices=False)
    cutoff = rcond * float(sv[0]) if (sv.size > 0 and sv[0] > 0.0) else 0.0
    keep = sv > cutoff if sv.size > 0 else np.zeros(0, dtype=bool)
    rank = int(np.sum(keep))
    nu_p = Xp.shape[0] - rank
    if rank == 0:
        return False, "insufficient_coverage", 0.0, 0.0, -math.inf
    if nu_p < 1:
        return False, "insufficient_probe_dof", 0.0, 0.0, -math.inf
    Uk, sk, Vk = U[:, keep], sv[keep], Vt[keep]
    X_pinv = (Vk.T / sk[None, :]) @ Uk.T
    h = x_v @ X_pinv
    x_norm = float(np.linalg.norm(x_v))
    if x_norm < 1e-12:
        return False, "zero_input", 0.0, 0.0, -math.inf
    r_norm = float(np.linalg.norm(x_v - h @ Xp))
    if operator_norm_bound is None and (r_norm / x_norm) > max_unobserved_frac:
        return False, "insufficient_coverage", 0.0, 0.0, -math.inf
    y_hat = h @ Yp
    E = Yp - Uk @ (Uk.T @ Yp)
    d_norm_sq = float(np.dot(d_v, d_v))
    d_norm = math.sqrt(d_norm_sq)
    g_hat = 2.0 * float(np.dot(d_v, y_hat - m_v)) - d_norm_sq
    se_g = 2.0 * float(np.linalg.norm(h)) * float(np.linalg.norm(E @ d_v)) / math.sqrt(nu_p)
    crit = _t_crit_alpha(nu_p, alpha)
    bias_pen = 2.0 * float(operator_norm_bound) * d_norm * r_norm if operator_norm_bound is not None else 0.0
    margin = g_hat - crit * se_g - bias_pen
    ok = bool(margin > 0.0)
    reason = "ok" if ok else ("coverage_bias" if (g_hat - crit * se_g) > 0.0 else "insufficient_gain")
    return ok, reason, g_hat, se_g, float(margin)


def verify_probe_only(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    alpha: float = 0.05,
    rcond: float = 1e-10,
    max_unobserved_frac: float = 1e-10,
    operator_norm_bound: Optional[float] = None,
    batch_ids: Optional[np.ndarray] = None,
    batch_corr: Optional[float] = None,
) -> Tuple[bool, str, float, float]:
    """Probe-only uncertainty estimator for newly acquired noisy measurements (fc4bb85, e9ce389, 2a9087d, 62e0346, fb36530)."""
    ok, reason, g_hat, se_g, _ = _eval_probe_only(
        x, m, delta, X_probe, Y_probe,
        alpha=alpha, rcond=rcond, max_unobserved_frac=max_unobserved_frac,
        operator_norm_bound=operator_norm_bound, batch_ids=batch_ids, batch_corr=batch_corr,
    )
    return ok, reason, g_hat, se_g


def verify_probe_only_minimax_corr(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    batch_ids: np.ndarray,
    alpha: float = 0.05,
    rho_lo: float = 0.0,
    rho_hi: float = 1.0,
    grid_n: int = 101,
    rcond: float = 1e-10,
    max_unobserved_frac: float = 1e-10,
) -> Tuple[bool, float, float]:
    """Rank-correct continuous correlation minimax over [rho_lo, rho_hi] (5dcd89b, fb36530).

    Uses `_eval_probe_only` directly so rank, DOF, coverage, cutoff, and signed
    margin share one retained SVD spectrum (invariant to zero-padded columns).
    """
    def _margin(rho: float) -> Tuple[bool, float]:
        ok, _, _, _, margin = _eval_probe_only(
            x, m, delta, X_probe, Y_probe,
            alpha=alpha, rcond=rcond, max_unobserved_frac=max_unobserved_frac,
            batch_ids=batch_ids, batch_corr=rho,
        )
        return ok, margin

    grid = np.linspace(rho_lo, rho_hi, grid_n)
    vals = [_margin(float(r)) for r in grid]
    margins = [v[1] for v in vals]
    best_idx = int(np.argmin(margins))
    worst_rho = float(grid[best_idx])
    worst_margin = float(margins[best_idx])
    all_ok = all(v[0] for v in vals)

    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(grid_n - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    for _ in range(18):
        ok_c, mc = _margin(c)
        ok_d, md = _margin(d)
        if not ok_c or not ok_d:
            all_ok = False
        if mc < worst_margin:
            worst_margin = mc; worst_rho = c
        if md < worst_margin:
            worst_margin = md; worst_rho = d
        if mc < md:
            b, d = d, c
            c = b - phi * (b - a)
        else:
            a, c = c, d
            d = a + phi * (b - a)
    return bool(all_ok and worst_margin > 0.0), worst_rho, worst_margin


def verify_probe_only_interval_bound(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    batch_ids: np.ndarray,
    alpha: float = 0.05,
    rho_lo: float = 0.0,
    rho_hi: float = 1.0,
    rcond: float = 1e-10,
    max_unobserved_frac: float = 1e-10,
    max_evals: int = 300,
    slack: float = 1e-10,
    tight_bound: bool = True,
    two_sided_bound: bool = False,
    state: Optional[Dict[str, Any]] = None,
    return_state: bool = False,
):
    """Interval branch-and-bound lower bound over [rho_lo, rho_hi] (8484e76, 5937ee4).

    Projects batch-averaged outputs onto u = delta / ||delta|| and uses the
    Cauchy-Schwarz lower bound on the directional decision margin (in units of
    gain / (2 ||delta||)) for a <= r <= b:

        x^T theta_b - u^T m - ||delta|| / 2
            - h_b * (drift + t_{nu, 1 - alpha} * sqrt(R_a / nu))

    where `drift = sqrt(max(0, R_a - R_b))` when `tight_bound=False`, or
    `min(sqrt(max(0, R_a - R_b)), ||(w_a^2 - w_b^2) * e_b / w_a||_2)` when
    `tight_bound=True` (5937ee4 endpoint-residual tightening).

    Returns `(decision, worst_rho, evals, bound)` where `decision` is
    `"accept"`, `"reject"`, or `"defer"`.
    """
    rho_lo_f = float(rho_lo)
    rho_hi_f = float(rho_hi)
    if not (math.isfinite(rho_lo_f) and math.isfinite(rho_hi_f) and 0.0 <= rho_lo_f <= rho_hi_f <= 1.0):
        raise ValueError(f"Invalid correlation interval [{rho_lo}, {rho_hi}]")
    if max_evals < 1:
        raise ValueError(f"max_evals must be >= 1, got {max_evals}")

    def _early_defer():
        return ("defer", rho_lo_f, 0, -math.inf, None) if return_state else ("defer", rho_lo_f, 0, -math.inf)

    x_v = np.asarray(x, dtype=np.float64)
    m_v = np.asarray(m, dtype=np.float64)
    d_v = np.asarray(delta, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    if not (
        np.all(np.isfinite(x_v))
        and np.all(np.isfinite(m_v))
        and np.all(np.isfinite(d_v))
        and np.all(np.isfinite(Xp))
        and np.all(np.isfinite(Yp))
    ):
        return _early_defer()

    bids = np.asarray(batch_ids)
    if bids.ndim != 1 or bids.shape[0] != Xp.shape[0] or Xp.shape[0] != Yp.shape[0]:
        raise ValueError("batch_ids shape mismatch with X_probe/Y_probe")
    uniq, inv = np.unique(bids, return_inverse=True)
    B = len(uniq)
    if B < 2:
        return _early_defer()
    cnts = np.bincount(inv, minlength=B).astype(np.float64)
    Xb = np.zeros((B, Xp.shape[1]), dtype=np.float64)
    Yb = np.zeros((B, Yp.shape[1]), dtype=np.float64)
    np.add.at(Xb, inv, Xp)
    np.add.at(Yb, inv, Yp)
    Xb /= cnts[:, None]
    Yb /= cnts[:, None]

    x_norm = float(np.linalg.norm(x_v))
    d_norm = float(np.linalg.norm(d_v))
    if x_norm < 1e-12 or d_norm < 1e-12:
        return _early_defer()

    u = d_v / d_norm
    y_proj = Yb @ u
    offset = float(np.dot(u, m_v)) + 0.5 * d_norm

    # Compute fixed identifiable basis from unweighted Xb SVD (invariant to zero padding).
    U0, sv0, Vt0 = np.linalg.svd(Xb, full_matrices=False)
    cutoff0 = rcond * float(sv0[0]) if (sv0.size > 0 and sv0[0] > 0.0) else 0.0
    keep0 = sv0 > cutoff0 if sv0.size > 0 else np.zeros(0, dtype=bool)
    rank0 = int(np.sum(keep0))
    nu = B - rank0
    if rank0 == 0 or nu < 1:
        return _early_defer()

    # Basis coordinates X_b = Xb @ Vk^T, x_b = Vk @ x_v; preserves norms and removes zero-padded columns.
    Vk0 = Vt0[keep0]
    X_basis = Xb @ Vk0.T
    x_basis = Vk0 @ x_v
    if float(np.linalg.norm(x_v - Vk0.T @ x_basis)) / x_norm > max_unobserved_frac:
        return _early_defer()

    def _state_binding_hash() -> str:
        h = hashlib.sha256()
        h.update(b"verify_probe_only_interval_bound:r127.v1\0")
        for arr in (x_v, m_v, d_v, Xp, Yp):
            c = np.ascontiguousarray(arr, dtype=np.float64)
            h.update(np.asarray(c.shape, dtype=np.int64).tobytes())
            h.update(c.tobytes())
        b_arr = np.ascontiguousarray(bids)
        h.update(np.asarray(b_arr.shape, dtype=np.int64).tobytes())
        h.update(str(b_arr.dtype).encode("utf-8"))
        h.update(b_arr.tobytes())
        meta = {
            "alpha": float(alpha),
            "rho_lo": rho_lo_f,
            "rho_hi": rho_hi_f,
            "rcond": float(rcond),
            "max_unobserved_frac": float(max_unobserved_frac),
            "slack": float(slack),
            "tight_bound": bool(tight_bound),
            "two_sided_bound": bool(two_sided_bound),
        }
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    state_hash = _state_binding_hash()
    crit = _t_crit_alpha(nu, alpha)
    if state is None or state.get("state_hash") != state_hash:
        cache: Dict[float, Tuple[bool, float, float, float, float, np.ndarray, np.ndarray]] = {}
        pending: List[Tuple[float, float]] = [(rho_lo_f, rho_hi_f)]
        worst_rho = rho_lo_f
        worst_bound = math.inf
    else:
        cache = {
            float(k): (
                bool(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]),
                np.asarray(v[5], dtype=np.float64), np.asarray(v[6], dtype=np.float64),
            )
            for k, v in state["cache"].items()
        }
        pending = [(float(a), float(b)) for a, b in state["pending"]]
        if not pending:
            return _early_defer()
        # Reconstruct full coverage from original root interval [rho_lo_f, rho_hi_f]
        # while reusing valid cached endpoint evaluations (70ec04d).
        pending = [(rho_lo_f, rho_hi_f)]
        worst_rho = float(state.get("worst_rho", rho_lo_f))
        wb_raw = state.get("worst_bound")
        worst_bound = math.inf if wb_raw is None else float(wb_raw)

    def _pack_state() -> Dict[str, Any]:
        return {
            "state_hash": state_hash,
            "cache": {
                repr(float(k)): [
                    bool(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]),
                    v[5].tolist(), v[6].tolist(),
                ]
                for k, v in cache.items()
            },
            "pending": [[float(a), float(b)] for a, b in pending],
            "worst_rho": float(worst_rho),
            "worst_bound": float(worst_bound) if math.isfinite(worst_bound) else None,
        }

    def _ret(dec: str, wr: float, ev: int, bnd: float):
        if return_state:
            return dec, wr, ev, bnd, _pack_state()
        return dec, wr, ev, bnd

    new_evals = 0

    def _eval_r(r: float) -> Tuple[bool, float, float, float, float, np.ndarray, np.ndarray]:
        nonlocal new_evals
        if r in cache:
            return cache[r]
        w = 1.0 / np.sqrt(r + (1.0 - r) / cnts)
        A = X_basis * w[:, None]
        b = y_proj * w
        U, sv, Vt = np.linalg.svd(A, full_matrices=False)
        cutoff = rcond * float(sv[0]) if (sv.size > 0 and sv[0] > 0.0) else 0.0
        keep = sv > cutoff if sv.size > 0 else np.zeros(0, dtype=bool)
        if int(np.sum(keep)) != rank0:
            res = (False, 0.0, 0.0, 0.0, -math.inf, np.empty(0), np.empty(0))
            cache[r] = res
            new_evals += 1
            return res
        Uk, sk, Vk = U[:, keep], sv[keep], Vt[keep]
        pinv = (Vk.T / sk[None, :]) @ Uk.T
        h = x_basis @ pinv
        theta = pinv @ b
        e_unw = y_proj - X_basis @ theta
        resid = w * e_unw
        rss = float(np.dot(resid, resid))
        h_norm = float(np.linalg.norm(h))
        pred_shift = float(np.dot(x_basis, theta)) - offset
        margin = pred_shift - crit * h_norm * math.sqrt(rss / nu)
        res = (True, pred_shift, rss, h_norm, margin, e_unw, w)
        cache[r] = res
        new_evals += 1
        return res

    while pending:
        a, b = pending.pop()
        if a not in cache and new_evals >= max_evals:
            pending.append((a, b))
            return _ret("defer", worst_rho, len(cache), worst_bound)
        ok_a, ta, ra, ha, ma, ea, wa = _eval_r(a)
        if not ok_a:
            return ("defer", a, len(cache), -math.inf, None) if return_state else ("defer", a, len(cache), -math.inf)
        if ma <= 0.0:
            return _ret("reject", a, len(cache), ma)
        if b not in cache and new_evals >= max_evals:
            pending.append((a, b))
            return _ret("defer", worst_rho, len(cache), worst_bound)
        ok_b, tb, rb, hb, mb, eb, wb = _eval_r(b)
        if not ok_b:
            return ("defer", b, len(cache), -math.inf, None) if return_state else ("defer", b, len(cache), -math.inf)
        if mb <= 0.0:
            return _ret("reject", b, len(cache), mb)
        if ma < worst_bound:
            worst_bound = ma
            worst_rho = a
        if mb < worst_bound:
            worst_bound = mb
            worst_rho = b
        if a == b:
            continue
        drift = math.sqrt(max(0.0, ra - rb))
        if tight_bound:
            drift_tight = float(np.linalg.norm((wa * wa - wb * wb) * eb / wa))
            drift = min(drift, drift_tight)
        bound = tb - hb * (drift + crit * math.sqrt(ra / nu))
        if two_sided_bound:
            left_drift = math.sqrt(max(0.0, ra - rb))
            if tight_bound:
                left_drift = min(left_drift, float(np.linalg.norm((wa * wa - wb * wb) * ea / wb)))
            bound = max(bound, ta - hb * (left_drift + crit * math.sqrt(ra / nu)))
        if bound > slack:
            if bound < worst_bound:
                worst_bound = bound
                worst_rho = 0.5 * (a + b)
            continue
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            return ("defer", mid, len(cache), bound, None) if return_state else ("defer", mid, len(cache), bound)
        pending.append((mid, b))
        pending.append((a, mid))

    return _ret("accept", worst_rho, len(cache), worst_bound)


@functools.lru_cache(maxsize=256)
def _t_crit_alpha(nu: int, alpha: float) -> float:
    """Invert P(T_nu > t) = alpha to <1e-9 tail error (aec3498)."""
    if nu < 1:
        raise ValueError(f"nu must be >= 1, got {nu}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    lo, hi = 0.0, 1.0
    while _student_t_upper_tail(hi, nu) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_upper_tail(mid, nu) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _t_crit_95(nu: int) -> float:
    """One-sided 95% Student-t critical value t_{0.95, nu} without SciPy."""
    if nu in _T95_TABLE:
        return _T95_TABLE[nu]
    return _t_crit_alpha(nu, 0.05)


def verify_write_with_coverage(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_v: np.ndarray,
    Y_v: np.ndarray,
    t_margin: Optional[float] = None,
    mode: str = "directional",
    max_unobserved_frac: float = 1e-3,
    rcond: float = 1e-10,
    operator_norm_bound: Optional[float] = None,
    group_ids: Optional[np.ndarray] = None,
    group_input_tol: float = 1e-5,
    group_corr: Optional[float] = None,
    alpha: float = 0.05,
) -> Tuple[bool, str, float, float]:
    """Scale-invariant, coverage-checked, DOF-calibrated write-benefit gate (288e3f1, a581ed4, cb7c570, aec3498).

    1. If `group_ids` is provided, collapses correlated repeat rows into
       permutation-invariant group centroids `(X_g, Y_g)` after checking
       per-coordinate input diameter <= `group_input_tol`. When `group_corr`
       in [0, 1] is given, applies GLS variance weighting
       `[rho + (1 - rho) / n_g]^(-1/2)` to calibrate unequal group sizes.
    2. Computes ONE retained SVD spectrum of X_v for inverse, projector, rank, and
       residual DOF `nu = n - rank`, guaranteeing invariance under uniform rescaling.
    3. Checks finiteness, nonzero ||x||, and identifiability via `r = x - h X_v`.
       - If `operator_norm_bound = L` is given, subtracts the exact Cauchy-Schwarz
         worst-case bias `2 * L * ||delta|| * ||r||` from the lower bound.
       - Otherwise abstains with `"insufficient_coverage"` when `||r||/||x|| > max_unobserved_frac`.
    4. When `t_margin is None`, selects one-sided `t_{0.95, nu}` automatically
       (using `nu` for directional and `nu * d_out` for isotropic scalar mode).
    Returns `(accept, reason, g_hat, se_g)`.
    """
    x_v = np.asarray(x, dtype=np.float64)
    m_v = np.asarray(m, dtype=np.float64)
    d_v = np.asarray(delta, dtype=np.float64)
    Xv = np.asarray(X_v, dtype=np.float64)
    Yv = np.asarray(Y_v, dtype=np.float64)
    if operator_norm_bound is not None:
        L = float(operator_norm_bound)
        if not math.isfinite(L) or L < 0.0:
            raise ValueError(f"operator_norm_bound must be finite and >= 0, got {operator_norm_bound}")
    if group_corr is not None:
        rho_g = float(group_corr)
        if not math.isfinite(rho_g) or rho_g < 0.0 or rho_g > 1.0:
            raise ValueError(f"group_corr must be in [0, 1], got {group_corr}")
    if not (
        np.all(np.isfinite(x_v))
        and np.all(np.isfinite(m_v))
        and np.all(np.isfinite(d_v))
        and np.all(np.isfinite(Xv))
        and np.all(np.isfinite(Yv))
    ):
        return False, "nonfinite_input", 0.0, 0.0
    if group_ids is not None:
        gids = np.asarray(group_ids)
        if gids.ndim != 1 or gids.shape[0] != Xv.shape[0] or Xv.shape[0] != Yv.shape[0]:
            raise ValueError("group_ids shape mismatch with X_v/Y_v")
        uniq, inv = np.unique(gids, return_inverse=True)
        G = len(uniq)
        if group_input_tol >= 0.0 and Xv.shape[0] > G:
            g_min = np.full((G, Xv.shape[1]), np.inf, dtype=np.float64)
            g_max = np.full((G, Xv.shape[1]), -np.inf, dtype=np.float64)
            np.minimum.at(g_min, inv, Xv)
            np.maximum.at(g_max, inv, Xv)
            max_diam = float(np.max(g_max - g_min))
            if max_diam > group_input_tol:
                raise ValueError(f"Inconsistent inputs within group_ids: max_diam={max_diam:.3e} > tol={group_input_tol:.3e}")
        cnts = np.bincount(inv, minlength=G).astype(np.float64)
        Xg = np.zeros((G, Xv.shape[1]), dtype=np.float64)
        Yg = np.zeros((G, Yv.shape[1]), dtype=np.float64)
        np.add.at(Xg, inv, Xv)
        np.add.at(Yg, inv, Yv)
        Xv = Xg / cnts[:, None]
        Yv = Yg / cnts[:, None]
        if group_corr is not None:
            w_g = 1.0 / np.sqrt(float(group_corr) + (1.0 - float(group_corr)) / cnts)
            Xv = Xv * w_g[:, None]
            Yv = Yv * w_g[:, None]
    x_norm = float(np.linalg.norm(x_v))
    if x_norm < 1e-12:
        return False, "zero_input", 0.0, 0.0
    # Single retained SVD spectrum for inverse, rank, projector, and DOF (fixes a581ed4 rescaling bug)
    U, sv, Vt = np.linalg.svd(Xv, full_matrices=False)
    cutoff = rcond * float(sv[0]) if (sv.size > 0 and sv[0] > 0.0) else 0.0
    keep = sv > cutoff if sv.size > 0 else np.zeros(0, dtype=bool)
    rank = int(np.sum(keep))
    nu = Xv.shape[0] - rank
    if rank == 0:
        return False, "insufficient_coverage", 0.0, 0.0
    Uk, sk, Vk = U[:, keep], sv[keep], Vt[keep]
    X_pinv = (Vk.T / sk[None, :]) @ Uk.T
    h = x_v @ X_pinv
    r_vec = x_v - h @ Xv
    r_norm = float(np.linalg.norm(r_vec))
    unobs = r_norm / x_norm
    if operator_norm_bound is None and unobs > max_unobserved_frac:
        return False, "insufficient_coverage", 0.0, 0.0
    if nu <= 0:
        return False, "insufficient_dof", 0.0, 0.0
    y_hat = h @ Yv
    E = Yv - Uk @ (Uk.T @ Yv)
    d_norm_sq = float(np.dot(d_v, d_v))
    d_norm = math.sqrt(d_norm_sq)
    g_hat = 2.0 * float(np.dot(d_v, y_hat - m_v)) - d_norm_sq
    h_norm = float(np.linalg.norm(h))
    if mode == "directional":
        se_g = 2.0 * h_norm * float(np.linalg.norm(E @ d_v)) / math.sqrt(nu)
        alpha_crit = _t_crit_alpha(nu, alpha)
        crit = alpha_crit if t_margin is None else max(float(t_margin), alpha_crit)
    elif mode == "scalar":
        se_g = 2.0 * h_norm * float(np.linalg.norm(E)) * d_norm / math.sqrt(nu * Yv.shape[1])
        alpha_crit = _t_crit_alpha(nu * Yv.shape[1], alpha)
        crit = alpha_crit if t_margin is None else max(float(t_margin), alpha_crit)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    bias_pen = 2.0 * float(operator_norm_bound) * d_norm * r_norm if operator_norm_bound is not None else 0.0
    ok = bool((g_hat - crit * se_g - bias_pen) > 0.0)
    return ok, ("ok" if ok else ("coverage_bias" if (not ok and g_hat - crit * se_g > 0.0) else "insufficient_gain")), g_hat, se_g


@dataclass
class RecallGateV2:
    """Composite recall verification gate combining S = d^2*T, all-direction
    slope checks, projected interaction matrix check, and optional spectral
    noise-whitened check.
    """

    s_thr: float = 0.15
    matrix_spec_thr: float = 0.175
    cond_thr: float = 100.0
    min_excitation: float = 0.05
    sv1_cutoff: Optional[float] = None
    sv1_mag_floor: float = 0.009
    whitener: Optional[np.ndarray] = None

    def verify(
        self,
        U_s: np.ndarray,
        sv: np.ndarray,
        V_s: np.ndarray,
        R_m: np.ndarray,
        X_m: np.ndarray,
    ) -> Tuple[bool, str]:
        """Returns `(accepted, reason)` on an unfiltered post-nomination window."""
        d = X_m.shape[1]
        if _scaled_unbiased_S(R_m, X_m, d) >= self.s_thr:
            return False, "scaled_cross_moment"
        for k in range(len(sv)):
            z = X_m @ V_s[:, k]
            e = R_m @ U_s[:, k]
            zz = float(np.dot(z, z))
            if zz < self.min_excitation:
                return False, "low_excitation"
            if abs(float(np.dot(z, e))) >= 0.5 * float(sv[k]) * zz:
                return False, "missing_direction"
        Z = X_m @ V_s
        E = R_m @ U_s
        if np.linalg.cond(Z) > self.cond_thr:
            return False, "ill_conditioned"
        B_hat, _, _, _ = np.linalg.lstsq(Z, E, rcond=None)
        if float(np.linalg.norm(B_hat, 2)) >= self.matrix_spec_thr:
            return False, "interaction_matrix"
        if self.sv1_cutoff is not None:
            Rw = (R_m @ self.whitener) if self.whitener is not None else R_m
            sv_r = np.linalg.svd(Rw, compute_uv=False)
            lead_frac = float((sv_r[0] ** 2) / (np.sum(sv_r ** 2) + 1e-12))
            lead_rms = float(sv_r[0] / math.sqrt(R_m.shape[0]))
            if lead_frac > self.sv1_cutoff and lead_rms > self.sv1_mag_floor:
                return False, "external_spectral_energy"
        return True, "ok"


@dataclass
class InterruptibleRangefinderV2:
    """O(dr) two-phase rangefinder learner with unique-row interruptible
    fair challenger (32-fit / 32-eval, explicit buffer release).
    """

    d: int
    r: int = 16
    fit_window: int = 32
    eval_window: int = 32
    replace_margin: float = 0.95
    surprise_mult: float = 1.5
    surprise_streak: int = 3

    U0: Optional[np.ndarray] = field(init=False, default=None)
    M: Optional[np.ndarray] = field(init=False, default=None)
    _X_buf: Optional[np.ndarray] = field(init=False, default=None)
    _Y_buf: Optional[np.ndarray] = field(init=False, default=None)
    _buf_n: int = field(init=False, default=0)
    _rec_rows: List[Tuple[int, np.ndarray, np.ndarray]] = field(init=False, default_factory=list)
    _c_rows: List[Tuple[int, np.ndarray, np.ndarray]] = field(init=False, default_factory=list)
    _Uc: Optional[np.ndarray] = field(init=False, default=None)
    _Mc: Optional[np.ndarray] = field(init=False, default=None)
    _inc_ev: List[float] = field(init=False, default_factory=list)
    _chl_ev: List[float] = field(init=False, default_factory=list)
    _err_ema: float = field(init=False, default=0.0)
    _jump_cnt: int = field(init=False, default=0)
    _t: int = field(init=False, default=0)
    replacements: int = field(init=False, default=0)
    early_flags: int = field(init=False, default=0)
    fits: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self._X_buf = np.empty((self.fit_window, self.d), dtype=np.float32)
        self._Y_buf = np.empty((self.fit_window, self.d), dtype=np.float32)

    def step(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        """Strictly causal predict-then-update step (copies retained x/y arrays)."""
        x_in = np.asarray(x, dtype=np.float32)
        y_in = np.asarray(y, dtype=np.float32)
        t = self._t
        self._t += 1

        if self.U0 is None or self.M is None:
            assert self._X_buf is not None and self._Y_buf is not None
            pred = np.zeros(self.d, dtype=np.float32)
            err = float(np.linalg.norm(y_in))
            self._X_buf[self._buf_n] = x_in
            self._Y_buf[self._buf_n] = y_in
            self._buf_n += 1
            if self._buf_n >= self.fit_window:
                _, _, Vt_y = np.linalg.svd(self._Y_buf, full_matrices=False)
                self.U0 = Vt_y[: self.r, :].T.copy().astype(np.float32)
                self.M = np.zeros((self.r, self.d), dtype=np.float32)
                Z_buf = self._Y_buf @ self.U0
                for _ in range(15):
                    for bi in range(self.fit_window):
                        xb = self._X_buf[bi]
                        denom_b = float(np.dot(xb, xb)) + 1e-6
                        self.M += (0.9 / denom_b) * np.outer(Z_buf[bi] - self.M @ xb, xb)
                self._X_buf = None
                self._Y_buf = None
                self._err_ema = err
            return pred, err

        pred = self.U0 @ (self.M @ x_in)
        err = float(np.linalg.norm(y_in - pred))
        denom = float(np.dot(x_in, x_in)) + 1e-6

        if t >= 64 and err > self.surprise_mult * max(self._err_ema, 0.04):
            self._jump_cnt += 1
            if self._jump_cnt >= self.surprise_streak:
                self.early_flags += 1
                self._jump_cnt = 0
                # Copy preceding rows strictly excluding current t (appended below)
                self._c_rows = list(self._rec_rows[-(self.fit_window // 2) :])
                self._Uc = None
                self._Mc = None
                self._inc_ev = []
                self._chl_ev = []
        else:
            self._jump_cnt = 0

        self._err_ema = 0.95 * self._err_ema + 0.05 * err
        self.M += (1.0 / denom) * np.outer(self.U0.T @ y_in - self.M @ x_in, x_in)
        x_own = x_in.copy()
        y_own = y_in.copy()
        self._rec_rows.append((t, x_own, y_own))
        if len(self._rec_rows) > self.fit_window:
            self._rec_rows.pop(0)

        if self._Uc is None or self._Mc is None:
            self._c_rows.append((t, x_own, y_own))
            if len(self._c_rows) >= self.fit_window:
                use = self._c_rows[-self.fit_window :]
                assert len({rw[0] for rw in use}) == self.fit_window
                Xc = np.vstack([rw[1] for rw in use])
                Yc = np.vstack([rw[2] for rw in use])
                _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                self._Uc = Vt_c[: self.r, :].T.copy().astype(np.float32)
                self._Mc = np.zeros((self.r, self.d), dtype=np.float32)
                Zc = Yc @ self._Uc
                for _ in range(10):
                    for bi in range(self.fit_window):
                        xb = Xc[bi]
                        denom_b = float(np.dot(xb, xb)) + 1e-6
                        self._Mc += (0.9 / denom_b) * np.outer(Zc[bi] - self._Mc @ xb, xb)
                self.fits += 1
                self._c_rows = []
                self._inc_ev = []
                self._chl_ev = []
        else:
            self._inc_ev.append(err)
            self._chl_ev.append(float(np.linalg.norm(y_in - self._Uc @ (self._Mc @ x_in))))
            self._Mc += (1.0 / denom) * np.outer(self._Uc.T @ y_in - self._Mc @ x_in, x_in)
            if len(self._inc_ev) >= self.eval_window:
                if float(np.mean(self._chl_ev)) < self.replace_margin * float(np.mean(self._inc_ev)):
                    self.U0, self.M = self._Uc, self._Mc
                    self.replacements += 1
                self._Uc = None
                self._Mc = None
                self._inc_ev = []
                self._chl_ev = []

        return pred, err


class VersionedProvisionalMemoryV2:
    """Versioned provisional store with atomic validation before mutation,
    separate accepted/resolved version tracking, stale-stage invalidation on
    commit, idempotent feedback/commit deduplication, save/reload support,
    and Hedge blending fed by independent checks.
    """

    def __init__(
        self,
        init_mem: np.ndarray,
        grid_w: Tuple[float, ...] = (0.00, 0.10, 0.25, 0.50),
        max_feedback_lateness: Optional[int] = 1024,
    ) -> None:
        self.mem = np.array(init_mem, dtype=np.float64, copy=True)
        self.grid_w = np.asarray(grid_w, dtype=np.float64)
        self.log_w = np.zeros(len(grid_w), dtype=np.float64)
        self.prov: Dict[int, Tuple[int, np.ndarray]] = {}
        self.max_accepted_vid: Dict[int, int] = {}
        self.max_resolved_vid: Dict[int, int] = {}
        self.max_feedback_lateness = max_feedback_lateness
        self._fb_watermark: Dict[int, int] = {}
        self._fb_contiguous_wm: Dict[int, int] = {}
        self._fb_ooo: Dict[int, set[int]] = {}
        self._fb_recent: Dict[int, set[int]] = {}
        self._fb_max_vid: Dict[int, int] = {}
        self.duplicate_feedback = 0
        self.expired_late_feedback = 0
        self.seen_commit_ids: set[Tuple[int, int]] = set()
        self.unresolved_versions = 0
        self.updates = 0

    @property
    def seen_feedback_ids(self) -> set[Tuple[int, int]]:
        """Out-of-order feedback IDs strictly above each fact's contiguous watermark."""
        return {(f, v) for f, s in self._fb_ooo.items() for v in s}

    def _is_feedback_seen(self, fid: int, vid: int) -> bool:
        if vid <= self._fb_watermark.get(fid, -1):
            return True
        if vid in self._fb_recent.get(fid, ()):
            return True
        return vid in self._fb_ooo.get(fid, ())

    def _record_feedback_id(self, fid: int, vid: int) -> None:
        wm = self._fb_watermark.get(fid, -1)
        cwm = self._fb_contiguous_wm.get(fid, -1)
        max_v = max(self._fb_max_vid.get(fid, -1), vid)
        self._fb_max_vid[fid] = max_v
        # Always track exact membership inside the bounded recent window (fixes 671733e gap retry)
        rec = self._fb_recent.setdefault(fid, set())
        rec.add(vid)
        if self.max_feedback_lateness is not None:
            cutoff = max_v - self.max_feedback_lateness
            drop_r = [v for v in rec if v <= cutoff]
            for v in drop_r:
                rec.remove(v)
        if vid <= wm:
            return
        ooo = self._fb_ooo.setdefault(fid, set())
        ooo.add(vid)
        while (wm + 1) in ooo:
            wm += 1
            ooo.remove(wm)
            if cwm + 1 == wm:
                cwm = wm
        if self.max_feedback_lateness is not None and (vid - wm) > self.max_feedback_lateness:
            new_wm = vid - self.max_feedback_lateness
            drop = [v for v in ooo if v <= new_wm]
            for v in drop:
                ooo.remove(v)
            wm = new_wm
            while (wm + 1) in ooo:
                wm += 1
                ooo.remove(wm)
        self._fb_watermark[fid] = wm
        self._fb_contiguous_wm[fid] = cwm
        if not ooo:
            self._fb_ooo.pop(fid, None)

    def _validate_vec(self, fid: int, arr: np.ndarray, name: str) -> np.ndarray:
        if fid < 0 or fid >= self.mem.shape[0]:
            raise IndexError(f"Invalid fact id {fid}")
        v = np.asarray(arr, dtype=np.float64)
        if v.shape != (self.mem.shape[1],):
            raise ValueError(f"{name} shape {v.shape} does not match fact dim ({self.mem.shape[1]},)")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{name} contains non-finite values")
        return v

    def current_weight(self) -> float:
        p = np.exp(self.log_w)
        p /= np.sum(p)
        return float(np.dot(p, self.grid_w))

    def read(self, fid: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Returns `(served_pred, saved_candidate_preds)` before any update."""
        m_vec = self.mem[fid]
        if fid not in self.prov:
            return m_vec.copy(), None
        _, p_vec = self.prov[fid]
        cands = np.vstack([(1.0 - gw) * m_vec + gw * p_vec for gw in self.grid_w])
        w = self.current_weight()
        return (1.0 - w) * m_vec + w * p_vec, cands

    def stage(self, fid: int, vid: int, prop: np.ndarray) -> bool:
        """Validate and stage a copy of `prop` if `vid` is strictly newer."""
        v = self._validate_vec(fid, prop, "prop")
        last_r = self.max_resolved_vid.get(fid, -1)
        last_a = self.max_accepted_vid.get(fid, -1)
        cur_s = self.prov[fid][0] if fid in self.prov else -1
        if vid <= max(last_a, last_r, cur_s):
            self.unresolved_versions += 1
            return False
        self.prov[fid] = (vid, v.copy())
        return True

    def resolve_versioned(
        self,
        fid: int,
        vid: int,
        accepted: bool,
        prop: np.ndarray,
        saved_cands: Optional[np.ndarray] = None,
        indep_target: Optional[np.ndarray] = None,
        commit_write: bool = True,
        clear_older_on_accept: bool = True,
    ) -> bool:
        # 1. Validate ALL inputs BEFORE touching any ID set or state!
        v_prop = self._validate_vec(fid, prop, "prop")
        v_tgt: Optional[np.ndarray] = None
        if indep_target is not None:
            v_tgt = self._validate_vec(fid, indep_target, "indep_target")
        cands_arr: Optional[np.ndarray] = None
        if saved_cands is not None:
            cands_arr = np.asarray(saved_cands, dtype=np.float64)
            if cands_arr.shape != (len(self.grid_w), self.mem.shape[1]) or not np.all(np.isfinite(cands_arr)):
                raise ValueError(f"saved_cands invalid shape {cands_arr.shape} or non-finite")

        key = (fid, vid)
        last_a = self.max_accepted_vid.get(fid, -1)
        last_r = self.max_resolved_vid.get(fid, -1)
        cur_s = self.prov[fid][0] if fid in self.prov else -1
        if commit_write:
            if vid <= max(last_a, last_r) or key in self.seen_commit_ids or (cur_s > vid):
                self.unresolved_versions += 1
                return False
        else:
            if self._is_feedback_seen(fid, vid):
                cwm = self._fb_contiguous_wm.get(fid, -1)
                if vid <= cwm or vid in self._fb_ooo.get(fid, ()) or vid in self._fb_recent.get(fid, ()):
                    self.duplicate_feedback += 1
                else:
                    self.expired_late_feedback += 1
                self.unresolved_versions += 1
                return False

        # 2. Apply state transition atomically after all checks pass
        if cands_arr is not None and v_tgt is not None and not self._is_feedback_seen(fid, vid):
            losses = np.sum((cands_arr - v_tgt[None, :]) ** 2, axis=1)
            self.log_w = 0.92 * self.log_w - 2.0 * losses
            self.log_w -= np.max(self.log_w)
            self._record_feedback_id(fid, vid)
            self.updates += 1

        if commit_write:
            self.max_resolved_vid[fid] = max(last_r, vid)
            # Prune watermark-dominated commit IDs so memory stays O(n_facts)!
            if len(self.seen_commit_ids) > 4 * self.mem.shape[0]:
                self.seen_commit_ids = {
                    (f_i, v_i) for (f_i, v_i) in self.seen_commit_ids
                    if v_i > self.max_resolved_vid.get(f_i, -1)
                }
            if accepted:
                self.mem[fid] = 0.7 * self.mem[fid] + 0.3 * v_prop
                self.max_accepted_vid[fid] = max(last_a, vid)
                if clear_older_on_accept and cur_s <= vid:
                    self.prov.pop(fid, None)
            elif clear_older_on_accept and cur_s <= vid:
                # Rejecting v2 also supersedes older staged v1 barred from commit
                self.prov.pop(fid, None)
        return True

    def save_state(self) -> Dict[str, Any]:
        return {
            "mem": self.mem.tolist(),
            "grid_w": self.grid_w.tolist(),
            "log_w": self.log_w.tolist(),
            "prov": {str(k): [int(v[0]), v[1].tolist()] for k, v in self.prov.items()},
            "max_accepted_vid": {str(k): int(v) for k, v in self.max_accepted_vid.items()},
            "max_resolved_vid": {str(k): int(v) for k, v in self.max_resolved_vid.items()},
            "seen_commit_ids": [list(x) for x in sorted(self.seen_commit_ids)],
            "max_feedback_lateness": self.max_feedback_lateness,
            "fb_watermark": {str(k): int(v) for k, v in self._fb_watermark.items()},
            "fb_contiguous_wm": {str(k): int(v) for k, v in self._fb_contiguous_wm.items()},
            "fb_ooo": {str(k): sorted(int(x) for x in v) for k, v in self._fb_ooo.items()},
            "fb_recent": {str(k): sorted(int(x) for x in v) for k, v in self._fb_recent.items()},
            "fb_max_vid": {str(k): int(v) for k, v in self._fb_max_vid.items()},
            "duplicate_feedback": int(self.duplicate_feedback),
            "expired_late_feedback": int(self.expired_late_feedback),
            "seen_feedback_ids": [list(x) for x in sorted(self.seen_feedback_ids)],
            "updates": int(self.updates),
            "unresolved_versions": int(self.unresolved_versions),
        }

    @classmethod
    def load_state(cls, state: Dict[str, Any]) -> "VersionedProvisionalMemoryV2":
        obj = cls(
            np.asarray(state["mem"], dtype=np.float64),
            tuple(state["grid_w"]),
            max_feedback_lateness=state.get("max_feedback_lateness", 1024),
        )
        obj.log_w = np.asarray(state["log_w"], dtype=np.float64)
        obj.prov = {int(k): (int(v[0]), np.asarray(v[1], dtype=np.float64)) for k, v in state["prov"].items()}
        obj.max_accepted_vid = {int(k): int(v) for k, v in state["max_accepted_vid"].items()}
        obj.max_resolved_vid = {int(k): int(v) for k, v in state["max_resolved_vid"].items()}
        obj.seen_commit_ids = {(int(a), int(b)) for a, b in state["seen_commit_ids"]}
        if "fb_watermark" in state:
            obj._fb_watermark = {int(k): int(v) for k, v in state["fb_watermark"].items()}
            obj._fb_contiguous_wm = {
                int(k): int(v)
                for k, v in state.get("fb_contiguous_wm", state["fb_watermark"]).items()
            }
            obj._fb_ooo = {int(k): {int(x) for x in v} for k, v in state.get("fb_ooo", {}).items() if v}
            obj._fb_recent = {int(k): {int(x) for x in v} for k, v in state.get("fb_recent", {}).items() if v}
            obj._fb_max_vid = {int(k): int(v) for k, v in state.get("fb_max_vid", {}).items()}
            obj.duplicate_feedback = int(state.get("duplicate_feedback", 0))
            obj.expired_late_feedback = int(state.get("expired_late_feedback", 0))
        else:
            for a, b in state.get("seen_feedback_ids", []):
                obj._record_feedback_id(int(a), int(b))
        obj.updates = int(state["updates"])
        obj.unresolved_versions = int(state["unresolved_versions"])
        return obj


_DEST_LOCKS_GUARD = threading.Lock()
_DEST_LOCKS: Dict[str, threading.Lock] = {}


def _dest_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path.resolve()))
    with _DEST_LOCKS_GUARD:
        lk = _DEST_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _DEST_LOCKS[key] = lk
        return lk


@contextlib.contextmanager
def _cross_process_file_lock(dest: Path, timeout_s: float = 30.0):
    """Cross-process advisory file lock with bounded exponential-jitter backoff
    (avoids Windows `msvcrt.LK_LOCK` Errno 36 deadlock after 10s contention).
    """
    import random
    import time as _time

    lock_path = dest.with_name(dest.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = _time.monotonic() + float(timeout_s)
    delay = 0.002
    with open(lock_path, "a+b") as lf:
        if os.name == "nt":
            import msvcrt

            while True:
                lf.seek(0)
                try:
                    msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if _time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring lock {lock_path}")
                    _time.sleep(delay * (0.5 + random.random()))
                    delay = min(0.05, delay * 1.5)
            try:
                yield
            finally:
                lf.seek(0)
                msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if _time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring lock {lock_path}")
                    _time.sleep(delay * (0.5 + random.random()))
                    delay = min(0.05, delay * 1.5)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


class ImmutableIndexStoreV2:
    """Thread-safe atomic snapshot publisher for zero-torn-read retrieval.
    Copies all owned arrays and captures calibration constants per version.
    """

    def __init__(self, migrator: RollingIndexMigrator, Y_init: np.ndarray, X_mig: np.ndarray, mask_init: np.ndarray) -> None:
        self._lock = threading.Lock()
        self._X_mig = np.array(X_mig, dtype=np.float32, copy=True)
        self._cal = (float(migrator.mu_nat), float(migrator.sd_nat), float(migrator.mu_mig), float(migrator.sd_mig))
        self._version = 0
        self._parent_digest: Optional[str] = None
        self._committed_keys: Dict[str, Tuple[int, str]] = {}
        self._Y = np.array(Y_init, dtype=np.float32, copy=True)
        self._mask = np.array(mask_init, dtype=bool, copy=True)

    def publish_batch_idempotent(
        self,
        indices: np.ndarray,
        new_vecs: np.ndarray,
        idempotency_key: str,
        payload_hash: str = "",
    ) -> Tuple[int, bool]:
        """Atomically publish a batch at most once per `idempotency_key` (5937ee4).

        Returns `(version, was_duplicate)`:
        - If `idempotency_key` is already committed with the same `payload_hash`,
          returns `(committed_version, True)` without advancing `_version`.
        - If `idempotency_key` is already committed with a different `payload_hash`,
          raises `ValueError`.
        """
        key = str(idempotency_key)
        if not key:
            raise ValueError("idempotency_key must be non-empty")
        p_hash = str(payload_hash)
        idx = np.asarray(indices, dtype=np.int64)
        vecs = np.asarray(new_vecs, dtype=np.float32)
        if idx.ndim != 1 or vecs.ndim != 2 or vecs.shape[0] != idx.shape[0] or vecs.shape[1] != self._Y.shape[1]:
            raise ValueError(f"Invalid batch shapes: indices={idx.shape}, new_vecs={vecs.shape}")
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self._Y.shape[0]):
            raise IndexError("Batch index out of bounds")
        if not np.all(np.isfinite(vecs)):
            raise ValueError("new_vecs contains non-finite values")
        with self._lock:
            existing = self._committed_keys.get(key)
            if existing is not None:
                prev_ver, prev_hash = existing
                if prev_hash != p_hash:
                    raise ValueError(
                        f"Conflicting idempotency_key {key!r}: {prev_hash[:12]} != {p_hash[:12]}"
                    )
                return prev_ver, True
            nY = self._Y.copy()
            nM = self._mask.copy()
            nY[idx] = vecs
            nM[idx] = False
            self._Y = nY
            self._mask = nM
            self._version += 1
            self._committed_keys[key] = (self._version, p_hash)
            return self._version, False

    def publish_batch(self, indices: np.ndarray, new_vecs: np.ndarray) -> int:
        idx = np.asarray(indices, dtype=np.int64)
        vecs = np.asarray(new_vecs, dtype=np.float32)
        if idx.ndim != 1 or vecs.ndim != 2 or vecs.shape[0] != idx.shape[0] or vecs.shape[1] != self._Y.shape[1]:
            raise ValueError(f"Invalid batch shapes: indices={idx.shape}, new_vecs={vecs.shape}")
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self._Y.shape[0]):
            raise IndexError("Batch index out of bounds")
        if not np.all(np.isfinite(vecs)):
            raise ValueError("new_vecs contains non-finite values")
        with self._lock:
            nY = self._Y.copy()
            nM = self._mask.copy()
            nY[idx] = vecs
            nM[idx] = False
            self._Y = nY
            self._mask = nM
            self._version += 1
            return self._version

    def snapshot_and_score(self, Y_q: np.ndarray, calibrated: bool = True) -> Tuple[int, np.ndarray]:
        with self._lock:
            ver = self._version
            Y_s = self._Y
            M_s = self._mask
            X_s = self._X_mig
            mu_n, sd_n, mu_m, sd_m = self._cal
        sn = Y_q @ Y_s.T
        sm = Y_q @ X_s.T
        if not calibrated or (not np.any(M_s)) or np.all(M_s):
            return ver, np.where(M_s[None, :], sm, sn)
        is_n = ~M_s
        out = np.empty_like(sn)
        out[:, is_n] = (sn[:, is_n] - mu_n) / sd_n
        out[:, M_s] = (sm[:, M_s] - mu_m) / sd_m
        return ver, out

    @staticmethod
    def _snapshot_digest(
        ver: int,
        Y_s: np.ndarray,
        M_s: np.ndarray,
        X_s: np.ndarray,
        cal: np.ndarray,
        committed_keys_json: str = "",
    ) -> str:
        h = hashlib.sha256()
        h.update(np.asarray([ver], dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(Y_s, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(M_s, dtype=bool).tobytes())
        h.update(np.ascontiguousarray(X_s, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(cal, dtype=np.float64).tobytes())
        if committed_keys_json:
            h.update(committed_keys_json.encode("utf-8"))
        return h.hexdigest()

    def save_checkpoint(self, path: Path | str) -> int:
        """Atomically persist current snapshot version with per-destination lock,
        monotonic on-disk version guard, and equal-version content-digest
        conflict detection (0a3e95c).
        - If disk_ver > ver: refuse rollback and return disk_ver.
        - If disk_ver == ver and digest matches: idempotent retry, return ver.
        - If disk_ver == ver and digest differs: raise ValueError (conflict).
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _dest_lock(dest), _cross_process_file_lock(dest):
            with self._lock:
                ver = self._version
                Y_s = self._Y.copy()
                M_s = self._mask.copy()
                X_s = self._X_mig.copy()
                cal = np.asarray(self._cal, dtype=np.float64)
                parent_dig = self._parent_digest
                ckeys_json = json.dumps(
                    {k: [int(v[0]), str(v[1])] for k, v in sorted(self._committed_keys.items())},
                    separators=(",", ":"),
                )
            cur_digest = self._snapshot_digest(ver, Y_s, M_s, X_s, cal, ckeys_json if self._committed_keys else "")
            if dest.exists():
                with np.load(dest, allow_pickle=False) as existing:
                    disk_ver = int(existing["version"][0])
                    if "digest" in existing:
                        disk_digest = str(existing["digest"].item())
                    else:
                        disk_ck = str(existing["committed_keys"].item()) if "committed_keys" in existing else ""
                        disk_digest = self._snapshot_digest(
                            disk_ver, existing["Y"], existing["mask"], existing["X_mig"], existing["cal"], disk_ck
                        )
                    if disk_ver > ver:
                        return disk_ver
                    if disk_ver == ver:
                        if disk_digest == cur_digest:
                            with self._lock:
                                self._parent_digest = cur_digest
                            return ver
                        raise ValueError(
                            f"Divergent checkpoint conflict at version {ver}: "
                            f"disk={disk_digest[:12]} != current={cur_digest[:12]}"
                        )
                    # Reject stale or unparented branches even when local version is higher (671733e, 87ad1f2)
                    if parent_dig != disk_digest:
                        raise ValueError(
                            f"Stale/unparented branch conflict saving v{ver}: "
                            f"disk={disk_digest[:12]} (v{disk_ver}) != parent={str(parent_dig)[:12]}"
                        )
            fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=dest.name + ".", suffix=".tmp.npz")
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as f:
                    np.savez(
                        f,
                        version=np.asarray([ver], dtype=np.int64),
                        Y=Y_s,
                        mask=M_s,
                        X_mig=X_s,
                        cal=cal,
                        digest=np.asarray(cur_digest),
                        committed_keys=np.asarray(ckeys_json),
                    )
                    f.flush()
                    os.fsync(f.fileno())
                for attempt in range(10):
                    try:
                        os.replace(tmp, dest)
                        break
                    except PermissionError:
                        if attempt == 9:
                            raise
                        import time as _time
                        _time.sleep(0.005 * (attempt + 1))
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            with self._lock:
                self._parent_digest = cur_digest
            return ver

    @classmethod
    def load_checkpoint(cls, path: Path | str) -> "ImmutableIndexStoreV2":
        dest = Path(path)
        with _dest_lock(dest), _cross_process_file_lock(dest):
            with np.load(dest, allow_pickle=False) as data:
                mig = RollingIndexMigrator()
                cal = data["cal"]
                mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = (
                    float(cal[0]), float(cal[1]), float(cal[2]), float(cal[3])
                )
                Y_arr = np.array(data["Y"], copy=True)
                X_arr = np.array(data["X_mig"], copy=True)
                M_arr = np.array(data["mask"], copy=True)
                ver = int(data["version"][0])
                has_ck = "committed_keys" in data
                ck_str = str(data["committed_keys"].item()) if has_ck else ""
                has_dig = "digest" in data
                dig_str = str(data["digest"].item()) if has_dig else ""
        store = cls(mig, Y_arr, X_arr, M_arr)
        store._version = ver
        if has_ck:
            raw_ck = json.loads(ck_str)
            store._committed_keys = {str(k): (int(v[0]), str(v[1])) for k, v in raw_ck.items()}
        if has_dig:
            store._parent_digest = dig_str
        else:
            store._parent_digest = cls._snapshot_digest(
                store._version, Y_arr, M_arr, X_arr, cal, ck_str
            )
        return store
