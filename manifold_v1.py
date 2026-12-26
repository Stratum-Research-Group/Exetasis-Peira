#!/usr/bin/env python3
"""
manifold_v1.py — Unified reference module integrating the 5 validated
Exetasis-Peira / AI Manifold mechanisms:

  1. `wait_tight` 2-step LRU historical recall cache (causal, R75/R76)
  2. Scale-invariant dimensionless leverage readiness (R76)
  3. Streaming RLS provisional learner + subspace-iteration (`power_iter`)
     low-rank consolidation into `(U, V)` factors (R73/R75)
  4. Semi-orthogonal Procrustes + `global_fixed_zscore` rolling index migrator
     supporting both equal- and unequal-dimension bi-encoders (R70–R77)
  5. Causal two-means dispersion + token-bucket evidence auditor (R74/R75)

No resident d x d matrices are held when idle; provisional RLS state (F_temp,
P_temp) is allocated only while adapting and freed immediately upon promotion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _rls_update_f32(
    F: np.ndarray,
    P: np.ndarray,
    x: np.ndarray,
    r: np.ndarray,
    forget: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    if forget != 1.0:
        P /= forget
    return F, P


def _subspace_iter_svd(
    A: np.ndarray,
    r_max: int = 16,
    n_iter: int = 6,
    seed: int = 78001,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = A.shape[0]
    r_eff = min(r_max, d)
    Q, _ = np.linalg.qr(rng.normal(size=(d, r_eff)).astype(np.float32))
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(A @ Q)
        Q, _ = np.linalg.qr(A.T @ Z)
    Ub, Sb, Vtb = np.linalg.svd(A @ Q, full_matrices=False)
    return Ub, Sb, Vtb @ Q.T


def _two_means_scores(obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    K = obs.shape[0]
    D2 = np.sum((obs[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(D2)), D2.shape)
    c0, c1 = obs[i0].copy(), obs[i1].copy()
    lbl = np.zeros(K, dtype=np.int64)
    for _ in range(10):
        d0 = np.sum((obs - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((obs - c1[None, :]) ** 2, axis=1)
        lbl = (d1 < d0).astype(np.int64)
        if np.any(lbl == 0):
            c0 = obs[lbl == 0].mean(axis=0)
        if np.any(lbl == 1):
            c1 = obs[lbl == 1].mean(axis=0)
    sep2 = float(np.sum((c0 - c1) ** 2))
    within = float(
        np.mean([np.sum((obs[i] - (c0 if lbl[i] == 0 else c1)) ** 2) for i in range(K)])
    )
    return c0, c1, sep2 / max(within, 1e-8), float(np.mean(D2[~np.eye(K, dtype=bool)]))


@dataclass
class AdaptiveManifoldOperator:
    """Online residual operator adapter with:
      - `wait_tight` 2-step LRU historical recall cache
      - scale-invariant dimensionless leverage readiness (`h_t` EMA)
      - streaming RLS provisional learner freed upon `power_iter` consolidation
    """

    F0: np.ndarray
    rank_grid: Tuple[int, ...] = (2, 4, 8, 16)
    cache_size: int = 4
    energy_threshold: float = 0.92
    min_temp_steps: int = 64
    max_temp_steps: int = 140
    leverage_threshold: float = 0.62
    leverage_ema_alpha: float = 0.10
    p0: float = 100.0
    wait_ratio: float = 0.35
    wait_abs_norm: float = 0.12
    trigger_rel: float = 0.108
    wait_rel: float = 0.096
    power_iters: int = 6
    seed: int = 78001
    reset_pending_on_gap: bool = True

    d: int = field(init=False)
    cur_U: np.ndarray = field(init=False)
    cur_V: np.ndarray = field(init=False)
    cache: List[Tuple[np.ndarray, np.ndarray]] = field(init=False, default_factory=list)
    F_temp: Optional[np.ndarray] = field(init=False, default=None)
    P_temp: Optional[np.ndarray] = field(init=False, default=None)
    temp_active: bool = field(init=False, default=False)
    temp_steps: int = field(init=False, default=0)
    lev_ema: float = field(init=False, default=1.0)
    roll_norm_err: float = field(init=False, default=0.0)
    pending_ci: int = field(init=False, default=-1)
    pending_cnt: int = field(init=False, default=0)
    waiting: bool = field(init=False, default=False)
    t: int = field(init=False, default=0)
    hits: int = field(init=False, default=0)
    promotions_by_leverage: int = field(init=False, default=0)
    promotions_by_timeout: int = field(init=False, default=0)
    peak_dynamic_bytes: int = field(init=False, default=0)
    peak_total_bytes: int = field(init=False, default=0)
    current_rank: int = field(init=False, default=2)

    def __post_init__(self) -> None:
        self.F0 = np.asarray(self.F0, dtype=np.float32)
        self.d = int(self.F0.shape[0])
        r0 = self.rank_grid[0]
        self.cur_U = np.zeros((self.d, r0), dtype=np.float32)
        self.cur_V = np.zeros((self.d, r0), dtype=np.float32)
        self.current_rank = r0
        self._update_peak_bytes()

    def dynamic_bytes(self) -> int:
        b = int(self.cur_U.nbytes + self.cur_V.nbytes)
        for cu, cv in self.cache:
            b += int(cu.nbytes + cv.nbytes)
        if self.F_temp is not None:
            b += int(self.F_temp.nbytes)
        if self.P_temp is not None:
            b += int(self.P_temp.nbytes)
        return b

    def idle_bytes(self) -> int:
        b = int(self.cur_U.nbytes + self.cur_V.nbytes)
        for cu, cv in self.cache:
            b += int(cu.nbytes + cv.nbytes)
        return b

    def byte_breakdown(self) -> Dict[str, int]:
        f0_b = int(self.F0.nbytes)
        act_b = int(self.cur_U.nbytes + self.cur_V.nbytes)
        cache_b = sum(int(cu.nbytes + cv.nbytes) for cu, cv in self.cache)
        temp_b = 0
        if self.F_temp is not None:
            temp_b += int(self.F_temp.nbytes)
        if self.P_temp is not None:
            temp_b += int(self.P_temp.nbytes)
        # Approximate QR workspace for rank_grid[-1] subspace iteration
        r_max = min(self.rank_grid[-1], self.d)
        svd_ws_b = int(2 * self.d * r_max * 4 + r_max * r_max * 4) if self.temp_active else 0
        return {
            "F0_bytes": f0_b,
            "active_factors_bytes": act_b,
            "cache_bytes": cache_b,
            "temporaries_bytes": temp_b,
            "svd_workspace_bytes": svd_ws_b,
            "idle_dynamic_bytes": act_b + cache_b,
            "dynamic_bytes": act_b + cache_b + temp_b,
            "total_bytes": f0_b + act_b + cache_b + temp_b + svd_ws_b,
        }

    def _clear_pending(self) -> None:
        self.pending_ci = -1
        self.pending_cnt = 0
        self.waiting = False

    def _update_peak_bytes(self) -> None:
        bd = self.byte_breakdown()
        if bd["dynamic_bytes"] > self.peak_dynamic_bytes:
            self.peak_dynamic_bytes = bd["dynamic_bytes"]
        if bd["total_bytes"] > self.peak_total_bytes:
            self.peak_total_bytes = bd["total_bytes"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        base = self.F0 @ x
        if self.temp_active and self.F_temp is not None:
            return base + self.F_temp @ x
        return base + self.cur_U @ (self.cur_V.T @ x)

    def step(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        """Strictly causal predict-then-update step.
        Returns `(y_hat, error_norm)` computed strictly BEFORE seeing `y` for updates.
        """
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        x_norm = max(float(np.linalg.norm(x)), 1e-8)
        x_n = x / x_norm
        base = self.F0 @ x
        r_true = y - base
        r_n = r_true / x_norm

        pred_lr = base + self.cur_U @ (self.cur_V.T @ x)
        e_lr = float(np.linalg.norm(y - pred_lr))
        e_lr_n = e_lr / x_norm

        if self.temp_active and self.F_temp is not None and self.P_temp is not None:
            y_hat = base + self.F_temp @ x
            err = float(np.linalg.norm(y - y_hat))
            # Scale-invariant dimensionless leverage h_t in [0, 1]
            Px = self.P_temp @ x_n
            quad = float(np.dot(x_n, Px))
            h_t = quad / (1.0 + quad)
            self.lev_ema = (1.0 - self.leverage_ema_alpha) * self.lev_ema + self.leverage_ema_alpha * h_t
            self.F_temp, self.P_temp = _rls_update_f32(self.F_temp, self.P_temp, x_n, r_n, forget=1.0)
            self.temp_steps += 1
        else:
            y_hat = pred_lr
            err = e_lr

        self.roll_norm_err = 0.8 * self.roll_norm_err + 0.2 * e_lr_n
        self.t += 1

        # 1. `wait_tight` 2-step causal LRU cache check
        if (not self.temp_active) and self.cache and self.roll_norm_err > self.wait_rel:
            best_ci, best_ce_n = -1, e_lr_n
            for ci, (cu, cv) in enumerate(self.cache):
                ce_n = float(np.linalg.norm(y - (base + cu @ (cv.T @ x)))) / x_norm
                if ce_n < self.wait_ratio * best_ce_n and ce_n < self.wait_abs_norm:
                    best_ce_n = ce_n
                    best_ci = ci
            if best_ci >= 0 and best_ci == self.pending_ci:
                self.pending_cnt += 1
                self.waiting = True
                if self.pending_cnt >= 2:
                    cu, cv = self.cache.pop(best_ci)
                    self.cache.append((self.cur_U, self.cur_V))
                    self.cur_U, self.cur_V = cu, cv
                    self.current_rank = int(cu.shape[1])
                    self.roll_norm_err = 0.0
                    self.pending_ci = -1
                    self.pending_cnt = 0
                    self.waiting = False
                    self.hits += 1
                    self._update_peak_bytes()
                    return y_hat, err
            elif best_ci >= 0:
                self.pending_ci = best_ci
                self.pending_cnt = 1
                self.waiting = True
                return y_hat, err
            else:
                self._clear_pending()
        else:
            if self.reset_pending_on_gap:
                self._clear_pending()
            else:
                self.waiting = False

        # 2. Launch provisional streaming RLS learner if drift persists
        if (not self.temp_active) and (not self.waiting) and self.t >= 20 and self.roll_norm_err > self.trigger_rel:
            self._clear_pending()
            self.temp_active = True
            self.temp_steps = 0
            self.lev_ema = 1.0
            self.F_temp = np.zeros((self.d, self.d), dtype=np.float32)
            self.P_temp = np.eye(self.d, dtype=np.float32) * self.p0
            self.F_temp, self.P_temp = _rls_update_f32(self.F_temp, self.P_temp, x_n, r_n, forget=1.0)
            self._update_peak_bytes()

        # 3. Scale-invariant leverage promotion + subspace-iteration consolidation
        if self.temp_active and self.F_temp is not None and self.P_temp is not None:
            hit_lev = (self.temp_steps >= self.min_temp_steps and self.lev_ema < self.leverage_threshold)
            hit_to = (self.temp_steps >= self.max_temp_steps)
            if hit_lev or hit_to:
                if hit_lev:
                    self.promotions_by_leverage += 1
                else:
                    self.promotions_by_timeout += 1
                Ud, Sd, Vtd = _subspace_iter_svd(
                    self.F_temp,
                    r_max=self.rank_grid[-1],
                    n_iter=self.power_iters,
                    seed=self.seed + self.t,
                )
                cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
                cr = self.rank_grid[-1]
                for rc in self.rank_grid:
                    if float(cum[rc - 1]) >= self.energy_threshold:
                        cr = rc
                        break
                if float(np.linalg.norm(self.cur_U)) > 1e-5:
                    self.cache.append((self.cur_U, self.cur_V))
                    if len(self.cache) > self.cache_size:
                        self.cache.pop(0)
                    self._clear_pending()
                self.cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32)
                self.cur_V = Vtd[:cr, :].T.astype(np.float32)
                self.current_rank = cr
                # Immediately free temporary d x d matrices!
                self.temp_active = False
                self.F_temp = None
                self.P_temp = None
                self.temp_steps = 0
                self.roll_norm_err = 0.0
                self._update_peak_bytes()

        return y_hat, err


class RollingIndexMigrator:
    """Semi-orthogonal Procrustes alignment + `global_fixed_zscore` calibration.

    Supports both equal-dimension (`d_src == d_tgt`) and unequal-dimension
    (`d_src < d_tgt`) bi-encoder migration with zero index reversions.
    """

    def __init__(self) -> None:
        self.mx: Optional[np.ndarray] = None
        self.my: Optional[np.ndarray] = None
        self.Q: Optional[np.ndarray] = None
        self.mu_nat: float = 0.0
        self.sd_nat: float = 1.0
        self.mu_mig: float = 0.0
        self.sd_mig: float = 1.0
        self.orth_err: float = 0.0

    def fit(
        self,
        X_pool: np.ndarray,
        Y_pool: np.ndarray,
        n_probe_q: int = 40,
    ) -> "RollingIndexMigrator":
        Xt = np.asarray(X_pool, dtype=np.float64)
        Yt = np.asarray(Y_pool, dtype=np.float64)
        if Xt.ndim != 2 or Yt.ndim != 2:
            raise ValueError("X_pool and Y_pool must be 2D arrays")
        if Xt.shape[0] != Yt.shape[0]:
            raise ValueError(f"Mismatched pool sizes: {Xt.shape[0]} vs {Yt.shape[0]}")
        if n_probe_q <= 0 or Xt.shape[0] <= n_probe_q:
            raise ValueError(
                f"Pool size ({Xt.shape[0]}) must strictly exceed n_probe_q ({n_probe_q}) "
                "so the calibration reference set is non-empty"
            )
        if not (np.all(np.isfinite(Xt)) and np.all(np.isfinite(Yt))):
            raise ValueError("X_pool and Y_pool must contain only finite values")

        mx = Xt.mean(axis=0, keepdims=True)
        my = Yt.mean(axis=0, keepdims=True)
        Xc = Xt - mx
        Yc = Yt - my
        if float(np.linalg.norm(Xc)) < 1e-12 or float(np.linalg.norm(Yc)) < 1e-12:
            raise ValueError("X_pool and Y_pool must be non-constant (zero centered variance)")

        Ua, _, Vta = np.linalg.svd(Yc.T @ Xc, full_matrices=False)
        Q = Ua @ Vta  # (d_tgt, d_src), Q^T Q = I_{min(d_src, d_tgt)}
        inner = Q.T @ Q if Q.shape[0] >= Q.shape[1] else Q @ Q.T
        orth_err = float(np.max(np.abs(inner - np.eye(inner.shape[0]))))

        X_mig = _norm_rows(Xc @ Q.T + my).astype(np.float32)
        pq = _norm_rows(np.asarray(Yt[:n_probe_q], dtype=np.float32))
        ref_n = _norm_rows(np.asarray(Yt[n_probe_q:], dtype=np.float32))
        ref_m = X_mig[n_probe_q:]
        sn = pq @ ref_n.T
        sm = pq @ ref_m.T
        mu_nat, sd_nat = float(sn.mean()), float(sn.std())
        mu_mig, sd_mig = float(sm.mean()), float(sm.std())
        if not (math.isfinite(mu_nat) and math.isfinite(mu_mig) and sd_nat > 1e-12 and sd_mig > 1e-12):
            raise ValueError("Degenerate calibration score distribution (zero std or non-finite stats)")

        # Commit state atomically ONLY after all checks pass
        self.mx = mx
        self.my = my
        self.Q = Q
        self.orth_err = orth_err
        self.mu_nat, self.sd_nat = mu_nat, sd_nat
        self.mu_mig, self.sd_mig = mu_mig, sd_mig
        return self

    def project_docs(self, X_src: np.ndarray) -> np.ndarray:
        assert self.Q is not None and self.mx is not None and self.my is not None
        proj = (np.asarray(X_src, dtype=np.float64) - self.mx) @ self.Q.T + self.my
        return _norm_rows(proj).astype(np.float32)

    def score_mixed(
        self,
        Y_q: np.ndarray,
        Y_nat_docs: np.ndarray,
        X_mig_docs: np.ndarray,
        is_migrated: np.ndarray,
        calibrated: bool = True,
    ) -> np.ndarray:
        sn = Y_q @ Y_nat_docs.T
        sm = Y_q @ X_mig_docs.T
        if not calibrated or (not np.any(is_migrated)) or np.all(is_migrated):
            return np.where(is_migrated[None, :], sm, sn)
        is_nat = ~is_migrated
        out = np.empty_like(sn)
        out[:, is_nat] = (sn[:, is_nat] - self.mu_nat) / self.sd_nat
        out[:, is_migrated] = (sm[:, is_migrated] - self.mu_mig) / self.sd_mig
        return out


@dataclass
class TokenBucketAuditor:
    """Causal dispersion-based evidence auditor with token-bucket rate limiting."""

    budget: float = 0.25
    cap: float = 20.0
    hist_window: int = 60
    min_hist: int = 12
    tokens: float = 0.0
    hist: List[float] = field(default_factory=list)
    used: int = 0
    total: int = 0

    def observe(self, obs: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray, float]:
        """Score a group of observations `(K, d)` and decide whether to audit.

        Rejects/abstains on `< 2` observations or non-finite inputs WITHOUT
        mutating `tokens`, `hist`, `used`, or `total`.
        """
        arr = np.asarray(obs, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
            fallback = np.zeros(arr.shape[-1] if arr.ndim >= 1 else 0, dtype=np.float64)
            return False, fallback, fallback.copy(), float("nan")
        c0, c1, psc, dsc = _two_means_scores(arr)
        score = 0.65 * psc + 0.08 * dsc
        if not math.isfinite(score):
            return False, c0, c1, float("nan")
        self.total += 1
        self.tokens = min(self.tokens + self.budget, self.cap)
        thr = float(np.quantile(self.hist, 1.0 - self.budget)) if len(self.hist) >= self.min_hist else 0.0
        self.hist.append(score)
        if len(self.hist) > self.hist_window:
            self.hist.pop(0)
        do_audit = (self.tokens >= 1.0 and score >= thr)
        if do_audit:
            self.tokens -= 1.0
            self.used += 1
        return do_audit, c0, c1, score


class ManifoldV1:
    """Unified facade combining operator adaptation, rolling migration, and auditing."""

    def __init__(
        self,
        F0: np.ndarray,
        audit_budget: float = 0.25,
        audit_cap: float = 20.0,
        seed: int = 78001,
    ) -> None:
        self.operator = AdaptiveManifoldOperator(F0=F0, seed=seed)
        self.migrator = RollingIndexMigrator()
        self.auditor = TokenBucketAuditor(budget=audit_budget, cap=audit_cap)

    def telemetry(self) -> Dict[str, object]:
        tot_p = max(self.operator.promotions_by_leverage + self.operator.promotions_by_timeout, 1)
        bd = self.operator.byte_breakdown()
        return {
            "d": self.operator.d,
            "current_rank": self.operator.current_rank,
            "cache_len": len(self.operator.cache),
            "cache_hits": self.operator.hits,
            "idle_bytes": self.operator.idle_bytes(),
            "peak_dynamic_bytes": self.operator.peak_dynamic_bytes,
            "peak_total_bytes": self.operator.peak_total_bytes,
            "byte_breakdown": bd,
            "promotions_by_leverage": self.operator.promotions_by_leverage,
            "promotions_by_timeout": self.operator.promotions_by_timeout,
            "non_timeout_frac": self.operator.promotions_by_leverage / tot_p,
            "migrator_orth_err": self.migrator.orth_err,
            "audits_used": self.auditor.used,
            "audits_total": self.auditor.total,
        }
