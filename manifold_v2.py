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

import math
import threading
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
        """Strictly causal predict-then-update step."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        t = self._t
        self._t += 1

        if self.U0 is None or self.M is None:
            assert self._X_buf is not None and self._Y_buf is not None
            pred = np.zeros(self.d, dtype=np.float32)
            err = float(np.linalg.norm(y))
            self._X_buf[self._buf_n] = x
            self._Y_buf[self._buf_n] = y
            self._buf_n += 1
            if self._buf_n >= self.fit_window:
                _, _, Vt_y = np.linalg.svd(self._Y_buf, full_matrices=False)
                self.U0 = Vt_y[: self.r, :].T.copy().astype(np.float32)
                self.M = np.zeros((self.r, self.d), dtype=np.float32)
                Z_buf = self._Y_buf @ self.U0
                for _ in range(15):
                    for bi in range(self.fit_window):
                        self.M += 0.9 * np.outer(Z_buf[bi] - self.M @ self._X_buf[bi], self._X_buf[bi])
                self._X_buf = None
                self._Y_buf = None
                self._err_ema = err
            return pred, err

        pred = self.U0 @ (self.M @ x)
        err = float(np.linalg.norm(y - pred))
        denom = float(np.dot(x, x)) + 1e-6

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
        self.M += (1.0 / denom) * np.outer(self.U0.T @ y - self.M @ x, x)
        self._rec_rows.append((t, x, y))
        if len(self._rec_rows) > self.fit_window:
            self._rec_rows.pop(0)

        if self._Uc is None or self._Mc is None:
            self._c_rows.append((t, x, y))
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
                        self._Mc += 0.9 * np.outer(Zc[bi] - self._Mc @ Xc[bi], Xc[bi])
                self.fits += 1
                self._c_rows = []
                self._inc_ev = []
                self._chl_ev = []
        else:
            self._inc_ev.append(err)
            self._chl_ev.append(float(np.linalg.norm(y - self._Uc @ (self._Mc @ x))))
            self._Mc += (1.0 / denom) * np.outer(self._Uc.T @ y - self._Mc @ x, x)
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
    """Versioned provisional store with Hedge blending fed by independent checks."""

    def __init__(self, init_mem: np.ndarray, grid_w: Tuple[float, ...] = (0.00, 0.10, 0.25, 0.50)) -> None:
        self.mem = np.asarray(init_mem, dtype=np.float64).copy()
        self.grid_w = np.asarray(grid_w, dtype=np.float64)
        self.log_w = np.zeros(len(grid_w), dtype=np.float64)
        self.prov: Dict[int, Tuple[int, np.ndarray]] = {}
        self.unresolved_versions = 0
        self.updates = 0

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

    def stage(self, fid: int, vid: int, prop: np.ndarray) -> None:
        self.prov[fid] = (vid, np.asarray(prop, dtype=np.float64))

    def resolve_versioned(
        self,
        fid: int,
        vid: int,
        accepted: bool,
        prop: np.ndarray,
        saved_cands: Optional[np.ndarray] = None,
        indep_target: Optional[np.ndarray] = None,
        commit_write: bool = True,
    ) -> bool:
        cur_v = self.prov[fid][0] if fid in self.prov else None
        if cur_v is not None and cur_v > vid:
            self.unresolved_versions += 1
            return False
        if saved_cands is not None and indep_target is not None:
            losses = np.sum((saved_cands - indep_target[None, :]) ** 2, axis=1)
            self.log_w = 0.92 * self.log_w - 2.0 * losses
            self.log_w -= np.max(self.log_w)
            self.updates += 1
        if commit_write:
            if accepted:
                self.mem[fid] = 0.7 * self.mem[fid] + 0.3 * prop
            self.prov.pop(fid, None)
        return True


class ImmutableIndexStoreV2:
    """Thread-safe atomic snapshot publisher for zero-torn-read retrieval."""

    def __init__(self, migrator: RollingIndexMigrator, Y_init: np.ndarray, X_mig: np.ndarray, mask_init: np.ndarray) -> None:
        self._lock = threading.Lock()
        self._migrator = migrator
        self._X_mig = X_mig
        self._version = 0
        self._Y = Y_init.copy()
        self._mask = mask_init.copy()

    def publish_batch(self, indices: np.ndarray, new_vecs: np.ndarray) -> int:
        with self._lock:
            nY = self._Y.copy()
            nM = self._mask.copy()
            nY[indices] = new_vecs
            nM[indices] = False
            self._Y = nY
            self._mask = nM
            self._version += 1
            return self._version

    def snapshot_and_score(self, Y_q: np.ndarray, calibrated: bool = True) -> Tuple[int, np.ndarray]:
        with self._lock:
            ver = self._version
            Y_s = self._Y
            M_s = self._mask
        sims = self._migrator.score_mixed(Y_q, Y_s, self._X_mig, M_s, calibrated=calibrated)
        return ver, sims
