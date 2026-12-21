"""
clutch/symplectic_clutch.py
========================
Differentiable Symplectic Cayley Clutch, Dissipative Clutch (Paper-741 baseline),
Impedance-Matched Amplifier Encoder/Decoder (with optional FFT spectral lift + AGC),
and Multi-Tier NestedDimensionalClutchTower.
"""

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from clutch.triton_clutch_kernel import fused_cosine_gate, fused_pade2_step


def _e8_voronoi_snap_ste(x: torch.Tensor) -> torch.Tensor:
    """
    Straight-through estimator snapping 8D chunks onto the Gosset E8 lattice:
      E8 = D8 U (D8 + 1/2), D8 = {z in Z^8 : sum(z) is even}.
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    pad = (8 - (D % 8)) % 8
    x_pad = F.pad(x, (0, pad)) if pad > 0 else x
    chunks = x_pad.reshape(-1, 8)

    with torch.no_grad():
        def _nearest_d8(v: torch.Tensor) -> torch.Tensor:
            z = torch.round(v)
            odd = (z.sum(dim=-1).round().long() % 2) != 0
            if odd.any():
                idx = (v[odd] - z[odd]).abs().argmax(dim=-1)
                row_idx = torch.arange(idx.shape[0], device=v.device)
                adj = torch.where(v[odd, idx] >= z[odd, idx], 1.0, -1.0)
                z[odd, idx] = z[odd, idx] + adj
            return z

        c_int = _nearest_d8(chunks)
        c_half = _nearest_d8(chunks - 0.5) + 0.5
        d_int = ((chunks - c_int) ** 2).sum(dim=-1)
        d_half = ((chunks - c_half) ** 2).sum(dim=-1)
        q = torch.where((d_int <= d_half).unsqueeze(-1), c_int, c_half)

    q_out = q.reshape(*x_pad.shape)[..., :D].reshape(orig_shape)
    return x + (q_out - x).detach()


class ImpedanceMatchedAmplifierCodec(nn.Module):
    """
    Lifts a rolling window of inner low-dimensional states (B, T, d_low) into
    a higher-dimensional space (B, T, d_high) with sqrt(d_high / d_low) impedance
    matching, optional O(N log N) real FFT spectral lift, and per-mode AGC clamp.
    """

    def __init__(
        self,
        d_low: int,
        d_high: int,
        window_size: int = 4,
        use_fft_lift: bool = False,
        agc_max_rms: Optional[float] = 2.0,
        dilations: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()
        self.d_low = d_low
        self.d_high = d_high
        self.dilations = tuple(dilations) if dilations is not None else None
        self.window_size = len(self.dilations) if self.dilations is not None else window_size
        self.use_fft_lift = use_fft_lift
        self.agc_max_rms = agc_max_rms
        self.amp_gain = math.sqrt(d_high / d_low)

        in_dim = window_size * d_low
        if use_fft_lift:
            # Pad/project spectral modes to d_high with learned per-mode gain
            self.spectral_proj = nn.Linear(in_dim, d_high, bias=False)
            nn.init.orthogonal_(self.spectral_proj.weight)
            self.spectral_gain = nn.Parameter(torch.ones(d_high))
            self.encoder = self.spectral_proj
        else:
            lift_w = torch.empty(d_high, in_dim)
            nn.init.orthogonal_(lift_w)
            self.encoder = nn.Linear(in_dim, d_high, bias=False)
            self.encoder.weight.data.copy_(lift_w)
            self.spectral_gain = None

        dec_w = torch.empty(d_low, d_high)
        nn.init.orthogonal_(dec_w)
        self.decoder = nn.Linear(d_high, d_low, bias=False)
        self.decoder.weight.data.copy_(dec_w)

        # Learnable log-gain around the theoretical sqrt(d_high/d_low) impedance match
        self.log_gain = nn.Parameter(torch.tensor(0.0))

    def _apply_agc(self, h: torch.Tensor) -> torch.Tensor:
        if self.agc_max_rms is None:
            return h
        rms = torch.sqrt((h ** 2).mean(dim=-1, keepdim=True) + 1e-12)
        scale = torch.clamp(rms / self.agc_max_rms, min=1.0)
        return h / scale

    def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: (B, T, d_low) -> returns (B, T, d_high) using causal rolling window W.
        """
        B, T, D = x_seq.shape
        if self.dilations is not None:
            taps = []
            for d_off in self.dilations:
                if d_off <= 0:
                    taps.append(x_seq)
                elif d_off >= T:
                    taps.append(torch.zeros_like(x_seq))
                else:
                    pad_d = torch.zeros(B, d_off, D, device=x_seq.device, dtype=x_seq.dtype)
                    taps.append(torch.cat([pad_d, x_seq[:, : T - d_off, :]], dim=1))
            win = torch.stack(taps, dim=2)  # (B, T, W, D)
            if self.use_fft_lift:
                with torch.amp.autocast(device_type=x_seq.device.type, enabled=False):
                    spec = torch.fft.rfft(win.float(), dim=2, norm="ortho")
                    real_p = spec.real.reshape(B, T, -1)
                    imag_p = spec.imag.reshape(B, T, -1)
                    win_flat = torch.cat([real_p, imag_p], dim=-1)[..., : self.window_size * D].to(x_seq.dtype)
            else:
                win_flat = win.reshape(B, T, self.window_size * D)
        elif self.window_size > 1:
            pad = torch.zeros(B, self.window_size - 1, D, device=x_seq.device, dtype=x_seq.dtype)
            padded = torch.cat([pad, x_seq], dim=1)
            win = padded.unfold(1, self.window_size, 1).permute(0, 1, 3, 2)  # (B, T, W, D)
            if self.use_fft_lift:
                # Orthonormal real FFT along rolling window axis W
                with torch.amp.autocast(device_type=x_seq.device.type, enabled=False):
                    spec = torch.fft.rfft(win.float(), dim=2, norm="ortho")
                    # Pack real + imag components into (B, T, W*D) by truncating/interleaving
                    real_p = spec.real.reshape(B, T, -1)
                    imag_p = spec.imag.reshape(B, T, -1)
                    win_flat = torch.cat([real_p, imag_p], dim=-1)[..., : self.window_size * D].to(x_seq.dtype)
            else:
                win_flat = win.reshape(B, T, self.window_size * D)
        else:
            win_flat = x_seq

        gain = self.amp_gain * torch.exp(self.log_gain.clamp(-2.0, 2.0)) / math.sqrt(self.window_size)
        out = self.encoder(win_flat) * gain
        if self.spectral_gain is not None:
            out = out * self.spectral_gain
        return self._apply_agc(out)

    def decode(self, h_high: torch.Tensor) -> torch.Tensor:
        gain = self.amp_gain * torch.exp(self.log_gain.clamp(-2.0, 2.0))
        return self.decoder(h_high) / gain


class SymplecticCayleyClutch(nn.Module):
    """
    Bidirectional energy-preserving clutch between h_high (d_high) and h_low (d_low).
    Constructs skew-symmetric block generator:
      Omega = [[Omega_high, -k * C^T], [k * C, Omega_low]] in so(d_high + d_low)
    and steps z = [h_high, h_low] via either:
      - solver_mode="exact": rational Cayley transform via torch.linalg.solve
      - solver_mode="pade2": fast matmul-only Pade/Neumann Cayley approximation (no cuSOLVER)
    Supports low-rank factorized coupling (`coupling_rank`), learnable bounded `dt`,
    and per-token adaptive gating (`per_token_gate=True`).
    """

    def __init__(
        self,
        d_high: int,
        d_low: int,
        dt: float = 0.1,
        dt_max: float = 0.25,
        tau: float = 0.25,
        per_token_gate: bool = False,
        coupling_rank: Optional[int] = None,
        solver_mode: str = "exact",
        e8_voronoi_snap: bool = False,
    ):
        super().__init__()
        self.d_high = d_high
        self.d_low = d_low
        self.dt_max = dt_max
        self.tau = tau
        self.per_token_gate = per_token_gate
        self.coupling_rank = coupling_rank
        self.solver_mode = solver_mode
        self.e8_voronoi_snap = e8_voronoi_snap

        # Learnable bounded dt in (0, dt_max)
        init_ratio = min(max(dt / dt_max, 0.05), 0.95)
        self.raw_dt = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio))))

        self.a_high = nn.Parameter(torch.randn(d_high, d_high) * (0.1 / math.sqrt(d_high)))
        self.a_low = nn.Parameter(torch.randn(d_low, d_low) * (0.1 / math.sqrt(d_low)))
        if coupling_rank is not None:
            self.u_coupling = nn.Parameter(torch.randn(d_low, coupling_rank) * (0.2 / math.sqrt(coupling_rank)))
            self.v_coupling = nn.Parameter(torch.randn(coupling_rank, d_high) * (0.2 / math.sqrt(d_high)))
            self.c_coupling = None
        else:
            self.u_coupling = None
            self.v_coupling = None
            self.c_coupling = nn.Parameter(torch.randn(d_low, d_high) * (0.2 / math.sqrt(d_high)))
        self.proj = nn.Linear(d_high, d_low, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.gamma = nn.Parameter(torch.tensor(0.0))

    @property
    def dt(self) -> torch.Tensor:
        return self.dt_max * torch.sigmoid(self.raw_dt)

    def _get_coupling_matrix(self, dtype: torch.dtype) -> torch.Tensor:
        if self.coupling_rank is not None:
            return (self.u_coupling.to(dtype) @ self.v_coupling.to(dtype)) / math.sqrt(self.coupling_rank)
        return self.c_coupling.to(dtype)

    def _cayley_step_mat(self, omega: torch.Tensor, z: torch.Tensor, dt_val: torch.Tensor) -> torch.Tensor:
        d_tot = omega.shape[-1]
        if self.solver_mode == "pade2":
            a = 0.5 * dt_val * omega
            if omega.ndim == 2:
                return fused_pade2_step(z, a)
            az = torch.bmm(a, z.unsqueeze(-1)).squeeze(-1)
            a2z = torch.bmm(a, az.unsqueeze(-1)).squeeze(-1)
            a3z = torch.bmm(a, a2z.unsqueeze(-1)).squeeze(-1)
            return z + 2.0 * (az + a2z + a3z)

        eye = torch.eye(d_tot, device=z.device, dtype=z.dtype)
        if omega.ndim == 3:
            eye_b = eye.unsqueeze(0)
            lhs_b = eye_b - 0.5 * dt_val * omega
            rhs_b = torch.bmm(eye_b + 0.5 * dt_val * omega, z.unsqueeze(-1))
            return torch.linalg.solve(lhs_b, rhs_b).squeeze(-1)
        lhs = eye - 0.5 * dt_val * omega
        rhs_mat = eye + 0.5 * dt_val * omega
        rhs = z @ rhs_mat.T
        return torch.linalg.solve(lhs, rhs.T).T

    def forward(self, h_high: torch.Tensor, h_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape_high = h_high.shape
        orig_shape_low = h_low.shape
        orig_dtype = h_high.dtype
        solve_dtype = orig_dtype if self.solver_mode == "pade2" else (torch.float64 if orig_dtype == torch.float64 else torch.float32)
        hh = h_high.reshape(-1, self.d_high).to(solve_dtype)
        hl = h_low.reshape(-1, self.d_low).to(solve_dtype)
        N = hh.shape[0]

        omega_high = 0.5 * (self.a_high.to(solve_dtype) - self.a_high.to(solve_dtype).T)
        omega_low = 0.5 * (self.a_low.to(solve_dtype) - self.a_low.to(solve_dtype).T)

        p_hh = F.linear(hh, self.proj.weight.to(solve_dtype))
        if self.e8_voronoi_snap:
            p_hh = _e8_voronoi_snap_ste(p_hh)
        if not (torch.is_grad_enabled() and (p_hh.requires_grad or hl.requires_grad or self.gamma.requires_grad)):
            k_gate = fused_cosine_gate(p_hh, hl, float(self.gamma.detach()), self.tau)
        else:
            cos_sim = F.cosine_similarity(p_hh, hl, dim=-1)
            k_gate = torch.sigmoid((cos_sim - self.gamma.to(solve_dtype)) / self.tau)

        z = torch.cat([hh, hl], dim=-1)  # (N, d_tot)
        dt_val = self.dt.to(solve_dtype)
        c_mat = self._get_coupling_matrix(solve_dtype)

        ctx = torch.amp.autocast(device_type=hh.device.type, enabled=(self.solver_mode == "pade2"))
        with ctx:
            if self.per_token_gate:
                c_batched = k_gate.to(solve_dtype).view(N, 1, 1) * c_mat.unsqueeze(0)
                oh_b = omega_high.unsqueeze(0).expand(N, -1, -1)
                ol_b = omega_low.unsqueeze(0).expand(N, -1, -1)
                top = torch.cat([oh_b, -c_batched.transpose(-1, -2)], dim=-1)
                bot = torch.cat([c_batched, ol_b], dim=-1)
                omega_b = torch.cat([top, bot], dim=-2)
                z_next = self._cayley_step_mat(omega_b, z, dt_val)
            else:
                k_scalar = k_gate.mean().to(solve_dtype)
                c_scaled = k_scalar * c_mat
                top = torch.cat([omega_high, -c_scaled.T], dim=1)
                bot = torch.cat([c_scaled, omega_low], dim=1)
                omega = torch.cat([top, bot], dim=0)
                z_next = self._cayley_step_mat(omega, z, dt_val)

        return (
            z_next[:, : self.d_high].to(orig_dtype).reshape(orig_shape_high),
            z_next[:, self.d_high :].to(orig_dtype).reshape(orig_shape_low),
            k_gate.mean(),
        )


class DissipativeClutch(nn.Module):
    """Paper-741 dissipative clutch baseline."""

    def __init__(self, d_high: int, d_low: int, dt: float = 0.1, tau: float = 0.25, gamma_c: float = 1.5):
        super().__init__()
        self.d_high = d_high
        self.d_low = d_low
        self.dt = dt
        self.tau = tau
        self.gamma_c = gamma_c

        self.a_high = nn.Parameter(torch.randn(d_high, d_high) * (0.1 / math.sqrt(d_high)))
        self.a_low = nn.Parameter(torch.randn(d_low, d_low) * (0.1 / math.sqrt(d_low)))
        self.proj = nn.Linear(d_high, d_low, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def forward(self, h_high: torch.Tensor, h_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        omega_high = 0.5 * (self.a_high - self.a_high.T)
        omega_low = 0.5 * (self.a_low - self.a_low.T)

        p_hh = self.proj(h_high)
        cos_sim = F.cosine_similarity(p_hh, h_low, dim=-1)
        k_gate = torch.sigmoid((cos_sim - self.gamma) / self.tau).unsqueeze(-1)

        p_t_hl = F.linear(h_low, self.proj.weight.T)
        dh_high = h_high @ omega_high.T - k_gate * self.gamma_c * (h_high - p_t_hl)
        dh_low = h_low @ omega_low.T + k_gate * self.gamma_c * (p_hh - h_low)

        return h_high + self.dt * dh_high, h_low + self.dt * dh_low, k_gate.mean()


class NestedDimensionalClutchTower(nn.Module):
    """
    Multi-tier nested clutch tower coupling consecutive dimensional spaces
    (e.g., dims=(8, 24, 64)) via ImpedanceMatchedAmplifierCodec + SymplecticCayleyClutch.
    """

    def __init__(
        self,
        dims: Sequence[int] = (8, 24, 64),
        window_size: int = 4,
        use_fft_lift: bool = True,
        per_token_gate: bool = True,
        dt: float = 0.1,
        coupling_rank: Optional[int] = None,
        solver_mode: str = "exact",
    ):
        super().__init__()
        assert len(dims) >= 2
        self.dims = list(dims)
        self.codecs = nn.ModuleList([
            ImpedanceMatchedAmplifierCodec(
                d_low=self.dims[i],
                d_high=self.dims[i + 1],
                window_size=window_size,
                use_fft_lift=use_fft_lift,
            )
            for i in range(len(self.dims) - 1)
        ])
        self.clutches = nn.ModuleList([
            SymplecticCayleyClutch(
                d_high=self.dims[i + 1],
                d_low=self.dims[i],
                dt=dt,
                per_token_gate=per_token_gate,
                coupling_rank=coupling_rank,
                solver_mode=solver_mode,
            )
            for i in range(len(self.dims) - 1)
        ])

    def forward(self, h_base: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        h_base: (B, T, dims[0])
        Returns (h_top, h_base_updated, telemetry_dict).
        """
        tiers = [h_base]
        for codec in self.codecs:
            tiers.append(codec.encode(tiers[-1]))

        max_drift = h_base.new_zeros(())
        gates = []
        # Couple adjacent tiers bottom-up and feed decoded corrections back down
        for i, clutch in enumerate(self.clutches):
            pre_n = torch.sqrt((tiers[i + 1] ** 2).sum(dim=-1) + (tiers[i] ** 2).sum(dim=-1) + 1e-12)
            hh_n, hl_n, k_g = clutch(tiers[i + 1], tiers[i])
            post_n = torch.sqrt((hh_n ** 2).sum(dim=-1) + (hl_n ** 2).sum(dim=-1) + 1e-12)
            max_drift = torch.maximum(max_drift, (post_n - pre_n).abs().max())
            gates.append(k_g)
            tiers[i + 1] = hh_n
            tiers[i] = hl_n + 0.25 * self.codecs[i].decode(hh_n)

        return tiers[-1], tiers[0], {
            "max_norm_drift": max_drift,
            "mean_gate_k": torch.stack(gates).mean(),
        }


class Sym2AssociativeMemory(nn.Module):
    """
    Causal induction-enabled associative memory in higher-D space:
      - Separate query (`q_t`) and induction write-key (`k_t`, shifted 1 step back via `shift_logit`
        using a distinct `k_ind_proj` so `q_t` and `k_{s-1}` align cleanly on matching keys!).
      - Strictly causal retrieval (`s < t`) + Delta-rule erasure `S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t k_t v_t^T`.
    """

    def __init__(self, d_high: int, num_heads: int = 4):
        super().__init__()
        self.d_high = d_high
        self.num_heads = num_heads
        self.head_dim = d_high // num_heads
        self.qkv = nn.Linear(d_high, 3 * d_high, bias=False)
        self.k_prev_proj = nn.Linear(d_high, d_high, bias=False)
        self.beta_proj = nn.Linear(d_high, num_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, 1.5)
        self.shift_logit = nn.Parameter(torch.full((1, 1, num_heads, 1), 3.0))  # ~0.95 induction binding
        self.out_proj = nn.Linear(d_high, d_high, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q = F.normalize(qkv[:, :, 0], dim=-1)
        k_cur = qkv[:, :, 1]
        if T > 1:
            h_prev = F.pad(h[:, :-1, :], (0, 0, 1, 0))
            k_prev = self.k_prev_proj(h_prev).view(B, T, self.num_heads, self.head_dim)
            g_sh = torch.sigmoid(self.shift_logit.to(k_cur.dtype))
            k = F.normalize((1.0 - g_sh) * k_cur + g_sh * k_prev, dim=-1)
        else:
            k = F.normalize(k_cur, dim=-1)
        v = qkv[:, :, 2]
        beta = torch.sigmoid(self.beta_proj(h))  # (B, T, H)

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
            chunk_size = 16
            pad_t = (chunk_size - (T % chunk_size)) % chunk_size
            if pad_t > 0:
                qf = F.pad(qf, (0, 0, 0, 0, 0, pad_t))
                kf = F.pad(kf, (0, 0, 0, 0, 0, pad_t))
                vf = F.pad(vf, (0, 0, 0, 0, 0, pad_t))
                bf = F.pad(bf, (0, 0, 0, pad_t))
            T_pad = qf.shape[1]
            n_chunks = T_pad // chunk_size
            qc = qf.permute(0, 2, 1, 3).reshape(B, self.num_heads, n_chunks, chunk_size, self.head_dim)
            kc = kf.permute(0, 2, 1, 3).reshape(B, self.num_heads, n_chunks, chunk_size, self.head_dim)
            vc = vf.permute(0, 2, 1, 3).reshape(B, self.num_heads, n_chunks, chunk_size, self.head_dim)
            bc = bf.permute(0, 2, 1).reshape(B, self.num_heads, n_chunks, chunk_size)

            k_scaled = kc * bc.unsqueeze(-1)
            kk = torch.matmul(k_scaled, kc.transpose(-1, -2))
            tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, device=h.device), diagonal=-1)
            kk_strict = kk * tril_strict
            eye_c = torch.eye(chunk_size, device=h.device, dtype=torch.float32)
            # Exact lower-triangular solve `(I + kk_strict) U = V_scaled` — never explodes unlike truncated Neumann-2!
            u_chunk = torch.linalg.solve_triangular(eye_c + kk_strict, vc * bc.unsqueeze(-1), upper=False)
            w_chunk = torch.linalg.solve_triangular(eye_c + kk_strict, k_scaled, upper=False)

            S = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim, device=h.device, dtype=torch.float32)
            out_chunks = []
            for c_idx in range(n_chunks):
                q_i = qc[:, :, c_idx]
                k_i = kc[:, :, c_idx]
                u_i = u_chunk[:, :, c_idx]
                w_i = w_chunk[:, :, c_idx]
                v_new = u_i - torch.matmul(w_i, S)
                # Strictly `tril_strict` (`s < t`) so position `t` reads pairs `(k_{s-1} -> v_s)` completed BEFORE `t`!
                attn_intra = torch.matmul(q_i, k_i.transpose(-1, -2)) * tril_strict
                o_i = torch.matmul(q_i, S) + torch.matmul(attn_intra, v_new)
                out_chunks.append(o_i)
                S = S + torch.matmul(k_i.transpose(-1, -2), v_new)

            out = torch.cat(out_chunks, dim=2)[:, :, :T, :].permute(0, 2, 1, 3).reshape(B, T, D).to(h.dtype)

        return h + torch.tanh(self.alpha) * self.out_proj(out)


class BlockDiagonalSymplecticClutch(nn.Module):
    """
    Block-diagonal so(32)^k symplectic clutch with orthogonal cross-block butterfly
    permutation. Allows arbitrary model widths (e.g. 512D, 1024D, 4096D) to dispatch
    100% into the D <= 32 Blackwell SM 12.0 warp-shuffle CUDA kernel (`fused_pade2_step`),
    while mixing all channels across blocks via orthogonal butterfly permutation.
    """

    def __init__(
        self,
        d_high: int,
        d_low: int,
        b_high: int = 24,
        b_low: int = 8,
        dt: float = 0.1,
        dt_max: float = 0.25,
        tau: float = 0.25,
        single_step: bool = True,
        per_block_weights: bool = False,
    ):
        super().__init__()
        assert d_high % b_high == 0 and d_low % b_low == 0
        assert (d_high // b_high) == (d_low // b_low), "Block counts must match"
        assert b_high + b_low <= 32, "Block size must fit in 32-thread warp"
        self.d_high = d_high
        self.d_low = d_low
        self.b_high = b_high
        self.b_low = b_low
        self.num_blocks = d_high // b_high
        self.b_tot = b_high + b_low
        self.dt_max = dt_max
        self.tau = tau
        self.single_step = single_step
        self.per_block_weights = per_block_weights

        init_ratio = min(max(dt / dt_max, 0.05), 0.95)
        self.raw_dt = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio))))
        if per_block_weights:
            self.a_high = nn.Parameter(torch.randn(self.num_blocks, b_high, b_high) * (0.1 / math.sqrt(b_high)))
            self.a_low = nn.Parameter(torch.randn(self.num_blocks, b_low, b_low) * (0.1 / math.sqrt(b_low)))
            self.c_coupling = nn.Parameter(torch.randn(self.num_blocks, b_low, b_high) * (0.2 / math.sqrt(b_high)))
        else:
            self.a_high = nn.Parameter(torch.randn(b_high, b_high) * (0.1 / math.sqrt(b_high)))
            self.a_low = nn.Parameter(torch.randn(b_low, b_low) * (0.1 / math.sqrt(b_low)))
            self.c_coupling = nn.Parameter(torch.randn(b_low, b_high) * (0.2 / math.sqrt(b_high)))
        self.proj = nn.Linear(d_high, d_low, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.gamma = nn.Parameter(torch.tensor(0.0))

    @property
    def dt(self) -> torch.Tensor:
        return self.dt_max * torch.sigmoid(self.raw_dt)

    def _butterfly_mix(self, hh: torch.Tensor, hl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Global orthogonal stride/transpose permutation across (num_blocks, block_dim):
        # strictly norm-preserving (P^T P = I) while mixing every block globally in 1 step.
        N = hh.shape[0]
        hh_perm = hh.view(N, self.num_blocks, self.b_high).transpose(1, 2).contiguous().reshape(N, self.d_high)
        hl_perm = hl.view(N, self.num_blocks, self.b_low).transpose(1, 2).contiguous().reshape(N, self.d_low)
        return hh_perm, hl_perm

    def forward(self, h_high: torch.Tensor, h_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape_high = h_high.shape
        orig_shape_low = h_low.shape
        hh = h_high.reshape(-1, self.d_high)
        hl = h_low.reshape(-1, self.d_low)
        N = hh.shape[0]

        p_hh = self.proj(hh)
        cos_sim = F.cosine_similarity(p_hh, hl, dim=-1)
        k_scalar = torch.sigmoid((cos_sim - self.gamma) / self.tau).mean()

        omega_high = 0.5 * (self.a_high - self.a_high.transpose(-1, -2))
        omega_low = 0.5 * (self.a_low - self.a_low.transpose(-1, -2))
        c_scaled = k_scalar * self.c_coupling
        top = torch.cat([omega_high, -c_scaled.transpose(-1, -2)], dim=-1)
        bot = torch.cat([c_scaled, omega_low], dim=-1)
        omega_block = torch.cat([top, bot], dim=-2)
        a_step = (0.5 if self.single_step else 0.25) * self.dt * omega_block

        # Step 1: Block-diagonal so(32)^k via SM 12.0 warp-shuffle kernel (+ fused transpose in single_step)
        z1 = torch.cat([hh.view(N, self.num_blocks, self.b_high), hl.view(N, self.num_blocks, self.b_low)], dim=-1)
        if self.per_block_weights:
            from clutch.cuda_clutch_op import fused_symplectic_clutch_per_block
            hh_p, hl_p = fused_symplectic_clutch_per_block(
                z1.reshape(-1, self.b_tot), a_step, self.num_blocks, self.b_high, self.b_low
            )
            return hh_p.reshape(orig_shape_high), hl_p.reshape(orig_shape_low), k_scalar
        if self.single_step:
            from clutch.cuda_clutch_op import fused_symplectic_clutch_transposed
            hh_p, hl_p = fused_symplectic_clutch_transposed(
                z1.reshape(-1, self.b_tot), a_step, self.num_blocks, self.b_high, self.b_low
            )
            return hh_p.reshape(orig_shape_high), hl_p.reshape(orig_shape_low), k_scalar

        z1_out = fused_pade2_step(z1.reshape(-1, self.b_tot), a_step).view(N, self.num_blocks, self.b_tot)
        hh_1 = z1_out[:, :, : self.b_high].reshape(N, self.d_high)
        hl_1 = z1_out[:, :, self.b_high :].reshape(N, self.d_low)

        # Orthogonal cross-block transpose permutation
        hh_p, hl_p = self._butterfly_mix(hh_1, hl_1)

        # Step 2: Second half-step after cross-block mixing
        z2 = torch.cat([hh_p.view(N, self.num_blocks, self.b_high), hl_p.view(N, self.num_blocks, self.b_low)], dim=-1)
        z2_out = fused_pade2_step(z2.reshape(-1, self.b_tot), a_step).view(N, self.num_blocks, self.b_tot)
        hh_final = z2_out[:, :, : self.b_high].reshape(orig_shape_high)
        hl_final = z2_out[:, :, self.b_high :].reshape(orig_shape_low)

        return hh_final, hl_final, k_scalar
