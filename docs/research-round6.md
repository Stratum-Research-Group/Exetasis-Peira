# Round 6 Research Verification: Autonomous 65,536-Step Inversion, Corrected Rectangular SV Formula, Learned Memory Policies, Cayley KV Ablation, and Capacity Scaling

**Repository:** `Stratum-Research-Group/Exetasis-Peira`
**Script:** [`research_round6.py`](../research_round6.py)
**Artifact:** [`runs_v3/research_round6/results.json`](../runs_v3/research_round6/results.json) (`6f9f86a12c93f6115810390f5db0ada80dea13f1761dfb01ed80b4b6bdb50537`)
**Executed at commit:** `86bef51bf96e450a60ae4b4ae281cbbf20ce9908`

---

## Q1. Autonomous Numerical Inversion (Zero Stored Gate History, Zero Checkpoints)

Constant solver settings applied across every step (no horizon-dependent iteration reduction), using analytical $k_0 = \sigma(-\gamma/\tau)$ only at $t = 0$:

| Horizon `T` | Solver | Signal MSE | Signal cos | Max Step Residual | Mean Iters/Step | Failure Rate (`MSE > 1e-6`) | Time (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `16,384` | `fp_4` | `6.23e-06` | `+1.0000` | `2.0e-05` | `4.00` | `0.12` | `3,367` |
| `16,384` | `fp_8` | `1.59e-15` | `+1.0000` | `6.9e-10` | `8.00` | **`0.00`** | `6,557` |
| `16,384` | `fp_16` | **`1.19e-20`** | `+1.0000` | `6.7e-16` | `16.00` | **`0.00`** | `11,601` |
| `16,384` | `fp_32` | **`1.19e-20`** | `+1.0000` | `4.4e-16` | `32.00` | **`0.00`** | `21,535` |
| `16,384` | `fp_adaptive_1e-12` | `2.89e-18` | `+1.0000` | `1.0e-12` | `6.68` | **`0.00`** | `5,315` |
| `16,384` | `newton_sherman_morrison` | `7.80e-16` | `+1.0000` | `1.0e-12` | **`3.39`** | **`0.00`** | **`3,708`** |
| `65,536` | `fp_4` | `2.23e+00` | `+0.0085` | `8.2e-05` | `4.00` | **`1.00`** | `10,602` |
| `65,536` | `fp_8` | `8.32e-01` | `+0.4909` | `9.7e-05` | `8.00` | **`1.00`** | `19,770` |
| `65,536` | `fp_16` | `5.71e-01` | `+0.6163` | **`4.4e-16`** | `16.00` | **`1.00`** | `39,355` |
| `65,536` | `fp_32` | `5.66e-01` | `+0.6207` | **`4.4e-16`** | `32.00` | **`1.00`** | `78,805` |
| `65,536` | `fp_adaptive_1e-12` | `1.07e+00` | `+0.4453` | `1.0e-12` | `6.71` | **`1.00`** | `17,387` |
| `65,536` | `newton_sherman_morrison` | `2.38e+00` | `-0.0871` | `1.0e-12` | `3.38` | **`1.00`** | `14,692` |

**Honest conclusion:** Autonomous `z_T → z_0` inversion **succeeds 100% at `T = 16,384`** (`1.19e-20` with `fp_16`/`fp_32`, `7.80e-16` with rank-1 Newton in `3.39` iters/step) and **fails 100% at `T = 65,536`** across *all six solvers*, even when the per-step residual reaches machine precision (`4.4e-16`). This establishes a sharp mathematical boundary between **recorded gate replay** (Round 5: `3.02e-24` at `65,536`) and **autonomous state-only inversion** (`0.566` at `65,536`).

---

## Q2. Corrected Rectangular $J_{\mathrm{signal}}$ Formula ($S, P$)

Implemented the exact rectangular formula for $J_{\mathrm{signal}} = C(E + wb^T) \in \mathbb{R}^{12 \times 4}$ with $a = E^T w$, $b = E^T v$:
$$S = 2 + 2a^Tb + \|w\|^2\|b\|^2, \qquad P = (1 + a^Tb)^2 + (\|w\|^2 - \|a\|^2)\|b\|^2, \qquad \sigma_\pm = \sqrt{\frac{S \pm \sqrt{S^2 - 4P}}{2}}.$$

### Five-Regime Verification vs Autograd

| Regime | Full-State Rel Err | Rect `σ_max` (mon vs auto) | Err | Rect `σ_min` (mon vs auto) | Err |
|---|---:|---|---:|---|---:|
| `h_h = 0` | `2.68e-16` | `1.000000` vs `1.000000` | `4.44e-16` | `1.000000` vs `1.000000` | `1.11e-16` |
| `nonzero_random` | `1.11e-15` | `1.000432` vs `1.000432` | `6.00e-15` | `0.994237` vs `0.994237` | `5.33e-15` |
| `near_zero_5e-9` | `6.65e-02` | `1.000026` vs `1.000026` | `2.60e-12` | `1.000000` vs `1.000000` | `2.60e-12` |
| `trained_params` | `1.78e-14` | `1.000033` vs `1.000033` | `1.38e-13` | `0.999721` vs `0.999721` | `1.38e-13` |
| `distractor_traj` | `1.55e-15` | `1.000425` vs `1.000425` | `4.88e-15` | `0.992603` vs `0.992603` | `4.88e-15` |

### 3-Seed Regularization Study (`seeds 0, 1, 2`, `L = 32`, `tau = 0.25`)

| Configuration | Median Eval MSE | Median `cond(J32_full)` | Median `cond(J32_sig)` |
|---|---:|---:|---:|
| `unmonitored` | `6.56e-05` | `9.09e+06` | `1.0073` |
| `J_full_lam_0p01` | `3.83e-05` | **`1.64e+05` (`55× ↓`)** | **`1.0008`** |
| `J_signal_rect_0p5` | `3.88e-05` | `8.75e+06` | `1.0033` |
| **`J_signal_rect_5p0`** | **`3.70e-05` (`1.77× ↓`)** | `7.60e+06` | `1.0027` |

*(With the corrected rectangular formula, `J_signal_rect_0p5` and `J_signal_rect_5p0` now respond smoothly and distinctly to `λ`, unlike the saturated `J_full` spike.)*

---

## Q3. Learning What to Remember (`STORE / NOISE / UPDATE / FORGET`, No `m = x0` Init)

Initialized from `h = 0` with mixed token-driven episodes (`L = 24`):

| Architecture | `store_noise` MSE (cos) | `store_update` MSE (cos) | `store_forget` MSE |
|---|---|---|---|
| `unrestricted_cayley_rnn` | `8.85e-01 (+0.342)` | `8.91e-01 (+0.257)` | `8.02e-02` |
| `gated_memory_cell` | `1.15e-02 (+0.995)` | `1.11e-02 (+0.995)` | **`1.41e-03`** |
| **`adaptive_clutch_gated`** | **`1.07e-02 (+0.995)`** | **`1.03e-02 (+0.996)`** | `1.48e-03` |

Gated admission, replacement, and deletion policies are learned cleanly without coordinate hard-coding (`83×–87×` lower MSE than the unrestricted Cayley RNN). The incremental margin of `adaptive_clutch_gated` over `gated_memory_cell` is modest (`~7%` on `store_noise` and `store_update`).

---

## Q4. 6-Way Ablation Isolating Cayley Coupling in Associative KV Memory

Matched training (`K = 4, d_k = 8, d_v = 4`, distractor `σ = 0.2`, `d_train = 16`):

| Architecture | Params | State Bytes | `d = 16` MSE (cos) | `d = 96` MSE (cos) |
|---|---:|---:|---|---|
| `raw_outer_product` | `0` | `256 B` | `0.263 (+0.838)` | `0.360 (+0.771)` |
| `learned_outer` | `160` | `256 B` | `0.275 (+0.826)` | `0.375 (+0.762)` |
| **`gated_outer`** | `173` | `256 B` | **`0.264 (+0.835)`** | **`0.307 (+0.814)`** |
| `fixed_cayley_query` | `237` | `256 B` | `0.264 (+0.835)` | `0.307 (+0.813)` |
| `state_dep_cayley` | `250` | `256 B` | `0.264 (+0.835)` | `0.307 (+0.813)` |
| **`attention_kv`** *(ref)* | `145` | `384 B` | **`0.000 (+1.000)`** | **`0.003 (+1.000)`** |

**Key negative / ablation finding:** In this associative KV benchmark, **100% of the improvement over `raw_outer_product` comes from the learned write gate (`gated_outer`: `d = 96 MSE 0.360 → 0.307`, `cos +0.771 → +0.814`)**. Adding either `fixed_cayley_query` or `state_dep_cayley` produces **zero measurable gain** (`0.264 → 0.264` at `d = 16`, `0.307 → 0.307` at `d = 96`), confirming the reviewer's round-5 critique.

---

## Q5. Memory Capacity Scaling Sweep vs $\mathrm{MSE}_{\mathrm{theory}} = \frac{K - 1}{d_k + K - 1}$

Selected grid cells (`B = 512` trials per cell; full 40-cell grid in `results.json`):

| `d_k` | `K = 4` (theory / delta) | `K = 16` (theory / delta) | `K = 64` (theory / delta) | `K = 128` (theory / delta) |
|---:|---|---|---|---|
| `8` | `0.27` / `0.27` | `0.65` / `1.04` | `0.89` / `1.85` | `0.94` / `1.83` |
| `16` | `0.16` / **`0.10`** | `0.48` / `0.66` | `0.80` / `1.47` | `0.89` / `1.69` |
| `32` | `0.09` / **`0.05`** | `0.32` / **`0.26`** | `0.66` / `1.11` | `0.80` / `1.55` |
| `64` | `0.04` / **`0.03`** | `0.19` / **`0.14`** | `0.50` / `0.61` | `0.66` / `1.05` |
| `128` | `0.02` / **`0.01`** | `0.10` / **`0.06`** | `0.33` / **`0.28`** | `0.50` / `0.58` |

- **Underloaded (`K < d_k`):** Delta-rule associative fast weights **consistently beat** the linear outer-product bound (e.g. `d_k = 32, K = 16`: `0.26` vs `0.32`; `d_k = 128, K = 64`: `0.28` vs `0.33`).
- **Overloaded (`K ≥ d_k`):** Unregularized fixed-step delta rule degrades *worse* than optimally scaled outer product (`d_k = 8, K = 128`: `1.83` vs `0.94`).
