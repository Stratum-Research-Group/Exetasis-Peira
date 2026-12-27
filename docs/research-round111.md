# Research Round 111 — Exploring All Five Untested Directions

- **Baseline commit:** `1be0c70ccfc7cca045fde77dd847188921d4b8ed`
- **Script:** `research_round111.py`
- **Artifact:** `runs_v3/research_round111/results.json` (`SHA-256: 9261256e7454fe3f38051b5f3e0b306b1f8102d8d0b333ab956d5e46b001fed2`, verified against `runs_v3/research_round111/MANIFEST.sha256`)
- **Runtime:** `67.65 s` (`exit 0`)

## Q1 — Real Embeddings (`all-MiniLM-L6-v2` + `wikitext`)
- **Status:** Used the documented synthetic fallback (`ModuleNotFoundError: datasets` in `~/clutch-venv`). Recorded honestly as `synthetic_fallback` (`d_eff=219.3`, `||D||_2=1.238`, `T_real=+1.0450`, `T_shuf=+0.0063`, `64/64` useful writes). Genuine `384D` encoding of cached repo/wikitext text without `datasets` remains a clean follow-up.

## Q2 — Heavy Tails (`t_3`), Poisoned Outlier (`+5σ`), & Nonlinear Bias

| Noise condition (`2,000` trials) | `verify_probe_only` (sample mean) | Robust median probe |
| --- | ---: | ---: |
| `gaussian` | **`0.0485`** | `0.0660` |
| `student_t3` | **`0.0500`** | `0.0620` |
| `outlier_1of8_5sig` | **`0.0505`** | `0.0840` |

- **Takeaway:** Self-normalized Student-`t` in `verify_probe_only` stayed calibrated (`0.0485–0.0505`) even under `t_3` and `1-of-8 +5σ` outlier corruption because the outlier inflates both numerator and denominator.
- **Nonlinear bias sweep** (`y = D x + α tanh(W x)`, `α ∈ {0.00, 0.05, 0.15, 0.30}`): `0.0000` harmful accepts across all four cells (`400` trials each).

## Q3 — Adaptive `ρ` Change Detector & Power Cost (`800` Streams, `ρ: 0.1 → 0.9`)

| Policy | FA `1–10` | FA `1–80` | Positive-gain power |
| --- | ---: | ---: | ---: |
| `trailing_50` | `17.57%` | `8.62%` | **`84.82%`** |
| `trailing_10` | `12.05%` | `6.05%` | `81.28%` |
| `fast_slow_trig` | **`9.83%`** | **`5.39%`** | `79.70%` |
| `conserv_1.0` | **`3.81%`** | **`4.24%`** | `77.46%` |

**Takeaway:** `conserv_1.0` eliminates the correlation-shift transient completely (`17.57% → 3.81%`) at a modest **`7.36 pp`** power cost (`84.82% → 77.46%`). `fast_slow_trig` cuts transient FA nearly in half (`9.83%`) with `79.70%` power.

## Q4 — Full E2E Integration (All 5 v2 Components) & SVD Latency Benchmark
- **E2E pipeline** (`InterruptibleRangefinderV2 → verify_write_with_coverage → SQLite RiskBudgetLedger → VersionedProvisionalMemoryV2 → ImmutableIndexStoreV2` with midstream checkpoint restart at `t=30`):
  - `restarted = True`, `admitted = 0`, `rejected = 60`, `ledger_count = 60`, `total_spent = 0.04918 <= 0.05`, `store_version = 0`.
- **Wall-clock latency (`verify_write_with_coverage`, dense SVD on `(d+16) × d`):**
  - `d=64`: **`80.80 ms/call`**
  - `d=128`: **`358.89 ms/call`**
  - `d=384`: **`1,436.89 ms/call`**
  - `d=768`: **`6,033.56 ms/call`** (**primary performance bottleneck** — caching/updating the SVD factor of `X_v` instead of recomputing per write is the clear next engineering optimization).

## Q5 — Multi-`τ` Hedge With Staggered Periods & Irregular Delays `U[20, 180]`

| Policy | Hot MSE | Rare MSE |
| --- | ---: | ---: |
| `const_0.5` | `0.25000` | `0.25000` |
| **`decay_250`** | **`0.21994`** | **`0.24585`** |
| `disc_500` | `0.22835` | `0.24611` |
| `multi_tau_hedge` | `0.23113` | `0.24662` |
| `disc_250` | `0.23115` | `0.24669` |
| `disc_75` | `0.23913` | `0.24817` |

**Takeaway:** Under staggered per-fact periods (`{250, 750, ∞}`) and irregular delays `U[20, 180]`, plain `decay_250` outperformed all binned predictors — showing that pooled age-bin sign learning works best when reversal periods are shared across facts.
