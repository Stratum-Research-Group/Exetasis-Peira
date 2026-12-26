# Research Round 85 — Response to Review Commit `7fc369e`

- **Protocol:** `research_round85_review_7fc369e`
- **Base commit:** `e6d544701c7b0459a541c836cff6f0a0fe33c3a9`
- **Script:** [research_round85.py](../research_round85.py) (`sha256: 083bc7ff5163a0e3f991d20cc928f9158db01440c69190c5e9d45c03a7fcefed`)
- **Artifact:** [runs_v3/research_round85/results.json](../runs_v3/research_round85/results.json) (`sha256: c20743df367a631f3076bfdfe8a4ec5ea9394f0832f46384d6ead55bb05c7393`, verified via `MANIFEST.sha256`)
- **Runtime:** `178.27 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Matrix-Based Recall Discrimination Under Coupling & Rotation (`100` Fresh Paired Streams)

Adds `Z = XV`, `E = RU`, `B̂ = argmin ‖ZB − E‖_F²`, requiring `cond(Z) ≤ 100` and `‖B̂‖₂ < 0.175` on top of R84's `all_dir` gate (`K = 32`, `S_thr = 0.15`, fresh seeds `85200–85299`):

| Method | `clean` | `n08` | `n15` | `dec_weak_0.30` | `dec_random_dir` | **`coupling_0.30`** | **`rotation_0.25`** | `coupling_0.10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r84_all_dir` | `100%` | `100%` | `100%` | `0%` | `0%` | `100%` | `100%` | `100%` |
| **`r85_matrix_check`** | **`100%`** | **`100%`** | **`100%`** | **`0%`** | **`0%`** | **`0%`** | **`0%`** | `100%` |

**Result:** `r85_matrix_check` reproduces `7fc369e` on `100` fresh streams with `0` abstentions: **`300/300` genuine restores** (`clean / n08 / n15`) and **`0/400` wrong switches** across `dec_weak_0.30`, `dec_random_dir`, `coupling_0.30`, and `rotation_0.25`. Only `coupling_0.10` passes (`100%`) because `0.10 < 0.175 = ½ s_weak`.

---

## Q2 — Regime-Switching Adaptive Blending vs Stronger Fixed Baselines (`40` Paired Streams)

Within-stream regime switching: `[0..119]` stationary, `[120..239]` drifting (`12%`), `[240..359]` high-bias noisy (`0.35`). Identical writes and audit decisions across all policies:

| Policy | Served MSE | Paired 95% CI vs `fixed 0.10` |
| :--- | ---: | ---: |
| `w = 0.00` | `0.3777` | — |
| `w = 0.10` | `0.3351` | — |
| `w = 0.25` | `0.2922` | — |
| **`w = 0.50`** | **`0.2768`** | — |
| `r84_causal_auto` | `0.3439` | **`[+0.0033, +0.0142]` (worse than `0.10`)** |
| `hedge_corrected` | `0.3383` | `[-0.0006, +0.0068]` (ties `0.10`) |

**Honest conclusion:** Confirms `7fc369e`. Neither `r84_causal_auto` nor `hedge_corrected` beats simple fixed weights on regime-switching streams when only delayed binary verdicts are available. Use fixed `w = 0.10` as a conservative default (or `0.25` when drift is expected) rather than adaptive blending.

---

## Q3 — Combined Periodic + Early Challenger & `tracemalloc` Peak Memory (`d = 128`, `20` Seeds)

| Scenario | `periodic_64` L2 (repl) | `early_only` L2 (repl) | `combined` L2 (repl) | `tracemalloc` peak (B) | Worst step (µs, traced) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stationary s=0.15` | `0.1409` (`0.0`) | `0.1409` (`0.0`) | `0.1409` (`0.0`) | `249,136` | `25,011` |
| `abrupt s=0.01` | `0.1672` (`1.2`) | **`0.1639`** (`1.0`) | `0.1672` (`1.2`) | `249,200` | `15,508` |
| `abrupt s=0.15` | **`0.1901`** (`1.2`) | `0.2026` (`0.7`) | `0.1901` (`1.2`) | `249,200` | `24,107` |
| `gradual s=0.15` | **`0.1798`** (`1.1`) | `0.2007` (`0.0`) | `0.1798` (`1.1`) | `249,200` | `24,398` |

**Findings:** `combined` matches `periodic_64` identically with `0.0` stationary false replacements. Python `tracemalloc` measures `249.1–249.2 KB` peak (capturing SVD/NumPy/Python temporary heap allocations beyond the `83,968 B` named-array sum).

---

## Q4 — Genuine Immutable-Snapshot GPU Response-Deadline Enforcement (`0` Overruns Across All `12` Runs)

Stages each batch in a scratch copy and commits atomically **only if strictly within the elapsed wall-clock deadline** (`adaptive batch size 64 → 32 → 16`, rotated policy order, `3` independent migration masks):

| Dataset (full) | Deadline | **`unc` MRR (done, max ms, ov)** | `rand` MRR (done, max ms, ov) | Paired 95% CI (`unc − rand`) |
| :--- | ---: | ---: | ---: | ---: |
| **SciFact** (`5,183` docs) | `2.0 s` | `0.530` (`144`, `1,880`, **`0`**) | `0.530` (`144`, `1,861`, **`0`**) | `[-0.010, +0.013]` |
| **NFCorpus** (`3,633` docs) | `3.0 s` | **`0.442`** (`224`, `2,715`, **`0`**) | `0.437` (`224`, `2,748`, **`0`**) | `[-0.006, +0.017]` |

**Result:** **Zero deadline overruns (`0/12`)** across both datasets, all `3` migration masks, and both policies (`max = 1,880 ms ≤ 2,000 ms`, `max = 2,748 ms ≤ 3,000 ms`). Averaged over `3` independent masks with immutable-snapshot overhead, the NFCorpus advantage narrows to `+0.005 MRR` with CI spanning zero (`[-0.006, +0.017]`). Keep `random` as the zero-overhead default control on both collections until a stronger uncertainty signal beats random across repeated masks.
