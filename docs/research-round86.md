# Research Round 86 — Response to Review Commit `18c652a`

- **Protocol:** `research_round86_review_18c652a`
- **Base commit:** `82ab7567879ff70b609bacfaac5bef4b4b3c3585`
- **Script:** [research_round86.py](../research_round86.py) (`sha256: b5e6736d9628e4d066f41be2b517e7dc8541ee8c48b60f1bcd27eb8b7566474b`)
- **Artifact:** [runs_v3/research_round86/results.json](../runs_v3/research_round86/results.json) (`sha256: 8da99b7a9fbdc4f80b7a0abf2a436a031fd503d3a0c23151c4b4b7720bdca689`, verified via `MANIFEST.sha256`)
- **Runtime:** `200.15 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — External-Direction Recall Detection (`100` Fresh Paired Streams `86300–86399`)

Tests rank-1 changes placed strictly **outside both** cached spans (`U₀` and `V₀`):

| Method | `clean / n08 / n15` | `coup_0.10` | `ext.3 / .01` | `ext.1 / .01` | `ext.3 / .08` | `ext.3 / .15` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r85_matrix_K32` | `100 / 100 / 100` | `100%` | `100%` | `100%` | `100%` | `98%` |
| **`sv1_energy_K32`** | **`100 / 100 / 100`** | **`1%`** | **`0%`** | **`2%`** | `65%` | `98%` |
| `split_pred_K32` | `100 / 100 / 100` | `100%` | `100%` | `100%` | `100%` | `97%` |
| `split_pred_K64` | `38 / 100 / 100` | `23%` | `22%` | `25%` | `44%` | `84%` |

**Result:** `sv1_energy_K32` (`σ₁(R)² / ‖R‖_F² > 0.18` and `σ₁(R)/√K > 0.009`) reproduces `18c652a` on `100` fresh seeds — catching `99%` of `coupling_0.10`, `100%` of `ext.3/.01`, and `98%` of `ext.1/.01` with `300/300` genuine restores. At higher noise (`σ ≥ 0.08`), `ext.3` escapes (`65–98%`). `split_pred` is a negative result (powerless at `K=32`, rejects `62%` of clean returns at `K=64`).

---

## Q2 — Scoring the Read That Was Actually Served (`40` Paired Streams, Randomized Regime Order)

Saves the exact pre-update `(perm, prov, vid)` and candidate predictions `pred_w` at read time, and scores them **only** when an independent correction arrives for that exact `vid`:

| Policy | Overall served MSE | Paired 95% CI |
| :--- | ---: | :--- |
| `w = 0.00` | `0.3712` | — |
| `w = 0.10` | `0.3293` | — |
| `w = 0.25` | `0.2893` | — |
| **`w = 0.50`** | **`0.2832`** | — |
| **`hedge_served_actual`** | **`0.2907`** | **vs `0.10`: `[-0.0521, -0.0261]`**, vs `0.50`: `[-0.0075, +0.0226]` |

**Breakthrough:** Fixing the R85 proxy-scoring bug drops Hedge MSE from `0.3383 → 0.2907` — **strictly beating fixed `0.10` by `−0.0386` (95% CI `[-0.0521, -0.0261]`)** and **statistically tying fixed `0.50`** across randomized regime orderings.

---

## Q3 — Interruptible Challenger Schedule & Same-Profiler `tracemalloc` Parity (`d = 128`, `20` Seeds)

Monitors surprise on **every** observation; sustained jump (`3` steps `> 1.5 · err_ema`) interrupts the active candidate and restarts from a bounded recent buffer.

| Scenario | `periodic_64` L2 | **`interruptible` L2** (`flags / disp / repl`) | Untraced `p99 / max` (µs) |
| :--- | ---: | ---: | ---: |
| `stationary s=0.15` | `0.1410` | **`0.1410`** (`0.0 / 0.0 / 0.0`) | `2,390 / 4,790` |
| `abrupt s=0.01` | `0.1680` | **`0.1645`** (`3.5 / 3.5 / 1.0`) | `2,254 / 3,439` |
| `abrupt s=0.15` | `0.1897` | `0.1900` (`0.7 / 0.7 / 1.3`) | `2,253 / 3,361` |
| `gradual s=0.15` | `0.1820` | **`0.1820`** (`0.0 / 0.0 / 1.1`) | `2,280 / 3,871` |

- **Same-profiler `tracemalloc` peak at `d = 128`:** `interruptible = 264,152 B` vs `dense_rls = 265,744 B` (**honest tie at `d = 128`**; asymptotic `O(dr)` savings require `d ≥ 256`).
- **Key fix verified:** Unlike R85 (`0` early flags), `interruptible` actively fires and displaces mid-cycle fits on abrupt shifts (`3.5` flags/displacements at `σ = 0.01`, `0.0` false triggers on stationary noise).

---

## Q4 — `5`-Mask Immutable-Snapshot GPU Deadline Benchmark (`0/20` Overruns)

Full corpora, adaptive batch sizing (`64 → 32 → 16`), rotated policy order, explicit setup time logged separately:

| Dataset (full) | Setup (ms) | Deadline | `unc` MRR (`max ms, ov`) | `rand` MRR (`max ms, ov`) | Paired 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SciFact** (`5,183` docs) | `50,356` | `2.0 s` | `0.530` (`1,877`, **`0`**) | **`0.534`** (`1,902`, **`0`**) | `[-0.014, +0.004]` |
| **NFCorpus** (`3,633` docs) | `37,376` | `3.0 s` | **`0.448`** (`2,870`, **`0`**) | `0.443` (`2,714`, **`0`**) | `[-0.007, +0.019]` |

**Conclusion:** Confirms `18c652a`. Zero deadline overruns across all `20` runs; both paired 95% CIs span zero across `5` independent migration masks. Retain **`random`** as the simpler zero-overhead default control on both collections.
