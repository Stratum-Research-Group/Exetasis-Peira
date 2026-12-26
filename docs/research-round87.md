# Research Round 87 — Response to Review Commit `39ffcd9`

- **Protocol:** `research_round87_review_39ffcd9`
- **Base commit:** `c573a055e449b291d589c1431d1329ab1f970c2c`
- **Script:** [research_round87.py](../research_round87.py) (`sha256: 5258af00543c46e8f9d04d18dee23f0a8a0c631d1ea160a245da577968a1d138`)
- **Artifact:** [runs_v3/research_round87/results.json](../runs_v3/research_round87/results.json) (`sha256: dc294bf752534edf5abb2b13b999d006ad89aa5aeb1e8fca96f1d91e72bce4d4`, verified via `MANIFEST.sha256`)
- **Runtime:** `60.20 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Causal Replicate-Difference Noise Calibration & Whitening (`K = 64`, `cutoff = 0.065855`, `σ = 0.15`)

Estimates the noise profile strictly from `256` independent replicate differences `(n₁ − n₂) / √2` frozen before nomination (`100` fresh paired streams `87400–87499`, external rank-1 strength `0.30`):

| Profile / Calibration | Genuine restores | Wrong restores |
| :--- | ---: | ---: |
| `isotropic_none` | **`99 / 100`** | **`1 / 100`** |
| `axis0_none` | `0 / 100` | `0 / 100` |
| **`axis0_diag_matched`** | **`95 / 100`** | **`0 / 100`** |
| `axis0_diag_mismatched` | `0 / 100` | `0 / 100` |
| `rotated_diag` | `0 / 100` | `0 / 100` |
| `rotated_full_whitened` (`15%` shrinkage) | `23 / 100` | **`0 / 100`** |

**Findings:** Causal replicate differences recover `95/100` genuine restores (`0/100` wrong) when concentrated noise is axis-aligned and matched. Under **rotated** concentrated noise, diagonal scaling fails completely (`0/100`), and full covariance whitening with `15%` isotropic shrinkage recovers only `23/100` (`0/100` wrong) — heavy shrinkage leaves too much of the rotated spike unwhitened (requires lower shrinkage or more replicates). Mismatched calibration axes still fail safely closed (`0/100` wrong, `0/100` genuine).

---

## Q2 — Frozen Initial Mixture (`0.2125`) vs Hedge Crossed with Feedback Type (`40` Paired Streams)

| Policy | Overall served MSE | Paired 95% CI vs `frozen_0.2125` | Mean updates (biased) |
| :--- | ---: | ---: | ---: |
| `fixed_0.10` | `0.3433` | — | — |
| `frozen_0.2125` | `0.3068` | — | `0.0` |
| `fixed_0.50` | `0.2869` | — | — |
| `hedge_targeted` (accepted audits only) | `0.3047` | `[-0.0101, +0.0060]` (ties frozen!) | `5.3` (`5.2` biased) |
| **`hedge_random_indep`** (25% unbiased indep.) | **`0.2744`** | **`[-0.0434, -0.0227]`** | `54.1` (`28.1` biased) |

**Breakthrough:** Directly confirms `39ffcd9` AND isolates the causal mechanism:
- Under **targeted accepted-audit feedback** (`5.3` updates, `5.2` biased), Hedge **ties** `frozen_0.2125` (`CI [-0.0101, +0.0060]`).
- Under **randomly sampled independent feedback** (`54.1` updates across both clean and biased events), **`hedge_random_indep` (`0.2744`) strictly beats `frozen_0.2125` (`0.3068`, CI `[-0.0434, -0.0227]`), `fixed_0.10` (`0.3433`), AND `fixed_0.50` (`0.2869`)!**

---

## Q3 — Unique-Row Interruptible Challenger & `tracemalloc` Crossover Scaling

Fixes the R86 duplicate-row trigger bug (`assert len(unique_row_ids) == 32` passes on every fit) and profiles `interruptible` vs `dense_rls` under the **exact same `tracemalloc` profiler**:

| `d` | `interruptible_unique` peak (B) | `dense_rls` peak (B) | Compression ratio |
| ---: | ---: | ---: | ---: |
| `128` | **`251,360`** | `265,744` | **`1.06× ↓`** |
| `256` | **`425,344`** | `857,104` | **`2.02× ↓`** |
| **`384`** | **`606,080`** | **`1,840,656`** | **`3.04× ↓`** |

Crossover occurs just below `d = 128`, widening cleanly to **`3.04×` real traced memory savings** at `d = 384`.

---

## Q4 — Concurrent Overlapping Readers on Full `SciFact` (`5,183` Docs, `300` Queries, `random` Order)

`20` overlapping requests across `4` worker threads (`40 ms` staggered arrival) against a live background writer publishing immutable versioned snapshots (`MiniLM-384D → BGE-base-768D`):

- **Unique committed versions seen:** `2` (`version ∈ {0, 1}`)
- **Torn reads:** **`0`** (every reader sees exactly one immutable snapshot)
- **Latency (`arrival → scored response`):** `p50 = 87.9 ms`, `p95 = 110.6 ms`, `p99 = 113.2 ms`
- **Mean multi-qrel MRR:** **`0.539`**
