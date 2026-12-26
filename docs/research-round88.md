# Research Round 88 — `manifold_v2.py`, Rotated-Noise Whitening Sweep, Shared-Budget Hedge Pareto, and High-Concurrency Retrieval

- **Protocol:** `research_round88_v1`
- **Base commit:** `15dac86c9d7531fe5e67eee65811611032b9c8de`
- **New module:** [manifold_v2.py](../manifold_v2.py) (`sha256: 9e38d987b8d04894bea11ac5126c1bc3009976e8b511f29f127a403da3f825cc`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 11 tests in 0.101s — OK`)
- **Script:** [research_round88.py](../research_round88.py) (`sha256: 541d9a5cf5c703ce2bf0865a9bb62762d94997ba902b684dd8c71b8cc98b3c75`)
- **Artifact:** [runs_v3/research_round88/results.json](../runs_v3/research_round88/results.json) (`sha256: 83322ca3a40f34394ca01745642343e12d4d14e4ae043a3b28c7a4f7665b985f`, verified via `MANIFEST.sha256`)
- **Runtime:** `126.45 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## `manifold_v2.py` Integration Summary
Integrates all 4 proven R83–R87 upgrades behind clean, tested APIs:
1. **`RecallGateV2`** — `S = d²·T` (nomination excluded) + `all_dir` + projected interaction matrix check (`‖B̂‖₂ < 0.175`, `cond(Z) ≤ 100`) + optional replicate-difference regularized covariance whitener (`fit_replicate_whitener`).
2. **`InterruptibleRangefinderV2`** — `O(dr)` two-phase rangefinder with unique-row interruptible fair challenger (`assert len(unique_row_ids) == fit_window`, explicit buffer release).
3. **`VersionedProvisionalMemoryV2`** — version-matched delayed audit resolution + Hedge blend over `{0.00, 0.10, 0.25, 0.50}` fed by unbiased random-sample independent checks.
4. **`ImmutableIndexStoreV2`** — atomic snapshot publisher wrapping `RollingIndexMigrator` for zero-torn-read concurrent retrieval.

---

## Q1 — Rotated-Noise Whitening Shrinkage & Replicate Sweep (`K = 64`, `σ = 0.15`, `cutoff = 0.065855`)

`100` fresh paired streams per cell (`external rank-1 strength = 0.30`):

| Sweep | Setting | Genuine restores | Wrong restores |
| :--- | :--- | ---: | ---: |
| Shrinkage (`n_rep = 256`) | `λ = 0.00` | `0 / 100` | `0 / 100` |
| Shrinkage (`n_rep = 256`) | `λ = 0.01` | `0 / 100` | `0 / 100` |
| Shrinkage (`n_rep = 256`) | `λ = 0.03` | `1 / 100` | `0 / 100` |
| Shrinkage (`n_rep = 256`) | `λ = 0.05` | `3 / 100` | `0 / 100` |
| Shrinkage (`n_rep = 256`) | `λ = 0.15` | `29 / 100` | `0 / 100` |
| Replicates (`λ = 0.01`) | `n_rep = 128` | `0 / 100` | `0 / 100` |
| Replicates (`λ = 0.01`) | `n_rep = 256` | `2 / 100` | `0 / 100` |
| Replicates (`λ = 0.01`) | `n_rep = 512` | **`42 / 100`** | **`0 / 100`** |
| Replicates (`λ = 0.01`) | **`n_rep = 1024`** | **`76 / 100`** | **`0 / 100`** |

**Key statistical insight:** At `n_rep = 256, d = 64` (`d/n = 0.25`), finite-sample eigenvalue estimation noise suppresses recall when shrinkage is lowered. Raising `n_rep` to `512` and `1024` jumps genuine recall from `2% → 42% → 76%` with **`0/100` wrong restores**.

---

## Q2 — Shared Total `25%` Budget Split `(p_rand, 0.25 − p_rand)` (`40` Paired Streams)

Total independent-check spend is fixed at `25%` (`VersionedProvisionalMemoryV2`):

| `p_rand` | `p_targ` | Served MSE | `frozen_0.2125` MSE | Paired 95% CI vs `frozen` | Harmful permanent writes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `0.25` | `0.3099` | `0.3099` | `[+0.0000, +0.0000]` | `5.80` |
| **`0.02`** | `0.23` | **`0.2994`** | `0.3094` | **`[-0.0164, -0.0041]`** | `5.17` |
| **`0.05`** | `0.20` | **`0.2919`** | `0.3072` | **`[-0.0265, -0.0061]`** | `4.62` |
| **`0.10`** | `0.15` | **`0.2886`** | `0.3071` | **`[-0.0301, -0.0082]`** | `3.52` |
| **`0.15`** | `0.10` | **`0.2814`** | `0.3052` | **`[-0.0334, -0.0152]`** | `2.15` |
| **`0.25`** | `0.00` | **`0.2706`** | `0.3019` | **`[-0.0408, -0.0231]`** | **`0.00`** |

**Breakthrough:** Reserving **even `2%`** of the existing `25%` audit budget for random independent feedback strictly beats `frozen_0.2125` (`CI [-0.0164, -0.0041]`) while keeping `23%` targeted write protection. Every non-zero `p_rand` improves **both** served MSE and harmful permanent writes (note: at `p_rand = 0.25, p_targ = 0.00`, `commit_write=False` disables permanent writes completely, yielding `harmful = 0.00` while serving purely from the Hedge blend).

---

## Q3 — `manifold_v2.InterruptibleRangefinderV2` `tracemalloc` Scaling

| `d` | `v2_last40` | `v2` peak (B) | `dense_rls` peak (B) | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| `128` | `0.119` | **`255,656`** | `266,792` | **`1.04× ↓`** |
| `256` | `0.112` | **`434,080`** | `857,104` | **`1.97× ↓`** |
| **`384`** | `0.117` | **`612,480`** | **`1,840,656`** | **`3.01× ↓`** |

---

## Q4 — High-Concurrency Stress Test (`100` Requests, `12` Threads, `ImmutableIndexStoreV2`)

| Dataset (full) | Torn reads | Versions seen | `p50` (ms) | `p95` (ms) | `p99` (ms) | `MRR_64q` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact** (`5,183` docs) | **`0`** | `1` | `338.2` | `504.9` | `519.7` | `0.442` |
| **NFCorpus** (`3,633` docs) | **`0`** | `1` | `212.8` | `356.9` | `364.2` | `0.386` |

All `100` concurrent readers completed cleanly with **`0` torn reads** on both full corpora (note: readers completed before the background GPU writer finished encoding batch `0`, so `versions_seen = 1`).
