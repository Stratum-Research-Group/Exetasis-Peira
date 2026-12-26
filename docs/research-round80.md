# Research Round 80 — Rangefinder Warm-Start `O(dr)` Learner, Quarantine Memory Protection, Decoy Orth Guard, and Multi-Qrel Migration Diagnostics

- **Protocol:** `research_round80_v1`
- **Base commit:** `9f222997d8b024cd6b0efe36bd3d52d8dc955e6a`
- **Script:** [research_round80.py](../research_round80.py) (`sha256: 27d8fc789bbee42ac2cebe0144264e8c0e47135a93379547cedb2122ef134d2e`)
- **Artifact:** [runs_v3/research_round80/results.json](../runs_v3/research_round80/results.json) (`sha256: 33bddf265ee5804fe6b030e7bbf56fa9dc4a5f3523f7472de5029dc20f2131cc`, verified via `MANIFEST.sha256`)
- **Runtime:** `90.48 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Decoy-Resistant Orthogonal-Complement Guard (`100` Fresh Paired Streams, Partial Negative Result)

Evaluated `paired_K8_only`, `orth_energy_guard` (`max_orth_ratio = 0.72`), and `orth_plus_abs_guard` (`abs_cap = 0.14`) on `100` fresh paired streams (`80100–80199`):

| Method | `clean` | `n08` | `n15` | `blend` | `decoy_ws` | `unrel_ws` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `paired_K8_only` | **1.00** | **1.00** | **0.59** | 0.70 | 0.26 | **0.00** |
| `orth_energy_guard` | **1.00** | **1.00** | 0.27 | 0.63 | 0.25 | **0.00** |
| `orth_plus_abs_guard` | **1.00** | **1.00** | 0.00 | 0.63 | 0.25 | **0.00** |

**Honest takeaway:** Adding an orthogonal-complement energy ratio threshold (`0.72`) barely moved `decoy_ws` (`0.26 → 0.25`) while cutting `noisy_return_0.15` recall in half (`0.59 → 0.27`), and adding `abs_cap = 0.14` dropped `n15` to `0.00`. Retain `paired_K8_only` over these static orth/abs caps; rejecting shared-direction decoys requires testing **directional error correlation across input subspaces** rather than raw residual norm ratios.

---

## Q2 — Two-Phase Matrix-Free `O(dr)` Online Rangefinder Warm-Start (Breakthrough)

Phase A buffers `k = 2r` (`32`) streaming `(x, y)` pairs, computes the exact top-`r` output column span `U₀ ∈ R^{d×r}` via thin SVD of `Y_buf`, and warm-starts `M = U₀ᵀD ∈ R^{r×d}` via `20` Kaczmarz passes (`O(dkr)`). Phase B runs exact online projected Kaczmarz updates on `M` with **zero `d × d` matrices** (`r = 16`, `5` seeds/dim, `T = 4d`).

| `d` | `zero` last40 | `dense_rls` last40 | `sgd_O_dr` last40 | **`rf_O_dr` last40** | `rf` bytes | Compression vs dense | `rf` µs/step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.340 | 0.012 | 0.212 | **0.050** | 8,192 | **4.0× ↓** | 17.6 |
| 128 | 0.241 | 0.012 | 0.161 | **0.037** | 16,384 | **8.0× ↓** | 13.3 |
| 256 | 0.170 | 0.012 | 0.129 | **0.027** | 32,768 | **16.0× ↓** | 12.6 |
| **384** | 0.140 | 0.012 | 0.114 | **0.023** | **49,152** | **24.0× ↓** | **12.6** |

**Breakthrough:** Clears the `≤ 2× dense_rls` accuracy target at `d = 384` (**`0.023` vs `0.012`**, **`4.96×` better than R75 SGD**, **`6.26×` better than R77 alternating RLS**) with **`24.0×` smaller state** (`49,152 B` vs `1,179,648 B`) and **`12.6 µs/step`**.

---

## Q3 — Multi-Qrel `SciFact` vs `NFCorpus` Diagnostics & `384D → 768D` Selective Re-encoding

### `384D → 384D` (`f = 0.75`, `n_q = 100`, all relevant docs per query)

| Dataset | `uncal MRR` | `gz MRR` | `pqz MRR` (`CI vs uncal`) | `ridge_pqz MRR` | `f=1.0 proc MRR` | `f=1.0 ridge MRR` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact** | `0.402` | **`0.637`** | `0.604` (`[+0.141, +0.265]`) | `0.636` | `0.567` | **`0.659`** |
| **NFCorpus** | `0.391` | `0.395` | **`0.431`** (`[-0.015, +0.096]`) | `0.421` | **`0.397`** | `0.364` |

### Unequal-Dim `384D → 768D` Selective Re-encoding (`MiniLM → BGE-base-768D`, MRR)

| Dataset | `0%` | `5%` | `10%` | `25%` | Gain (`0% → 25%`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SciFact** | `0.600` | `0.641` | `0.641` | **`0.678`** | **`+0.078`** |
| **NFCorpus** | `0.379` | `0.402` | `0.437` | **`0.468`** | **`+0.089`** |

**Interpretation:** On `SciFact`, unconstrained ridge beats orthogonal Procrustes at `f = 1.0` (`0.659` vs `0.567`, `+0.092 MRR`). On `NFCorpus`, per-query z-score slightly lifts MRR over `global_fixed_zscore` (`0.395 → 0.431`), though the paired 95% CI vs `uncal` still narrowly crosses zero (`[-0.015, +0.096]`). Target-free selective re-encoding delivers consistent, monotonic MRR gains across **both** datasets on the unequal-dimension `384D → 768D` pair.

---

## Q4 — Bounded Quarantine / Staging Buffer + Delayed Promotion (`20` Seeds, `25%` Budget)

| Policy | Harmful permanent writes | `poisoned_fact_mse` | `missed_clean_staged` | Peak queue bytes |
| :--- | ---: | ---: | ---: | ---: |
| `blind_write` | `80.00` | `1.706` | `0.0` | `0 B` |
| `random_audit` | `59.70` | `1.549` | `0.0` | `0 B` |
| `targeted_audit` | `42.15` | `0.954` | `0.0` | `0 B` |
| **`targeted_quarantine`** | **`0.00`** | **`0.000`** | `11.2` | **`5,440 B`** |

- **Paired 95% CI `harmful(targeted_quarantine − targeted_audit)`:** **`−42.15` `[−42.90, −41.45]`** (strictly excludes zero).
- **Tradeoff:** Eliminates **all** harmful permanent writes (`80.00 → 0.00`) in `5,440 B` of staging memory at the cost of temporarily holding `11.2` clean writes in quarantine awaiting corroboration or audit.
