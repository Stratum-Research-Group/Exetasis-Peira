# Research Round 77 — Alternating Convex `O(dr + r²)` RLS, Noise-Adaptive Recall Confirmation, and Unequal-Dimension Real Bi-Encoder Migration (`384D ↔ 768D`)

- **Protocol:** `research_round77_v1`
- **Base commit:** `15a10321d55c0b95c4af94d71e4417dc1b5b9719`
- **Script:** [research_round77.py](../research_round77.py) (`sha256: a236337ca30caf0ed18ffcdedb16176af3fc55e1069b4eeee87a3b7e051d1324`)
- **Artifact:** [runs_v3/research_round77/results.json](../runs_v3/research_round77/results.json) (`sha256: 88d42c1f7119bf3f91c13e65c2026848609fe941d8a5de140c9596b551da3b0f`, verified via `MANIFEST.sha256`)
- **Runtime:** `20.76 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Alternating Convex `O(dr + r²)` RLS (Negative Result)

Tested alternating convex RLS (`U` updated by exact rank-`r` RLS with `r × r` covariance `P_r`, `V` rotated via small `O(dr)` tangent steps and re-orthogonalized with `P_r` reset every `32` steps) across `d ∈ {64, 128, 256, 384}`, `r = 16`, `5` seeds each, against `zero`, `dense_rls`, and factored SGD (`O(dr)`).

| `d` | `zero` last40 | `dense_rls` last40 | `sgd_O_dr` last40 | `alt_rls_O_dr` last40 | `alt_rls` bytes | Compression vs dense | `alt_rls` µs/step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.338 | 0.012 | 0.205 | **0.360** | 9,216 | 3.6× ↓ | 17.0 |
| 128 | 0.245 | 0.012 | 0.165 | **0.264** | 17,408 | 7.5× ↓ | 18.7 |
| 256 | 0.174 | 0.012 | 0.127 | **0.181** | 33,792 | 15.5× ↓ | 23.0 |
| 384 | 0.138 | 0.012 | 0.111 | **0.144** | 50,176 | 23.5× ↓ | 28.0 |

**Interpretation (honest negative result):** While `alt_rls` achieves the target `O(dr + r²)` storage (`23.5× ↓` at `d = 384`, `28.0 µs/step`), it underperforms both factored SGD (`0.111–0.205`) and the `zero` baseline (`0.138–0.338`) at every tested dimension. Because `V` starts as a random `d × r` orthonormal basis capturing only `r/d` of the true rank-8 operator energy, the tangent update on `V` moves too slowly inside the `4d`-step horizon, and resetting `P_r = 10 I` every `32` steps discards accumulated covariance before `U` can cancel noise. Closing the matrix-free gap therefore requires **data-driven subspace initialization** (e.g., streaming sketched SVD on the first `k` samples) or **two-sided exact `r × r` alternating RLS** without periodic covariance resets.

---

## Q2 — Noise-Adaptive `wait_tight` 3-Step Relative Recall Confirmation (`50` Seeds)

Replaced the fixed `ce < 0.12` gate with a 3-step relative confirmation rule requiring a cached candidate to satisfy **both** `ce < 0.45 · e_lr` and `ce < 0.50 · e_base`, with mean `ce / e_base < 0.40` across `3` consecutive steps (`50` seeds per scenario; `long_domains` sets `dwell = 400`).

| Scenario | `hit_rate` | `next_15_err` | `all_err` |
| :--- | ---: | ---: | ---: |
| `clean_return` | **0.96** | 0.0791 | 0.0537 |
| `long_domains` (`dwell=400`) | **0.90** | 0.0854 | 0.0378 |
| `noisy_return_0.08` | **0.08** | 0.1752 | 0.0804 |
| `noisy_return_0.15` | **0.00** | 0.2207 | 0.1020 |
| `partial_blend_50` | **0.00** | 0.1118 | 0.0563 |
| `decoy_shared_subspace` | **0.02** | 0.1883 | 0.0594 |

**Interpretation (tradeoff / partial negative result):** The `F0`-relative gate achieves strong selectivity on `clean_return` (`0.96`), `long_domains` (`0.90`), `partial_blend_50` (`0.00`), and `decoy_shared_subspace` (`0.02`, near-zero false hits). However, under elevated observation noise (`noisy_return_0.08` and `0.15`), the irreducible noise floor inflates `ce / e_base` above `0.50` even when the cached operator is exact, collapsing recall from R76's `1.00` (at `σ = 0.08`) down to `0.08` and `0.00`. A noise-robust rule should compare `ce` against `e_lr` (and a running variance estimate) rather than raw `ce / e_base`.

---

## Q3 — Real Cross-Architecture, Unequal-Dimension Migration (`all-MiniLM-L6-v2` 384D ↔ `BAAI/bge-base-en-v1.5` 768D)

First real unequal-dimension bi-encoder migration on BEIR SciFact unseen shard `B` (`1,000+` docs, `80` unseen queries `[80:160]`, strictly cumulative rolling migration, `0` reversions). Computed the exact polar factor semi-orthogonal Procrustes map `Q ∈ R^{768×384}` from unlabelled pool pairs (`max |QᵀQ - I₃₈₄| = 1.998e-15`).

- **Native `all-MiniLM-L6-v2` (384D):** `R@1 = 0.713`, `R@10 = 0.912`, `MRR = 0.794`
- **Native `BAAI/bge-base-en-v1.5` (768D):** `R@1 = 0.812`, `R@10 = 0.938`, `MRR = 0.862`

| `f_mig` (`384D → 768D`) | `uncal R@1` | `uncal MRR` | `global_fixed_zscore R@1` | `global_fixed_zscore MRR` | Gain (`ΔR@1 / ΔMRR`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.812 | 0.862 | 0.812 | 0.862 | 0.000 / 0.000 |
| 0.25 | 0.625 | 0.710 | **0.700** | **0.792** | +0.075 / +0.082 |
| 0.50 | 0.550 | 0.622 | **0.650** | **0.741** | +0.100 / +0.119 |
| 0.75 | 0.362 | 0.477 | **0.487** | **0.630** | +0.125 / +0.153 |
| 1.00 | 0.425 | 0.581 | 0.425 | 0.581 | 0.000 / 0.000 |

- **Reverse `768D → 384D` (query projection):** `R@1 = 0.438`, `R@10 = 0.800`, `MRR = 0.555` (`61.4%` of native MiniLM `R@1`).

**Takeaway:** `global_fixed_zscore` wins **every mixed fraction** on a real unequal-dimension (`384D ↔ 768D`) cross-architecture pair (`+0.075` to `+0.125` `R@1`, `+0.082` to `+0.153` `MRR`), extending its consistent win record across `SciFact` and `NFCorpus` and across `MiniLM-384D`, `BGE-small-384D`, `E5-small-384D`, and now `BGE-base-768D`. At `f = 1.00`, `R@1 = 0.425` (`52.3%` of native BGE-base-768D) reflects the inherent rank ceiling of mapping a `384D` source into half of a `768D` target space.
