# Research Round 82 — Response to Review Commit `6692b22`

- **Protocol:** `research_round82_review_6692b22`
- **Base commit:** `c496fd296a2c491aa5e0c9146482d4141058fa57`
- **Script:** [research_round82.py](../research_round82.py) (`sha256: ca41e5767425236dd4c1c31363a719d51eccf2464cc1516fb25b9221de680ebd`)
- **Artifact:** [runs_v3/research_round82/results.json](../runs_v3/research_round82/results.json) (`sha256: a3cd408e868f021a52c9550078d5744471e37ba1e2bf30b9ba22c07f51839fd9`, verified via `MANIFEST.sha256`)
- **Runtime:** `142.22 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Explicit Corrections Acknowledged from Review `6692b22`
- At true rank `16`, R81 saved errors are `0.05167` vs `0.01165` (`4.44×` dense RLS); equal rank does not imply equal accuracy.
- At `d = 384`, the `24×` ratio counted only the `49,152 B` factor matrices. Including `X_buf`, `Y_buf`, `U₀`, `M`, and `Vt_y` gives **`196,608 B`** simultaneous bytes vs **`1,179,648 B`** dense RLS (**`6.00× ↓`**, still `O(dr)`).

---

## Q1 — Every Route to a Permanent Write (`20` Paired Seeds, Randomized Fact IDs & Ordering)

Mixes genuine changes and subtle repeated biased proposals on the same facts, with fixed `25%` audit spend, delayed audits (`delay ∈ {0, 10, 40}`), and `10%` imperfect audit labels.

| Config | `direct` harmful | `strict` harmful | **`rev_prov` harmful** | Paired `Δdmg` 95% CI (`rev − strict`) | `final_mse` (`rev` / `strict`) | `rev` peak queue (B) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bias=0.70, d=0, err=0.00` | `79.0` | `1.1` | **`0.0`** | **`[-1.59, -0.31]`** | `0.432 / 0.255` | `10,208` |
| `bias=0.20, d=0, err=0.00` | `81.3` | `6.1` | **`0.0`** | **`[-1.33, -0.68]`** | `0.431 / 0.270` | `10,400` |
| `bias=0.10, d=0, err=0.00` | `80.7` | `17.6` | **`0.0`** | **`[-3.21, -2.04]`** | `0.405 / 0.248` | `10,368` |
| `bias=0.20, d=10, err=0.10` | `78.8` | `9.4` | **`3.4`** | **`[-1.51, -0.73]`** | `0.453 / 0.273` | `10,272` |
| `bias=0.20, d=40, err=0.10` | `77.3` | `8.7` | **`3.7`** | **`[-1.17, -0.33]`** | `0.422 / 0.250` | `10,368` |

**Takeaway:** `reversible_provisional` beats `strict_mode` on cumulative permanent damage across **all 5 regimes** with every paired 95% CI strictly excluding zero (and hits `0.0` harmful writes at `err = 0.00` across all bias scales down to `0.10`). Honest delay tradeoff: permanent `final_mse` is higher (`0.405–0.453` vs `0.248–0.273`) because genuine shifts wait in the provisional layer (`~10.3 KB` including metadata) until audited.

---

## Q2 — Noise vs Subspace Change (`d = 128`, `r = 16`, `r_true = 8`, `T = 512`, `20` Paired Seeds)

Reported values are **last-40 latent (noiseless) L2** and mean refreshes:

| Scenario | `σ = 0.01` (`off / r81 / chl`) | `σ = 0.08` (`off / r81 / chl`) | `σ = 0.15` (`off / r81 / chl`) | `σ = 0.25` (`off / r81 / chl`) |
| :--- | ---: | ---: | ---: | ---: |
| `stationary` | `0.036 / 0.036 / 0.036` (`0/0`) | `0.062 / 0.062 / 0.062` (`0/0`) | `0.099 / 0.138 (1.5r) /` **`0.099 (0.0r)`** | `0.148 / 0.243 (12.9r) /` **`0.148 (0.0r)`** |
| `abrupt_shift` | `0.251 /` **`0.096 (1.0r)`** `/ 0.251 (0.0r)` | `0.248 /` **`0.109 (1.0r)`** `/ 0.248 (0.0r)` | `0.251 / 0.175 (2.7r) / 0.251 (0.0r)` | `0.266 / 0.246 (13.0r) / 0.266 (0.0r)` |
| `gradual_shift` | `0.248 /` **`0.100 (1.0r)`** `/ 0.248 (0.0r)` | `0.245 /` **`0.128 (1.0r)`** `/ 0.245 (0.0r)` | `0.249 / 0.180 (4.8r) / 0.249 (0.0r)` | `0.264 / 0.246 (13.0r) / 0.264 (0.0r)` |

**Exact simultaneous byte accounting at `d = 384`:** `rf = 196,608 B` (`X_buf + Y_buf + U₀ + M + Vt_y`) vs `dense = 1,179,648 B` (**`6.00× ↓`**).

**Honest calibration finding:** `challenger_basis` completely eliminated all stationary false refreshes (`1.5 → 0.0` at `σ = 0.15`, `12.9 → 0.0` at `σ = 0.25`), preserving exact baseline latent L2. However, its fixed `excess > 0.08` trigger was too conservative to fire on abrupt/gradual shifts (`0.0` refreshes across all shift regimes), so it missed `r81`'s shift recovery (`0.251 → 0.096`). Next step is a **relative** excess trigger (`orth2 / exp_noise_orth > γ`) rather than a fixed `0.08`.

---

## Q3 — Unbiased Off-Diagonal Cross-Moment `T` on Unfiltered Windows (`100` Fresh Paired Streams)

Negative calibration result for hard-coded `T_thr = 0.0005` on unfiltered `K ∈ {8, 16, 32}` consecutive observations:

| Config | `clean` | `n08` | `n15` | `blend` | `decoy_ws` | `unrel_ws` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `K=8, thr=0.0005` | `1.00` | `1.00` | `0.99` | `0.96` | `0.88` | `0.49` |
| `K=16, thr=0.0005` | `1.00` | `1.00` | `0.99` | `0.96` | `0.87` | `0.37` |
| `K=32, thr=0.0005` | `1.00` | `1.00` | `0.99` | `0.96` | `0.89` | `0.29` |

**Honest takeaway:** Fixed `T_thr = 0.0005` sits well above the finite-sample magnitude of `T` on both decoys and unrelated operators (`decoy_ws = 0.87–0.89`). Thresholds must be calibrated directly against the empirical permutation null rather than hard-coded.

---

## Q4 — GPU-Cost-Matched Selective Re-encoding with Live Vector Insertion (`25%` Budget, `384D → 768D`)

Timed live encoding + insertion + mixed-shard scoring on RTX 5060 Ti (`f = 0.75`, multi-qrel, `n_q = 100`):

| Dataset | `base MRR` | **`uncertainty` MRR (ms)** | `doc_length` MRR (ms) | `random_5seed` MRR (ms) | Paired `ΔMRR` 95% CI (`unc − rand`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SciFact** | `0.591` | `0.661` (`1,801`) | `0.663` (`2,169`) | `0.659` (`1,769`) | `[-0.036, +0.045]` |
| **NFCorpus** | `0.413` | **`0.480` (`4,471`)** | `0.449` (`5,655`) | `0.435` (`4,792`) | **`[+0.007, +0.086]`** |

**Key result:** On heterogeneous **NFCorpus**, uncertainty-ordered live re-encoding significantly beats random selection at **lower** measured GPU time (`0.480` in `4,471 ms` vs `0.435` in `4,792 ms`, **95% CI `[+0.007, +0.086]`**, **`+0.0150 MRR/s`**). On more homogeneous **SciFact**, uncertainty, length, and random perform within noise (`[-0.036, +0.045]`), so uncertainty ordering should be adopted selectively where corpus heterogeneity yields verified lift over random.
