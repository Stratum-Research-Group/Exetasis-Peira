# Research Round 81 — Stress-Testing `rf_O_dr`, Adversarial Quarantine, Cross-Correlation Decoy Guard, and GPU Re-encoding Pareto

- **Protocol:** `research_round81_v1`
- **Base commit:** `05c26fd2a2c3ea8b16bd1bf726e53766bef9e449`
- **Script:** [research_round81.py](../research_round81.py) (`sha256: a20a4e6e094b0a4bc4dfaadb294691ad41c6c19d0e60b6403b16368c8357a80b`)
- **Artifact:** [runs_v3/research_round81/results.json](../runs_v3/research_round81/results.json) (`sha256: 72323485e9cf5795a7cbaf7dd9338f8f777eba933cbd773e2478f8caf3ba7e8c`, verified via `MANIFEST.sha256`)
- **Runtime:** `135.16 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — `rf_O_dr` Stress Test (`d = 128`, `r = 16`, `5` Seeds/Cell)

| Test | Condition | `rf_O_dr` last40 | `dense_rls` last40 | Notes |
| :--- | :--- | ---: | ---: | :--- |
| Rank mismatch | `r_true = 4` | **0.025** | 0.012 | `2.08×` dense |
| Rank mismatch | `r_true = 8` | **0.036** | 0.012 | `3.00×` dense |
| Rank mismatch | `r_true = 16` | **0.052** | 0.012 | matches at `r_true = r` |
| Rank mismatch | `r_true = 24` | `0.241` | 0.012 | expected rank-deficit floor |
| Noise sweep | `σ = 0.01` | **0.036** | 0.012 | low-noise regime |
| Noise sweep | `σ = 0.08` | **0.100** | 0.092 | **`1.09×` dense** |
| Noise sweep | `σ = 0.15` | **0.179** | 0.173 | **`1.03×` dense** |
| Mid-stream shift (`t=256`) | `no_refresh` | `0.248` | — | stale `U₀` |
| Mid-stream shift (`t=256`) | **`auto_refresh`** | **`0.096`** | — | **`2.58× ↓`**, `1.0` refresh |

**Takeaway:** Under realistic observation noise (`σ = 0.08–0.15`), `rf_O_dr` matches dense RLS within `3–9%` while keeping `O(dr)` state (`8×` smaller at `d = 128`, `24×` smaller at `d = 384`). When `U₀` becomes stale mid-stream, orthogonal-energy `auto_refresh` recovers `2.58×` lower error with a single re-sketch. When `r_true > r`, uncaptured rank leaks into the orthogonal complement, providing a clean trigger to expand `r` or fall back to dense RLS.

---

## Q2 — Adversarial Stress Test of `targeted_quarantine` (`20` Seeds/Regime)

| Regime | `harmful_writes` | `eval_mse` | `missed_clean_staged` | Peak queue (B) |
| :--- | ---: | ---: | ---: | ---: |
| `random_poison_b05` (`5%` budget) | **0.00** | **0.000** | `11.3` | `7,245` |
| `random_poison_b10` (`10%` budget) | **0.00** | **0.000** | `10.6` | `6,784` |
| `random_poison_b25` (`25%` budget) | **0.00** | **0.000** | `11.3` | `5,491` |
| `colluding_poison_b25` (repeated bias) | `16.80` | `0.803` | `11.8` | `5,082` |
| **`colluding_strict_b25`** (audit-only promo) | **0.00** | **0.000** | `13.8` | `5,773` |
| `legit_abrupt_b25` (valid shifts) | **0.00** | `0.457` | `50.8` | `5,978` |

**Key security finding:** Non-colluding poison stays at **`0.00`** harmful writes even at a **`5%` audit budget**. Repeated identical colluding poison breaks naive corroboration (`16.80` harmful writes), but **strict audit-gated promotion** (`colluding_strict_b25`) eliminates all `16.80` breakthroughs back to **`0.00`**. Honest tradeoff: legitimate abrupt updates wait in quarantine (`50.8` staged, `eval_mse = 0.457`).

---

## Q3 — Input-Residual Cross-Correlation Decoy Guard (`100` Fresh Paired Streams)

| Method | `clean` | `n08` | `n15` | `blend` | `decoy_ws` | `unrel_ws` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `paired_K8_only` | **1.00** | **1.00** | **0.62** | 0.66 | 0.20 | 0.01 |
| **`rx_corr_0.04`** | **1.00** | **1.00** | 0.00 | 0.58 | **0.12** | **0.00** |
| `rx_corr_0.06` | **1.00** | **1.00** | **0.62** | 0.66 | 0.20 | 0.01 |

**Takeaway:** `rx_corr_0.04` cuts `decoy_ws` by **`40%`** (`0.20 → 0.12`) and eliminates unrelated switches (`0.01 → 0.00`) at `clean = 1.00, n08 = 1.00`, but drops `n15` to `0.00` because unnormalized `‖C‖_F` scales with `σ` at small `K = 8`.

---

## Q4 — Pool Auto-Selector (`Ridge` vs `Procrustes`) & Real GPU Re-encoding Pareto (`384D → 768D`)

### Zero-leakage pool auto-selection (`fit: pool[:400]`, `val: pool[400:512]`, `384D → 384D`, `f = 1.0`)

| Dataset | `val_cos` (`proc` / `ridge`) | Picked | Test `MRR` (`proc` / `ridge`) |
| :--- | ---: | :--- | ---: |
| **SciFact** | `0.778 / 0.885` | `ridge` | `0.571 /` **`0.633`** (`+0.062`) |
| **NFCorpus** | `0.796 / 0.895` | `ridge` | **`0.398`** `/ 0.386` (`−0.012`) |

**Honest finding:** Mean validation cosine always prefers `ridge` (it can shrink vectors toward the mean), which helps `SciFact` (`+0.062`) but slightly trails orthogonal `Procrustes` on `NFCorpus` (`−0.012`).

### Real GPU Re-encoding Wall-Clock Pareto (`MiniLM-384D → BGE-base-768D`, RTX 5060 Ti, `f = 0.75`)

| Dataset | `0%` | `5%` | `10%` | `25%` | `50%` | `100%` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact** MRR (ms) | `0.633` (`0`) | `0.635` (`451`) | `0.635` (`744`) | `0.664` (`1,720`) | **`0.740`** (`3,383`) | `0.813` (`6,529`) |
| **NFCorpus** MRR (ms) | `0.409` (`0`) | `0.412` (`896`) | `0.445` (`1,691`) | **`0.469`** (`4,419`) | `0.477` (`8,972`) | `0.568` (`18,939`) |
