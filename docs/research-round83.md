# Research Round 83 — Response to Review Commit `322d045`

- **Protocol:** `research_round83_review_322d045`
- **Base commit:** `373192ec188870f8e27d9fa1940a2c66b6570f3a`
- **Script:** [research_round83.py](../research_round83.py) (`sha256: d0c04d4221792d042651ea4c545905b128180c8201aff0e3dcd3bb922847bb0d`)
- **Artifact:** [runs_v3/research_round83/results.json](../runs_v3/research_round83/results.json) (`sha256: 942208f7d107df3835b5c622562d1bbc6afb2914a77479bd7fc3cb6fcf600c07`, verified via `MANIFEST.sha256`)
- **Runtime:** `156.43 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Versioned Provisional Memory Utility (`20` Paired Seeds, Identical Events & Audits)

Every proposal carries a version ID (`vid`). Delayed audits resolve **only against their own version** (`unresolved_versions` tracked explicitly). Zero-delay labels resolve **within the same event**. Served error is scored strictly **before** updating against current truth.

| `delay` | `audit_only` served MSE | `readthrough` served MSE (`CI vs ao`) | **`provisional_blend` served MSE (`CI vs ao`)** | Harmful (`ao / bl`) | `bl` unresolved | `bl` peak total (B) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.324` | `0.386` (`[+0.034, +0.087]`) | **`0.263`** (**`[-0.079, -0.043]`**) | `3.4 / 3.4` | `0.00` | `10,742` |
| `10` | `0.244` | `0.348` (`[+0.082, +0.127]`) | **`0.215`** (**`[-0.043, -0.015]`**) | `4.0 /` **`3.3`** | `5.75` | `12,185` |
| `40` | `0.316` | `0.375` (`[+0.008, +0.097]`) | **`0.242`** (**`[-0.111, -0.046]`**) | `3.7 /` **`2.2`** | `16.60` | `16,088` |

**Result:** `provisional_blend` (`0.5 · perm + 0.5 · prov`) gives provisional memory a proven, measurable job — strictly reducing served error versus `audit_only` across **all three delays** (every paired 95% CI strictly excludes zero) with **zero increase** in permanent harmful writes (and lower harmful writes at delays `10` and `40` due to version-supersede protection). Raw `provisional_readthrough` is strictly worse than `audit_only`.

---

## Q2 — Fair `32`-Fit / `32`-Eval Periodic Challenger (`40` Randomized-Onset Streams/Regime)

`d = 128`, `r = 16`, `r_true = 8`, `T = 512`, onset randomized over `[160, 320]`. Candidate is fit on `32` obs, then **both** predictors are scored on the next `32` **before** updating each in its own coordinates. Replaces incumbent only if mean observed L2 drops `> 5%`.

| Scenario | `σ` | `off` full latent L2 | `r81` full latent L2 (repl) | **`periodic` full latent L2 (repl)** | Wins vs `r81` | `p95` (µs/step) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stationary` | `0.01` | `0.1042` | `0.1042` (`0.0`) | `0.1042` (`0.0`) | `0/40` | `26.5` |
| `stationary` | `0.15` | `0.1407` | `0.1722` (`1.7`) | **`0.1407` (`0.0`)** | **`33/40`** | `25.4` |
| `stationary` | `0.25` | `0.1779` | `0.2424` (`13.0`) | **`0.1779` (`0.0`)** | **`40/40`** | `27.3` |
| `abrupt` | `0.01` | `0.2206` | **`0.1549` (`1.0`)** | `0.1675` (`1.3`) | `0/40` | `26.3` |
| `abrupt` | `0.15` | `0.2304` | `0.1912` (`2.4`) | **`0.1894` (`1.3`)** | `20/40` | `26.4` |
| `abrupt` | `0.25` | `0.2475` | `0.2426` (`13.0`) | **`0.2160` (`1.1`)** | **`40/40`** | `27.1` |
| `gradual` | `0.15` | `0.2040` | `0.1909` (`4.3`) | **`0.1808` (`1.1`)** | **`36/40`** | `25.9` |
| `gradual` | `0.25` | `0.2253` | `0.2317` (`13.0`) | **`0.2085` (`1.0`)** | **`40/40`** | `30.9` |

- Complete simultaneous peak bytes at `d = 128` (including `Xc`, `Yc`, `Zc`, `Vt_c`, incumbent `(U₀, M)`, and challenger `(Uc, Mc)`): **`83,968 B`**.
- Honest low-noise tradeoff: on `abrupt s=0.01`, the periodic clock reacts slightly later than instant `r81` (`0.1675` vs `0.1549`).

---

## Q3 — Dimension-Scaled Unbiased `S = d² · T` (Nomination Sample Removed, `100` Fresh Paired Streams)

Threshold calibrated on separate `20` tuning seeds (`83300–83319`) and frozen at `S_thr = 0.150`. Analytical decoy expectation from `322d045`: `E[S_decoy] = 1.10² + 0.35² = 1.3325` (observed tune median `1.165` at `K = 32` vs `0.004` for `noisy_return_0.08`).

| Config | `clean` | **`n08`** | **`n15`** | `blend` | **`decoy_ws`** | **`unrel_ws`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `K=16, thr=0.150` | `1.00` | `1.00` | `0.98` | `0.63` | `0.50` | `0.02` |
| **`K=32, thr=0.150`** | **`1.00`** | **`1.00`** | **`0.98`** | **`0.01`** | **`0.01`** | **`0.00`** |

**Clears BOTH original targets simultaneously with huge margin:** **`1.00`** recall at `σ = 0.08` (target `≥ 0.90`), **`0.98`** recall at `σ = 0.15`, **`0.01`** decoy switches (target `≤ 0.05` — **`5×` below ceiling**), **`0.01`** blend switches, and **`0.00`** unrelated switches.

---

## Q4 — Wall-Clock-Budgeted Live GPU Re-encoding on Full Corpora (`MiniLM-384D → BGE-base-768D`)

Independent calibration pool (`pool = arange(512)` sorted doc IDs, **zero** test-relevance leakage). Timer covers **selection → GPU encode → live index insertion → mixed-shard scoring** after warm-up:

| Dataset (full) | Queries | Budget | `base MRR` | **`unc MRR` (done)** | `rand MRR` (done) | Paired `ΔMRR` 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact** (`5,183` docs) | `300` | `2.0 s` | `0.525` | `0.535` (`192 / 3,887`) | `0.537` (`192`) | `[-0.016, +0.013]` |
| **NFCorpus** (`3,633` docs) | `323` | `3.0 s` | `0.429` | **`0.464` (`320 / 2,725`)** | `0.436` (`320`) | **`[+0.008, +0.048]`** |

**Key result:** Under a strict elapsed wall-clock deadline with zero test-relevance leakage on the full corpus, uncertainty-ordered live re-encoding beats random selection on **NFCorpus** by **`+0.028 MRR`** (**paired 95% CI `[+0.008, +0.048]`**, strictly excludes zero) while completing the exact same `320` documents. On **SciFact**, both complete `192` docs and perform within noise (`[-0.016, +0.013]`).
