# Research Round 84 — Response to Review Commit `5ae1ba2`

- **Protocol:** `research_round84_review_5ae1ba2`
- **Base commit:** `717bab8567fe10d7604f9509f8ffd836a941b91f`
- **Script:** [research_round84.py](../research_round84.py) (`sha256: 4bb2808cd4e34ed730d94f986c1f6875479c5c40c7a8eb4bb046a16394c964e4`)
- **Artifact:** [runs_v3/research_round84/results.json](../runs_v3/research_round84/results.json) (`sha256: 30468640d14e649692fbde536778950d60cb97e85872d9dd188358eaf424adf6`, verified via `MANIFEST.sha256`)
- **Runtime:** `160.13 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — Causal Autonomous Provisional-Memory Blending (`20` Paired Seeds, Identical Audits & Writes)

Identical version checks, audit decisions, and permanent updates across all five read weights. `causal_auto` estimates the quadratic loss ratio `−(m − y)ᵀv / ‖v‖²` **exclusively from resolved independent audits** (zero truth leakage).

| Regime | `w=0.00` | `w=0.25` | `w=0.50` | `w=1.00` | **`causal_auto` (`mean_w`)** | Paired 95% CI (`auto − w0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shift=0.08, bias=0.20` | `0.2853` | `0.2408` | `0.2402` | `0.3707` | **`0.2647`** (`0.10`) | **`[-0.0281, -0.0129]`** |
| `shift=0.00, bias=0.20` | `0.0027` | `0.0163` | `0.0574` | `0.2223` | **`0.0078`** (`0.12`) | `[+0.0033, +0.0074]` |
| `shift=0.08, bias=0.35` | `0.2393` | `0.2277` | `0.2953` | `0.6679` | **`0.2302`** (`0.08`) | **`[-0.0142, -0.0046]`** |

**Key result:** `causal_auto` strictly beats permanent-only reads (`w = 0.00`) in **both** changing regimes (including `bias = 0.35`, where fixed `w = 0.50` regresses badly to `0.2953`), while cutting stationary regression **`7.4×`** below `w = 0.50` (`0.0078` vs `0.0574`).

---

## Q2 — Generalized All-Direction Recall Discrimination (`100` Fresh Paired Streams/Regime)

Applies `|∑ z_i e_i| < 0.5 · s · ∑ z_i²` with minimum excitation `∑ z_i² ≥ 0.05` on `K = 32` unfiltered post-nomination observations (`S_thr = 0.15`):

| Method | `clean` | `n08` | `n15` | `dec1.1` | `dec0.5` | `dec0.3` | `dec_random_dir` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r83_S_only` | `1.00` | `1.00` | `0.99` | `0.06` | `0.42` | `0.90` | `0.20` |
| `weakest_dir` | `1.00` | `1.00` | `0.99` | `0.00` | `0.00` | `0.00` | `0.01` |
| **`all_dir`** | **`1.00`** | **`1.00`** | **`0.99`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** |

**Result:** **`all_dir` achieves `0/400` wrong switches across every tested decoy strength and randomized dropped direction**, while retaining `100%` clean / `σ = 0.08` recall and `99%` recall at `σ = 0.15`. (Zero observed errors on these decoy families does not guarantee zero errors on unseen decoy geometries.)

---

## Q3 — Buffer-Released Peak Memory & Early-Nominated Challenger (`d = 128`, `20` Seeds/Regime)

Initial `X_buf`, `Y_buf`, `Z_buf`, `Vt_y` are explicitly released immediately after fitting. Dense FP32 RLS matrices `(F, P)` alone occupy `131,072 B` at `d = 128`.

| Scenario | `periodic_64` full L2 (repl) | `early_nom` full L2 (repl) | `per` peak (B) | `early` peak (B) | `early` `p99 / max` (µs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stationary s=0.15` | `0.1414` (`0.0`) | `0.1414` (`0.0`) | `83,968` | **`67,584`** | `22 / 3,011` |
| `abrupt s=0.01` | **`0.1673`** (`1.1`) | `0.1728` (`0.9`) | `83,968` | **`82,330`** | `27 / 3,298` |
| `abrupt s=0.15` | **`0.1903`** (`1.2`) | `0.2287` (`0.1`) | `83,968` | **`69,222`** | `17 / 2,960` |
| `gradual s=0.15` | **`0.1821`** (`1.0`) | `0.2058` (`0.0`) | `83,968` | **`67,584`** | `20 / 3,290` |

**Findings:**
- Releasing the initial buffers lowers peak simultaneous live arrays from `135,168 B` (R83) to **`83,968 B`** (`periodic_64`, **`1.56×` below dense RLS**) and `67,584–82,330 B` (`early_nom`).
- As flagged in `5ae1ba2`, periodic SVD fit steps sit above `p99` (`17–27 µs`) with **`max ≈ 3.0–3.3 ms`**.
- **Honest negative result:** `early_nom` (`e_inc > 1.8 · err_ema`) rarely triggered at `σ = 0.15` (`0.0–0.1` replacements), losing to `periodic_64` on all 3 shift regimes. Retain `periodic_64`.

---

## Q4 — Strict GPU Deadline Enforcement Through Scoring (`FULL` Corpora, `MiniLM-384D → BGE-base-768D`)

Reserved `0.20 s` scoring margin; saved on-time checkpoints after every `64`-doc batch; **late batches (`overruns = 1`) discarded from the primary metric**.

| Dataset (full) | Deadline | **`unc` MRR (done, elapsed, ov)** | `rand_3seed` MRR (done, elapsed) | Paired 95% CI (`unc − rand`) |
| :--- | ---: | ---: | ---: | ---: |
| **SciFact** (`5,183` docs) | `2.0 s` | `0.540` (`128`, `1,630 ms`, `ov=1`) | `0.542` (`128`, `1,579 ms`) | `[-0.014, +0.011]` |
| **NFCorpus** (`3,633` docs) | `3.0 s` | **`0.452`** (`192`, `2,297 ms`, `ov=1`) | `0.437` (`192`, `2,289 ms`) | **`[+0.000088, +0.031342]`** |

Both runs stayed strictly inside their deadlines after discarding the single overrun batch. On **NFCorpus**, uncertainty ordering remains strictly above random at equal `192`-doc on-time throughput (**`+0.015 MRR`**, paired 95% CI `[+0.000088, +0.031342]`). On **SciFact**, keep random ordering as the low-cost control.
