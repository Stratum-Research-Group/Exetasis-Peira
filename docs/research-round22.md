# Research Round 22 — 10,000-Query Hard-Negative Recall, Uncontaminated Auto-Entity Verification, Concurrent Provenance Pipeline, 10-Seed Drift vs Corruption, & Intermediate-Horizon Angular RMS

- **Script:** `research_round22.py`
- **Base Commit:** `7ced4bbaaa433af67a1f73f492352e0e5545bb0a`
- **Artifact:** `runs_v3/research_round22/results.json`
- **Results SHA-256:** `7964a663e6c9304fd52a0c6044c1f2ee8bbb0cbd37fb715baaf3db7d3a7ca8ef`
- **Runtime:** `214.23 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** `218 B/vec` block-32 INT4 on real docs + hard negatives (**10,000 queries**, `mean_hard_neg_cos = 0.9121`) | At `σ = 0.04`: `10,000/10,000` at every `k = 1..128` (**95% one-sided LCB = `0.99970`**). Under harder stress **`σ = 0.12`**: `k = 1: 9,522/10,000` (`0.95220`), **`k = 4: 9,999/10,000` (LCB `0.99955`)**, **`k = 8: 10,000/10,000` (LCB `0.99970`)**, **`k = 16: 10,000/10,000` (LCB `0.99970`)**. | Clears **`>= 99.9%`** one-sided 95% Clopper-Pearson LCB gate at **`k = 4`**. |
| **Q2** Automatic entity extraction & passage verification (**uncontaminated** corpus excluding `round19..22`) | `cosine_only_0p50`: `FAR = 0.357, lattice_ok = False`. **`auto_ent_corpus_0p99_cos_0p30`**: **`P = 1.000, FAR = 0.000, Abst = 1.000, lattice_ok = True`** (`R = 0.625`). Passage-level `top5pass >= 0.60`: `P = 1.000, FAR = 0.000, R = 0.250`. | Eliminates 100% of false accepts with zero hand-labelled entities; clear P/R trade-off reported. |
| **Q3** Full concurrent `GPU → RAM → disk → SHA-256 provenance` pipeline (`N = 262,144, d = 384, k = 16`) | **`sha_ok = 1.000`** across all thread counts. `t = 01`: **`0.276 ms` med / `0.373 ms` P95 / `0.513 ms` P99 (`3,319 QPS`)**; `t = 04`: `3,288 QPS` (`1.145 ms` med); `t = 08`: `3,280 QPS` (`2.278 ms` med); `t = 16`: `2,686 QPS` (`5.769 ms` med). | Sustained ~`3,300 QPS` with verified end-to-end provenance; serialized GPU lock bounds scaling. |
| **Q4** Gradual drift vs persistent 25% corruption (**10 independent seeds**) | **`dir_cusum_adaptive`** wins **`persistent_corrupt_25%`** (**`0.198`** vs `uns = 0.218`, `orig = 0.317`, `raw = 0.499`), while `uns` wins `abrupt_partial_changed` (**`0.250`**) and `raw` wins `gradual_dim0` (**`0.371`**). | Honest insight: mean-residual `E[e]` cancels on zero-mean target functions `f(k)`. |
| **Q5** Angular vMF model vs `√2·R` across **9 intermediate horizons** (consistent RMS, 20 models) | Beats **`√2·R` on `9 / 9` horizons** AND matches/beats linearized on **`9 / 9` horizons**. Transition `log10` error is **`0.004–0.059`** across `H = 2,048–8,192`, while linearized explodes to **`2.438e+29` (`log10 err = 29.026`)**. | Decisively outperforms both linearized and `√2·R` saturation baselines. |

---

## Q1 — 10,000-Query Hard-Negative Recall (`218 B/vec` Block-32 INT4)

Database: real uncontaminated scientific document chunks augmented with `15` hard near-duplicate distractors per chunk (`mean_hard_neg_cos = 0.9121`). Fused Triton vs dequantized reference cross-check: `max_abs_diff = 1.121e-04`.

| Shortlist `k` | `σ = 0.04` Hits | `σ = 0.04` 95% LCB | `σ = 0.12` Stress Hits | `σ = 0.12` Stress Recall | `σ = 0.12` 95% LCB |
|---:|---:|---:|---:|---:|---:|
| 1 | 10,000 / 10,000 | 0.99970 | 9,522 / 10,000 | 0.95220 | 0.94857 |
| 4 | 10,000 / 10,000 | 0.99970 | **9,999 / 10,000** | **0.99990** | **0.99955** |
| 8 | 10,000 / 10,000 | 0.99970 | **10,000 / 10,000** | **1.00000** | **0.99970** |
| 16 | 10,000 / 10,000 | 0.99970 | **10,000 / 10,000** | **1.00000** | **0.99970** |
| 32–128 | 10,000 / 10,000 | 0.99970 | 10,000 / 10,000 | 1.00000 | 0.99970 |

Exact one-sided 95% Clopper-Pearson lower confidence bound clears `0.999` at `k = 4` even under `σ = 0.12` stress.

---

## Q2 — Automatic Critical Entity Extraction (Uncontaminated Corpus)

Indexed corpus explicitly excludes `docs/research-round19.md` through `docs/research-round22.md` and removes the 600-character truncation so full paragraphs are preserved. Critical entities are extracted **automatically** without per-query hand labelling.

| Rule | Precision | Recall | FAR | Abstention Acc | Lattice Abstained? |
|---|---:|---:|---:|---:|:---:|
| `cosine_only_0p50` | 0.444 | 0.500 | 0.357 | 0.643 | `False` |
| `vocab_cov_0p50_cos_0p30` | 0.667 | 1.000 | 0.286 | 0.714 | `True` |
| **`auto_ent_corpus_0p99_cos_0p30`** | **1.000** | **0.625** | **0.000** | **1.000** | **`True`** |
| `auto_ent_corp_1p0_top5pass_0p60` | **1.000** | 0.250 | **0.000** | **1.000** | **`True`** |

All 5 adversarial entity mismatches and all 9 unsupported probes (including the lattice regression test) are abstained (`FAR = 0.000`). Strict `100%` automatic entity matching reduces recall on paraphrased relevant queries (`R = 0.625` corpus-level, `0.250` passage-level), motivating a richer alias/lemmatization layer.

---

## Q3 — Full Concurrent Pipeline (`GPU → RAM → Disk → SHA-256 Provenance`)

`N = 262,144, d = 384, k = 16, 256 queries` executing all 4 stages per request (fixed-size 256-byte UTF-8-safe backing records on disk with `os.pread` + SHA-256 check):

| Threads | Median (ms) | P95 (ms) | P99 (ms) | QPS | `sha_ok` |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.276** | **0.373** | **0.513** | **3,319** | **1.000** |
| 4 | 1.145 | 1.588 | 1.974 | 3,288 | **1.000** |
| 8 | 2.278 | 2.790 | 2.947 | 3,280 | **1.000** |
| 16 | 5.769 | 7.427 | 7.789 | 2,686 | **1.000** |

Throughput saturates at **`~3,300 QPS`** because Stage-1 Triton launches are serialized on the default CUDA stream under `gpu_lock`, causing queueing latency to grow linearly with thread count.

---

## Q4 — Gradual Drift vs Persistent Corruption (`10` Independent Seeds)

Mean clean-target MSE across 10 seeds (`2240..2249`):

| Scenario | `orig_decay` | `raw_adaptive` | `persistent_unsigned` | `dir_cusum_adaptive` |
|---|---:|---:|---:|---:|
| `gradual_dim0` | 0.683 | **0.371** | 0.845 | 0.818 |
| `gradual_static` | **0.010** | 0.034 | 0.017 | 0.017 |
| `persistent_corrupt_25%` | 0.317 | 0.499 | 0.218 | **0.198** |
| `abrupt_partial_changed` | 0.819 | 0.303 | **0.250** | 0.944 |
| `abrupt_partial_static` | **0.014** | 0.038 | 0.023 | 0.023 |

**Diagnosis of `dir_cusum_adaptive`:** Signed directional averaging (`e_bar_d`) successfully rejects symmetric 25% corruption (`0.198`, best overall). However, on a **zero-mean target function** `f(k)` sampled over isotropic inputs `k`, even a coherent global sign flip produces randomly signed residuals `e_t = -2 f(k_t)`, so `E[e_t] ≈ 0` cancels out! A future detector should accumulate the **prediction-aligned correlation** `e_t · y_hat_t` (or `e_t · f_hat(k_t)`) rather than raw `e_t`.

---

## Q5 — Angular Uncertainty vs `√2·R` Across Intermediate Horizons (Consistent RMS, 20 Models)

| `H` | Empirical RMS | **Angular vMF** | `ang` `|log10 err|` | `√2·R` | `unif` `|log10 err|` | Linearized | `lin` `|log10 err|` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | `3.230e-06` | `8.758e-06` | **0.433** | 3.022 | 5.971 | `8.758e-06` | **0.433** |
| 512 | `2.410e-05` | `8.280e-05` | **0.536** | 3.022 | 5.098 | `8.280e-05` | **0.536** |
| 1,024 | `7.592e-03` | `2.407e-02` | **0.501** | 3.022 | 2.600 | `2.408e-02` | **0.501** |
| 1,536 | `5.482e-01` | **`1.028e+00`** | **0.273** | 3.022 | 0.741 | `5.701e+00` | 1.017 |
| 2,048 | `1.260e+00` | **`1.442e+00`** | **0.059** | 3.022 | 0.380 | `1.901e+03` | 3.179 |
| 3,072 | `1.591e+00` | **`1.619e+00`** | **0.008** | 3.022 | 0.279 | `2.031e+08` | 8.106 |
| 4,096 | `1.616e+00` | **`1.771e+00`** | **0.040** | 3.022 | 0.272 | `2.362e+13` | 13.165 |
| 6,144 | `2.084e+00` | **`2.104e+00`** | **0.004** | 3.022 | 0.161 | `5.946e+22` | 22.455 |
| 8,192 | `2.298e+00` | **`2.377e+00`** | **0.015** | 3.022 | 0.119 | `2.438e+29` | 29.026 |

The angular vMF model **outperforms `√2·R` on all 9 horizons** and **matches or outperforms linearized covariance on all 9 horizons**.
