# Research Round 182 — Hard Byte Ceilings, 64k Concurrent Oracle, Global Top-10 Baseline, Exact-Cosine Interference, and Causal Routing

**Review baseline:** `7a106e74bdffd9eac2250e407bd59656cd0c5993`  
**Parent repo commit:** `4b2290c68214b2e9f80036e11346537667e359c9`  
**Worker:** `round182_worker.py` (`AuthBoundCompactCacheV182`, `evaluate_migration_metrics_v182`)

## Phase 1 — Critical Integrity (`#1`–`#5`, `research_round182_phase1.py`)
- **`#1` Hard cache memory admission (`max_bytes=1`):** `primary_bytes=0`, `slice_bytes=0`, `total_bytes=0` (previously retained `384 B` slice + `256 B` primary). `served_comb_size=10`, `ok=True`.
- **`#2` Cross-store LRU isolation:** rejected read claiming `mv=1` with `wrong-store` did **not** promote `mv=1`; inserting `mv=3` evicted `mv=1` and retained **`[2, 3]`** on both secondary caches. `ok=True`.
- **`#3`–`#4` Complete validator + independent store oracle:** rejected cross-store substitution (`store_errors=1`), missing fields (`missing_field_errors=1`), wrong refusal reason (`wrong_refusal_reason_errors=1`), non-empty refused output (`nonempty_refusal_errors=1`), and wrong combined order (`order_errors=1`). `ok=True`.
- **`#5` Concurrent 64,000 scheduled reads:** `8` reader threads × `8,000` reads across two independent stores (`store-A`/`S-A`, `store-B`/`S-B`) with simultaneous revocation, membership migration (`mv=1->2`), and generation bump (`gen=1->2`): **`attempts=64000`, `n_ok=64000`, `n_refused=0`, `disclosures=0`, `oracle_errors=0`**, `elapsed_s=68.463s`, `ok=True`.

## Phase 2 — Mathematical Retrieval Research (`#6`–`#10`, `research_round182_phase2.py`)
- **`#6` Live score-merged retrieval:** `AuthBoundCompactCacheV182(..., score_merged=True)` served the identical authorized set with monotone non-increasing scores and matching `(gen, auth_rev, mv)`. `ok=True`.
- **`#7` Unconstrained global top-10 vs reserved `7+3`:**
  - **NFCorpus:** `global_top10 nDCG@10=0.3186`, `dor=0.5158`, `lost=128`, `ub95=0.0715`. Paired `7+3 - global_top10 = -0.002091` (95% CI **`[-0.003315, -0.000914]`** — global top-10 **significantly beats** fixed `7+3`).
  - **SciFact:** `global_top10 nDCG@10=0.6561`, `dor=0.7856`, `lost=23`, `ub95=0.0556`. Paired `7+3 - global_top10 = -0.001239` (95% CI `[-0.003839, +0.001333]` — statistically tied).
- **`#9`–`#10` Protected active-memory allocation `p=3` (active-first prefix):**
  - NFCorpus: `active_hits=1936`, `lost=127`, `ub95=0.07098`, `dormant_hits=1502`, `nDCG@10=0.3072`.
  - SciFact: `active_hits=558`, `lost=23`, `ub95=0.05562`, `dormant_hits=359`, `nDCG@10=0.5530`.

## Phase 3 — Geometric Interference (`#11`–`#13`, `research_round182_phase3.py`)
- **`#11`–`#12` Exact cosine-controlled distractors** (`y = rho*x + sqrt(1-rho^2)*u`, `x^T u = 0`): **`max_cos_err = 6.66e-16`** (`< 1e-5`). At `rho=0.50`, `N_critical=None` for all `k_D in {2..5}`; for `rho in {0.70, 0.85, 0.90, 0.95}`, `N_critical=100,000` under the calibrated `N(0.72, 0.14^2)` target score model.
- **`#13` Semantic vs identity displacement (SciFact):**

| `p_protected_active` | Identity Displacement | Mean Max Semantic Cosine |
| ---: | ---: | ---: |
| 0 | 0.3390 | 0.5853 |
| 1 | 0.3390 | 0.5853 |
| 2 | 0.3390 | 0.5853 |
| 3 | 0.3390 | 0.5853 |
| 5 | 0.3308 | 0.5850 |
| 7 | 0.2646 | 0.5827 |
| 10 | 0.0000 | 1.0000 |

## Phase 4 — Computational Economics (`#14`–`#15`, `research_round182_phase4.py`)
- `7,680/7,680` verified ordered method outputs (`0` mismatches), `32 MiB` bounded LRU cache, `oracle_total_ms=2061.21`:
  - **`#14` Crossover:** `first_persist_win_L = 2` at `10%` eligibility (`1.138x` -> `2.654x` at `L=20`); `first_persist_win_L = 3` at `25%` eligibility (`1.033x` -> `1.611x` at `L=20`).
  - **`#15` Cumulative Regret `R_T` (strictly causal router, zero future knowledge):**
    - `always_rebuilt_fp32`: `3222.30 ms`
    - `always_avx512`: `1254.74 ms`
    - `always_persistent_fp32`: `926.86 ms`
    - **`causal_router`**: **`129.81 ms`** (`89.7%` lower regret than `always_avx512`, `86.0%` lower than `always_persistent_fp32`)

## Follow-Up — Score-Merged Protected Active Allocation & Live Revocation (`research_round182_followup.py`)
- **Live `score_merged=True` revocation & migration safety:** `winner_removed_ok=True`, `stale_mv_refused_ok=True`, `ok=True`.
- **Score-merged protected active-memory allocation** `sort_by_score(A_prot(p) U Top_{10-p}[(A U D) \ A_prot(p)])`:
  - **NFCorpus (`global_top10 = 0.3186`):** `p=3` jumps `0.3072 -> 0.3185`; `p=5` matches global (`0.3187`, CI `[-0.000381, +0.000467]`); **`p=7`** achieves `ub95=4.97%` (`< 5%`) with `dor=48.97%` and `nDCG@10=0.3162`.
  - **SciFact (`global_top10 = 0.6561`):** `p=3` jumps `0.5530 -> 0.6561` (`+0.1031` nDCG@10); `p=5` hits `0.6564` (CI `[-0.000521, +0.000999]`); **`p=7`** achieves `ub95=3.95%` (`< 5%`) with `dor=76.81%` and `nDCG@10=0.6563`.

## Caveat Closures (`research_round182_caveats.py`)
- **`#8` Multi-seed 2×2 interaction replication (5 fresh SciFact partition seeds, frozen NFCorpus thresholds):**
  - `B - A` (active-first): **`+0.007121`** (`5/5` seeds positive) — confirms the presentation-order effect is fully reproducible.
  - `D - C` (score-merged): **`-0.000357`** (`3/5` seeds negative) — adaptive advantage disappears once score-merged.
  - `D - E` (vs matched random allocation): `+0.004775`.
- **`#12` Materialized real-vector exact-cosine distractors on GPU (`n_q=120` real SciFact queries, `N in {10k, 50k, 100k}`):**
  - **`max_cos_err_fp32 = 2.98e-07`** (`< 1e-5`).
  - Empirical `H_D(k_D=3)` from real `q @ Y.T` scoring:
    - `rho=0.50`: `10k: 0.9417`, `50k: 0.9333`, `100k: 0.9167`
    - `rho=0.70`: `10k: 0.8417`, `50k: 0.7583`, `100k: 0.7417`
    - `rho=0.85`: `10k: 0.6583`, `50k: 0.5583`, `100k: 0.5000`
    - `rho=0.90`: `10k: 0.4417`, `50k: 0.3167`, `100k: 0.2917` (crosses `0.40` between `10k` and `50k`)
    - `rho=0.95`: `10k: 0.1667`, `50k: 0.0833`, `100k: 0.0667`

## Extended Offline Research (`research_round182_offline.py`)
- **Full real BEIR FiQA (`57,638` docs, `n_q=1,000`, `act_el=819`, `dor_el=574`):**
  - `global_top10`: `nDCG@10=0.3655`, `dor=0.5122`
  - `p=5`: **`nDCG@10=0.3656`** (matches global), `ub95=0.0897`, `dor=0.5070`
  - `p=7`: `nDCG@10=0.3651`, `ub95=0.0670`, `dor=0.4948`
  - **`p=8`**: `nDCG@10=0.3605`, **`ub95=0.0411` (`< 5%`)**, `dor=0.4373`
  - `p=10`: `nDCG@10=0.2669`, `ub95=0.0060`, `dor=0.0000`
- **Chunked GPU exact-cosine distractor scaling to `500,000` vectors (`n_q=100` real SciFact queries):**
  - `rho=0.85`: `H_D(k_D=3)` = `100k: 0.53`, `250k: 0.48`, `500k: 0.46`
  - `rho=0.90`: `H_D(k_D=3)` = `100k: 0.33`, `250k: 0.27`, `500k: 0.26`
- **Margin-adaptive score-merged `p*(q)` vs fixed `p=5` / `p=7`:**
  - **NFCorpus:** `fixed_p7` (`ub95=0.0497`, `dor=0.4897`, `nDCG=0.3162`) dominates `adaptive_p` (`mean_p=6.774`, `ub95=0.0518`, `dor=0.4835`, `nDCG=0.3167`).
  - **SciFact:** `fixed_p7` (`ub95=0.0395`, `dor=0.7681`, `nDCG=0.6563`) dominates `adaptive_p` (`mean_p=6.494`, `ub95=0.0395`, `dor=0.7593`, `nDCG=0.6552`).

## Extended Offline Research Part 2 (`research_round182_offline_part2.py`)
- **10-seed stability audit of score-merged protected active-memory allocation (`p in {5, 7, 8}`):**
  - **NFCorpus:** `p=5` `pass<5%=0/10` (`ub95=0.0687`), `p=7` `pass<5%=7/10` (`ub95=0.0492`), **`p=8` `pass<5%=10/10`** (`ub95=0.0332 [0.0296, 0.0389]`, `dor=0.4465`, `nDCG=0.3112`).
  - **SciFact:** `p=5` `pass<5%=3/10` (`ub95=0.0538`), `p=7` `pass<5%=9/10` (`ub95=0.0417`), **`p=8` `pass<5%=10/10`** (`ub95=0.0331 [0.0208, 0.0422]`, `dor=0.7130`, `nDCG=0.6504`).
  - Score-merged **`p=8`** satisfies `ub95 < 5%` on **`20/20`** partition seeds across NFCorpus & SciFact (and `4.11%` on full FiQA-57k).
- **Chunked GPU exact-cosine distractor scaling to `1,000,000` vectors (`n_q=100` real SciFact queries):**
  - `rho=0.850`: `H_D(k_D=3)` = `500k: 0.46`, **`1M: 0.40`** (crosses/hits the `0.40` boundary at `N=1,000,000`).
  - `rho=0.875`: `H_D(k_D=3)` = `500k: 0.36`, `1M: 0.33`.
  - `rho=0.900`: `H_D(k_D=3)` = `500k: 0.26`, `1M: 0.23`.

## Extended Offline Research Part 3 (`research_round182_offline_part3.py`)
- **Active/dormant archiving-ratio sweep (`frac_active in {0.50, 0.65, 0.80, 0.90}`, 5 seeds each on NFCorpus & SciFact):**
  - Score-merged **`p=8`** passes `active_hit_loss_ub95 < 5%` on **`40/40` seeds** across **every** tested archiving ratio (including `frac_active=0.50`: NFCorpus `ub95=0.0408`, `dor=0.473`; SciFact `ub95=0.0351`, `dor=0.718`).
  - Score-merged **`p=7`** drops to `0/5` (NFCorpus) and `1/5` (SciFact) at `frac_active=0.50`.
  - Score-merged **`p=9`** passes the tighter `< 3%` bound on `20/20` (NFCorpus) and `18/20` (SciFact) seeds.

## Extended Offline Research Part 4 (`research_round182_offline_part4.py`)
- **Full real BEIR FiQA (`57,638` docs, `1,000` queries) archiving-ratio sweep (`5` seeds each):**
  - `frac=0.50`: `p=8` `ub95=0.0625` (`<5%: 0/5`), `dor=0.428`, `MRR=0.422` | `p=9` `ub95=0.0346` (`<3%: 1/5`), `dor=0.337`, `MRR=0.412`
  - `frac=0.65`: `p=8` `ub95=0.0531` (`<5%: 1/5`), `dor=0.416`, `MRR=0.425` | `p=9` `ub95=0.0320` (`<3%: 2/5`), `dor=0.334`, `MRR=0.421`
  - `frac=0.80`: `p=8` `ub95=0.0462` (`<5%: 4/5`), `dor=0.442`, `MRR=0.427` | `p=9` `ub95=0.0282` (`<3%: 3/5`), `dor=0.354`, `MRR=0.424`
  - `frac=0.90`: `p=8` `ub95=0.0302` (`<5%: 5/5`), `dor=0.432`, `MRR=0.427` | `p=9` `ub95=0.0218` (`<3%: 5/5`), `dor=0.385`, `MRR=0.427`
- **Important correction to Part 3:** While `p=8` passed `<5%` on `40/40` seeds on small corpora (`NFCorpus` 3.6k, `SciFact` 5.1k), on `FiQA-57k` heavier archiving pushes `p=8` above `5%` (`0/5` at `frac=0.50`, `1/5` at `frac=0.65`). Large-corpus deployments need `p=9` (or `frac_active >= 0.80`) to hold the `<5%` bound reliably.

## Artifact Checksums
- `runs_v3/research_round182_phase1/results.json`: `a42d955586ac87e84b673a779bbabf73d232a117aa592915bf19e946ba4e072c`
- `runs_v3/research_round182_phase2/results.json`: `aa1ee45f6218e9781ed201e01f0759b23d1451f49e4279b106c088e43bed4237`
- `runs_v3/research_round182_phase3/results.json`: `85800927c0411745f447bbb2719407e1bcd5141342e1f0851153b6acd530e06f`
- `runs_v3/research_round182_phase4/results.json`: `ce0b11cf0c2d11140d984220779bedacbb38b1741991a5ddd1903ffddd31f457`
- `runs_v3/research_round182_followup/results.json`: `cf51d4052fcbdad3136c30d90c6edaf465b389d571c51ce3bb7b8b4dfaacaf1c`
- `runs_v3/research_round182_caveats/results.json`: `6b534cd35268e59d463b8004aab60b42fdb08373cfa203a4988d689b37332d7d`
- `runs_v3/research_round182_offline/results.json`: `ce7b0cd01dc1357b79f0c210704e4edf1ebc733967bd3355412f8ad993c7b774`
- `runs_v3/research_round182_offline_part2/results.json`: `3f54d7947f0bcb416fbc35b70c807118c2406da702406fb037a9731515703548`
- `runs_v3/research_round182_offline_part3/results.json`: `d86f2fd5f6be7bbbc0c6609d8bf2c3c297cdf7a0b5708c671f8c9cf642b47b8e`
- `runs_v3/research_round182_offline_part4/results.json`: `f44109ed1f2f97788e9feb43d8cd92cb12f84ab34a0c9a4961de1d29eeb0e54a`

## Status
All 15 Round 182 investigations (`#1`–`#15`) executed and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 182.
