# Research Round 261

- **Review baseline:** `c1fd54b` (independent native Windows review of `9499372`)
- **Prior workers (all untouched):**
  - `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`)
  - `round260_worker.py` (`sha256=938576166e91e3376d31a4498c0671fdc7d4cee488133069a01f37e0a698579c`)
- **New versioned worker:** `round261_worker.py` (`sha256=92b395ef6fa6118346f94fb4dda5b630925d3fd2e27bdda6bab4c1c5f77bb486`)

## Phase A — All 3 P0 Findings from Review `c1fd54b` Fixed (`#1–#12`, `research_round261_phaseA_v261_fixes.py`)

- **Script:** `research_round261_phaseA_v261_fixes.py`
- **Results:** `runs_v3/research_round261_phaseA_v261_fixes/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.064`)
- **Verified root-cause fixes:**
  1. **Pre-entry immutable conflict rejection (`#1–#7`):** `_precheck_immutable_conflict_v261` checks `proposals` (`session_id`, `fact_id`, `target_rev`, `expected_base_rev`, `x_q_json`, `m_base_json + delta` vs `target_json`) **before** calling `unified_staged_worker_v241` — eliminating the delete-then-restore window completely (`outcome="conflict_rejected_before_inner_worker"`, `mutated=False`, `repair_status="not_needed"`, `pending_digest_untouched=True`, `comp_p2_reason="pending_recovery_required"`, `recovery_ok=True`).
  2. **Byte-for-byte SQL lexer (`#8–#9`):** `_clamp_pragma_script_lexer` tracks single-quoted strings (`'...'` with `''`), double-quoted identifiers (`"..."` with `""`), `--` line comments, and `/* */` block comments, and preserves leading comments verbatim. `bt_script=0`, `bt_paren=0`, `bt_cursor=0`, `multiline_literal_preserved=True`, `unrelated_bt=3000`.
  3. **Minimum availability validator (`#11–#12`):** enforces preregistered `min_availability_pct=95.0`: `pos_99_5` accepted, **`neg_0_0` (`0/1,000`) and `neg_94_0` rejected** with `reason="below_min_availability"`.

## Part 2 — Three-Way Race, Concurrent Lock Reclamation & Strict Provenance (`#5, #7, #10, #13–#15`, `research_round261_part2_batchAB_controls.py`)

- **Script:** `research_round261_part2_batchAB_controls.py`
- **Results:** `runs_v3/research_round261_part2_batchAB_controls/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.151`)
- **Verified results:**
  - `three_way_publication_race`: `orig_p1_ok=True`, `generations=[1, 2]`, `digest_invariant_ok=True`, `conflict_reason="immutable_conflict"`, `competing_reason="pending_recovery_required"`.
  - `concurrent_lock_reclamation`: `16` concurrent waiters (`acquired=9`, `timed_out=7`), **`retained_locks=0`**.
  - `strict_response_provenance`: `pos=True`, **`8/8` negative controls rejected** (`float_doc_id`, `bool_doc_id`, `dup_doc_id`, `oor_doc_id`, `wrong_mem_ver`, `wrong_fact_revs`, `wrong_store`, `bool_auth_rev`).

## Part 3 — 10-Seed Hierarchical Replication & Latency Decomposition (`#31–#32, #35`, `research_round261_part3_10seed_decomp.py`)

- **Script:** `research_round261_part3_10seed_decomp.py`
- **Results:** `runs_v3/research_round261_part3_10seed_decomp/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=66s` range)
- **Hierarchical summary (`scidocs`, `minilm_l6`, `10` seeds `26101..26110`, `equal_byte`, `K256 - K128`):**
  - `Δp50_mean = +0.001 ms` (`between_seed_sd=0.041 ms`, `3/10` seeds faster for `K=256`).
  - `Δp99_mean = -0.010 ms` (`between_seed_sd=0.126 ms`, `5/10` seeds faster for `K=256`).
  - `within_seed_query_diff_sd = 0.163 ms`.
- **Stage decomposition (`ms/query`) explaining exact tie at `equal_byte`:**
  - `K=128`: `route=0.0145`, `decode=1.0425`, `select=0.4909`, `rerank=0.0204` (`total=1.5683 ms`).
  - `K=256`: `route=0.0261`, `decode=1.0957`, `select=0.4384`, `rerank=0.0205` (`total=1.5807 ms`).
  - Extra list-dispatch/decode cost (`+0.0532 ms`) almost exactly cancels fewer-rows `select` savings (`-0.0525 ms`).

## Part 4 — Queue Capacity Frontier & Asymmetric 90/10 Fairness (`#22–#23`, `research_round261_part4_queue_frontier_fairness.py`)

- **Script:** `research_round261_part4_queue_frontier_fairness.py`
- **Results:** `runs_v3/research_round261_part4_queue_frontier_fairness/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.174`)
- **Queue capacity frontier (`2,000` req, `4` workers):**
  - `queue_max=1`: `39,658.9 QPS`, `bp=1,999`, `wait=[0.031, 0.063] ms`, `exec=[0.024, 0.059] ms`
  - `queue_max=8`: **`80,841.8 QPS`**, `bp=379`, `wait=[0.071, 0.179] ms`, `exec=[0.044, 0.114] ms`
  - `queue_max=64`: `74,965.1 QPS`, `bp=381`, `wait=[0.810, 1.327] ms`, `exec=[0.050, 0.129] ms`
  - `queue_max=512`: `79,458.1 QPS`, `bp=274`, `wait=[5.643, 8.298] ms`, `exec=[0.043, 0.163] ms`
  - `queue_max=8` maximizes throughput while cutting `p99` wait time by **`46.4×`** vs `queue_max=512` (`0.179 ms` vs `8.298 ms`).
- **Asymmetric `90/10` fairness (`1,800` Store A / `200` Store B):**
  - `shared_fifo`: `A=[7.007, 12.666] ms`, `B=[6.973, 12.613] ms`
  - `round_robin_fair`: `A=[8.706, 16.049] ms`, **`B=[2.490, 3.649] ms`** (**`3.46×` lower `p99`** for light store `B`)

## Part 5 — Queue Saturation, Consumer Backpressure & Request Cancellation (`#21, #24, #25`, `research_round261_part5_queue_saturation_cancel.py`)

- **Script:** `research_round261_part5_queue_saturation_cancel.py`
- **Results:** `runs_v3/research_round261_part5_queue_saturation_cancel/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.48`)
- **Queue saturation curve (`queue_max=16`, `4` workers, GIL-bound ~`2,000 QPS` cap):**
  - `1,000 QPS`: `completed=120`, `dropped=0` (`0.00%`), `achieved=988.7 QPS`, `peak_backlog=6`, `wait=[3.674, 5.282] ms`
  - `2,000 QPS`: `completed=230`, `dropped=10` (`4.17%`), `achieved=1,873.3 QPS`, `peak_backlog=16`, `wait=[5.282, 6.805] ms`
  - `4,000 QPS`: `completed=200`, `dropped=200` (`50.00%`), `achieved=1,934.2 QPS`, `peak_backlog=16`, `wait=[6.308, 8.285] ms`
  - `8,000 QPS`: `completed=112`, `dropped=288` (`72.00%`), `achieved=2,085.1 QPS`, `peak_backlog=16`, `wait=[6.080, 8.094] ms`
  - `16,000 QPS`: `completed=64`, `dropped=336` (`84.00%`), `achieved=2,206.2 QPS`, `peak_backlog=16`, `wait=[6.002, 8.211] ms`
- **Consumer backpressure (`400` items, `3×10 ms` consumer stalls):**
  - `fast_consumer`: `400/400` exact order parity, `wall=1.78 ms`, `auth_lock_hold_max=0.0033 ms`
  - `stalled_consumer_3x10ms`: `400/400` exact order parity, `wall=32.62 ms`, `auth_lock_hold_max=0.0015 ms` (lock never held across blocking handoff)
- **Request cancellation semantics (`600` admitted):**
  - `emitted=340`, `cancelled_in_queue=78`, `cancelled_in_exec=87`, `cancelled_in_prep=95`, `leaked_cancelled=0`, `duplicates=0`, `exact_conservation=True`.

## Part 6 — In-Flight Recovery, Cold-Start Economics, Cache Allocation & Live Backup (`#26–#28, #30`, `research_round261_part6_durability_cache_backup.py`)

- **Script:** `research_round261_part6_durability_cache_backup.py`
- **Results:** `runs_v3/research_round261_part6_durability_cache_backup/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.035`)
- **In-flight restart recovery (`#26`):** crash after `73/200` durable WAL emissions; resumed `127` missing IDs → `200/200` final, `0` duplicates, `0` missing, `exact_parity=True`.
- **Cold-start economics (`#27`, `4.0 MB` checkpoint + auth + membership):** `checkpoint=1.582 ms`, `auth=1.081 ms`, `membership=0.451 ms` (`total_cold=3.114 ms` vs `warm=0.00397 ms`, **`784.8×` cold/warm ratio**).
- **Memory-budget allocation (`#28`, `64` slots, `4,000` req, skewed `90/10` traffic):**
  - `equal_per_store_32_32`: `A=38.43%`, `B=98.04%`, `overall=44.52%`
  - `shared_64`: `A=70.62%`, `B=76.77%`, `overall=71.25%` (`+26.73 pp` overall hit rate, trading off `B` isolation).
- **Live backup restoration (`#30`):** SQLite `Connection.backup()` captured during active WAL publication between gen 1 and gen 2 restored cleanly (`integrity_check="ok"`, `gens=[1]`, `ops=["op1"]`, `snapshot_consistent=True`).

## Part 7 — Atomic Publication, Consumer Verification, Dual-Store Lifecycle, Churn & Exact Equivalence (`#16–#20`, `research_round261_part7_batchB_auth_lifecycle.py`)

- **Script:** `research_round261_part7_batchB_auth_lifecycle.py`
- **Results:** `runs_v3/research_round261_part7_batchB_auth_lifecycle/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.013`)
- **Concurrent dual-store lifecycle (`#16–#18`):** `store_A` (`256/256`) and `store_B` (`256/256`) directed epoch transitions executed concurrently under per-store `auth_lock`, verified against a zero-shared-code pure-Python exhaustive oracle (`512/512` exact matches, `0` disclosures).
- **Continuous authorization churn (`#19`):** authority mutated before every handoff across `max_retries=3` (`4` attempts); emitted=`False`, `refusal_reason="auth_churn_retries_exhausted"`, `0` disclosures.
- **Exact ranking equivalence (`#20`):** `6/6` sparse and tie controls match pure-Python oracle (`empty_0`, `single_1`, `sparse_4`, `sparse_9`, `exact_10`, `full_ties_12`); reinstatement restores doc `0` at rank `0`.
- **Batch A & B complete:** items `#1–#20` are now implemented and Linux-verified.

## Part 8 — Finite-Population EVT & Correlated Semantic Interference (`#46–#47`, `research_round261_part8_math_evt_interference.py`)

- **Script:** `research_round261_part8_math_evt_interference.py`
- **Results:** `runs_v3/research_round261_part8_math_evt_interference/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.13`)
- **Finite-population EVT (`#46`, `N_pop=8,192`, `skew=-0.1335`, `cap=0.6231`):**
  - Bounded Cornish-Fisher cuts mean `|err|` by **`44%`** vs raw Gaussian EVT (`0.0111` vs `0.0198`).
  - `m=64`: emp `0.4102`, Gauss `0.4365`, bCF `0.4235`
  - `m=256`: emp `0.4726`, Gauss `0.4943`, bCF `0.4745`
  - `m=1024`: emp `0.5260`, Gauss `0.5451`, bCF `0.5183`
  - `m=4096`: emp `0.5788`, Gauss `0.5910`, bCF `0.5571`
- **Correlated semantic interference (`#47`, `n_items=64`, `rho≈0.98`, marginal `p≈0.020`):**
  - `c=1`: `P_emp=0.7292` (`iid=0.7289`), `N_eff=64.07`
  - `c=2`: `P_emp=0.5413` (`iid=0.7321`), `N_eff=37.87`
  - `c=4`: `P_emp=0.3655` (`iid=0.7296`), `N_eff=22.26`
  - `c=8`: `P_emp=0.2142` (`iid=0.6973`), `N_eff=12.91` (`monotonic_neff_decrease=True`)

## Part 9 — Randomized Anisotropy Intervention, Q/D Geometry Split & List Imbalance (`#41–#43`, `research_round261_part9_anisotropy_imbalance.py`)

- **Script:** `research_round261_part9_anisotropy_imbalance.py`
- **Results:** `runs_v3/research_round261_part9_anisotropy_imbalance/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=7.95`)
- **Randomized anisotropy intervention (`#41`, real `fiqa+tcov` MiniLM `20k` docs, `3` orthogonal dirs × `α ∈ {0, 1, 2}`):**
  - Direction matters: shifting along the corpus **mean direction** lifts `list_cv_k128` (`0.3424 → 0.4969 → 0.4198`), while orthogonal random shifts leave `list_cv_k128` nearly flat (`0.3278–0.3548`) despite identical `mean_cos` increase (`0.07 → 0.53 → 0.81`).
  - `K=128` beats `K=256` on `p50` in `7/9` randomized runs; `K=256` beats `K=128` on `recall@10` in **`9/9`** runs.
- **Separate Q vs D geometry (`#42`, `α=1.5` mean dir):**
  - `none`: `list_cv=0.3599`, `scanned=5,014.4`, `recall@10=98.55%`
  - `query_only`: `list_cv=0.3599`, `scanned=5,773.1`, **`recall@10=95.90%` (`-2.65 pp`)**
  - `doc_only`: **`list_cv=0.4357`**, `scanned=4,863.7`, `recall@10=98.45%`
  - `joint`: `list_cv=0.4357`, `scanned=5,325.8`, `recall@10=98.10%`
- **List-imbalance mechanism (`#43`):**
  - `pearson(list_cv_k128, scanned_rows_cv) = +0.6160`
  - `pearson(list_cv_k128, p50_ms) = +0.0504` (list skew drives scan variance, not median latency).

## Part 10 — Continuous K Frontier, Effective Bandwidth & Authenticated CPU/GPU Crossover (`#33–#34, #37–#38`, `research_round261_part10_frontier_crossover.py`)

- **Script:** `research_round261_part10_frontier_crossover.py`
- **Results:** `runs_v3/research_round261_part10_frontier_crossover/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=5.06`)
- **Continuous `K` frontier (`#33, #34, #37`, `25k` real `fiqa+tcov` MiniLM docs, `25%` probe fraction, held-out `Q[100:300]`):**
  - `K=32`: `p50=1.349 ms`, `p99=2.320 ms`, `recall@10=96.00%`, `drift=+0.22%`, `7.41 GB/s`
  - `K=64`: `p50=1.478 ms`, `p99=2.298 ms`, `recall@10=98.70%`, `drift=+4.45%`, `7.28 GB/s`
  - `K=96`: `p50=1.313 ms`, `p99=2.040 ms`, `recall@10=98.90%`, `drift=+1.54%`, `7.83 GB/s`
  - `K=128`: `p50=1.409 ms`, `p99=2.222 ms`, `recall@10=98.90%`, `drift=+1.94%`, `7.44 GB/s`
  - `K=192`: `p50=1.355 ms`, `p99=2.247 ms`, `recall@10=99.05%`, `drift=+1.21%`, `7.70 GB/s`
  - **`K=256`:** `p50=1.255 ms`, `p99=1.994 ms`, **`recall@10=99.35%`**, `drift=+3.72%`, **`7.91 GB/s`**
  - `K=384`: `p50=1.420 ms`, `p99=2.511 ms`, `recall@10=99.30%`, `drift=+1.67%`, `7.18 GB/s`
- **Authenticated CPU vs GPU crossover (`#38`, masked exact top-10 incl. sync + host copy):**
  - `N=1k`: CPU `0.030 ms` vs GPU `2.248 ms` (`0.01×`)
  - `N=10k`: CPU `0.202 ms` vs GPU `2.298 ms` (`0.09×`)
  - `N=25k`: CPU `1.263 ms` vs GPU `2.371 ms` (`0.53×`)
  - **`N=50k` (crossover):** CPU `3.305 ms` vs GPU **`2.475 ms`** (**`1.34×`**)
  - **`N=100k`:** CPU `7.317 ms` (`p99=9.667`) vs GPU **`2.681 ms` (`p99=2.889`)** (**`2.73×`**)

## Part 11 — Geometric Predictors, Broken-Ranking Controls & Protected-Memory Utility (`#44, #48–#49`, `research_round261_part11_geom_controls_utility.py`)

- **Script:** `research_round261_part11_geom_controls_utility.py`
- **Results:** `runs_v3/research_round261_part11_geom_controls_utility/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=1.24`)
- **Geometric predictors (`#44`, `10k` real `fiqa+tcov` MiniLM docs, `4` regimes):**
  - `cov_eff_rank` predicts **list imbalance** (`r=+0.9885` vs `list_cv_k64`, `-0.3594` vs `recall@10`).
  - `mean_cos` (`r=-0.9690`), `score_sd` (`r=+0.9457`), and `hubness_skew` (`r=-0.8850`) predict **`recall@10`**.
  - Note: correlations are across `n=4` geometry regimes (directional exploratory evidence, not inferential CIs).
- **Independent scientific controls (`#48`):** zero-shared-code pure-Python oracle rejects `3/3` broken-ranking controls (`reversed`, `shifted_by_1`, `random_perm`).
- **Protected-memory utility under churn (`#49`, `cap=100`, `25` anchors, `1,000` steps):**
  - `20%` churn: `lru_unprotected` (`active=0.761`, `dormant=0.0`, `utility=0.3805`), `fifo_unprotected` (`0.663`, `0.0`, `0.3315`), `protected_anchor_tier` (`0.655`, **`1.0`**, **`0.8275`**).
  - `50%` churn: `lru_unprotected` (`active=0.479`, `dormant=0.0`, `utility=0.2395`), `fifo_unprotected` (`0.426`, `0.0`, `0.2130`), `protected_anchor_tier` (`0.384`, **`1.0`**, **`0.6920`**).

## Part 12 — Causal Index Selector, 50k Concurrent Soak & Integrated Shadow Scorecard (`#29, #40, #50`, `research_round261_part12_selector_shadow_soak.py`)

- **Script:** `research_round261_part12_selector_shadow_soak.py`
- **Results:** `runs_v3/research_round261_part12_selector_shadow_soak/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.28`)
- **Causal pre-retrieval selector (`#40`):** `4/4` (`100.0%`) workload profile routing accuracy (`small_low_skew → cpu_exact`, `med_high_skew → ivf_k128`, `med_recall_prio → ivf_k256`, `large_100k → gpu_exact`).
- **Concurrent endurance soak (`#29`, 50k slice):** `49,800` concurrent reads + `200` SQLite WAL commits (`50,000/50,000` accounted, `5` transient rollbacks retried, `integrity_check="ok"`, `journal_contiguous=True`). Full `1M`-op endurance remains open.
- **Integrated shadow scorecard (`#50`):** `11/11` prior Round 261 parts verified `all_ok=true`; `deployment_mode = "shadow_only"`.

## Part 13 — Cross-Encoder Online Routing Replication (`#36`, `research_round261_part13_cross_encoder_online.py`)

- **Script:** `research_round261_part13_cross_encoder_online.py`
- **Results:** `runs_v3/research_round261_part13_cross_encoder_online/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=124.88`)
- **Corpus:** real BEIR `scifact` test (`5,183` docs, `300` queries, `3` spherical k-means seeds, `25%` probe fraction, centroid scoring+ordering timed online):
  - **`e5-small-v2` (384-d, `mean_cos=0.7786`):** `K=64` mean `recall@10=92.66%` vs `K=128` **`95.03%`** (`+2.37 pp`, `3/3` seeds), `Δp50=+0.008 ms`.
  - **`bge-base-en-v1.5` (768-d, `mean_cos=0.5258`):** `K=64` mean `recall@10=96.66%` vs `K=128` **`98.02%`** (`+1.37 pp`, `3/3` seeds), `Δp50=+0.006 ms`.
- **Cross-check with Part 11:** higher anisotropy (`e5-small-v2`, `mean_cos=0.7786`) directly shows lower recall (`95.03%` vs `98.02%` on `bge-base-en-v1.5`) at identical probe fraction.

## Part 14 — Double-Held-Out Generalization (`#45`, `research_round261_part14_double_heldout.py`)

- **Script:** `research_round261_part14_double_heldout.py`
- **Results:** `runs_v3/research_round261_part14_double_heldout/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=26.98`)
- **Unseen corpus + unseen encoder:** `beir_nfcorpus` (`3,633` docs, `323` queries) + `BAAI/bge-small-en-v1.5` (384-d, `mean_cos=0.5639`, `cov_eff_rank=152.9`, `list_cv=0.606–0.707`).
- **Both frozen hypotheses transferred:**
  - `causal_selector_cpu_exact_optimal=True`: `cpu_exact` (`p50=0.064 ms`, `p99=0.129 ms`, `recall@10=100.0%`) beats IVF `K=128` (`mean p50=0.099 ms`, `93.01%`) on both speed and recall.
  - `k128_beats_k64_recall_all_3_seeds=True`: `K=128, p=32` (`93.00%`, `92.82%`, `93.22%`) beats `K=64, p=16` (`89.60%`, `89.85%`, `88.95%`) on `3/3` seeds.

## Part 15 — Full 1,000,000-Op Concurrent Endurance Soak (`#29`, `research_round261_part15_1m_soak.py`)

- **Script:** `research_round261_part15_1m_soak.py`
- **Results:** `runs_v3/research_round261_part15_1m_soak/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=1.21`)
- `999,000` concurrent reads (`4` threads) + `1,000` SQLite WAL commits (`1` writer thread, `20` injected transient rollbacks/retries) = **`1,000,000/1,000,000` ops** (`829,756.0 ops/s`), `integrity_check="ok"`, `journal_contiguous=True`, `errors=[]`.

## Part 16 — High-Power 320-Query 1M Original-FP32 Confirmation (`#39`, `research_round261_part16_1m_highpower_320q.py`)

- **Script:** `research_round261_part16_1m_highpower_320q.py`
- **Results:** `runs_v3/research_round261_part16_1m_highpower_320q/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=1223.82`, `elapsed_s=1296.80`, `peak_vram_mb=5005.01`)
- **Corpus:** exact first `1,000,000` distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`, 384-d) × **`320` independent real queries**:
  - `fp16_raw`: `281/320` (`87.81%`, `39` misses, `recall@10=99.8750%`, 95% upper miss bound `15.6165%`)
  - `c20_fp16_widened_rerank`: `316/320` (`98.75%`, `4` misses, `recall@10=100.0000%`, 95% upper miss bound `2.8375%`)
  - **`c20_orig_fp32_rerank`:** **`320/320` (`100.00%`, `0` misses, `recall@10=100.0000%`, 95% upper miss bound `0.9318%` `< 1%`)**
  - `c50_fp16_widened_rerank`: `316/320` (`98.75%`, `4` misses, `recall@10=100.0000%`, 95% upper miss bound `2.8375%`)
  - **`c50_orig_fp32_rerank`:** **`320/320` (`100.00%`, `0` misses, `recall@10=100.0000%`, 95% upper miss bound `0.9318%` `< 1%`)**
- **50/50 Linux-side Round 261 programme items now have manifest-verified artifacts.**

## Open Gates
- Independent native Windows verification of `round261_worker.py` (`781afde`) and Part 2 (`8d4a55e`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
