# Research Round 250

- **Review baseline:** `a215434` (independent Windows review of Round 249)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 36-Control Strict Validation Suite (`#1–#6`, `research_round250_phaseA_36controls.py`)

- **Script:** `research_round250_phaseA_36controls.py`
- **Results:** `runs_v3/research_round250_phaseA_36controls/results.json` (`sha256=a5bce7e89d60aeb11e8b831c4d00aece42732b29be20e91ffb990b724d185a43`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`36/36` negative controls rejected** (`12/12` metadata + `24/24` storage); positive controls accepted.
- **5 newly closed review `a215434` deficiencies:**
  1. `neg_committed_vec_zeros` — stored `committed_value` extracted, finiteness-checked, re-hashed against `value_sha256`, and matched against original request vector.
  2. `neg_vec_shape_99` — strict `shape` validation (`list` of positive ints matching both `committed_value` and original request tensor shape).
  3. `neg_vec_dtype_float32` — strict `dtype == "float64"` check.
  4. `neg_prev_rev_17` — independent per-fact revision continuity replay (`prev_rev == fact_rev_state[fid]`, `next_rev == prev_rev + 1`) from initial revision `0`.
  5. `neg_res_alloc_j_99` — strict SQLite `typeof(alloc_j) == 'integer'`, contiguity `1..N`, and analytical α-spending formula check `alpha / (alloc_j * (alloc_j + 1))`.
- **Upgraded independent provenance:**
  - `exp_op_sha` derived strictly **before** initial write via canonical `_derive_op_sha(...)` over request inputs.
  - `exp_ckpt_shas` hashed directly from physical `ck_p` on disk after each generation (not trusting returned `ckpt_sha256`).

## Part 2 — Million-Document Mixed-Precision (`FP16 + Tie-Safe FP32 Rerank`) (`#15`, `research_round250_part2_fp16_rerank.py`)

- **Script:** `research_round250_part2_fp16_rerank.py`
- **Results:** `runs_v3/research_round250_part2_fp16_rerank/results.json` (`sha256=c43b50fd291c5bf8e1502f814533360c6ef069cf8c5f076c2655879ec4bcbfd4`, `MANIFEST.sha256: OK`, `all_ok=true`, `total_disclosures=0`)
- **Setup:** `128` real `scifact` test queries (`all-MiniLM-L6-v2`); live authorization churn (`20%` initially revoked, `500` docs toggled per request with H2D transfer timed explicitly).
- **Result:** Adding tie-safe CPU FP32 reranking over just the top **`C = 20`** FP16 candidates eliminates **100%** of the `16/128` FP16 ordered mismatches observed in Round 249 Part 7 while keeping FP16 VRAM and latency:
  - **`100,000` real docs (`real_100k_fiqa_tcov_minilm.npz`):** `p50=0.300 ms`, `p99=0.581 ms`, `peak_vram=106.48 MB`, **`100.0%` set, `100.0%` exact ordered (`0/128` mismatches, `0` disclosures)**.
  - **`1,000,000` docs (sign-flipped augmentation of real 100k):** `p50=2.218 ms`, `p99=2.638 ms`, **`peak_vram=769.19 MB`** (vs `1,505.43 MB` FP32), **`100.0%` set, `100.0%` exact ordered (`0/128` mismatches, `0` disclosures)**.

## Part 3 — Disjoint `k_σ = 1.75` Confirmation on `scidocs` & `fiqa` (`#10`, `research_round250_part3_k175_fiqa_scidocs.py`)

- **Script:** `research_round250_part3_k175_fiqa_scidocs.py`
- **Results:** `runs_v3/research_round250_part3_k175_fiqa_scidocs/results.json` (`sha256=857d44a4a22a8339ba954e21af24602aa3057a0e2a847999c2ba15431e94808b`, `MANIFEST.sha256: OK`, `all_ok=false` — honest negative preserved)
- Preregistered `Δ_NI = -0.005` vs `fixed_p40` (`p_min=8, p_max=80, C=50`): **`7/8` NI passes**:
  - **`scidocs` (`k=128`, `1,000` q): `4/4` passes** (`3/4` save bytes!):
    - `minilm_l6`: `0.726 MB` (**`-62.3%`**), `99.55%`, `Δ=-0.00096, CI95=[-0.002693, +0.000635]`, `ni=True`.
    - `bge_small`: `1.489 MB` (**`-23.6%`**), `99.99%`, `Δ=+0.00018, CI95=[-0.000369, +0.000783]`, `ni=True`.
    - `e5_small`: `2.665 MB` (`+38.4%`), `100.02%`, `Δ=+0.00124, CI95=[-0.000158, +0.002980]`, `ni=True`.
    - `bge_base` (768-d): `2.609 MB` (**`-31.5%`**), `99.79%`, `Δ=+0.00005, CI95=[-0.000809, +0.001046]`, `ni=True`.
  - **`fiqa` (`k=256`, `324` held-out q): `3/4` passes**:
    - **`minilm_l6`: `ni=False`** (`1.180 MB`, `-51.0%`, `95.01%` vs `98.40%`, `Δ=-0.01235, CI95=[-0.025662, -0.001006]`) — confirms `k_σ=1.75` is **not** a universal minimum at `k=256` on isotropic MiniLM.
    - `bge_small`: `3.979 MB` (`+64.3%`), `99.56%`, `Δ=+0.00134`, `ni=True`.
    - `e5_small`: `4.185 MB` (`+78.3%`), `99.12%`, `Δ=+0.00856`, `ni=True`.
    - `bge_base` (768-d): `7.259 MB` (`+50.6%`), `99.69%`, `Δ=+0.00191`, `ni=True`.
- **Scientific takeaway:** Directly confirms review `a215434`'s caution — `k_σ = 1.75` transfers cleanly at `k=128` (`nfcorpus`, `scifact`, `scidocs`: `12/12` passes) but under-probes `minilm_l6` on `k=256` `fiqa`, where `k_σ` or `p_min` should scale with `k`.

## Part 4 — Held-Out Equal-Byte Frontier on `scidocs` (`#11`, `research_round250_part4_heldout_equal_byte.py`)

- **Script:** `research_round250_part4_heldout_equal_byte.py`
- **Results:** `runs_v3/research_round250_part4_heldout_equal_byte/results.json` (`sha256=977ee26bc11d5c8966a8be65b0d872f088913d0c75fe2e1e9f0f54acf303c68a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Setup:** Deterministic SHA-256 50/50 split (`500` cal / `500` held-out eval) on BEIR `scidocs` (`k=128`, frozen `k_σ=1.75`); `p_match` selected **strictly from calibration bytes**.
  - `minilm_l6` (`cal_p=10`): eval `0.720` vs `0.696 MB` (drift **`+3.39%`**), ret `98.74%` vs `98.66%`, `Δ=+0.00017, CI95=[-0.001812, +0.002371]`.
  - `bge_small` (`cal_p=27`): eval `1.477` vs `1.414 MB` (drift **`+4.45%`**), ret `100.00%` vs `99.88%`, `Δ=+0.00023, CI95=[-0.000645, +0.001279]`.
  - **`e5_small` (`cal_p=57`):** eval `2.713` vs `2.663 MB` (drift **`+1.91%`**), ret `100.29%` vs `99.86%`, **`Δ=+0.00072, CI95=[+0.000045, +0.001599]`**.
  - `bge_base` (`cal_p=24`): eval `2.635` vs `2.486 MB` (drift **`+6.00%`**), ret `99.36%` vs `99.04%`, `Δ=+0.00068, CI95=[-0.000697, +0.002217]`.
- **Takeaway:** `4/4` encoders show positive held-out `Δ nDCG@10` alongside `+1.91%` to `+6.00%` calibration-to-eval budget drift.

## Part 5 — Multi-Seed Fallback Stability (`#12`, `research_round250_part5_fallback_stability.py`)

- **Script:** `research_round250_part5_fallback_stability.py`
- **Results:** `runs_v3/research_round250_part5_fallback_stability/results.json` (`sha256=46a589a69ecef3141bc77c36e59f054be0fc0b14b6dea693ccf8ccd5fef3adc7`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **3 clustering seeds (`[101, 202, 303]`) × 4 encoders × 2 corpora (`nfcorpus`, `scifact`)** vs pure `adaptive(1.75σ)` (`0.844 MB` mean):
  - `p_fb=40`: `0.716±0.0009 MB` (`-15.2%`), `ret=98.25±0.30%`, `worst_mean=96.26%`, `worst_min=95.94%`.
  - **`p_fb=48`:** `0.776±0.0011 MB` (**`-8.1%`**), `ret=98.74±0.20%`, `worst_mean=97.35%`, `worst_min=96.76%`.
  - **`p_fb=56`:** `0.835±0.0016 MB` (`-1.1%`), `ret=99.14±0.13%`, `worst_mean=97.85%`, `worst_min=97.32%`.
  - `p_fb=64`: `0.893±0.0018 MB` (`+5.8%`), `ret=99.34±0.13%`, `worst_mean=97.88%`, `worst_min=97.32%`.

## Part 6 — Routing-Loss Geometric Predictor (`#13`, `research_round250_part6_routing_loss_predictor.py`)

- **Script:** `research_round250_part6_routing_loss_predictor.py`
- **Results:** `runs_v3/research_round250_part6_routing_loss_predictor/results.json` (`sha256=86b61e1cfd5bb9d66f88b83985a261be8180dc0d2635353f6be596bcb0fa9432`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Across **`338`** relevant-in-exact-top-10 `(query, doc)` pairs on all `324` held-out BEIR `fiqa` queries (`k=256`, `τ=0.30`, `all-MiniLM-L6-v2`): **`6/338` (`1.775%`) routing misses**.
  - Routing-criterion sanity checks: `centroid_gap` (`AUC=0.9985`, `r=+0.5189`), `centroid_rank` (`AUC=0.9950`, `r=+0.7461`).
  - Intrinsic predictors (non-criterion): **`neg_exact_cos` (`AUC=0.8173`, `r=+0.1549`)**, **`doc_res_norm` / `neg_doc_to_centroid_cos` (`AUC=0.6295`, `r=+0.0702`)**, `neg_n_probes` (`AUC=0.4601`, `r=+0.0031`), `query_top1_cent_cos` (`AUC=0.3145`, `r=-0.0584`).

## Part 7 — Queued Concurrent Authenticated Adaptive Serving (`#14`, `research_round250_part7_concurrent_adaptive_serving.py`)

- **Script:** `research_round250_part7_concurrent_adaptive_serving.py`
- **Results:** `runs_v3/research_round250_part7_concurrent_adaptive_serving/results.json` (`sha256=df10184663dc1057ed64845130a7c446ce315a2f1c482456e408dab1e0486d52`, `MANIFEST.sha256: OK`, `all_ok=true`, `total_disclosures=0`)
- **Setup:** Actual inverted-list SQ4 routing policy on BEIR `scidocs` (`25,657` docs, `1,000` real queries burst-submitted into a thread pool, `all-MiniLM-L6-v2`, `k=128`); atomic mask snapshot (`20%` revoked, `250` docs toggled every `10` requests). Pooled end-to-end latency **includes queue wait**:
  - `conc=1`: `adaptive_1p75s` **`2,091.8 QPS`** (`0.730 MB`, `p99=466.48 ms`, `0` disc) vs `fixed_p48` `520.1 QPS` (`2.198 MB`, `p99=1,897.00 ms`, `0` disc) — **`4.02×` throughput, `4.07×` lower `p99`, `-66.8%` bytes**.
  - `conc=4`: `adaptive_1p75s` **`1,044.8 QPS`** (`p99=935.94 ms`, `0` disc) vs `fixed_p48` `282.5 QPS` (`p99=3,437.80 ms`, `0` disc) — **`3.70×` throughput**.
  - `conc=8`: `adaptive_1p75s` **`1,211.8 QPS`** (`p99=791.64 ms`, `0` disc) vs `fixed_p48` `313.4 QPS` (`p99=3,145.99 ms`, `0` disc) — **`3.87×` throughput**.
  - Note: CPU-bound thread-pool concurrency shows expected Python GIL overhead above `conc=1`; multi-process serving is the natural next step for horizontal scaling.

## Open Gates
- Independent native Windows review of Round 250 (`343441f..` — `#1–#6` `36/36` validator controls + `#10–#15` research artifacts) and Windows-only items `#7–#9` (bounded SQLite `COMMIT` retry against competing readers, WAL/DELETE deadline distributions, multi-generation interrupted recovery convergence).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
