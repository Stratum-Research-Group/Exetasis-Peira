# Research Round 251

- **Review baseline:** `9295f1f` (independent Windows review of Round 250)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 44-Control Strict Validation Suite (`#1–#6`, `research_round251_phaseA_44controls.py`)

- **Script:** `research_round251_phaseA_44controls.py`
- **Results:** `runs_v3/research_round251_phaseA_44controls/results.json` (`sha256=feae564953ae529636a59f2de8b6d64fc1858e109029e7496a44b3c8d5450faa`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`44/44` negative controls rejected** (`12/12` metadata + `32/32` storage); positive controls **and** interleaved repeated-fact delta-vs-cumulative test (`rep_pos=True`) accepted.
- **8 newly closed review `9295f1f` deficiencies:**
  1. `neg_wrong_store_id` — `store_meta.store_id` bound to expected store ID.
  2. `neg_proposal_wrong_session` — `proposals.session_id` bound to expected session ID.
  3. `neg_proposal_target_zeros` — `proposals.target_json` verified against cumulative expected target vector.
  4. `neg_proposal_base_rev_17` — `proposals.expected_base_rev` (strict SQLite `integer`) verified against replayed per-fact revision state.
  5. `neg_proposal_alpha_j_99` — `proposals.alpha_j` verified against analytical α-spending charge.
  6. `neg_res_per_test_alpha_99` — `reservations.per_test_alpha` verified against `family_alpha / split_k`.
  7. `neg_res_split_k_99` — `reservations.split_k` (strict SQLite `integer`) verified against expected `split_k`.
  8. `neg_pub_doc_id_bad` — `publications.doc_id` verified against `f"f{fid}"`.
- **Repeated-fact positive test (`#5`):** interleaved updates `r0(f0, +0.20)`, `r1(f1, +0.30)`, `r2(f0, +0.30 → cum=0.50)` pass full validation with separate `delta_vec` (for `op_sha`) and `cum_target_vec` (for `proposals.target_json` and `publications.record_json.committed_value`).

## Part 2 — Independent Queued Authorization Oracle (`#14`, `research_round251_part2_queued_auth_oracle.py`)

- **Script:** `research_round251_part2_queued_auth_oracle.py`
- **Results:** `runs_v3/research_round251_part2_queued_auth_oracle/results.json` (`sha256=854709ad8487cbd984e3426d689f79c374c2210763caebb4b847a37fe721cb1b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`1,000/1,000`** queued concurrent (`concurrency=4`) SQ4 adaptive responses across **`69` authorization epochs** validated against independently recorded `auth_history[auth_rev]`:
  - `empty_responses=14` (100% revoked epoch → returned `[]`)
  - `short_responses=1` (4-doc authorized epoch → exact authorized subset)
  - `validation_failures=0`
  - `negative_control_caught=True` (injected revoked doc rejected as `revoked_disclosure`)

## Part 3 — Paired Centroid-Count Scaling Law (`K=128` vs `K=256`) (`#10`, `research_round251_part3_k_scaling_law.py`)

- **Script:** `research_round251_part3_k_scaling_law.py`
- **Results:** `runs_v3/research_round251_part3_k_scaling_law/results.json` (`sha256=afd9a6d38069788fae5c3b40328f33b5c2f2999bced7408c2de6ee42478db246`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Holding encoder, queries, and `τ = 1.75 · σ_cos` constant (`p_min=8, p_max=80, C=50`):
  - `scidocs | minilm_l6`: `K=128` `8.10%` probed / `0.703 MB` / `99.10%` (`ni=True`) vs `K=256` `4.91%` / `0.741 MB` / `98.82%` (`ni=True`), `Δ(256-128)=-0.00061`.
  - **`fiqa | minilm_l6`:** `K=128` `9.15%` / `1.397 MB` / **`96.53%` (`ni=False`)** vs `K=256` `5.38%` / `1.147 MB` / **`95.88%` (`ni=False`)**, `Δ(256-128)=-0.00237`.
  - `scidocs | bge_small`: `K=128` `21.87%` / `1.425 MB` / `99.93%` (`ni=True`) vs `K=256` `14.59%` / `1.299 MB` / `99.79%` (`ni=True`), `Δ(256-128)=-0.00027`.
  - `fiqa | bge_small`: `K=128` `45.64%` / `6.005 MB` / `99.83%` (`ni=True`) vs `K=256` `27.32%` / `3.942 MB` / `99.07%` (`ni=True`), `Δ(256-128)=-0.00295`.
- **Key finding:** On all `4/4` pairs, doubling `K: 128 → 256` shrinks `probe_frac` by ~`33–41%` and produces a small negative `Δ(256-128)` (`-0.00027` to `-0.00295`). Crucially, `fiqa | minilm_l6` fails at **both** `K=128` and `K=256` — showing the root cause is the low probed fraction (`5.4–9.2%`) on isotropic MiniLM in the broader FiQA domain, compounded by higher `K`.

## Part 4 — Explicitly `C=20`-Gated Mixed-Precision Rerank (`#15`, `research_round251_part4_c20_gated_rerank.py`)

- **Script:** `research_round251_part4_c20_gated_rerank.py`
- **Results:** `runs_v3/research_round251_part4_c20_gated_rerank/results.json` (`sha256=19616adf4869aee3e908dc061ce7e4be1c0a1ec0f96f0827587cbbf7b6cdf0de`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Explicitly gates **`C = 20`** (fixing R250p2's gate which checked `C=50`) against an independent deterministic CPU FP32 `np.lexsort((ids, -sc32))` reference:
  - 51-way exact boundary-tie control: **`PASS`** (`[50..59]`).
  - `100,000` real cached BEIR MiniLM docs: **`128/128 (100.0%)` exact ordered**, `p50=0.690 ms`, `p99=3.814 ms`, `peak_vram=106.48 MB`, `0` disclosures.
  - `1,000,000` docs (explicitly labeled `sign_flipped_augmentation_of_real_100k` — no 1M distinct real-doc corpus cached locally): **`128/128 (100.0%)` exact ordered**, `p50=2.481 ms`, `p99=3.048 ms`, `peak_vram=769.19 MB`, `0` disclosures.

## Part 5 — Interpolated Equal-Byte Frontier on `scidocs` (`#11`, `research_round251_part5_interpolated_frontier.py`)

- **Script:** `research_round251_part5_interpolated_frontier.py`
- **Results:** `runs_v3/research_round251_part5_interpolated_frontier/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `adaptive_wins_vs_interpolated=2/4`)
- Linearly interpolates the held-out fixed-probe cost curve (`p ∈ {8..80}`) at the **exact** held-out physical decoded byte cost of `adaptive(1.75σ)` (`500` held-out queries):
  - `minilm_l6`: `0.718 MB` / `99.08%` vs `98.94%` (**`+0.14 pp`**).
  - `bge_small`: `1.497 MB` / `100.04%` vs `100.28%` (`-0.23 pp`).
  - `e5_small`: `2.718 MB` / `100.37%` vs `99.98%` (**`+0.39 pp`**).
  - `bge_base`: `2.671 MB` / `99.53%` vs `99.70%` (`-0.16 pp`).
- **Takeaway:** At exact 0.00% byte gap on `scidocs`, adaptive and interpolated fixed probing lie within `±0.4 pp` across all 4 encoders (`2/4` wins).

## Part 6 — Unseen-Seed Fallback Stability (`#12`, `research_round251_part6_unseen_seed_fallback.py`)

- **Script:** `research_round251_part6_unseen_seed_fallback.py`
- **Results:** `runs_v3/research_round251_part6_unseen_seed_fallback/results.json` (`sha256=e40fc1d640c79f3d413a5d76ff11afec335fc339d274c73564590088a102941b`, `MANIFEST.sha256: OK`, `all_ok=false` — honest negative preserved)
- 5 **unseen** clustering seeds (`[404, 505, 606, 707, 808]`, disjoint from R250p5) × 4 encoders × 2 corpora (`nfcorpus`, `scifact`), preregistered worst-case floor **`97.0%`**:
  - `p_fb=48`: `0.783±0.0037 MB`, `ret=98.80±0.18%`, `worst_mean=96.61%`, `worst_min=95.99%` (`floor=False`).
  - `p_fb=56`: `0.842±0.0039 MB`, `ret=99.18±0.15%`, `worst_mean=97.44%`, `worst_min=96.43%` (`floor=False`).
- **Takeaway:** Mean retention remains strong (`98.80–99.18%`), but worst-case retention on an unlucky unseen seed drops slightly below `97.0%`.

## Part 7 — Causal Pre-Retrieval Routing-Loss Predictor (`#13`, `research_round251_part7_causal_miss_predictor.py`)

- **Script:** `research_round251_part7_causal_miss_predictor.py`
- **Results:** `runs_v3/research_round251_part7_causal_miss_predictor/results.json` (`sha256=4669ae20864e044fc1e914f4b7895b7c3b6b280d2d3a6742d70c1b7fed7ac7f4`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Strictly causal pre-retrieval features (`cs = cents @ q` only; no doc scores, no `exact_cos`, no qrels) across **`856` pooled queries** (`fiqa` `K=256`: `13` misses; `scidocs` `K=128`: `23` misses; total **`36` missed queries, `4.21%`**):
  - **`cent_entropy` (`softmax(cs/0.1)`):** **`AUC=0.6321, CI95=[0.5388, 0.7216]`** (statistically significant above `0.50`!).
  - **`cent_score_std`:** **`AUC=0.3927, CI95=[0.2944, 0.4915]`** (flatter centroid scores → higher miss probability).
  - `top1_cent_cos`: `AUC=0.4500, CI95=[0.3410, 0.5549]`.
  - `gap_1_to_10`: `AUC=0.4491, CI95=[0.3648, 0.5302]`.
  - `neg_n_probes`: `AUC=0.4972, CI95=[0.4143, 0.5677]`.
- **Takeaway:** Diffuse, high-entropy centroid-score distributions predict routing misses **before** scanning any inverted list, offering a principled signal for entropy-adaptive probing.

## Open Gates
- Independent native Windows review of Round 251 (`fe9d9fe..` — `#1–#6` `44/44` validator controls + `#10–#15` research artifacts) and Windows-only items `#7–#9` (bounded SQLite transactions in a versioned worker, `DELETE`/`WAL` deadline distributions, exact post-commit interruption).
- Distinct 1M real-doc corpus remains uncached locally.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
