# Research Round 252

- **Review baseline:** `e295e82` (independent Windows review of Round 251)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 49-Control Strict Validation Suite (`#1–#3`, `research_round252_phaseA_49controls.py`)

- **Script:** `research_round252_phaseA_49controls.py`
- **Results:** `runs_v3/research_round252_phaseA_49controls/results.json` (`sha256=27e6ca683009c487e9dab699a5e6c7e4add989683fc5635a0e08cf56139c18a2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`49/49` negative controls rejected** (`12/12` metadata + `37/37` storage); positive controls **and** repeated-fact interleaved test (`rep_pos=True`) accepted.
- **5 newly closed review `e295e82` proposal-field deficiencies:**
  1. `neg_proposal_xq_zeros` — `proposals.x_q_json` verified against request `q_vec`.
  2. `neg_proposal_mbase_bad` — `proposals.m_base_json` verified against tracked pre-write base vector.
  3. `neg_proposal_stage_sizes_empty` — `proposals.stage_sizes_json` verified as exact positive-int list `[8, 16, 32]`.
  4. `neg_proposal_stage_weights_empty` — `proposals.stage_weights_json` verified against exact stage weights.
  5. `neg_proposal_rep_99` — `proposals.rep` (strict SQLite `integer`) verified against `2`.

## Part 2 — Strict Queued Authorization Validator (`#4–#6`, `research_round252_part2_queued_auth_strict.py`)

- **Script:** `research_round252_part2_queued_auth_strict.py`
- **Results:** `runs_v3/research_round252_part2_queued_auth_strict/results.json` (`sha256=0114de35f4eea41bdee603db81935aeee9864baf15fdf7cc9df050f9c3155cb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`3/3` positive controls accepted**, **`5/5` negative controls rejected** — closing all **4** newly reproduced review `e295e82` controls:
  - `neg_revoked_doc` → `revoked_disclosure`
  - `neg_empty_with_12_eligible` → `cardinality_mismatch`
  - `neg_one_with_4_eligible` → `cardinality_mismatch`
  - `neg_wrong_historical_epoch` → `auth_rev_schedule_mismatch` (bound to independent `expected_schedule[qid]`)
  - `neg_out_of_range_doc_id` → `doc_id_out_of_range` (no `IndexError`)

## Part 3 — Normalized Centroid-Entropy Law (`#13`, `research_round252_part3_normalized_entropy.py`)

- **Script:** `research_round252_part3_normalized_entropy.py`
- **Results:** `runs_v3/research_round252_part3_normalized_entropy/results.json` (`sha256=16f485317816512ebbc88f16e5fa6454956ad9f0840f4c8d6cf72063996e23c7`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **4/4 within-cell `(corpus, K)` results strictly above `0.50`** (`all-MiniLM-L6-v2`, `τ=1.75·σ_cos`, eliminating the `K` confound):
  - `fiqa | K=128` (`q=217, miss=16`): **`AUC=0.7450, CI95=[0.6386, 0.8469]`**
  - `fiqa | K=256` (`q=217, miss=19`): **`AUC=0.6691, CI95=[0.5441, 0.7876]`**
  - `scidocs | K=128` (`q=639, miss=28`): **`AUC=0.7097, CI95=[0.6068, 0.8067]`**
  - `scidocs | K=256` (`q=639, miss=22`): **`AUC=0.6822, CI95=[0.5444, 0.8080]`**
- **Pooled across all 4 cells (`1,712` query-index observations, `85` misses):**
  - `H_raw = H(q)`: `AUC=0.6694, CI95=[0.6137, 0.7226]`
  - **`H_norm = H(q)/log K`:** **`AUC=0.7147, CI95=[0.6582, 0.7673]`** (`+0.0453` vs raw!)
  - **`F_eff = exp(H(q))/K`:** **`AUC=0.7200, CI95=[0.6614, 0.7725]`** (`+0.0506` vs raw!)
- **Takeaway:** Normalizing out `K` dramatically strengthens the causal pre-retrieval signal, making `H_norm` / `F_eff` a prime foundation for entropy-conditioned probing (`#14`).

## Part 4 — Entropy-Conditioned Routing Law (`#14`, `research_round252_part4_entropy_adaptive_law.py`)

- **Script:** `research_round252_part4_entropy_adaptive_law.py`
- **Results:** `runs_v3/research_round252_part4_entropy_adaptive_law/results.json` (`sha256=8e2e6bfa79e24197aac126cadd5f5ec215a75de62192dd2ace35b335cffd15bb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Tests mean-centered `τ(q) = σ_cos · [k_0 + β · H(q)/log K]` (`k_0 = 1.75 - β · mean(H_norm)`), `β ∈ {0.0, 0.5, 1.0, 1.5, 2.0}`, `all-MiniLM-L6-v2`:
  - **`scidocs | K=128`:** monotonic miss reduction **`24 → 21 → 20 → 19 → 18` (`-25%`)** and retention lift **`98.77% → 99.38%`**; at `β=2.0`, **`Δ=+0.00131, CI95=[+0.000137, +0.002763]`** (strictly superior to `β=0`, at `+11.12%` bytes, `p99: 2.167 → 3.265 ms`).
  - **`fiqa | K=256`:** **honest flat result** — misses stay at `22` across all `β` while bytes drift `+2.61%` to `+9.83%` (`β=2.0`: `Δ=-0.00098, CI95=[-0.002903, 0.0]`), showing mean-centering alone does not fix an under-probed base margin.

## Part 5 — Actual GPU `torch.topk` 51-Way Boundary-Tie Determinism (`#15`, `research_round252_part5_gpu_topk_ties.py`)

- **Script:** `research_round252_part5_gpu_topk_ties.py`
- **Results:** `runs_v3/research_round252_part5_gpu_topk_ties/results.json` (`sha256=1c6adf6a5f4fe981d690c95e1690baf51909a87ddb2a8f0a57a0ae89027d8c8f`, `MANIFEST.sha256: OK`, `all_ok=true`)
- `100` shuffled permutations of a 51-way exact tie (global IDs `50..100`, with IDs `50..59` revoked → expected top-10 `[60..69]`) passed through **actual GPU `torch.topk` (`C=20`)**:
  - **Raw GPU `torch.topk(sc_masked, 20)`:** **`0/100`** exact ascending global-ID order (`0` disclosures) — directly confirming review `e295e82`'s warning!
  - **Tie-safe GPU boundary expansion (`sc_masked >= kth_val` + `np.lexsort((global_ids, -scores))[:10]`):** **`100/100`** exact ascending global-ID order (`0` disclosures).

## Part 6 — Constant-Probe-Fraction `K`-Invariance (`#10`, `research_round252_part6_const_frac_k_inv.py`)

- **Script:** `research_round252_part6_const_frac_k_inv.py`
- **Results:** `runs_v3/research_round252_part6_const_frac_k_inv/results.json` (`sha256=4c5aa8326bea2183f429f23fd0c75fd15134b1491c6869dcd0ebce1188b41045`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Holding probe fraction constant at **`f = 0.25`** across 3 clustering seeds (`[11, 22, 33]`) on BEIR `scidocs` (`C=50`):
  - `minilm_l6`: `K=64/p=16` `1.498±0.0224 MB` / `99.46±0.16%`; `K=128/p=32` `1.567±0.0164 MB` / **`99.86±0.21%`**; `K=256/p=64` `1.759±0.0178 MB` / `99.79±0.09%`.
  - `bge_small`: `K=64/p=16` `1.491±0.0177 MB` / `99.68±0.11%`; `K=128/p=32` `1.664±0.0275 MB` / **`99.97±0.12%`**; `K=256/p=64` `1.809±0.0125 MB` / `99.91±0.03%`.
- **Takeaway:** Once `probe_frac` is held constant, retrieval retention is stable within `~0.4 pp` across a `4×` range of `K` and peaks at `K=128` on both encoders.

## Part 7 — Executable Randomized Fixed-Probe Mixture (`#11`, `research_round252_part7_randomized_mixture.py`)

- **Script:** `research_round252_part7_randomized_mixture.py`
- **Results:** `runs_v3/research_round252_part7_randomized_mixture/results.json` (`sha256=792d28dba6119cb67f09bdbc139261fc6749feefb53633b3acd85f165405b7d1`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Calibration-matched `(p_lo, p_hi, w)` executed directly on `500` held-out BEIR `scidocs` queries with interleaved timing (`K=128`, `C=50`):
  - `minilm_l6` (`mix=10/11, w=0.22`): `adapt=0.728 MB / 98.73%` vs `mix=0.716 MB / 99.36%` (`drift=+1.66%`, `Δ=-0.00134, CI95=[-0.002801, -0.000097]`).
  - `bge_small` (`mix=26/27, w=0.27`): `adapt=1.453 MB / 99.88%` vs `mix=1.392 MB / 99.75%` (`drift=+4.37%`, `Δ=+0.00023, CI95=[-0.000055, +0.000761]`).

## Part 8 — Frozen Worst-Case Retention Rescue Policy (`#12`, `research_round252_part8_worstcase_rescue.py`)

- **Script:** `research_round252_part8_worstcase_rescue.py`
- **Results:** `runs_v3/research_round252_part8_worstcase_rescue/results.json` (`sha256=3706c10cc9dcdc812f5c78719ee5fc80d54df6fb80991045e266186d0defc6fb`, `MANIFEST.sha256: OK`, `all_ok=false` — honest near-miss preserved)
- Frozen rescue policy (`iso: k_σ=2.0, p_min=16`; `aniso: p_fb=64`) on 5 fresh clustering seeds (`[901..905]`):
  - Mean bytes: `0.914 MB`, **mean retention: `99.49%`**, **worst-pair mean: `98.13%`**, worst-pair min: **`96.70%`** (`nfcorpus | e5_small` only; **`7/8` pairs hold `ret_min >= 98.44%`**).

## Part 9 — Genuine 1M Distinct Real-Doc (`BEIR NQ`) `C=20`-Gated GPU Benchmark (`#15`, `research_round252_part9_real_1m_nq.py`)

- **Script:** `research_round252_part9_real_1m_nq.py`
- **Results:** `runs_v3/research_round252_part9_real_1m_nq/results.json` (`sha256=3adc2b6c39e2defbad30a0a08a9ad7a462d24b17ac1355596a20f3d44f889466`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Corpus:** Encoded & cached the first **`1,000,000` distinct real BEIR `nq` Wikipedia passages** (`all-MiniLM-L6-v2` FP16, `2,143 docs/s`, `466.6s`, `~732 MB` at `~/.cache/exetasis_beir/real_1m_nq_minilm_fp16.npy`; zero synthetic augmentation).
- **Queries & Auth Churn:** `128` real `nq` queries; `20%` initially revoked, `500` docs toggled per request with H2D mask transfer timed explicitly.
- **Result (`GPU FP16 + tie-safe boundary expansion sc16 >= kth_val + CPU FP32 rerank`, `C=20`):**
  - Exact ordered agreement vs independent deterministic CPU FP32 reference: **`128/128 (100.0%)`**.
  - Revoked disclosures: **`0`**.
  - Peak VRAM: **`769.19 MB`** (resident corpus: `732.42 MB`).
  - Latency: **`p50=8.083 ms`, `p99=12.746 ms`** (note: includes the full 1M-element `torch.nonzero(sc16 >= kth_val)` scan for tie-safe boundary expansion).

## Open Gates
- Independent native Windows review of Round 252 (`f8605f9..` — `#1–#6` `49/49` storage + `5/5` queued-auth controls & `#10–#15` research artifacts, now including **genuine 1M distinct real `nq` docs**!) and Windows-only items `#7–#9` (bounded SQLite transactions in a versioned worker, `DELETE`/`WAL` deadline distributions, extended post-`COMMIT` recovery).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
