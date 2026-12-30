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

## Open Gates
- Items `#7–#9`: Bounded SQLite transactions in a versioned worker against competing readers/writers (`DELETE`/`WAL` deadline distributions & extended post-`COMMIT` recovery).
- Items `#10–#15`: Constant-probe-fraction `K`-invariance, executable randomized equal-byte frontier, worst-case rescue policy, normalized entropy law (`H/log K`, `exp(H)/K`) with within-corpus clustered CIs, entropy-conditioned `τ(q) = σ_cos [k_0 + β H(q)/log K]`, and actual GPU `torch.topk` 51-way tie control.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
