# Round 204 Research Results (Review Baseline `ccfb892`)

- **Base commit:** `2cc95a87584c4bcf265888ec21dbd6aa6cfe3878`
- **Review baseline:** `ccfb892` (Round 203 independently reviewed + 15-item Round 204 research programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 205 review.
- **Frozen shared worker:** `round204_worker.py` (`sha256=7029a2dc921ea7bbe68cbcda12c7338967c592d9aa3c6a15b9d085469b3b0067`) — identical across Phase A, Phase B, and Phase C manifests.

## Artifact & Script Provenance

| Phase | Script | Script SHA-256 | Result File | Result SHA-256 | Manifest | `all_ok` |
| --- | --- | --- | --- | --- | --- | --- |
| Phase A | `research_round204_phaseA.py` | `707baa5f0cc0b4dc90df778cfe12df6bd022edaf740629df3e3fb04df4319be6` | `runs_v3/research_round204_phaseA/results.json` | `159d90f99df8d7365fab9a778e0215e9f9ceff4f7fd8dba94649e6ed3aa6303a` | `OK` | `true` |
| Phase B | `research_round204_phaseB.py` | `63f6780e74d02825778f0aab1d391da5742d442ed53de3abbd2c050653ce5988` | `runs_v3/research_round204_phaseB/results.json` | `c186385ac0b1e2980029174ca0634067b81d15c86dfadcdfa4b5e6b19b89b0af` | `OK` | `true` |
| Phase C | `research_round204_phaseC.py` | `346445f784570c6217ee612e038f25083bb09bfe0d7d24397806c717596e3ab1` | `runs_v3/research_round204_phaseC/results.json` | `953427bab5fc1f2de4c6809b761958af21a10d5e094fec0e5f3485f1ac69de8a` | `OK` | `true` |
| Part 4 | `research_round204_part4.py` | `7e17f2fb63d4ed28d09f891c208fc25240a679b0c6268f14aa19cc66c25563a5` | `runs_v3/research_round204_part4/results.json` | `e4535358e817f8d7dbe97223ccf19452cd697f0b171b6cd875c92c554bdd89ac` | `OK` | `true` |

All four result manifests report `worker_sha256: 7029a2dc921ea7bbe68cbcda12c7338967c592d9aa3c6a15b9d085469b3b0067`.

## Phase A — Critical Engineering (`research_round204_phaseA.py`, `36.186s`)

- **Items #1 (frozen worker provenance):** `round204_worker.py` frozen before Phase A execution and verified identical across all three phase manifests.
- **Items #2, #3, #5 (store provenance, committed auth interval, 64k two-store lifecycle):**
  - `AuthBoundCompactCacheV204.query_with_provenance_v204` reads `actual_store_id` directly from SQLite `store_meta`.
  - `store_b_into_a_rejected`: `true`
  - `served_64k`: `64000`
  - `errors`: `0`
- **Item #6 (initialization vs missing metadata recovery):**
  - `write_sidecar_v204` separates `allow_create=True` (initialization) from `allow_create=False` (`missing_ckpt_meta`, `mutated=False`).
  - `item6_missing_meta_ok`: `true`
- **Item #7 (end-to-end publication lock deadline):**
  - `cross_process_lock_deadline_v204` uses non-blocking `fcntl.LOCK_EX | fcntl.LOCK_NB` polling on POSIX and `msvcrt.LK_NBLCK` on Windows.
  - `item7_deadline_timed_out`: `true`
  - `item7_elapsed_ms`: `52.1` (for a `50 ms` deadline)

## Phase B — Durability & Numerical (`research_round204_phaseB.py`, `1.194s`)

- **Item #9 (lock lifetime reclamation):**
  - `writes`: `1000`
  - `retained`: `0`
- **Item #10 (strict eligibility-mask and global-ID validation):**
  - `rerank_selective_fp64_eligible_v204` enforces strict 1D boolean eligibility masks and unique non-negative non-bool integer global IDs.
  - `clean_ids`: `[10, 20, 30]`
  - `nan_rej`: `true`, `len_rej`: `true`, `dup_rej`: `true`, `bool_rej`: `true`
- **Item #12 (randomized correctness-matched benchmark):**
  - `v203_ms`: `4.0`, `ap64_ms`: `5.507`, `speedup`: `1.38×`

## Phase C — Authenticated Dual-Channel Serving (`research_round204_phaseC.py`, `2.983s`)

- **Item #15 (dual-channel selective FP64 economics):**

| Documents | Mismatches | Selective FP64 (`v203_ms`) | Matched FP64 (`ap64_ms`) | Speedup | `ok` |
| ---: | ---: | ---: | ---: | ---: | --- |
| 57,638 | 0 | 3.976 ms | 5.574 ms | 1.40× | `true` |
| 100,000 | 0 | 6.870 ms | 9.874 ms | 1.44× | `true` |

## Part 4 — Remaining Items (`research_round204_part4.py`, `0.022s`)

- **Item #4 (strict request-ID and transition accounting):**
  - Clean 3-phase schedule (`250` total): `stable_gen1` (`100/100`), `transition_1_to_2` (`48/50`, `2` refused), `stable_gen2` (`100/100`).
  - All 4 negative controls rejected (`neg_missing_rejected=true`, `neg_dup_rejected=true`, `neg_bad_status_rejected=true`, `neg_offline_transition_rejected=true`).
- **Item #8 (integrated Linux `SIGKILL` hard-crash recovery, 5 boundaries):**
  - Used `cross_process_lock_deadline_v204` and `write_sidecar_v204` from the frozen `round204_worker.py` (`allow_create=False` verified to refuse missing metadata before seeding with `allow_create=True`).
  - `recovered_count`: `5/5` (`exitcode=-9` at every boundary, post-crash version strictly `1` or `2`, final version `2`, `dup_idempotent=true`).
- **Item #11 (selective precision fallback behaviour):**
  - `clear_gap`: mode `fp32`, `match_fp64=true`.
  - `near_tie`: mode `fp64_full`, `match_fp64=true` (correctly promoted rank-10 winner `10` over `9`).
  - `exact_tie`: mode `fp64_full`, `match_fp64=true` (deterministic index ordering `[0..9]`).
- **Item #13 (prospective utility decision registration):**
  - `prereg_round204.json` (`sha256=8f5d22919a0f8588a44fc82420aedc7626a5a9bd16a003da1c0dcfb5a31a5d15`, anchored before reading dataset JSONs).
  - `pass_5pct_count`: `5/5`, `pass_1pct_count`: `4/5` (`scidocs_25k` has `max_ub95=0.04615`, passing `5%` and missing strict `1%`).
- **Item #14 (reduced-vs-full Quora corpus uncertainty, `n=2000`):**
  - Compared committed Round 191 (`50k`) vs Round 192 (`523k`) aggregate policy metrics (`global_p0`, `p7_merged`, `p8_merged`, `p9_merged`); unpaired Wilson SEs reported explicitly because per-query vectors were not stored in the committed Round 191/192 JSONs.
  - `p9_merged`: `reduced_50k_dormant_hit10=0.95643`, `full_523k_dormant_hit10=0.82033` (`Δ=-0.13610`, `SE=0.00973`), `max_ub95: 0.00205 → 0.00918` (`Δ=+0.00713`), `ndcg10: 0.94287 → 0.83277` (`Δ=-0.11010`).

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.608s`).
- **Open items / limitations:**
  - Native Windows confirmation of `msvcrt.LK_NBLCK` deadline behavior and `store_b_into_a` provenance rejection remains pending independent Round 205 review.
  - Item `#14` reports aggregate unpaired Wilson SEs because per-query vectors were not stored in the committed Round 191/192 artifacts.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
