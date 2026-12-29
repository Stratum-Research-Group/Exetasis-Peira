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

All three result manifests report `worker_sha256: 7029a2dc921ea7bbe68cbcda12c7338967c592d9aa3c6a15b9d085469b3b0067`.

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

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.537s`, previously verified in this session prior to doc write).
- **Open items / limitations:**
  - Native Windows confirmation of `msvcrt.LK_NBLCK` deadline behavior and `store_b_into_a` provenance rejection remains pending independent Round 205 review.
  - This document covers the executed Round 204 artifacts (`#1`, `#2`, `#3`, `#5`, `#6`, `#7`, `#9`, `#10`, `#12`, `#15`); unexecuted Round 204 programme items (`#4`, `#8`, `#11`, `#13`, `#14`) are not claimed as newly re-run in this commit.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
