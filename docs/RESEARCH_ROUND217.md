# Round 217 Research Results (Review Baseline `f914b75`)

- **Base commit:** `30d70ddc19fb096c5dc11d7a51f4752951516279`
- **Review baseline:** `f914b75` (Round 216 independently reviewed + 15 Round 217 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 218 review.
- **Frozen shared worker:** `round217_worker.py` (`sha256=1037702a2d5964e538adb425ef891e22e0ca7b49c66654f7ea1cbc22002ac189`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `f914b75` Results

- Verified all **6** Round 216 commits, **6** manifests, and frozen worker hash; **60/60** native Windows unit tests; **5/5** real Windows crash recoveries after retries; **5/5** strict journal replay after retries; **8** competing recovery processes (`1` recovery, `7` no-ops); **8/8** duplicate-journal refusal.

## Phase A — Critical Fixes `#1`, `#2`, `#3`, `#4`, `#8`/`#9` (`research_round217_phaseA.py`, `0.1s`)

- **Script:** `research_round217_phaseA.py` (`sha256=9de39f7628d8f44f8bf2a13bf6afd48d2b5b90294ec73aab7d16abc8cf98fc8b`)
- **Results:** `runs_v3/research_round217_phaseA/results.json` (`sha256=5f7c5893d62b86a2630f36a518b92ba5a41682380951b579d456a5eb57af2711`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`f914b75`) | Fix in `round217_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Stale revision before recovery | `AuthBoundCompactCacheV217.query_coherent_snapshot_v217` refuses closed when any `pending`/`pending_apply` proposal targets `target_rev <= ckpt_version` | `reason="incomplete_publication_pending_proposal"`, `comb=[]` (`ok=true`) |
| `#2` Missing journal prefix accepted | `_validate_journal_before_mutate_v217` enforces unbroken contiguous `[1..k]` strictly before any mutation | Deleted `v1` (`[2]` left) → `reason="missing_journal_prefix"`, `mutated=false`, `db_ver=2`, `meta_ver=2` |
| `#3` SQL/JSON publication disagreement accepted | Row-by-row parity between SQL columns and `record_json` + full `prev_event_hash` / `value_sha256` / `event_hash` chain check strictly before any mutation | Tampered SQL `payload_hash` → `sql_json_mismatch`; broken `prev_event_hash` → `journal_chain_corrupt` (`mutated=false`) |
| `#4` Predecessor checkpoint classification | Requires SQLite `store_meta`, sidecar `.meta.json`, disk bytes, and contiguous journal to all agree on `cur_v` | Intact `v1` + `target_rev=2` → `predecessor_intact=true`, `requires_retry=true`, `mutated=false` |
| `#8`/`#9` Zero-service & failed gen advances passed | `validate_lifecycle_availability_v217` rejects `served==0`, bad accounting, low availability, errors, disclosures, and `gen_succeeded < gen_attempted` | `0/64,000` → `zero_served`; `0/4` gens → `failed_generation_advance`; `63,996/64,000` + `4/4` gens → `ok=true` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.521s`).
- **Open gates:**
  - Remaining Round 217 items: `#5` (multiple pending-operation reconciliation), `#6` (crashes during recovery itself), `#7` (500 genuine process exits with competing writers), `#10` (continuous authorization/disclosure verification), `#11` (complete live-response oracle), `#12` (independent full-sort FP64 reference), `#13` (populated cache memory-budget validation), `#14` (full-scale authenticated retrieval economics), `#15` (complete paired utility frontier `p=0..10`).
  - Independent Round 218 review (including native Windows confirmation of `round217_worker.py`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
