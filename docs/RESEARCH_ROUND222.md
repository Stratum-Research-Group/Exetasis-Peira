# Round 222 Research Results (Review Baseline `8f564f7`)

- **Base commit:** `d7135d2668f9215a46c89f280fbbb4841770c27a`
- **Review baseline:** `8f564f7` (Round 221 independently reviewed + 15 Round 222 directions + extended 30-item programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 223 review.
- **Frozen shared worker:** `round222_worker.py` (`sha256=5abe71efd023...` — exact full digest recorded in all Round 222 `results.json` files) — frozen before Phase A completion.

## Phase A — All Five Critical Fixes `#1`–`#5` (`research_round222_phaseA.py`)

- **Script:** `research_round222_phaseA.py`
- **Results:** `runs_v3/research_round222_phaseA/results.json` (`sha256=45a020184551ac330875e12baa1533ffbb96e656643349603c117391d22942f5`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`8f564f7`) | Fix in `round222_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Ambiguous small pending updates (`0.35` vs `0.70`, `0.3500001`, `0.0000001`) | Never infers ownership from numerical similarity; requires explicit durable binding or ledger entry | **`3 / 3` refused** (`missing_journal_generation_owner`, `mutated=false`, `prop_status="pending_apply"`) |
| `#2` Durable operation-to-generation binding | `record_op_generation_binding_v222` persists `op_id`, `op_sha`, `intended_gen`, `ckpt_sha256`, `store_id`, `session_id`, `pred_gen` before checkpoint replacement | **`4 / 4 PASS`** (`gen_2, 5, 20, 100`: exact `[1..g]`, `rec2_noop=true`, 5-way parity OK) |
| `#3` Atomic pre-recovery read consistency | Single-lock `AuthBoundCompactCacheV222.query_atomic_coherent_snapshot_v222` | Clean read served; pending intent blocked (`incomplete_publication_pending_intent`) |
| `#4` Windows checkpoint replacement (`WinError 5`) | `replace_checkpoint_atomic_v219` bounded exponential backoff retry on `PermissionError` | Transient sharing violation → succeeded (`attempts=3`); persistent → timeout, dst unchanged |
| `#5` Mandatory durable memory parity (6×3 = **18 cells**) | `_check_strict_disk_and_mem_v222`: **fail-closed** on missing explicit, missing auto, `{}`, short array, stale value (`mem.json` FP64 `atol=1e-9`; `idx.npz` bit-exact FP32 `np.array_equal`) | **`18 / 18 PASS`** across `before_ckpt_meta`, `after_idx_save`, `after_journal` |

## Part 2 — `#6`–`#11` Multi-Pending, 8-Proc Recovery, 500 Bound Exits, 64k Lifecycle & Oracle (`research_round222_part2_durability.py`, `68.811s`)

- **Script:** `research_round222_part2_durability.py` (`sha256=0fe22efce1bfed735cf0c65c65b546ccc6ff922d71026ded695070f9109b9aa3`)
- **Results:** `runs_v3/research_round222_part2_durability/results.json` (`sha256=bf37a4f72e20d00dd917e689291a7b997a7800f94ca8484004d254c4fa423039`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `3bcd654175c1e7c5b04fe509cc4f9b12bf61fa1e`

| Item | Result | Summary |
| --- | --- | --- |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | **8 competing recovery processes** on interrupted recovery: **`8/8 ok`**, **`1` repair**, **`7` idempotent no-ops**, exact journal `[1, 2]`, 5-way parity OK. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) with explicit durable `record_op_generation_binding_v222` + strict fail-closed memory parity (`mem.json` FP64 `atol=1e-9` & `idx.npz` bit-exact FP32). |
| `#9`/`#10` | **`PASS`** | 64,000-request dual-store lifecycle with **NO request-index exclusion**: **`63,995`** served, **`5`** legal transient, **`0`** errors, **`0`** disclosures (`99.9922%`), `7/7` transition combos confirmed. |
| `#11` | **`8 / 8 PASS`** | Complete independent response oracle controls. |

## Verification & Open Gates

- **Manifests & frozen worker:** Both Round 222 manifests (`phaseA`, `part2_durability`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=5abe71efd023287eec09ff968ed810adfb0841807e4de374828637fbfd398b4a`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.781s`, verified in Phase A on the unchanged frozen worker).
- **Open gates:**
  - Remaining Round 222 core items: **`#12`–`#15`** (plus extended research programme `#16`–`#45`).
  - Independent Round 223 review (including native Windows confirmation of `3bcd654` and the Part 2 commit).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
