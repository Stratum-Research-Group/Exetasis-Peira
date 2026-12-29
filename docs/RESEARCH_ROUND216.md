# Round 216 Research Results (Review Baseline `146c86a`)

- **Base commit:** `199e8defd2191f46a7f9fc8d9ddf48ffbc8e9d39`
- **Review baseline:** `146c86a` (Round 215 independently reviewed + 15 Round 216 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 217 review.
- **Frozen shared worker:** `round216_worker.py` (`sha256=23cf91aba447c6301f3d07f394041df5288927dc7fc02036d8fd8b4abdcd5869`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `146c86a` Results

- Verified all **3** Round 215 commits, **4** manifests, scripts, and frozen worker hashes; **60/60** native Windows unit tests; float64 value digest resolved; duplicate-version detection resolved; **5/5** final checkpoint consistency; **5/5** post-retry retrieval; 8-process recovery coordination (`1` recovery, `7` no-ops); **`7,675/7,675`** `climate-fever` query-level outcome stability.

## Phase A — All Three Critical Fixes `#2`, `#5`, `#6` (`research_round216_phaseA.py`, `0.045s`)

- **Script:** `research_round216_phaseA.py` (`sha256=13e2fff6af8d7ed394a3e78d00e6340af8fa408cc113209d7647e0fee6f9071e`)
- **Results:** `runs_v3/research_round216_phaseA/results.json` (`sha256=3334a446dec9e241b5275cfee9f6ae42e0c1753ff178ba445752eaa963f8a076`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`146c86a`) | Fix in `round216_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#2` `event_hash` mismatch | `canonical_event_record_v216` matches `round160_worker.py:611-631` bit-for-bit (`ev_body` excludes `committed_value`/`event_hash`; default `json.dumps` separators) | `65ea47f6... == 65ea47f6...` (`ok=true`) |
| `#5` Recovery without journal arg | `recover_and_reconcile_v216` fails closed when `journal_p is None` or not a valid SQLite file | `reason="missing_authoritative_journal"`, `mutated=false` |
| `#6` Mutation during rejected recovery (`db=2, meta=3`) | `_validate_journal_before_mutate` runs **strictly before** any sidecar or SQLite mutation | Duplicate version rejected: `db_ver=1`, **`meta_ver=1`**, `mutated=false` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.683s`).
- **Open gates:**
  - `#14` `climate-fever` exact ordered-ID / dormant-hit / nDCG FP32 vs FP64 precision audit and native Windows confirmation of `round216_worker.py` remain open for independent Round 217 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
