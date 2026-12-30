# Round 231 Research Results (Review Baseline `652023b`)

- **Base commit:** `6b3dcddf352612315d44eead3ce4ddf4df0c92b5`
- **Review baseline:** `652023b` (Round 230 independently reviewed + 15 Round 231 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round231_worker.py` (`sha256=23750e37f3fc0c965eaf6d13891fb019a7b17d855fa64cad8080f528e55d1bf7`) — frozen before Phase A completion. **DO NOT edit** so all Round 231 manifests share one SHA-256.

## Phase A — Mandatory Oracle, Independent Vector Reference & Deterministic Seeds (`research_round231_phaseA.py`, `0.094s`)

- **Script:** `research_round231_phaseA.py` (`sha256=4c78336b45e710ed887c1603581dd04452c69924b038952ac66f6fa58dc7fd9a`)
- **Results:** `runs_v3/research_round231_phaseA/results.json` (`sha256=c55ebccc4acc64a220428af0d352aa1c9265554fdaf9bac82288be8de8d13afd`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.533s`)

| Item (`652023b`) | Fix in `round231_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Optional `expected_act`/`expected_dor` gap | `validate_response_oracle_v231` makes `expected_act`, `expected_dor`, `expected_comb`, `expected_revs` **strictly mandatory** | **`8 / 8 PASS`** (rejects `missing_exp_act`, `missing_exp_dor`, `swapped`, `overlap`, `float_ids`, `bool_revs`, `bad_auth_rev`, `bad_sha`). |
| `#2` Independent retrieval oracle | Reconstructs `Y_ref` purely from store `origin=0.0` + writer delta (NO `np.load`!) and separate fixed-quota reference | **`PASS`** (`pos_ok=true`; wrong-writer negative control caught as `expected_comb_order_mismatch`). |
| `#11` Salted `hash(name)` seeds | Replaced with deterministic SHA-256 prefix across 3 fresh Python subprocesses | **`PASS`** (`3 / 3` identical seed arrays). |

## Open Gates
- Round 231 Phase C priority **`#12` (asymptotic saturation `250 → 100,000+` comparing log, sqrt-log, and bounded power-law models with independent queries)** and **`#13` (strictly unseen-domain transfer excluding held-out domain from BOTH `A` and `B` roles)**.
- Independent native Windows confirmation of `round231_worker.py`.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
