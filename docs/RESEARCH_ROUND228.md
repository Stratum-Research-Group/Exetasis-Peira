# Round 228 Research Results (Review Baseline `15621fa`)

- **Base commit:** `8b066960aaa0907fb4e39c1da5e52145895175a9`
- **Review baseline:** `15621fa` (Round 227 independently reviewed + 15 Round 228 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round228_worker.py` (`sha256=c6a5f9e0489be189b6dd7fc63c97fd6b489bf0fadc6aa9ef415d9aca6eed178a`) — frozen before Phase A completion. **DO NOT edit** so all Round 228 manifests share one SHA-256.

## Phase A — All Five P0 Critical Correctness Fixes `#1`–`#5` (`research_round228_phaseA.py`, `0.106s`)

- **Script:** `research_round228_phaseA.py` (`sha256=9ed661e54f149a60ffbbb2723652894d235a2a89dc6a5845ef1031b5e644b5c1`)
- **Results:** `runs_v3/research_round228_phaseA/results.json` (`sha256=c5561ad405a97776323dbedb00a1fa717847596beccf181a73b51e360e5e3767`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.611s`)

| Finding (`15621fa`) | Fix in `round228_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` False `ok=True` on conflicting `idempotency_conflict` | `unified_staged_worker_v228` returns `ok=False, committed=False, mutated=False, outcome="unchanged"` immediately on conflict and checks exact `ev["op_sha"] == op_sha` before EVER claiming `committed` | **`PASS`** (reusing `p0` on fact `3` → `ok=false, reason="idempotency_conflict", mutated=false, outcome="unchanged"`; fact `3` untouched; identical retry → `idempotent_replay=true`). |
| `#2` Transactional outcome classification | Strictly distinguishes `unchanged`, `pending`, `committed`, and `indeterminate` | **`PASS`** (`r0: committed`, lock timeout: `unchanged, mutated=false`). |
| `#3` `auth_rev=999` accepted | `validate_response_oracle_v228` rejects non-int/bool `auth_rev` and checks exact `expected_auth_rev` | **`PASS`** (`auth_rev=999` → `expected_auth_rev_mismatch`; `auth_rev=True` → `invalid_auth_rev_type`). |
| `#4` Complete membership integrity | Single-lock reader enforces strict non-bool ints, uniqueness, channel disjointness, and `[0, n_docs)` bounds while preserving empty membership | **`5 / 5 PASS`** (`empty→[]`, `dup`, `overlap`, `bool_id`, `oob` all refused with empty channels). |
| `#5` Distinct `fixed_quota` vs `protected` | `select_fixed_quota_tiesafe_v228` implemented distinctly with exact `(-score, global_doc_id)` tie resolution | **`PASS`** (`[7, 8, 9, 0, 1, 2, 3, 4, 5, 6]`). |

## Open Gates
- Round 228 Phase C priority `#13` (nonlinear semantic-interference prediction on disjoint pairs beating the constant baseline!) and `#14` cross-domain 6-policy evaluation.
- Independent native Windows confirmation of `round228_worker.py` (`#1`–`#5`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
