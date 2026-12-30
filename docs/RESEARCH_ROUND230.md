# Round 230 Research Results (Review Baseline `b23edc5`)

- **Base commit:** `2a132494ca8fd49cf664e37cb7bc8fb690ff974e`
- **Review baseline:** `b23edc5` (Round 229 independently reviewed + 15 Round 230 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round230_worker.py` (`sha256=6dd6404fe796b7491a994408922aa1f4406fa1bdbc8abea903b8f5937e74a516`) — frozen before Phase A completion. **DO NOT edit** so all Round 230 manifests share one SHA-256.

## Phase A — All Five P0 Validator & Persistence Fixes `#1`–`#5` (`research_round230_phaseA.py`, `0.098s`)

- **Script:** `research_round230_phaseA.py` (`sha256=a0ddd51f405cc067caf4907c26cf13abfefdf59c79a57342a0106b723c24391f`)
- **Results:** `runs_v3/research_round230_phaseA/results.json` (`sha256=2f127bc3d8cdce77294392c1e8c37d87f2e7ff456297513dc1586c2198ed49d6`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.680s`)

| Finding (`b23edc5`) | Fix in `round230_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Float IDs & Boolean revisions accepted | `_is_strict_nonneg_int_list` validates `act`, `dor`, `comb`, `revs` strictly BEFORE any `set()` conversion; enforces `len(revs) == len(comb)` | **`PASS`** (`float_ids` → `invalid_act_id_type`; `bool_revs` → `invalid_rev_type`). |
| `#2` Swapped & overlapping channels accepted | Enforces `not (set(act) & set(dor))` and exact `expected_act` / `expected_dor` | **`PASS`** (`swapped` → `expected_act_mismatch`; `overlap` → `overlapping_channels`). |
| `#3` Independent positive control | No expected metadata derived from the response being evaluated | **`PASS`** (`positive: ok=true`). |
| `#4` Single-transaction outcome reconciliation | Reads `store_meta`, `op_ledger_json`, `pending_ckpt_intents`, `proposals` inside one `BEGIN`…`COMMIT` transaction; returns `indeterminate` if unreadable | **`PASS`** (`other_outcome="unchanged"`, `other_mutated=false`). |
| `#5` Persisted membership digest verification | Verifies `channel_membership.digest == _membership_digest_v179(act_set, dor_set)` inside the authoritative read transaction | **`PASS`** (`empty_ok=true`; tampered digest → `membership_digest_mismatch`, `comb=[]`). |

## Open Gates
- Round 230 Phase C priority `#13`: **population-size sensitivity (`N ∈ {250..5000}`) + genuinely heterogeneous cross-corpus transfer** across distinct BEIR collections.
- Independent native Windows confirmation of `round230_worker.py` (`#1`–`#5`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
