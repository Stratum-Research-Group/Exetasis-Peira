# Round 226 Research Results (Single-Lock Atomic Reader `#1`)

- **Base commit:** `17a1cf12e1dc3af4ac38ee8682bfcd99a9bf77b9`
- **Review baseline:** `bf143b7` (`#1` remaining open gate from Round 225)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round226_worker.py` (`sha256=0e8cf295f8489f5c5f75cf653a271fb76d53d7373c7d83254fcadbe6d7c4c117`) — frozen before Phase A completion.

## Phase A — Single-Lock Atomic Snapshot Reader (`research_round226_phaseA.py`, `0.29s`)

- **Script:** `research_round226_phaseA.py` (`sha256=ec11af2442ad616ea9a054c365bd1d03db5beb579d5934dce79fe6ff79c66dcc`)
- **Results:** `runs_v3/research_round226_phaseA/results.json` (`sha256=593d9d1071e55e3dfc500de912c76a76c8c164846dd8d15ed52148de244509ea`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.549s`)

| Check | Result | Detail |
| --- | --- | --- |
| Single-lock acquisition | **`PASS`** | `cache.lock_acquire_count == 1` across intent check, proposal check, SQLite identity, single-read `idx.npz` SHA-256, `row_eligibility`, `channel_membership`, and `revs` (`BEGIN`…`COMMIT`). |
| Canonical schema & oracle | **`PASS`** | Exact 11-key response (`reason=None` on served, `reason=<str>` on empty refusal) passes `validate_response_oracle_v225`. |
| Live revocation exclusion | **`PASS`** | Revoking doc `2` excludes it immediately inside the same transaction. |
| Pending proposal blocking | **`PASS`** | `pending_apply` returns empty refusal (`incomplete_publication_pending_proposal`, `comb=[]`). |
| Graceful lock timeout | **`PASS`** | Held lock with `lock_timeout_s=0.05` returns empty refusal (`lock_timeout`, `comb=[]`). |
| Concurrent reader/writer safety | **`PASS`** | `40` concurrent reads against writer publishing gens `2..10`: **`0` mixed-generation responses**, **`0` errors**. |

## Open Gates
- Independent native Windows confirmation of Round 225 (`250cc22..17a1cf1`) and Round 226 Phase A (`round226_worker.py`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
