# Round 233 Research Results (Review Baseline `c23b277`)

- **Base commit:** `6ce81ba2c8e50e839ba5f7cfea7a8ff43f2e9aff`
- **Review baseline:** `c23b277` (Round 231 independently reviewed + 15 Round 232 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round233_worker.py` (`sha256=e0d33cbb6bf18602a70bf71efca4c1b451604db695706604b3310ba56040689c`) — frozen before Phase A completion. **DO NOT edit** so all Round 233 manifests share one SHA-256.

## Phase A — Operation-Local `os.replace` Inside Writer Path (`#4` Closed, `research_round233_phaseA.py`, `13.794s`)

- **Script:** `research_round233_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round233_phaseA/results.json` (`sha256=6ada5f40f483abb35c2b426cd4f84dd9b2222d4c7e7f1b191a866f0390f25a9d`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.548s`)
- **Architecture fix:** Installs a module-local `_LocalOSProxy` **only** inside `round181_worker.os` backed by a `threading.local()` per-path handler map. Process-wide `os.replace` is **never** mutated at any point during execution, and zero frozen predecessor worker files were edited.

| Simultaneous Stores | Identity Samples | Mid-Exec Mismatches | Restored After | All Writes OK |
| ---: | ---: | ---: | --- | --- |
| `2` | `68,176,872` | **`0`** | `True` | `True` |
| `8` | `48,299,841` | **`0`** | `True` | `True` |
| `32` | `58,759,656` | **`0`** | `True` | `True` |

- **Additional controls inside actual `unified_staged_worker_v233` path:**
  - Transient `PermissionError` retry (2 injected errors): **`PASS`**
  - Conflicting idempotent retry (`idempotency_conflict`): **`PASS`**
  - Persistent `PermissionError` timeout (`ckpt_replace_permission_timeout`, `mutated=False`, predecessor SHA-256 unchanged): **`PASS`**

## Open Gates
- Independent native Windows confirmation of `round232_worker.py` (Rounds 232 all 5 manifests) and `round233_worker.py` (closes `#4` across `175.2M` continuous samples).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
