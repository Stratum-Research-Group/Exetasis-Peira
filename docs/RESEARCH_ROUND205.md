# Round 205 Research Results (Review Baseline `cb82d7b`)

- **Base commit:** `32852bc531fff8c14ffde94009cd8916628d6c78`
- **Review baseline:** `cb82d7b` (Round 204 independently reviewed + 15 Round 205 research directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 206 review.
- **Frozen shared worker:** `round205_worker.py` (`sha256=3dfbe76f46c69bddde86d7dfae8b5b3f7feba35b75d574d9f8debf78e3c3c9ee`) — frozen before Phase A execution.

## Acknowledged Review `cb82d7b` Findings

- Independent Windows verification confirmed **6/6** Round 204 manifests, identical frozen worker SHA, **60/60** unit tests, **64,000/64,000** concurrent static serving, **12/12** Windows lock-contention timeouts, and concurrent publication reaching version `26` with zero errors.
- Independent analysis also confirmed that the Round 204 Quora `gained=0` result follows structurally when the reduced corpus already contains every judged positive under fixed ranking order (229,376 configurations enumerated, zero gains). The measured displacement magnitudes (`−4.246 pp` global, `−5.122 pp` `p=7`, `−6.854 pp` `p=8`, `−11.769 pp` `p=9`) remain the substantive empirical finding.

## Phase A — Five Critical Engineering Fixes (`research_round205_phaseA.py`, `0.085s`)

- **Script:** `research_round205_phaseA.py` (`sha256=f66a8bd6a184bd121a6b4d1bf426aa51761d8baae92e54294c589920175ad0e7`)
- **Results:** `runs_v3/research_round205_phaseA/results.json` (`sha256=ada4a6c2cbb4c148b19169c729d45358353e00a2e1be09d99349e03e0cb8dc47`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Defect from `cb82d7b` | Fix in `round205_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| Inner response provenance substitution | `verify_response_provenance_v205` checks BOTH outer SQLite `store_meta` and `inner_store_id` inside `query_with_provenance_v205` | `good_reason="ok"`, `spoof_reason="inner_store_provenance_mismatch"`, `ok=true` |
| Local mutex deadline overshoot (`306 ms` vs `50 ms`) | `cross_process_and_local_lock_v205` shares ONE monotonic deadline across `box.lock.acquire(timeout=rem)` and non-blocking OS file lock | `timed_out=true`, **`elapsed_ms=50.1`** (`timeout_ms=50.0`), `ok=true` |
| Empty schedule accepted | `validate_accounting_v205` rejects empty schedules/outcomes and requires all specified phases | `empty_rejected=true`, `missing_phase_rejected=true`, `clean_ok=true`, `ok=true` |
| Version-only metadata accepted | `_is_valid_meta_schema_v205` requires strict non-neg int `ckpt_version` AND non-empty `str` `ckpt_sha256` on incoming & disk metadata | `incoming_ver_only_rej=true`, `empty_sha_rej=true`, `disk_ver_only_rej=true`, `ok=true` |
| SQLite paths containing `#` failed | `sqlite_ro_uri_v205` uses `Path(p).resolve().as_uri() + "?mode=ro"` (RFC 3986 percent-encoding) | `store#1 space/stage#A.sqlite` → `got_store_id="store-A"`, `ok=true` |
| Staged-worker `SIGKILL` recovery (5 boundaries) | Exercised `cross_process_and_local_lock_v205` + `write_sidecar_v205` across all 5 `SIGKILL` boundaries | `recovered_count="5/5"`, `dup_idempotent=true`, `ok=true` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.548s`).
- **Open gates:**
  - Remaining Round 205 programme items (native Windows confirmation of the unified local-mutex + OS-file-lock deadline, `store#1` SQLite URI handling, and inner provenance rejection) remain open for independent verification.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
