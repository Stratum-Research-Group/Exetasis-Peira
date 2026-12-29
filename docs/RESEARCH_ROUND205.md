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

## Phase B — Numerical & Resource Experiments (`research_round205_phaseB.py`, `1.1s`)

- **Script:** `research_round205_phaseB.py` (`sha256=af57bbb5438ce64f6dfd6ad4103cdf11b73fe99307b6549fefe7fecc1ebc9a5d`)
- **Results:** `runs_v3/research_round205_phaseB/results.json` (`sha256=b2e0febf43c63e987e33ed528ef681ac0071139fab8a798cf6a566a83f4626d6`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Deadline storm:** `12/12` concurrent contenders timed out in **`[50.13, 50.19] ms`** against a `50.0 ms` deadline.
- **Concurrent monotonic advance (`8 × 25`):** `final_version=26`, `corrupt=0`, `errors=0`, `retained=0`.
- **Strict eligibility & global IDs:** `clean_ids=[10, 20, 30]`, NaN / wrong length / duplicate / bool rejected.
- **Selective FP64 fallback:** `clear_mode="fp32"`, `near_mode="fp64_full"`, `tie_mode="fp64_full"`, all matching full FP64 ground truth.
- **Randomized benchmark (`57,638` docs, `n_queries=30`):** `0` mismatches, `v203_ms=4.260` vs `ap64_ms=21.223` (`4.98×` — *note:* this `ap64` arm casts the full matrix to FP64 before scoring and sorts `k=10` in Python; compare against Round 204's `~1.40×` NumPy-only `ap64` baseline for apples-to-apples).

## Phase C — Retrieval & Serving Validation (`research_round205_phaseC.py`, `2.129s`)

- **Script:** `research_round205_phaseC.py` (`sha256=4a4d89d7e041157a94acdfc80de5a94ec7f10b89b3a34b04ee387c55f0577b82`)
- **Results:** `runs_v3/research_round205_phaseC/results.json` (`sha256=153f9bf39aeccd66589ad7d633e1490110ff9048c5118a93de35c6e8b2d1e494`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **URI-safe `#` path provenance:** `serving#store 205/stage#205.sqlite` → `good_reason="ok"`, `spoof_reason="inner_store_provenance_mismatch"`, `ok=true`.
- **Dual-channel economics (`n_queries=30`):**
  - `57,638` docs: `0` mismatches, `v203_ms=3.960` vs `ap64_ms=20.040` (`5.06×`).
  - `100,000` docs: `0` mismatches, `v203_ms=6.990` vs `ap64_ms=34.138` (`4.88×`).
- **64,000-request frozen schedule accounting:** `stable_gen1` (`30,000/30,000`), `transition_1_to_2` (`3,900/4,000`, `100` refused), `stable_gen2` (`30,000/30,000`); `empty_rej=true`, `missing_phase_rej=true`, `dup_rej=true`, `ok=true`.

## Verification & Open Gates

- **Shared worker consistency:** All **3** Round 205 manifests (`phaseA`, `phaseB`, `phaseC`) report exact `worker_sha256=3dfbe76f46c69bddde86d7dfae8b5b3f7feba35b75d574d9f8debf78e3c3c9ee`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.553s`).
- **Open gates:**
  - Native Windows confirmation of the unified local-mutex + OS-file-lock deadline, `store#1` SQLite URI handling, and inner provenance rejection remains open for independent Round 206 verification.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
