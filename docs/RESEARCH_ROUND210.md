# Round 210 Research Results (Review Baseline `6941869`)

- **Base commit:** `f824cf3919f8d69b73066e5d1b4991379e1c2256`
- **Review baseline:** `6941869` (Round 210 15-item programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent native Windows verification.
- **Frozen shared worker:** `round210_worker.py` (`sha256=247bfc67e8f531b2b4b3b6f8ebc1bc97d25c4096de01618d6ae47288fbc166cb`) — frozen before Phase A execution.

## Phase A — Priority Critical Engineering (`research_round210_phaseA.py`, `0.075s`)

- **Script:** `research_round210_phaseA.py` (`sha256=4f4da4e8df07c8047eefd2408c71b04d69ab1d063b7166160d871d0b97b840db`)
- **Results:** `runs_v3/research_round210_phaseA/results.json` (`sha256=31618e307a95f14f8904bafb36df593332118ebe0f53afb98ba7e56bc7b98117`, `MANIFEST.sha256: OK`, `all_ok=true`)

| # | Priority Item | Fix in `round210_worker.py` | Verified Phase A Result |
| ---: | --- | --- | --- |
| 1 | Atomic snapshot consistency during publication | `query_atomic_snapshot_v210` holds the unified lock while capturing SQLite snapshot + exact raw checkpoint bytes (`np.load(io.BytesIO(raw_bytes))`) | **`mixed_gen_responses=0`**, `ok=true` |
| 2 | Mandatory cross-store checkpoint binding | SQLite `store_meta` and sidecar bind `store_id`, `session_id`, and `ckpt_sha256` | Bidirectional `store-A ↔ store-B` swaps refused both with and without external digest (`cross_store_checkpoint_mismatch` / `ckpt_digest_mismatch`), `comb=[]` |
| 3 | Idempotent publication & version ownership | `op_ledger_json` checked **before** version check/mutation | Identical retries (explicit `1`, auto `None`, next `2`) → `idempotent_replay=true`, `mutated=false`; conflicting payload → `idempotency_conflict` |
| 4 | Pending checkpoint intent recovery (`before_ckpt_meta`) | `recover_pending_intent_v210` reconciles verified `pending_ckpt_intents` against disk bytes before corruption refusal | First recovery `recovered=true` (`v2`), second `idempotent_noop=true`, unrelated corruption → `unrelated_checkpoint_corruption` |
| 7 | Strict types & current vs historical membership | Rejects bool/float `expected_gen`/`expected_mv`; `read_mode="current"` enforces `latest_mv` | `obs_cur_reason="obsolete_membership_version"`, `hist_reason=null`, all bool/float rejected |

## Phase B — Crash Matrix, 64k Lifecycle, 8-Process Race & Cached Norms (`research_round210_phaseB.py`, `34.562s`)

- **Script:** `research_round210_phaseB.py` (`sha256=d4d742059e09e606a6a17cc928d73108b08fbe1ede7c2e729291e3a6e99c2d0`)
- **Results:** `runs_v3/research_round210_phaseB/results.json` (`sha256=6f0909094b9de4bc090c32f2677d9a4fd89a7bfae3d7a877cb1804eeb93f0382`, `MANIFEST.sha256: OK`, `all_ok=false` due to genuine `#9` finding below)

| # | Investigation | Result |
| ---: | --- | --- |
| 5 | Missing journal reconstruction (`after_idx_save`) | **`journal=[1, 2]`**, conflicting payload → `idempotency_conflict`, `ok=true` |
| 6 | 500-trial `SIGKILL` crash matrix (`5 × 100`) | **`recovered="500/500"`**, `ok=true` |
| 8 | 64,000-request dynamic two-store lifecycle | **`served=64000`**, **`errors=0`**, `ok=true` |
| 9 | 8-process barrier race (`mp.Barrier(8)`) | **`winners=1`**, **defect found:** `db_ver=1`, `meta_ver=2` (`ok=false`) — when `unified_staged_worker_v186` returned `{'decision': 'awaiting_evidence', 'stages': 0}` on zero `Xa, Ya`, `unified_staged_worker_v210` still unconditionally advanced `.meta.json` without checking that `store_meta.ckpt_version` actually incremented |
| 10 | Physical-memory cache lifecycle (`1,000` lifetimes) | `retained=0`, `rss_delta_kb=256`, `ok=true` |
| 11 | Selective FP64 with cached `x_norms` (`57,638` docs, `n_queries=30`) | **`mismatches=0`**, **`median_ms=4.489`** (down from **`42.389 ms`**, **`9.44×` faster**), `mean_rows_converted=0.4`, `ok=true` |

## Verification & Open Gates

- **Shared worker consistency:** Both Round 210 manifests (`phaseA`, `phaseB`) report exact `worker_sha256=247bfc67e8f531b2b4b3b6f8ebc1bc97d25c4096de01618d6ae47288fbc166cb`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.621s`).
- **Open gates:**
  - **Defect to fix in Round 211:** `unified_staged_worker_v210` must check that `unified_staged_worker_v186` actually committed (`db_ver_after == new_ver`) before writing `.meta.json` or recording `op_ledger_json` (`awaiting_evidence` / non-commit returns must leave sidecar version unchanged).
  - Items `#12–#15` remain for Round 210 Phase C.
  - Native Windows confirmation of `round210_worker.py` remains open for independent review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
