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

## Phase C — Prereg Audit, Utility Frontier, Synthesis & 1,000/1,000 Serving (`research_round210_phaseC.py`, `16.428s`)

- **Script:** `research_round210_phaseC.py` (`sha256=b342501ad8e51cdb3e0ba24d88ce92353aadecd288d95256fba529171e9ccb85`)
- **Prereg:** `runs_v3/research_round210_phaseC/prereg_round210.json` (`sha256=d88e1a1a65b52b37466cd37c0a70050ac2a72689ac27bd45002c5ce747f7f104`, `MANIFEST.sha256: OK`)
- **Results:** `runs_v3/research_round210_phaseC/results.json` (`sha256=286465c5ae5bbb66ab38a296d3f367066a0ae7eabe26fb5cbfdea0fecc9f3ebb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#12` Exhausted-dataset audit:** Explicitly lists all **7** cached local BEIR collections as exhausted (`fiqa`, `nfcorpus`, `scifact`, `trec-covid`, `arguana`, `scidocs`, `quora[0:10000]`); fresh untouched external collection download/scoring remains an explicit open gate.
- **`#13` $\Delta U_p(w) = w\,\Delta H_D - \Delta L_A$ frontier:** Reproduces the exact Quora 523k phase transition (`p9` at `w≤0.025` → `p8` at `w=0.05` → `p7` at `w=0.10–0.25` → `global_p0` at `w≥0.50`) and `scidocs_25k` (`p9` only feasible policy).
- **`#14` Mathematical synthesis:** Cross-references Round 204 paired Quora zero-gain proof and Round 208 natural nested expansion (`250k→523k`: `global +2049/−73`, `p9 +1851/−146`) by exact SHA-256.
- **`#15` 1,000/1,000 validated serving economics:**
  - `57,638` docs: `0/1000` mismatches, `p50=3.669 ms`, `p95=4.371 ms`, `p99=4.778 ms`.
  - `100,000` docs: `0/1000` mismatches, `p50=6.474 ms`, `p95=7.562 ms`, `p99=8.646 ms`.
  - `1,000` live end-to-end `query_atomic_snapshot_v210` requests: `errors=0`, `p50=0.416 ms`, `p95=0.480 ms`, `p99=0.561 ms`.

## Verification & Open Gates

- **Shared worker consistency:** All **3** Round 210 manifests (`phaseA`, `phaseB`, `phaseC`) report exact `worker_sha256=247bfc67e8f531b2b4b3b6f8ebc1bc97d25c4096de01618d6ae47288fbc166cb`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.535s`).
- **Open gates:**
  - **Defect to fix in Round 211:** `unified_staged_worker_v210` must check that `unified_staged_worker_v186` actually committed (`db_ver_after == new_ver`) before writing `.meta.json` or recording `op_ledger_json` (`awaiting_evidence` / non-commit returns must leave sidecar version unchanged).
  - **Untouched external dataset (`#12`):** All 7 cached local BEIR collections are exhausted.
  - Native Windows confirmation of `round210_worker.py` remains open for independent review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
