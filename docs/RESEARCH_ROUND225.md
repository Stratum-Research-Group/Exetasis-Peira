# Round 225 Research Results (Review Baseline `bf143b7`)

- **Base commit:** `f294f2d9f6ee8a54f834e08d96ec0546ba5f8618`
- **Review baseline:** `bf143b7` (Rounds 223–224 independently reviewed + 15 Round 225 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 226 review.
- **Frozen shared worker:** `round225_worker.py` (`sha256=b70ae4d698678deb6351513098b2cbe85475d892f45d501a545c26a43bf0a75b`) — frozen before Phase A completion. **DO NOT edit** so all Round 225 manifests share one SHA-256.

## Phase A — Fixes for Critical Findings `#2`–`#6` + `500/500` Genuine Exits (`research_round225_phaseA.py`, `13.836s`)

- **Script:** `research_round225_phaseA.py` (`sha256=12ce48263b427f81e073f0515c758db67e0e537ac741f8241807a3d1df97cfe3`)
- **Results:** `runs_v3/research_round225_phaseA/results.json` (`sha256=6c882155c89b9adea35bbb5c58469b47ccd8b74a5a7d9df2880e6973bad89e99`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.655s`)

| Finding (`bf143b7`) | Fix in `round225_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#2`/`#3` Cross-store writer blocking & leaked `os.replace` | Per-path refcounted `_dispatch_replace` registry — NO global lock held during I/O or paused hooks; `os.replace` always restored to `_ORIG_OS_REPLACE` at refcount 0 | **`PASS`** — Writer B on independent Store B committed in **`7.23 ms`** *(budget `150 ms`; down from `750 ms` timeout!)* while Writer A paused `600 ms` on Store A; `os_replace_restored=true`. |
| `#4` Truthful committed/failed write outcome | Lock-acquisition timeout strictly separated from post-commit sidecar write (post-commit timeout returns `ok=true, committed=true, mutated=true`) | **`PASS`** — lock timeout returns `ok=false, committed=false, mutated=false, journal=[1]`. |
| `#5` Predecessor `store_id` & `session_id` validation | `recover_and_reconcile_v225` requires non-empty exact match on `store_id` and `session_id` at `before_ckpt_replace` | **`PASS`** — both tampered `store_id` and `session_id` refused (`unrelated_checkpoint_corruption`, `mutated=false`). |
| `#6` Unified response oracle | `validate_response_oracle_v225` makes 64-hex `ckpt_sha256` mandatory, rejects bool/float `gen`/`mv`/`revs`, duplicate IDs, and non-empty refusals | **`PASS`** (`5 / 5` malformed controls rejected). |
| `#8` `500` genuine OS writer exits (`os._exit(137)`) | `unified_staged_worker_v225` + `recover_and_reconcile_v225` *(zero manual binding injection)* | **`500 / 500 PASS`** (`100/100` at every boundary: `after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`, `after_idx_save`, `after_journal`). |

## Open Gates
- `#1` single-lock inner reader refactor (eliminating the outer-check / inner-`query_coherent_snapshot_v213` lock release window without touching historical `round213_worker.py`).
- Remaining Round 225 research items (`#12` consolidation threshold between `64` and `128`, `#13` held-out `d_eff` prediction, `#14` four-arm comparison).
- Independent native Windows confirmation of `round225_worker.py`.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
