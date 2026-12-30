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

## Part 2 — `#12` Fine Consolidation Threshold, `#13` Held-Out `d_eff` Prediction & `#14` 4-Arm BEIR `nq` (`research_round225_part2_research.py`, `143.56s`)

- **Script:** `research_round225_part2_research.py` (`sha256=d2fec21f0594cf81813e178d2e57cbc4491be14348c798f5ca4a2a11bd8a3e07`)
- **Results:** `runs_v3/research_round225_part2_research/results.json` (`sha256=899f3fb54d903e52a4f75e4d3f02f7b7b96c6d962ac399586c66dcc3164ddfbc`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `250cc220c3d032325a806d3867804475772d3eda`

### `#14` Four-Arm BEIR `nq` Comparison (`50,000` docs, `3,452` queries, seeds `101..105`, MiniLM)

| Policy | Mean `nDCG@10` | Mean Active Loss | Max CP 95% Upper | Strict `1%` Gate | Mean Dormant Hit@10 |
| --- | --- | --- | --- | --- | --- |
| `active_only` (`p=10`) | `0.46624` | `0.0000%` | `0.1662%` | **`PASS`** | `0.000%` |
| `protected_p9` (`p=9`) | `0.84087` | `0.1720%` | `0.5662%` | **`PASS`** | `46.582%` |
| **`protected_p8` (`p=8`)** | **`0.87319`** *(98.76% of `p=0`)* | **`0.3436%`** | **`0.8972%`** | **`PASS`** | **`50.991%`** |
| `unrestricted` (`p=0`) | `0.88417` | `1.0974%` | `1.7371%` | **`FAIL`** | `53.673%` |

### `#12` Fine Consolidation Threshold (`k=64..128`, `2,000 × 384` real MiniLM)
- **First `k` with `medoid_mean_cosine ≥ 0.40`:** **`k = 80`** (`25.0×` compression, centroid `0.55828`, medoid `0.40629`; `k=72` is `0.39471`).

### `#13` Held-Out `d_eff` Prediction (`10` disjoint `5,000`-doc slices; `5` train / `5` held-out)
- Train fit: `slope = -0.001554`, `intercept = 0.712369`.
- **Held-out 5 slices:** `MAE = 0.004438`, **out-of-sample Pearson `r = -0.72039`**.

## Verification & Open Gates

- **Manifests & frozen worker:** Both Round 225 manifests (`phaseA`, `part2_research`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=b70ae4d698678deb6351513098b2cbe85475d892f45d501a545c26a43bf0a75b`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.655s`).
- **Open gates:**
  - `#1` single-lock inner reader refactor (eliminating the outer-check / inner-`query_coherent_snapshot_v213` lock release window without touching historical `round213_worker.py`).
  - Independent native Windows confirmation of `round225_worker.py` (`250cc22..HEAD`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
