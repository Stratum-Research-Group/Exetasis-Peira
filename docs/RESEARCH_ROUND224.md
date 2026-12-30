# Round 224 Research Results (Pre-Review Fix for R223 Part 2 `#8`)

- **Base commit:** `ca3afb999f08421935f0668ff6c095e5e886a401`
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round224_worker.py` (`sha256=33e50cc3275ba648254d3f4e9c135ec0957d770a96425183d236571656a64f73`) — frozen before Phase A completion.

## Phase A — `before_ckpt_replace` Intact-Predecessor Classification Fix (`research_round224_phaseA.py`, `20.172s`)

- **Script:** `research_round224_phaseA.py` (`sha256=4325f86164d7413a9f1694ffbf443699339a6f76fb66bb091aac1214592f8160`)
- **Results:** `runs_v3/research_round224_phaseA/results.json` (`sha256=4143075774d865bef4c49d14fd3baf4649acc1ee400c9e8f411379fd17229e3e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.528s`)

| Check | Result | Detail |
| --- | --- | --- |
| `500` genuine OS child exits (`os._exit(137)`) *(ZERO manual binding injection)* | **`500 / 500 PASS`** | `after_mem_replace`: `100/100`, **`before_ckpt_replace`: `100/100`** *(fixed from R223 Part 2 `0/100`)*, `before_ckpt_meta`: `100/100`, `after_idx_save`: `100/100`, `after_journal`: `100/100`. |
| Unrelated checkpoint corruption negative control | **`PASS`** | Flipped byte in `idx.npz` with pending intent present → `ok=false`, `reason="unrelated_checkpoint_corruption"`, `mutated=false`. |

## Open Gates
- Independent native Windows confirmation of Round 223 (`74dad83..ca3afb9`) and Round 224 Phase A (`round224_worker.py`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
