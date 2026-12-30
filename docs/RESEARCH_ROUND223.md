# Round 223 Research Results (Review Baseline `3fd01b6`)

- **Base commit:** `2b070774276fa0f8f353346da76b779be64cc449`
- **Review baseline:** `3fd01b6` (Round 222 independently reviewed + 15 Round 223 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 224 review.
- **Frozen shared worker:** `round223_worker.py` (`sha256=aa4e4144873b13987105a53e7ac1b0a06932342920e0cf7a9277b25aceb76918`) — frozen before Phase A completion. **DO NOT edit** so all Round 223 manifests share one SHA-256.

## Phase A — All Six Critical Fixes `#1`–`#6` (`research_round223_phaseA.py`, `2.186s`)

- **Script:** `research_round223_phaseA.py` (`sha256=9233201c3acea2aa0b5b26df7d0ca759a79de30ec54749e9ccb9769dac580125`)
- **Results:** `runs_v3/research_round223_phaseA/results.json` (`sha256=35b4fc61bbe2c442c8c0ca7e798b03fbdd1ad30ad204b6622882c495b530ceca`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.657s`)

| Finding (`3fd01b6`) | Fix in `round223_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Unintegrated generation binding in actual staged writer | `unified_staged_worker_v223` intercepts `ck_p` replacement and persists `record_op_generation_binding_v223` strictly **before** `os.replace` | **`4 / 4 PASS`** (`gen_2, 5, 20, 100`: zero manual fixture injection; `rec1=true`, `rec2_noop=true`, exact `[1..g]`) |
| `#2` Mutable / non-contiguous generation binding | `record_op_generation_binding_v223` uses `BEGIN IMMEDIATE`, enforces `pred_gen == intended_gen - 1`, refuses rewrites with differing `op_sha`/`ckpt_sha256`, refuses rebinding same `op_id` to another generation | **`PASS`** (`non_contiguous_pred_gen`, `immutable_generation_binding_conflict`, `op_already_bound_to_other_generation`, identical rewrite → `idempotent_noop=true`) |
| `#3` Stale pre-recovery revisions | `AuthBoundCompactCacheV223.query_atomic_coherent_snapshot_v223` checks under the lock for `pending_ckpt_intents` OR `pending`/`pending_apply` proposals before serving | **`PASS`** (`incomplete_publication_pending_proposal`, `ids=[]`; clean committed read passes `validate_response_oracle_v223`) |
| `#4` Bare `os.replace` on Windows (`WinError 5`) | Bounded exponential backoff retry on `PermissionError` integrated directly into `unified_staged_worker_v223` checkpoint replacement | **`PASS`** (transient sharing violation retried & succeeded on `attempts=3`, `ckpt_version=2`) |
| `#5` Unhandled reader mutex deadline | Catches `TimeoutError` from `cross_process_and_local_lock_deadline_v206` and returns normalized empty refusal | **`PASS`** (`ok=false`, `reason="lock_timeout"`, `ids=[]`) |
| `#6` Incomplete response oracle | `validate_response_oracle_v223` enforces strict non-bool/non-float ints, 64-hex `ckpt_sha256`, no duplicate IDs, empty refusals | **`PASS`** (`5 / 5` malformed controls rejected) |

## Part 2 — `#7`–`#10` Multi-Pending, 500 Genuine Exits, Write-Heavy Restart Soak & `ENOSPC` (`research_round223_part2_durability.py`, `26.374s`)

- **Script:** `research_round223_part2_durability.py` (`sha256=bfff43e82c2657858db10e652181216833a96445452d55a078a567e68d128ea2`)
- **Results:** `runs_v3/research_round223_part2_durability/results.json` (`sha256=8d30daee2c4f84bb603c691a0f29ea9aa883ad1ab7240987998529605f3751d0`, `MANIFEST.sha256: OK`, `all_ok=false` — **honest finding preserved**)
- **Base commit:** `74dad83c2429314cf1fb80a1c4f05b9ec33dc489`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#7` Multi-pending queue | **`PASS`** | `2`, `4`, `8`, `16` pending ops: all return `predecessor_intact=true, requires_retry=true, mutated=false`. |
| `#8` 500 genuine OS writer exits *(ZERO manual binding injection!)* | **`400 / 500`** | `after_mem_replace`: **`100/100`**, `before_ckpt_meta`: **`100/100`**, **`after_idx_save`: `100/100`**, `after_journal`: **`100/100`**, **`before_ckpt_replace`: `0/100`**. |
| `#9` Write-heavy 2k soak + 5 real subprocess restarts | **`PASS`** | `2,000` ops (`307` writes → **`308` contiguous gens**, `207` retries, `35` revokes, `34` reinstates, `49` migrations, `1,368` oracle-verified reads), **`5/5` real OS process restarts**, **`0` disclosures**, **`0` errors**. |
| `#10` `ENOSPC` fault injection | **`PASS`** | `caught_enospc=true`, `v1_intact=true`, `restored_write_ok=true`. |

> **Honest self-caught finding (`#8` `before_ckpt_replace`, `0/100`):** At `before_ckpt_replace`, `pending_ckpt_intents` is already inserted for gen `2` while `idx.npz` still holds the intact predecessor gen `1`. `recover_and_reconcile_v223` checks `next_sha == actual_sha` and falls through to `unrelated_checkpoint_corruption` instead of recognizing intact predecessor `actual_sha == store_meta.ckpt_sha256` (so returning `predecessor_intact=true, requires_retry=true` without mutating). Because `round223_worker.py` (`aa4e4144873b...`) is frozen, this real finding is preserved verbatim (`all_ok=false`) for Round 224.

## Part 3 — `#12` Consolidation Frontier & `#14` 3-Way BEIR `nq` Comparison (`research_round223_part3_nq_consol.py`, `93.86s`)

- **Script:** `research_round223_part3_nq_consol.py` (`sha256=c497cf20c40e3405c3652afefc640937053c1d199e87a902d361bcfbed40c8d3`)
- **Results:** `runs_v3/research_round223_part3_nq_consol/results.json` (`sha256=644bf8f7d6c41a51df77a0b81bec0866024c4f3ff977283eb9d7a6e6420501f5`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `aafdac8ac8f9d5a47491065aa08fc82580afe990`

### `#14` 3-Way BEIR `nq` Comparison (`50,000` docs, `3,452` queries, seeds `101..105`, MiniLM)

| Policy | Mean `nDCG@10` | Mean Active Loss | Max CP 95% Upper | Strict `1%` Gate | Mean Dormant Hit@10 |
| --- | --- | --- | --- | --- | --- |
| `active_only` (`p=10`) | `0.46624` | `0.0000%` | — | — | `0.000%` |
| `protected_p9` (`p=9`) | **`0.84087`** | **`0.1720%`** | **`0.5662%`** | **`PASS`** | **`46.582%`** |
| `unrestricted_eligible` (`p=0`) | `0.88417` | `1.0974%` | `1.7371%` | **`FAIL`** | `53.673%` |

- **Isolation of protected `p=9` contribution:** Relative to unrestricted global top-10, `p=9` sacrifices `0.04330` `nDCG@10` in exchange for **`-0.9253 pp` lower mean active loss** and a **`3.07×` lower worst-case upper bound** (`1.7371% → 0.5662%`), turning a **failed** strict `1%` non-regression gate into a **pass**.

### `#12` Consolidation Fidelity Frontier (`2,000 × 384` real MiniLM)

| Clusters `k` | Compression | Centroid Mean Cosine | Medoid Mean Cosine | Medoid `≥ 0.40` |
| --- | --- | --- | --- | --- |
| `32` | `62.50×` | `0.50079` | `0.35185` | `False` |
| `64` | `31.25×` | `0.54286` | `0.38814` | `False` *(reproduces R222 Part 9)* |
| **`128`** | **`15.62×`** | **`0.58599`** | **`0.43926`** | **`True` (crossing point)** |
| `256` | `7.81×` | `0.64739` | `0.50775` | `True` |
| `512` | `3.91×` | `0.72839` | `0.59993` | `True` |

## Part 4 — `#11` GPU Scaling, `#13` `d_eff` vs Interference & `#15` Matched Summary (`research_round223_part4_scale_predict.py`, `3.981s`)

- **Script:** `research_round223_part4_scale_predict.py` (`sha256=0b01c7607568289c67c3bca7cf69ddc49e3e1c4860ff79a595a9972fabe1e6e4`)
- **Results:** `runs_v3/research_round223_part4_scale_predict/results.json` (`sha256=bb83baa77681dff6fe982d3ec0b9098a1f5b7cca45585118eea8f4082cc68778`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `5739738a4c47c10831206a0ed78f7800233e17e4`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#11` GPU FP32 scaling (RTX 5060 Ti) | **`PASS`** | `100k` real MiniLM: **`2.7398 ms`** (`p95=3.0166 ms`, `146.48 MiB`); `250k` (`150k` synth): **`3.3203 ms`** (`p95=3.4736 ms`, `366.21 MiB`); `500k` (`400k` synth): **`5.0753 ms`** (`p95=5.8083 ms`, `732.42 MiB`). |
| `#13` `d_eff` vs cross-domain interference (`5` × `10k` MiniLM domains) | **`PASS`** | `d_eff` range `92.143–93.184` vs `mean_max_cross_cos` `0.58475–0.60263` → Pearson **`r = -0.88406`** (higher effective dimension predicts lower cross-domain interference). |
| `#15` Matched ablation & baseline summary | **`PASS`** | Consolidated verified `nq` 3-way (`Part 3`) + CPU/GPU FP32/FP16 baseline efficiency (`R222 Part 15`). |

## Verification & Open Gates

- **Manifests & frozen worker:** All **4** Round 223 manifests (`phaseA`, `part2_durability`, `part3_nq_consol`, `part4_scale_predict`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=aa4e4144873b13987105a53e7ac1b0a06932342920e0cf7a9277b25aceb76918`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.657s`).
- **Round 223 completion:** **15 / 15** directions executed and verified on Linux (with honest `all_ok=false` on Part 2 `#8` `before_ckpt_replace`: `400/500`, `after_idx_save=100/100`).
- **Open gates:**
  - Fix `before_ckpt_replace` intact-predecessor classification (`#8` `0/100`) in Round 224.
  - Independent Round 224 review (including native Windows confirmation of `round223_worker.py` across all 4 Round 223 commits starting at `74dad83`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
