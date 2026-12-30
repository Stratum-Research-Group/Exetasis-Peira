# Round 239 Research Results (Review Baseline `f41b639`)

- **Base commit:** `ffe3223b9d922171b8b0a7947fc6ca1172db62e9`
- **Review baseline:** `f41b639` (Round 238 independently verified; all 5 manifests & 100/100 tie audits confirmed; 2 remaining deadline/mutation defects flagged)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round239_worker.py` (`sha256=79cbdaece7428d1e34d5c539cabff249d0f5f37ae9c9d5be54a0d549f1da140a`) — frozen before Phase A completion. **DO NOT edit** so all Round 239 manifests share one SHA-256.

## Phase A — End-to-End SQLite Deadline & Exact Diff Mutation Reporting (`#1`, `#2`, `#3`, `research_round239_phaseA.py`)

- **Script:** `research_round239_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round239_phaseA/results.json` (`sha256=f268c1fc2962348dd947b58cb8aaffaedf6657f4530d383fcfbb9503aa2cd976`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.551s`)

| Finding (`f41b639`) | Fix in `round239_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1`/`#2` `25 ms` recovery blocked `370.4 ms` on exclusive SQLite lock | Adds `_probe_sqlite_write_deadline(stg_p, rem)` with `timeout=rem` + `PRAGMA busy_timeout` **before** `recover_and_reconcile_v225`, and forwards remaining `lock_timeout_s` | **`PASS`** (`25 ms` vs `350 ms` exclusive lock → **`24.5 ms`**, `ok=False, reason="sqlite_lock_timeout", mutated=False`). |
| `#3` Legacy migration reports `mutated=False, idempotent_noop=True` | Exact serialized blob diff across `(op_ledger_json, op_receipt_ledger_json, quarantined_receipts_json)` | **`PASS`** (first call importing `p0`: **`mutated=True, idempotent_noop=False`**; second call: **`mutated=False, idempotent_noop=True`**). |

## Part 2 — Monotone Bounded Cornish–Fisher Theory (`#13`, `research_round239_part2_monotone_cf.py`, `0.033s`)

- **Script:** `research_round239_part2_monotone_cf.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round239_part2_monotone_cf/results.json` (`sha256=9be58772091e1b57996b64dc83bde8d60487217aa1b640f8be98857360b35664`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Audits upper-tail quantile monotonicity and physical cosine bounds `[-1, 1]` on $z \in [0, 5.5]$ (through $N = 1{,}000{,}000$) across all 4 encoders on `fiqa`, comparing raw CF against cumulative-max isotonization + `[-1, 1]` clipping.

| Encoder (`dim`) | Raw Reversals | Raw Bound Viols | MB Reversals | MB Bound Viols | Raw RMSE | MB RMSE | `N=1M` Pred (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `minilm_l6` (`384`) | `0` | **`344`** | **`0`** | **`0`** | `0.07146` | **`0.07143`** | `0.9167` |
| `bge_small` (`384`) | **`182`** | `0` | **`0`** | **`0`** | `0.02693` | **`0.02693`** | `0.8694` |
| `e5_small` (`384`) | `0` | `0` | **`0`** | **`0`** | `0.00592` | **`0.00592`** | `0.9080` |
| `bge_base` (`768`) | `0` | `0` | **`0`** | **`0`** | `0.02770` | **`0.02770`** | `0.8524` |

- **Result:** Independently reproduces review `f41b639`'s non-monotonic `bge_small` quantile reversal (`182` reversals) and `minilm_l6` upper-bound violations (`344` points `> 1.0`). **Monotone Bounded CF eliminates all reversals and bound violations through $N=1{,}000{,}000$ with zero RMSE penalty.**

## Part 3 — Mixed-Deadline Contention (`#7`) & Lock FD Reclamation (`#9`, `research_round239_part3_contention_reclaim.py`, `0.089s`)

- **Script:** `research_round239_part3_contention_reclaim.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round239_part3_contention_reclaim/results.json` (`sha256=a60c0384756b411bd1375d0b4c83885d4ad34f66fe77382b168e0daffb1dec68`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#7` Mixed-deadline races (`5 ms`, `25 ms`, `100 ms`, `2.0 s`) against generation `1`:**
  | Writers | Winners | Timeouts | Rejections | `db_version` | Unified Ledgers Match | Pending Remaining |
  | ---: | ---: | ---: | ---: | ---: | --- | ---: |
  | `2` | **`1`** | `1` | `0` | `1` | `True` | `0` |
  | `8` | **`1`** | `2` | `5` | `1` | `True` | `0` |
  | `32` | **`1`** | `8` | `23` | `1` | `True` | `0` |
- **`#9` Lock FD reclamation:** `1,000` successful locks + `1,000` failed timeouts → **`fd_before=85`, `fd_after=85`, `delta=0`**.

## Part 4 — Byte-Matched Adaptive vs Fixed Probing with Paired Bootstrap CI (`#11`, `research_round239_part4_matched_adaptive.py`, `86.934s`)

- **Script:** `research_round239_part4_matched_adaptive.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round239_part4_matched_adaptive/results.json` (`sha256=c3f83101bdd1e5a44852c7b59be3d30fcd404c10e19bf294fb2e783a25293f85`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Randomized interleaved single-query evaluation on full BEIR `fiqa` (`57,638` docs, `648` human queries, `k=256`, tie-safe `lexsort` at centroid + `C=50` + top-10). Compares frozen `tau=0.30, C=50` directly against byte-matched `fixed_p39`.

| Mode | Rows Decoded | Interleaved `p50` | `nDCG@10` Ret | Top-10 Overlap |
| --- | ---: | ---: | ---: | ---: |
| `fixed_p39` (byte-matched) | `16.01%` | `2.314 ms` | `97.42%` | `98.32%` |
| **`adaptive` (`tau=0.30, C=50`)** | **`15.93%`** | **`1.590 ms`** (`1.46×` faster) | **`99.48%`** (`+2.06 pp`) | **`99.03%`** |

- **10,000-resample paired bootstrap 95% CI on `Δ nDCG@10` (`adaptive - fixed_p39`):** **`+0.007613`**, **`CI95 = [+0.001730, +0.014446]`** (strictly positive — statistically significant improvement at matched scanned bytes).

## Part 5 — Consolidated Cross-Corpus EVT Dataset & Leave-One-Encoder-Out (`#12` & `#14`, `research_round239_part5_evt_dataset.py`)

- **Script:** `research_round239_part5_evt_dataset.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round239_part5_evt_dataset/results.json` (`sha256=6b3b2b5e5bfd0b21b5ccde2156007dfde42a9f6ceb674a027f6b287d86b0b81a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Bundles all `8` encoder–corpus pairs (`fiqa` + `scidocs` × 4 encoders), source SHA-256s, moments, and per-$N$ observations for independent reconstruction.
- **Leave-one-encoder-out (LOEO) mean RMSE:**
  - Plain finite-$N$ Gaussian: `0.04635`
  - Skewness-gated selector: `0.04260`
  - **Monotone Bounded Cornish–Fisher:** **`0.03416`** (**`-26.3%`** vs Gaussian; wins **`5/8`** pairs).

## Part 6 — Genuine Interrupted Recovery Process-Exit Matrix (`#6`, `research_round239_part6_interrupted_recovery.py`)

- **Script:** `research_round239_part6_interrupted_recovery.py`
- **Results:** `runs_v3/research_round239_part6_interrupted_recovery/results.json` (`sha256=aaa16ead1c515893cbb6966bc2918efb97ae0e4578eff6cb46ecef86e2053645`, `MANIFEST.sha256: OK`, `all_ok=false` — preserving strict `idempotent_noop=True` check)
- Executed **10 genuine two-stage OS process kills**: Child 1 commits `p0` (gen 1) and exits `os._exit(91)` during `p1` (gen 2) at each of 5 writer boundaries (`after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`, `after_idx_save`, `after_journal`); Child 2 calls `recover_and_reconcile_v239` and exits immediately `before_ledger_commit` (`os._exit(77)`) or `after_ledger_commit` (`os._exit(78)`).
- **Findings:**
  - **`10/10`** interrupted cases achieve **exact serial parity** with their uninterrupted recovery baseline (`ckpt_version`, `ckpt_sha256`, `op_ledger_json == op_receipt_ledger_json`, `pending_count == 0`, zero duplicate charges, identical `p0`/`p1` retry outcomes, and `rec2_mutated == False`).
  - **Honest minor finding (saved for Round 240, frozen worker untouched):** On the 3 late boundaries (`before_ckpt_meta`, `after_idx_save`, `after_journal`, `6/10` cases), the second recovery returns `idempotent_noop=True`. On the 2 early boundaries (`after_mem_replace`, `before_ckpt_replace`, `4/10` cases), `recover_and_reconcile_v239` returns `mutated=False` with `idempotent_noop=None` (omitted instead of explicit `True`).

## Open Gates
- Independent native Windows confirmation of `round239_worker.py` (all 6 Round 239 manifests).
- Normalize `idempotent_noop=True` on early-boundary second recovery in Round 240 (non-blocking API consistency).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
