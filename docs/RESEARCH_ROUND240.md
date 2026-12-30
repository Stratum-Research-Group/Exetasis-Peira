# Research Round 240

- **Review baseline:** `9652adc` (independent native Windows review of Round 239 through `3030c23`)
- **Frozen worker:** `round240_worker.py` (`sha256=b0de191a0dfba688f76f56b87f1d9672df13d063c788d40608a793dea9065235`) — **immutable after Phase A**

## Phase A — End-to-End SQLite Deadlines, Normalized Recovery Semantics & Partial Mutation Reporting (`#1`, `#2`, `#3`, `#4`)

- **Script:** `research_round240_phaseA.py`
- **Results:** `runs_v3/research_round240_phaseA/results.json` (`sha256=3b1779039ecb66983895767e9b5232907297c35bb548b965d2447893965df4ff`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Root-cause fixes in `round240_worker.py`:**
  1. **`#1/#2` End-to-end single absolute deadline:** Replaced delegation to unbounded `recover_and_reconcile_v225` with direct `_recover_core_v240` propagating one monotonic `deadline` to every `sqlite3.connect(timeout=rem)`, `PRAGMA busy_timeout`, `BEGIN IMMEDIATE`, journal read/write, sidecar write, and ledger sync.
     - Post-preflight exclusive SQLite lock (`_after_lock_hook`, `350 ms` hold) vs `25 ms` deadline: **`25.1 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False, requires_retry=True`, previously `375 ms`).
     - Already-held exclusive SQLite lock (`350 ms` hold) vs `25 ms` deadline: **`24.6 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`).
  2. **`#3` Normalized recovery response semantics:** Every `ok=True` response explicitly populates `mutated` (`bool`), `idempotent_noop` (`bool`), `requires_retry` (`bool`), `pending_op_id`, and `outcome` (`recovered` / `reconciled` / `predecessor_intact_retry` / `unchanged`).
     - Legacy Round 234 migration: 1st call `mutated=True, idempotent_noop=False`; 2nd call `mutated=False, idempotent_noop=True`.
     - Strict 5×2 genuine OS process-exit (`os._exit`) interrupted recovery matrix: **`10/10`** strict passes with exact baseline parity across `ckpt_version`, `ckpt_sha256`, `op_ledger == op_receipt_ledger`, zero duplicate charges, and explicit `idempotent_noop=True` on second recovery (with `requires_retry=True, pending_count=1 -> 0` on `after_mem_replace`/`before_ckpt_replace` and `requires_retry=False, pending_count=0` on the 3 late boundaries).
  3. **`#4` Partial durable mutation reporting:** Recovery mutating at `after_journal` followed by simulated ledger-sync `sqlite_lock_timeout` returns `ok=False, mutated=True, idempotent_noop=False, requires_retry=True, outcome=pending`.

## Part 2 — Complete `scidocs` Moments & Identical Monotone Bounded Cornish–Fisher Replication (`#12`, `#13`, `research_round240_part2_scidocs_mbcf.py`)

- **Script:** `research_round240_part2_scidocs_mbcf.py`
- **Results:** `runs_v3/research_round240_part2_scidocs_mbcf/results.json` (`sha256=bbe2fd04b473d965264d948f8c122c523a581ceff65ff61e77ea1169fa797c82`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Computes and publishes **full** `scidocs` moments (`mu_cos`, `sigma_cos`, `skewness`, `excess_kurtosis`) for all 4 encoders on the deterministic 2,000-doc sample (`r237_p2_cos_moments` from `r235_scidocs_10k`), plus every per-$N$ observation and prediction across all 8 encoder–corpus pairs using the **identical** implementation:
  - Pooled mean RMSE: `gaussian=0.046347`, `cf_raw=0.034170`, `cf_clipped=0.034140`, **`cf_monotone_bounded=0.034140`** (`-26.3%` vs Gaussian; wins **`5/8`** pairs; **`0`** tail reversals or cosine-bound violations through $N=10^6$).
  - Separating clipping vs monotonicity: clipping (`[-1, 1]`) lowers RMSE on high-skew `minilm_l6` (`fiqa`: `0.07146→0.07143`; `scidocs`: `0.08184→0.08162`); isotonization removes upper-tail reversals through $N=10^6$ with **zero RMSE penalty**.

## Part 3 — Calibration-Split Physical Byte-Matched Adaptive Probing (`#11`, `research_round240_part3_cal_byte_matched.py`)

- **Script:** `research_round240_part3_cal_byte_matched.py`
- **Results:** `runs_v3/research_round240_part3_cal_byte_matched/results.json` (`sha256=e610f71d2abd216f6d9b146d6c870626efb77c1e8991b7b2ba1716804f50a578`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Deterministic 50/50 split of BEIR `fiqa` test queries (`324` calibration / `324` untouched held-out eval); direct physical byte accounting (`cents + ivf_ids + sq4_codes + sq4_scales + fp32_rerank`).
- Calibration selected `fixed_p=40` (`2.361 MB` vs adaptive target `2.353 MB`).
- **Held-out evaluation (`324` untouched queries, randomized interleaved):**
  - `adaptive (tau=0.30, C=50)`: `2.266 MB`/q (`-4.8%`), `15.74%` decoded, `p50=1.656 ms` (**`1.56×` faster**), `p99=10.886 ms`, `99.27%` `nDCG@10` ret, `99.20%` overlap.
  - `fixed_p40`: `2.380 MB`/q, `16.74%` decoded, `p50=2.581 ms`, **`p99=3.707 ms`**, `99.09%` `nDCG@10` ret, `98.49%` overlap.
  - Paired $\Delta\text{nDCG@10}$ (`adaptive - fixed_p40`): **`+0.000666`**, **`CI95=[-0.003180, +0.005638]`** (includes zero — honest qualification of Round 239's in-sample `fixed_p39` gap). Adaptive delivers fewer bytes and faster median latency at matched quality, with higher tail latency (`p99`) on hard queries.

## Part 4 — Unseen-Corpus Zero-Parameter EVT Model Selection (`#14`, `research_round240_part4_unseen_evt.py`)

- **Script:** `research_round240_part4_unseen_evt.py`
- **Results:** `runs_v3/research_round240_part4_unseen_evt/results.json` (`sha256=4e77b8b2a6108374a8c2031c038f0b8d84a8b8316e1cdffe0bdc97d7c8d76ec5`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Honest unseen-corpus evaluation on full BEIR `nfcorpus` (`3,633` biomedical docs × 4 encoders, disjoint 128-query draws at $N\in\{250,500,1000,2000\}$):
  - Mean RMSE: **`gaussian=0.027279`** (best), `cf_raw=0.030907`, `cf_clipped=0.030886`, `cf_monotone_bounded=0.030886` (`0` tail violations), `skew_gated=0.031567`.
  - MB-CF wins **`2/4`** encoders on `nfcorpus` (`bge_small`: `0.03286→0.02900`, `bge_base`: `0.03687→0.03140`), bringing the 3-corpus total to **`7/12`**.
  - Paired $\Delta|\text{err}|$ (`MB-CF - Gaussian`): **`+0.004566`**, **`CI95=[-0.001353, +0.012025]`** (includes zero; point estimate favors plain finite-$N$ Gaussian).
  - **Scientific conclusion:** Confirms review `9652adc`'s caution — Cornish–Fisher is **not** a universal replacement for finite-$N$ Gaussian on unseen domains; the skewness-gated rule (`|g1| > 0.25`) also fails to generalize on `nfcorpus`.

## Part 5 — Concurrent Recovery–Publication & 10k Lock / Multi-Process Resource Reclamation (`#5`, `#9`, `research_round240_part5_concurrent_reclaim.py`)

- **Script:** `research_round240_part5_concurrent_reclaim.py`
- **Results:** `runs_v3/research_round240_part5_concurrent_reclaim/results.json` (`sha256=2039e3160507054d873b4334bd08557260847cda99d450ad953475ef1d223b43`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#5` Concurrent recovery & publication:** After `after_journal` crash on `p1` (gen 2), concurrent writer commits `p2` (gen 3) between `_recover_core_v240` and receipt sync → coherent `ckpt_version=3`, `op_ledger == op_receipt_ledger == ['p0', 'p1', 'p2']`, `pending_count=0`, zero lost writes.
- **`#9` Resource reclamation:** `10,000` lock lifetimes (`5,000` successful + `5,000` timed-out) → **`fd_delta=0`**.
- **`#9` Multi-process races (`2`, `8`, `32` independent OS processes racing gen 1):** exactly `1` winner each, matching ledgers, `pending_count=0`.

## Open Gates
- Independent native Windows confirmation of `round240_worker.py` (`b0de191a0dfb...`) across all 5 Round 240 manifests (`phaseA`, `part2_scidocs_mbcf`, `part3_cal_byte_matched`, `part4_unseen_evt`, `part5_concurrent_reclaim`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
