# Research Round 241

- **Review baseline:** `c6f7b0c` (independent native Windows review of Round 240 through `fdb24c2`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — **immutable after Phase A**

## Phase A — Journal Deadlines, Pre-Commit Enforcement & Generation-Consistent Responses (`#1`, `#2`, `#4`, `#5`)

- **Script:** `research_round241_phaseA.py`
- **Results:** `runs_v3/research_round241_phaseA/results.json` (`sha256=3d9e45ed40538d435e1573f6e3575c9e04ceba45a25b90faf55994465ab2f6db`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Root-cause fixes in `round241_worker.py`:**
  1. **`#1` Publication journal deadlines:** Replaced bare `sqlite3.connect(pub_p)` inside journal validation and append with `_validate_journal_deadline_v241` and `_write_canonical_journal_row_deadline_v241`, propagating the single absolute `deadline`.
     - `pub.db` `BEGIN EXCLUSIVE` (`350 ms` hold) vs `25 ms` deadline: **`24.7 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`, eliminated `375 ms` overrun).
     - Post-preflight `stg.db` lock (`350 ms` hold) vs `25 ms` deadline: **`25.0 ms`** (`ok=False, reason=sqlite_lock_timeout, mutated=False`).
  2. **`#2` Pre-commit deadline enforcement:** Added `_ensure_before_commit(deadline, stage)` immediately before every `COMMIT` (journal append, recovery commit, receipt sync commit).
     - Expired dirty legacy Round 234 migration rolled back cleanly (`ok=False, reason=sqlite_lock_timeout, mutated=False, ledger_keys_after_rollback=[]`); subsequent uncontended migration succeeded (`mutated=True`, then `idempotent_noop=True`).
  3. **`#4` Generation-consistent responses:** `reconcile_and_isolate_receipts_v241` reads and returns `(ckpt_version, ckpt_sha256)` in the same SQLite transaction.
     - Concurrent advance `gen 2 → gen 3` between recovery and receipt sync returns **`ckpt_version=3`**, `recovered_ckpt_version=2`, `concurrent_advance=True`, matching ledgers `['p0', 'p1', 'p2']`.

## Part 2 — Distribution-Adaptive EVT Geometry Selector (`#14`, `research_round241_part2_evt_geometry_selector.py`)

- **Script:** `research_round241_part2_evt_geometry_selector.py`
- **Results:** `runs_v3/research_round241_part2_evt_geometry_selector/results.json` (`sha256=4c638e6abcef737beb3fc08bfa713e66c5881f27361855d2d264055fdb13b960`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Across all **12 complete encoder–corpus pairs** (`fiqa`, `scidocs`, `nfcorpus` × 4 encoders; MB-CF wins `7/12`):
  - Strongest univariate correlations with MB-CF advantage (`rmse_G - rmse_MB`): `|excess_kurtosis|` (`r=+0.33816`), `eff_dim_proxy = 1/(μ²+σ²)` (`r=+0.20194`), `skewness` (`r=-0.21878`).
  - **Leave-One-Encoder-Out (LOEO, 4 folds):** `ridge_g1_g2_effd` achieves **`0.030376`** RMSE (**`75.0%`** accuracy), beating both `always_mbcf` (`0.033055`) and `always_gaussian` (`0.039991`, **`-24.0%`**; oracle `0.027135`).
  - **Leave-One-Corpus-Out (LOCO, 3 folds):** `ridge_g1_g2_effd` achieves `0.039859` (`41.67%` acc) — corpus shift dominates with only `n=3` corpora.

## Part 3 — Tail-Constrained Adaptive Retrieval Cap Sweep (`#11`, `research_round241_part3_tail_capped_adaptive.py`)

- **Script:** `research_round241_part3_tail_capped_adaptive.py`
- **Results:** `runs_v3/research_round241_part3_tail_capped_adaptive/results.json` (`sha256=9544024e21316c5435ff4b5c6dbfd26a63097baf455e33ab1a139535f9fd9643`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Swept `p_max ∈ {48, 56, 64, 80, 96, 128, 160}` on full BEIR `fiqa` (`57,638` docs, `648` queries, frozen `τ=0.30, C=50`):
  - **`adaptive_cap80` (Pareto winner):** **`2.144 MB`** (`-10.3%` vs `fixed_p40`, `-10.4%` vs `cap160`), `14.67%` decoded, `p50=1.690 ms` (**`1.46×` faster** than `fixed_p40`), **`p99=5.166 ms`** (**`1.88×` lower** than `cap160`'s `9.731 ms`), **`99.64%` `nDCG@10` ret** (**zero loss** vs `cap160`), `98.77%` overlap.
  - `adaptive_cap64`: `2.029 MB` (`-15.1%`), `p50=1.705 ms`, `p99=4.947 ms`, `99.27%` `nDCG@10` ret.
  - `adaptive_cap48`: `1.869 MB` (`-21.8%`), `p50=1.753 ms`, `p99=3.921 ms` (vs `fixed_p40`'s `3.475 ms`), `98.92%` `nDCG@10` ret (matches `fixed_p40`).

## Part 4 — Timeout Distributions & Dirty-Transaction Crash Recovery (`#3`, `#6`, `research_round241_part4_timeouts_dirty_crash.py`)

- **Script:** `research_round241_part4_timeouts_dirty_crash.py`
- **Results:** `runs_v3/research_round241_part4_timeouts_dirty_crash/results.json` (`sha256=8ae74ba1a025bffe0b5aff975d30e83dd4c32002b9bf0e4c5ef7c44f5b32cb1d`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#3` Timeout distributions (`20` trials each, `120` total vs `BEGIN EXCLUSIVE` lock):**
  - `stg.db`: `25ms` → `p95=24.73ms` (`-0.27ms`); `50ms` → `p95=49.78ms` (`-0.22ms`); `100ms` → `p95=99.86ms` (`-0.14ms`).
  - `pub.db`: `25ms` → `p95=25.08ms` (`+0.08ms`); `50ms` → `p95=50.24ms` (`+0.24ms`); `100ms` → `p95=100.21ms` (`+0.21ms`).
  - `120/120` structured `sqlite_lock_timeout` with `mutated=False` (max overshoot `+0.43 ms`).
- **`#6` Dirty-transaction crash recovery:** Child executed genuine uncommitted receipt-ledger writes and called `os._exit(77)` in `_before_commit_hook` → atomic rollback (`op_ledger_json == []`), followed by clean recovery (`rec1_mutated=True`, `rec2_noop=True`, `final=['p0']`, `ledgers_equal=True`).

## Part 5 — Preregistered Zero-Shot Noninferiority on `scidocs` (`#12`, `research_round241_part5_cap80_scidocs_ni.py`)

- **Script:** `research_round241_part5_cap80_scidocs_ni.py`
- **Results:** `runs_v3/research_round241_part5_cap80_scidocs_ni/results.json` (`sha256=4304f3b9c12a09f1053a5a2a7af6b7c006f14c59878e1a081dcb8f3d578b178e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Frozen `adaptive_cap80` (`τ=0.30, p_min=8, p_max=80, C=50`) vs `fixed_p40` on untouched full BEIR `scidocs` (`25,657` docs, `1,000` queries, preregistered margin `Δ_NI = -0.005`):
  - **`ni_pass = True`**: paired `Δ nDCG@10 = -0.000859`, **`CI95 = [-0.002001, +0.000089]`** (`2.5×` inside `-0.005`).
  - `adaptive_cap80`: **`1.051 MB`/q (`-18.6%`)**, **`p50=0.820 ms` (`1.86×` faster)**, `p99=4.015 ms`, **`99.16%` `nDCG@10` ret**, `99.11%` overlap.
  - `fixed_p40`: `1.291 MB`/q, `p50=1.523 ms`, `p99=2.543 ms`, `99.56%` `nDCG@10` ret, `99.34%` overlap.

## Part 6 — 5-Corpus, 20-Pair Distribution-Adaptive EVT Geometry Selector (`#14`, `research_round241_part6_evt_20pairs.py`)

- **Script:** `research_round241_part6_evt_20pairs.py`
- **Results:** `runs_v3/research_round241_part6_evt_20pairs/results.json` (`sha256=f9dde19197e84b71a9786d626c8c98e209a3c5bf2055904210c6fba8c9e233ce`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Expanded dataset from 3 corpora (`12` pairs) to **5 corpora (`20` pairs)**: added `scifact` and `trec-covid` (4,000-doc deterministic reservoir samples × 4 cached encoders). MB-CF wins **`12/20`** pairs.
- Univariate correlations with `rmse_G - rmse_MB`: `|excess_kurtosis|` (`r=+0.30435`), `skewness` (`r=-0.23659`), `eff_dim_proxy` (`r=+0.17854`).
- **Breakthrough out-of-sample result (`ridge_g1_g2_effd` using `g1`, `g2`, `1/(μ²+σ²)`):**
  - **LOCO (5 unseen-corpus folds):** **`0.029070`** RMSE (**`80.0%`** acc, `16/20`), beating both `always_mbcf` (`0.030777`) and `always_gaussian` (`0.035236`, **`-17.5%`**; oracle `0.025878`).
  - **LOEO (4 unseen-encoder folds):** **`0.029592`** RMSE (**`65.0%`** acc), beating both `always_mbcf` (`0.030777`) and `always_gaussian` (`0.035236`, **`-16.0%`**).

## Part 7 — Independent Financial/Storage Parity Oracle & Integrated Hierarchical Ties (`#7`, `#10`, `research_round241_part7_oracle_and_ties.py`)

- **Script:** `research_round241_part7_oracle_and_ties.py`
- **Results:** `runs_v3/research_round241_part7_oracle_and_ties/results.json` (`sha256=5bc796d5526fea5ad5508c2cbb83c32d8ed5f3e1a7374e8517f24db8b7b94f9c`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#7` Independent parity oracle:** 3 serial ops (`p0`,`p1`,`p2`) + 3 identical retries → positive check passed (`ckpt_version=3`, physical SHA-256 match, `op_ledger == op_receipt_ledger`, journal `[1,2,3]`, `0` pending intents/digests, `0` duplicate charges). Negative control (synthetic `p0_dup` charge injection) **rejected** (`receipt_ledger_divergence`).
- **`#10` Integrated hierarchical determinism:** 16-way tied centroids + 51-way tied residuals inside 4 shuffled physical SQ4-residual inverted lists → **`100/100`** exact ordered global-ID matches via tie-safe `lexsort`.

## Part 8 — Dependency-Aware Hierarchical Cluster Bootstrap EVT Uncertainty (`#13`, `research_round241_part8_hierarchical_evt_ci.py`)

- **Script:** `research_round241_part8_hierarchical_evt_ci.py`
- **Results:** `runs_v3/research_round241_part8_hierarchical_evt_ci/results.json` (`sha256=d9a7cbc02cad9f9df1cfff5f55fd0efab26d2b964ad13d3702a80a1a97b62948`, `MANIFEST.sha256: OK`, `all_ok=true`)
- 10,000-resample cluster bootstrap (by corpus, `k=5`, and by encoder, `k=4`) on the 20-pair EVT dataset (`Δ RMSE`, negative = better):
  - **`loco_ridge_minus_gaussian`:** **`-0.006166`**, corpus-cluster **`CI95=[-0.014460, -0.000642]`** (strictly negative — significant).
  - **`loeo_ridge_minus_gaussian`:** **`-0.005644`**, encoder-cluster **`CI95=[-0.010053, -0.001372]`** (strictly negative — significant).
  - `loco_ridge_minus_mbcf`: `-0.001707`, corpus-cluster `CI95=[-0.005530, +0.003129]` (includes zero).
  - `loeo_ridge_minus_mbcf`: `-0.001185`, encoder-cluster `CI95=[-0.004606, +0.001356]` (includes zero).

## Part 9 — 64,000-Request Dynamic Dual-Store Lifecycle (`#8`, `research_round241_part9_64k_lifecycle.py`)

- **Script:** `research_round241_part9_64k_lifecycle.py`
- **Results:** `runs_v3/research_round241_part9_64k_lifecycle/results.json` (`sha256=e897f51205e81a86660637407b3007874b004d1f117ad970b9be171d4dc3963a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Two independent stores (`st-A`, `st-B`, `32,000` requests each = `64,000` total) combining authenticated reads, membership migrations, winning-document revocations, reinstatements, real `unified_staged_worker_v241` writes, and real `recover_and_reconcile_v241` checks:
  - **`64,000/64,000`** accounted, **`0`** disclosures, **`0`** cross-store errors, both stores `ckpt_version=4`, `op_ledger == op_receipt_ledger`, `pending_digests=0` (`0.779 s`).

## Part 10 — Million-Document Authenticated CPU/GPU Frontier (`#15`, `research_round241_part10_1m_frontier.py`)

- **Script:** `research_round241_part10_1m_frontier.py`
- **Results:** `runs_v3/research_round241_part10_1m_frontier/results.json` (`sha256=2416fa1d815ea4f407a2533414c3274265e3839b9329363fe591664242f0a95e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Live authorization bitmask (`20%` revoked, **`0` disclosures** across all scales) on `NVIDIA GeForce RTX 5060 Ti` (`d=384`):
  - **`100,000`:** `FP32` `0.448 ms` (`p99=1.540`, `146 MB`) vs **`FP16`** **`0.239 ms` (`p99=0.412`, `73 MB`, `99.5%` overlap)**
  - **`500,000`:** `FP32` `1.922 ms` (`p99=2.152`, `732 MB`) vs **`FP16`** **`0.985 ms` (`p99=1.201`, `366 MB`, `99.4%` overlap)**
  - **`1,000,000`:** `FP32` `3.872 ms` (`p99=6.233`, `1,465 MB`) vs **`FP16`** **`1.913 ms` (`p99=2.155`, `732 MB`, `99.8%` overlap)**

## Part 11 — Resource Reclamation & Multi-Process Races on `round241_worker.py` (`#9` Linux baseline, `research_round241_part11_reclaim_mp.py`)

- **Script:** `research_round241_part11_reclaim_mp.py`
- **Results:** `runs_v3/research_round241_part11_reclaim_mp/results.json` (`sha256=3f007f36b3f53cdd667fcde2d6ffa185643aa6f09244dd060fc7ac6449eca4e9`, `MANIFEST.sha256: OK`, `all_ok=true`)
- `10,000` lock lifetimes (`5,000` successful + `5,000` timed-out) → **`fd_delta=0`**, **`rss_kb_delta=0`**.
- `2`, `8`, and `32` independent OS processes racing generation 1 via `unified_staged_worker_v241` → **`1` winner each**, `op_ledger == op_receipt_ledger`, `pending_count=0`.

## Open Gates
- Independent native Windows confirmation of `round241_worker.py` (`11382e622462...`) across all 11 Round 241 manifests (including native Windows `#9` handle/RSS confirmation).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
