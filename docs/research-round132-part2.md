# Research Round 132 (Part 2) — Full 10,000-Session Unified Staged Worker Trial (`(1, 2, 6)/9`)

Addresses Critical item **#4** from review commit `a3b5540` against parent `0ba75de2d8226c516417cdc1eb896074ec65c331`.

## Summary

- **Script:** `research_round132_part2.py` (`OPENBLAS_NUM_THREADS=2`, `103.18s`, `script_sha256`: `369c4e988124ef21bcb2882fa399262741db3e62f968890d3fbd5da87486428a`).
- **Artifact:** `runs_v3/research_round132_part2/results.json` (`SHA-256: a7d8b58f6e5c17c5529520bd366dfa2846d7adc7a96947f4bb1e050d9c408a6c`, `MANIFEST.sha256`: `results.json: OK`).

## #4 · Critical · 10,000 unselected fresh sessions through `unified_staged_worker` (`(1, 2, 6)/9`)

Every session (`S0..S9999`) runs isolated SQLite `RiskBudgetLedger`, `_UnifiedStageStore`, `ImmutableIndexStoreV2`, `VersionedProvisionalMemoryV2`, and `PublicationJournal` against interleaved proposals `(beneficial +0.80, boundary +0.15, harmful +0.00)` relative to its **actual persisted pre-write base `m`**:

- `sessions`: **`10,000`** (unselected)
- **`strict_improvements` (`ΔE < -1e-12`):** **`10,000 / 10,000`** (`100.00%`)
- `breakeven_accepts` (`|ΔE| <= 1e-12`): **`75`**
- **`strict_harm_accepts` (`ΔE > 1e-12`):** **`0 / 10,000`** (`strict_harm_after_useful = 0`, `max_damage_dE = 0.0`)
- `defers`: **`6`**
- `non_imp_sessions`: **`75 / 10,000`** (`0.0075`, **`one_sided_95_upper = 0.0091 <= 0.05`**)
- `stage_histogram`: `{1: 4248, 2: 5765, 3: 19987}`
- **`reconcile_mismatches`:** **`0 / 10,000`**
- **`journal_attribution_mismatches`:** **`0 / 10,000`** (exact `prop_id`, `fact_id`, `prev_rev`, `next_rev` verified on every record after independent reload)
- `ok`: **`True`**

## Remaining open items from `a3b5540`

- `#6` High: Cross-platform pre- and post-call journal/completion crash matrix with two observed waiters, and bounded-cache physical-read retrieval study.
