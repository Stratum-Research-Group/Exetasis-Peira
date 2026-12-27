# Research Round 131 (Part 3) — Full 10,000-Session Unselected Integrated Durable Worker Trial

Addresses Critical item **#3** from review commit `6efeac6` against parent `c57da5d3c75d4ad807c379a439655ddff3e09b35`.

## Summary

- **Script:** `research_round131_part3.py` (`OPENBLAS_NUM_THREADS=2`, `50.17s`, `script_sha256`: `0f58590fe4030712cad93bdf67feb2c22c54a6209fb0c47d1e9e37f4f547f629`).
- **Artifact:** `runs_v3/research_round131_part3/results.json` (`SHA-256: 5304bf80cf43e3ce91fa016776d6d66bd9056bd3f04342264a5256803e6b10f6`, `MANIFEST.sha256`: `results.json: OK`).

## #3 · Critical · 10,000 unselected sessions through the full durable path

Every single session (`S0..S9999`) runs isolated SQLite `RiskBudgetLedger`, `_AppendSafeStageStore`, `ImmutableIndexStoreV2`, `VersionedProvisionalMemoryV2`, and `PublicationJournal` against interleaved proposals `(beneficial +0.80, boundary +0.15, harmful +0.00)` relative to its **actual persisted pre-write base `m`**:

- `sessions`: **`10,000`** (unselected)
- `strict_improvements` (`ΔE < -1e-12`): **`9,282`**
- `breakeven_accepts` (`|ΔE| <= 1e-12`): **`85`**
- `strict_harm_accepts` (`ΔE > 1e-12`): **`2`** (`strict_harm_after_useful = 2`, `max_damage_dE = 0.09`)
- `defers`: **`28`**
- `non_imp_sessions`: **`87 / 10,000`** (`0.0087`, **`one_sided_95_upper = 0.0104 <= 0.05`**)
- **`reconcile_mismatches`:** **`0 / 10,000`** (checkpoint version, journal length, ledger spend `<= 0.05`, and persisted memory/index rows all reconciled identically on every single session)
- `ok`: **`True`**

*(Print label in script log line still says `1k` from initial timing run; `results.json` and `sessions` field accurately record `10000`.)*

## Remaining open items from `6efeac6`

- `#5` High: 30 observed contention schedules per cut around journal append and completion marking across Windows + Linux.
- `#6` High: Retrieval under bounded physical memory pressure (host cache-eviction/cgroup harness unavailable in this session).
