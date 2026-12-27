# Research Round 131 (Part 4) — 60-Run Journal-Append and Completion-Mark Crash Matrix (Linux)

Addresses High item **#5** (Linux) from review commit `6efeac6` against parent `0b0a8c156fd8e34bea4271be167b6d2bc9ae4269`.

## Summary

- **Script:** `research_round131_part4.py` (`OPENBLAS_NUM_THREADS=2`, `10.83s`, `script_sha256`: `48f3d6228cf49061dc4d135cc3f55a12e3c7a65a4a53a2cb5918c66824b851cb`).
- **Artifact:** `runs_v3/research_round131_part4/results.json` (`SHA-256: 9c8de6c149c223286a4c0b1eb3fc32e4eec9b28b651aec4b17d923b99999c4b8`, `MANIFEST.sha256`: `results.json: OK`).

## #5 · High · 30 schedules per cut around journal append & completion marking (`60` total 3-writer runs)

Each schedule spawns `f0:v1` (forced `os._exit(73)` immediately after `PublicationJournal.record_once` or `DecisionStore.mark_committed`), `f0:v2`, and `f1:v1` concurrently, followed by double recovery of `f0:v1` and a distinct late ID `f0:v0_late`:

| Crash cut | Passed | `v1_first_crashed_recovered` | `v2_first_v1_superseded` | `ok` |
|---|---:|---:|---:|---|
| `journal_append` | **`30 / 30`** | `8` | `22` | **`True`** |
| `completion_mark` | **`30 / 30`** | `8` | `22` | **`True`** |

Every single one of the **60** concurrent schedules reconciled cleanly to a legal serial state (`pending == 0`, exact ledger spend, exact rows, exact journal count, no rollback by late ID).

*Remaining open from `6efeac6`:* Windows replay of `#5`, and `#6` physical-memory-pressure retrieval (requires bounded cache/cgroup harness).
