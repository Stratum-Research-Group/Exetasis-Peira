# Research Round 131 (Part 1) — Append-Safe Incremental Stage Storage and Long-Term Risk Allocation (`j = 1..100`)

Addresses Critical item **#1** and High item **#4** from review commit `6efeac6` against parent `b458c9fb4d067508b8cb375a92bcc2e9a0f6f859`.

## Summary

- **Script:** `research_round131.py` (`OPENBLAS_NUM_THREADS=2`, `9.91s`, `script_sha256`: `f32d10ba0890dacec22f07f069ddfe15ac3075d68f6cd796d366c71f66eabc0c`).
- **Artifact:** `runs_v3/research_round131/results.json` (`SHA-256: c9a317a274f4feda9e72511cd2b6c85bf96ef042ccc00bdd9dae227fdfea6fb5`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · Append-safe incremental stage storage (`7 → 8 → 8 → 15 → 16 → 31 → 32`)

Explicitly guards `n_avail_batches < B` and `len(X_all) < B * rep` before every stage look, returning `'awaiting_evidence'` without writing any unavailable stage row:

| Batches supplied | Decision | Stages saved | Spend |
|---:|---|---:|---:|
| `7` | `awaiting_evidence` | `0` | `0.000` |
| `8` | `awaiting_evidence` | **`1`** | `0.025` |
| `8` (repeat) | `awaiting_evidence` | **`1`** | `0.025` |
| `15` | `awaiting_evidence` | **`1`** | `0.025` |
| `16` | **`accept`** | **`2`** | `0.025` |
| `31` | **`accept`** | **`2`** | `0.025` |
| `32` | **`accept`** | **`2`** | `0.025` |

- **Fresh full-input store:** `('accept', 2, 0.025)` — exact match.
- **Edited consumed prefix:** rejected with `ValueError` (`edit_rejected = True`).
- `ok`: **`True`**

## #4 · High · Power over time at equal cumulative risk (`500` paired trials/row)

### Finite 3-proposal horizon (`total = 0.0375`, `β = 0.40`)

| Position | Existing `0.05/[j(j+1)]` | Equal `0.0125` | Gain |
|---:|---:|---:|---:|
| `1` | `0.740` | `0.650` | `-9.0 pp` |
| `2` | `0.548` | **`0.608`** | **`+6.0 pp`** |
| `3` | `0.464` | **`0.628`** | **`+16.4 pp`** |

Equal splitting raises worst-position power from **`46.4%`** to **`60.8%`** (**`+14.4 pp`**).

### Continuing stream (`total = 0.05`, `β = 0.50`)

| Proposal `j` | `0.05/[j(j+1)]` | `0.05×3/[(j+2)(j+3)]` | Gain |
|---:|---:|---:|---:|
| `1` | `0.966` | `0.948` | `-1.8 pp` |
| `2` | `0.906` | `0.902` | `-0.4 pp` |
| `3` | `0.882` | **`0.900`** | **`+1.8 pp`** |
| **`10`** | `0.690` | **`0.794`** | **`+10.4 pp`** |
| **`30`** | `0.420` | **`0.526`** | **`+10.6 pp`** |
| **`100`** | `0.166` | **`0.258`** | **`+9.2 pp`** |

The delayed-decay telescoping schedule `0.05 × 3 / [(j+2)(j+3)]` gives up only `1.8 pp` at `j = 1` while gaining **`+9.2` to `+10.6 pp`** across `j = 10, 30, 100`.

## Remaining Round 131 items (open for Part 2)

- `#2` Critical: Crash immediately before/after each stage commit and between final acceptance and publication with double retry.
- `#3` Critical: 10,000-session integrated worker trial with full journal reconciliation.
- `#5` High: 30 observed contention schedules per cut around journal append and completion marking.
- `#6` High: Retrieval under bounded physical memory pressure.
