# Research Round 130 — Durable Stage Transitions, Strict-vs-Break-Even 10k Trial, and Counterbalanced Diminishing-Allowance Power

Addresses Critical items **#1, #2, #3** from review commit `60fe2a0` against parent `89b22d89f33b55d303c53e3d4deb59d7b612289e`.

## Summary

- **Script:** `research_round130.py` (`OPENBLAS_NUM_THREADS=2`, `13.58s`, `script_sha256`: `97404bdfba94903f420e7f07b1e41b2ab2a50a60d9787fe1fb288ef54306723c`).
- **Artifact:** `runs_v3/research_round130/results.json` (`SHA-256: c22ecdb01ac6a8a69888ce27177005b6570b82a681b8d05e8bf40010b27d185f`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · Durable incremental SQLite stage store

Single reservation per proposal in `RiskBudgetLedger`, append-only prefix hash binding in `_StageStore`, split `(6, 2, 1)/9` across `B = (8, 16, 32)`:

- **Early accept at stage 1:** `early_accept_dec = 'accept'`, **`early_accept_max_batches_requested = 8`** (never touches `B = 16` or `B = 32`).
- **Crash recovery:** Forced `os._exit(73)` after stage 1 commit → double resume yields identical final decision (`'reject'`), `spent_after_resume = 0.025 <= 0.05`.
- **Prefix integrity:** Changing prefix data on a resumed stage raises `ValueError` (`changed_prefix_rejected = True`).
- `ok`: **`True`**

## #2 · Critical · 10,000 fresh sessions (strict loss vs break-even vs improvement)

Fresh seed `130200`, interleaved `(0.80, 0.15, 0.00)` relative to actual pre-write base `m`:

- `strict_improvements` (`ΔE < -1e-12`): **`9,249`**
- `breakeven_accepts` (`|ΔE| <= 1e-12`): **`73`**
- `strict_harm_accepts` (`ΔE > 1e-12`): **`2`** (`strict_harm_after_useful = 1`, `max_damage_dE = 0.0900`)
- `non_imp_sessions`: **`75 / 10,000`** (`0.0075`, **`one_sided_95_upper = 0.0091 <= 0.05`**)
- `ok`: **`True`**

## #3 · Critical · Counterbalanced power under diminishing proposal allowance (`600` trials/cell)

Fixed `B = 8` vs staged `(6, 2, 1)/9` (`B = 8 → 16 → 32`) at **equal proposal allowance** `α_j = 0.05 / (j(j+1))`:

| Position | `α_j` | `β` | Fixed `B = 8` | Staged `(6, 2, 1)/9` | Mean batches |
|---:|---:|---:|---:|---:|---:|
| `1` | `0.02500` | `0.40` | `0.275` | **`0.750`** | `23.7` |
| `1` | `0.02500` | `0.50` | `0.485` | **`0.977`** | `17.6` |
| `1` | `0.02500` | `0.80` | `0.958` | **`1.000`** | `8.9` |
| `2` | `0.00833` | `0.40` | `0.102` | **`0.582`** | `27.4` |
| `2` | `0.00833` | `0.50` | `0.248` | **`0.928`** | `22.2` |
| `2` | `0.00833` | `0.80` | `0.693` | **`1.000`** | `11.5` |
| **`3`** | **`0.00417`** | **`0.40`** | `0.052` | **`0.468`** | `28.9` |
| **`3`** | **`0.00417`** | **`0.50`** | `0.125` | **`0.902`** | `24.4` |
| **`3`** | **`0.00417`** | **`0.80`** | `0.515` | **`1.000`** | `13.0` |

**Key finding:** Under fixed `B = 8`, power at position 3 (`α_3 = 0.00417`) collapses to **`51.5%`** even for a strongly beneficial `β = 0.80` update. Staged `(6, 2, 1)/9` acquisition maintains **`100.0%`** power at `β = 0.80` (`13.0` mean batches) and **`90.2%`** at `β = 0.50` (`24.4` mean batches).
