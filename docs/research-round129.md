# Research Round 129 (Part 1) — Staged `(6, 2, 1)/9` Budgeting, 10k Interleaved Harm-After-Useful Sweep, and Zero-df Deferral Grid

Addresses Critical items **#1, #2** and High item **#4** from review commit `af71386` against parent `fcf20bcf9fea4f563c80347d6d06414032eb6cf8`.

## Summary

- **Script:** `research_round129.py` (`OPENBLAS_NUM_THREADS=2`, `6.53s`, `script_sha256`: `a68a11ec8f07ca06ece9e1005d7b52bf2c262ea13baaf34232c91178cc77fda0`).
- **Artifact:** `runs_v3/research_round129/results.json` (`SHA-256: c900579cf8634bce7143a0e5c0dfba574b930cfa34f1baf63909d110ac98df04`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · Budget across proposals and looks `(6, 2, 1)/9`

For each proposal `j ∈ {1, 2, 3}`, `α_j = 0.05 / (j(j+1))` is reserved **once** in `RiskBudgetLedger` and split across staged looks `B ∈ (8, 16, 32)` with weights `(6, 2, 1)/9`:

- `total_spent`: **`0.0375 <= 0.05`**
- `decisions`: `['reject', 'reject', 'accept']`
- Duplicate retries return identical allowances without extra spend.
- Reusing an allowance for **changed evidence** raises `ValueError` (`changed_evidence_rejected = True` for all 3 proposals).
- Double-resume yields identical stage traces and final decisions (`resume_identical = True`).
- `ok`: **`True`**

## #2 · Critical · 10,000 interleaved sessions (beneficial → boundary → harmful)

Each session evaluates three proposals against the **actual pre-write base `m`**: `j=1` beneficial (`m + 0.80`), `j=2` boundary (`m + 0.15`), `j=3` harmful (`m + 0.00`), under `α_j = 0.05 / (j(j+1))`:

- **Power on beneficial Proposal 1 (`+0.80`):** **`9,271 / 10,000`** (`92.71%`)
- **Accepts by proposal `[j=1, j=2, j=3]`:** **`[9,271, 93, 1]`**
- **Any harmful publication per session:** **`94 / 10,000`** (`0.94%`, **`one_sided_95_upper = 0.0111 <= 0.05`**)
- **Harm specifically AFTER a useful accepted write:** **`87 / 9,271`** (`0.94%`, **`one_sided_95_upper = 0.0112 <= 0.05`**)
- `ok`: **`True`**

## #4 · High · Minimum evidence requirements & zero-df structural deferral

60 combinations across `rank ∈ {1, 2, 3, 4}`, `B ∈ {4, 5, 6, 8, 12}`, `rep ∈ {1, 2, 4}` evaluated at extreme signal `β = 10.0`:

- `zero_df_all_defer`: **`True`** (100% explicit deferral whenever `ν = B - rank == 0`, confirming `B = 4, rank = 4` is structurally unidentifiable).
- `ok`: **`True`**

## Remaining Round 129 items (open for Part 2)

- `#3` Critical: Observed lock handshake across journal append & completion marking with distinct late IDs and 3 writers (Windows + Linux).
- `#5` High: Frozen selector weights on unseen cluster imbalance, dimensions, and batch sizes.
- `#6` High: Memory-mapped retrieval under physical memory pressure with page-fault counters.
