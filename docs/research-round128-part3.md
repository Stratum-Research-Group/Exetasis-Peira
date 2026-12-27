# Research Round 128 (Part 3) — Moving-Base Break-Even Stream and Alpha-Spent Adaptive Batch Acquisition

Deepens Round 128 items **#1** and **#6** from review commit `c1cd9e1` against parent `3b73c5cff214ce6bd056b1df0f6f38495faeb4fb`.

## Summary

- **Script:** `research_round128_part3.py` (`OPENBLAS_NUM_THREADS=2`, `5.65s`, `script_sha256`: `b43ed353fb75ff1faaf8cd83f850766d2ddfbe674bee6c0c1bfccc1638cad703`).
- **Artifact:** `runs_v3/research_round128_part3/results.json` (`SHA-256: 7622560073f31826fecf57b5d48e954586673e1987c33f053b71000a2c2c5463`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · Moving-base break-even check (`2,000` sessions × `5` steps)

Whenever a write is accepted, the base advances `m ← m + δ`. At every step, the true signal is placed at the exact break-even `β = m + 0.5δ` relative to the **actual pre-write base `m`**:

- `non_improving_sessions`: **`67 / 2,000`** (`0.0335`)
- `one_sided_95_upper`: **`0.0408`** (`<= 0.05`: **`True`**)
- `total_commits`: **`68`**
- `defers`: **`0`**
- `ok`: **`True`**

## #6 · High · Alpha-spent adaptive batch acquisition (`B = 8 → 16 → 32`, `1,000` fresh seeds/condition)

Stage 1 checks `B = 8` (`rep = 2`), stage 2 expands to `B = 16`, stage 3 expands to `B = 32`, spending `α_s = 0.05 / (s(s+1))` across stages (`ρ = 0.25`):

| `β` | Fixed `B = 8` (`α = 0.025`) | Adaptive `8 → 16 → 32` | Adaptive `u95` | Mean batches used |
|---:|---:|---:|---:|---:|
| **`0.15` (break-even)** | `0.023` | **`0.029`** | **`0.0391 <= 0.05`** | `31.4` |
| **`0.40`** | `0.269` | **`0.796`** | `0.8161` | `21.9` |
| **`0.50`** | `0.471` | **`0.980`** | `0.9861` | **`15.5`** |
| **`0.60`** | `0.685` | **`1.000`** | `1.0000` | **`11.4`** |

Under the same cumulative risk limit, adaptive staged acquisition holds break-even false acceptance at **`u95 = 0.0391`** while raising power at `β = 0.50` from **`47.1%` to `98.0%`** using **`15.5`** average batches.
