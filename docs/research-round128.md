# Research Round 128 — Break-Even Boundary Sweep, Minimum Detectable Update (`β_80`), Zero-Probe Live Selector, and Independent-Replica Memmap Reranking

Addresses items **#1, #4, #5, #6** from review commit `c1cd9e1` against parent `bdb7f54dd75d0845cd0704fcae636bf941d68977`.

## Summary

- **Script:** `research_round128.py` (`OPENBLAS_NUM_THREADS=2`, `30.90s`, `script_sha256`: `69f0c8b101f665c4932f945f099d14ab15bb8bbd7125842a229d874e59b4d9e6`).
- **Artifact:** `runs_v3/research_round128/results.json` (`SHA-256: 4e35c946a8e334fbdf0159a17b211842f5698fd946be8c626fa11c0aabbfaf55`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · Break-even boundary sweep (`β = 0.15`, `ΔE = 0.09 - 0.6β`)

5 attempts/session cycling `ρ ∈ {0.0, 0.25, 0.75}`, `α_j = 0.05 / (j(j+1))`:

| `β` | Sessions | Accept sessions | Rate | One-sided 95% upper | Defers |
|---:|---:|---:|---:|---:|---:|
| `0.00` | `2,000` | `9` | `0.0045` | `0.0077` | `0` |
| `0.14` | `2,000` | `61` | `0.0305` | `0.0375` | `1` |
| `0.15` | `2,000` | `73` | `0.0365` | `0.0440` | `4` |
| `0.16` | `2,000` | `85` | `0.0425` | `0.0506` | `1` |
| `0.80` | `2,000` | `1,996` | `0.9980` | `0.9991` | `38` |
| **`0.15` (ind. 10k)** | **`10,000`** | **`406`** | **`0.0406`** | **`0.0440`** | **`7`** |

Independent 10,000-session boundary check passes (`0.0440 <= 0.05`).

## #6 · High · Minimum detectable beneficial update (`β_80` for `≥ 80%` power, `ρ = 0.25, α = 0.025`)

| Batches `B` | Replicates/batch | Total obs `n` | `β_80` | Excess `Δβ = β_80 - 0.15` |
|---:|---:|---:|---:|---:|
| `4` | `2` | `8` | `> 0.78` (`None`) | — |
| `8` | `1` | `8` | `> 0.78` (`None`) | — |
| `8` | `2` | `16` | `0.74` | `+0.59` |
| `8` | `4` | `32` | `0.58` | `+0.43` |
| **`16`** | **`2`** | **`32`** | **`0.50`** | **`+0.35`** |
| `32` | `2` | `64` | **`0.38`** | **`+0.23`** |

At equal total observations (`n = 32`), doubling independent batches (`16 × 2` vs `8 × 4`) reduces the minimum detectable excess signal `Δβ` from `+0.43` to **`+0.35`**.

## #4 · High · Zero-probe live selector (only precomputed index stats, rotated order)

Fitted linear model on `[1, mean_c_min, log2(N/4096)]` with **zero query probe** across 18 held-out workloads (`6` rotated reps/workload):

- **Exact ID agreement:** **`1,152 / 1,152`**
- **Median-across-workload `p95` latency:**
  - `blas` (no-probe): **`5.00 ms`**
  - **`routed_zero_probe`:** **`5.03 ms`** (regret: **`+0.03 ms`** vs `+2.74 ms` in `c1cd9e1`'s 4-query probe pilot)
  - `packed`: `20.59 ms`

## #5 · High · Order-balanced independent-replica FP32 `memmap` reranking (`N = 100,000, d = 384, n_q = 250`)

Each policy reads its own independent `memmap` file replica with all 6 policy orders cycled per query:

| Policy | FP32 agreement | `p50` (ms) | `p95` (ms) |
|---|---:|---:|---:|
| Fixed `@16` | **`250 / 250`** | `0.0386` | `0.0694` |
| Fixed `@32` | **`250 / 250`** | `0.0364` | `0.1063` |
| Adaptive `16 → 32` | **`250 / 250`** | `0.0314` | **`0.0891`** |

Adaptive `16 → 32` cut `p95` rerank latency by **`16.2%`** relative to fixed `@32` (`0.0891 ms` vs `0.1063 ms`) at equal **`250/250`** agreement.

## Remaining Round 128 items (open for Part 2)

- `#2` Critical: Waiting second writer already blocked behind the lock across every SQLite commit boundary.
- `#3` Critical: Late corrections, superseded proposals, and multi-reader age limits on the 102-write fixture.
