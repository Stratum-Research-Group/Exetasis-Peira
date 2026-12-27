# Research Round 130 (Part 2) — 30-Schedule Recovery Equivalence and Early-Futility Stopping Rule

Addresses High items **#4** and **#5** from review commit `60fe2a0` against parent `cc18b1a561c1c0041a2e056febbb93cf453f867e`.

## Summary

- **Script:** `research_round130_part2.py` (`OPENBLAS_NUM_THREADS=2`, `8.27s`, `script_sha256`: `0ce99453f7606639a35116e09fe6aef25aee8e66ef11bfc9342248491685b9be`).
- **Artifact:** `runs_v3/research_round130_part2/results.json` (`SHA-256: 681b203505af720a4583d7cc9c15df2b66ffb5260807d227e05b3b5ca5ceb777`, `MANIFEST.sha256`: `results.json: OK`).

## #4 · High · 30-schedule 3-writer crash/recovery equivalence (Linux)

3 writers (`f0:v1` with forced `os._exit(73)` after `mem.json` or `idx.npz` replace, `f0:v2`, `f1:v1`) spawned simultaneously, followed by double recovery of `f0:v1` and a distinct late ID `f0:v0_late`:

- **Legal serial equivalence:** **`30 / 30`** (`ok = True`, zero unexplained differences)
  - `v1_first_crashed_recovered`: **`10`** (`mem.json`: `2`, `idx.npz`: `8`) — `ver=3, jnl=3, spent=0.0375, pend=0, f0=0.51, f1=0.30`
  - `v2_first_v1_superseded`: **`20`** — `ver=2, jnl=2, spent=0.033333, pend=0, f0=0.30, f1=0.30`

*Note:* Cross-platform Windows replay of the 30-schedule matrix remains open pending reviewer run.

## #5 · High · Frozen early-futility stop rule (`stage-1 e1 mean < 0.05`, `500` trials/level)

Comparing equal-allowance `fixed B = 16` (`α = 0.025`), plain `staged (6, 2, 1)/9`, and `staged + early futility stop`:

| `β` | Fixed `B = 16` | Plain staged | Staged mean `B` | Futility staged | Futility mean `B` | Early-stop rate |
|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `0.002` | `0.000` | `32.0` | **`0.000`** | **`16.1`** | `0.66` |
| `0.15` | `0.026` | `0.028` | `31.4` | **`0.028`** | **`25.4`** | `0.25` |
| `0.50` | `0.880` | **`0.962`** | `17.4` | **`0.962`** | **`17.4`** | `0.00` |
| `0.80` | `1.000` | **`1.000`** | `8.9` | **`1.000`** | **`8.9`** | `0.00` |

**Overall mean batch savings:** **`24.4%`** with **zero observed power loss** at `β = 0.50` (`0.962` vs `0.962`) and `β = 0.80` (`1.000` vs `1.000`), and **identical** break-even acceptance rate (`0.028` vs `0.028`).

## Open item

- `#6` High: Retrieval under bounded physical memory pressure (host cache-eviction/cgroup harness not available in this session).
