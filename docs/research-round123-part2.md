# Research Round 123 (Part 2) — Actual-Probe Null Risk, 100-Write Replay, 1,000-Query INT4 Reranking, and Lifecycle Parity

Completes remaining Round 123 items (**#3, #4, #5, #8**) from review commit `770482b8c53fba4cb97235cbbf830e8066e77e76` against parent `6ec2e27a378fb0eb8ae448b718143ccf3ea93d2e`.

## Summary

- **Fix (`research_round123.py`):** `_worker_v123` now finishes `status != "committed"` accepted records on replay before returning (caught by `#8`).
- **Script:** `research_round123_part2.py` (`OPENBLAS_NUM_THREADS=2`, `8.15s`).
- **Artifact:** `runs_v3/research_round123_part2/results.json` (`SHA-256: 7e59617d08d7f6789fa4be671d0fbe6ab8b77cf8dbe429400c292d7a4209caee`).

## #3 · Critical · Actual-probe null risk (2,000 sessions × 10 steps per condition)

| Condition | False sessions | FWER | One-sided 95% upper | Defers | Within 0.05 |
|---|---:|---:|---:|---:|---|
| `stationary` (`ρ=0.25`) | `55 / 2,000` | `0.0275` | **`0.0342`** | 0 | `True` |
| `corr_drift` (`0.1 → 0.9`) | `52 / 2,000` | `0.0260` | **`0.0325`** | 1 | `True` |
| `repeat_defer` (`2 → 200`) | `59 / 2,000` | `0.0295` | **`0.0364`** | 61 | `True` |

## #4 · High · 100-write replay history

After `d0:v1` (`version = 1`) and 100 subsequent distinct writes (`store_version = 101`, `journal_records = 101`), replaying `d0:v1` returns **`version = 1`** (`ok = True`).

## #5 · High · 1,000-query INT4 shortlist + FP32 rerank (`N = 10,000, d = 384`)

| Policy | FP32 top-1 agreement |
|---|---:|
| `INT4` only | `740 / 1,000` |
| `INT4 → rerank @4` | `978 / 1,000` |
| `INT4 → rerank @8` | **`998 / 1,000`** |
| `INT4 → rerank @16` | **`999 / 1,000`** |
| `INT4 → rerank @32` | **`1,000 / 1,000`** |

## #8 · High · Read-only vs uninterrupted vs interrupted parity

- `read_only`: `ver = 0, f0 = 0.0, jnl = 0`
- `uninterrupted`: `ver = 1, f0 = 0.3, jnl = 1, r1_dec = 'accept'`
- `interrupted` (crash post-`mem.json` + replay): `ver = 1, f0 = 0.3, jnl = 1, r1_dec = 'accept'`
- **`un_eq_it = True`**
