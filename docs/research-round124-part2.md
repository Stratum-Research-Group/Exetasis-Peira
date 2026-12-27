# Research Round 124 (Part 2) — Resumable Null-Risk Audit, 100k Streamed INT4 Rerank, and Full Lifecycle Parity

Completes remaining Round 124 items (**#4, #7, #8**) from review commit `22d662945ac584ce8077ac9574545fdfb20335b0` against parent `6e70d6868c28295879c3ea945d9bfbe159cb15a5`.

## Summary

- **Script:** `research_round124_part2.py` (`OPENBLAS_NUM_THREADS=2`, `6.63s`).
- **Artifact:** `runs_v3/research_round124_part2/results.json` (`SHA-256: 39f8c2495e833ac7c170d0f9e837d91e4dccb9a43de3136e0e4e6ede41404846`).

## #4 · Critical · Resumable null-risk validation (`verify_probe_only_interval_bound(..., return_state=True)`)

| Condition | Trials / Sessions | False accepts | FWER | One-sided 95% upper | Defers |
|---|---:|---:|---:|---:|---:|
| `stationary` (`ρ=0.25`) | 2,000 × 10 | 68 | `0.0340` | **`0.0413`** | 0 |
| `repeated_caps` (`2 → 200`) | 2,000 × 10 | 44 | `0.0220` | **`0.0281`** | 44 |
| `missing_direction` ($W_\pm$) | 1,000 | **0** | **`0.0000`** | — | **1,000** |

## #7 · High · Streamed INT4 top-K + FP32 reranking (`N = 100,000, d = 384`, 50 queries)

- `packed_int4_bytes`: `19.4 MB`, `traced_extra_peak_bytes`: `23.1 MB` (`42.5 MB` combined vs `153.6 MB` FP32 = **72.3% lower**)
- `scan_ms`: `153.3 ms` (`chunk = 4,096`)
- FP32 top-1 agreement: **`@8 = 50/50`**, **`@16 = 50/50`**, **`@32 = 50/50`**

## #8 · High · Full integrated lifecycle parity (read-only vs uninterrupted vs interrupted)

Combines crash post-`mem.json`, overtaking `f0:v2` (draining `v1` first), stale `f0:v1b` rejection, missing-direction `defer`, resumable `f1:v1` (`cap=1 → 1`), 100 subsequent writes (`w2..w101`), and replay of `f0:v1`:

- `exact_parity` (uninterrupted == interrupted): **`True`**
- `version`: **`103`**, `journal_records`: **`103`**, `replay_v1_ver`: **`1`**, `amb`: **`defer`**, `stale`: **`stale_rejected`**
