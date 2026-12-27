# Research Round 115 — Interval Branch-and-Bound, Packed INT4 Retrieval, Interrupted Recovery, and Selective Temporal Switching

Addresses review commit `8484e76c59460971b92923b9c50b1dce6f9c7ecd` against parent `10469e49ef91e025da3dfe67cdaa96d4cf0e6fab`.

## Summary

- **Code changes:** Added `verify_probe_only_interval_bound(...)` to `manifold_v2.py` implementing the exact Cauchy–Schwarz lower bound over `[rho_lo, rho_hi]`, plus three regression tests in `test_manifold_v2.py` (`50/50 OK`).
- **Benchmark:** `OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 ~/clutch-venv/bin/python research_round115.py` (`51.68s`).
- **Artifact:** `runs_v3/research_round115/results.json` (`SHA-256: c8c9f3d142d89965ff84076c4bfbc8adddf0122b0b0c5f9d3cc422c5d3731647`).

## Q1 · Critical · Narrow-dip counterexample & interval bound

On the exact `8484e76` seven-batch design `[1, 2, 4, 8, 32, 256, 2048]`:

| Method | Decision | Worst ρ | Margin / Bound | Evals |
|---|---|---:|---:|---:|
| `verify_probe_only_minimax_corr` (`grid_n=101`) | Accept | `1.000000` | `+0.00005613` | — |
| Direct `verify_probe_only` (`batch_corr=0.002`) | Reject | `0.002000` | `-0.00005613` | — |
| `verify_probe_only_minimax_corr` (`grid_n=1001`) | Reject | `0.004522` | `-0.00032833` | — |
| `verify_probe_only_interval_bound` | **Reject** | `0.007813` | `-0.00019128` | **9** |

Zero-padding invariance (`1` col vs `6` cols with 5 zeros) matched identically: `bound = 0.13723191216968805`, `evals = 2`.

## Q2 · High · Power, abstention, evaluations, and latency

500 fresh Gaussian draws per cell at true `ρ = 0.25`, `max_evals = 300`:

| Design | β | IB Accept / Reject / Defer | MM101 Accept | Known ρ Accept | IB Accept Denied by MM101 | Evals med / p95 | IB p50 / p95 (ms) | MM101 p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stress | 0.15 | 18 / 480 / 2 | 20 | 26 | 0 | 1.0 / 2.0 | 0.19 / 0.35 | 19.48 / 22.37 |
| Stress | 0.19 | 147 / 337 / 16 | 162 | 218 | 0 | 2.0 / 127.1 | 0.25 / 3.74 | 20.74 / 35.84 |
| Stress | 0.25 | 423 / 68 / 9 | 432 | 484 | 0 | 9.0 / 89.3 | 0.42 / 3.18 | 20.49 / 23.84 |
| R114 | 0.15 | 12 / 488 / 0 | 12 | 17 | 0 | 1.0 / 1.0 | 0.09 / 0.17 | 6.98 / 9.31 |
| R114 | 0.19 | 87 / 410 / 3 | 90 | 161 | 0 | 1.0 / 29.0 | 0.10 / 0.76 | 6.96 / 8.12 |
| R114 | 0.25 | 376 / 118 / 6 | 382 | 455 | 0 | 6.0 / 75.1 | 0.23 / 2.11 | 7.41 / 9.43 |

`verify_probe_only_interval_bound` had **0** accepts denied by the 101-point minimax grid across all 3,000 draws and ran **32–100× faster** at median latency.

## Q3 · High · Packed 4-bit (INT4) vs INT8 vs FP32 retrieval

Report-disjoint `all-MiniLM-L6-v2` (56 fit reports / 18 eval reports, 160 docs each). Actual signed INT4 packing (2 nibbles/byte in `[-7, 7]` + 1 FP16 scale/vector = `194 B/vec`, exact pack/unpack roundtrip verified, decode latency `p50 = 0.036 ms`, `p95 = 0.040 ms`).

| Representation | B/vec | Proj (B) | Total (160 docs) | 30% Top-1 (raw / ren) | 60% Top-1 (raw / ren) | 90% Top-1 (raw / ren) |
|---|---:|---:|---:|---:|---:|---:|
| `32D_FP32` | 128 | 49,152 | 69,632 | 98 / 98 | 128 / 128 | 145 / 145 |
| `128D_INT8` | 128 | 196,608 | 217,088 | 117 / 117 | 139 / 139 | 146 / 146 |
| `64D_FP32` | 256 | 98,304 | 139,264 | 113 / 113 | 135 / 135 | 146 / 146 |
| `384D_INT8` | 384 | 0 | 61,440 | 125 / 125 | 143 / 142 | 147 / 147 |
| **`384D_INT4`** | **194** | **0** | **31,040** | **125 / 124** | **142 / 143** | **144 / 147** |
| `384D_FP32` | 1,536 | 0 | 245,760 | 125 / 125 | 142 / 142 | 147 / 147 |

At 90% prefix, renormalizing decoded `384D_INT4` restores `144 → 147/160` (matching `384D_FP32` at 87.4% lower vector storage and zero projection matrix bytes).

## Q4 · Critical · Interrupted publication recovery

Separate OS worker subprocesses were terminated via `os._exit(137)` after reservation (`doc_0`), after provisional resolution (`doc_1`, `doc_2`), after durable index checkpoint save (`doc_3`), and before acknowledgement (`doc_4`), with `doc_5` completing normally (marginal `alpha`-budgeted decisions: `4/6` accepted, `2/6` rejected).

- `conflict_payload_rejected`: `True`
- `index_exact_match`: `True`
- `version_exact_match`: `True`
- `memory_exact_match`: `True`
- `ledger_total_spent_match`: `True` (`0.04285714285714286`)
- `exact_one_pub_per_accept`: `True`

## Q5 · Medium · Selective per-fact temporal switching

Threshold frozen on 20 separate dev streams (`seed=115500` → `frozen_threshold = 0.030`), evaluated on 40 held-out streams (`seed=115599`) with heterogeneous periods `[150, 750, 250, 1200, 180, 600]` and irregular delays `{20, 80, 180}`:

| Policy | Frequent MSE | Rare MSE |
|---|---:|---:|
| Watermarked `decay_250` | `0.2412` | `0.2952` |
| Always signed | `0.2111` | `0.3070` |
| Selective switch (`0.030`) | `0.2365` | `0.2969` |

`sel_minus_decay`: frequent `-0.0047`, rare `+0.0017`. Switch rate: `0.6958/fact`. Stale updates blocked by issue-time watermark: `5,756`. Recommendation: keep watermarked `decay_250` as default conservative baseline.
