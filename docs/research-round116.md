# Research Round 116 — Idempotent Recovery, Committed-Memory Parity, Tighter Interval Bound, INT4 Shortlist Reranking, and Matched Temporal Baselines

Addresses review commit `5937ee461996bfb2a6cf87318053467db2c10b5a` against parent `3fafac470ef4d8c52843f60fc0a08b27195482ef`.

## Summary

- **Code changes (`manifold_v2.py`):**
  - Added `ImmutableIndexStoreV2.publish_batch_idempotent(...)` with persisted `committed_keys` inside checkpoints (exact-once publish per idempotency key; raises `ValueError` on conflicting `payload_hash`).
  - Added `tight_bound: bool = True` to `verify_probe_only_interval_bound(...)` using the `5937ee4` endpoint-residual tightening `min(sqrt(max(0, R_a - R_b)), ||(w_a^2 - w_b^2) * e_b / w_a||_2)`.
- **Unit tests:** `52/52 OK` (`test_manifold_v1.py` + `test_manifold_v2.py`, run with `OPENBLAS_NUM_THREADS=2`).
- **Benchmark:** `OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 ~/clutch-venv/bin/python research_round116.py` (`9.71s`).
- **Artifact:** `runs_v3/research_round116/results.json` (`SHA-256: c6bb0649ffbf828443d084baaa8bcfc6f0d1fab8ee6cd3a1c3737dac3ca07db4`).

## Q1 · Critical · Idempotent recovery across the checkpoint-to-log gap

Single recovery entry point `_idempotent_worker` (no crash-stage label) replayed after `os._exit(73)` immediately following `save_checkpoint`:

| Step | Exit code | Index version | Log records | Reservations | `memory[0,0]` | `index[0,0]` |
|---|---:|---:|---:|---:|---:|---:|
| `gap` (crash after save) | 73 | **1** | 0 | 1 | `0.3` | `0.3` |
| `retry_1` | 0 | **1** | **1** | 1 | `0.3` | `0.3` |
| `retry_2` | 0 | **1** | **1** | 1 | `0.3` | `0.3` |

Conflicting payload retry (`CONFLICT` vs `same`) exited nonzero with `ValueError`.

## Q2 · Critical · Committed-memory parity

Delta was derived directly from the committed vector (`delta = (0.7 * m_old + 0.3 * prop) - m_old = [0.3, 0, 0, 0]`) before calling `verify_probe_only_interval_bound` (`accept`, `evals = 2`, `bound = 0.41297`). Provisional memory and published index both expose **`0.3`** (`exact_parity = True`).

## Q3 · High · Tighter endpoint-residual interval bound

500 draws/cell (`max_evals = 300`), compared against a 2,001-point diagnostic grid:

| Design | β | Dense 2001 | Original a/r/d | Tight a/r/d | Denied by 2001 | Evals p95 (orig → tight) | Lat p95 ms (orig → tight) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stress | 0.15 | 20 | 18 / 480 / 2 | **20 / 480 / 0** | 0 | 2.0 → 2.0 | 0.34 → 0.25 |
| Stress | 0.19 | 162 | 147 / 337 / 16 | **162 / 338 / 0** | 0 | 127.1 → **32.05** | 3.07 → **1.07** |
| Stress | 0.25 | 432 | 423 / 68 / 9 | **432 / 68 / 0** | 0 | 89.35 → **31.05** | 2.35 → **1.09** |
| Fresh rot | 0.15 | 8 | 8 / 492 / 0 | **8 / 492 / 0** | 0 | 2.0 → 2.0 | 0.26 → 0.27 |
| Fresh rot | 0.19 | 82 | 71 / 418 / 11 | **81 / 418 / 1** | 0 | 74.15 → **28.00** | 2.06 → **0.94** |
| Fresh rot | 0.25 | 314 | 302 / 186 / 12 | **314 / 186 / 0** | 0 | 121.5 → **32.05** | 3.54 → **1.17** |

Across all 3,000 draws: **0** disagreements with the 2,001-point grid, deferrals dropped from **50 → 1**, and p95 evaluations fell by **2.9–4.0×**.

## Q4 · High · Packed INT4 shortlist + selective FP32 reranking

Report-disjoint `all-MiniLM-L6-v2` (160 eval docs; `INT4 = 31,040 B`, `INT8 = 61,440 B`, `FP32 backing = 245,760 B`):

| Prefix | INT4/FP32 r1 agree | FP32 winner in @2 / @4 / @8 | Gold INT4 | Gold INT4→rr4 | Gold INT8 | Gold FP32 | rr4 agree | rr4 batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30% | 156/160 | 159 / **160** / 160 | 124 | **125** | 125 | 125 | **160/160** | 0.44 |
| 60% | 145/160 | 160 / **160** / 160 | 143 | **142** | 142 | 142 | **160/160** | 0.65 |
| 90% | 160/160 | 160 / **160** / 160 | 147 | **147** | 147 | 147 | **160/160** | 0.49 |

Reranking only the top-4 INT4 candidates achieves **480/480** exact FP32 top-1 agreement across all three prefix lengths in `<0.65 ms` per 160-query batch.

## Q5 · High · Matched temporal baselines (frequency × period)

Threshold frozen on 20 dev streams (`frozen_threshold = 0.005`), evaluated on 40 held-out streams (`switches_on = 214`, `switches_off = 134`):

| Cell | `n_obs` | `last_label_decay` | `neutral` | `r115_decay` | `r115_signed` | `selective` |
|---|---:|---:|---:|---:|---:|---:|
| `hot_150` | 17,687 | 0.3129 | **0.2500** | 0.3144 | 0.3162 | 0.3152 |
| `hot_750` | 17,510 | 0.1477 | 0.2500 | 0.1660 | **0.1183** | 0.1282 |
| `rare_150` | 4,457 | 0.3747 | **0.2500** | 0.3544 | 0.3502 | 0.3802 |
| `rare_750` | 4,346 | **0.1497** | 0.2500 | 0.1994 | 0.1746 | 0.1521 |

`neutral` (`0.2500`) beats every adaptive/decay predictor whenever the reversal period (`150`) is faster than the decay/audit horizon. Recommendation: keep `neutral` available as a fallback and keep autonomous permanent writes in shadow mode.
