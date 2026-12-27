# Research Round 129 (Part 2) — Three-Writer Contention with Late IDs, Frozen OOD Selector, and Memmap Page-Fault Counters

Completes remaining Round 129 items (**#3, #5, #6**) from review commit `af71386` against parent `db56299f171ad51eb4aa2df84781d62918007570`.

## Summary

- **Script:** `research_round129_part2.py` (`OPENBLAS_NUM_THREADS=2`, `2.18s`, `script_sha256`: `62edd56e2358e5ada96e731627cb9aea8750281cef924f1026d8c3e0583db588`).
- **Artifact:** `runs_v3/research_round129_part2/results.json` (`SHA-256: d1367da0da6c1b6b7f2194d628568117ce7b373649f05065b18964d43112fd32`, `MANIFEST.sha256`: `results.json: OK`).

## #3 · Critical · 3 competing writers + crash after `idx.npz` replace + double recovery + late ID

Writers `f0:v1` (crashes `73` after `idx.npz` replace), `f0:v2`, and `f1:v1` spawned concurrently, followed by double recovery of `f0:v1` and a distinct late ID `f0:v0_late`:

- `rcs`: **`[73, 0, 0]`**
- `final_version`: **`3`** (`journal_len = 3`)
- `ledger_spent`: **`0.0375 <= 0.05`**
- `fact0_mem / fact0_index`: **`0.51 / float32(0.51)`** (no rollback by late ID)
- `fact1_index`: **`float32(0.30)`**
- `pending_after`: **`0`**
- `ok`: **`True`**

## #5 · High · Frozen Round 128 zero-probe selector on unseen `d = 256` & `n_q ∈ {16, 64, 128}`

Using exact frozen weights from `runs_v3/research_round128/results.json` (`[-42.3724, 56.9464, -5.0864]`) with rotated execution order across `6` unseen workloads:

- **Exact ID agreement:** **`416 / 416`**
- **`p95` latency:** `blas = 2.40 ms`, **`routed_frozen = 2.45 ms`** (`regret = +0.05 ms`), `packed = 6.29 ms`

## #6 · High · Order-balanced independent-replica FP32 `memmap` with Linux page-fault counters

| Policy | FP32 agreement | `p50` (ms) | `p95` (ms) | `p99` (ms) | Minor faults | Major faults |
|---|---:|---:|---:|---:|---:|---:|
| Fixed `@16` | **`250 / 250`** | `0.0357` | **`0.0818`** | `0.0913` | `1,928` | `0` |
| Fixed `@32` | **`250 / 250`** | `0.0355` | `0.1355` | `0.1627` | `2,272` | `0` |
| Adaptive `16 → 32` | **`250 / 250`** | `0.0357` | `0.1250` | `0.1596` | `2,247` | `0` |

*Cache state note:* Replicas were newly written into the OS page cache (`major_faults = 0`). Testing with working set exceeding physical RAM remains open.
