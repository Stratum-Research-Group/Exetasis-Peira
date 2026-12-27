# Research Round 127 (Part 1) — Locked Checkpoint Hygiene, State-Bound Endpoint Reuse, and Contiguous Packed Geometric Indexing

Addresses Critical items **#1, #2** and High item **#6** from review commit `31fbbe3e7a6d5211d15f046d879fe9f8629c1526` against parent `833d58afe2c0668d3cbdb2ee0b2c597df166195c`.

## Summary

- **Checkpoint handle & lock fix (`manifold_v2.py`):** `ImmutableIndexStoreV2.load_checkpoint` now acquires `_dest_lock(dest)` + `_cross_process_file_lock(dest)` and wraps `np.load` in a `with` context manager so file handles are closed immediately and cannot race with `os.replace` on Windows. `save_checkpoint` adds a bounded retry on `PermissionError` around `os.replace`.
- **Cached-state binding fix (`manifold_v2.py`):** `verify_probe_only_interval_bound` now computes a SHA-256 `state_hash` binding `x, m, delta, X_probe, Y_probe, batch_ids, alpha, rho_lo, rho_hi, rcond, max_unobserved_frac, slack, tight_bound, two_sided_bound`, and verifier version `r127.v1`. Any missing or mismatched `state_hash` discards the incompatible cache and recomputes cleanly (preserving legitimate cap-1 resume on unchanged evidence and the empty-queue `defer` guard when `state_hash` matches).
- **Regression tests (`test_manifold_v2.py`):** Added `test_interval_bound_rejects_mismatched_cached_state` (exact `round126_endpoint.py` reproducer) and `test_load_checkpoint_concurrent_with_save_zero_errors`.
- **Unit tests:** **`60/60 OK`** (`test_manifold_v1.py` + `test_manifold_v2.py`, `OPENBLAS_NUM_THREADS=2`, `0.569s`).
- **Script:** `research_round127.py` (`OPENBLAS_NUM_THREADS=2`, `1.02s`, `script_sha256`: `fdcdc2c193283ff714c5886b84f24dac569c567f2da41f4af1d51415e5b28503`).
- **Artifact:** `runs_v3/research_round127/results.json` (`SHA-256: e7bd0f10d4e959bad82926bb6b84cf9a0a73e2f7f1a1430d08e545b01a27bf4b`, `MANIFEST.sha256`: `results.json: OK`).

## #1 · Critical · 30-run concurrent checkpoint reader/writer test (Linux)

- `runs`: **`30`** (`24` writes/run)
- `write_errors`: **`0`**
- `reader_errors`: **`0`**
- `total_reads`: **`800`** (serially exact snapshot score matrix asserted on every read)
- `min_distinct_generations`: **`15`**
- `max_reader_stall_ms`: **`3.06 ms`**
- `ok`: **`True`**

*Note:* Cross-platform Windows validation remains open pending reviewer replay on Windows.

## #2 · Critical · Exact `round126_endpoint.py` cached-state binding check

| `a` (modified batch-0 output) | Clean | Reused old state | Match |
|---:|---|---|---|
| `0.00` | `reject` | **`reject`** | **`True`** |
| `0.05` | `reject` | **`reject`** | **`True`** |
| `0.10` | `reject` | **`reject`** | **`True`** |
| `0.20` | `reject` | **`reject`** | **`True`** |
| `0.80` | `accept` | **`accept`** | **`True`** |

- `state_hash_present`: **`True`**
- `legitimate_resume` (unchanged evidence from `cap=1`): **`accept`**

## #6 · High · Single contiguous packed index with tile offsets (`N = 4,096, d = 384, k = 32, n_q = 64`)

| Noise `r` | Tile skip | Row skip | Exact ID agree | Pack (ms) | Packed online (ms) | Exhaustive BLAS (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `0.8252` | `0.7763` | **`64 / 64`** | `15.71` | **`3.43`** | `2.58` |
| `0.70` | `0.6776` | `0.5235` | **`64 / 64`** | `11.59` | **`7.17`** | `2.30` |
| `0.74` | `0.6371` | `0.6145` | **`64 / 64`** | `12.01` | **`6.60`** | `2.48` |
| `0.80` | `0.3652` | `0.2680` | **`64 / 64`** | `13.13` | **`10.00`** | `2.29` |

Single contiguous packing achieved a **`3.3–4.3×`** speedup over un-packed Round 126 Part 2 online search (`14.84–33.54 ms`) while keeping **100% (`64/64`)** exact winner ID parity. Exhaustive BLAS remains faster at `N = 4,096`.

## Remaining Round 127 items (for Part 2)

- `#3` Critical: Transaction-boundary process-exit matrix with competing writer & double recovery.
- `#4` Critical: 10k durable worker-level sessions under null and useful alternatives.
- `#5` High: Frozen-threshold retrieval benchmark with query 345 regression test & cold FP32 reads.
- `#7` High: Delayed corrections + continuous readers + full restart durable-state parity.
