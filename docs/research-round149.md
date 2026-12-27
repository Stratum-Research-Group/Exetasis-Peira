# Research Round 149 — Readable Recovery, Atomic Provenance, Sparse-Mask Top-k & Autonomous Precision Selection

Addressing review **`ab7b72f`** Critical items `#1`–`#2` and High items `#4`–`#5` (parent commit **`9ae19c8e544c3ae0eb12a2d1e61836946503600a`**).

## Artifacts & Verification
- **Worker:** `round149_worker.py` (SHA-256 recorded in `runs_v3/research_round149/results.json`)
- **Script:** `research_round149.py` (SHA-256 recorded in `runs_v3/research_round149/results.json`)
- **Results:** `runs_v3/research_round149/results.json` (SHA-256: `b3ed46e4a4e154838cccf13f2ce34ecee8a2140a735cafa5becb91865f2dfe95`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `2.28 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 & #2 (Critical) — Readable Recovery & Atomic Proposal+Provenance Creation
- `put_proposal` now inserts into `proposals` **and** `replacement_links` (and `trusted_origins`) inside **one SQLite transaction**.
- `status == "committed"` replay ensures `record_store_ckpt_state(ck_p, stg_p, int(st._version))` keeps `store_meta.ckpt_sha256` and `<ck_p>.meta.json` consistent after recovery.
- Crashes (`os.fork()` + `os._exit(73)`) at `after_stage_saved`, `after_idx_save`, and `after_journal`: **`3 / 3` passed** — `has_prop == has_link == 1` immediately post-crash, finalized to `('succ', 'accept', 'committed')` on retry, and `retrieve_eligible_top_k` read cleanly (`fact 0`, `0.425`) with matching `ckpt_sha256` (`ok: true`).

### #4 (High) — Unified Sparse-Mask Bounded Top-k (`k = 5`, `N = 100`)
- `elig_0 → 0`, `elig_1 → 1`, `elig_3 → 3`, `elig_100 → 5` (exact FP64 ordered top-k, `0` ineligible returns, `ok: true`).

### #5 (High) — Autonomous Geometry-Aware `INT4` / `INT8` Precision Selector (`d = 384`, `N = 10,000`, `50` Queries)
Zero exhaustive FP32 reference: probes `10` queries with `INT4` only; chooses `INT4` (`8×` compression) when mean candidate fraction `<= 2.0%`, otherwise switches to `INT8` (`4×` compression).

| Geometry | Probe `INT4` Cands | Autonomous Choice | Final Mean Cands | Exact Top-5 |
| --- | ---: | --- | ---: | --- |
| `s_0.01` | `100.0` | `INT4` (`8×`) | `100.0` | `50 / 50` |
| `s_0.05` | `98.1` | `INT4` (`8×`) | `98.5` | `50 / 50` |
| `s_0.06` | `94.9` | `INT4` (`8×`) | `95.7` | `50 / 50` |
| `s_0.07` | `90.8` | `INT4` (`8×`) | `91.7` | `50 / 50` |
| `s_0.08` | `88.6` | `INT4` (`8×`) | `89.5` | `50 / 50` |
| `s_0.10` | `109.7` | `INT4` (`8×`) | `133.5` | `50 / 50` |
| `s_0.20` | `1,808.6` | **`INT8` (`4×`)** | **`7.6`** | `50 / 50` |
| `isotropic` | `2,138.5` | **`INT8` (`4×`)** | **`8.0`** | `50 / 50` |

## Remaining Open Items
- `#3` (Critical): Two independent corruption incidents on the **same** fact with unknown origins.
- `#6` (High): Real-world retrieval under constrained physical memory (pending external corpus staging).
