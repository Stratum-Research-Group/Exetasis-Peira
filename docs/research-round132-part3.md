# Research Round 132 (Part 3) — 120 Actual Crashes Across Pre/Post Journal & Completion Cuts (Linux) + `POSIX_FADV_DONTNEED` Memmap Study

Addresses High item **#6** (Linux) from review commit `a3b5540` against parent `d910c5a4298102dda61cce8166e60f9b807cca1b`.

## Summary

- **Script:** `research_round132_part3.py` (`OPENBLAS_NUM_THREADS=2`, `32.03s`, `script_sha256`: `1f936f23fd311796d68090b2d63009085022134e4a9fc78c200b227b35d23351`).
- **Artifact:** `runs_v3/research_round132_part3/results.json` (`SHA-256: 35791d7397b9f6225870413c82d53899e3d15c7720bf2261dac025353ad145fd`, `MANIFEST.sha256`: `results.json: OK`).

## #6a · High · 30 actual crashes × 4 cuts = 120 runs (Linux, 2 active waiters)

Ready-flag handshake guarantees writer 1 (`f0:v1`) enters the exact cut before writers 2 (`f0:v2`) and 3 (`f1:v1`) contend behind the lock, exiting `73`, followed by double recovery of `f0:v1` and late ID `f0:v0_late`:

| Cut | Actual crashes | Passed | `ok` |
|---|---:|---:|---|
| `pre_journal` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `post_journal` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `pre_completion` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `post_completion` | **`30 / 30`** | **`30 / 30`** | **`True`** |

- **`total_actual_crashes`: `120 / 120`**, **`ok`: `True`** (every run reconciled to `ver=3, jnl=3, spent=0.0375, pend=0, f0=0.51, f1=0.30`).

## #6b · High · `memmap` retrieval study with `/proc/self/io` & `getrusage` (`153.6 MB`, `n_q = 250`)

| Mode | Policy | Agree | `p50` (ms) | `p95` (ms) | `p99` (ms) | Minor faults | Major faults | `read_bytes` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `evicted_fadvise` | `f16` | `250/250` | `0.0320` | `0.0614` | `0.0801` | `1,927` | `0` | `0` |
| `evicted_fadvise` | `f32` | `250/250` | `0.0330` | `0.1038` | `0.1315` | `2,275` | `0` | `0` |
| `evicted_fadvise` | `adapt` | `250/250` | `0.0303` | `0.0890` | `0.1146` | `2,242` | `0` | `0` |
| `warm` | `f16` | `250/250` | `0.0440` | `0.0700` | `0.0753` | `1,927` | `0` | `0` |
| `warm` | `f32` | `250/250` | `0.0471` | `0.1043` | `0.1255` | `2,273` | `0` | `0` |
| `warm` | `adapt` | `250/250` | `0.0329` | `0.1286` | `0.1482` | `2,242` | `0` | `0` |

**Honest status:** Even after unprivileged `POSIX_FADV_DONTNEED`, `/proc/self/io` reported **`read_bytes_delta = 0`** and **`major_faults = 0`** (the temp file remained in RAM / page cache). Per review `a3b5540`, physical-read retrieval remains **open** until run against a backing store / working set that actually induces non-zero hard faults and disk reads.
