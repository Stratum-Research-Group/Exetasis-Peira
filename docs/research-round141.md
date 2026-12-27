# Research Round 141 — Unified INT4 Codec (`-7.0`), Verified Safe Exclusion & Unknown Legacy Origin Preservation

Addressing review **`72eda55`** Critical items `#1`, `#2`, and `#3` (parent commit **`5b25de4a24ae85a987538ca71e11e7665cba8fe8`**).

## Artifacts & Verification
- **Worker:** `round141_worker.py` (SHA-256: `091541b87c59b53dcbe39ed8a8b306227d06ee5de500c5140c4aaeed16fca20c`)
- **Script:** `research_round141.py` (SHA-256: `ee520d034ee948b5f4575d69f2338d9cc50ddf329c5b4e6595a08254e229637e`)
- **Results:** `runs_v3/research_round141/results.json` (SHA-256: `a15268f7cd9a7b196940b9e0fef6be5df72d9061450390e0b7c5b56249113b59`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failed item)
- **Elapsed:** `15.94 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Results Summary

### #1 (Critical) — Unified INT4 Codec (Correction of Round 140 Part 2 Report Error)
In Round 140 Part 2, `_unpack_int4_lut` subtracted `8.0` instead of the reference codec's `7.0` (`max_unpack_diff = 0.036834716796875`). The report erroneously stated `0.0`. `research_round141.py` now derives `_INT4_LUT` directly from the reference codec's zero offset (`_REF_ZERO_OFFSET = 7.0`).

| Test | Max Diff | OK |
| --- | ---: | --- |
| All `256` packed byte values (every nibble `0..15` in low & high slots) | `0.0` | `true` |
| Extreme scales (`0.0`, `1e-6`, `1.0`, `1e3`) | `0.0` | `true` |
| Randomized `1,000 × 384` tile | `0.0` | `true` |

### #2 (Critical) — Safe Exclusion & Remeasured Linux `btrfs` I/O (Fixed `-7.0` Decoder)
- Rescaled (`1e-3`, `1.0`, `1e3`) + exact-duplicate tie test (`10k × 384`, `200` queries per scale): **`rescaled_dup_excluded_winners = 0`** (`ok: true`).
- Remeasured Linux `btrfs` disk-mapped exact rerank (`100k × 384`, `50` queries, fixed `-7.0` unified LUT decoder):

| `fadvise` | `packed + pread` `read_bytes` | Mean Candidates | `p95` ms | Agree |
| --- | ---: | ---: | ---: | --- |
| `POSIX_FADV_NORMAL` | `59.29 MB` | `100.0` | `135.55 ms` | `50/50` |
| `POSIX_FADV_RANDOM` | **`7.78 MB`** | `100.0` | `146.79 ms` | `50/50` |

### #3 (Critical) — Preserve Unknown Legacy Origins (`round141_worker.py`)
`round141_worker.py` removes the silent reset to `0.0` when an invalid legacy row predates the first committed proposal and no `trusted_origins` entry exists. It fails closed with `status = 'unresolved_corrupt'`, preserves existing memory/checkpoint state untouched, blocks further writes to the ambiguous row, and allows unrelated facts (`fact 1`) to proceed normally.

| Origin | `pred_0` (Unknown Origin) | `pred_1` (Verified Predecessor) | OK |
| ---: | --- | --- | --- |
| `0.000` | `unresolved_corrupt`, `blocked: true` (`mem0 = 0.600`) | `invalid_quarantined_repaired` (`mem0 = 0.300`) | `true` |
| `+0.125` | `unresolved_corrupt`, `blocked: true` (`mem0 = 0.725`) | `invalid_quarantined_repaired` (`mem0 = 0.425`) | `true` |
| `-0.125` | `unresolved_corrupt`, `blocked: true` (`mem0 = 0.475`) | `invalid_quarantined_repaired` (`mem0 = 0.175`) | `true` |
| `+0.100` | `unresolved_corrupt`, `blocked: true` (`mem0 = 0.700`) | `invalid_quarantined_repaired` (`mem0 = 0.400`) | `true` |

## Open Items (Round 141 Part 2)
- `#4` (High): Extended transaction recovery with exits before/after the initial SQLite repair commit and two waiting recovery writers.
- `#5` (High): Evidence provenance and dependent revalidation across a three-update chain.
- `#6` (High): Enforced equal-memory isolated-process retrieval benchmarking across reference unpack, corrected lookup, fused scoring, and direct FP32.
