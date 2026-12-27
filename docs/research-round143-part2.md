# Research Round 143 (Part 2) — Eligibility-Aware Packed Top-k & Atomic Replacement Provenance

Completing Round 143 items `#4` and `#5` from review **`7692680`** (parent commit **`056699b726d348822c76b13dd0caaec103369a4e`**).

## Artifacts & Verification
- **Worker:** `round143_worker.py` (unchanged, SHA-256: `9bf2736ee414f16eabaad2bea6cdfa9fe2d4d250c1e14ab618f0cb83c438e558`)
- **Script:** `research_round143_part2.py` (SHA-256: `2481d49e52f1620ee73e29669897b577c505d9b6ee2816c9400ebe8d60100f5b`)
- **Results:** `runs_v3/research_round143_part2/results.json` (SHA-256: `7ba72a5309e2c9255ffde37afb939dd3593e58dee28ac8ece286250caf3f9ff2`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.60 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -march=native`)

## Results Summary

### #4 (High) — Eligibility-Aware Packed INT4 Fused C Top-k Retrieval (`10k × 384`, `100` Queries)
With `5%` random rows **plus every query's raw top-1 winner** masked ineligible in `fused_int4_dot_norm_f64_masked`, using `k`-th largest lower bound + `k`-th largest exact seed score + outward-rounded Higham margin:
- **`ineligible_returned`:** **`0`**
- **`agree_top1`:** **`100 / 100`**
- **`agree_top5`:** **`100 / 100`** (`ok: true`)

### #5 (High) — Atomic Replacement Provenance
- `replacement_links`: `[["r_harm", "succ", "reject"], ["r_help", "succ", "accept"]]`
- `ckpt_version == journal_count`: **`4 == 4`** (`ok: true`)

## Remaining Open Item
- `#6` (High): Equal-memory physical retrieval benchmarking with a standalone launcher / cgroup `memory.peak`.
