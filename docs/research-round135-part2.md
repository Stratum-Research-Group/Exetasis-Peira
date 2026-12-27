# Research Round 135 (Part 2) — Incremental/Skipped-Rev/Retry 1k Trial & Unsupervised Layout Locality (`btrfs`)

Completes remaining Round 135 items (**#4, #6**) from review commit `68a1e8f` against parent `10d2456fe3852e43d6433974f65279050383d493`.

## Summary

- **Worker:** `round135_worker.py` (`worker_sha256`: `dd6146d6921c846ce415f367b29803bc629b2d05c2e0c70f4d645950131fe963`).
- **Script:** `research_round135_part2.py` (`OPENBLAS_NUM_THREADS=2`, `27.95s`, `script_sha256`: `abd8bfaeb667b9beb1912311f022cbdb04c54e6ae3d077d27b243288bb685c6b`).
- **Artifact:** `runs_v3/research_round135_part2/results.json` (`SHA-256: 87ad07eb52cffa9d0f0479e56e3c156216b0ca4edda0eef5794d0072a73b4a6b`, `MANIFEST.sha256`: `results.json: OK`).

## #4 · High · 1,000-session incremental / skipped-revision / retry / competing-fact replay

Every session runs `8 → 16 → 32` incremental arrivals, skips a revision on proposal 2, retries every proposal once, and interleaves a competing write on `fact 1` every 10th session:

- `strict_improvements`: **`1,000 / 1,000`**
- `breakeven`: **`11`**
- **`strict_harm`:** **`0 / 1,000`**
- `non_imp_sessions`: **`11 / 1,000`** (**`one_sided_95_upper = 0.0179 <= 0.05`**)
- **`recon_err`:** **`0 / 1,000`**
- **`sql_err`:** **`0 / 1,000`**
- `ok`: **`True`**

## #6 · High · Unsupervised learned-layout locality (`100k × 384`, `1,000` true clusters, `k_learn = 128`, `btrfs`)

| Layout | Read calls | Unique 4KB pages | `read_bytes` | `p50` (ms) | `p95` (ms) |
|---|---:|---:|---:|---:|---:|
| `random_layout` | `3,999` | `5,029` | `19,931,136 B` | `1.399` | `2.031` |
| `learned_layout` | `3,996` (`-0.1%`) | `4,970` (`-1.2%`) | `19,763,200 B` | `1.342` | **`1.597`** |

- **Fit time (`3`-iter k-means, `k = 128`):** `461.0 ms`.
- **Honest assessment:** Coarse `k = 128` unsupervised k-means barely merges pages (`-0.1%` calls, `-1.2%` unique pages) compared to the oracle `47.7%` merge gain when true cluster membership (`k = 1,000`) is known. Finer learned partitioning (`k ≈ 1,000`) is required before layout reordering captures significant merge savings.
