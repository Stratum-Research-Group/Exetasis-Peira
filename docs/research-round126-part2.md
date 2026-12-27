# Research Round 126 (Part 2) — Learned Imbalanced Geometric Routing and Concurrent-Reader Lifecycle Parity

Completes remaining Round 126 High items (**#6, #7**) from review commit `70ec04d70e9c2f0ca232103686b970035b9caac` against parent `b6dbbaee12327719aac709f683e972f6cf419dc1`.

## Summary

- **Script:** `research_round126_part2.py` (`OPENBLAS_NUM_THREADS=2`, `2.68s`, `script_sha256`: `9487450f75c532dc8c2ac7fc643d602d460d0b4efc4686d6d11cd8d148bc839f`).
- **Artifact:** `runs_v3/research_round126_part2/results.json` (`SHA-256: d9697648f268c82bdee6c29d01eb2da0830f7d40397e8f117727fe269f3bf927`).
- **Verification:** `sha256sum -c MANIFEST.sha256` → `results.json: OK`.

## #6 · High · Learned imbalanced 384D geometric routing (`N = 4,096, d = 384, k = 32, n_q = 64`)

3-iteration learned k-means clustering over Dirichlet-imbalanced clusters (no ground-truth cluster labels), comparing online spherical-cap search against exhaustive BLAS winner IDs:

| Noise `r` | Nonempty tiles | Exact ID agreement | Skip fraction | Online (ms) | BLAS (ms) |
|---|---:|---:|---:|---:|---:|
| `0.50` | `32` | **`64 / 64`** | `0.8252` | `14.84` | `2.82` |
| `0.70` | `30` | **`64 / 64`** | `0.6776` | `23.71` | `2.19` |
| `0.74` | `31` | **`64 / 64`** | `0.6371` | `25.45` | `4.29` |
| `0.80` | `32` | **`64 / 64`** | `0.3652` | `33.54` | `2.34` |

Every tested condition achieved **100% (`64/64`) exact winner ID agreement**. Under imbalanced 3-iter k-means clusters at `N = 4,096`, the Python loop overhead keeps online spherical-cap search slower than single-call BLAS (`14.84–33.54 ms` vs `2.19–4.29 ms`).

## #7 · High · Complete 102-write lifecycle parity with concurrent snapshot readers

Uninterrupted vs interrupted (forced `os._exit(73)` after `mem.json` replace on `f0:v1`, followed by `f0:v2` and 100 writes `w2..w101`), while a background `threading.Thread` continuously reads immutable checkpoints via `ImmutableIndexStoreV2.load_checkpoint(...).snapshot_and_score(...)`:

- `index_equal`: **`True`**
- `memory_equal`: **`True`**
- `journal_equal`: **`True`**
- `version_equal`: **`True`** (`version = 102`)
- `ledger_spent_equal`: **`True`** (`ledger_spent = 0.04951456310679612`)
- `pending_after`: **`0`**
- `reader_counts`: **`105 / 79`** (`reader_errors`: **`0 / 0`**)
- `ok`: **`True`**
