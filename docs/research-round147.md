# Research Round 147 — Auto Checkpoint Digest, Repeated Repair Incidents, Integrated Provenance & Certified Masked Top-k

Addressing review **`6bdaa19`** Critical items `#1`, `#2`, outstanding Round 146 `#3`, and High item `#3` (parent commit **`d1d25895db2e1bcb71da109dc4c0240085fabe86`**).

## Artifacts & Verification
- **Worker:** `round147_worker.py` (SHA-256: `2c9f10ccd8342f9841f17a26733edcef57c47c792dc7c8e0a3b3cc99d31df53e`)
- **Script:** `research_round147.py` (SHA-256: `af3b1006227a69dd1e30400ccc7ad975669cc2473c160383d4e2ccbb0123bf4e`)
- **Results:** `runs_v3/research_round147/results.json` (SHA-256: `30e06de949eabeff084c096841577406faa9d7682ead5756a86cf26801b17ee7`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `1.91 s` (`OPENBLAS_NUM_THREADS=2`, Linux, `gcc -O3 -march=native`)

## Results Summary

### #1 (Critical) — Automatic Checkpoint Identity, Generation & Digest Publication
`unified_staged_worker_v147` and `reconstruct_origin_verified_v147` automatically publish both `ckpt_version` and `ckpt_sha256` to `stg.db:store_meta` and `<ck_p>.meta.json`.
- Swapping in a **same-version foreign checkpoint** (same `store_id` sidecar, same `_version`, altered `_Y[0,0] = 9.999`) caused `retrieve_eligible_top_k` to raise `ValueError` (**`same_version_foreign_rejected: true`**, `ok: true`).

### #2 (Critical) & R146 #3 — Safe Repeated Quarantine Incidents & Integrated Provenance
- Incident 1 (`proof_1`, `0.125`): succeeded.
- Healthy-fact guard (`proof_2`, `0.250` while `fact 0` is healthy): rejected (**`healthy_blocked: true`**).
- Integrated `replaces_prop_id="succ"` inside `unified_staged_worker_v147`: **`["r_help_v147", "succ", "accept", "committed"]`**.
- Incident 2 (newly marked `unresolved_corrupt`, no `pending` repair): `proof_2` (`0.250`) succeeded cleanly (**`final_mem0 = 0.25`**, **`eligible = true`**, **`ckpt_version = 5 == journal_count = 5`**).

### #3 (High) — Mathematically Certified Masked INT4 Top-k (`10k` Vectors, `100` Queries, `5%` + Raw Top-1 Masked)
| Dim `d` | Raw INT4 Top-1 | Naive Rerank-16 Exact Top-5 | **Certified Higham-Bounded Top-5** | Mean Certified Candidates | OK |
| ---: | ---: | ---: | ---: | ---: | --- |
| `32` | `8 / 100` | `2 / 100` | **`100 / 100`** | `94.03` (`0.94%`) | `true` |
| `384` | `34 / 100` | `43 / 100` | **`100 / 100`** | `94.06` (`0.94%`) | `true` |

## Remaining Open Items
- `#4` (High): Independent multi-repetition memory and latency crossover characterisation.
- R146 `#6` (High): Real-world corpus retrieval under physical memory constraints (pending external corpus staging).
