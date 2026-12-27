# Research Round 145 — Revision-Bound Reconstruction, Store Identity & Immutable Provenance

Addressing review **`8cd126e`** Critical items `#1`, `#2`, and `#3` (parent commit **`e96fbb9c5c897bf89ee01682dc1a76ed67a1b024`**).

## Artifacts & Verification
- **Worker:** `round145_worker.py` (SHA-256: `3df98e3f8040367d15a88aabcb81054867fdf965fc00e21306f273cf4069f94d`)
- **Script:** `research_round145.py` (SHA-256: `b9866383b1cd3f51af22daf5cabafb432d3b571450afb30d8651113c00c80e1a`)
- **Results:** `runs_v3/research_round145/results.json` (SHA-256: `add4a4f2240601ae021d59c057a24423c2b4bf916ebfbd2ff0a7f26a3970c41e`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.11 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Revision-Bound Reconstruction & Rollback Prevention
After reconstructing `fact 0` to `0.125` with `proof_A` and advancing to `0.425`:
- `same_proof_replayed`: **`true`** (preserves `mem0 = 0.425`, `idx0 = 0.42500001192092896`)
- `different_proof_blocked`: **`true`** (`ValueError` raised for `proof_B`; zero rollback, `ok: true`)

### #2 (Critical) — Checkpoint & Eligibility Metadata Identity
`bind_store_identity` binds a shared `store_id` in both `stg.db:store_meta` and `<ck_p>.meta.json`. `retrieve_eligible_top_k` rejects:
- `empty_db_rejected`: **`true`**
- `swapped_db_rejected`: **`true`**
- `missing_sidecar_rejected`: **`true`** (`ok: true`)

### #3 (Critical) — Immutable Transactional Replacement Provenance
`record_replacement_link_immutable` replaces `INSERT OR REPLACE` with insert-only verification:
- `conflict_rejected`: **`true`** (`ValueError` raised on conflicting overwrite)
- `kept_row`: `["succ", "1e8cdffff5cfa2192ec11eec2e05e556cd5fc92233fa0c6c547d62628d688896", "accept"]` (`ok: true`)

## Remaining Open Items (Round 145 Part 2)
- `#4` (High): Packed top-k edge-case verification (all ineligible, `k > eligible`, duplicates, zero query).
- `#5` (High): Mathematical identification of the memory–latency crossover across `MemoryMax` caps (`64M, 96M, 128M, 192M, 256M`).
- `#6` (High): Real-world retrieval under constrained memory.
