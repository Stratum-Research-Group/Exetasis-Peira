# Research Round 158 (Part 3) — Reader Availability & Cross-Domain Selector (SciFact & NFCorpus)

Closes the final two items (`#4`, `#7`) from review **`93605ea`** (parent commit **`09eae44642362d98f3908459aa86df16004f800a`**). **All `8 / 8` Round 158 items from review `93605ea` are now complete and verified (`all_ok: true`).**

## Artifacts & Verification
- **Worker:** `round158_worker.py` (SHA-256: `ebdbb6d26bb91ac181ddb4762650b92f66538ef9ba9f3e1ea084e3af37181431`)
- **Script:** `research_round158_part3.py` (SHA-256: `b79228945766fe7fe7ab5dc89363112bb9196e2c9794311de0684b90091d818a`)
- **Results:** `runs_v3/research_round158_part3/results.json` (SHA-256: `b10f6ec4376f43eaf1a1182783420495dacb93755866a4bf2ff720c68d45f404`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `32.68 s` (`OPENBLAS_NUM_THREADS=2`, Linux, CUDA `all-MiniLM-L6-v2` offline cache)

## Results Summary
- **`#4` (Critical) — Reader availability across `{0, 5, 25, 100} ms` delays:**
  - Immediate pre-reconciliation reads **always refused** (`unverified_reads = 0`); `100%` recovered to **`fact 0 = 0.125`** across all four delays (`ok = true`).
- **`#7` (High) — Cross-domain executed probe-driven precision selection (`50` train probes → disjoint `test`):**
  - **SciFact (`5,183` docs, `300` test):** chose **`int8`** (`7.7` vs `13.4 ms` probe), eval **`45.7` vs `79.0 ms` (`1.73×` faster)**, `correct = true`.
  - **NFCorpus (`3,633` docs, `323` test):** chose **`int8`** (`6.0` vs `10.9 ms` probe), eval **`34.1` vs `62.5 ms` (`1.83×` faster)**, `correct = true`.
