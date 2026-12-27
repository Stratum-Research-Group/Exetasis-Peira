# Research Round 149 (Part 2) — Two Independent Same-Fact Corruption Incidents

Addressing review **`ab7b72f`** Critical item `#3` (parent commit **`bc55ab95edb88d4fa2bb89ea58af71e3be321b2d`**).

## Artifacts & Verification
- **Worker:** `round149_worker.py` (SHA-256: `8401630c094ecbcb731a009b2780dff4c7739c04b66a73a259dd34c9129b616e`)
- **Script:** `research_round149_part2.py` (SHA-256: `1466b5729ba9082f2afde20d75532982b2a67f6087c66deb727a14aabafe9732`)
- **Results:** `runs_v3/research_round149_part2/results.json` (SHA-256: `35ccaf4eed652a8140624b71d7424fbb9e8e5f08d465c5758448b598484801cc`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.09 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #3 (Critical) — Two Independent Same-Fact Corruption Incidents (`fact 0`)
- Verified with zero manual SQL writes to `row_eligibility`:
  - **Incident 1:** `inc1_status = "unresolved_corrupt"`
  - **Healthy-fact guard:** `healthy_blocked = true`
  - **Incident 2 (same `fact 0`):** `inc2_status = "unresolved_corrupt"`, `inc2_eligible = false`
  - **Retrieval after Incident 2:** `top1_after_inc2 = { fact_id: 1, score: 0.30000001192092896 }` (corrupted `fact 0` excluded)
  - **Write guard:** `fact0_write_blocked = true`
  - **Verdict:** `ok: true`

## Remaining Open Items
- `#6` (High): Real-world retrieval under constrained physical memory (pending external SciFact / NFCorpus corpus staging locally).
