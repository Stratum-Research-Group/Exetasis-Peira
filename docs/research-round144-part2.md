# Research Round 144 (Part 2) — Transactional Replacement Provenance

Completing Round 144 item `#4` from review **`912515a`** (parent commit **`01774f7c2f8d919071e94384e5c85310519e6797`**).

## Artifacts & Verification
- **Worker:** `round144_worker.py` (unchanged, SHA-256: `893268f2f6a3fd8d15993bf23bf435bc4cbd504d51e458a334103822e4a2fe56`)
- **Script:** `research_round144_part2.py` (SHA-256: `ec2d70b30b0a4474a1d63f84f1aa4b1c630c19714fe136a7e30e1b60549a4965`)
- **Results:** `runs_v3/research_round144_part2/results.json` (SHA-256: `3c6ea341e9648d49c3b0a16a92eb702ceef2e59858ce6907dab96a0b96bd65fb`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.15 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary
- **`exit_code`:** `73` (child exited immediately after committing `r_help` provenance)
- **`orphans`:** `0`
- **`links`:** `[["r_harm", "succ", "reject", "reject"], ["r_help", "succ", "accept", "committed"]]`
- **`final_mem0`:** `0.425`
- **`ckpt_version == journal_count`:** `4 == 4` (`ok: true`)

## Remaining Open Item
- `#6` (High): Retrieval under equal enforced physical memory limits (cgroup `memory.max`).
