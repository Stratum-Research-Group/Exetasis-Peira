# Research Round 142 (Part 2) — Verified Origin Reconstruction & Durable Replacement Provenance

Completing Round 142 items `#3` and `#4` from review **`230d49c`** (parent commit **`2fa98fb2de4c75135a42cbeadf77f649521775f4`**).

## Artifacts & Verification
- **Worker:** `round142_worker.py` (unchanged, SHA-256: `3f6aa040724194b7cfd973be70346366e43ffca9673b1fb81723abdaf4ae05de`)
- **Script:** `research_round142_part2.py` (SHA-256: `53a1cb699190fe6c349f14f4f5a9ea431858be65600f5087c355b7143cda9bca`)
- **Results:** `runs_v3/research_round142_part2/results.json` (SHA-256: `bf0b2b3d15ad8e59d6373c08d675dc9e8f41e9e12244ebb1065bcf354ca6b1db`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.15 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #3 (High) — Explicit Verified Origin Reconstruction
Starting from an ambiguous legacy `+0.125` row marked `unresolved_corrupt` (`eligible: false`):
- `_reconstruct_origin_verified` recorded `proof_hash = 00c043a82e1ba22acb0aee65fb778ddb1c7123c0704a0538eb6b637d6bdc7b2a` in `origin_reconstructions` and `trusted_origins`, suspended `succ` (`needs_revalidation`), restored `mem[0] = 0.125` and `idx[0] = 0.125` via a journaled internal repair key (`__r142_internal__/recon/...`), and restored `row_eligibility.eligible = true` (`status: reconstructed`).
- `retrieve_eligible_top_k` safely served `fact 0` (`score = 0.125`) again.

### #4 (High) — Durable Replacement Provenance
`replacement_links` binds each replacement proposal to its suspended original (`succ`), repaired FP64 base (`0.125`), evidence SHA-256, and final decision:
- `r_harm` → `succ` (`decision: reject`, `evidence_hash: f17a2c110ec3d218df1cdb10096628795ecaaaf3ad6be1619cbf022756166187`)
- `r_help` → `succ` (`decision: accept`, `evidence_hash: 917660471948ddff23998f8cd0b1ef1532206de8571cec4cffb1ad6e682517d0`)
- Final state: **`final_mem0 = 0.425`**, **`ckpt_version = 4 == journal_count = 4`** (`ok: true`).

## Remaining Open Item
- `#6` (High): Enforced cgroup/rlimit equal-physical-memory benchmarking across synthetic and real corpora.
