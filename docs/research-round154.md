# Research Round 154 (Part 1) — Reconstruction Generation Preservation, Pending Operation Identity & 30 Recovery Schedules

Addressing review **`35029f3`** Critical items `#1`–`#3` (parent commit **`bbb10e3ec284ae705c613b05ca2d7f3278f3f074`**).

## Artifacts & Verification
- **Worker:** `round154_worker.py` (SHA-256: `ce2383892cadd0398e1f5576c516001cae24114ed8f400e65908287de3a8f8c1`)
- **Script:** `research_round154.py` (SHA-256: `ee1fc004ec8f4cc387ce128cc3e896f31951e77a128958f4389f54c46dbd180b`)
- **Results:** `runs_v3/research_round154/results.json` (SHA-256: `46cf3851dda00b493753242b92ae1b391d6b02e270e0a180fde1b00bcaac327e`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `1.39 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Preserve Reconstruction Generation
- `reconstruct_origin_verified_v154` now journals its own assigned checkpoint generation `int(st._committed_keys[rkey][0])` rather than live `st._version`, so a later unrelated write cannot overwrite the repair's recorded version.
- **`repair_first`:** versions **`[1, 2, 3, 4]`**, `top1_score = 0.125`, `ok = true`.
- **`writer_first`:** versions **`[1, 2, 3, 4]`**, `top1_score = 0.125`, `ok = true`.

### #2 (Critical) — Validate Pending Operation Identity
- `_reconcile_or_verify_base_ckpt` now checks that `pending_ckpt_intents.op_id` corresponds to an active durable pending operation (`origin_reconstructions.status='pending'` or `proposals.status='pending_apply'`) **and** is committed in the live checkpoint at `p_ver`.
- **`unknown_id = true`** and **`different_valid_prop = true`**: both refused before advancing `store_meta` or deleting `pending_ckpt_intents`.

### #3 (Critical) — 30 Recovery Schedules
- Across `10` randomized schedules × `3` boundaries (`after_recon_mem`, `after_recon_idx`, `after_recon_journal`) mixing unrelated writes, double retries, and public reads: **`30 / 30` passed** with exact journal versions **`[1, 2, 3, 4]`**, `has_pending_intents = 0`, and `top1_score = 0.125`.

## Remaining Items from Review `35029f3`
- `#4` (High): 10 randomized paired launches across `FP32`, scalar `INT8`, `AVX2`, `AVX-512` at `128 MiB` and `uncapped` (cold & warm).
- `#5` (High): Apply derived Higham rounding bound directly inside the timed native kernel path.
- `#6` (High): Execute an actual probe-driven precision selector across two labelled query domains.
