# Research Round 158 (Part 1) — Complete Journal Continuity, Independent Payload Recomputation & 1,000 Persistent Worker Ops

Addressing review **`93605ea`** Critical items `#1`–`#3` (parent commit **`7b930dfc931f4445770eb171e07f9049d206e747`**).

## Artifacts & Verification
- **Worker:** `round158_worker.py` (SHA-256: `ebdbb6d26bb91ac181ddb4762650b92f66538ef9ba9f3e1ea084e3af37181431`)
- **Script:** `research_round158.py` (SHA-256: `47b143706be2043eb490ec9780cea5cf94c8290497009f10e4540300cc12c749`)
- **Results:** `runs_v3/research_round158/results.json` (SHA-256: `496f11d15adb33aa49f0f1e192502910a328fccf2c06853f24d9d0d3657db2d7`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `24.42 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 & #2 (Critical) — Complete Journal Continuity & Independent Payload Recomputation
`_verify_legacy_journal_record` in `round158_worker.py` now checks:
1. **Contiguous sequence** `[1, 2, ..., exp_ver]` in insertion order (catches missing earlier entries).
2. **SQL column `version` == JSON `rec['ver']`** on **every** row (catches SQL/JSON disagreement).
3. **Independently recomputed `sha256(verified_origin + proof_hash)`** against `rec['payload_hash']` and `exp_rph` (catches edited `verified_origin` even when the stored hash is preserved).

| Legacy Fixture | Result |
| --- | --- |
| `intact` | Recovered cleanly to **`[1, 2, 3, 4]`** and `0.125` (`true`) |
| `drop_v3` | Refused (`true`) |
| `drop_v2` (missing earlier entry) | Refused (`true`) |
| `sql_ver_99_vs_json_3` (SQL vs JSON disagreement) | Refused (`true`) |
| `tampered_verified_origin` (`0.125 → 0.875`) | Refused (`true`) |

### #3 (Critical) — 1,000 Real Persisted Worker Operations Across 10 Real `os.fork()` Restarts
- Executed **`1,000` real `unified_staged_worker_v158` operations** across **`10` real child-process restarts**: **`900` accepted, `100` rejected**.
- **`vers_ok = true`** (SQL `version` == JSON `ver` == `1..900` strictly contiguous in insertion order).
- **`mem_idx_ok = true`** (exact on-disk memory/index match).
