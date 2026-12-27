# Research Round 143 — Atomic Reinstatement, Fail-Closed Eligibility & Idempotent Reconstruction

Addressing review **`7692680`** Critical items `#1`, `#2`, and `#3` (parent commit **`f90f14c3b97b8b00e0fcdeaaa1632424ca3bd6e5`**).

## Artifacts & Verification
- **Worker:** `round143_worker.py` (SHA-256: `9bf2736ee414f16eabaad2bea6cdfa9fe2d4d250c1e14ab618f0cb83c438e558`)
- **Script:** `research_round143.py` (SHA-256: `5e381e0ec2c44ee1413b91fdef397eabc2be6625bbe5d9b6b9f9d5a2c3591027`)
- **Results:** `runs_v3/research_round143/results.json` (SHA-256: `d972cc2ab2059084b0d4d8ed8c3af0acd4a76272d28f924e98a6a15708e68261`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.84 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Atomic Eligibility & Checkpoint Publication During Reinstatement
`reconstruct_origin_verified_v143` keeps `row_eligibility.eligible = 0` (`status = 'reconstructing'`) until **after** `mem.json`, `idx.npz`, and the `publications` journal are all durably committed.

| Crash Cut (`os.fork()` + `os._exit(73)`) | Passed / Total | Exit Code `73` |
| --- | ---: | ---: |
| `after_recon_mem` | `10 / 10` | `10 / 10` |
| `after_recon_idx` | `10 / 10` | `10 / 10` |
| `after_recon_journal` | `10 / 10` | `10 / 10` |
| **Total** | **`30 / 30`** | **`30 / 30`** |

Immediately after every crash exit (before retry), `fact 0` remained `eligible = false`, `retrieve_eligible_top_k` returned valid `fact 1` (`0.300`), and damaged `0.725` was never exposed. After retry, `mem[0] = 0.125`, `eligible = true`, and `ckpt_version == journal_count`.

### #2 (Critical) — Fail-Closed Handling of Missing Eligibility Metadata
`retrieve_eligible_top_k` now checks both `row_eligibility` and `proposals` (`status = 'unresolved_corrupt'`), failing closed if the row or entire `row_eligibility` table is missing:
- `delete_row`: excluded `fact 0`, returned `fact 1` (`0.30000001192092896`) (`ok: true`).
- `drop_table`: failed closed on all rows with proposals, returned untouched `fact 2` (`0.0`) (`ok: true`).

### #3 (Critical) — Idempotent Verified Reconstruction (No Rollback)
Replaying an already-completed reconstruction after advancing `fact 0` from `0.125` to `0.425`:
- `first_replayed`: `false`
- `second_replayed`: **`true`**
- `mem0`: **`0.425`** (zero rollback to `0.125`)
- `idx0`: **`0.42500001192092896`**
- `ckpt_version == journal_count`: **`4 == 4`** (`ok: true`)
