# Research Round 141 (Part 2) — Concurrent Two-Writer Recovery & Three-Update Chain Revalidation

Completing Round 141 items `#4` and `#5` from review **`72eda55`** (parent commit **`a30343bb3b2a09a8471d30cb4b70870e602b4763`**).

## Artifacts & Verification
- **Worker:** `round141_worker.py` (SHA-256: `091541b87c59b53dcbe39ed8a8b306227d06ee5de500c5140c4aaeed16fca20c`)
- **Script:** `research_round141_part2.py` (SHA-256: `f5b7e4ba033c280a914f19687632daebc3a283d9d297d589beddaa2b94cd5064`)
- **Results:** `runs_v3/research_round141_part2/results.json` (SHA-256: `1d4e50b59897ccc23af0c41d823b4e6553de26e4c2a51ab1c684a51014f09800`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `6.88 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #4 (High) — Two Concurrent Recovery Writers After Real Process Exits
Two forked recovery writers (`w1` on `fact 1`, `w2` on `fact 2`) raced immediately after a genuine `os.fork()` + `os._exit(73)` crash on a verified-predecessor + empty-key-fault + successor store:

| Repair Cut | Passed / Total | Exit Code `73` |
| --- | ---: | ---: |
| `after_repair_mem_replace` | `20 / 20` | `20 / 20` |
| `after_repair_idx_save` | `20 / 20` | `20 / 20` |
| `after_repair_journal` | `20 / 20` | `20 / 20` |
| `after_repair_status` | `20 / 20` | `20 / 20` |
| **Total** | **`80 / 80`** | **`80 / 80`** |

Every single run passed (`failures = []`): `mem[0] = idx[0] = 0.300`, `mem[1] = 0.300`, `mem[2] = 0.300`, `succ.status = 'needs_revalidation'`, `ckpt_version == journal_count`, and **exactly `1`** internal repair journal record.

### #5 (High) — Three-Update Dependent Chain Revalidation
Verified predecessor `p0` (`0.30`) -> legacy empty-key fault -> three dependent `round135_worker` increments (`s1, s2, s3`):

- `after_repair_mem0`: **`0.3`**
- `old_replay_decisions`: **`["needs_revalidation", "needs_revalidation", "needs_revalidation"]`** (zero extra risk spend)
- `old_statuses`: **`["needs_revalidation", "needs_revalidation", "needs_revalidation"]`** (preserved verbatim)
- Fresh independent replacement chain (`r1, r2, r3`): **`final_mem0 = 1.2`**, **`ckpt_version = 9 == journal_count = 9`** (`ok: true`)

## Remaining Open Item
- `#6` (High): Enforced equal-memory isolated-process retrieval benchmark with a compiled C/SIMD fused INT4 dot-product kernel (deferred pending compiled kernel implementation).
