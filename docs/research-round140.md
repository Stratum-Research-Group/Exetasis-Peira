# Research Round 140 — Atomic Repair Intent, Permanent FP64 Origin Binding & 16×30 Crossed Exit Matrix

Addressing review **`cdd6bd9`** Critical items `#1`, `#2`, and `#3` (parent commit **`65f3b63edb461d97e1c619bb441987572d0770ce`**).

## Artifacts & Verification
- **Worker:** `round140_worker.py` (SHA-256: `1487314884da10b749c8fdc48b90daaf8963ab79ae422844ffe989575380f099`)
- **Script:** `research_round140.py` (SHA-256: `18d8bdb6fdf60e28b967a56be2e4a899a347a9892c3647cf31606fd38b4b420d`)
- **Results:** `runs_v3/research_round140/results.json` (SHA-256: `731e38db4c252089efcb3b447988981814ab67068378ddeffc5c13e57cdcff63`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `13.40 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Key Fixes in `round140_worker.py`
1. **Transactional repair intent before memory mutation (`#1`):** `begin_repair_tx` marks all shifted successors `status = 'needs_revalidation'` **and** inserts the `pending_repairs` intent inside a **single SQLite transaction** before calling `os.replace` on `mem.json` or touching `idx.npz`. This closes the crash window at `after_repair_mem_replace` that previously left `mem[0] = 0.0` while `idx[0] = 0.60`.
2. **Permanent FP64 origin binding (`#2`):** `put_proposal` binds `trusted_origins` permanently at the first `expected_base_rev == 0` proposal. During legacy recovery without a pre-bound `trusted_origins` row, a rev-0 committed proposal's `m_base` is accepted as the origin **only when its SQLite `rowid` strictly predates the invalid legacy row**, preventing a contaminated successor from masquerading as a trusted origin while preserving valid nonzero origins (`0.125`, `-0.125`, `0.10`).

## Results Summary

### #1 & #3 (Critical) — Full 16-Cell Crossed Matrix × 30 Genuine OS Process Exits (`480` Runs)
Crossed `{empty, negative} × {reversal, forward} × {after_repair_mem_replace, after_repair_idx_save, after_repair_journal, after_repair_status}` with `30` genuine `os.fork()` + `os._exit(73)` child exits per cell:

- **Exit code `73`:** **`480 / 480`**
- **Passed all invariants:** **`480 / 480`** (`30/30` in every single cell, `failures = []`)
- Invariants verified on every run: `mem[affected] == 0.0`, `idx[affected] == 0.0`, `mem[1] == 0.3`, `succ.status == 'needs_revalidation'`, `ckpt_version == journal_count`, **exactly `1` repair journal record** per rollback, and unchanged spend on duplicate retry.

### #2 (Critical) — Nonzero Initial FP64 Origins × `{0, 1, 3}` Valid Predecessors
All `12 / 12` combinations passed (`ok: true`):

| Origin | `+0` preds | `+1` pred (`+0.30`) | `+3` preds (`+0.90`) |
| ---: | ---: | ---: | ---: |
| `0.000` | `0.000` | `0.300` | `0.900` |
| `+0.125` | `+0.125` | **`+0.425`** | **`+1.025`** |
| `-0.125` | `-0.125` | **`+0.175`** | **`+0.775`** |
| `+0.100` | `float32(0.10)` | **`+0.400`** | **`+1.000`** |

## Open Items (Round 140 Part 2)
- `#4` (High): Complete evidence-based successor revalidation linking approved replacement proposals to suspended originals.
- `#5` (High): Enforced physical memory-cap retrieval benchmark with disk-mapped originals and a real corpus.
- `#6` (High): Fused INT4 decoding and scoring kernel comparison under the same cap.
