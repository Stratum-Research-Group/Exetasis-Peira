# Research Round 139 (Part 1) — Gain Revalidation, Trusted Origins, Repair Accounting & Unified Numerical Pruning

Addressing review **`90e45f1`** items `#1`, `#2`, `#3`, and `#5` (parent commit **`df656c97b327c7ae01a24d14eb7c313659f70c23`**).

## Artifacts & Verification
- **Worker:** `round139_worker.py` (SHA-256: `3ef4355c29b8f66e4eae65a2b776c1c3de406f143c6ad16cdfbd22f3d3844326`)
- **Script:** `research_round139.py` (SHA-256: `a46a0adcc2662a94abe5b469113096a1985828042a7749418cebbf7ef9040cff`)
- **Results:** `runs_v3/research_round139/results.json` (SHA-256: `f8808cafb25a86227c2367d6193c7e7c46a3bafca4b48bb9624052a2a5901886`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `0.70 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Mathematical Revalidation of Changed Decisions
When repairing an invalid legacy write shifts a successor's base from `m` to `m'`, the gain shifts by
\[
G(m', d) - G(m, d) = -2 d^\top (m' - m).
\]
`round139_worker.py` never blindly rebases a successor delta onto a shifted base. It preserves the original proposal row verbatim, marks it `status = 'needs_revalidation'`, and restores the trusted base via a durable, journaled internal repair key.

| Offset `d` | `mem[0]` After Upgrade | `idx[0]` After Upgrade | Successor Status | Retry Decision | `ver == journal` | OK |
| ---: | ---: | ---: | --- | --- | --- | --- |
| `+0.3` | **`0.0`** | **`0.0`** | `needs_revalidation` | `needs_revalidation` | `3 == 3` | `true` |
| `+0.5` | **`0.0`** | **`0.0`** | `needs_revalidation` | `needs_revalidation` | `3 == 3` | `true` |
| `+0.8` | **`0.0`** | **`0.0`** | `needs_revalidation` | `needs_revalidation` | `3 == 3` | `true` |

None of the three sign reversals (`-0.30`, `-0.50`, `-0.80`) can occur.

### #2 (Critical) — Trusted Initial-State Reconstruction
- `origin_0.125`: preserved `mem[0] = 0.125`, `idx[0] = 0.125` (`ok: true`)
- `origin_-0.125`: preserved `mem[0] = -0.125`, `idx[0] = -0.125` (`ok: true`)
- `missing_row` (surviving journal record with deleted proposal row): marked `unresolved_corrupt` and blocked writes to `fact 0` while unrelated `fact 1` succeeded (`ok: true`)

### #3 (Critical) — Complete Repair Publication Accounting
- Reserved internal key prefix `__r139_internal__/` rejects spoofed user requests (`ok: true`).
- `key_collision` (`child:r138_rebase` occupied by unrelated user write on `fact 2`): zero collision, `mem[0] = 0.0`, `idx[0] = 0.0`, `ckpt_version = 4 == journal_count = 4` (`ok: true`).
- Durable `pending_repairs` table drains across both `crash_after_repair_idx_save` and `crash_after_repair_journal` with `ckpt_version = 3 == journal_count = 3` and zero extra risk spend (`ok: true`).

### #5 (High) — Unified Norm-Scaled Pruning & Deterministic Smallest-ID Selection
Single FP64-residual, norm-scaled (`||q||_2 * ||x - x_hat||_2`), Higham-rounded path covering both lower cutoff and exact-seed bound, with deterministic smallest-ID tie resolution across `300` queries (`10k × 384`, `σ = 0.003`, 50 injected exact duplicate pairs):

| Case | Scale | Excluded FP64 Winners | Tie Mismatches | OK |
| --- | ---: | ---: | ---: | --- |
| `zero` | `0.0` | `0` | `0` | `true` |
| `scale_1e-3` | `1e-3` | `0` | `0` | `true` |
| `unit` | `1.0` | `0` | `0` | `true` |
| `scale_1e3` | `1e3` | `0` | `0` | `true` |

## Open Items (Round 139 Part 2)
- `#4` (High): Migration of damaged histories combined with genuine child-process exits.
- `#6` (High): End-to-end search + rerank under equal RAM (`direct FP32`, `tiled packed INT4`, `predecode`) across cold/warm runs and both advice modes.
