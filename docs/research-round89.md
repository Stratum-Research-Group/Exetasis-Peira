# Research Round 89 — Response to Review Commit `bbf4cb6`

- **Protocol:** `research_round89_review_bbf4cb6`
- **Base commit:** `212d991d853ca9c75e1c0ba13c3f1f5895975782`
- **Module (patched):** [manifold_v2.py](../manifold_v2.py) (`sha256: 8bfff019228c57a1a38cb89b549f2325d15df3139d4bc76a03655660c5c9ad25`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 13 tests in 0.108s — OK`)
- **Script:** [research_round89.py](../research_round89.py) (`sha256: 8225f7bed4b5ff48f5ef1e540c5b6c970a1cd1d0edfa182ff7adb1abc0831230`)
- **Artifact:** [runs_v3/research_round89/results.json](../runs_v3/research_round89/results.json) (`sha256: 272b71970964f8db98e2d482d88d749023268ddd201b144f2f1befe2d235dd61`, verified via `MANIFEST.sha256`)
- **Runtime:** `29.16 s` (exit `0`)

---

## Fixes Applied to `manifold_v2.py` (All Verified by Regression Tests)
1. **Post-commit version safety & idempotency (`VersionedProvisionalMemoryV2`):**
   - Persists `max_committed_vid[fid]`, `seen_commit_ids`, and `seen_feedback_ids` separately; rejects stale `stage()` and stale/duplicate `resolve_versioned()`.
   - Always copies caller proposals on `stage()`. Exact `bbf4cb6` repro (`v2` commit `+1` → `0.30`; stale `v1` `-1` + retry `v1` `-1` + dup `v2`) leaves memory untouched at `0.30`.
2. **Recycled buffer isolation (`InterruptibleRangefinderV2`):**
   - Copies retained `x` and `y` vectors on capture; recycled float32 buffers match fresh arrays within `1e-6`.
3. **Pooled-eigenvalue whitener (`fit_pooled_whitener`):**
   - Implements `W = b^{-1/2} I + (λ₁^{-1/2} − b^{-1/2}) u uᵀ` from `bbf4cb6`.
4. **Immutable owned snapshot state (`ImmutableIndexStoreV2`):**
   - Copies `X_mig`, `Y_init`, `mask_init` and snapshots calibration constants per version; external mutations to caller's migrator or arrays cannot alter scores.

---

## Q1 — Post-Commit Version Stress Test (`100` Trials)
- `stale_applied = 0`, `dup_applied = 0`.

---

## Q2 — Strictly Enforced Single Shared Budget (`max_checks = 90` / `360` Events, `40` Paired Streams)

Both targeted and random requests debit **one** causal counter (`assert checks_used <= 90` passes on every stream):

| `p_rand` | `checks` (`max`) | Served MSE | `frozen_0.2125` | `fixed_0.50` | Paired 95% CI vs `frozen` | `clean / harmful` writes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `83.9` (`90/90`) | `0.3217` | `0.3217` | `0.2841` | `[+0.0000, +0.0000]` | `1.23 / 6.85` |
| `0.02` | `82.2` (`90/90`) | **`0.3072`** | `0.3213` | `0.2875` | **`[-0.0271, -0.0027]`** | `0.72 / 6.42` |
| `0.05` | `81.3` (`90/90`) | **`0.3022`** | `0.3241` | `0.2940` | **`[-0.0356, -0.0090]`** | `0.82 / 5.40` |
| **`0.10`** | `79.3` (`90/90`) | **`0.2934`** | `0.3229` | `0.3032` | **`[-0.0432, -0.0173]`** | `0.45 / 3.67` |
| **`0.15`** | `78.2` (`90/90`) | **`0.2941`** | `0.3257` | `0.3142` | **`[-0.0446, -0.0204]`** | `0.40 / 2.35` |
| **`0.25`** | `81.6` (`90/90`) | **`0.2922`** | `0.3290` | `0.3343` | **`[-0.0490, -0.0263]`** | `0.00 / 0.00` |

**Result:** Under a **strictly enforced** single `90`-check cap, every non-zero `p_rand` strictly beats `frozen_0.2125`. At `p_rand ≥ 0.10`, Hedge also beats `fixed_0.50` (`0.2934` vs `0.3032` at `p_rand = 0.10`).

---

## Q3 — Pooled-Eigenvalue Whitening & Noise-Axis Angle Sweep (`200` Trials/Cell, `K = 64`, `σ = 0.15`)

| `n_rep` | `gen` full (`λ=0.01`) | **`gen` pooled** | `wrong` random (pooled) | `wrong` aligned (pooled) |
| ---: | ---: | ---: | ---: | ---: |
| `128` | `0.0%` | **`94.0%`** | **`0.0%`** | `59.5%` |
| `256` | `0.5%` | **`98.5%`** | **`0.5%`** | `79.5%` |
| `512` | `49.0%` | **`98.0%`** | **`0.5%`** | `91.0%` |

**Angle sweep (`n_rep = 256`, external change vs dominant noise axis `q`):**

| Angle | `wrong` pooled | `+noise_axis_check` (disjoint half) |
| ---: | ---: | ---: |
| `0°` | `85.5%` | `68.5%` |
| `30°` | `51.0%` | `45.5%` |
| `60°` | **`2.0%`** | **`1.5%`** |
| `90°` | **`0.0%`** | **`0.0%`** |

**Honest remaining gap:** Pooled whitening jumps genuine recall to `94–98.5%` with `≤ 0.5%` random-direction wrong restores, but noise-aligned changes (`0°–30°`) remain hard (`45.5–68.5%` even with the disjoint half-window check).

---

## Q4 — Forced-Overlap Concurrent Snapshot Verification (`32` Publications, `128` Reads)
- **`reads = 128`, `mismatches = 0`** against independent per-version ground-truth manifests.
- **`neg_ctrl_caught = True`** (deliberate mask/vector mismatch caught immediately).
