# Research Round 132 (Part 1) — Unified Evidence Ingestion, Nonzero Base/Target Binding, Journal Attribution, and Reversed-Weight Calibration

Addresses Critical items **#1, #2, #3** and High item **#5** from review commit `a3b5540` against parent `9030924a104629b4d09eb747bbe8118f9fa7cc2b`.

## Summary

- **Script:** `research_round132.py` (`OPENBLAS_NUM_THREADS=2`, `5.32s`, `script_sha256`: `de5df7a72f2eb4dd691c65db22eeb754057bfc8c78a8b65a3a0564d3afa741be`).
- **Artifact:** `runs_v3/research_round132/results.json` (`SHA-256: 5773fd455917bc63746c3fa602b2373b994b2bd93f91a339163887d04ac289c7`, `MANIFEST.sha256`: `results.json: OK`).

## #1, #2, #3 · Critical · Unified staged worker (`unified_staged_worker`)

1. **Per-batch completeness guard (`#1`):** `_complete_batch_prefix` verifies `count >= rep` per unique batch ID before reserving any allowance.
   - `2,2,2,2,2,2,3,1` imbalanced case: **`awaiting_evidence`**, `stages = 0`, **`spent = 0.0`**.
   - `7 → 8` stream: `r7 = awaiting_evidence (spent = 0.0)`, `r8 = accept (spent = 0.025)`.
2. **Real base & target binding (`#2`):** Binds `(session_id, prop_id, fact_id, target_rev, expected_base_rev, m_base, target = m_base + delta)`. Rejects stale proposals when `cur_rev > expected_base_rev`.
   - `zero`, `scalar_0625`, and `ortho_0625_025` all converged to **`mem == idx == m_base + delta`** after accept and retry (`replayed = True`).
3. **Exact journal attribution (`#3`):** Records fixed `fact_id`, true `prev_rev`, `next_rev`, `ver`, and `payload_hash`. Verified `fact_id = 2, prev_rev = 0, next_rev = 1` with zero mismatches.

## #5 · High · Reversed stage weights `(1, 2, 6)/9` calibration & position-100 power

### Break-even calibration (`β = 0.15, α = 0.025`, `2,000` trials)

| Weights | Accepts | Rate | One-sided 95% upper | Mean batches |
|---|---:|---:|---:|---:|
| `(6, 2, 1)/9` | `43 / 2,000` | `0.0215` | **`0.0275 <= 0.05`** | `31.54` |
| **`(1, 2, 6)/9`** | `49 / 2,000` | `0.0245` | **`0.0309 <= 0.05`** | `31.83` |

### Position-100 power (`β = 0.50`, `α_100 = 0.05×3/(102×103)`, `500` paired trials)

| `ρ` | `(6, 2, 1)/9` | `(1, 2, 6)/9` | Paired gain |
|---:|---:|---:|---:|
| `0.00` | `0.446` | **`0.616`** | **`+17.0 pp`** |
| `0.25` | `0.280` | **`0.466`** | **`+18.6 pp`** |
| `0.50` | `0.198` | **`0.340`** | **`+14.2 pp`** |

Reversed weights `(1, 2, 6)/9` preserve break-even calibration (`u95 = 0.0309`) while lifting late-proposal (`j = 100`) detection power by **`+14.2` to `+18.6 pp`** across all tested correlations.

## Remaining Round 132 items (open for Part 2)

- `#4` Critical: 10,000 unselected fresh sessions through `unified_staged_worker` with incremental arrivals and full journal/reload reconciliation.
- `#6` High: Cross-platform pre- and post-call journal/completion crash matrix + bounded physical-cache retrieval study.
