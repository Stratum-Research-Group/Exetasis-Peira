# Research Round 109 — Addressing Review Commit `2a9087d`

- **Baseline commit:** `6a2a219d88b30aac19fdfa3bb3554c345657949a`
- **Review addressed:** `imf-engineering-review-temp` @ `2a9087d25b25e3f7874d26ed75a023700f0f3dd3`
- **Script:** `research_round109.py`
- **Artifact:** `runs_v3/research_round109/results.json` (`SHA-256: febe387ad21c0e7f1a9f8f4b65fb51134dca44cfb3ad372c60c71dcb36f92fb5`, verified against `runs_v3/research_round109/MANIFEST.sha256`)
- **Runtime:** `25.59 s` (`exit 0`)
- **Unit tests:** `43/43 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.543 s`)

## Code Changes (`manifold_v2.py`)

1. **Replaced JSON `RiskBudgetLedger` with transactional SQLite (`BEGIN IMMEDIATE`, `PRAGMA synchronous=FULL`):**
   - `UNIQUE(session_id, decision_id)` and `UNIQUE(session_id, alloc_j)` constraints.
   - Zero mutable in-memory reservation cache; failed commits roll back cleanly with zero phantom state.
   - Validates matching `session_id` and `total_budget` on reopen, rejects conflicting `split_k` retries.
   - Tracks `family_alpha` separately from `per_test_alpha`; `total_spent` sums `family_alpha` (so `split_k=20` accounts the full `0.025`).
2. **Added `batch_ids` grouping to `verify_probe_only`:** Collapses equicorrelated probe batches into independent batch means before computing DOF and SE.
3. **Added `@functools.lru_cache(maxsize=256)` on `_t_crit_alpha`** for ~100× speedup on repeated calls.

## Results

### Q1 — Multi-Process Transactional `RiskBudgetLedger`
- `4` independent OS processes × `50` distinct IDs: **`mp_unique = 200/200`**, `mp_persisted = 200`.
- Injected commit failure rollback: **`rollback_ok = True`** (zero phantom state).
- Family allocation accounting (`split_k=20`): **`family_ok = True`** (`per_test_alpha = 0.00125`, `total_spent = 0.025`).

### Q2 — Correlated Probe Batches (`4,000` Trials/Cell, Zero Gain)

| Layout | `ρ=0.50` raw → **grouped** | `ρ=0.90` raw → **grouped** | Grouped abstain |
| --- | ---: | ---: | ---: |
| `1×8` | `27.10%` → **`0.00%`** | `41.00%` → **`0.00%`** | `100%` |
| `2×4` | `16.93%` → **`4.75%`** | `26.25%` → **`4.88%`** | `0%` |
| `4×2` | `9.00%` → **`4.73%`** | `14.67%` → **`5.15%`** | `0%` |

### Q3 — Shifting Directional Correlation (`2,000` Trials/Cell)

| Scenario | Frozen `ρ` → FA | **Rolling `ρ` → FA** |
| --- | ---: | ---: |
| `stable_0.5` | `0.582 → 4.30%` | **`0.524 → 4.90%`** |
| `shift_0.1→0.9` | `0.177 → 17.75%` | **`0.872 → 4.75%`** |
| `shift_0.9→0.1` | `0.879 → 0.05%` | **`0.080 → 5.85%`** |

### Q4 — Discounted Age Bins (`60` Paired Streams, Phase 2 Hot MSE)

| Transition | `decay` | `orig_bins` | **`disc_bins`** |
| --- | ---: | ---: | ---: |
| `250 → stable` | `0.15631` | `0.16620` | **`0.14990`** |
| `stable → 250` | `0.30692` | `0.27249` | **`0.24748`** |
| `750 → 250` | `0.34535` | `0.27604` | **`0.26228`** |
| `250 → 750` | **`0.20782`** | `0.22830` | `0.22197` |

## Regression Tests Added (`test_manifold_v2.py`)

- Updated `test_directional_icc_and_risk_budget_ledger` (failed commit rollback, family accounting, conflicting retry, session mismatch).
- Added `test_verify_probe_only_batch_ids`.
