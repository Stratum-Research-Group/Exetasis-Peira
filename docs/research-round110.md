# Research Round 110 — Addressing Review Commit `62e0346`

- **Baseline commit:** `98a2ddbde32c6cf86e3bf7c3605df684d9993928`
- **Review addressed:** `imf-engineering-review-temp` @ `62e034661eed9ac81dc549d8d8a4f9a4b5f9b22d`
- **Script:** `research_round110.py`
- **Artifact:** `runs_v3/research_round110/results.json` (`SHA-256: 90fda02cff84bffe410a69e852f49a250400a9433d3afb01c928e6e5d732a9ab`, verified against `runs_v3/research_round110/MANIFEST.sha256`)
- **Runtime:** `27.73 s` (`exit 0`)
- **Unit tests:** `44/44 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.381 s`)

## Code Changes (`manifold_v2.py`)

1. **GLS unequal-batch scaling in `verify_probe_only`:** Added optional `batch_corr` (`ρ ∈ [0, 1]`), scaling each batch centroid `(X_b, Y_b)` by `[ρ + (1 - ρ) / n_b]^(-1/2)` before SVD, rank, and SE computation.
2. **Strict `split_k` validation & `payload_hash` binding in `RiskBudgetLedger`:**
   - Rejects non-integer and boolean `split_k` (`1.5, True, False, 0, -2`) before opening a transaction.
   - Persists `payload_hash` in SQLite (with automatic column migration for existing DBs); rejects conflicting payload retries on the same `decision_id`.

## Results

### Q1 — Unequal Probe Batches (`1` Singleton + `6×8` Perp Batches, `4,000` Trials/Cell)

| `ρ` | Unweighted batch mean | **GLS `batch_corr=ρ`** |
| ---: | ---: | ---: |
| `0.00` | `24.97%` | **`5.20%`** |
| `0.25` | `15.07%` | **`5.25%`** |
| `0.50` | `9.88%` | **`5.15%`** |
| `0.90` | `6.40%` | **`5.68%`** |

### Q2 — First-100-Decision Transient After Abrupt `ρ: 0.1 → 0.9` (`1,000` Streams)

| Policy | Decisions `1–10` | `11–25` | `26–50` | `51–100` |
| --- | ---: | ---: | ---: | ---: |
| `trailing_50` | `17.90%` | `12.57%` | `7.34%` | `4.98%` |
| `trailing_10` | `12.53%` | `5.32%` | `5.37%` | `5.09%` |
| **`conserv_1.0`** | **`4.22%`** | **`4.30%`** | **`4.41%`** | **`4.26%`** |

### Q3 — Strict `split_k` & Immutable `payload_hash` Binding
- `bad_split_rejected = 5/5` (`1.5, True, False, 0, -2`), `retry_ok = True`, `conflict_rejected = True`.

### Q4 — Frequency Change With vs Without Boundary Phase Reset (`60` Paired Streams)

| Transition | `reset` | **`continuous` (no boundary flip)** |
| --- | ---: | ---: |
| `250 → stable` | `0.15199` | **`0.12506`** |
| `stable → 250` | `0.24919` | **`0.24919`** |
| `750 → 250` | `0.26296` | **`0.24812`** |
| `250 → 750` | `0.22273` | **`0.20477`** |

**Takeaway:** Without the artificial phase flip at the transition boundary, `disc_bins` clears **every** target simultaneously (`< 0.2500` on both fast transitions and better than `decay` on both slow transitions).

## Regression Test Added (`test_manifold_v2.py`)

- `test_ledger_strict_split_int_and_payload_hash`
