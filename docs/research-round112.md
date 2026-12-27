# Research Round 112 — Addressing Review Commit `75620ee`

- **Baseline commit:** `61e9ba7861108f538177e88cb60ede904c9d5d58`
- **Review addressed:** `imf-engineering-review-temp` @ `75620ee087fe5c66b64373eedada191b059ab8`
- **Script:** `research_round112.py`
- **Artifact:** `runs_v3/research_round112/results.json` (`SHA-256: 6826f063ad878ab54ca51b38462d64a2b98b78c7ac7521aa677cff5809feb35c`, verified against `runs_v3/research_round112/MANIFEST.sha256`)
- **Runtime:** `70.20 s` (`exit 0`)
- **Unit tests:** `45/45 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.411 s`)

## Code Changes (`manifold_v2.py`)

- Added `alpha: float = 0.05` parameter to `verify_write_with_coverage(...)` so callers enforce the reserved `RiskBudgetLedger` allowance directly (`_t_crit_alpha(nu, alpha)` for directional, `_t_crit_alpha(nu * d_out, alpha)` for scalar).

## Results

### Q1 — Risk-Budget-Enforced E2E Pipeline & Restart Parity (Accepted + Rejected Writes)
- Mixture of stale (negated) and correct docs, same-document proposals, `alpha_j` passed directly into `verify_write_with_coverage(..., alpha=alpha_j)`.
- **`admitted = 16`**, **`rejected = 8`**, `store_version = 16`, `total_spent = 0.048000 <= 0.05`, **`restart_exact_match = True`** (decisions, versions, index arrays, and spent budget match uninterrupted twin exactly).

### Q2 — Real `384D` Embeddings (`docs/research-round*.md` + `all-MiniLM-L6-v2`, Offline)
- `256` unique paragraphs (`128` fit / `128` held out, strict document split before PCA), input pair cosine `0.875`.
- `original`: `cos = 0.902`, `mse = 0.196`
- `shrink_0.7`: `mse = 0.227`
- `adapter_norm`: `cos = 0.898`, `mse = 0.205`, `mean_rank = 1.28`
- **Honest result:** On high-similarity truncated pairs (`pair_cos=0.875`), the linear adapter beats shrinkage (`0.205` vs `0.227`) but does not yet beat the unmodified original vector (`0.196`).

### Q3 — Unequal-Layout Range-Minimax (`ρ=0.0 ∧ ρ=1.0`, `3,000` Trials/Cell)

| Layout | `ρ=0.0`: `u0 / u1 / mm` | `ρ=0.9`: `u0 / u1 / mm` |
| --- | ---: | ---: |
| `singleton_target_vs_6x8` | `4.47% / 25.00% /` **`4.47%`** | `0.20% / 5.07% /` **`0.20%`** |
| `8rep_target_vs_6x1` | `5.17% / 0.10% /` **`0.10%`** | `24.77% / 3.90% /` **`3.90%`** |

### Q4 — Monotonic Issue-Time Watermark (`U[20, 180]` Irregular Delays)
- `arrival_overwrite`: `hot = 0.22161`, `rare = 0.24460`, `blocked = 0`
- **`monotonic_wm`**: `hot = 0.22034`, `rare = 0.24471`, **`stale_overwrites_blocked = 1,576`**

### Q5 — SVD Latency Root Cause (`OPENBLAS_NUM_THREADS`, Fresh Subprocesses)

| Threads | `d=384` median | `d=768` median |
| --- | ---: | ---: |
| `default` | `1,048.3 ms` | `4,097.2 ms` |
| `1` | `33.5 ms` | `193.0 ms` |
| `2` | **`26.3 ms`** | `141.2 ms` |
| `4` | `26.8 ms` | **`121.2 ms`** |

**Root cause confirmed:** OpenBLAS default oversubscription/thread contention caused the `33.8×`–`39.9×` slowdown (`4,097.2 ms → 121.2 ms` at `d=768`).

## Regression Test Added (`test_manifold_v2.py`)

- `test_verify_write_enforces_alpha_allowance`
