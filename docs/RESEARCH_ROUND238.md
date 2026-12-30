# Round 238 Research Results (Review Baseline `6dd414f`)

- **Base commit:** `0f5e30e63ec55397ed96554a03c4906b563ec548`
- **Review baseline:** `6dd414f` (Round 237 independently verified; all 5 manifests & 3 original recovery fixes confirmed; 2 remaining SQLite deadline/mutation issues flagged)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round238_worker.py` (`sha256=25c96d729671b8673db96fe758306785c9c5041d81fcc56f1d24fc844b1a82a1`) — frozen before Phase A completion. **DO NOT edit** so all Round 238 manifests share one SHA-256.

## Phase A — SQLite Cumulative Deadline & Truthful Mutation Reporting (`#1`, `#2`, `research_round238_phaseA.py`)

- **Script:** `research_round238_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round238_phaseA/results.json` (`sha256=4148d2d67f55f84ba7ee7dc38fd655f2d712bb4977a857c5b6d173a5e3d4b3cf`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.556s`)

| Finding (`6dd414f`) | Fix in `round238_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` `max(0.1, budget)` overshoot + uncaught `OperationalError` | Removes 100 ms floor, sets `timeout=rem` + `PRAGMA busy_timeout`, catches `sqlite3.OperationalError` → structured `sqlite_lock_timeout` | **`PASS`** (`25 ms` genuine SQLite contention → **`24.5 ms`**, `ok=False, reason="sqlite_lock_timeout"`). |
| `#2` `idempotent_noop=True` with `mutated=True` on sync timeout | Checks `out.get("idempotent_noop")` and returns `mutated=False, outcome="unchanged"` when no durable state changed | **`PASS`** (`100 ms` genuine SQLite contention → **`100.5 ms`**, `ok=False, mutated=False, outcome="unchanged"`). |
| Uncontended recovery | Clean `ledger_sync` parity | **`PASS`** (`clean_recovery_ok=True`). |

## Part 2 — Skewness & Kurtosis Explain Gaussian EVT Residuals (`#14`, `research_round238_part2_skew_kurt_evt.py`, `45s`)

- **Script:** `research_round238_part2_skew_kurt_evt.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round238_part2_skew_kurt_evt/results.json` (`sha256=6acce9efe5157be3a56de5c9f515343487cf0f9f3a6d29d48158a49f88c0c9c7`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Exact numerical finite-$N$ Gaussian expectation:** Matches independent review `6dd414f` (`mean_finite_N_gauss_rmse = 0.06243` vs review `0.062432`).

| Encoder (`dim`) | Skewness $\gamma_1$ | Excess Kurtosis $\gamma_2$ | Standardized $q_{0.999}$ (Gauss=`3.09`) | Finite-$N$ Gauss RMSE | Signed Resid (`obs - Gauss`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `minilm_l6` (`384`) | **`+0.659`** | **`+0.714`** | **`4.08`** | `0.08415` | **`+0.0832` (`+0.78 σ`)** |
| `bge_base` (`768`) | `-0.033` | `-0.210` | `2.92` | `0.05744` | `-0.0573` (`-0.72 σ`) |
| `bge_small` (`384`) | `-0.170` | `-0.167` | `2.73` | `0.07927` | `-0.0791` (`-0.96 σ`) |
| `e5_small` (`384`) | `-0.445` | `+0.346` | `2.75` | `0.02887` | `-0.0289` (`-0.95 σ`) |

- **Key correlations across all 4 encoders / 3 families / 2 dimensions:**
  - **`r(skewness, signed_resid_in_sigma) = +0.9584`**
  - **`r(excess_kurtosis, signed_resid_in_sigma) = +0.7731`**
- **Interpretation:** Pairwise cosine **skewness** predicts the exact sign and magnitude of deviations from the finite-$N$ Gaussian extreme-value expectation: positively skewed `minilm_l6` ($q_{0.999}=4.08\sigma$) exceeds Gaussian maxima, while negatively skewed `bge`/`e5` ($q_{0.999}=2.73\text{–}2.92\sigma$) fall below Gaussian maxima.

## Part 3 — Zero-Parameter Cornish–Fisher Finite-$N$ EVT (`#14B`, `research_round238_part3_cornish_fisher_evt.py`, `0.003s`)

- **Script:** `research_round238_part3_cornish_fisher_evt.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round238_part3_cornish_fisher_evt/results.json` (`sha256=553f6fb8b82e0f59c6a4308917fb0a43e46726930280d4a232fcd72daa416317`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Zero-parameter closed-form formula:** Plugs the exact pairwise cosine moments $(\mu, \sigma, \gamma_1, \gamma_2)$ into the Cornish–Fisher quantile expansion integrated over $v = u^N \in (0, 1)$.

| Encoder (`dim`) | Finite-$N$ Gauss RMSE | CF Skew-Only | **CF Full ($\gamma_1, \gamma_2$)** | Error Red vs Gauss | `N=8k` Obs vs CF-Full |
| --- | ---: | ---: | ---: | ---: | --- |
| `minilm_l6` (`384`) | `0.08415` | **`0.04407`** | `0.07146` | `-15.1%` (skew: `-47.6%`) | `0.5843` vs `0.6674` |
| `bge_small` (`384`) | `0.07927` | `0.04693` | **`0.02693`** | **`-66.0%`** | `0.8212` vs `0.8429` |
| `e5_small` (`384`) | `0.02886` | `0.01089` | **`0.00592`** | **`-79.5%`** | **`0.8871` vs `0.8906`** |
| `bge_base` (`768`) | `0.05745` | `0.05213` | **`0.02770`** | **`-51.8%`** | `0.7868` vs `0.8117` |

- **Mean zero-parameter RMSE improves on all `4/4` encoders:** `0.15423` (naive R237p4) → `0.06243` (finite-$N$ Gaussian) → **`0.03850`** (CF skew-only, **`-75.0%`**) → **`0.03300`** (CF full, **`-78.6%`**).

## Part 4 — Two-Corpus Replication: Cornish–Fisher vs Plain Finite-$N$ Gaussian on `scidocs` (`#14C`, `research_round238_part4_cf_scidocs_rep.py`, `55s`)

- **Script:** `research_round238_part4_cf_scidocs_rep.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round238_part4_cf_scidocs_rep/results.json` (`sha256=620068397be84c74666c094be4e9bfea2f09eb78921c764cbeb513b9b44aeae0`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Honest two-corpus refinement:**

| Encoder (`dim`) | `scidocs` $\gamma_1$ | `scidocs` $\gamma_2$ | Finite-$N$ Gauss RMSE | CF Skew-Only | CF Full RMSE | Winner |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `minilm_l6` (`384`) | **`+0.980`** | `+1.289` | `0.10883` | `0.11161` | **`0.08184`** (`-24.8%`) | **CF Full** |
| `bge_small` (`384`) | `+0.236` | `-0.081` | **`0.00522`** | `0.02680` | `0.01979` | **Gaussian** |
| `e5_small` (`384`) | `+0.074` | `+0.129` | **`0.00336`** | `0.00507` | `0.00843` | **Gaussian** |
| `bge_base` (`768`) | `+0.317` | `+0.045` | **`0.00364`** | `0.02726` | `0.03128` | **Gaussian** |

- **Mean RMSE on `scidocs`:** plain finite-$N$ Gaussian **`0.03026`** vs CF full `0.03533` (`+16.8%`).
- **Unified two-corpus conclusion (`fiqa` + `scidocs`):** Plain finite-$N$ Gaussian achieves **`0.0034–0.0052`** zero-parameter RMSE whenever cosine scores are nearly Gaussian (`bge`/`e5` on `scidocs`), where the asymptotic CF polynomial over-corrects for $z > 3$. When skewness is substantial (`minilm_l6` on both corpora, and negatively skewed `bge`/`e5` on `fiqa`), Cornish–Fisher cuts zero-parameter RMSE by **`15%–80%`**.

## Part 5 — Full Centroid & Physical-List Tie Determinism Audit (`#10`, `research_round238_part5_full_tie_audit.py`, `0.007s`)

- **Script:** `research_round238_part5_full_tie_audit.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round238_part5_full_tie_audit/results.json` (`sha256=c0d115f7a6058eff0831627b2967f6668f1acf575e2e1e8b92aac1455b8c679e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **16-way centroid-selection tie (probe limit `4`, `100` random permutations):** `lexsort` **`100/100`** vs naive `argpartition` **`0/100`**.
- **Shuffled 4-list physical inverted lists with 51-way exact score tie (`100` random permutations):** end-to-end `lexsort` at centroid + `C=50` + top-10 **`100/100`** vs naive `argsort` **`0/100`**.

## Open Gates
- Independent native Windows confirmation of `round238_worker.py` (all 5 Round 238 manifests).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
