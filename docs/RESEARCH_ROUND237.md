# Round 237 Research Results (Review Baseline `95da8ec`)

- **Base commit:** `10e384d9bbb6b454f49c58127317aa4475fa4907`
- **Review baseline:** `95da8ec` (Round 236 independently verified; all 5 manifests & exact order stats confirmed; 3 recovery synchronization defects flagged)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round237_worker.py` (`sha256=8a96ca69f3aac05c59611505a9a2a775237618227a610f6f23b1e24a3dc1c18b`) — frozen before Phase A completion. **DO NOT edit** so all Round 237 manifests share one SHA-256.

## Phase A — Recovery Argument Normalization, Lock Identity & Single Deadline (`#1`, `#2`, `#3`, `research_round237_phaseA.py`)

- **Script:** `research_round237_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round237_phaseA/results.json` (`sha256=2127dd61972c36ce0a47779c40fc85b6d678e622c547a668e366947ff4408332`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.612s`)

| Finding (`95da8ec`) | Fix in `round237_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Keyword args silently skip sync | Binds args/kwargs via `inspect.signature(recover_and_reconcile_v225)` | **`PASS`** (positional, mixed, and keyword-only calls all execute `ledger_sync` and leave both ledgers identical). |
| `#2` Wrong lock target (`args[2]` / `pub.db`) | Uses `bound.arguments["ck_p"]` (`idx.npz`) | **`PASS`** (`3/3` calls lock `ck_p` / `idx.npz`). |
| `#3` False `ok=True` & multiplied deadline | Passes remaining budget `max(0.0, deadline - time.monotonic())` and propagates `ok=False, reason, mutated=True, outcome="pending"` | **`PASS`** (`100 ms` deadline → **`100.3 ms`** elapsed, `ok=False, reason="lock_timeout", outcome="pending"`). |

## Part 2 — Unifying Cosine-Moment Scaling Law (`#14`, `research_round237_part2_sigma_slope_law.py`, `50.733s`)

- **Script:** `research_round237_part2_sigma_slope_law.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round237_part2_sigma_slope_law/results.json` (`sha256=f18ea42ab26ab6a01f1ba17191c556ff78bb67cef1a985fa6cf43f80b07fbf34`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Measures exact off-diagonal pairwise cosine moments $(\mu_{\text{cos}}, \sigma_{\text{cos}})$ on an identical deterministic `2,000`-doc `scidocs` subsample across all 4 cached encoders (3 families, `384-d` & `768-d`), correlated against the fitted `sqrt_log_N` parameters from Round 236 Part 4.

| Encoder (`dim`) | $\mu_{\text{cos}}$ | $\sigma_{\text{cos}}$ | $b_{\text{fitted}}$ | $\sqrt{2}\,\sigma_{\text{cos}}$ | Ratio $b / (\sqrt{2}\,\sigma)$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `minilm_l6` (`384`) | `0.0637` | `0.1152` | **`0.2701`** | `0.1629` | `1.658` |
| `bge_small` (`384`) | `0.5720` | `0.0695` | **`0.1114`** | `0.0982` | `1.134` |
| `e5_small` (`384`) | `0.7943` | `0.0246` | **`0.0471`** | `0.0348` | `1.354` |
| `bge_base` (`768`) | `0.5363` | `0.0716` | **`0.1196`** | `0.1013` | `1.181` |

- **Key correlations (4 encoders, 3 families, 2 dimensions):**
  - **`r(μ_cos, a_fitted) = +0.99907`**
  - **`r(σ_cos, b_fitted) = +0.96184`**
- **Interpretation:** Directly explains the `5.7×` slope spread across encoders via the Gaussian extreme-value law $E[M_N] \approx \mu_{\text{enc}} + \kappa\,\sigma_{\text{enc}}\sqrt{2\ln N}$ with heavy-tail factor $\kappa \in [1.13, 1.66]$. `bge_small` (`384-d`) and `bge_base` (`768-d`) share nearly identical slopes because they share nearly identical $\sigma_{\text{cos}}$ (`0.0695` vs `0.0716`).

## Part 3 — 51-Way Tie Determinism (`#10`) & Fourth-Corpus Zero-Shot Validation (`#11`, `research_round237_part3_ties_and_nfcorpus.py`, `8.744s`)

- **Script:** `research_round237_part3_ties_and_nfcorpus.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round237_part3_ties_and_nfcorpus/results.json` (`sha256=cd06d1e1fcd6483235fab6749ee7fe04671482e0d84c0f88db5c5a583abae383`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#10` 51-way exact score tie (100 random permutations of inverted-list order):**
  - `np.lexsort((ids, -scores))` at both `C=50` and top-10: **`100/100 PASS`** (exact `[0..49]` and `[0..9]`).
  - Naive `np.argsort(-scores, kind="stable")`: **`0/100`**.
- **`#11` Fourth-corpus zero-shot validation (`nfcorpus`, 3,633 docs, 323 graded queries, frozen `tau=0.30, C=50`):**
  - `decoded=52.2%`, `p50=0.76 ms`, **`nDCG@10` retention = `99.04%`**, `top10_overlap=97.80%`, `exact_set=269/323`.
  - **4 / 4 BEIR corpora** (`fiqa`, `scidocs`, `scifact`, `nfcorpus`) now clear **`>= 99.0%` `nDCG@10` retention** zero-shot with frozen `tau=0.30, C=50`.

## Part 4 — Zero-Shot Out-of-Corpus Test of Naive `μ + κσ√(2 ln N)` (`#14B`, `research_round237_part4_zero_shot_law.py`, `183.212s`)

- **Script:** `research_round237_part4_zero_shot_law.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round237_part4_zero_shot_law/results.json` (`sha256=c08eee13e9ffceec2bdaaebe29dd2665ee39c93d799191f8b12b794b64e8cb61`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Honest negative finding:** Plugging $\mu_{\text{cos}}$ directly in place of the fitted intercept with frozen $\bar{\kappa}=1.3318$ from `scidocs` **systematically overshoots** on unseen `fiqa` (`mean_zero_shot_rmse = 0.15423`, even exceeding `1.0` on `bge_small`):

| Encoder (`dim`) | $\mu_{\text{cos}}$ | $\sigma_{\text{cos}}$ | `zero_shot_rmse` | `N=8k` Obs | `N=8k` Pred |
| --- | ---: | ---: | ---: | ---: | ---: |
| `minilm_l6` (`384`) | `0.0797` | `0.1072` | `0.10820` | `0.5843` | `0.6849` |
| `bge_small` (`384`) | `0.5917` | `0.0828` | `0.22705` | `0.8212` | `1.0593` |
| `e5_small` (`384`) | `0.8017` | `0.0304` | `0.08304` | `0.8871` | `0.9731` |
| `bge_base` (`768`) | `0.5482` | `0.0791` | `0.19863` | `0.7868` | `0.9950` |

- **Mathematical reason:** The exact Gaussian extreme-value expansion includes the negative centering term $-\sigma(\ln\ln N + \ln 4\pi)/(2\sqrt{2\ln N})$, which shifts the linearized intercept **below** $\mu_{\text{cos}}$. Future zero-shot tests must include the full Gumbel centering term (or calibrate the intercept offset from $\sigma_{\text{cos}}$).

## Part 5 — Exact Zero-Parameter Gumbel-Centered Gaussian EVT (`#14C`, `research_round237_part5_gumbel_evt.py`, `0.002s`)

- **Script:** `research_round237_part5_gumbel_evt.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round237_part5_gumbel_evt/results.json` (`sha256=06eeae7585865123f258ebbef12611e683b076a4e33eff993e91d462c3ccb9f0`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Zero-parameter formula:** $E[M_N] \approx \mu_{\text{cos}} + \sigma_{\text{cos}}(b_N + \gamma / b_N)$ with $b_N = \sqrt{2\ln N} - (\ln\ln N + \ln 4\pi)/(2\sqrt{2\ln N})$, $\gamma = 0.5772156649$.

| Encoder (`dim`) | Naive RMSE (P4) | `gumbel_bn` RMSE | `gumbel_full` RMSE | Error Red % | `N=8k` Obs vs Pred |
| --- | ---: | ---: | ---: | ---: | --- |
| `minilm_l6` (`384`) | `0.10820` | `0.09674` | **`0.07893`** | `-27.1%` | `0.5843` vs `0.4912` (super-Gaussian) |
| `bge_small` (`384`) | `0.22705` | **`0.06944`** | `0.08341` | `-63.3%` | `0.8212` vs `0.9096` (bounded tail) |
| `e5_small` (`384`) | `0.08304` | **`0.02525`** | `0.03038` | `-63.4%` | `0.8871` vs `0.9182` (bounded tail) |
| `bge_base` (`768`) | `0.19863` | **`0.04807`** | `0.06140` | `-69.1%` | `0.7868` vs `0.8519` (bounded tail) |

- **Mean zero-parameter RMSE:** **`0.15423 → 0.06353`** (**`-58.8%`**). Cleanly exposes the physical boundary: low-anisotropy `minilm_l6` is super-Gaussian (heavy topical tail pushes `obs > pred`), whereas high-anisotropy `bge`/`e5` are sub-Gaussian (compressed by the cosine ceiling near `1.0`).

## Open Gates
- Independent native Windows confirmation of `round237_worker.py` (all 5 Round 237 manifests).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
