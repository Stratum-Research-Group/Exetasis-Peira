# Research Round 242

- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — 7-Corpus, 28-Pair EVT Geometry Selector (`research_round242_part1_evt_28pairs.py`)

- **Script:** `research_round242_part1_evt_28pairs.py`
- **Results:** `runs_v3/research_round242_part1_evt_28pairs/results.json` (`sha256=2b1237c0f10db32303d4ac644b50ad39b2a01eab7cf1d1da5c4f2d2cdb97bf6f`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Expanded from 5 corpora (`20` pairs) to **7 corpora (`28` pairs)**: added `arguana` (argumentation) and `webis-touche2020` (debate topics), 4,000-doc deterministic reservoir samples × 4 cached encoders. MB-CF wins **`16/28`** pairs.
- **Mean RMSE (oracle lower bound `0.030368`):**
  - `always_gaussian`: `0.038675`
  - `always_mbcf`: `0.037093`
  - **`loco_ridge_g1_g2_effd` (7 folds):** **`0.035060`** (`64.3%` acc)
  - **`loeo_ridge_g1_g2_effd` (4 folds):** **`0.034739`** (`57.1%` acc)
- **Hierarchical cluster bootstrap 95% CIs (`10,000` resamples, negative = better):**
  - **`loeo_ridge_minus_gaussian`:** **`-0.003936`**, encoder-cluster **`CI95=[-0.007389, -0.000606]`** (strictly negative — significant).
  - `loco_ridge_minus_gaussian`: `-0.003615`, corpus-cluster `CI95=[-0.010127, +0.000880]` (narrowly crosses zero).
  - `loco_ridge_minus_mbcf`: `-0.002034`, corpus-cluster `CI95=[-0.008012, +0.003397]` (includes zero).
  - `loeo_ridge_minus_mbcf`: `-0.002354`, encoder-cluster `CI95=[-0.007216, +0.002143]` (includes zero).
- Univariate correlations with `rmse_G - rmse_MB`: `|excess_kurtosis|` (`+0.20998`), `skewness` (`-0.15844`), `eff_dim_proxy` (`+0.14274`).

## Open Gates
- Independent native Windows confirmation of `round241_worker.py` (`11382e622462...`) across all 11 Round 241 manifests + Round 242 Part 1.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
