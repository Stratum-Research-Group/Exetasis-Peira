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

## Part 2 — Zero-Shot `adaptive_cap80` Noninferiority Replication on `nfcorpus` & `scifact` (`research_round242_part2_cap80_replication.py`)

- **Script:** `research_round242_part2_cap80_replication.py`
- **Results:** `runs_v3/research_round242_part2_cap80_replication/results.json` (`sha256=d4040d5fde058ef538253aa19a6deef385ceb7a04a712512e42467a9e96a0d92`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Frozen `adaptive_cap80` (`τ=0.30, p_min=8, p_max=80, C=50`) vs `fixed_p40`, preregistered margin `Δ_NI = -0.005` (`k=128`):
  - **`nfcorpus` (`3,633` docs, `323` q):** **`ni_pass=True`**, **`Δ=+0.014640, CI95=[+0.004795, +0.026237]`** (strictly superior to `fixed_p40`!), `99.13%` vs `94.52%` `nDCG@10` ret (`0.623 MB` vs `0.516 MB`, `0.944 ms` vs `0.513 ms`).
  - **`scifact` (`5,183` docs, `300` q):** **`ni_pass=True`**, `Δ=+0.005569, CI95=[-0.002969, +0.015982]`, **`99.56%`** vs `98.70%` `nDCG@10` ret (`0.637 MB` vs `0.604 MB`, `0.607 ms` vs `0.598 ms`).
- Combined with `fiqa` (`99.64%`) and `scidocs` (`99.16%`), frozen `adaptive_cap80` now holds **`>= 99.13%` `nDCG@10` retention on `4/4` BEIR corpora** (`3/3` zero-shot noninferiority passes).

## Part 3 — 9-Corpus, 36-Pair EVT Geometry Discovery (`research_round242_part3_evt_36pairs.py`)

- **Script:** `research_round242_part3_evt_36pairs.py`
- **Results:** `runs_v3/research_round242_part3_evt_36pairs/results.json` (`sha256=d7615520a163b934690fced33b12ef3c36fe58a7a4e39a0edfbdb90dd08ef2bd`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Expanded to **9 diverse BEIR corpora / 36 pairs** (added `climate-fever` & `nq` × 4 cached encoders). MB-CF wins **`19/36`** pairs.
- **Key physical discovery (Pearson `r` with `rmse_G - rmse_MB` across 36 pairs):**
  - **`eff_dim_proxy = 1/(μ²+σ²)`:** **`r=+0.49805`** (dominant predictor!)
  - **`|excess_kurtosis|`:** **`r=+0.37616`**
  - `excess_kurtosis`: `r=+0.28314`
  - `skewness`: `r=+0.02443` (not the primary driver!)
- **Mean RMSE (oracle lower bound `0.028541`):**
  - `always_gaussian`: `0.037484`, `always_mbcf`: `0.034283`
  - `loco_ridge_g1_g2_effd` (9 folds): `0.034041` (`58.3%` acc)
  - **`loeo_ridge_g1_g2_effd` (4 folds):** **`0.031487`** (`61.1%` acc — closes **`67.1%`** of Gaussian→oracle gap!)
- **Cluster bootstrap 95% CIs (`10,000` resamples):**
  - **`loeo_ridge_minus_gaussian`:** **`-0.005997`**, **`CI95=[-0.009930, -0.002531]`** (significant).
  - **`loeo_ridge_minus_mbcf`:** **`-0.002797`**, **`CI95=[-0.005922, 0.000000]`** (right at significance boundary).
  - `loco_ridge_minus_gaussian`: `-0.003443`, `CI95=[-0.009852, +0.002459]`; `loco_ridge_minus_mbcf`: `-0.000242`, `CI95=[-0.003464, +0.003262]`.

## Open Gates
- Independent native Windows confirmation of `round241_worker.py` (`11382e622462...`) across all 11 Round 241 manifests + Round 242 Parts 1–3.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
