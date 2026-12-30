# Research Round 245

- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — Strictly Nested Zero-Leakage EVT Model Selection (`#14`, `research_round245_part1_nested_evt_selection.py`)

- **Script:** `research_round245_part1_nested_evt_selection.py`
- **Results:** `runs_v3/research_round245_part1_nested_evt_selection/results.json` (`sha256=2802fd1fea4afacafd736a5a63f763bf684e2ed3b69659d420102bd8b59f7556`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Inner leave-one-corpus-out CV selected strictly inside each outer training fold across 6 candidates (`g1_g2_d_proxy`, `g1_g2_inv_mu_sq`, `g1_g2_d_unc`, `g1_g2_d_cov`, `abs_g2_only`, `g1_g2_only`); baselines: `always_gaussian=0.037484`, `always_mbcf=0.034283`, `oracle=0.028541`.
- **`nested_LOEO` (4 unseen-encoder folds):** **`0.031487`** RMSE (**`61.1%`** acc); picked `g1_g2_d_proxy` (`3/4`) and `g1_g2_d_unc` (`1/4`) — **never** `g1_g2_d_cov`.
  - Cluster `CI95` vs Gaussian: **`[-0.009930, -0.002531]`** (significant).
  - Cluster `CI95` vs `always_mbcf`: **`[-0.005922, 0.000000]`** (at significance boundary).
- **`nested_LOCO` (9 unseen-corpus folds, honest negative):** `0.036408` RMSE (`47.2%` acc), `vsG=[-0.005085, +0.003234]`, `vsM=[-0.003126, +0.009435]`. Inner CV selection variance across 6 candidates degrades unseen-corpus generalization relative to fixed `g1_g2_d_proxy` (`0.034041`).

## Part 2 — Cross-Encoder `adaptive_cap80` Validation on Anisotropic `bge-small-en-v1.5` (`research_round245_part2_cap80_bge.py`)

- **Script:** `research_round245_part2_cap80_bge.py`
- **Results:** `runs_v3/research_round245_part2_cap80_bge/results.json` (`sha256=fff3c807c7e7539e61948ed3ab533e086da0ceb0a7e2b0fcb7080f5b73c28461`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Frozen `adaptive_cap80` (`τ=0.30, p_min=8, p_max=80, C=50`) vs `fixed_p40` on anisotropic `BAAI/bge-small-en-v1.5` (`Δ_NI=-0.005`, `k=128`):
  - **`nfcorpus`:** **`ni_pass=True`**, `Δ=+0.004691, CI95=[-0.001280, +0.012585]`, **`99.81%`** vs `98.42%` `nDCG@10` ret (`0.798 MB`/`1.074 ms` vs `0.547 MB`/`0.542 ms`).
  - **`scifact`:** **`ni_pass=True`**, `Δ=+0.008073, CI95=[-0.001927, +0.021406]`, **`100.00%`** vs `98.88%` `nDCG@10` ret (`0.953 MB`/`1.175 ms` vs `0.622 MB`/`0.591 ms`).
- **Key engineering insight:** Because `bge-small` has a tighter cosine cone (anisotropic `μ≈0.57–0.67`), hardcoded `τ=0.30` admits more centroids (`+46–53%` bytes vs `fixed_p40`) while reaching `99.81–100.00%` retention. Scale-normalizing `τ` by `σ_cos` is the natural next step for encoder-invariant adaptive probing.

## Open Gates
- Independent native Windows confirmation of Round 244 Parts 1–4 + Round 245 Parts 1–2 and prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
