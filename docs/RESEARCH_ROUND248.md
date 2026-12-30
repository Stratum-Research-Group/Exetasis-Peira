# Research Round 248

- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — Universal `k_σ` Scale-Normalized Routing Frontier (`research_round248_part1_ksigma_frontier.py`)

- **Script:** `research_round248_part1_ksigma_frontier.py`
- **Results:** `runs_v3/research_round248_part1_ksigma_frontier/results.json` (`sha256=700c068198bdccfb930595e7f668970fff0662cb6b6fda7a85a1956023477869`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Swept `k_σ ∈ {1.0, 1.25, 1.5, 2.0, 2.5}` (`τ = k_σ · σ_cos`) across **all 4 cached encoders** (3 families, 384-d & 768-d) on BEIR `scifact` (`5,183` docs, `300` q, `k=128, p_min=8, p_max=80, C=50`):
  - **Smallest universal `>= 99%` multiplier:** **`k_σ = 2.0`** (`99.19%–100.14%` `nDCG@10` retention on **`4/4`** encoders, beating `fixed_p40` quality on **`4/4`**!):
    - `minilm_l6`: `0.565 MB` (**`-9.5%`** vs `p40` `0.624 MB`), **`99.57%`** vs `98.32%`.
    - `bge_small`: `0.805 MB` vs `0.638 MB`, **`100.01%`** vs `98.80%`.
    - `e5_small`: `0.919 MB` vs `0.637 MB`, **`99.19%`** vs `98.62%`.
    - `bge_base` (768-d): `1.455 MB` vs `1.265 MB`, **`100.14%`** vs `99.59%`.
  - **`k_σ = 1.5`** saves bytes on `3/4` encoders (`minilm_l6`: `-28.0%`, `bge_base`: `-13.9%`, `bge_small`: `-1.4%`) while holding `98.72%–99.75%` retention.

## Part 2 — Zero-Shot `τ = 2.0 · σ_cos` Confirmation on `nfcorpus` (`research_round248_part2_k2_zero_shot.py`)

- **Script:** `research_round248_part2_k2_zero_shot.py`
- **Results:** `runs_v3/research_round248_part2_k2_zero_shot/results.json` (`sha256=6a117126a9c066bcc7e8a4a1934cf5ef68fb9c59c0de1e3b97bcdc090caac878`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Preregistered `Δ_NI = -0.005` vs `fixed_p40` across **all 4 cached encoders** on untouched BEIR `nfcorpus`: **`4/4` noninferiority passes (`2/4` strictly superior, `CI95 > 0`!)**:
  - `minilm_l6` (`τ=0.2692`): `ni=True`, `98.35%` vs `97.82%`, `Δ=+0.00168`, `CI95=[-0.003151, +0.007015]` (`0.583` vs `0.517 MB`).
  - `bge_small` (`τ=0.1311`): `ni=True`, `99.53%` vs `98.19%`, `Δ=+0.00452`, `CI95=[-0.001214, +0.011947]` (`0.755` vs `0.559 MB`).
  - **`e5_small` (`τ=0.0502`):** `ni=True`, **`98.97%` vs `96.96%`**, **`Δ=+0.00645, CI95=[+0.001516, +0.012268]`** (strictly superior; `0.754` vs `0.541 MB`).
  - **`bge_base` (768-d, `τ=0.1392`):** `ni=True`, **`100.00%` vs `97.80%`**, **`Δ=+0.00817, CI95=[+0.000977, +0.017378]`** (strictly superior; `1.524` vs `1.119 MB`).

## Open Gates
- Independent native Windows confirmation of Round 247 Parts 1–3 + Round 248 Parts 1–2 and prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
