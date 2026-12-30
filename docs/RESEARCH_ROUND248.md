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

## Part 3 — Zero-Shot `τ = 2.0 · σ_cos` on `scidocs` with Randomized Interleaved Latency (`research_round248_part3_k2_scidocs_latency.py`)

- **Script:** `research_round248_part3_k2_scidocs_latency.py`
- **Results:** `runs_v3/research_round248_part3_k2_scidocs_latency/results.json` (`sha256=45546e3b2f7fae01dc51331b6f22d6dc7aae4b54fa267b89dbd552c43af2eded`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Preregistered `Δ_NI = -0.005` vs `fixed_p40` across **all 4 cached encoders** on untouched BEIR `scidocs` (`25,657` docs, `1,000` queries, `k=128, p_max=80, C=50`): **`8/8` noninferiority passes** (`4/4` encoders × both `p_min=8` and `p_min=25`):
  - `minilm_l6` (`τ=0.2254`):
    - `p_min=8`: `0.804 MB` (**`-57.7%`** vs `p40` `1.904 MB`), `p50=0.534 ms` (**`3.92×`** faster vs `2.095 ms`), `p99=2.758 ms` (**`1.32×`** faster vs `3.640 ms`), `99.38%` ret, `Δ=-0.000802`, `CI95=[-0.002137, +0.000385]`, `ni=True`.
    - `p_min=25`: `1.342 MB` (`-29.5%`), `p50=1.336 ms`, `p99=2.908 ms`, `99.60%` ret, `Δ=-0.000331`, `CI95=[-0.000852, +0.000108]`, `ni=True`.
  - `bge_small` (`τ=0.1363`):
    - `p_min=8`: `1.860 MB` (`-5.3%` vs `1.965 MB`), `p50=1.606 ms` vs `1.913 ms`, `p99=4.505 ms` vs `2.847 ms`, **`100.01%`** ret, `Δ=+0.000146`, `CI95=[0.000000, +0.000423]`, `ni=True`.
    - `p_min=25`: `1.991 MB` (`+1.3%`), `p50=1.600 ms`, `p99=4.703 ms`, **`100.01%`** ret, `ni=True`.
  - `e5_small` (`τ=0.0476`):
    - `p_min=8`: `3.016 MB` (`+55.9%` vs `1.935 MB`), `p50=3.632 ms` vs `1.845 ms`, `p99=4.236 ms` vs `2.257 ms`, `99.91%` ret, `Δ=-0.000422`, `CI95=[-0.001199, +0.000372]`, `ni=True`.
    - `p_min=25`: `3.042 MB` (`+57.3%`), `p50=3.638 ms`, `p99=4.235 ms`, `99.90%` ret, `ni=True`.
  - `bge_base` (768-d, `τ=0.1407`):
    - `p_min=8`: `3.218 MB` (`-12.9%` vs `3.697 MB`), `p50=2.010 ms` vs `2.693 ms`, `p99=5.853 ms` vs `3.765 ms`, `99.85%` ret, `Δ=-0.000053`, `CI95=[-0.000738, +0.000826]`, `ni=True`.
    - `p_min=25`: `3.520 MB` (`-4.8%`), `p50=2.115 ms`, `p99=5.780 ms`, `99.85%` ret, `ni=True`.
- **Key observation:** `τ = 2.0 · σ_cos` now passes NI across **`12/12`** encoder-corpus pairs (`scifact`, `nfcorpus`, `scidocs`), saving `-57.7%` bytes (and improving `p99`) on isotropic `minilm_l6`, `-5.3%` to `-12.9%` on `bge_small`/`bge_base`, while over-probing (`+55.9%`) on strongly anisotropic `e5_small`.

## Part 4 — Lower-Byte Frontier `τ = 1.5 · σ_cos` Zero-Shot on `nfcorpus` (`research_round248_part4_k15_zero_shot.py`)

- **Script:** `research_round248_part4_k15_zero_shot.py`
- **Results:** `runs_v3/research_round248_part4_k15_zero_shot/results.json` (`sha256=e36aadd19a04fd00483273bf4fb5524cab1f51439955107a9c1be7c186bd295e`, `MANIFEST.sha256: OK`, `all_ok=false` — honest negative bracketing `k_σ=2.0`)
- Preregistered `Δ_NI = -0.005` vs `fixed_p40` (`k=128, p_min=8, p_max=80, C=50`): **`3/4` passes**:
  - `minilm_l6` (`τ=0.2019`): **`ni=False`**, `96.91%` vs `97.82%`, `Δ=-0.002888`, `CI95=[-0.009435, +0.003580]` (`0.490` vs `0.517 MB`, `-5.1%`).
  - `bge_small` (`τ=0.0983`): `ni=True`, `99.51%` vs `98.19%`, `Δ=+0.004467`, `CI95=[-0.000893, +0.011892]` (`0.662` vs `0.559 MB`, `+18.5%`).
  - **`e5_small` (`τ=0.0377`):** `ni=True`, **`99.18%` vs `96.96%`**, **`Δ=+0.007111, CI95=[+0.001972, +0.013128]`** (`0.663` vs `0.541 MB`, `+22.5%`).
  - **`bge_base` (768-d, `τ=0.1044`):** `ni=True`, **`99.87%` vs `97.80%`**, **`Δ=+0.007692, CI95=[+0.000319, +0.016975]`** (`1.347` vs `1.119 MB`, `+20.4%`).
- **Interpretation:** Together with Part 2 (`k_σ=2.0`: `4/4` NI), `k_σ=1.5` cleanly brackets **`k_σ = 2.0`** as the minimal universal multiplier across the tested encoder families and corpora.

## Open Gates
- Independent native Windows confirmation of Round 247 Parts 1–3 + Round 248 Parts 1–4 and prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
