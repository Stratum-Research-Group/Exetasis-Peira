# Research Round 259

- **Review baseline:** `f786f56` (independent Round 259 review)
- **Current worker:** `round258_worker.py` (`sha256=1b70ec106461892b6f7d617c4c61a6153dbe5a048ca980084c7002c85f18287a`) — Phase A/B fixes pushed at `dc24a2a`, awaiting independent native Windows rerun (`#8`).

## Part 1 — True Online Routing Economics: `equal_byte` vs `equal_row` (`#9–#11, #14`, `research_round259_part1_online_routing_economics.py`)

- **Script:** `research_round259_part1_online_routing_economics.py`
- **Results:** `runs_v3/research_round259_part1_online_routing_economics/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `online_routing_timed=true`, `elapsed_s=414.17`)
- **Methodology:** Centroid scoring (`cents @ q`) and centroid ordering (`np.lexsort`) are **inside the timed retrieval path**; `K ∈ {64, 128, 256}` execution order is randomized per query across `500` held-out `scidocs` queries; preregistered falsifiable gates enforce `max_abs_drift_pct <= 2.5%` and negative control `K=128, p=1` `< 90%` retention.
- **Negative controls (`K=128, p=1`):** `minilm_l6=75.10%` (`< 90%`), `bge_base=77.23%` (`< 90%`).
- **Results (`K256 - K128` paired bootstrap `CI95`):**
  - `minilm_l6 | equal_byte` (`max_drift=2.09%`): `K128` (`6,857.7` rows, `99.25%`, `1.821/2.941 ms`) vs **`K256` (`5,818.0` rows, `99.56%`, `1.816/2.683 ms`)** | `ΔnDCG=+0.000653 [-0.001627, +0.002910]`, **`Δp99=-0.258 ms [-0.500, -0.038]`**.
  - `minilm_l6 | equal_row` (`max_drift=1.21%`): **`K128` (`99.25%`, `1.858/3.187 ms`)** vs `K256` (`99.53%`, `2.158/3.298 ms`) | `ΔnDCG=+0.000591 [-0.001685, +0.002844]`, `Δp99=+0.111 ms [-0.526, +0.784]`.
  - `bge_base | equal_byte` (`max_drift=2.01%`): `K128` (`99.70%`, `2.516/3.367 ms`) vs **`K256` (`99.86%`, `2.497/3.269 ms`)** | `ΔnDCG=+0.000340 [-0.001151, +0.002211]`, `Δp99=-0.098 ms [-0.343, +0.242]`.
  - `bge_base | equal_row`: **`K128` (`99.70%`, `2.769/4.872 ms`)** vs `K256` (`99.86%`, `3.125/4.962 ms`) | `ΔnDCG=+0.000340 [-0.001151, +0.002211]`, `Δp99=+0.089 ms [-0.750, +0.851]`.
- **Conclusion:** Separating `equal_byte` from `equal_row` resolves the tradeoff cleanly — at **matched memory traffic (`equal_byte`)**, `K=256` scans ~`1,040` fewer rows/query on `minilm_l6` and delivers a statistically significant **`-0.258 ms` lower `p99`**; at **matched scanned rows (`equal_row`)**, `K=128` is faster at the median on both encoders due to lower centroid-scoring and list-dispatch overhead.

## Part 2 — Independent `trec-covid` Cal/Eval Split (`#12, #14`, `research_round259_part2_trec_covid_cal_eval.py`)

- **Script:** `research_round259_part2_trec_covid_cal_eval.py`
- **Results:** `runs_v3/research_round259_part2_trec_covid_cal_eval/results.json` (`MANIFEST.sha256: OK`, **`all_ok=false` preserved honestly**, `elapsed_s=256.69`)
- **Setup:** BEIR `trec-covid` (`171,332` docs), strict `25`-cal / `25`-eval split by SHA-256, online centroid scoring + ordering inside timer, randomized per-query `K ∈ {128, 256, 512}`.
- **Falsifiable gate result:** `max_abs_drift_pct=0.13%` (`drift_gate_ok=true`), while negative control `K=128, p=1` achieved **`92.14%`** (above `< 90.0%`, so `all_ok=false` is preserved).
- **Results (`equal_byte`, `±0.13%`):**
  - `K=128` (`p=32`, `11.011 MB`, `54,230.2` rows): `100.0%`, `14.028 / 18.259 ms`.
  - `K=256` (`p=60`, `11.013 MB`, `53,247.0` rows): `99.62%`, `13.605 / 16.343 ms` (`Δp99=-1.916 ms [-2.598, -0.336]` vs `K=128`).
  - **`K=512` (`p=116`, `10.996 MB`, `51,177.0` rows):** **`100.0%`**, **`12.697 / 15.791 ms`** (`3,053` fewer rows/query than `K=128`).

## Open Gates
- Independent native Windows regression testing (`#8`) of `round258_worker.py` (`dc24a2a`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
