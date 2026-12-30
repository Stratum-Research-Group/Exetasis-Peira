# Research Round 244

- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — Equal-Physical-Byte `adaptive_cap80` vs `fixed_p36` with Per-Query Losses (`research_round244_part1_equal_cost_cap80.py`)

- **Script:** `research_round244_part1_equal_cost_cap80.py`
- **Results:** `runs_v3/research_round244_part1_equal_cost_cap80/results.json` (`sha256=0d2fe5df24dd82583601dd92bcd6407dbf322126355e9f6151923566e8c334be`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Calibration (`324` q) selected `fixed_p=36` matching `adaptive_cap80` (`2.151 MB`).
- Held-out evaluation (`324` untouched q, randomized interleaved):
  - **`adaptive_cap80`:** **`2.092 MB`** (`-3.1%`), `14.22%` decoded, **`p50=1.566 ms` (`1.32×` faster)**, `p95=4.894 ms`, `p99=5.415 ms`, **`98.87%` `nDCG@10` ret**, **`98.89%` overlap**.
  - **`fixed_p36`:** `2.158 MB`, `14.79%` decoded, `p50=2.070 ms`, **`p95=2.414 ms`**, **`p99=2.562 ms`**, `98.65%` `nDCG@10` ret, `98.58%` overlap.
- Paired `Δ nDCG@10`: `+0.000782`, `CI95=[-0.004444, +0.007062]`.
- **Per-query distribution (`324` q):** `318` tied (`98.1%`), `2` improved (best `+0.613147`), `4` regressed (worst `-0.386853`), `q05=median=q95=0.0`.

## Open Gates
- Independent native Windows confirmation of Round 243 Parts 1–5 + Round 244 Part 1 and prior open Windows deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
