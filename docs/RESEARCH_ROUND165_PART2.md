# Research Round 165 Part 2 — Causal Precision Selector & Randomized Service Crossover

**Review commit addressed:** `ba4a1bf` (High items #6 and #8)
**Base commit:** `cd228c624d9621dccd19875ee531514b28465e6a`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`real_100k_fiqa_tcov_minilm.npz`)

## Results — `research_round165_part2.py` (`runs_v3/research_round165_part2/results.json`)
- **#6 Causal precision selector (`20k` docs, `2×250` real query blocks, 25-query causal probe per block):**
  - `fixed_int8_ms=507.66 ms`
  - `optimistic_oracle_ms=571.67 ms` (even per-query hindsight cannot beat fixed `INT8` once dual load/probe cost is charged!)
  - `causal_selector_ms=582.29 ms` (`+74.63 ms` vs fixed `INT8`; block decisions `['int4', 'int8']`)
  - Recommendation: **keep `fixed_int8`**.
- **#8 Randomized service crossover (`25k` docs, exact ordered top-10 match on every batch):**
  - `B=1`: GEMM `1.088 ms` (`p99=1.336`) vs per-query `1.081 ms` (`p99=1.407`)
  - `B=4`: GEMM `2.894 ms` (`p99=3.688`) vs per-query `4.385 ms` (`p99=7.460`)
  - `B=6`: GEMM `3.752 ms` (`p99=5.437`) vs per-query `6.638 ms` (`p99=10.147`)
  - `B=8`: GEMM `3.935 ms` (`p99=4.437`) vs per-query `8.581 ms` (`p99=10.073`)
  - `B=10`: GEMM `4.767 ms` (`p99=5.339`) vs per-query `10.867 ms` (`p99=13.311`)
  - `B=12`: GEMM `5.241 ms` (`p99=6.973`) vs per-query `12.822 ms` (`p99=19.928`)
  - `B=16`: GEMM `6.028 ms` (`p99=6.545`) vs per-query `16.837 ms` (`p99=19.767`)
