# Research Round 258

- **Prior HEAD:** `102f9a8178ef3559e96a7d73ba741584d9dda2af` (all Round 254–257 items complete, awaiting independent native Windows review)
- **Frozen workers (all untouched):** `round241_worker.py` (`11382e622462...`), `round257_worker.py` (`60615ae2c1d6...`)

## Part 1 — `trec-covid` (`171,332` Docs) `K=128/256/512` Equal-Byte Scaling (`research_round258_part1_trec_covid_scaling.py`)

- **Script:** `research_round258_part1_trec_covid_scaling.py`
- **Results:** `runs_v3/research_round258_part1_trec_covid_scaling/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=133.3`, `elapsed_s=141.8`)
- **Setup:** Unseen BEIR `trec-covid` (`171,332` docs, `50` queries, `all-MiniLM-L6-v2`, `C=50`, `2` seeds, GPU spherical k-means), matched to `K=128, p=32` decoded bytes (`±0.08%`).
- **Results (`exact_ndcg10` reference):**
  - **`K=128` (`p=32, 32`):** **`build=0.311s`**, **`idx=34.12 MB`**, `mb=11.419 (+0.00%)`, **`ret=99.85%`**, **`p50=13.192 ms`**, `p99=16.026 ms`, **`74.8 QPS`**.
  - `K=256` (`p=68, 60`): `build=0.375s`, `idx=34.317 MB`, `mb=11.422 (+0.02%)`, `ret=99.81%`, `p50=14.012 ms`, **`p99=15.699 ms`**, `71.0 QPS`.
  - `K=512` (`p=128, 120`): `build=0.392s`, `idx=34.710 MB`, `mb=11.410 (-0.08%)`, `ret=99.81%`, `p50=14.340 ms`, `p99=17.214 ms`, `70.2 QPS`.
- **Scaling Conclusion (`33×` range: `N = 5,183` → `171,332`):** Across `scifact`, `scidocs`, `fiqa`, and `trec-covid`, **`K=128`** at matched decoded bytes consistently delivers the best retention, fastest build time, smallest index footprint, fastest `p50`, and highest `QPS`.

## Part 2 — 768-d `bge-base-en-v1.5` Counterexample (`research_round258_part2_bge_base_768d_k_scaling.py`)

- **Script:** `research_round258_part2_bge_base_768d_k_scaling.py`
- **Results:** `runs_v3/research_round258_part2_bge_base_768d_k_scaling/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s` recorded, `elapsed_s=188.45`)
- **Results (`scidocs`, `25,657` docs, `768`-d `bge-base-en-v1.5`, `C=50`, `2` seeds):**
  - `K=64` (`p=16, 19`): `build=0.063s`, `10.203 MB`, `3.161 MB (-0.71%)`, `99.26%`, `2.273/3.084 ms`, `432.8 QPS`.
  - `K=128` (`p=32, 32`): `build=0.065s`, `10.399 MB`, `3.183 MB (+0.00%)`, `99.50%`, `2.518/3.652 ms`, `383.8 QPS`.
  - **`K=256` (`p=50, 57`)**: `build=0.078s`, `10.793 MB`, `3.152 MB (-0.98%)`, **`99.92%`**, **`2.117/2.915 ms`**, **`460.7 QPS`**.
- **Conclusion:** Unlike 384-d `all-MiniLM-L6-v2` (where `K=128` won `4/4` corpora), 768-d `bge-base-en-v1.5` **reverses to `K=256`** at matched bytes (`+0.42 pp` retention, `1.20×` higher `QPS`, `20%` lower `p99`). Optimal `K*` is encoder-geometry dependent, not a universal constant.

## Open Gates
- Independent native Windows verification of `round257_worker.py` (`#1–#8`) and `research_round257_part2_emission_fence_64k.py` (`#9–#11`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
