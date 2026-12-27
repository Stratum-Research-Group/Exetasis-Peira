# Research Round 150 (Part 2) — Real-Corpus Seed Floor & Disjoint Selector Stability

Addressing review **`57a4077`** High items `#4`–`#5` (parent commit **`60f6897a9904e443bc7c4dee0002f99470c97b61`**).

## Artifacts & Verification
- **Worker:** `round150_worker.py` (SHA-256: `2cc3a809bd86fd723cca1c62e8beff4cf062560655b3fb25e7fa7949ef3cfb1e`)
- **Script:** `research_round150_part2.py` (SHA-256: `700fe8b5e6051a2843d00edfa8e893c4e8002b4587e8e846249b1b5bacc938fb`)
- **Results:** `runs_v3/research_round150_part2/results.json` (SHA-256: `c4954085b13a198754d7a262c02b4f265ffdb5b78f9618ccca7447d0199bf0e9`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Model & hardware:** `sentence-transformers/all-MiniLM-L6-v2` (`d = 384`, offline cache), `cuda`
- **Overall:** `all_ok: true` — `26.53 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #4 (High) — Seed Floor & True Top-10 Relevance on Held-Out `test` Splits
Preserves BEIR `train`/`test` splits strictly disjoint (SciFact: `809` train / `300` test; NFCorpus: `2,590` train / `323` test). All certified runs achieved **`100%` exact ordered top-5 and top-10 agreement** with full FP64 reference.

#### Top-5 Seed Floor (`k = 5`, held-out `test`)
| Corpus | Precision | `seed_k` | Mean Cands | p95 / Max Cands | p50 / p95 Latency | Exact Top-5 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| SciFact | `int8` | `5` | **`5.79`** | `8 / 12` | `0.098 / 0.152 ms` | `300 / 300` |
| SciFact | `int8` | `8` | `8.04` | `8 / 12` | `0.093 / 0.132 ms` | `300 / 300` |
| SciFact | `int8` | `16` | `16.00` | `16 / 16` | `0.102 / 0.163 ms` | `300 / 300` |
| SciFact | `int4` | `5` | `114.85` | `352.2 / 647` | `0.191 / 0.497 ms` | `300 / 300` |
| NFCorpus | `int8` | `5` | **`5.98`** | `8 / 11` | `0.065 / 0.102 ms` | `323 / 323` |
| NFCorpus | `int8` | `8` | `8.05` | `8 / 11` | `0.065 / 0.094 ms` | `323 / 323` |
| NFCorpus | `int8` | `16` | `16.00` | `16 / 16` | `0.072 / 0.102 ms` | `323 / 323` |
| NFCorpus | `int4` | `5` | `187.61` | `723.7 / 1,286` | `0.171 / 0.749 ms` | `323 / 323` |

- **True top-10 relevance (held-out `test`, identical across all certified configs):**
  - **SciFact:** `Recall@10 = 0.7833`, `nDCG@10 = 0.6451`, `MRR@10 = 0.6047` (`int8_seed16`: `16.05` mean cands, `0.104 ms` p50)
  - **NFCorpus:** `Recall@10 = 0.1550`, `nDCG@10 = 0.3173`, `MRR@10 = 0.5077` (`int8_seed16`: `16.05` mean cands, `0.080 ms` p50)
- **Naive fixed-seed control (no certified bound, `seed_k = 5`):** SciFact `int4` dropped to `195 / 300` (`int8`: `293 / 300`); NFCorpus `int4` dropped to `208 / 323` (`int8`: `307 / 323`). Certified bounds recover **`100%`** with only **`5.79`–`5.98`** mean exact FP64 candidates for `INT8`!

### #5 (High) — Disjoint Precision Selector Stability (`train` probe → `test` eval, `500` draws)
| Corpus | Probe Size `m` | `P(select INT8)` | Mean Total Probe Cands | Mean Test p50 Regret (vs fixed `INT8`) |
| --- | ---: | ---: | ---: | ---: |
| SciFact | `10` | `0.576` | `1,158.9` | `0.0393 ms` |
| SciFact | `50` | `0.790` | `5,938.8` | `0.0195 ms` |
| SciFact | `100` | `0.876` | `11,684.3` | `0.0115 ms` |
| NFCorpus | `10` | `0.974` | `1,603.8` | `0.0027 ms` |
| NFCorpus | `50` | `1.000` | `7,941.5` | `0.0000 ms` |
| NFCorpus | `100` | `1.000` | `15,828.2` | `0.0000 ms` |

## Remaining Open Item
- `#6` (High): `>= 100,000` distinct real-document constrained-memory benchmark with optimized FP32 baseline and separate FP64 oracle (pending staging of a `100k+` real retrieval corpus).
