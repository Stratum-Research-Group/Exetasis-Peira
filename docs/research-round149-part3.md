# Research Round 149 (Part 3) — Real-Corpus Validation (SciFact & NFCorpus)

Addressing review **`ab7b72f`** High item `#6` (parent commit **`9185bc5c3e0c40ee454d1d9cbf025c8ae656f265`**).

## Artifacts & Verification
- **Script:** `research_round149_part3.py` (SHA-256: `b847819c97b3f341b0bde867b0d8cb530c764105b89273768e0e62b9c21fae46`)
- **Results:** `runs_v3/research_round149_part3/results.json` (SHA-256: `484821fd93e3e522e36612c9a32af45f646225b02b4b9b211ff3c31c0d1e11c8`)
- **Per-query logs:**
  - `runs_v3/research_round149_part3/scifact_per_query.json.gz` (SHA-256: `a27ba57db830290d4b6c6459d3da1c1e52e7c050ef8b44f66124b94b3d6f48c7`)
  - `runs_v3/research_round149_part3/nfcorpus_per_query.json.gz` (SHA-256: `433e2f3b16d710e297a906372d6eaf721ef1c9078286cd4398d946a411132f31`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> all 3 files `OK`
- **Model & hardware:** `sentence-transformers/all-MiniLM-L6-v2` (`d = 384`, unit-normalized FP32, offline local cache), `cuda` (`NVIDIA GeForce RTX 5060 Ti`), `process_vmhwm_mb = 1849.47 MiB`
- **Overall:** `all_ok: true` — `35.32 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Real-Corpus Results (Full FP64 Ground-Truth Reference)

### 1. SciFact (`5,183` distinct docs, `1,109` real queries with qrels)
- **Storage & preprocessing:** FP32 backing `7,961,088 B` · INT4 index `1,057,332 B` (`7.53×`, pack `0.030 s`) · INT8 index `2,052,468 B` (`3.88×`, pack `0.011 s`) · encode `11.29 s`
- **Autonomous selector (10-query INT4 probe, threshold `<= 2.0%`):** `probe_mean_cands = 186.9` (`3.61%`) → chose **`int8`**
- **Relevance (identical across all methods):** `Recall@5 = 0.7356`, `nDCG@5 = 0.6385`, `MRR@10 (from top-5) = 0.6154`

| Method | Phase | Exact Top-5 | Mean Cands | p95 / Max Cands | p50 Latency | p95 Latency | p99 Latency | `majflt` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | cold | `1,109 / 1,109` | `5,183.0` | `5,183 / 5,183` | `0.773 ms` | `1.189 ms` | `1.576 ms` | `0` |
| `fp32` | warm | `1,109 / 1,109` | `5,183.0` | `5,183 / 5,183` | `0.778 ms` | `1.208 ms` | `1.441 ms` | `0` |
| `int4` | cold | `1,109 / 1,109` | `115.3` | `380 / 871` | `0.318 ms` | `1.057 ms` | `1.488 ms` | `0` |
| `int4` | warm | `1,109 / 1,109` | `115.3` | `380 / 871` | `0.314 ms` | `1.084 ms` | `1.589 ms` | `0` |
| `int8` | cold | `1,109 / 1,109` | **`16.0`** | **`16 / 16`** | **`0.165 ms`** | **`0.224 ms`** | **`0.264 ms`** | `0` |
| `int8` | warm | `1,109 / 1,109` | **`16.0`** | **`16 / 16`** | **`0.160 ms`** | **`0.218 ms`** | **`0.243 ms`** | `0` |

### 2. NFCorpus (`3,633` distinct docs, `3,237` real queries with qrels)
- **Storage & preprocessing:** FP32 backing `5,580,288 B` · INT4 index `741,132 B` (`7.53×`, pack `0.015 s`) · INT8 index `1,438,668 B` (`3.88×`, pack `0.007 s`) · encode `7.76 s`
- **Autonomous selector (10-query INT4 probe, threshold `<= 2.0%`):** `probe_mean_cands = 104.5` (`2.88%`) → chose **`int8`**
- **Relevance (identical across all methods):** `Recall@5 = 0.1058`, `nDCG@5 = 0.3494`, `MRR@10 (from top-5) = 0.5034`

| Method | Phase | Exact Top-5 | Mean Cands | p95 / Max Cands | p50 Latency | p95 Latency | p99 Latency | `majflt` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | cold | `3,237 / 3,237` | `3,633.0` | `3,633 / 3,633` | `0.480 ms` | `0.683 ms` | `0.823 ms` | `0` |
| `fp32` | warm | `3,237 / 3,237` | `3,633.0` | `3,633 / 3,633` | `0.482 ms` | `0.759 ms` | `1.078 ms` | `0` |
| `int4` | cold | `3,237 / 3,237` | `159.9` | `543.4 / 2,044` | `0.307 ms` | `1.325 ms` | `2.203 ms` | `0` |
| `int4` | warm | `3,237 / 3,237` | `159.9` | `543.4 / 2,044` | `0.309 ms` | `1.373 ms` | `2.147 ms` | `0` |
| `int8` | cold | `3,237 / 3,237` | **`16.0`** | **`16 / 16`** | **`0.134 ms`** | **`0.201 ms`** | **`0.302 ms`** | `0` |
| `int8` | warm | `3,237 / 3,237` | **`16.0`** | **`16 / 16`** | **`0.130 ms`** | **`0.177 ms`** | **`0.200 ms`** | `0` |

## Methodology Notes & Scope Limits
- Across **`4,346` real queries** on **two distinct BEIR corpora**, certified `INT8` achieved **`4,346 / 4,346` exact ordered top-5 agreement** with full FP64 scoring, kept reranking at exactly the **`16`-row initial seed window** on **every single query** (`max_cands = 16`), and was autonomously selected by the 10-query `INT4` probe on both corpora.
- `int4` and `int8` pre-unpack codes once in RAM for the scan pass (matching R148/R149); exact FP64 reranking fetches only surviving certified candidates from backing FP32 storage via `os.pread`.
- Because SciFact (`7.96 MiB` FP32) and NFCorpus (`5.58 MiB` FP32) fit comfortably in host page cache (`majflt = 0`), hard-fault memory-pressure crossovers remain characterized by the larger `146.48–307.2 MiB` cgroup-bounded `btrfs` sweeps (R144p3–R147p2). A larger real-document corpus (`>= 100k` real embeddings) under strict `MemoryMax` remains a natural next follow-up.
