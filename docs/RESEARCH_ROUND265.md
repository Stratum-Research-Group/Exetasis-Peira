# Research Round 265

- **Baseline:** Round 264 pushed at `5b15306f8cc98aba560b51551a08afad90a687b2` (`origin/main`).
- **Frozen worker:** `round264_worker.py` (`sha256=699ff93ca7cba6fa4ca0f7c6424be64380728b7b63312a8858b39fe527c24e94`, untouched).

## Part 1 — Cross-Encoder 1M BEIR `nq` Replication (`BAAI/bge-small-en-v1.5`, `research_round265_part1_1m_bge_small_600q.py`)

- **Script:** `research_round265_part1_1m_bge_small_600q.py`
- **Results:** `runs_v3/research_round265_part1_1m_bge_small_600q/results.json` (`MANIFEST.sha256: OK`, **honest `all_ok=false` preserved**, `encode_s=2303.00`, `elapsed_s=2407.67`)
- **Corpus:** exact first `1,000,000` distinct real BEIR `nq` passages encoded with **`BAAI/bge-small-en-v1.5`** (384-d, `mean_cos_sample=0.4272`) × **`600` strictly non-overlapping fresh queries (`test640..test1239`, `0` overlap duplicates)**:

| Arm | `all-MiniLM-L6-v2` (R264) | `bge-small-en-v1.5` (R265) | Set omissions | Order-only | Recall@10 % | 95% upper miss bound |
|---|---:|---:|---:|---:|---:|---:|
| `fp16_raw` | `506/600` (`84.33%`) | `437/600` (`72.83%`) | `29` | `134` | `99.5167%` | `30.3168%` |
| `c10_orig_fp32_rerank` | `599/600` (`99.83%`) | `593/600` (`98.83%`) | `0` | `7` | `100.0000%` | `2.1801%` |
| `c20_orig_fp32_rerank` | **`600/600` (`100.00%`)** | **`599/600` (`99.83%`)** | **`0`** | **`1`** | `100.0000%` | `0.7882%` |
| **`c40_orig_fp32_rerank`** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** | **`0`** | **`0`** | **`100.0000%`** | **`0.4980%`** |
| **`c80_orig_fp32_rerank`** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** | **`0`** | **`0`** | **`100.0000%`** | **`0.4980%`** |

- **Key scientific finding:** Higher-anisotropy `BAAI/bge-small-en-v1.5` (`mean_cos=0.4272`) exposes **1 order-only miss at `C=20`** (`599/600`, `0` set omissions, `all_ok=false` preserved). **`C=40` and `C=80` both achieve `600/600` (`0.4980%` `< 0.5%` one-sided 95% upper bound)**, establishing **`C=40`** as the **cross-encoder-safe default** at 1M-document scale.
- **Full-coverage batched `B=64` (incl. incomplete final batch `24`):** `600/600` visited, `600/600` exact ordered matches, **`7,071.6 QPS`** sustained wall-clock (`0.085 s`).

## Part 2 — Original-FP32 `C=20` vs `C=40` Storage Economics & Memory Accounting (`research_round265_part2_rerank_storage_economics.py`)

- **Script:** `research_round265_part2_rerank_storage_economics.py`
- **Results:** `runs_v3/research_round265_part2_rerank_storage_economics/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=0.93`)
- **Reranking cost (`100k × 384` FP32, `300` queries):**
  - `C=20` (`30.0 KB`/query): RAM `p50=0.0069 ms` (`p99=0.0082 ms`), warm `mmap` `p50=0.0127 ms` (`p99=0.0600 ms`, `1.84×`).
  - **`C=40` (`60.0 KB`/query):** RAM **`p50=0.0105 ms`** (`p99=0.0134 ms`, only **`+0.0036 ms`** vs `C=20`), warm `mmap` **`p50=0.0111 ms`** (`p99=0.0211 ms`, `1.06×`).
- **Complete memory footprint (`100k` measured / `1M` extrapolated):**
  - `100k`: `76.8 MB` GPU FP16 + `153.6 MB` host FP32.
  - `1M`: `768.0 MB` GPU FP16 + `1,536.0 MB` host FP32 (RAM or `mmap`).

## Open Gates
- Independent native Windows verification of `round264_worker.py` (`1a92a2f`) and Round 264 Parts 2–3 (`5b15306`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
