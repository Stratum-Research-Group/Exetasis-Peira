# Research Round 266

- **Baseline:** Round 265 pushed at `271c440dd9b08a7cbe79c2348365aab3f450e16b` (`origin/main`).
- **Frozen worker:** `round264_worker.py` (`sha256=699ff93ca7cba6fa4ca0f7c6424be64380728b7b63312a8858b39fe527c24e94`, untouched).

## Part 1 — Third-Architecture 1M BEIR `nq` Replication (`intfloat/e5-small-v2`, `research_round266_part1_1m_e5_small_600q.py`)

- **Script:** `research_round266_part1_1m_e5_small_600q.py`
- **Results:** `runs_v3/research_round266_part1_1m_e5_small_600q/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `encode_s=1174.17`, `elapsed_s=1260.48`)
- **Corpus:** exact first `1,000,000` distinct real BEIR `nq` passages encoded with **`intfloat/e5-small-v2`** (`query:`/`passage:` prefixes, 384-d, **`mean_cos_sample=0.7070`**) × **`600` strictly non-overlapping fresh queries (`test640..test1239`, `0` overlap duplicates)**.

### Three-Architecture 1M BEIR `nq` Summary (`test640..test1239`, `600` queries each)

| Arm | `all-MiniLM-L6-v2` (R264) | `bge-small-en-v1.5` (R265, `μ=0.4272`) | `e5-small-v2` (R266, `μ=0.7070`) |
|---|---:|---:|---:|
| `fp16_raw` | `506/600` (`84.33%`) | `437/600` (`72.83%`) | **`346/600` (`57.67%`, `62` set + `192` order)** |
| `c10_orig_fp32_rerank` | `599/600` (`99.83%`) | `593/600` (`98.83%`) | `599/600` (`99.83%`) |
| `c20_orig_fp32_rerank` | `600/600` (`100.00%`) | `599/600` (`99.83%`) | `600/600` (`100.00%`) |
| **`c40_orig_fp32_rerank`** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** |
| **`c80_orig_fp32_rerank`** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** | **`600/600` (`100.00%`)** |
| `c160_orig_fp32_rerank` | — | — | **`600/600` (`100.00%`)** |

- **Frozen `C=40` holds across ALL 3 architectures: `1,800/1,800` (`100.00%`, `0` misses, one-sided 95% upper bound `0.166%`)** — even when raw FP16 collapses to **`57.67%`** ordered accuracy on `e5-small-v2`!

## Open Gates
- Independent native Windows verification of `round264_worker.py` (`1a92a2f`) and Rounds 264–266.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
