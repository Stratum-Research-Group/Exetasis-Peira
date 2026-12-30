# Research Round 262

- **Baseline:** Round 261 closed at `7935a94d1f926c8c9671e5bdf731b2b4548ad773` (`50/50` Linux-side items complete, `16/16` manifests `OK`).
- **Frozen worker:** `round261_worker.py` (`sha256=92b395ef6fa6118346f94fb4dda5b630925d3fd2e27bdda6bab4c1c5f77bb486`, untouched).

## Part 1 — Multi-Query Batched Authenticated GPU Serving (`research_round262_part1_batched_gpu_serving.py`)

- **Script:** `research_round262_part1_batched_gpu_serving.py`
- **Results:** `runs_v3/research_round262_part1_batched_gpu_serving/results.json` (`MANIFEST.sha256: OK`, `all_ok=true`, `elapsed_s=2.94`, `peak_vram_mb=239.24`)
- **Corpus:** real `100,000 × 384` FP32 (`real_100k_fiqa_tcov_minilm.npz`), `80%`-eligible auth mask applied before `torch.topk`, host copy + CUDA sync timed:

| Batch size | Batch `p50` (ms) | Batch `p99` (ms) | Amortized / query (ms) | Throughput (QPS) | Parity vs `B=1` |
|---:|---:|---:|---:|---:|---:|
| `1` | `2.732` | `3.086` | `2.7319` | `366.0` | `256/256` (`100%`) |
| `4` | `2.739` | `3.151` | `0.6847` | `1,460.4` | `256/256` (`100%`) |
| `8` | `2.780` | `3.311` | `0.3475` | `2,877.3` | `256/256` (`100%`) |
| `16` | `2.943` | `3.364` | `0.1839` | `5,437.4` | `256/256` (`100%`) |
| `32` | `3.047` | `3.556` | `0.0952` | `10,500.8` | `256/256` (`100%`) |
| **`64`** | **`3.291`** | **`3.570`** | **`0.0514`** | **`19,445.1`** | **`256/256` (`100%`)** |

- Batching `B=64` delivers a **`53.1×` throughput gain** (`366.0 → 19,445.1 QPS`) for just **`+0.559 ms`** batch `p50` latency.

## Open Gates
- Independent native Windows verification of `round261_worker.py` (`781afde`) and Part 2 (`8d4a55e`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
