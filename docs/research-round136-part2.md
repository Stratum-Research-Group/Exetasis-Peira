# Research Round 136 (Part 2) — Locality Phase Diagram (`btrfs`) & 1,000-Query Direct FP32 vs Predecoded INT4

Addresses High items **#5** and **#6** from review commit `1efd399` against parent `7ca442ddaa7757fb1b096ab26b8ffa91fdb73f24`.

## Summary

- **Script:** `research_round136_part2.py` (`OPENBLAS_NUM_THREADS=2`, `50.44s`, `script_sha256`: `507e1aa0a84e1abce0126724204b6f831b2f27601a5f91e4ccb7410d050313f7`).
- **Artifact:** `runs_v3/research_round136_part2/results.json` (`SHA-256: c834810830880cb62094df5869bc9be2f44f351ade2f25a03a2d699e92176daf`, `MANIFEST.sha256`: `results.json: OK`).

## #6 · High · Unsupervised locality phase diagram on `btrfs` (`100k × 384`, `1,000` true clusters, `250/250` decoded winners)

| `σ` | `k_learn` | Mean true clusters/shortlist | Random calls | Learned calls | Call reduction | `read_bytes` delta | Random → Learned `p95` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.04` | `128` | `1.00` | `3,998` | `3,726` | `-6.8%` | `+17.8%` | `1.64 → 1.57` |
| **`0.04`** | **`512`** | **`1.00`** | `3,998` | **`2,942`** | **`-26.4%`** | `+130.4%` | **`1.64 → 1.41`** |
| `0.08` | `128` | `1.00` | `3,998` | `3,892` | `-2.6%` | `+4.3%` | `1.65 → 3.60` |
| `0.08` | `512` | `1.00` | `3,998` | `3,202` | `-19.9%` | `+61.6%` | `1.65 → 2.02` |
| `0.12` | `128` | `4.22` | `3,997` | `3,963` | `-0.8%` | `+0.6%` | `1.95 → 1.65` |
| `0.12` | `512` | `4.22` | `3,997` | `3,660` | `-8.4%` | `+17.1%` | `1.95 → 2.77` |
| `0.15` | `128` | `12.16` | `3,999` | `3,993` | `-0.1%` | `-0.5%` | `3.28 → 4.29` |
| `0.15` | `512` | `12.16` | `3,999` | `3,972` | `-0.7%` | `+1.5%` | `3.28 → 3.50` |

**Key takeaway:** Shortlist cluster concentration (`1.00` at `σ ≤ 0.08` vs `12.16` at `σ = 0.15`) accurately predicts syscall coalescing (`-26.4%` calls at `σ=0.04, k=512` vs `-0.7%` at `σ=0.15`). On `btrfs`, however, sequential clustering also triggered **OS readahead amplification** (`+130.4%` backing bytes at `σ=0.04, k=512`), so `call_reduction` does **not** automatically imply fewer backing bytes!

## #5 · High · Direct FP32 vs predecoded INT4 + rerank (`1,000` held-out queries, `1,000/1,000` agree)

| Batch size | Direct FP32 `p50 / p95` (ms) | Predecoded INT4 + rerank `p50 / p95` (ms) |
|---:|---:|---:|
| **`1`** | **`5.52 / 5.93`** | `6.22 / 6.98` |
| **`10`** | **`12.90 / 13.89`** | `21.35 / 22.97` |
| **`50`** | **`25.99 / 27.79`** | `72.14 / 77.10` |

When FP32 originals fit in RAM, **direct FP32 argmax beats predecoded INT4 + rerank at every tested batch size**.
