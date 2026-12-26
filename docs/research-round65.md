# Research Round 65 — Sybil-Resistant Fusion, Low-Rank Temporal Domains, Streaming MAD + Abstention, Real SciFact Multi-Observation Retrieval, and 100k-Step Benchmark

- **Parent commit:** `7a506dca7cacb60bf8985c25ca92f7e45601dcb4` (Round 64)
- **Script:** [`research_round65.py`](../research_round65.py)
- **Artifact:** [`runs_v3/research_round65/results.json`](../runs_v3/research_round65/results.json)
  (`results.json` SHA-256: `45c9d7d4d40731c17d8be0dd24624ded4f57444265552d1d4a168d49b7c8768e`, verified against [`MANIFEST.sha256`](../runs_v3/research_round65/MANIFEST.sha256))
- **Elapsed runtime:** `28.86 s` (includes local CPU encoding of `300` SciFact abstracts + `50` real queries via cached `all-MiniLM-L6-v2`)

## Summary

| # | Direction | Key Finding | Verdict |
|---|---|---|---|
| **Q1** (`#2`) | Source-free / Sybil misinformation suppression | `src_only_clus_gls` collapses under 100% Sybil (**`12.321 / 12.201`**). **`content_dedup_gls` (`cos > 0.82`) cuts both Sybil attacks `~16.8×` (`0.729 / 0.728`)** while beating `naive` on `repeated_accurate` (**`0.065` vs `0.165`**). | **Pass** |
| **Q2** (`#3`) | Low-rank temporal domains (`F_0 + U_m V_m^T`, `d = 64`) | **`rank = 4`**: `22,528 B` (**`2.91×` smaller** than dense `65,536 B`) at error parity (`0.0333` vs `0.0331`). **`rank = 8`**: `28,672 B` (**`2.29×` smaller**) and **beats dense** (`0.0309`). Merge distance separates dup (`0.075`) vs diff (`0.712`, **`9.5×` margin**). | **Pass** |
| **Q3** (`#4`) | Streaming median/MAD + abstention under gradual drift | Removing fixed prior constants lowers raw AUC (`0.977 → 0.869`). Adding **conformal abstention (`|score| < 0.20`)** at `84.3%` coverage lifts `F1_dec` (`0.681 → 0.766`) and achieves the **lowest `mean_all_fact_err = 0.147`** (`−12.5%` vs R64 fixed prior `0.168`). | **Pass (tradeoff noted)** |
| **Q4** (`#5`) | Real SciFact multi-observation retrieval (`384D`) | `K = 1 → 8` noisy queries lift **`R@1: 0.460 → 0.740`**, **`R@10: 0.760 → 0.900`**, **`MRR: 0.584 → 0.802`**. Under `5` biased echo + `3` clean reformulations, redundancy deweighting lifts **`R@1: 0.680 → 0.800`**, **`MRR: 0.742 → 0.841`**. | **Pass (real data)** |
| **Q5** (`#6`) | Integrated `100,000`-step stream benchmark | **`43,273 steps/s`**, **`P50 = 16.1 µs`, `P95 = 27.2 µs`**, **`err² = 0.0168`**, **`0 NaNs`**, **`2,560 B`** permanent low-rank state (`VmHWM = 1,558.5 MiB` incl. Q4 PyTorch/`sentence-transformers` runtime). | **Pass** |

---

## Q1 (`#2`) — Source-Free Misinformation & Sybil Attack Suppression

Under a `100%` Sybil attack (`12` biased echoes carrying independent random source embeddings + `4` independent unbiased observations):

| Scenario (`K=16, d=32, n_q=100`) | `naive_equal` | `src_only_clus_gls` (R64) | **`content_dedup_gls`** | `joint_content_temporal_gls` |
|---|---:|---:|---:|---:|
| `repeated_accurate_dispersed` | `0.165` | **`0.042`** | `0.065` | `0.053` |
| **`sybil_echo_burst`** | `7.597` | `12.321` | **`0.729`** | `2.434` |
| **`sybil_echo_dispersed`** | `7.484` | `12.201` | **`0.728`** | `6.098` |

`content_dedup_gls` (`cos > 0.82` followed by coordinate-wise median centering + inverse-variance GLS) is strictly robust even when an attacker spoofs **both** source identity and dispersed arrival timestamps (`16.8× ↓` vs R64's source-only method), while preserving accurate consensus (`0.065` vs `0.165` naive).

---

## Q2 (`#3`) — Low-Rank Temporal Domain Compression (`d = 64`)

Four overlapping 64D domains with true rank-4 perturbations `ΔF_m = U_m V_m^T` around shared `F_0`.

| Model | Storage (f32) | Compression vs Dense | Mean Pred Err | Ratio vs Dense |
|---|---:|---:|---:|---:|
| `dense` (`4 × 64×64`) | `65,536 B` | `1.00×` | `0.0331` | `1.00×` |
| `rank = 2` | `19,456 B` | `3.37× ↓` | `0.1064` | `3.21×` |
| **`rank = 4`** | **`22,528 B`** | **`2.91× ↓`** | **`0.0333`** | **`1.01×`** |
| **`rank = 8`** | **`28,672 B`** | **`2.29× ↓`** | **`0.0309`** | **`0.93×`** |
| `rank = 16` | `40,960 B` | `1.60× ↓` | `0.0304` | `0.92×` |

Domain-merge relative Frobenius distance: duplicate (`D1` vs noisy `D1`) = `0.075` vs distinct (`D1` vs `D2`) = `0.712` (`9.5×` separation).

---

## Q3 (`#4`) — Streaming Median/MAD Prior & Conformal Abstention (Gradual Drift)

`300`-step continuous gradual drift stream (`0` privileged initial labels, delayed sparse audit `p = 0.20, Δ = 25`).

| Mode | AUROC | Coverage | `F1` (decided) | Mean All-Fact Err |
|---|---:|---:|---:|---:|
| `blind` | `0.500` | `1.000` | `0.383` | `0.720` |
| `fixed_prior_cold_hybrid` (R64) | **`0.977`** | `1.000` | **`0.851`** | `0.168` |
| `streaming_mad_cold_hybrid` | `0.869` | `1.000` | `0.681` | `0.188` |
| **`streaming_mad_with_abstention`** (`|s| < 0.20`) | `0.837` | `0.843` | `0.766` | **`0.147`** |

---

## Q4 (`#5`) — Real-Data Multi-Observation Retrieval on SciFact (`384D` MiniLM)

`300` real SciFact abstracts, `50` real dev queries (`all-MiniLM-L6-v2` cached locally).

| Condition | `R@1` | `R@10` | `MRR` |
|---|---:|---:|---:|
| Noisy `σ = 0.14`, `K = 1` | `0.460` | `0.760` | `0.584` |
| Noisy `σ = 0.14`, `K = 2` | `0.620` | `0.880` | `0.709` |
| Noisy `σ = 0.14`, `K = 4` | `0.660` | `0.900` | `0.739` |
| **Noisy `σ = 0.14`, `K = 8`** | **`0.740`** | **`0.900`** | **`0.802`** |
| Echo attack (`5` biased + `3` clean), `naive_avg` | `0.680` | — | `0.742` |
| **Echo attack (`5` biased + `3` clean), `corr_deweighted`** | **`0.800`** | — | **`0.841`** |

---

## Q5 (`#6`) — Integrated `100,000`-Step Streaming Benchmark

- **Throughput:** `43,273 steps/s` (single-threaded CPU NumPy)
- **Step latency:** `P50 = 16.1 µs`, `P95 = 27.2 µs`
- **Stability:** `mean_pred_err_sq = 0.0168`, `0 NaNs` across `100,000` steps
- **Permanent low-rank state:** `2,560 B` (f32: `1` base `16×16` + `3` rank-4 deltas)
- **Process `VmHWM`:** `1,558.5 MiB` (includes PyTorch/`sentence-transformers` runtime loaded during Q4 in the same process)

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round65.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
