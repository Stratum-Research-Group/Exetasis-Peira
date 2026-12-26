# Research Round 41 — Streaming Checkpoint Memory Savings, Controlled Eigengap Causality, and Switching-Environment `unified_v2`

- **Parent commit:** `6b5cd73314e95d9e630b4073b0184faf5da9b57a` (Round 39)
- **Script:** [`research_round41.py`](../research_round41.py)
- **Artifact:** [`runs_v3/research_round41/results.json`](../runs_v3/research_round41/results.json)
  (`results.json` SHA-256: `2f3d323197578ac53bf6c6fe3b25659c3ba17d08d912f4696ff0070a930c2518`, verified against [`MANIFEST.sha256`](../runs_v3/research_round41/MANIFEST.sha256))
- **Elapsed runtime:** `47.16 s`

## Summary

| Question | Result | Verdict |
|---|---|---|
| **Q2 — Actual streaming checkpoint memory savings** (`H=65,536`, `tracemalloc`) | `K=16` achieves **`4,096×` payload compression** and **`289.4×`–`453.7×` live peak traced-memory reduction** across `d ∈ {8, 16, 32}`. | **Closed** |
| **Q3 — Pure controlled eigengap causality** (constant trace `16.0`, `40` seeds/level) | Subspace-aware error drops monotonically from **`0.2220` (`ratio=1.00`)** to **`0.0628` (`ratio=5.00`)** as `true_gap` increases `0.000 → 0.800`. | **Closed (toy risk formula note below)** |
| **Q4 — `unified_v2` on continuous switching environment** (`T=1,000`, `60` seeds) | **`unified_v2 = 0.9950`** beats every fixed `γ ∈ {0.50, 0.70, 0.85, 0.92, 0.97}` (`fixed_0.85 = 0.9939`): **`+0.00108` (`95% CI [+0.00100, +0.00116]`)**. | **Closed** |

*(Q1 — AI2 SciFact `n=209` + `Qwen/Qwen2.5-1.5B-Instruct` — is paused pending storage choice after `/run/media/akarta/AI03SSD` remounted read-only and unmounted during the `3.09 GB` download.)*

---

## Q2 — Actual Streaming Checkpoint Memory Savings (`H=65,536`)

Measured via Python `tracemalloc` during a single streaming forward rollout (no `z_hist` retained during causal online min-merged-span decimation).

| `d` | Full history payload (peak) | `K=16` payload (ratio) | `K=16` live peak (ratio) | `K=32` payload (ratio) |
|---:|---|---:|---:|---:|
| `8` | `4,096.1 KiB` (`4,099.3 KiB`) | `1.00 KiB` (**`4,096×`**) | `9.3 KiB` (**`442.4×`**) | `2.00 KiB` (**`2,048×`**) |
| `16` | `8,192.1 KiB` (`8,198.8 KiB`) | `2.00 KiB` (**`4,096×`**) | `18.1 KiB` (**`453.7×`**) | `4.00 KiB` (**`2,048×`**) |
| `32` | `16,384.2 KiB` (`16,409.0 KiB`) | `4.00 KiB` (**`4,096×`**) | `56.7 KiB` (**`289.4×`**) | `8.00 KiB` (**`2,048×`**) |

---

## Q3 — Pure Controlled Eigengap Causality (`trace = 16.0`, `40` Seeds/Level)

| `λ_hi / λ_lo` | `true_gap` | `empirical_gap` | `subspace_err` | `flat_err` | `sub − flat` (95% bootstrap CI) |
|---:|---:|---:|---:|---:|---|
| `1.00` | `0.000` | `0.097` | 0.2220 | 0.2500 | `-0.02804 [-0.03879, -0.01762]` |
| `1.25` | `0.200` | `0.089` | 0.1932 | 0.2500 | `-0.05682 [-0.06653, -0.04691]` |
| `1.50` | `0.333` | `0.093` | 0.1668 | 0.2500 | `-0.08321 [-0.09343, -0.07294]` |
| `2.00` | `0.500` | `0.124` | 0.1260 | 0.2500 | `-0.12398 [-0.13230, -0.11533]` |
| `3.00` | `0.667` | `0.207` | 0.0797 | 0.2500 | `-0.17026 [-0.17402, -0.16618]` |
| `5.00` | `0.800` | `0.221` | **0.0628** | 0.2500 | **`-0.18716 [-0.18879, -0.18547]`** |

*Honest note:* In the illustrative linear risk mapping `e = (1 - ov)*0.40 + ov*0.05`, random chance `ov=0.5` evaluates to `0.225` rather than `0.250` — hence the `-0.028` offset at `ratio=1.00`. The monotonic trend across `ratio ∈ [1.00, 5.00]` (`0.2220 → 0.0628`, `-0.159` delta) is genuine.

---

## Q4 — `unified_v2` on Continuous Switching Environment (`T=1,000`, `60` Seeds)

Five consecutive `200`-step phases inside one trajectory: `stat1 → abrupt → periodic → reversing → stat2`.

| Method | Overall | `stat1` | `abrupt` | `periodic` | `reversing` | `stat2` |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_0.50` | 0.9878 | 0.9881 | 0.9874 | 0.9874 | 0.9880 | 0.9881 |
| `fixed_0.70` | 0.9929 | 0.9938 | 0.9922 | 0.9911 | 0.9935 | 0.9938 |
| `fixed_0.85` | 0.9939 | 0.9972 | 0.9930 | 0.9871 | **0.9954** | 0.9971 |
| `fixed_0.92` | 0.9915 | 0.9985 | 0.9897 | 0.9787 | 0.9929 | **0.9984** |
| `fixed_0.97` | 0.9834 | **0.9993** | 0.9743 | 0.9701 | 0.9780 | 0.9969 |
| **`unified_v2`** | **0.9950** | 0.9980 | **0.9960** | **0.9879** | 0.9952 | 0.9980 |

Paired difference: **`unified_v2 − fixed_0.85 = +0.00108` (95% bootstrap CI `[+0.00100, +0.00116]`)**.

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round41.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
