# Research Round 69 — Streaming-RLS Memory Limits, Density GLS Bandwidth Limits, Partial-Migration Score Calibration, and Adaptive Low-Rank Complexity

- **Parent commit:** `2c7662eeb487acd89a052acc88ca902432991714` (Round 68)
- **Script:** [`research_round69.py`](../research_round69.py)
- **Artifact:** [`runs_v3/research_round69/results.json`](../runs_v3/research_round69/results.json)
  (`results.json` SHA-256: `ba53ae5513a47975b87c5fe1070a8d758e55b31b627a7b991204607b893ebc29`, verified against [`MANIFEST.sha256`](../runs_v3/research_round69/MANIFEST.sha256))
- **Runtime / Device:** `13.25 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Genuine predictor memory limits (`50` randomized schedules) | Replacing batch `Xb, Yb` fit (`15,408 B` exact simultaneous peak) with **streaming RLS candidate fitting** cuts peak memory **`−38.3%` (`9,504 B`)**, achieves the **best error (`0.7509` vs `0.7837` batch vs `1.0691` no-serving)**, and wins **`50/50`** (`dErr = −0.3182`, 95% CI `[−0.3373, −0.3010]`). | **Pass** |
| **Q2** | Critical | Accurate agreement vs repeated misinformation (`bias × σ`) | `density_GLS` improves on `hard_0.82` at `bias=0, σ=0.08` (`0.109` vs `0.175`), but using `median(D²)` bandwidth collapses at `bias=0.65, σ≥0.25` (`5.495–8.810`) because the `12`-copy majority captures the median pairwise distance. | **Pass (exact failure mode found)** |
| **Q3** | High | Partial (`50/50`) migration retrieval degradation (`MiniLM ↔ BGE`) | Root cause confirmed: **`gold_nat = 0.764` vs `gold_mig = 0.636` (`−0.128` shift)**. Zero-leakage **per-shard z-score calibration** jumps `50/50` mixed retrieval from **`R@1 = 0.400 → 0.637` (`+19/80` hits, `R@10: 0.713 → 0.900`, `MRR: 0.519 → 0.730`)**, matching `(0.750 + 0.512)/2 = 0.631`! | **Pass (fully solved)** |
| **Q4** | High | Adaptive low-rank execution (`d = 256`, `2→4→8→16→2`) | Selects `adaptive = [2, 2, 4, 16, 2]`, cutting error **`2.40×`** vs `fixed_r2` (`0.0272` vs `0.0654`, `r16 = 0.0100`) at **`272,794 B`** (`1.92× ↓` vs dense `524,288 B`, `1.08× ↓` vs `fixed_r16`). | **Pass** |

---

## Q1 — Genuine Memory-Limit Enforcement (`50` Randomized Schedules)

Exact simultaneous `.nbytes` accounting across `F_m, P_m, E_m, lu_m, Fc, Pc, fx, fy, Xb, Yb, ec_l, eb_l`.

| Mode | `mean_pred_err` | Exact Peak Bytes | Bursts Discarded | Paired vs `no_serving` |
|---|---:|---:|---:|---|
| `static_single` | `1.2844 ± 0.0556` | `2,312 B` | `0.00/2` | — |
| `no_cand_serving` | `1.0691 ± 0.0947` | `15,408 B` | `2.00/2` | — |
| `cand_serving_batch` | `0.7837 ± 0.0651` | `15,408 B` | `2.00/2` | `−0.2854` (`50/50`) |
| **`cand_serving_streaming_rls`** | **`0.7509 ± 0.0436`** | **`9,504 B` (`−38.3%`)** | **`2.00/2`** | **`−0.3182` (`50/50`)** |

---

## Q2 — Accurate Agreement vs Repeated Misinformation (`bias × σ_echo`)

| `bias` | `σ_echo` | `naive_equal` | `hard_0.82` | `density_GLS` (`0.6·med(D²)`) |
|---:|---:|---:|---:|---:|
| `0.00` | `0.08` | `0.056` | `0.175` | `0.109` |
| `0.00` | `0.25` | `0.139` | `0.144` | `0.139` |
| `0.00` | `0.40` | `0.288` | `0.286` | `0.280` |
| `0.00` | `0.60` | `0.600` | `0.442` | `0.461` |
| `0.35` | `0.08` | `2.347` | `0.645` | `0.741` |
| `0.35` | `0.25 / 0.40 / 0.60` | `2.258 / 2.572 / 2.764` | `2.383 / 2.618 / 1.734` | `2.373 / 2.614 / 2.257` |
| `0.65` | `0.08` | `7.346` | **`0.742`** | `0.944` |
| `0.65` | `0.25` | `7.991` | **`0.709`** | `5.495` |
| `0.65` | `0.40 / 0.60` | `8.194 / 8.248` | `5.091 / 8.088` | `8.810 / 8.452` |

Because `median(D²)` lies *inside* the `12`-copy biased cluster when `n_echo > n_honest`, the kernel bandwidth shrinks with `σ_echo` and loses separation against dispersed noise (`σ ≥ 0.25`). A fixed or dispersion-anchored scale (rather than raw `median(D²)`) is needed for noisy majority-echo robustness.

---

## Q3 — Partial (`50/50`) Migration Retrieval Degradation (`MiniLM ↔ BGE-small`, Real SciFact)

**Measured score shift:**
- `native_gold_mean = 0.764` vs **`migrated_gold_mean = 0.636`** (`−0.128` systematic penalty)
- `native_shard_mean = 0.555` vs **`migrated_shard_mean = 0.453`** (`−0.102` shift)

| Configuration (`80` queries) | `R@1` (hits) | `R@10` | `MRR` |
|---|---:|---:|---:|
| `full_native_bge` (ceiling) | `0.750` (`60/80`) | `0.938` | `0.816` |
| `full_migrated_minilm` | `0.512` (`41/80`) | `0.825` | `0.622` |
| `uncalibrated_mixed_50_50` (R68) | `0.400` (`32/80`) | `0.713` | `0.519` |
| **`shard_zscore_mixed_50_50`** | **`0.637` (`51/80`)** | **`0.900`** | **`0.730`** |
| `coral_matched_mixed_50_50` | `0.625` (`50/80`) | `0.900` | `0.727` |
| `dual_shard_zscore_50_50` (native-query ref) | `0.725` (`58/80`) | `0.925` | `0.799` |

Per-shard z-score calibration completely eliminates the partial-migration dip (**`+0.237 R@1`, `+0.187 R@10`, `+0.211 MRR`**), turning a `−0.112` degradation below full migration into a **`+0.125` gain** above it.

---

## Q4 — Adaptive Low-Rank Execution Under Changing Domain Complexity (`d = 256`)

`true_ranks = [2, 4, 8, 16, 2]` → `adaptive = [2, 2, 4, 16, 2]` (`τ_err = 0.08`, `30`-step causal probe).

- `mean_err`: `fixed_r2 = 0.0654`, **`adaptive = 0.0272`**, `fixed_r16 = 0.0100`
- `mean_bytes`: **`272,794 B`** (`1.92× ↓` vs dense `524,288 B`, `1.08× ↓` vs `fixed_r16`)

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round69.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
