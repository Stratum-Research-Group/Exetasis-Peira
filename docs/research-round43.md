# Research Round 43 — Internal Forgetting, Complete OS `VmHWM` Memory Scaling (`262k`), Duration vs Frequency, and End-to-End SciFact Pipeline

- **Parent commit:** `81f316d789118dcc452fa2d99a5b91866063356f` (Round 42)
- **Script:** [`research_round43.py`](../research_round43.py)
- **Artifact:** [`runs_v3/research_round43/results.json`](../runs_v3/research_round43/results.json)
  (`results.json` SHA-256: `3a6f070f6734f598ce0b003f15e3c3133334f8383488478b4d657c40844b5183`, verified against [`MANIFEST.sha256`](../runs_v3/research_round43/MANIFEST.sha256))
- **Elapsed runtime:** `648.19 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | Internal forgetting vs output masking (`30` seeds, real SciFact SVD-16) | **`auto_geo_int` drops internal obsolete `Q0` norm to `0.5477` vs Hedge `0.6461`** (`-0.09836 [-0.10608, -0.09059]`) while preserving static `Q1` at **`1.0224`** (`+0.02484`). Achieved via gated effective operator `M_eff`, not mutating individual expert matrices. | **Closed** |
| **Critical** | Complete OS process memory (`VmHWM`, hidden `burst_mask` removed, `64×` `H`-scaling) | `adaptive` stays **exact `O(1)`**: `tracemalloc = 20.4 KiB`, `VmHWM = 843.8–844.0 MiB` across **`H = 4,096 → 262,144`** (`z0_err = 1.86e-13`), vs `full_history` growing linearly to `876.2 MiB`. | **Closed** |
| **High** | Adaptation duration vs switching frequency (`60` seeds) | R42's reduction was **duration**, not event frequency (`false_events: 11.03 → 10.82`, `mean_dur: 4.20 → 3.31 → 2.83`). **`unified_v4_hysteresis` hits `ov=0.9956`**, beating `fixed_0.85` (`0.9882`) **and** recovering faster (`5.9` vs `7.5` steps). | **Closed** |
| **High** | End-to-end retrieval (`5,183` abstracts) → `top-3` → NLI (`n=209` SciFact dev) | `R@1=0.565`, `R@10=0.900`, `R@32=0.967`. E2E `top-1 doc + top-3 sents`: **`bin_acc=0.641`, `3way_acc_dec=0.827`**. Oracle `doc + top-3 sents`: **`bin_acc=0.732`, `3way_acc_dec=0.828`** (beats gold-sentence-only `0.703`). | **Closed** |

---

## Q1 — Internal Forgetting vs Output Masking (`30` Seeds, Erasure `y'P = 0`)

| Operator | Internal `Q0` ratio (`after / before`) | Internal `Q1` ratio (`after / before`) | Old `Q0` target MSE after erasure |
|---|---:|---:|---:|
| `orig_decay` | 0.7088 | 1.0121 | 0.9109 |
| `unsigned_cusum` | 0.6967 | 1.0213 | 0.8656 |
| `hybrid_cusum_pal` | 0.6953 | 1.0248 | 0.8647 |
| `raw_adaptive` | 0.6129 | 1.0907 | 0.9655 |
| `hedge_per_out` | 0.6461 | 0.9976 | 0.8966 |
| **`auto_geo_int`** | **`0.5477`** | **`1.0224`** | **`0.9214`** |

- `auto_geo_int − hedge_per_out` internal `Q0` ratio: **`-0.09836` (`95% CI [-0.10608, -0.09059]`)**
- `auto_geo_int − hedge_per_out` internal `Q1` ratio: **`+0.02484` (`95% CI [+0.02170, +0.02799]`)**
- *Mechanism note:* Individual expert weights `M_e` are unchanged by the router; internal subspace erasure happens inside the **effective composed operator `M_eff = P_0 M_{a0} + P_1 M_{a1}`**.

---

## Q2 — Complete Process Memory (`O(1)` `_is_burst`, Fresh Subprocesses, `d=16, K=16`)

| `H` | Mode | `tracemalloc` peak | OS `VmHWM` | `z0_err` | Time |
|---:|---|---:|---:|---:|---:|
| `4,096` | `full_history` | `519.0 KiB` | `844,444 KiB` | `0.00e+00` | `0.11 s` |
| `4,096` | `adaptive` | **`20.4 KiB`** | **`843,780 KiB`** | `8.94e-15` | `3.09 s` |
| `16,384` | `full_history` | `2,055.0 KiB` | `845,636 KiB` | `0.00e+00` | `0.44 s` |
| `16,384` | `adaptive` | **`20.4 KiB`** | **`843,956 KiB`** | `3.95e-14` | `12.61 s` |
| `65,536` | `full_history` | `8,199.0 KiB` | `851,304 KiB` | `0.00e+00` | `1.86 s` |
| `65,536` | `adaptive` | **`20.4 KiB`** | **`843,928 KiB`** | `3.29e-14` | `49.55 s` |
| `262,144` | `full_history` | `32,775.0 KiB` | `876,204 KiB` | `0.00e+00` | `6.96 s` |
| `262,144` | `adaptive` | **`20.4 KiB`** | **`843,756 KiB`** | **`1.86e-13`** | `189.01 s` |

*Caveat:* `ru_maxrss` (`2,111,224 KiB`) is inherited from the parent Python process that had already imported PyTorch/SentenceTransformers; `/proc/self/status` `VmHWM` tracks each child process independently.

---

## Q3 — Adaptation Duration vs Switching Frequency (`60` Seeds)

| Controller | Overall | `false_events` (rising edges) | `adapt_steps` (total) | `mean_dur` (steps/event) | Recovery steps (`≥0.98`) |
|---|---:|---:|---:|---:|---:|
| `fixed_0.85` | 0.9882 | `0.00` | `0.00` | `0.00` | `7.5` |
| `unified_v2` | 0.9835 | `11.03` | `45.52` | `4.20` | **`3.5`** |
| `unified_v3_persist` | 0.9903 | `10.82` | `35.38` | `3.31` | `5.1` |
| **`unified_v4_hysteresis`** | **`0.9956`** | `10.82` | **`30.38`** | **`2.83`** | `5.9` |

---

## Q4 — End-to-End Pipeline: Retrieval (`5,183` Real Abstracts) → `top-3` → NLI (`n=209` AI2 SciFact Dev)

- **Document retrieval:** `R@1 = 0.565`, `R@10 = 0.900`, `R@32 = 0.967`.

| Evidence Source | Binary Acc (all `209`) | 3-Way Coverage | 3-Way Acc (decided) |
|---|---:|---:|---:|
| E2E retrieved `top-1` doc + `top-3` sents | `0.641` | `0.388` | **`0.827`** |
| Oracle doc + `top-3` sents | **`0.732`** | **`0.445`** | **`0.828`** |
| Oracle doc + gold rationale sents | `0.703` | `0.383` | `0.825` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round43.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
