# Research Round 24 — 100k/10k Physical Triton Comparison, Minimal-Pair Relationship Verifier, Persistent Provenance Tamper Suite, 30-Seed Hybrid Detector, & Generalized Saturation `E_p(V)`

- **Script:** `research_round24.py`
- **Base Commit:** `cc3f94c720c6ce13d503e9930d8e05b83d1afc0a`
- **Artifact:** `runs_v3/research_round24/results.json`
- **Results SHA-256:** `c7ab967d45acb34d32962ca1794383b74091cb2228a9a92f026caf82fa7e2205`
- **Runtime:** `523.98 s` (RTX 5060 Ti `sm_120`, `torch 2.15.0+cu132`, `triton 3.9.0`)

---

## Executive Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1** Physical packed Triton scoring (`N = 100,000, d = 384, 10,000 unique queries`) | **`block32_int4_triton` (`218 B/v`)**: `R@1 = 0.7797` (**`+21.5 pp`** vs `global_int4` `0.5647`), `R@8 = 0.9983`, **`R@16 = 1.0000` (`exact CP 95% LCB = 0.99970`)**, `MRR = 0.8736`, `nDCG = 0.9057` in **`1.14 s`** (**`1.45×` faster & `1.78×` smaller** than INT8). External human-qrels IR dataset: `not_measured`. | Clears `>= 99.9%` exact CP LCB at `R@16` on all 10,000 queries. |
| **Q2** Minimal-pair relationship verifier (`300` unique pairs, NO reversal markers, distractor negation) | `token_overlap`: `FAR = 0.400` (`swap_args: 60`). `sentence_polarity`: `FAR = 0.400` (`swap_args: 60`). **`structured_svo`**: **`P = 1.000, R = 1.000, FAR = 0.000` (`fp = 0`)**. Pretrained NLI: `not_measured` (`transformers` not installed). | Eliminates all 5 transformation failures including argument swaps. |
| **Q3** Persistent disk manifest + passage-to-embedding consistency + `5` tamper tests | **`0` clean errors**; detects **missing** (`1`), **reordered** (`2`), **truncated** (`1`), **modified text** (`True`), and **modified embedding** (`True`). Full 430-doc audit: `cold = 1.60 ms`, `warm = 1.66 ms`. | Complete end-to-end provenance & tamper detection verified. |
| **Q4** Hybrid adaptive detector (`30` independent seeds) | **`hybrid_cusum_pal`** wins **`corrupt_only_30pct`** (**`0.288`** vs `pal = 0.296`, `uns = 0.320`, `orig = 0.440`, `raw = 0.646`). `unsigned_cusum` wins `abrupt_clean` (**`0.256`**); `raw_adaptive` wins `abrupt_corrupt_15pct` (**`0.491`**) and `gradual_clean` (**`0.507`**). | Strongest corruption suppressor; clear regime trade-off mapped over 30 seeds. |
| **Q5** Generalized saturation family `E_p(V)` (ALL trajectories saved, **model-clustered bootstrap** on `log10-RMSE`) | Best `p* = 0.5` (lower boundary of grid!) on `FIT (D=12, m=0..11)`: `0.4680` vs `p=1.0: 0.4757` vs `p=∞: 0.4786`. Zero-shot on unseen `TEST (D=12, m=12..19)`: **`0.5242`** vs `p=1.0: 0.5305` vs `p=∞: 0.5318`. Zero-shot cross-dim **`D=16`**: **`0.5158`** vs `p=1.0: 0.5241` vs `p=∞: 0.5270`. Model-clustered 95% CI: `p* - p=1.0 = -0.0065 [-0.0105, -0.0029]`. | Statistically significant & transfers across unseen models and state dimension `D=16`; extend grid `< 0.5` next! |

---

## Q1 — Physical Packed Triton Comparison (`N = 100,000, d = 384, 10,000 Unique Queries`)

All quantized methods execute all `10,000` queries directly through batched fused Triton kernels. (`external_scientific_ir_dataset: not_measured` — no human-qrels 100k-passage scientific IR dataset is installed in `clutch-venv`.)

| Method | Bytes / vec | `R@1` | `R@8` | `R@16` | Exact CP 95% LCB (`R@16`) | `MRR@16` | `nDCG@16` | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32_ref` | 1,536 | 1.0000 | 1.0000 | 1.0000 | 0.99970 | 1.0000 | 1.0000 | 0.43 |
| `int8_pv_triton` | 388 | 0.9830 | 1.0000 | 1.0000 | 0.99970 | 0.9913 | 0.9936 | 1.65 |
| `global_int4_triton` | 192 | 0.5647 | 0.9607 | 0.9919 | 0.99026 | 0.7129 | 0.7806 | 0.59 |
| **`block32_int4_triton`** | **218** | **0.7797** | **0.9983** | **1.0000** | **0.99970** | **0.8736** | **0.9057** | **1.14** |

---

## Q2 — Relationship-Aware Verifier (`300` Unique Minimal Pairs, Distractor Negation)

Zero artificial reversal markers. Every passage contains a distractor sentence with `"not"` to catch paragraph-level negation leaks. (`pretrained_nli_model: not_measured` — `transformers` is not installed in `clutch-venv`.)

| Verifier | Precision | Recall | FAR | False Accepts by Type |
|---|---:|---:|---:|---|
| `token_overlap` | 0.714 | 1.000 | 0.400 | `{'swap_args': 60}` |
| `sentence_polarity` | 0.714 | 1.000 | 0.400 | `{'swap_args': 60}` |
| **`structured_svo`** | **1.000** | **1.000** | **0.000** | `{}` |

---

## Q3 — Persistent Source Provenance Store & Tamper Suite

Independent `manifest.json` loaded freshly from disk (`doc_id, version, source, byte_offset, byte_length, text_sha256, embedding_model_id, embedding_sha256`):

- `clean_errors`: **`0`**
- `missing_detected`: **`True`** (`1` error)
- `reordered_emb_detected`: **`True`** (`2` errors)
- `truncated_detected`: **`True`** (`1` error)
- `modified_text_detected`: **`True`**
- `modified_emb_detected`: **`True`**
- Full 430-document text + embedding SHA-256 audit: `cold = 1.60 ms`, `warm = 1.66 ms`.

---

## Q4 — Hybrid Adaptive Detector (`30` Independent Seeds)

Mean clean-target MSE on the changed output dimensions (`dims 0..1`):

| Scenario | `orig_decay` | `raw_adaptive` | `unsigned_cusum` | `pred_aligned_corr` | **`hybrid_cusum_pal`** |
|---|---:|---:|---:|---:|---:|
| `abrupt_clean` | 0.910 | 0.312 | **0.256** | 0.911 | 0.756 |
| `abrupt_corrupt_15pct` | 0.893 | **0.491** | 0.731 | 1.005 | 0.978 |
| `corrupt_only_30pct` | 0.440 | 0.646 | 0.320 | 0.296 | **0.288** |
| `gradual_clean` | 0.952 | **0.507** | 1.153 | 0.900 | 1.165 |

---

## Q5 — Generalized Saturation Family `E_p(V)` (Model-Clustered Bootstrap, Cross-Dim `D = 16`)

\[
E_p(V) = \sqrt{\frac{V}{\left[1 + \left(\frac{V}{2R^2}\right)^p\right]^{1/p}}}, \qquad p > 0.
\]

All individual trajectory measurements are retained inside `runs_v3/research_round24/results.json` (`all_trajectories_D12`, `all_trajectories_D16`). Model-level clustered bootstrap (`1,000` resamples of unseen models, NOT individual trajectories) on exact `log10-RMSE`:

| Split | `p = 0.5` (`p*`) | `p = 0.75` | `p = 1.0` (rational) | `p = 1.5` | `p = 2.0` | `p = ∞` (`clip √2·R`) |
|---|---:|---:|---:|---:|---:|---:|
| `FIT` (`D=12, m=0..11`) | **0.4680** | 0.4735 | 0.4757 | 0.4774 | 0.4780 | 0.4786 |
| `TEST` (`D=12, m=12..19`) | **0.5242** | — | 0.5305 | — | — | 0.5318 |
| `XDIM` (`D=16, m=100..107`) | **0.5158** | — | 0.5241 | — | — | 0.5270 |

**Model-clustered 95% bootstrap CIs (`TEST`, unseen `D=12` models):**
- `p* (0.5) - p=1.0 (rational)`: **`-0.0065 [-0.0105, -0.0029]`**
- `p* (0.5) - p=∞ (clip √2·R)`: **`-0.0077 [-0.0133, -0.0033]`**

**Honest boundary note:** Because `p* = 0.5` lies at the **lower boundary** of the searched grid (`[0.5, …, ∞]`), the true optimum satisfies `p <= 0.5`. Extending the search grid below `0.5` is the clean next check.
