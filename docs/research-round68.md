# Research Round 68 — Temporary Candidate Participation, Content vs Provenance Reliability, Active Procrustes Document Migration, and Factored Low-Rank Execution

- **Parent commit:** `c10020543b94699add6f0b2ea440d990ff9e5ebf` (Round 67)
- **Script:** [`research_round68.py`](../research_round68.py)
- **Artifact:** [`runs_v3/research_round68/results.json`](../runs_v3/research_round68/results.json)
  (`results.json` SHA-256: `d330875061648736928c5e9dd9baa78cf1803daf1e895784c943d7f9bd9a328a`, verified against [`MANIFEST.sha256`](../runs_v3/research_round68/MANIFEST.sha256))
- **Runtime / Device:** `20.98 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Summary

| # | Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|---|
| **Q1** | Critical | Temporary predictor participation under exact `.nbytes` | Serving candidate `Fc` during evaluation beats `no_cand_serving` on **`20/20` fresh seeds** (**`dErr = −0.2588`, 95% CI `[−0.2866, −0.2379]`**, `0.7559` vs `1.0147`) at **identical `peak = 9,840 B`** (`2.00/2` bursts discarded). | **Pass** |
| **Q2** | Critical | Content vs provenance reliability (`σ_echo ∈ {0.08..0.60}`) | On `clean_provenance` at `σ = 0.40/0.60`, `r67_gated` collapses (`5.198 / 7.415`), while `coherent_u` holds **`0.912 / 0.819` (`9.1× ↓`)**. Honest tradeoff: on `misleading_swapped` at low noise, `coherent_u` rises to `3.569` (vs `r67 = 0.706`). | **Pass (tradeoff documented)** |
| **Q3** | High | Active Procrustes & actual doc-memory migration (`MiniLM ↔ BGE`) | At `n = 512`: `proc_active_q2d` hits **`R@1 = 0.525, MRR = 0.643`** (vs `proc_uniform = 0.487 / 0.614`). **Actual doc-memory migration** hits **`R@1 = 0.500, MRR = 0.622`** (`50/50` mixed: **`0.412 / 0.526`**). Reverse **Procrustes** `BGE → MiniLM` doubles affine ridge (`R@1: 0.263 → 0.537`, `R@10 = 0.812`). | **Pass** |
| **Q4** | High | Factored low-rank execution (`y = F_0 x + U_m(V_m^T x)`) | Zero materialized delta matrices, parity **`≤ 5.36e-7`**. Clear crossover between `d = 64` and `d = 256`: at **`d = 256`**, factored is **`3.66×` smaller (`1.05 MB → 287 KB`) AND `1.58×` faster (`P50: 15.8 → 8.8 µs`)**. | **Pass** |

---

## Q1 — Temporary Predictor Participation Under Exact Simultaneous `.nbytes`

Every simultaneously live array (`F_m, P_m, E_m, lu_m, Fc, Pc, Xb, Yb, ec_l, eb_l`) is charged via `.nbytes`. Freeing `fx, fy` immediately upon fitting `Fc, Pc` keeps peak simultaneous memory at **`9,840 B`**.

| Mode (`20` fresh seeds) | `mean_pred_err` | Peak Total Bytes | Bursts Discarded |
|---|---:|---:|---:|
| `static_single` | `1.1685 ± 0.0259` | `2,312 B` | `0.00/2` |
| `cusum_no_cand_serving` | `1.0147 ± 0.1688` | `9,840 B` | `2.00/2` |
| **`cusum_cand_serving`** | **`0.7559 ± 0.1137`** | **`9,840 B`** | **`2.00/2`** |

Paired delta (`cand_serving − no_serving`): **`−0.2588`**, 95% bootstrap CI **`[−0.2866, −0.2379]`**, **`20/20` wins**.

---

## Q2 — Determining Whether Content or Provenance Is Unreliable

`K = 16, d = 32, n_q = 100` (`12` biased echoes + `4` independent unbiased).

| Provenance Mode | `σ_echo` | `src_only` | `content_only` | `r67_gated` | `coherent_u` |
|---|---:|---:|---:|---:|---:|
| `clean_provenance` | `0.08` | `0.815` | `0.731` | `0.810` | `0.810` |
| `clean_provenance` | `0.25` | `0.964` | `0.760` | `0.895` | `0.953` |
| `clean_provenance` | `0.40` | `0.923` | `5.198` | `5.198` | **`0.912`** |
| `clean_provenance` | `0.60` | `0.819` | `7.415` | `7.415` | **`0.819`** |
| `missing_provenance` | `0.08 / 0.25` | `13.46 / 12.05` | `0.717 / 0.724` | `0.717 / 0.724` | `0.717 / 0.724` |
| `random_sybil` | `0.08 / 0.25` | `12.72 / 10.63` | `0.757 / 0.715` | `0.757 / 0.715` | `1.555 / 1.405` |
| `misleading_swapped` | `0.08 / 0.25` | `13.34 / 12.82` | `0.706 / 0.752` | `0.706 / 0.752` | `3.569 / 3.645` |

When echo noise increases (`σ ≥ 0.40`), `r67_gated`'s blind fallback to `content_only` fails completely (`5.198–7.415`), while coherence-checked source union (`coherent_u`) recovers `0.912 / 0.819`. At low echo noise under `misleading_swapped` provenance, `coherent_u`'s `0.25` coherence threshold occasionally trusts the fake honest-source cluster (`3.569`).

---

## Q3 — Active Procrustes & Actual Document-Memory Migration (`MiniLM` ↔ `BGE-small`)

| `n_align` | `proc_u` (Q→D) `R@1` / `MRR` | **`proc_act`** (Q→D) `R@1` / `MRR` | **`doc_mig`** (D→D) `R@1` / `MRR` | `mixed_50_50` `R@1` / `MRR` |
|---:|---:|---:|---:|---:|
| `64` | `0.100` / `0.218` | `0.087` / `0.235` | `0.175` / `0.265` | `0.350` / `0.387` |
| `128` | `0.225` / `0.375` | `0.188` / `0.338` | `0.175` / `0.321` | `0.350` / `0.398` |
| `256` | `0.388` / `0.526` | `0.338` / `0.489` | **`0.450` / `0.559`** | `0.375` / `0.458` |
| `384` | `0.425` / `0.554` | **`0.450` / `0.586`** | `0.400` / `0.556` | `0.388` / `0.492` |
| `512` | `0.487` / `0.614` | **`0.525` / `0.643`** | **`0.500` / `0.622`** | **`0.412` / `0.526`** |

- **Reverse `BGE-small → MiniLM` Procrustes (`n = 512`):** **`R@1 = 0.537`**, `R@10 = 0.812`, **`MRR = 0.638`**, `ccos = 0.469` (`2.04×` higher `R@1` than Round 67's `affine_ridge = 0.263`).

---

## Q4 — End-to-End Factored Low-Rank Execution (`r = 4`, `4` domains, f32)

| `d` | Dense Bytes | Factored Bytes | Compression | Dense `P50` | Factored `P50` | Speedup | Max Parity Diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` | `4,096 B` | `2,560 B` | `1.60× ↓` | `2.8 µs` | `5.6 µs` | `0.52×` | `2.98e-7` |
| `64` | `65,536 B` | `22,528 B` | `2.91× ↓` | `3.4 µs` | `6.0 µs` | `0.54×` | `4.77e-7` |
| **`256`** | **`1,048,576 B`** | **`286,720 B`** | **`3.66× ↓`** | `15.8 µs` | **`8.8 µs`** | **`1.58×`** | `5.36e-7` |

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round68.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
