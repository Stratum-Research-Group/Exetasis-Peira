# Research Round 66 — Real-World Cross-Model Embedding Migration (`all-MiniLM-L6-v2` `384D` ↔ `nli-MiniLM2-L6-H768` `768D`)

- **Parent commit:** `d2f8318e57b1be1e6fec715eb1331104b23ae706` (Round 65)
- **Script:** [`research_round66.py`](../research_round66.py)
- **Artifact:** [`runs_v3/research_round66/results.json`](../runs_v3/research_round66/results.json)
  (`results.json` SHA-256: `81f484df3c6e01516fb3c726e04dc9535486d007e1c7706bc7c9c358ff67c8e5`, verified against [`MANIFEST.sha256`](../runs_v3/research_round66/MANIFEST.sha256))
- **Runtime / Device:** `13.41 s` on RTX 5060 Ti (`cuda`, `HF_HUB_OFFLINE=1`)

## Setup
- **Source model:** `sentence-transformers/all-MiniLM-L6-v2` (`384D` bi-encoder retrieval embeddings)
- **Target model:** `cross-encoder/nli-MiniLM2-L6-H768` (`768D` mean-pooled `RobertaModel` backbone — distinct architecture, dimensionality, and training objective)
- **Dataset:** Real BEIR SciFact (`670` corpus abstracts, `80` real dev queries). Alignment documents are **strictly disjoint** from all evaluated gold documents.

## Native Baselines (No Migration)

| Model | `R@1` | `R@10` | `MRR` |
|---|---:|---:|---:|
| `all-MiniLM-L6-v2` (`384D` bi-encoder) | **`0.738`** | **`0.887`** | **`0.797`** |
| `nli-MiniLM2-L6-H768` (`768D` raw mean-pooled) | `0.013` | `0.037` | `0.022` |

## Cross-Model Migration Results (`384D → 768D`)

| `n_align` | `procrustes_pca64` `R@1` / `cos` | `ridge_linear` `R@1` / `cos` | `affine_ridge_u` `R@1` / `cos` (`σ_min`) | **`affine_ridge_act`** `R@1` / `cos` (`σ_min`) | `relu_res` `R@1` / `cos` |
|---:|---:|---:|---:|---:|---:|
| `64` | `0.000` / `0.027` | `0.000` / `0.724` | `0.000` / `0.782` (`0.379`) | `0.000` / **`0.793`** (**`0.485`**) | `0.013` / `0.774` |
| `128` | `0.013` / `0.032` | `0.000` / `0.737` | `0.000` / `0.774` (`0.208`) | `0.000` / **`0.776`** (**`0.299`**) | `0.000` / `0.746` |
| `256` | `0.013` / `0.045` | `0.000` / `0.729` | `0.000` / `0.780` (`0.073`) | `0.000` / `0.772` (**`0.095`**) | `0.000` / `0.770` |
| `384` | `0.013` / `0.036` | `0.000` / `0.738` | `0.000` / `0.762` (`0.000`) | `0.000` / **`0.778`** (`0.000`) | `0.000` / `0.727` |

**Reverse migration (`768D → 384D`, `n_align = 384`):** `R@1 = 0.000`, `R@10 = 0.013`, `MRR = 0.009`, `cos = 0.254`.

## Key Findings (Critical Real-World Lessons)

1. **Strict orthogonality fails on real cross-model embeddings.** `procrustes_pca64` yields `cos = 0.027–0.045`, while `affine_ridge` jumps **`~29×`** to **`cos = 0.782–0.793`**.
2. **Active coverage selection consistently improves conditioning** (`+28%` `σ_min` at `n=64`, `+44%` at `n=128`, `+30%` at `n=256`).
3. **Raw cosine similarity is a deceptive migration gate in anisotropic spaces.** `affine_ridge` reaches `cos = 0.793` on `384 → 768` while achieving **`R@1 = 0.000`**, because the mean-pooled cross-encoder target space is neither retrieval-trained (`native R@1 = 0.013`) nor isotropic.
4. **Design requirement for the autonomous migration controller:** Check both source conditioning (`σ_min`) **and** held-out **task retrieval health** (`R@1 / MRR`, or centered cosine) before approving migration — conditioning alone is necessary but not sufficient.

## Note on Scope
Only `all-MiniLM-L6-v2` (bi-encoder), `nli-MiniLM2-L6-H768` (cross-encoder), and `Qwen2.5-1.5B-Instruct` (causal LLM) were cached locally offline. A follow-up test between **two dedicated bi-encoder retrieval models** (e.g., `all-MiniLM-L6-v2` ↔ `BAAI/bge-base-en-v1.5` or `intfloat/e5-base-v2`, once downloaded) is the cleanest next step to measure positive post-migration `R@1 / nDCG@10` recovery.

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round66.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
