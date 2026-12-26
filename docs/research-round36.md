# Research Round 36 — Independent BEIR SciFact Retrieval, Real Embedding Stream Geometry, and Pretrained NLI Comparison

- **Parent commit:** `7266bae39bcfc6516f2cfad64e94c9ddc9e2168c` (Round 35)
- **Script:** [`research_round36.py`](../research_round36.py) (`script_sha256: df3462bd2b51c8133784475ab1079c557015bada630c588d10457d77832cc7cb`)
- **Artifact:** [`runs_v3/research_round36/results.json`](../runs_v3/research_round36/results.json)
  (`results.json` SHA-256: `e402fc477dd4bffe4b75c8c873825045df162af73073075626218d098bda1238`, verified against [`MANIFEST.sha256`](../runs_v3/research_round36/MANIFEST.sha256))
- **Elapsed runtime:** `116.47 s` (includes dataset and model downloads)

## Summary

| Question | Result | Verdict |
|---|---|---|
| **Q1 — BEIR SciFact retrieval** (`5,183` abstracts, `300` human-labelled queries, `all-MiniLM-L6-v2`, `d=384`) | `b32_int4_rr32_fp32` (`218 B/vec`, `7.05×` smaller than FP32) matches `fp32_exact` identically on all 6 metrics (`nDCG@10=0.6451`, `MRR@10=0.6047`, `Recall@10=0.7833`, `Recall@100=0.9250`, `top1_agree=1.0000`, `top10_overlap=1.0000`). | **Closed** |
| **Q2 — Real SciFact SVD-16 embedding stream** (`20` seeds, repeated shift + 15% corruption) | Both `hedge_per_out` (`0.2385`) and `auto_geo_int` (`0.2492`) strongly beat `raw_adaptive` (`0.3184`), but **`hedge_per_out` beats `auto_geo_int`** by `0.0107` overall (paired bootstrap 95% CI `[+0.0053, +0.0188]`). | **Negative result (generalization gap)** |
| **Q3 — `scientific_verifier.py` vs pretrained NLI** (`cross-encoder/nli-MiniLM2-L6-H768`, `n=8` diagnostic suite) | `scientific_verifier.py`: **8/8**; pretrained NLI: **3/8**. | **Passed on targeted diagnostic (`n=8` caveat)** |

---

## Q1 — Independent Human-Labelled BEIR SciFact Retrieval

- **Dataset:** BEIR/SciFact (`corpus_sha256: dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6`), `5,183` abstracts, `300` human-labelled test queries.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (`d=384`).

| Method | B/vec | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | FP32 Top-1 Agree | FP32 Top-10 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32_exact` | 1536 | 0.6451 | 0.6047 | 0.7833 | 0.9250 | 1.0000 | 1.0000 |
| `int8_pv_triton` | 388 | 0.6463 | 0.6064 | 0.7833 | 0.9250 | 0.9933 | 0.9940 |
| `global_int4_triton` | 192 | 0.6480 | 0.6070 | 0.7922 | 0.9250 | 0.9600 | 0.9060 |
| `b32_int4_stage1` | 218 | 0.6469 | 0.6037 | 0.7933 | 0.9250 | 0.9567 | 0.9450 |
| **`b32_int4_rr32_fp32`** | **218** | **0.6451** | **0.6047** | **0.7833** | **0.9250** | **1.0000** | **1.0000** |
| `b32_int4_rr100_fp32` | 218 | 0.6451 | 0.6047 | 0.7833 | 0.9250 | 1.0000 | 1.0000 |

**Takeaway:** On independently human-labelled scientific claims, block-32 INT4 stage-1 retrieval followed by FP32 reranking of just `32` candidates (`b32_int4_rr32_fp32`) recovers **exact** FP32 top-1 and top-10 rankings and exact BEIR quality metrics at `218 B/vec`. Note that stage-1 quantized models slightly exceed FP32 on `nDCG@10`/`Recall@10` purely from small ranking perturbations (`fp32_top10_overlap` `0.9060`–`0.9450`), which reranking eliminates.

---

## Q2 — Real SciFact Embedding Stream (`auto_geo_int` vs `hedge_per_out` vs `raw_adaptive`)

Evaluated across `20` seeds on a real SciFact MiniLM SVD-16 embedding stream with repeated shift and 15% corruption. Per-seed values are stored in `results.json` under `Q2_real_embedding_stream_geo.per_seed`.

| Method | Changed (`chg`) | Static (`sta`) | Overall |
|---|---:|---:|---:|
| `raw_adaptive` | 0.3702 | 0.2666 | 0.3184 |
| **`hedge_per_out`** | **0.3542** | **0.1228** | **0.2385** |
| `auto_geo_int` | 0.3656 | 0.1328 | 0.2492 |

Paired bootstrap differences (`auto_geo_int - hedge_per_out`, 10,000 resamples, seed `0`; negative favors `auto_geo_int`):
- `chg`: `+0.011459` (95% CI `[+0.003919, +0.021693]`)
- `sta`: `+0.009929` (95% CI `[+0.005031, +0.016759]`)
- `overall`: `+0.010694` (95% CI `[+0.005276, +0.018788]`)

**Honest finding:** On this real SciFact SVD-16 stream, `auto_geo_int` does **not** carry over its synthetic Round 32/35 advantage over `hedge_per_out`; `hedge_per_out` is significantly better on changed, static, and overall MSE. Both methods remain substantially better than `raw_adaptive` (`-25.1%` and `-21.7%` overall MSE).

---

## Q3 — `scientific_verifier.py` vs Pretrained Cross-Encoder NLI

Comparison against `cross-encoder/nli-MiniLM2-L6-H768` on `8` targeted structural/scientific cases:

| Gold | `scientific_verifier.py` | `nli-MiniLM2-L6-H768` | Claim |
|---|---|---|---|
| `supported` | `supported` (OK) | `supported` (OK) | `verlet solver is improved by cayley clutch.` |
| `not_supported` | `insufficient` (OK) | `supported` (XX) | `cayley clutch is improved by verlet solver.` |
| `supported` | `supported` (OK) | `contradicted` (XX) | `triton kernel increases throughput at 26.85 °C.` |
| `contradicted` | `contradicted` (OK) | `contradicted` (OK) | `triton kernel decreases throughput at 26.85 °C.` |
| `not_contradicted` | `different_context` (OK) | `contradicted` (XX) | `int4 index decreases speed in float64.` |
| `not_supported` | `insufficient` (OK) | `supported` (XX) | `duhamel bound causes error in float64.` |
| `supported` | `supported` (OK) | `contradicted` (XX) | `cusum filter inhibits drift within 1 s.` |
| `contradicted` | `contradicted` (OK) | `contradicted` (OK) | `cusum filter does not inhibit drift within 1 s.` |

**Total:** `scientific_verifier.py = 8/8`, `cross-encoder/nli-MiniLM2-L6-H768 = 3/8`.

**Scope caveat:** This is a small (`n=8`) targeted diagnostic suite specifically exercising passive-voice role reversal, unit conversion (`300 K` ↔ `26.85 °C`, `1000 ms` ↔ `1 s`), context scoping (`float32` vs `float64`), and correlation-to-causation jumps. It demonstrates where structured symbolic verification complements pretrained NLI, not general-domain NLI superiority.

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round36.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
