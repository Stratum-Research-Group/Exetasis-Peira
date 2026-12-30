# Round 231 Research Results (Review Baseline `652023b`)

- **Base commit:** `6b3dcddf352612315d44eead3ce4ddf4df0c92b5`
- **Review baseline:** `652023b` (Round 230 independently reviewed + 15 Round 231 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round231_worker.py` (`sha256=23750e37f3fc0c965eaf6d13891fb019a7b17d855fa64cad8080f528e55d1bf7`) — frozen before Phase A completion. **DO NOT edit** so all Round 231 manifests share one SHA-256.

## Phase A — Mandatory Oracle, Independent Vector Reference & Deterministic Seeds (`research_round231_phaseA.py`, `0.094s`)

- **Script:** `research_round231_phaseA.py` (`sha256=4c78336b45e710ed887c1603581dd04452c69924b038952ac66f6fa58dc7fd9a`)
- **Results:** `runs_v3/research_round231_phaseA/results.json` (`sha256=c55ebccc4acc64a220428af0d352aa1c9265554fdaf9bac82288be8de8d13afd`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.533s`)

| Item (`652023b`) | Fix in `round231_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Optional `expected_act`/`expected_dor` gap | `validate_response_oracle_v231` makes `expected_act`, `expected_dor`, `expected_comb`, `expected_revs` **strictly mandatory** | **`8 / 8 PASS`** (rejects `missing_exp_act`, `missing_exp_dor`, `swapped`, `overlap`, `float_ids`, `bool_revs`, `bad_auth_rev`, `bad_sha`). |
| `#2` Independent retrieval oracle | Reconstructs `Y_ref` purely from store `origin=0.0` + writer delta (NO `np.load`!) and separate fixed-quota reference | **`PASS`** (`pos_ok=true`; wrong-writer negative control caught as `expected_comb_order_mismatch`). |
| `#11` Salted `hash(name)` seeds | Replaced with deterministic SHA-256 prefix across 3 fresh Python subprocesses | **`PASS`** (`3 / 3` identical seed arrays). |

## Part 2 — Asymptotic Saturation Law (`#12`, `research_round231_part2_asymptotic.py`, `1.555s`)

- **Script:** `research_round231_part2_asymptotic.py` (`sha256=21b16a69886bced34a355e07e60b26c8bec3da6105b8dc17bc5a5e6efe770470`)
- **Results:** `runs_v3/research_round231_part2_asymptotic/results.json` (`sha256=c7d14625479dabb052f1b903c1e90fb42ac7b0d239513498a353eafc2d3ca8ed`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** `real_100k_fiqa_tcov_minilm.npz`, $N \in \{250, 500, 750, 1000, 1500, 2000, 5000, 10000, 25000, 50000, 90000\}$ with **independent fresh 256-query samples per replicate** (disjoint from the $N$ candidates). Models fit on $N \le 2{,}000$, extrapolated $45\times$ to held-out $N \in \{5{,}000..90{,}000\}$.

| Model | Formula | Train $R^2$ ($N\le 2\text{k}$) | Extrap RMSE ($5\text{k}\text{–}90\text{k}$) | Max Rel Err | Full-Range $R^2$ |
| --- | --- | ---: | ---: | ---: | ---: |
| `log_N` | $a + b\ln N$ | `0.998667` | `0.017945` | `4.312%` | `0.997451` |
| **`sqrt_log_N`** | **$a + b\sqrt{\ln N}$** | **`0.999647`** | **`0.003554`** | **`1.037%`** | **`0.999696`** |
| `bounded_power` | $L_\infty - c N^{-\alpha},\ L_\infty \le 1$ | `0.999717` | `0.012880` | `2.762%` | `0.998772` |

- **Finding:** `sqrt_log_N` (`-0.167396 + 0.249281 sqrt(ln N)` fit on $N\le 2{,}000$) predicts held-out $N=90{,}000$ as `0.674554` vs actual `0.677342` (error `-0.002788`), cutting extrapolation RMSE by **5.0×** vs `log_N` (which overshoots to `0.706549`) and **3.6×** vs `bounded_power` (which undershoots to `0.658632`). Consistent with Gaussian/hypersphere extreme-value scaling $\mu + \sigma\sqrt{2\ln N}$.

## Part 3 — Strictly Unseen-Domain Transfer (`#13` & `#11`, `research_round231_part3_strict_lodo.py`, `23.574s`)

- **Script:** `research_round231_part3_strict_lodo.py` (`sha256=7390d018b229ee927ec86504776d4c08205322671cd49fba6eb710f20ef5dc69`)
- **Results:** `runs_v3/research_round231_part3_strict_lodo/results.json` (`sha256=3795eb65a418f46aad35849d633a7358ef61f03793b08f28081b6eef873a7190`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** 6 BEIR domains (`fiqa`, `scifact`, `nfcorpus`, `arguana`, `trec-covid`, `scidocs`), 2,000 docs/domain with **deterministic SHA-256 seeds (`#11`)**. When holding out domain $D_h$, **all** pairs with `src == D_h OR dst == D_h` are excluded from training (20 train / 10 test per fold; 60 OOS predictions).

| CV Split | Features | OOS Predictions | Baseline MAE | Model MAE | MAE Reduction | OOS $R^2$ | Beats Baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Strict (both roles excluded) | `nn_src + nn_dst` | 60 | `0.075852` | `0.086972` | **`-14.66%`** | **`-0.26678`** | **No** |
| Strict (both roles excluded) | `nn_dst` only | 60 | `0.075852` | `0.085425` | `-12.62%` | `-0.24467` | No |
| Strict (both roles excluded) | `nn_src` only | 60 | `0.075852` | `0.074783` | `+1.41%` | `+0.06797` | Yes (marginal) |
| Source-only (R230 comparison) | `nn_src + nn_dst` | 30 | `0.074370` | `0.071861` | `+3.37%` | `+0.11297` | Yes |

- **Honest negative finding:** Round 230's apparent cross-corpus transfer gain (`+0.11856` OOS $R^2$) does **not** hold for `nn_src + nn_dst` once the held-out domain is excluded from both source and destination roles (`-0.26678`). Per-domain breakdown shows `arguana` (debate corpus, `nn_within=0.70110`) drives the largest error (`mae_base=0.043041` → `mae_pred=0.119353`); `nn_src_only` beats baseline on the other 5 domains (`fiqa`, `scifact`, `nfcorpus`, `trec-covid`, `scidocs`) but remains only marginally positive overall (`+0.06797`).

## Part 4 — Physical Compression–Fidelity–Retrieval Frontier (`#10`, `research_round231_part4_compression_frontier.py`, `12.501s`)

- **Script:** `research_round231_part4_compression_frontier.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round231_part4_compression_frontier/results.json` (`sha256=d2d112b9cc6fd42e4ca164550202a5f604b7e88754b5fd87a821baaba23c08b2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Full judged BEIR `scifact` corpus (`5,183` docs, `300` test queries with qrels, MiniLM `all-MiniLM-L6-v2`). Exact baseline: `raw_uncomp=7,961,344 B`, `raw_comp=7,381,120 B`, `nDCG@10=0.64508`, `Recall@10=0.78333`. Consolidated archive includes centroids `C` (`float32`), assignments `A` (`int32`), and provenance `P` (`int64`).

| `k` | Comp Bytes | Ratio vs Raw Comp | Centroid Cos | Medoid Cos | `nDCG@10` | `nDCG` Ret | `Recall@10` | `Recall` Ret |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | `59,048` | `125.00×` | `0.5737` | `0.4291` | `0.0159` | `2.5%` | `0.0357` | `4.5%` |
| 48 | `82,450` | `89.52×` | `0.5967` | `0.4524` | `0.0221` | `3.4%` | `0.0447` | `5.7%` |
| 64 | `105,652` | `69.86×` | `0.6126` | `0.4709` | `0.0256` | `4.0%` | `0.0461` | `5.9%` |
| 80 | `128,752` | `57.33×` | `0.6232` | `0.4810` | `0.0381` | `5.9%` | `0.0863` | `11.0%` |
| 96 | `151,733` | `48.65×` | `0.6347` | `0.4964` | `0.0435` | `6.8%` | `0.0847` | `10.8%` |
| 128 | `197,720` | `37.33×` | `0.6517` | `0.5153` | `0.0550` | `8.5%` | `0.1271` | `16.2%` |
| 256 | `380,839` | `19.38×` | `0.6924` | `0.5610` | `0.1078` | `16.7%` | `0.2488` | `31.8%` |

- **Key scientific finding:** High centroid/medoid cosine fidelity (`0.6232` / `0.4810` at `k=80`) does **not** translate to judged top-10 retrieval quality (`5.9%` `nDCG@10` retention, `11.0%` `Recall@10` retention). Collapsing clusters to a single shared centroid erases intra-cluster score discrimination, so deterministic tie-breaking selects arbitrary members inside the winning cluster. Direct centroid-only consolidation is viable for coarse cluster routing/summarization, **not** as a drop-in replacement for exact top-10 vector retrieval (requires residual coding / PQ / IVF+rerank).

## Part 5 — Quantization Pareto Frontier (`#10B`, `research_round231_part5_quantization_frontier.py`, `17.856s`)

- **Script:** `research_round231_part5_quantization_frontier.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round231_part5_quantization_frontier/results.json` (`sha256=d961cfb3615f37eb08752cd393757ad815169085f6111e1427878597424322c6`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Same full judged BEIR `scifact` corpus (`5,183` docs, `300` test queries, MiniLM). Every archive includes `int64` provenance `P` plus all scales/codebooks required for exact independent reconstruction.

| Method | Comp Bytes | `B/doc` | Ratio vs Raw Comp | `nDCG@10` | `nDCG` Ret | `Recall@10` | `Recall` Ret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32_exact` | `7,389,169` | `1425.7` | `1.00×` | `0.64508` | `100.0%` | `0.78333` | `100.0%` |
| `fp16` | `3,682,346` | `710.5` | `2.01×` | `0.64508` | `100.0%` | `0.78333` | `100.0%` |
| `sq8` | `1,866,001` | `360.0` | `3.96×` | `0.64510` | `100.0%` | `0.78333` | `100.0%` |
| **`sq4`** | **`832,260`** | **`160.6`** | **`8.88×`** | **`0.64729`** | **`100.3%`** | **`0.78767`** | **`100.5%`** |
| **`bq_1bit`** | **`257,156`** | **`49.6`** | **`28.73×`** | **`0.62285`** | **`96.5%`** | **`0.74500`** | **`95.1%`** |
| `pq_m16` | `271,403` | `52.4` | `27.23×` | `0.49273` | `76.4%` | `0.68172` | `87.0%` |
| `pq_m32` | `355,255` | `68.5` | `20.80×` | `0.58156` | `90.2%` | `0.73833` | `94.3%` |
| `pq_m48` | `438,115` | `84.5` | `16.87×` | `0.62837` | `97.4%` | `0.76067` | `97.1%` |
| **`pq_m64`** | **`521,037`** | **`100.5`** | **`14.18×`** | **`0.64221`** | **`99.5%`** | **`0.77711`** | **`99.2%`** |

- **Takeaway:** Per-document quantization dominates centroid-only consolidation on judged top-10 retrieval. **`bq_1bit`** achieves **`28.73×`** physical compression at **`96.5%`** `nDCG@10` retention (`49.6 B/doc`); **`sq4`** achieves **`8.88×`** at **`100.3%`** retention; **`pq_m64`** achieves **`14.18×`** at **`99.5%`** retention even before amortizing its fixed ~`197 KB` `fp16` codebook (which drops below `2 B/doc` at `100k+` docs).

## Part 6 — Graded-Relevance Quantization Replication (`#10C`, `research_round231_part6_nfcorpus_quant.py`, `13.651s`)

- **Script:** `research_round231_part6_nfcorpus_quant.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round231_part6_nfcorpus_quant/results.json` (`sha256=b149a36af2a4fc92b2f85f5717021d8822ac3163a28b81eb56c0fa19c617c41a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Full graded-relevance BEIR `nfcorpus` (`3,633` docs, `323` test queries, `12,334` qrels, MiniLM). Adds exact **top-10 ID overlap** vs `fp32_exact`.

| Method | Comp Bytes | `B/doc` | Ratio vs Raw Comp | `nDCG@10` | `nDCG` Ret | `Recall@10` | `Recall` Ret | Top-10 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32_exact` | `5,168,213` | `1422.6` | `1.00×` | `0.31727` | `100.0%` | `0.15499` | `100.0%` | `100.0%` |
| `fp16` | `2,575,750` | `709.0` | `2.01×` | `0.31727` | `100.0%` | `0.15499` | `100.0%` | `100.0%` |
| `sq8` | `1,303,476` | `358.8` | `3.96×` | `0.31645` | `99.7%` | `0.15479` | `99.9%` | `99.7%` |
| **`sq4`** | **`581,292`** | **`160.0`** | **`8.89×`** | **`0.31441`** | **`99.1%`** | **`0.15371`** | **`99.2%`** | **`92.9%`** |
| `bq_1bit` | `179,252` | `49.3` | `28.83×` | `0.29632` | `93.4%` | `0.13785` | `88.9%` | `65.4%` |
| `pq_m32` | `301,089` | `82.9` | `17.17×` | `0.30190` | `95.2%` | `0.14781` | `95.4%` | `65.4%` |
| **`pq_m48`** | **`359,831`** | **`99.0`** | **`14.36×`** | **`0.30894`** | **`97.4%`** | **`0.14521`** | **`93.7%`** | **`73.0%`** |
| `pq_m64` | `418,275` | `115.1` | `12.36×` | `0.30510` | `96.2%` | `0.14681` | `94.7%` | `79.6%` |

- **Cross-corpus takeaway (`scifact` + `nfcorpus`):** **`sq4`** is the strongest near-lossless operating point (`8.9×` physical compression, `99.1%–100.3%` `nDCG@10` retention, `92.9%` exact top-10 ID overlap on `nfcorpus`). **`bq_1bit`** (`28.8×`) retains `93.4%–96.5%` `nDCG@10` but drops to `65.4%` top-10 ID overlap on graded medical retrieval, making it suitable for candidate recall/filtering with rerank rather than final ranking.

## Open Gates
- Independent native Windows confirmation of `round231_worker.py`.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
