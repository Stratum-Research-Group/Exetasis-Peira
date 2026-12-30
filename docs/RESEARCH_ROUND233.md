# Round 233 Research Results (Review Baseline `c23b277`)

- **Base commit:** `6ce81ba2c8e50e839ba5f7cfea7a8ff43f2e9aff`
- **Review baseline:** `c23b277` (Round 231 independently reviewed + 15 Round 232 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round233_worker.py` (`sha256=e0d33cbb6bf18602a70bf71efca4c1b451604db695706604b3310ba56040689c`) — frozen before Phase A completion. **DO NOT edit** so all Round 233 manifests share one SHA-256.

## Phase A — Operation-Local `os.replace` Inside Writer Path (`#4` Closed, `research_round233_phaseA.py`, `13.794s`)

- **Script:** `research_round233_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round233_phaseA/results.json` (`sha256=6ada5f40f483abb35c2b426cd4f84dd9b2222d4c7e7f1b191a866f0390f25a9d`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.548s`)
- **Architecture fix:** Installs a module-local `_LocalOSProxy` **only** inside `round181_worker.os` backed by a `threading.local()` per-path handler map. Process-wide `os.replace` is **never** mutated at any point during execution, and zero frozen predecessor worker files were edited.

| Simultaneous Stores | Identity Samples | Mid-Exec Mismatches | Restored After | All Writes OK |
| ---: | ---: | ---: | --- | --- |
| `2` | `68,176,872` | **`0`** | `True` | `True` |
| `8` | `48,299,841` | **`0`** | `True` | `True` |
| `32` | `58,759,656` | **`0`** | `True` | `True` |

- **Additional controls inside actual `unified_staged_worker_v233` path:**
  - Transient `PermissionError` retry (2 injected errors): **`PASS`**
  - Conflicting idempotent retry (`idempotency_conflict`): **`PASS`**
  - Persistent `PermissionError` timeout (`ckpt_replace_permission_timeout`, `mutated=False`, predecessor SHA-256 unchanged): **`PASS`**

## Part 2 — Hierarchical Centroid Routing + Residual Retrieval (`#12`, `research_round233_part2_hierarchical_residual.py`, `11.888s`)

- **Script:** `research_round233_part2_hierarchical_residual.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round233_part2_hierarchical_residual/results.json` (`sha256=597868726a999342ecec3c903fa161ad91ce74a04c30a62329b07e1a3ecdd7c0`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Full judged BEIR `scifact` (`5,183` docs, `300` queries, `k=80` clusters), `x_i = c_{a(i)} + r_i`. All quantized archives serialized and reloaded exclusively from physical `.npz` bytes (`#10` discipline).

| Method | Archive Bytes | Ratio vs Raw Comp | `nDCG@10` | `nDCG` Ret | `Recall@10` | `Recall` Ret | Top-10 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `centroid_only_k80` | `71,568` | `103.25×` | `0.03225` | `5.0%` | `0.06483` | `8.3%` | `8.2%` |
| **`centroid_plus_bq_res`** | `328,692` | `22.48×` | `0.60684` | **`94.1%`** | `0.75089` | `95.9%` | `70.3%` |
| **`centroid_plus_sq4_res`** | `894,846` | `8.26×` | `0.64786` | **`100.4%`** | `0.78433` | `100.1%` | `93.7%` |
| `ivf_probe8_sq4_res` | `894,846` | `8.26×` | `0.60856` | `94.3%` | `0.73033` | `93.2%` | `85.3%` |
| `ivf_probe16_sq4_res` | `894,846` | `8.26×` | `0.62849` | **`97.4%`** | `0.75433` | `96.3%` | `90.0%` |
| `ivf_probe32_sq4_res` | `894,846` | `8.26×` | `0.64698` | **`100.3%`** | `0.77767` | `99.3%` | `92.9%` |

- **Takeaway:** Adding document-specific residuals **completely recovers** the ranking discrimination lost in centroid-only consolidation (`5.0% → 94.1%` with 1-bit binary residuals, `5.0% → 100.4%` with 4-bit SQ4 residuals). However, direct per-document quantization from Round 232 (`sq4`: `832,260 B`, `8.88×`, `100.2%`; `bq_1bit`: `257,156 B`, `28.73×`, `96.5%`) remains slightly smaller and higher-scoring at `n=5,183` because cluster centroids add ~`62–72 KB` overhead; hierarchical IVF probing earns its advantage via sublinear candidate scanning at larger scales.

## Part 3 — 9-Domain Strict Both-Role Cross-Domain Transfer (`#14`, `research_round233_part3_9domain_transfer.py`, `54.803s`)

- **Script:** `research_round233_part3_9domain_transfer.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round233_part3_9domain_transfer/results.json` (`sha256=a27b4e1a6fded542e7962371cfe5e273496cf627f65c7e8e31405537aa89824e`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Expands strict both-role exclusion (`src != hold AND dst != hold`) from 6 domains (`30` pairs) to **all 9 cached BEIR domains** (`fiqa`, `scifact`, `nfcorpus`, `arguana`, `trec-covid`, `scidocs`, `quora`, `webis-touche2020`, `climate-fever`; **`72` ordered pairs**, **`144` strict OOS predictions**), retaining `arguana` in the primary analysis, deterministic SHA-256 seeds (`#11`).

| Features (Strict Both-Role) | MAE Baseline | MAE Model | MAE Reduction | OOS $R^2$ | Domains Improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`nn_src_only`** | `0.060128` | **`0.051602`** | **`+14.18%`** | **`+0.25959`** | **`7/9`** |
| **`lid_src_only`** (Levina–Bickel $k=20$) | `0.060128` | **`0.051971`** | **`+13.57%`** | **`+0.22180`** | **`8/9`** |
| `nn_src_and_dst` | `0.060128` | `0.053050` | `+11.77%` | `+0.23055` | `7/9` |
| `nn_src_and_lid_src` | `0.060128` | `0.053451` | `+11.11%` | `+0.22702` | `6/9` |
| `nn_dst_only` | `0.060128` | `0.061588` | `-2.43%` | `-0.03034` | `1/9` |

- **Takeaway:** With 9 diverse domains (`lid` spanning `12.60` for `arguana` to `31.26` for `climate-fever`), **source geometry alone drives cross-domain interference predictability** — `nn_src_only` reduces strict OOS MAE by **`14.18%`** (`OOS R² = +0.25959`), and `lid_src_only` improves **`8/9`** held-out domains (`+13.57%` MAE reduction). `nn_dst_only` has no predictive power (`-2.43%`, `1/9`).

## Part 4 — GPU Quantized Scaling Frontier (`#15`, `research_round233_part4_gpu_quant_scaling.py`, `20.742s`)

- **Script:** `research_round233_part4_gpu_quant_scaling.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round233_part4_gpu_quant_scaling/results.json` (`sha256=bd888965d573d7c1218abc922aa4df65ccb3f9fa4c08392422e4696fd5afdb48`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Hardware:** `NVIDIA GeForce RTX 5060 Ti` (`real_100k_fiqa_tcov_minilm.npz`, deterministically perturbed tiles beyond 100k; 20 warmup + 100 timed single-query requests per scale).

| `N` | `FP32` VRAM / `p50` | `SQ4` VRAM / `p50` / Rec@10 | `BQ` VRAM | `BQ + Rerank100` `p50` / Rec@10 |
| ---: | --- | --- | ---: | --- |
| `57,638` | `88.5 MB` / `2.52 ms` | `11.2 MB` / `3.40 ms` / **`92.4%`** | `2.8 MB` | `5.62 ms` / **`99.0%`** |
| `100,000` | `153.6 MB` / `2.69 ms` | `19.4 MB` / `4.36 ms` / **`92.5%`** | `4.8 MB` | `6.25 ms` / **`98.9%`** |
| `250,000` | `384.0 MB` / `3.25 ms` | `48.5 MB` / `12.20 ms` / **`92.5%`** | `12.0 MB` | `13.86 ms` / **`98.9%`** |
| `500,000` | `768.0 MB` / `4.24 ms` | `97.0 MB` / `22.32 ms` / **`92.5%`** | `24.0 MB` | `23.14 ms` / **`98.9%`** |

- **Takeaway:** Recall stability is completely flat across an `8.7×` jump in corpus size (`SQ4`: `92.4–92.5%` exact top-10 recall; `BQ + rerank C=100`: `98.9–99.0%`). Storage shrinks **`7.92×`** (`SQ4`) to **`32.0×`** (`BQ` stage-1). Naive eager PyTorch bit-unpacking is slower than native `FP32` matmul (`22–23 ms` vs `4.24 ms` at `500k`), so a fused CUDA/Triton int4/popcount kernel is required to convert VRAM savings into latency gains.

## Open Gates
- Independent native Windows confirmation of `round232_worker.py` (all 5 Round 232 manifests) and `round233_worker.py` (all 4 Round 233 manifests).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
