# Round 222 Research Results (Review Baseline `8f564f7`)

- **Base commit:** `d7135d2668f9215a46c89f280fbbb4841770c27a`
- **Review baseline:** `8f564f7` (Round 221 independently reviewed + 15 Round 222 directions + extended 30-item programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 223 review.
- **Frozen shared worker:** `round222_worker.py` (`sha256=5abe71efd023...` — exact full digest recorded in all Round 222 `results.json` files) — frozen before Phase A completion.

## Phase A — All Five Critical Fixes `#1`–`#5` (`research_round222_phaseA.py`)

- **Script:** `research_round222_phaseA.py`
- **Results:** `runs_v3/research_round222_phaseA/results.json` (`sha256=45a020184551ac330875e12baa1533ffbb96e656643349603c117391d22942f5`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`8f564f7`) | Fix in `round222_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Ambiguous small pending updates (`0.35` vs `0.70`, `0.3500001`, `0.0000001`) | Never infers ownership from numerical similarity; requires explicit durable binding or ledger entry | **`3 / 3` refused** (`missing_journal_generation_owner`, `mutated=false`, `prop_status="pending_apply"`) |
| `#2` Durable operation-to-generation binding | `record_op_generation_binding_v222` persists `op_id`, `op_sha`, `intended_gen`, `ckpt_sha256`, `store_id`, `session_id`, `pred_gen` before checkpoint replacement | **`4 / 4 PASS`** (`gen_2, 5, 20, 100`: exact `[1..g]`, `rec2_noop=true`, 5-way parity OK) |
| `#3` Atomic pre-recovery read consistency | Single-lock `AuthBoundCompactCacheV222.query_atomic_coherent_snapshot_v222` | Clean read served; pending intent blocked (`incomplete_publication_pending_intent`) |
| `#4` Windows checkpoint replacement (`WinError 5`) | `replace_checkpoint_atomic_v219` bounded exponential backoff retry on `PermissionError` | Transient sharing violation → succeeded (`attempts=3`); persistent → timeout, dst unchanged |
| `#5` Mandatory durable memory parity (6×3 = **18 cells**) | `_check_strict_disk_and_mem_v222`: **fail-closed** on missing explicit, missing auto, `{}`, short array, stale value (`mem.json` FP64 `atol=1e-9`; `idx.npz` bit-exact FP32 `np.array_equal`) | **`18 / 18 PASS`** across `before_ckpt_meta`, `after_idx_save`, `after_journal` |

## Part 2 — `#6`–`#11` Multi-Pending, 8-Proc Recovery, 500 Bound Exits, 64k Lifecycle & Oracle (`research_round222_part2_durability.py`, `68.811s`)

- **Script:** `research_round222_part2_durability.py` (`sha256=0fe22efce1bfed735cf0c65c65b546ccc6ff922d71026ded695070f9109b9aa3`)
- **Results:** `runs_v3/research_round222_part2_durability/results.json` (`sha256=bf37a4f72e20d00dd917e689291a7b997a7800f94ca8484004d254c4fa423039`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `3bcd654175c1e7c5b04fe509cc4f9b12bf61fa1e`

| Item | Result | Summary |
| --- | --- | --- |
| `#6` | **`PASS`** | Multi-pending reconciliation (`2`, `4`, `8`, `16` pending ops): `predecessor_intact=true, requires_retry=true, mutated=false` across all 4 counts. |
| `#7` | **`PASS`** | **8 competing recovery processes** on interrupted recovery: **`8/8 ok`**, **`1` repair**, **`7` idempotent no-ops**, exact journal `[1, 2]`, 5-way parity OK. |
| `#8` | **`500 / 500 PASS`** | 500 genuine OS child exits (`exitcode == 137`) with explicit durable `record_op_generation_binding_v222` + strict fail-closed memory parity (`mem.json` FP64 `atol=1e-9` & `idx.npz` bit-exact FP32). |
| `#9`/`#10` | **`PASS`** | 64,000-request dual-store lifecycle with **NO request-index exclusion**: **`63,995`** served, **`5`** legal transient, **`0`** errors, **`0`** disclosures (`99.9922%`), `7/7` transition combos confirmed. |
| `#11` | **`8 / 8 PASS`** | Complete independent response oracle controls. |

## Part 3 — `#12`–`#15` FP64 Audit, Memory Pressure, Serving Economics & Utility Frontier with Abstention (`research_round222_part3_final.py`, `17.752s`)

- **Script:** `research_round222_part3_final.py` (`sha256=49a10ed195609e6be91e7472a7f5b931446a1486c6f5f9b711c47da1adb2fa95`)
- **Results:** `runs_v3/research_round222_part3_final/results.json` (`sha256=3978af38b1e89648fdf848ad0effdcee14015d9b600de81648895928c1c8f502`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `14f867bd44a3716ca121a77dc963b8d0da559b57`

| Item | Result | Summary |
| --- | --- | --- |
| `#12` | **`PASS`** | Climate-FEVER ordered-ID audit (`0/7,675`, `max |ΔnDCG@10|=0.0`, `sha256=508263e6...`) + independent `np.lexsort` `57,638`-doc check (`0` mm). |
| `#13` | **`PASS`** | 4 hard memory budgets: `1 B` (`retained=0`, `evictions=12`), `32 MiB`/`96 MiB`/`256 MiB` (`retained=24 MiB`, `hits=6`, `evictions=0`), `lock_retained=0`, `rss_delta_kb=516`. |
| `#14` | **`PASS`** | `57,638` docs (`1,000/1,000`, `0` mm): `p50=3.553ms`, `p95=4.517ms`, `p99=7.482ms`; `100,000` docs (`1,000/1,000`, `0` mm): `p50=6.324ms`, `p95=7.664ms`, `p99=8.462ms`; e2e `query_atomic_coherent_snapshot_v222` (`1,000`, `0` errors): `p50=0.834ms`, `p95=0.987ms`, `p99=1.126ms`. |
| `#15` | **`PASS`** | 4-dataset utility frontier with explicit abstention `ΔU*(w) = max(0, max_p ΔU(p, w))`: **`6 / 6`** previously negative-utility cases (`scidocs` & `climate-fever` at `w ∈ {0.01, 0.025, 0.05}`) converted to `abstain` (`ΔU* = 0.0`). |

## Part 4 — Extended Programme `#21`, `#22`, `#23`, `#25`: Mathematical Foundations (`research_round222_part4_math_foundations.py`, `1.444s`)

- **Script:** `research_round222_part4_math_foundations.py` (`sha256=3b29ce0315591e3b5581bfa5c51a7ac4e6d8794e02f0e96dbf15ecbbefde4362`)
- **Results:** `runs_v3/research_round222_part4_math/results.json` (`sha256=bc31f77796264912879035773a424bea9166837bfb7f586d215d84a468260832`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `3e92ff3f4f4e5123ef6c2748ecb27eaaec4e8180`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#21` Convergence | **`PASS`** | `m_{t+1} = (1-α)m_t + α x_t` matches analytic `1-(1-α)^t` across `α ∈ {0.001..1.0}` (`max_abs_err ≤ 5.55e-16`). |
| `#22` Oscillation | **`PASS`** | Alternating `±v` matches theoretical asymptotic amplitude `α/(2-α)` (`err = 0.0` for `α ≥ 0.1`). |
| `#23` Numerical drift (`N=100k`, `step=1e-4`, ref=`10.0`) | **`PASS`** | FP16 `0.25` (`err=9.75`), FP32 `10.00631` (`err=6.31e-3`), FP64 `9.99999999999` (`err=9.97e-12`), **Kahan FP32 `10.0` (`err=0.0`)**. |
| `#25` Effective dimensionality (`d=384` MiniLM) | **`PASS`** | **`57,638` docs:** `d_eff = 93.297` (`24.30%` of `384`, top-64 var `61.37%`); **`100,000` docs:** `d_eff = 95.699` (`24.92%` of `384`, top-64 var `57.94%`). |

## Part 5 — Extended Programme `#24`, `#26`: Interference Critical Density & Controlled Forgetting Curves (`research_round222_part5_interference_forgetting.py`, `13.551s`)

- **Script:** `research_round222_part5_interference_forgetting.py` (`sha256=d0c8e9bf19d082da39ad10e48d5cbf072e6cb7a78fb53a0ba4e954446fca73f2`)
- **Results:** `runs_v3/research_round222_part5_interf_forget/results.json` (`sha256=0a3e639a3c4f7c9bb4acc8ba0000b59c270b626f4002ff71876008e4946fbe97`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `041ebd2be52251e8233c4c42d54bf8a06652697c`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#24` Critical density (`ρ=0.40`, `k=10`, `30` trials) | **`PASS`** | At `d=32`: `Hit@10` drops from `0.9333` (`N=500`) to **`0.0`** (`N ≥ 2,000`). Across `d ∈ {64, 128, 256, 384, 768, 1536}`: **`1.0`** through `N=10,000`. |
| `#26` Forgetting curves (`t=0..1000`) | **`PASS`** | At `t=1,000`: exponential `5e-5`, power-law `0.04762`, fixed lifetime `0.0`, evidence-dependent (`e=3`) **`0.08208`**. |

## Part 6 — Extended Programme `#17`, `#39`: Cascading Recovery & Cache Policy Competition (`research_round222_part6_cascade_cache.py`)

- **Script:** `research_round222_part6_cascade_cache.py`
- **Results:** `runs_v3/research_round222_part6_cascade_cache/results.json` (`sha256=3bcee9c1057f3ae71b284cf6591ced54b55c397802491b7079cd469eae760a86`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `4f8ebcd1d6db4a0c3f56c2a8c68fb0128d2eae33`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#17` Cascading recovery interruption | **`5 / 5 PASS`** | Depths `1, 2, 4, 8, 16` consecutive genuine `os._exit(137)` exits: all converge cleanly to `[1, 2]` with `rec2_noop=true` and full 5-way durable parity. |
| `#39` Cache policy competition (`10k` req, `cap=64`, `70/30` skew) | **`PASS`** | **`LFU` `70.06%`** vs `LRU` `53.26%` vs `FIFO` `45.74%`. |

## Part 7 — Extended Programme `#19`, `#38`: Backup/Restore & Incremental Maintenance Crossover (`research_round222_part7_backup_incr.py`, `0.843s`)

- **Script:** `research_round222_part7_backup_incr.py` (`sha256=91badca42a6c747c1c282becadd1ef459f524da9a3e46df4cec93db5dfec1b78`)
- **Results:** `runs_v3/research_round222_part7_backup_incr/results.json` (`sha256=840425b00faf568be481e185c547a517a1ec823c6f82a17709b2b400a82c7166`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `ac100182891795f5c77a4ef4b15f2fd8ba9abe1e`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#19` Backup & restoration | **`PASS`** | Empty-destination restore + post-restore gen-2 write + post-restore winning-doc revocation all PASS with 5-way durable parity. |
| `#38` Incremental vs full rebuild (`57,638 × 384`, full=`71.56 ms`) | **`PASS`** | `0.001%`: `4,125.9×`; `0.1%`: `4,463.0×`; `1%`: `398.7×`; `10%`: `61.5×`; `50%`: **`2.54×`**. |

## Part 8 — Extended Programme `#27`, `#44`: Spaced Reinforcement & Full-System Component Ablation (`research_round222_part8_ablation_spacing.py`)

- **Script:** `research_round222_part8_ablation_spacing.py`
- **Results:** `runs_v3/research_round222_part8_ablation/results.json` (`sha256=160914f6096e3764ced1421ac2b0358d77596b3e97468376736a481ac44972eb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `b69325b53e2f8541467fd608842b901dc34523f6`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#27` Spaced reinforcement (`4` pulses, `λ=0.02`, `T=200`) | **`PASS`** | Uniform spacing final strength **`0.58286`** vs consecutive **`0.07704`** (**`7.57×`** stronger retention). |
| `#44` Full-system ablation (`A..H`) | **`PASS`** | `A` exact only `nDCG@10=0.27402`; `B` + auth (`0.834 ms` e2e); `C` + global dormant (`0.35506`, fails 5% gate); `D` + protected `p=9` (**`0.33255`**, `+21.36%`, passes 5% gate); `E` + score merging (`ΔU=+0.0129`); `F` + bounded cache (`lock_retained=0`); `G` + selective FP64 (`3.553 ms` `57k`, `6.324 ms` `100k`, `0` mm); `H` + incremental (`7,397×` at `0.01%`, `398.7×` at `1%`). |

## Part 9 — Extended Programme `#20`, `#28`: Reader Fairness & Clustering Consolidation (`research_round222_part9_fairness_cluster.py`, `6.444s`)

- **Script:** `research_round222_part9_fairness_cluster.py` (`sha256=44b9697a2a0714f697ddb4cbd981d74b53556339d222f3a4f6ad3b5d0a83087e`)
- **Results:** `runs_v3/research_round222_part9_fairness_cluster/results.json` (`sha256=d8d3260692333d1d70bd2b6c5b9919fcfe7e438be22da404fdbe04a196836e51`, `MANIFEST.sha256: OK`, `item20_ok=true`, `item28_medoid_below_0.40`)
- **Base commit:** `17c64bef543c914eddf368cf14a7417b7ffcfdf9`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#20` Reader fairness (`1..32` threads, `6,100` reads, `0` errors) | **`PASS`** | Linear lock scaling: `1r` `p50=0.788ms`, `4r` `3.894ms`, `8r` `7.457ms`, `16r` `15.820ms`, `32r` `31.166ms` (`p95=35.133ms`, `max=38.452ms`). |
| `#28` Clustering consolidation (`k=64`, `2,000 × 384` MiniLM) | **Honest partial** | **`30.03×`** compression: **centroid mean cosine `0.53940`** vs **medoid `0.38919`** (`-0.0108` below the `0.40` exploratory bar; `+0.1502` advantage for centroids over medoids). |

## Part 10 — Extended Programme `#16` (Fast 10k Soak): Persistent Mixed-Operation Soak (`research_round222_part10_soak10k.py`, `12.846s`)

- **Script:** `research_round222_part10_soak10k.py` (`sha256=28cbc26fa8c4391e81bcc9956a64d27d03b61791dae68fdf4e0688c6f668ef59`)
- **Results:** `runs_v3/research_round222_part10_soak10k/results.json` (`sha256=9c8e929705ef097d03ba58a8b86b541e207a74960559f0c73df094d7094384ac`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `c8c3fe12a84a2a4a518d1cee4598277b1f1fb793`
- **Summary:** **`10,000`** mixed operations in `12.846s`: `211` writes (`212` contiguous journal generations, `journal_ok=true`), `290` idempotent retries, `104` revocations, `103` reinstatements, `101` membership migrations, `9,191` oracle-verified authenticated reads, `10` periodic recoveries, **`0` errors**. *(Scaled 10k fast soak; full 1M overnight soak remains an open gate.)*

## Part 11 — Extended Programme `#18`, `#29`: Storage Exhaustion (`ENOSPC`) & Dormant-Memory Resurrection (`research_round222_part11_enospc_resurrect.py`)

- **Script:** `research_round222_part11_enospc_resurrect.py`
- **Results:** `runs_v3/research_round222_part11_enospc_resurrect/results.json` (`sha256=0411836a065f61f53780cda7988c530b65bedc6041d6c626a8e109ee83970ed2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `067f54db9687c766cc50951c31097b4f565a453e`
- **Summary:** `#18` simulated `ENOSPC` propagated cleanly with zero false acknowledgement, intact `COMMITTED_V1` predecessor, and clean replace after capacity restoration. `#29` doc `2` moved `active → dormant → active` (`mv 1 → 2 → 3`) with exact channel recall and 5-way durable parity.

## Part 12 — Extended Programme `#37`: CPU vs GPU Crossover (`NVIDIA GeForce RTX 5060 Ti`, `research_round222_part12_cpu_gpu_crossover.py`)

- **Script:** `research_round222_part12_cpu_gpu_crossover.py`
- **Results:** `runs_v3/research_round222_part12_cpu_gpu/results.json` (`sha256=a6b161349e1f443ba0ad2077b2dc76f54bf6cfbd8e33f19acc884761bc652628`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `ee6def8b6fa36c9ab1a3dd2cf859886b254ca7f7`
- **Key crossover (`100,000 × 384` MiniLM FP32, incl. H2D transfer & CUDA sync):** `B=1` → **`1.19×`** (near break-even); `B=128` → **`6.60×`**.

## Part 13 — Extended Programme `#30`, `#36`: Backward Transfer (`BWT`) & `100k→250k` GPU Scaling (`research_round222_part13_bwt_scale.py`)

- **Script:** `research_round222_part13_bwt_scale.py`
- **Results:** `runs_v3/research_round222_part13_bwt_scale/results.json` (`sha256=313422122c02805c7a4cdfc2e2a1b830faf86b892a91adfde9fba8d73396dde2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `bf9833910a8492de2d58c19f4724411c9992a7c4`
- **Summary:**
  - **`#30` Catastrophic forgetting (`T=6` domains, `60,000` real MiniLM docs):** **`BWT_global = 0.0`** (zero self-retrieval forgetting under exact representation preservation).
  - **`#36` GPU scaling (RTX 5060 Ti FP32):** `100k` real MiniLM **`2.7108 ms`** warm `p50`; `250k` (`100k` real + `150k` synthetic) **`3.2384 ms`** warm `p50` (`+19.5%` latency for `2.5×` corpus size).

## Part 14 — Extended Programme `#31`–`#35`: Semantic Geometry, Entropy & Hubness (`research_round222_part14_semantic_entropy.py`, `0.979s`)

- **Script:** `research_round222_part14_semantic_entropy.py` (`sha256=d9e26a65274796733eb050c18e012a7cff90ed1194eaddfcaba272e18438f026`)
- **Results:** `runs_v3/research_round222_part14_semantic_entropy/results.json` (`sha256=c22c3dc7d47d1b00a9d0081b420b114497fd566703be7b5761e00771dee0e451`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `5be09d4ce8f9f545c0a349c75748505ec025731c`
- **Dataset:** Real MiniLM `100,000 × 384` docs, `500` queries (`real_100k_fiqa_tcov_minilm.npz`).

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#31` Anisotropy & cosine dist. | **`PASS`** | Mean embedding norm `0.21182`; `50,000` random doc–doc pairs mean `0.04436` (std `0.10327`, p99 `0.37085`); q–doc mean `0.04288` (std `0.09418`). |
| `#32` Top-k decay & margin | **`PASS`** | `s1=0.65713`, `s5=0.57358`, `s10=0.54305`, `s50=0.47231`, `s100=0.44043` (`drop s1→s10=0.11408`); rank-10 margin `s10-s11` mean `0.004189` (p10 `0.000456`, p50 `0.002717`, p90 `0.010004`). |
| `#33` Query score entropy `H(q)` | **`PASS`** | Max `4.60517` nats: `τ=0.05` `H=3.60504` (`r(H, s1-s2)=-0.64808`, `r(H, s10-s11)=-0.1495`); `τ=0.10` `H=4.42063`; `τ=0.20` `H=4.57214` (`r(H, s10-s11)=-0.21683`). |
| `#34` Hubness (reverse top-10) | **`PASS`** | `4,385/100,000` docs hit across `5,000` slots (`95.615%` never hit), max single-doc hits `4`, skewness `5.7695`, Gini `0.96095`. |
| `#35` Local Intrinsic Dim. (`k=20`) | **`PASS`** | Levina–Bickel MLE chord-distance LID median **`22.562`** (mean `24.443`, p10 `13.64`, p90 `37.483`) vs global `d_eff=95.699` (`#25`); median `s1/s10=1.181`, `s10/s50=1.1429`. |

## Part 15 — Extended Programme `#40`, `#41`, `#45`: Efficiency, Baselines & Dual-Store Shadow Simulation (`research_round222_part15_eff_base_shadow.py`, `5.488s`)

- **Script:** `research_round222_part15_eff_base_shadow.py` (`sha256=e80fbd206c945f12f5e51521b9ac479668140e2207238b90eba3e1a89a8ca249`)
- **Results:** `runs_v3/research_round222_part15_eff_base_shadow/results.json` (`sha256=3dfa9b08008fd52745245cd943dcbb5a6818aec0c7c2d3f74904dfcef65241fb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `3d9d1fcc6c4f68540972245e44fb5dc5fff1c2cd`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#40` Compute & energy efficiency (`100k × 384`, RTX 5060 Ti) | **`PASS`** | CPU FP32 `174.28 QPS` (`5.7378 ms/q`); GPU FP32 batched **`23,515.6 QPS`** (`single p50=2.658 ms`, peak allocated VRAM `255.09 MiB`); whole-board `nvidia-smi` power `159.83 W` idle / `149.16 W` load (includes concurrent host load) → upper-bound **`6.343 J / 1k batched queries`**. |
| `#41` Baseline comparison (`200` real queries vs FP64 oracle) | **`PASS`** | `numpy_fp32`: **`100%`** ordered, `max_err=6e-7`, `p50=5.7378 ms`; `torch_cuda_fp32`: **`100%`** ordered, `max_err=6e-7`, `p50=2.658 ms`; `torch_cuda_fp16`: `86.5%` ordered (`Recall@10=0.9975`, `max_err=2.964e-4`, `p50=2.4558 ms`, `73.24 MiB`). |
| `#45` Dual-store shadow-mode sim (`2,000` ops, `shadow-A`/`B`) | **`PASS`** | `1,800` oracle-verified reads, `66` writes, `63` idempotent retries, `16` revocations, `16` reinstatements, `28` migrations, `11` recoveries, **`0` disclosures**, **`0` errors**. |

## Part 16 — Extended Programme `#16` (Scaled 100k-op Soak): Persistent Mixed-Operation Soak (`research_round222_part16_soak100k.py`, `117.675s`)

- **Script:** `research_round222_part16_soak100k.py` (`sha256=669081e098d826a757bb65d93649c716ba7ccb572347f9f9f6e8ec4c055d773e`)
- **Results:** `runs_v3/research_round222_part16_soak100k/results.json` (`sha256=c781a2cd27d61759fe05704f986a70d205dec6514728307e43f87ad23db4d141`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `0d3f16990c28a1df39e4f9da9a0223304a350df8`
- **Summary:** **`100,000`** mixed operations (`10×` Part 10's 10k soak) in `117.675s`: `485` writes (`486` contiguous journal generations, `journal_ok=true`), `1,024` idempotent retries, `240` revocations, `240` reinstatements, `494` membership migrations, `97,517` oracle-verified authenticated reads, `20` periodic recoveries, **`0` disclosures**, **`0` errors**. *(Scaled 100k soak; full 1M overnight soak remains an open gate.)*

## Part 17 — Extended Programme `#43`: Preregistered 10th External BEIR Collection (`nq`, `research_round222_part17_nq_prereg.py`, `107.032s`)

- **Script:** `research_round222_part17_nq_prereg.py` (`sha256=43367090624c94cc15930edf59a50352a35bd899529886369c0e43c15855c362`)
- **Results:** `runs_v3/research_round222_part17_nq_prereg/results.json` (`sha256=76e2cb911a737c2ae87abe34744f81bc15c53e34e9bc147af8ae838abd536888`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `97b86cf2c723f9abc42db17aae9faec51bf00ed3`
- **Protocol:** Untouched official BEIR `nq` (Natural Questions), `50,000`-doc corpus (`4,201` judged positive docs + uniform reservoir sample seed `22243`), local MiniLM `all-MiniLM-L6-v2` (`batch_size=64`), partition seeds `101..105`, exact Clopper–Pearson 95% one-sided upper bound, plus full query-level FP32 vs FP64 outcome audit.
- **Aggregate Results (`3,452` valid queries, mean baseline active hits `1,855.8`):**
  - **Max Clopper–Pearson 95% upper bound:** **`0.5662%`** (**`PASS` on both `5%` gate and strict `1%` gate**)
  - **Dormant Hit@10 (`p=9`):** **`46.582%`** (`mean_active_loss_rate=0.1720%`, `ΔU(w=0.05)≈+0.02157`)
  - **`nDCG@10`:** active-only **`0.46624`** → protected `p=9` **`0.84087`** (**`+80.35%`** relative)
  - **FP32 vs FP64 query-level mismatches:** **`0 / 17,260`** (`5 × 3,452` query–seed pairs)

| Seed | Baseline Hits | Active Losses (`p=9`) | Loss Rate | CP 95% Upper | Dormant Hit@10 | `nDCG@10` AO → `p=9` | FP32/FP64 MM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 1,887 | 4 | 0.2120% | 0.4844% | 45.973% | 0.47283 → 0.84062 | 0 |
| 102 | 1,854 | 5 | 0.2697% | 0.5662% | 46.958% | 0.46251 → 0.84178 | 0 |
| 103 | 1,801 | 2 | 0.1110% | 0.3492% | 48.175% | 0.45091 → 0.84011 | 0 |
| 104 | 1,871 | 3 | 0.1603% | 0.4139% | 46.089% | 0.47282 → 0.84174 | 0 |
| 105 | 1,866 | 2 | 0.1072% | 0.3370% | 45.713% | 0.47213 → 0.84008 | 0 |

## Part 18 — Extended Programme `#42`: Embedding-Model Independence (`nq`, `research_round222_part18_model_indep.py`, `633.07s`)

- **Script:** `research_round222_part18_model_indep.py` (`sha256=c56d739e158d37d620a6aac699ab3e2293b6635281ca1ae8adaa23bc2188b68f`)
- **Results:** `runs_v3/research_round222_part18_model_indep/results.json` (`sha256=14773f2121b673ce86b829a3a231952d82d6b1781d7e4f303c7c20e0d85e5014`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `771505b5d3fb405e578ec4734bbbda5f40d2ea66`
- **Protocol:** Exact same `nq` `50,000`-doc corpus, `3,452` queries, and partition seeds `101..105` as Part 17, evaluated across **4 encoders / 3 independent model families / 2 dimensionalities (`384`-d & `768`-d)** with proper family-specific prompt prefixes (`Represent this sentence for searching relevant passages: ` for BGE; `query: `/`passage: ` for E5).

| Encoder | Dim | Mean Base Hits | Max CP 95% Upper | 5% / 1% Gate | Dormant Hit@10 (`p=9`) | `nDCG@10` AO → `p=9` (Rel. Gain) | FP32/FP64 MM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `all-MiniLM-L6-v2` *(Part 17 ref)* | 384 | 1,855.8 | 0.5662% | **`PASS` / `PASS`** | 46.582% | 0.46624 → 0.84087 (`+80.35%`) | `0 / 17,260` |
| `BAAI/bge-small-en-v1.5` | 384 | 1,857.2 | 0.4148% | **`PASS` / `PASS`** | 47.984% | 0.47030 → 0.86016 (`+82.90%`) | `0 / 17,260` |
| `intfloat/e5-small-v2` | 384 | 1,864.0 | 0.2612% | **`PASS` / `PASS`** | 49.496% | 0.47831 → 0.88507 (`+85.04%`) | `0 / 17,260` |
| `BAAI/bge-base-en-v1.5` | 768 | 1,868.2 | 0.4161% | **`PASS` / `PASS`** | 49.079% | 0.47800 → 0.87982 (`+84.06%`) | `0 / 17,260` |

- **Total FP32 vs FP64 query–seed mismatches across all 4 encoders:** **`0 / 69,040`**.

## Part 19 — Extended Programme `#16` (Full 1M-op Soak): Persistent Mixed-Operation Soak (`research_round222_part19_soak1m.py`, `1,776.646s`)

- **Script:** `research_round222_part19_soak1m.py` (`sha256=3bb86fbbf0b780821d6b197a45ac75b75db21a2f4d08b56e6d8b907c74a4aea4`)
- **Results:** `runs_v3/research_round222_part19_soak1m/results.json` (`sha256=31537826f8e74148a986aae0d0c591f6fa012a64b9c835329490580e8a13e9c7`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `2b1d88e1c2612ce78ab2241051e1526f4349f3f9`
- **Summary:** **`1,000,000`** mixed operations in `1,776.646s` (`29m 37s`): `2,031` writes (**`2,032` contiguous journal generations**, `journal_ok=true`), `5,081` idempotent retries, `1,455` revocations, `1,455` reinstatements, `2,943` membership migrations, **`987,035` oracle-verified authenticated reads**, `20` periodic recoveries, **`0` disclosures**, **`0` errors**.
- **Scaling observation:** Interval runtime grew from `90.0s` (`0–100k` ops, gens `1→209`) to `245.0s` (`900k–1M` ops, gens `1813→2032`), reflecting linear full-journal validation cost as history grows — a concrete optimization target for future rounds.

## Verification & Open Gates

- **Manifests & frozen worker:** All **19** Round 222 manifests (`phaseA` through `part19_soak1m`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=5abe71efd023287eec09ff968ed810adfb0841807e4de374828637fbfd398b4a`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.545s`, verified on the unchanged frozen worker).
- **Round 222 completion:** **15 / 15** core directions + **30 / 30** extended investigations (**including full 1M-op soak `#16`, 4-encoder model independence `#42`, and preregistered 10th BEIR collection `nq` `#43`**) completed and verified on Linux.
- **Open gates:**
  - Independent Round 223 review (including native Windows confirmation of all 19 Round 222 commits starting at `3bcd654`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
