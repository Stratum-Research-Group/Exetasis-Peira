# Round 234 Research Results (Review Baselines `df6b5aa` / `e0b0ea9`)

- **Base commit:** `b50d1f3163169a8dffdd6e8f19dffedf23c61ba0`
- **Review baselines:** `df6b5aa`, `e0b0ea9` (Round 233 independently reviewed + Round 234 programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round234_worker.py` (`sha256=1d1a425ad702e026820a3b6c7a6da0eac236e0783f60a7354bfa503378477425`) — frozen before Phase A completion. **DO NOT edit** so all Round 234 manifests share one SHA-256.

## Phase A — False Ack Elimination, Pre-Mutation Generation Validation & Truthful Timeout (`#1`, `#2`, `#4`, `research_round234_phaseA.py`, `0.096s`)

- **Script:** `research_round234_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round234_phaseA/results.json` (`sha256=3cd069943446e29243524d12577a6be1361ad29d284d2b697eb5352666c9dd45`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.520s`)

| Finding (`df6b5aa` / `e0b0ea9`) | Fix in `round234_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` False acknowledgement on inner `stale_rejected` | Verifies `out.get("decision") == "accept"` **and** `db_ver_after == new_ver` before advancing metadata, sidecar, or receipts; clears pending digest on rejection | **`PASS`** (`ok=False, reason=stale_rejected, ckpt_version=1, sidecar=1`, retry never returns `idempotent_replay`). |
| `#2` Invalid / non-contiguous generation mutation | Enforces strict `ckpt_version == cur_ver + 1` (and strict nonneg int) **before** writing `pending_op_digests_json` or calling `v186` | **`PASS`** (`5/5` rejected: `5`, `1`, `True`, `-1`, `1.5`; `ckpt_version=1`, `pending_ops={}`). |
| `#4` Windows timeout `mutated=False` dishonesty | Reports `mutated=True, outcome="pending"` when binding/pending metadata was already written before `PermissionError` | **`PASS`** (`ckpt_replace_permission_timeout`, predecessor SHA-256 unchanged). |
| Global `os.replace` isolation | Preserves Round 233 `_LocalOSProxy` | **`PASS`** (`os.replace is orig`). |

## Part 2 — Repaired Model D Empirical EVT Normalization (`#13`, `research_round234_part2_evt_repaired.py`)

- **Script:** `research_round234_part2_evt_repaired.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round234_part2_evt_repaired/results.json` (`sha256=66ef6fa19edab62349e73579c437498562ed4f461ea4e49a060d81f2f618985a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Fix:** Uses exact empirical CDF endpoint $F(s_m)=1.0$ so $\sum_j P(M_N = s_j) = 1.000000000000000$ at every $N$. Verified exact agreement against brute-force enumeration on a 5-point discrete distribution (`N=2`: 25 outcomes; `N=3`: 125 outcomes; error `< 1e-14`).

| `N` | Obs $E[M_N]$ | Frozen R231 `sqrt_log_N` | Repaired `emp_EVT` (`mass=1.0`, top-bin) | Buggy R232 `emp_EVT` (`mass`) |
| ---: | ---: | ---: | ---: | ---: |
| `500` | `0.45479` | `0.45404` | `0.45119` (`top=0.049`) | `0.44005` (`0.9753`) |
| `1,000` | `0.48477` | `0.48778` | `0.48465` (`top=0.095`) | `0.46101` (`0.9512`) |
| `2,000` | `0.51974` | `0.51987` | `0.51590` (`top=0.181`) | `0.46681` (`0.9048`) |
| `5,000` | `0.55778` | `0.56011` | `0.55253` (`top=0.393`) | `0.43031` (`0.7788`) |
| `10,000` | `0.59309` | `0.58914` | `0.57450` (`top=0.632`) | `0.34845` (`0.6065`) |
| `25,000` | `0.62769` | `0.62588` | `0.59166` (`top=0.918`) | `0.16951` (`0.2865`) |
| `50,000` | `0.65923` | `0.65257` | `0.59528` (`top=0.993`) | `0.04886` (`0.0821`) |
| `95,000` | `0.67773` | `0.67655` | `0.59559` (`top=1.000`) | `0.00515` (`0.0087`) |

- **Held-out RMSE (`5k–95k`):** Frozen R231 `sqrt_log_N` = **`0.003744`** vs repaired `emp_EVT` (`n_ref=10,000`) = **`0.050016`** (10× better than buggy `0.471369`, explicitly showing saturation at $s_{(n_{\text{ref}})}=0.59559$ once $N > n_{\text{ref}}$).

## Part 3 — Frozen `SQ4` `C=50` Confirmation on Untouched Human-Query Corpora (`#10`, `research_round234_part3_sq4_c50_untouched.py`, `135.75s`)

- **Script:** `research_round234_part3_sq4_c50_untouched.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round234_part3_sq4_c50_untouched/results.json` (`sha256=8785f8107c49b23b4d619626b4374d7d4a1a55e3c901dd6d660ce2ffdac38b9d`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Candidate depth **frozen at `C = 50`** (chosen on `scifact` & `nfcorpus` in Round 232), evaluated on **two untouched human-query BEIR corpora** (`fiqa` & `scidocs`). `SQ4` codes & `FP16` scales reloaded exclusively from serialized `.npz` bytes.

| Untouched Corpus | Docs | Human Queries | Reloaded `SQ4` `nDCG` Ret | `C=50` `nDCG` Ret | Exact Set Match (Wilson LB95) | Exact Ordered Match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`fiqa`** | `57,638` | `648` | `99.36%` | **`100.00%`** | **`648/648`** (`100.00%`, LB95 **`99.41%`**) | **`648/648`** (`100.00%`) |
| **`scidocs`** | `25,657` | `1,000` | `100.09%` | **`100.00%`** | **`1000/1000`** (`100.00%`, LB95 **`99.62%`**) | **`1000/1000`** (`100.00%`) |

- **Cumulative result across all 4 BEIR corpora (`scifact` + `nfcorpus` + `fiqa` + `scidocs`):** **`2,271 / 2,271` (`100.00%`)** exact top-10 matches at frozen `C = 50`.

## Part 4 — Genuine Physical Inverted Lists with Packed `SQ4` Residuals (`#11`, `research_round234_part4_physical_ivf.py`, `105.087s`)

- **Script:** `research_round234_part4_physical_ivf.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round234_part4_physical_ivf/results.json` (`sha256=367bc842284add549b12d60f9e23bd6890de0e24a1b57fe2c5e7026d7f8ad851`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Each cluster `c` owns a contiguous physical slice `(doc_ids_c, packed_sq4_c, fp16_scales_c)`. Each query decodes and dot-products **only** the `n_probe` selected inverted lists (zero full-matrix masking).

| Corpus (`k`) | `n_probe` | Rows Decoded | `p50` Latency | Speedup vs Full `SQ4` | `nDCG@10` Ret | Top-10 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` (`k=80`) | `4` | `5.9%` | `0.086 ms` | **`5.98×`** | `85.1%` | `75.5%` |
| `scifact` (`k=80`) | `8` | `11.4%` | `0.159 ms` | **`3.22×`** | `93.0%` | `84.3%` |
| `scifact` (`k=80`) | `16` | `22.3%` | `0.317 ms` | **`1.62×`** | **`97.2%`** | `88.7%` |
| `scifact` (`k=80`) | `32` | `44.2%` | `0.610 ms` | `0.84×` | **`100.1%`** | `92.0%` |
| `fiqa` (`k=256`) | `8` | `3.6%` | `0.439 ms` | **`51.97×`** | `89.8%` | `84.8%` |
| `fiqa` (`k=256`) | `16` | `7.0%` | `0.948 ms` | **`24.03×`** | `94.1%` | `89.5%` |
| `fiqa` (`k=256`) | `32` | `13.8%` | `1.693 ms` | **`13.46×`** | **`96.9%`** | `91.9%` |
| `fiqa` (`k=256`) | `64` | `27.2%` | `3.564 ms` | **`6.39×`** | **`98.6%`** | `92.8%` |

- **Takeaway:** On `fiqa` (`57,638` docs, `648` human queries), genuine physical inverted lists deliver **`13.46×`** faster CPU query latency at **`96.9%`** `nDCG@10` retention (`13.8%` decoded rows) and **`6.39×`** faster at **`98.6%`** retention (`27.2%` decoded rows).

## Open Gates
- Independent native Windows confirmation of `round234_worker.py` (all 4 Round 234 manifests: `phaseA`, `part2_evt_repaired`, `part3_sq4_c50_untouched`, `part4_physical_ivf`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
