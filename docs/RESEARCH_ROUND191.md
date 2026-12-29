# Research Round 191 — Review `80efbdb` Response

- **Review baseline:** `80efbdb` (`Round 190 independently reviewed`)
- **Code baseline commit:** `919b5f814968fb8ba6d960ba836178784bf36ac8`
- **Artifacts:** `runs_v3/research_round191/results.json` (`sha256=71a975ad5ce750c8ccf4f44b8116e0045c95b677f579076af1913d2fdfdda782`), verified via `MANIFEST.sha256`
- **Scripts:**
  - `round191_worker.py` (`sha256=393ec440fd3226ee6e751fa3f851c09bc44940a780e83e28e3cd941cf8677c96`)
  - `research_round191.py` (`sha256=89d6c858e4b27cbb29c91210381af5b0136557a71690c2f10079e9b8a1a37472`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.543s`)
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of Results

| # | Priority (`80efbdb`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Physical-memory ownership accounting | **Resolved** | `unique_backing_bytes_v191` walks `arr.base` / `memoryview.obj` to owning allocation: all 4 views of 1,024 B (`first_byte`, `even+odd`, `orig+rev`, `broadcast`) → **`1,024 B`**; 2-view holder → **`192 B`**; `max_bytes=1` cache → **`0 B`**. |
| 2 | Strict response metadata types | **Resolved** | `validate_live_response_v191` passed **`16/16`** type/oracle controls (rejects `bool`, `np.bool_`, `float`, `bytes`, `int` `store_id`, `tuple` `comb`/`revs`, and `bool`/`float` elements). |
| 3 | 64,000-request concurrent validation | **Verified** | 4 threads across 2 independent stores (`store-A`, `store-B`): **`64,000/64,000`** passed full `validate_live_response_v191` oracle, **`0`** oracle errors, **`0`** disclosures, **`0`** refusals. |
| 4 | Isolate centroid overlap from query projection | **Verified (within SE)** | Non-saturated `pred=0.5000` (`s=0.62`, `q^T c_2 = q^T c_3 = 0.614427`, `trials=400` per point, binomial SE `0.025`). Sweeping `gamma` from `-0.176` to `+0.969` yielded `MAE=0.0256`, `spread=0.075`. |
| 5 | Independent retrieval relevance testing | **Open (external data)** | No new untouched BEIR collection downloaded in this round beyond prior ArguAna/TREC-COVID/NFCorpus/SciFact/FiQA caches. |
| 6 | Full-scale authenticated serving economics | **Verified** | 64k validated live run: **`2,146.7 qps`**, `p50=1.7871 ms`, `p95=2.5193 ms`, `p99=3.0842 ms`, `y_cache_loads=2`, `y_cache_hits=63,998`, `slice_cache_len=2`, `store_id_map_len=2`, `unique_backing_bytes_v191=32,768 B`. |

## Item 4 — Overlap vs Projection Table (`trials=400`, `pred=0.5000`, `SE=0.0250`)

| `alpha` | `gamma = c_1^T c_2` | `q^T c_2` | `pred_surv` | `gpu_emp` | `abs_err` |
|---:|---:|---:|---:|---:|---:|
| -0.90 | -0.176182 | 0.614427 | 0.5000 | 0.4700 | 0.0300 |
| 0.00 | 0.380945 | 0.614427 | 0.5000 | 0.5075 | 0.0075 |
| 0.50 | 0.690460 | 0.614427 | 0.5000 | 0.5200 | 0.0200 |
| 0.95 | 0.969023 | 0.614427 | 0.5000 | 0.5450 | 0.0450 |

The mild monotonic drift (`0.4700 -> 0.5450`, `±0.045` = `1.8 SE`) across fixed `q^T c_2` is within sampling noise at `400` trials; a higher-power sweep (`2,000+` trials per point) would be needed if testing for a subtle second-order overlap effect.
