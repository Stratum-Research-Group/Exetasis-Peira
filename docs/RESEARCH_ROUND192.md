# Research Round 192 — Review `9062384` Response

- **Review baseline:** `9062384` (`Round 191 independently reviewed`)
- **Code baseline commit:** `e9cd0f89aee1177607f42b6e0fe2975ab996834f`
- **Artifacts:**
  - `runs_v3/research_round192/results.json` (`sha256=c7935d08999e1152de9761178db489b582313b3f6fa3d179d117f4efa3200fb8`) — `#1–#5`, `all_ok=True`
  - `runs_v3/research_round192_part2/results.json` (`sha256=102abed90e32c87e16a5a407dbcbfb1faf506b6c126763c9ec652a09b490e092`) — `#6` full 522,931-doc Quora (`ok=True`)
  - `runs_v3/research_round192_part3/results.json` (`sha256=9c469cbc9f5c05622d59a6408305d8fe0573b2ed67f5b8e4019442ac57869a4a`) — `#7` authenticated serving at `57,638` & `100,000` docs (`all_ok=True`)
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 192 Recommendations

| # | Recommendation (`9062384`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Enforce scheduled availability & completion accounting | **Resolved** | `evaluate_concurrent_v192` rejects all-refused (`0` served), partial unexpected refusals, and unaccounted requests; passes clean runs. |
| 2 | Validate raw responses before type conversion | **Resolved** | `validate_raw_response_v192` validates raw worker return values without `int()`/`list()`/`.tolist()` coercion; rejects swapped `(act, dor)` channels, fractional `gen=1.5`, `bool` `gen=True`, and float `comb`. |
| 3 | Exercise authorization & membership changes *during* reads | **Verified** | 4 reader threads executed **`64,000/64,000`** scheduled reads while a live writer rotated `mv=1→2` and revoked winning **`doc 2`** mid-stream (`post_rev=63,735`, **`err=0`**, **`disc=0`**). |
| 4 | Complete physical-memory ownership accounting | **Resolved** | `unique_backing_bytes_v192` covers `np.ndarray`, `memoryview`, `bytes`, `bytearray`, and `mmap.mmap`: 4 ndarray views → `1,024 B`, `bytearray` + `np.frombuffer` → `1,024 B`, `memoryview` + `np.frombuffer` → `512 B`, holder → `192 B`, `max_bytes=1` → `0 B`. |
| 5 | Replicate centroid geometry with paired rotations | **Verified** | Householder paired-rotation GPU sweep (`2,000` trials/point, `pred=0.5000`) across `gamma ∈ [-0.1762, +0.9690]`: **`MAE=0.0030`**, **`spread=0.0080`** (`0.4970, 0.4990, 0.5025, 0.4945`). |
| 6 | Confirm protected retrieval on full Quora corpus | **Verified** | Full **`522,931`-doc** BEIR Quora (`2,000` queries, `5` seeds, `frac=0.35`, `enc=271.98s`): all score-merged policies pass `<5%` `5/5` seeds (`p=9` clears `<1%` with `max_ub95=0.0092`, `dor=0.8203`, `nDCG@10=0.8328`). |
| 7 | Benchmark authenticated serving at 57,638 and 100,000 docs | **Verified** | Live `AuthBoundCompactCacheV192` (`200/200` served, `loads=1`, `hits=200`): `57,638` docs → `238.1 qps`, `p50=4.121 ms`, `p99=5.241 ms`, `own=254.17 MiB`; `100,000` docs → `138.7 qps`, `p50=7.114 ms`, `p99=8.371 ms`, `own=440.98 MiB`. |

## `#6` Full 522,931-Doc BEIR Quora Table

| Policy | Mean `nDCG@10` | Active Hit@10 | Dormant Hit@10 | Max `ub95` | `<5%` seeds |
|---|---:|---:|---:|---:|---:|
| `active_only_10_0` | 0.5860 | 0.9756 | 0.0000 | 0.0000 | 5/5 |
| `global_p0` | 0.8599 | 0.9638 | 0.9419 | 0.0213 | 5/5 |
| `p7_merged` | 0.8582 | 0.9679 | 0.9281 | 0.0169 | 5/5 |
| `p8_merged` | 0.8537 | 0.9703 | 0.9018 | 0.0135 | 5/5 |
| `p9_merged` | 0.8328 | 0.9727 | 0.8203 | 0.0092 | 5/5 |

*Note on `research_round192_part2.py`:* In Part 2, `_build_real_live_store` omitted the required `proposals`/`publications` tables and `ckpt_version` binding, so its `#7` arm safely refused (`own=0.0 MiB`, `hits=0`). Part 3 (`research_round192_part3.py`) provides the properly bound live `#7` benchmark (`200/200` served at both scales).
