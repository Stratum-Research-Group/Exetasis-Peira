# Research Round 193 — Review `46c427f` Response

- **Review baseline:** `46c427f` (`Round 192 independently reviewed`)
- **Code baseline commit:** `071321df687db93f011de9a989f63a4f97cb569c`
- **Artifacts:**
  - `runs_v3/research_round193/results.json` (`sha256=931d334dad70a127397b9c6c1d6e408759c3a2a92c7e300659e4b5f9962f4261`) — `#1–#5`, `#7`, `all_ok=True`
  - `runs_v3/research_round193_part2/results.json` (`sha256=f7cfee926e5946cea673e063cbda708a7fa75c3d0b0c96bb74e981459ef11d1a`) — `#6` disjoint 522,931-doc Quora (`all_ok=True`)
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 193 Directions

| # | Priority (`46c427f`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Exact request-ID reconciliation & availability | **Resolved** | `evaluate_concurrent_v193` rejects `101/-1` negative counts, duplicate/missing request IDs, and inconsistent plans; passes clean reconciled runs. |
| 2 | Independent authorization snapshot validation | **Resolved** | `validate_raw_response_v193` enforces exact `int(raw_ar) == int(exp_exact_ar)`; rejects spoofed `raw_ar = exp_ar + 1000` and stale `exp_ar - 1`. |
| 3 | Forced concurrent membership, generation & auth changes | **Verified** | 4 readers executed **`64,000/64,000`** reads with exact request-ID reconciliation (`req_id=True`) while writer migrated `doc 0` active→dormant (`mv2=63,897`) and revoked winning **`doc 2`** (`post_rev=63,731`), **`err=0`**, **`disc=0`**. |
| 4 | Complete `mmap` & backing-memory accounting | **Resolved** | `unique_backing_bytes_v193` unwraps `np.memmap._mmap` and `mmap.mmap`: `mmap`+`frombuffer`+slice → **`4,096 B`**, `np.memmap`+slices → **`2,048 B`**. |
| 5 | Query-preserving geometric rotation theorem | **Verified** | 20,000 samples/arm 2-sample KS test (`gamma=-0.1762` vs `+0.9690`, fixed `q^T c=0.614427`): **`ks=0.0109`**, **`p=0.18431`**, `mean_diff=7.6e-5`. |
| 6 | Disjoint-query retrieval confirmation | **Verified** | Full **`522,931`-doc** BEIR Quora on **disjoint** `[2000:4000]` (`qid_overlap=0`, `5` seeds `201..205`, `enc=270.5s`): `p=8` & `p=9` both pass **`<1%` `5/5` seeds**. |
| 7 | Authenticated serving & cache economics | **Verified** | Cold vs warm `AuthBoundCompactCacheV193`: `57,638` docs → `1,325.13 ms` vs **`4.046 ms`** (**`327.54×`** speedup, `254.17 MiB`); `100,000` docs → `740.0 ms` vs **`7.022 ms`** (**`105.39×`** speedup, `440.98 MiB`). |

## `#6` Disjoint Full-Corpus Quora Table (`[2000:4000]`, `522,931` docs, `overlap=0`, `5` seeds)

| Policy | Mean `nDCG@10` | Active Hit@10 | Dormant Hit@10 | Max `ub95` | `<5%` seeds | `<1%` seeds |
|---|---:|---:|---:|---:|---:|---:|
| `active_only_10_0` | 0.5875 | 0.9789 | 0.0000 | 0.0000 | 5/5 | 5/5 |
| `global_p0` | 0.8738 | 0.9669 | 0.9518 | 0.0225 | 5/5 | 0/5 |
| `p7_merged` | 0.8724 | 0.9720 | 0.9406 | 0.0148 | 5/5 | 0/5 |
| `p8_merged` | 0.8680 | 0.9745 | 0.9150 | 0.0095 | 5/5 | 5/5 |
| `p9_merged` | 0.8508 | 0.9775 | 0.8352 | 0.0065 | 5/5 | 5/5 |

## Part 3 — Live `gen=1→2` Independent Allowlist & Interleaved Cold/Warm Economics

- **Artifact:** `runs_v3/research_round193_part3/results.json` (`sha256=3c574cd449f9eee09a22b4f3e4ae1ca0d8da3716e442ee433d8be56a19b492c5`), verified via `MANIFEST.sha256`
- **Script:** `research_round193_part3.py`
- **Unit tests:** `60/60 OK`

### `#3` Live `gen=1→2` + `mv=1→2` + Revocation Against Independent Writer Allowlist
- `64,000` scheduled reads reconciled (`req_id=True`): **`63,991` served** + **`9` empty fail-closed `generation_mismatch` transient refusals** during the atomic `gen=1→2` swap (`availability=0.999859`).
- Every served response validated strictly against the independent writer-recorded `{(gen, mv, ar): oracle}` allowlist (never using returned `gar`/`gmv`/`gg` as their own expected values): `mv2=63,908`, `post_rev=63,784`, **`gen2=63,652`**, **`err=0`**, **`disc=0`**.

### `#7` Interleaved Randomized Cold vs Warm Economics (`20` cold / `200` warm per scale)
- `57,638` docs: cold **`454.9 ms`** vs warm **`4.099 ms`** (**`110.99×`** speedup, `254.17 MiB`).
- `100,000` docs: cold **`1,381.25 ms`** vs warm **`7.553 ms`** (**`182.88×`** speedup, `440.98 MiB`).
- **`monotonic_cold=True`**, **`monotonic_warm=True`**.

