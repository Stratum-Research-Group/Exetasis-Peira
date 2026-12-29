# Research Round 189 — Complete Response Validator, Sparse Authorization Fix, and Distinct Multi-Centroid Geometry

**Review baseline:** `94e25b4`  
**Parent repo commit:** `b80e3c891ff18db645228252f24d659d209c895d`  
**Worker:** `round189_worker.py` (`validate_live_response_v189`, `select_protected_score_merged_v189`)

> Note: Round 188 Parts 5–6 (`b80e3c8`, covering `#8` matched-marginal imperfect duplicates, `#12` ArguAna 2×2 interaction, `#13` break-even `L*`, and `#14` combined density + `L_auth` churn) landed right after the `94e25b4` review snapshot and are already pushed on `main`.

## Phase 1 — Critical Engineering (`#1`–`#2`, `research_round189_phase1.py`)
- **`#1` Complete live response validator (`validate_live_response_v189`):** catches duplicate IDs in `got_comb`, missing/wrong-length `got_revs`, wrong `store_id`/`gen`/`mv`/stale `auth_rev`, disclosed revoked IDs, and wrong winning ID.
  - Exact reviewer attack (duplicate winning ID at final position + empty `got_revs=[]`): **`clean = 800/800 accepted`**, **`corrupt = 800/800 rejected`**.
- **`#2` Sparse-authorization-safe selector (`select_protected_score_merged_v189`):** accepts explicit `eligible_mask` and **never** pads with ineligible IDs when `n_eligible < k`:

| Eligible Docs | Requested `k` | Returned IDs | Ineligible Returned | Status |
| ---: | ---: | ---: | ---: | --- |
| `0` | `10` | `0` | **`0`** | `OK` |
| `3` | `10` | `3` | **`0`** | `OK` |
| `9` | `10` | `9` | **`0`** | `OK` |
| `10` | `10` | `10` | **`0`** | `OK` |

## Phase 2 — Genuine Distinct Multi-Centroid Interference (`research_round189_phase2.py`)
Three genuinely distinct unit centroids `c_1, c_2, c_3` in `R^384` (`(30k, 15k, 5k)` distractors at `rho=(0.72, 0.84, 0.90)`, `s=0.62`, `k=3`, `250` GPU trials):

| Centroid Cosine `γ` | GPU Distinct Survival | Single-Axis PGF | Gap vs Single-Axis |
| ---: | ---: | ---: | ---: |
| `0.00` | **`1.0000`** | `0.9338` | `+0.0662` |
| `0.50` | **`1.0000`** | `0.9338` | `+0.0662` |
| `0.80` | **`1.0000`** | `0.9338` | `+0.0662` |
| `0.95` | **`1.0000`** | `0.9338` | `+0.0662` |
| `1.00` | `0.9520` | `0.9338` | `+0.0182` |

Even modest angular separation (`γ <= 0.95`) completely isolates the target topic from cross-cluster interference, confirming the single-axis PGF formula as a conservative worst-case lower bound.

## Phase 3 — ArguAna Full-Sort Tie Verification & 2,000-Query Live Serving (`research_round189_part3.py`)
- **ArguAna full-vector exact sort vs pre-filtered (`1,406` queries, `22` rank-10 boundary ties):** **`full_vs_fast_mismatches = 0`**, `ok=True`.
- **2,000 live authenticated `score_merged=True` queries checked by `validate_live_response_v189`:** **`2,000/2,000` passed**, **`p50=0.469 ms`**, **`p95=0.658 ms`**, **`p99=0.728 ms`**, **`y_cache_loads=1`**, **`y_cache_hits=1,999`**.

## Phase 4 — Backing-Buffer Ownership & 10,000-Query Live Serving (`research_round189_part4.py`)
- **`#3` Physical-memory ownership (`AuthBoundCompactCacheV189.backing_ownership_bytes`):**
  - `max_bytes=1`: **`0 B`** unique backing buffer bytes (follows `arr.base` chain across all containers and `__slots__`).
  - After `10,000` queries & `5` membership rotations (`max_entries=4`): `store_id_map_len=4`, `slice_cache_len=4`, `end_backing=34,816 B`.
- **`#11` 10,000 live authenticated `score_merged=True` queries** (`256` facts, `5` membership rotations, every response validated by `validate_live_response_v189`):
  - **`10,000 / 10,000` passed**, **`p50=0.430 ms`**, **`p99=0.651 ms`**, **`y_cache_loads=1`**, **`y_cache_hits=9,999`**.

## Artifact Checksums
- `runs_v3/research_round189_phase1/results.json`: `ef7b9a839aaec41c7b6856623860df75260c3de4a9069733a078df3465335e48`
- `runs_v3/research_round189_phase2/results.json`: `119edc14ff21053f980761dd2b76a948d74378797c0054e6b8dfc8bb775423e1`
- `runs_v3/research_round189_part3/results.json`: `e8724d9bff2c46e99c4762f35f28c8cd16c2424f3e2d8186ed71854c378c7516`
- `runs_v3/research_round189_part4/results.json`: `3c9b9f5a455d10ce6932c4f6d6ecc115057866ce3a930c91c0591593946ebe21`

## Status
All **11/11** gates from review `94e25b4` are now closed and manifest-verified. Keep autonomous permanent writes and shared production serving in shadow mode pending independent review of Round 189.
