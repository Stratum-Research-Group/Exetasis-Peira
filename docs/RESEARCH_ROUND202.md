# Research Round 202 — 15-Item Programme (`df9f26c` Response)

- **Review baseline:** `df9f26c` (`Round 201 independently reviewed`; native Windows `msvcrt.locking` confirmed working)
- **Code baseline commit:** `530626077c34ae4a24d8688c6eec8d23031202d5`
- **Artifacts:**
  - `runs_v3/research_round202_phaseA/results.json` (`sha256=a1419467fe1eb8bd4bea4fa6b0ec055cd2a91506721828e62f2ce422749c95d3`) — `#1–#7`, `all_ok=True`
  - `runs_v3/research_round202_phaseB/results.json` (`sha256=4c5d626eca68adf90fb7d611969599022c8758f2f47cedeac85fe6f8bafeafca`) — `#8–#12`, `all_ok=True`
  - `runs_v3/research_round202_phaseC/results.json` (`sha256=6c0ec1b9fd35b6af4c061773e0654b711e55e141d4a5668323b8c3623e664b2a`) — `#13–#15`, `all_ok=True`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Key Verified Fixes & Results

| # | Item (`df9f26c`) | Status | Evidence |
|---|---|---|---|
| 1–2 | Unified `.meta.lock` across staged writer & sidecar recovery | **Resolved** | `unified_staged_worker_v202` **blocked** (`wait=276.7 ms`) while another process held `.meta.lock`, then completed cleanly at `ver=1`; stale `ver=0` write rejected (`skipped_stale=True`). |
| 3–5 | Init vs recovery, crash recovery, store provenance | **Verified** | All 3 pass cleanly (`unreadable_existing_meta` with `mutated=False`; crash keeps `ver=1`; cross-store substitution rejected). |
| 6 | Strict per-transition availability | **Resolved** | `evaluate_transition_schedule_v202` rejects missing and completely offline transitions. |
| 7 | Dynamic 64,000-request lifecycle | **Verified** | Live `mv=1→2` + `doc 2` revocation: **`64,000/64,000`** served, `post_rev=63,907`, **`err=0`**. |
| 8 | Independent buffer-wrapper deduplication | **Resolved** | `unique_touched_bytes_v202` (address-based): two overlapping `np.frombuffer` views of one 32 B buffer → exact **`32 B`** (vs naive `48 B`). |
| 9 | Lock registry reclamation | **Resolved** | `weakref.WeakValueDictionary` (`_WEAK_PATH_LOCKS`): **`0`** retained entries after `10,000` lifetimes. |
| 10 | Deterministic, sparse-safe selective FP64 | **Resolved** | `rerank_selective_fp64_v202`: exact lowest-ID ties at `k=3, 7, 10` AND sparse `n=0, 1, 3, 7, 10 <= k` with zero exceptions. |
| 12 | Matched selection speedup decomposition (`57,638` docs) | **Verified** | `fullsort_fp64 = 9.209 ms` → `argpart_fp64 = 5.606 ms` (**`1.64×`** partial sort) → `argpart_fp32 = 4.196 ms` (**`1.34×`** precision) → `selective_fp64_v202 = 4.143 ms` (`0` mm). |
| 14 | Reduced (`50k`) vs Full (`522,931`) Quora (`p=9`) | **Verified** | `50k`: `nDCG=0.94287`, `dor=0.95643`, `ub95=0.00205`; `523k`: `nDCG=0.83277`, `dor=0.82033`, `ub95=0.00918`. |
| 15 | Dual-channel selective FP64 vs matched tie-safe `argpart-FP64` | **Verified** | `57,638`: **`0` mm**, `4.254 ms` vs `5.578 ms` (**`1.31×`**); `100,000`: **`0` mm**, `6.940 ms` vs `9.133 ms` (**`1.32×`**). |

## Part 4 — `#13` Standalone Preregistered Utility Audit (`prereg_round202.json`)

- **Preregistration:** `runs_v3/research_round202_part4/prereg_round202.json` (`sha256=8f5d22919a0f...`, `p=9`, `w=0.10`, `min_dormant=0.20`, `max_ub95=0.05`)
- **Artifact:** `runs_v3/research_round202_part4/results.json` (`sha256=d6339c0563e41bb861b61ed92d68d4620496f276cbd942a0563a9f3ac5021414`), verified via `MANIFEST.sha256`
- **Summary:** **`5/5` pass `≤5%` prereg**, **`4/5` pass strict `≤1%`** (all 4 Quora slices pass `≤1%`; SciDocs passes `≤5%` with `ΔU=+0.00375`, `dor=0.2022`, `ub95=0.04615`).

## Part 5 — `#11` Exact Replay of Real-World Interior Order Mismatch

- **Artifact:** `runs_v3/research_round202_part5/results.json` (`sha256=1a34dee4e41f8302f90c9619738d0701cda2e52fc27aafdb3508d33c1b11b6ce`), verified via `MANIFEST.sha256`
- **Script:** `research_round202_part5.py`
- **Replayed query:** `query_index=1845` (`query_id='478824'`, `min_interior_gap_fp32=3e-08` between docs `49409` and `10593` at ranks 3/4).
- **Result:** `rerank_selective_fp64_v202` triggered **`fp64_cand`** and repaired `[..., 49409, 10593, ...]` → **`[..., 10593, 49409, ...]`** (`repaired_exact_match=True`).


