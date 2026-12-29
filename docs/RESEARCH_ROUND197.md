# Research Round 197 — Review `2f22889` Response

- **Review baseline:** `2f22889` (`Round 196 independently reviewed`)
- **Code baseline commit:** `6a5987ef9223101da3fa982a5fff5397ec1f27b0`
- **Artifacts:** `runs_v3/research_round197/results.json` (`sha256=a320fa9a5f8ed695f898183b94e13bd64b1fd4d0077c91ead8c437047f84b31d`), verified via `MANIFEST.sha256`
- **Scripts:** `round197_worker.py`, `research_round197.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 197 Directions

| # | Priority (`2f22889`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1–3 | All 3 request classes on frozen schedule + strict overlap | **Verified** | Pre-frozen 1,000-request live schedule (`must_serve`, `must_refuse`, `may_transient`): **`served=900`**, **`ref=100`**, **`tr=0`**, **`err=0`**, **`strict_overlap_violations=0`**, and **`injected_post_stable_refusal_rejected=True`**. |
| 4 | Order-independent memory ownership accounting | **Resolved** | `accounting_report_v197` uses commutative `owner_max[key] = max(...)`: forward `[m_512, m_1024]` == reversed `[m_1024, m_512]` == **`{'unique_owner_bytes': 1536, 'unique_memmap_span_bytes': 1536}`**. |
| 5 | Ties vs strict reversals (`1,000` rotations each) | **Verified** | `1e-06`: `1000 / 0 / 0`; `1e-07`: `970 / 30 / 0`; `1e-08`: `93 / 906 / 1` (1 genuine strict reversal below FP32 ULP at `0.65`). |
| 6 | Cross-domain frozen `p=9` summary | **Verified** | Exact match to review `2f22889`: SciDocs **`IUT p=0.020059`**, Quora disjoint **`max_ub95=0.00654`**. |
| 7 | Paired identical-query 3-arm Y-cache economics | **Verified** | 15 paired identical queries (100% ranking match): `57,638` docs → **`y_sav=386.06 ms`**, **`slc_sav=21.38 ms`**; `100,000` docs → **`y_sav=677.38 ms`**, **`slc_sav=40.16 ms`**. |

## Part 2 — Atomic Sidecar Hardening & Shadow-Mode Confirmation

- **Artifact:** `runs_v3/research_round197_part2/results.json` (`sha256=31463a0929d6af3be48ae06272b4f923ebd2ed538590dbe52bc30d2d7a3dd6d3`), verified via `MANIFEST.sha256`
- **Script:** `research_round197_part2.py`
- **Result:**
  - `write_sidecar_atomic` (temp-file + flush + `os.fsync` + `os.replace`): **`5,000/5,000`** concurrent reads served across **`200`** live atomic sidecar rewrites with **`0`** unhandled exceptions and **`0`** bad refusals.
  - Truncated `.meta.json` (`"{"`) cleanly returns a normalized fail-closed `corrupt_ckpt_meta_sidecar` refusal (`trunc_ok=True`).
  - Governance mode explicitly remains **`shadow`** pending independent Round 198 review.

