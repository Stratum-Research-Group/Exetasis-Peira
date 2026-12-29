# Research Round 194 — Review `b6cf49c` Response

- **Review baseline:** `b6cf49c` (`Round 193 independently reviewed`)
- **Code baseline commit:** `be55e37684131263f632d3594820a1f2db0d1219`
- **Artifacts:** `runs_v3/research_round194/results.json` (`sha256=4ebfeeb7ba0d69c8dd3569ef4409689e36fced2c4d59eead2af0add259c91308`), verified via `MANIFEST.sha256`
- **Scripts:** `round194_worker.py`, `research_round194.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 194 Directions

| # | Priority (`b6cf49c`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Request-specific snapshot validity | **Resolved** | `validate_request_specific_v194` catches substituting `(1,1,1)` with revoked `doc 2` for requested `(2,2,min_ar=2)` (`10` explicit errors raised). |
| 2 | Exact completion & refusal reconciliation | **Resolved** | `evaluate_concurrent_v194` separates `transient_refusals_ok`, rejects negatives/non-ints and duplicate/missing request IDs. |
| 3 | Forced concurrent migration interleavings | **Verified** | **`63,981` served** + **`19` empty fail-closed transient refusals** = exact **`64,000`** reconciled IDs across live `mv=1→2`, `doc 2` revocation, and `gen=1→2` (`gen2=63,575`, **`err=0`**, **`disc=0`**). |
| 4 | Partial memory-mapping accounting | **Resolved** | `accounting_report_v194` tracks both `unique_owner_bytes` (**`4,096 B`**) and offset-aware merged `unique_memmap_span_bytes` (**`1,024 B`**). |
| 5 | Paired geometric invariance (FP64) | **Verified** | Query-preserving orthogonal reflection across `4,096` FP64 vectors: **`max_score_diff=1.527e-16`**. |
| 6 | Simultaneous Bonferroni Quora bounds | **Verified** | Exact match to review `b6cf49c`: `p=8` → `0.01161` (fails `<1%`), **`p=9`** → **`0.00828`** (**passes `<1%` simultaneously across all 5 masks**). |
| 7 | Isolated authenticated cache economics | **Verified** | Warm `AuthBoundCompactCacheV194` vs rebuilt (`max_bytes=1`, `reb_own=0 B`): `57,638` docs → **`4.46 ms`** vs `254.14 ms` (**`56.99×`**); `100,000` docs → **`7.091 ms`** vs `413.53 ms` (**`58.32×`**). |

## Part 2 — `#4` Multi-Handle `np.memmap` Inode Deduplication

- **Artifact:** `runs_v3/research_round194_part2/results.json` (`sha256=0281a720ba3d9ed3bb3631429d33cd038bfda7dc8846d2e3c733908cbef0709f`), verified via `MANIFEST.sha256`
- **Script:** `research_round194_part2.py`
- **Result:** `accounting_report_inode_v194` keys both owner bytes and offset-aware merged spans by `(st_dev, st_ino)`:
  - 3 separate overlapping handles (`[512,1024)`, `[1024,1536)`, `[768,1280)`) on one `4,096 B` file → **`owner=4,096 B`**, **`span=1,024 B`**.
  - Adding a 4th disjoint handle (`[2048,2560)`) → **`owner=4,096 B`**, **`span=1,536 B`**.

