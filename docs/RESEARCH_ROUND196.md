# Research Round 196 — Review `69ed609` Response

- **Review baseline:** `69ed609` (`Round 195 independently reviewed`)
- **Code baseline commit:** `6f725ac2120c473d5c7832ac674fcbf8357a64d4`
- **Artifacts:** `runs_v3/research_round196/results.json` (`sha256=575ec48c43461e50af4b4c7520240e8b791807250b3af5d0db5e3b53b02c0cf1`), verified via `MANIFEST.sha256`
- **Scripts:** `round196_worker.py`, `research_round196.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 196 Directions

| # | Priority (`69ed609`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Request-specific refusal classification | **Resolved** | `validate_refusal_for_request_v196` rejects transient refusals on `must_serve` requests and accepts normalized empty refusals on `may_transient` requests. |
| 2 | Strict frozen-schedule enforcement | **Resolved** | `evaluate_schedule_v196` enforces exact per-`req_id` outcome classes (`must_serve`, `may_transient`, `must_refuse`); rejects cross-class substitutions and missing IDs. |
| 3 | Complete publication expiry intervals | **Verified** | All `3` superseded snapshot intervals closed with bounded 250 ms grace; **`63,987` served** + **`13` transient refusals** = exact **`64,000`** (`expiry_violations=0`, `gen2=63,640`). |
| 4 | File-coordinate memory accounting | **Resolved** | Integrated into `AuthBoundCompactCacheV196`. All 4 controls exact: independent mappings → **`1,024 B`**, disjoint read-only views → **`256 B`**, direct partial `mmap.mmap(fd, 4096)` → **`4,096 B`**, mixed ndarray alias → **`512 B`**. |
| 5 | Numerical rank-boundary experiment | **Verified** | Near-tie `delta=1e-7` across `1,000` rotations: **`fp64_flips=0`**, **`fp32_flips=18`**. |
| 6 | SciDocs Intersection-Union Test (IUT) | **Verified** | Exact match to review `69ed609`: **`p=9`** rejects `H0: any seed loss >= 5%` with **`p_max=0.02006`**. |
| 7 | Interleaved incremental 3-arm economics | **Verified** | Median (IQR): `57,638` docs → warm **`4.046 ms` (0.452)** / Y-only **`26.605 ms` (1.208)** / cold **`402.627 ms` (3.199)**; `100,000` docs → warm **`6.529 ms` (0.432)** / Y-only **`44.589 ms` (0.560)** / cold **`651.301 ms` (10.208)**. |
