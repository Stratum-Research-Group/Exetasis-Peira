# Research Round 198 — Review `5849de2` Response

- **Review baseline:** `5849de2` (`Round 197 independently reviewed`)
- **Code baseline commit:** `644416ecc1dd44ad38964896f70696ff78f92ae6`
- **Artifacts:** `runs_v3/research_round198/results.json` (`sha256=a2763d276a9adf6580a1456c3a0fc96f841518c7f45de8ff30d59387c3985d6e`), verified via `MANIFEST.sha256`
- **Scripts:** `round198_worker.py`, `research_round198.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 198 Directions

| # | Priority (`5849de2`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1 | Integrate bounded Windows publication recovery | **Resolved** | `write_sidecar_atomic_v198` (bounded exponential backoff + jitter on `PermissionError`): **`200/200`** recovered under simulated 5-failure sharing violations (`mean_att=6.0`, **`0`** leftover temp files); exhausted retry raises cleanly and removes temp file. |
| 2 | Concurrent publication across distinct generations | **Verified** | Live `gen=1 → 2 → 3` concurrent stress test (`4,000` reads, 4 threads): **`gen={1: 74, 2: 94, 3: 3,812}`**, `tr=20`, **`unhandled_exc=0`**, **`bad_responses=0`**. |
| 3 | Strengthen transition availability validation | **Resolved** | `evaluate_schedule_v196` rejects 50% `may_transient` refusal rate under `min_availability=0.90` and accepts 95% served. |
| 4 | Overlapping memory-mapping accounting | **Verified** | Order-independent forward == reversed: overlapping `[0,1024)` + `[512,1536)` → **`owner=1,536 B`**, **`span=1,536 B`**; nested `[0,1024)` + `[256,768)` → **`owner=1,024 B`**, **`span=1,024 B`**. |
| 5 | Returned `doc_id` rank instability (`1,000` rotations) | **Verified** | `1e-06`: `0` order flips / `0` set changes; `1e-07`: `0` / `0` (lowest-ID tie-break protects ties); `1e-08`: **`4` order flips / `0` set changes**. |
| 6 | Frozen dormant-retrieval utility break-even `w* = V_D / V_A` | **Verified** | `p=9` beats `active_only_10_0` when `w* > 0.00169` on disjoint Quora (`522,931` docs) and `w* > 0.08145` on SciDocs (`25,657` docs). |
| 7 | 3-stage retained-`Y` latency decomposition | **Verified** | `57,638` docs → disk/SHA **`370.9 ms`**, slice build **`21.43 ms`**, warm query **`4.003 ms`**; `100,000` docs → disk/SHA **`604.42 ms`**, slice build **`38.85 ms`**, warm query **`6.707 ms`**. |
