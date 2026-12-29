# Research Round 203 — 15-Item Programme (`f566da9` Response)

- **Review baseline:** `f566da9` (`Round 202 independently reviewed`; native Windows lock, two-writer, 5/5 hard-crash recovery, 64k, 32 B dedup, and 1,200/1,200 ranking all confirmed)
- **Code baseline commit:** `5357a1bd4ebeacfc33f216124dc741dd52f59ff5`
- **Artifacts:**
  - `runs_v3/research_round203_phaseA/results.json` (`sha256=4b2dac64d20d4b1899576583f25d8073f772fe71c83d6ebd47d199cd85739d4c`) — `#1–#7`, `all_ok=True`
  - `runs_v3/research_round203_phaseB/results.json` (`sha256=524c631e6b027f05caff2acc05e88dc46a9dc74fb5856b1e1dd44e19873182b7`) — `#8–#12`, `all_ok=True`
  - `runs_v3/research_round203_phaseC/results.json` (`sha256=b0a6a6ef100679007df98997f211f4fc8a49bc43617259720541e5755e6df982`) — `#14–#15`, `all_ok=True`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Key Verified Fixes & Results

| # | Item (`f566da9`) | Status | Evidence |
|---|---|---|---|
| 1 | Independent authorization revision validation | **Resolved** | Independent writer-recorded `{(gen, mv, exact_ar): oracle}` allowlist (never passes `exp_exact_ar=int(gar)`): spoofed **`gar + 1000` rejected** (`spoof_plus_1000_rejected=True`). |
| 2 | Genuine two-store provenance | **Verified** | `store-B` substituted against `store-A` allowlist rejected (`cross_store_rejected=True`). |
| 4 | Integrated 64,000-request dynamic lifecycle | **Verified** | Live `mv=1→2` + `doc 2` revocation against independent allowlist: **`64,000/64,000`** served, **`err=0`**. |
| 5, 7 | Missing meta vs init + bounded lock wait | **Verified** | Corrupt meta fails closed (`mutated=False`); `write_sidecar_xproc_v203` waits cleanly while cross-process lock is held. |
| 8 | Unified weak-ref lock lifetime | **Resolved** | `write_sidecar_xproc_v203` uses `_get_path_lock_v202` (`weakref.WeakValueDictionary`): **`0`** retained entries after `1,000` writes. |
| 10 | Eliminate redundant full-matrix FP64 conversion | **Resolved** | `rerank_selective_fp64_v203` converts only `k+1` rows on interior near-ties: **`25.154 ms` (`v202`) → `4.795 ms` (`v203`)** (**`5.25×`** speedup!). |
| 11 | Global `doc_id` ties under sparse eligibility | **Resolved** | `rerank_selective_fp64_eligible_v203` pre-orders eligible positions by global `doc_id`: returns exact **`[10, 20, 30]`**. |
| 12 | Randomized matched selection benchmark | **Verified** | `v203 = 4.603 ms` vs `ap64 = 6.230 ms` (**`1.35×`**). |
| 14 | Paired reduced vs full Quora delta (`p=9`) | **Verified** | `ΔnDCG=0.1101`, `Δdor=0.1361`, `Δub95=0.00713` (`50k → 523k`). |
| 15 | Dual-channel `v203` vs tie-safe `argpart-FP64` | **Verified** | `57,638`: **`0` mm**, `4.176 ms` vs `5.867 ms` (**`1.40×`**); `100,000`: **`0` mm**, `6.764 ms` vs `9.344 ms` (**`1.38×`**). |

## Part 4 — `#6` Linux 5-Boundary `SIGKILL` Hard-Crash Recovery

- **Artifact:** `runs_v3/research_round203_part4/results.json` (`sha256=72c082b281d77c160a8fcd0ce3c50de5393e019588c61249b3ae526d5e103a74`), verified via `MANIFEST.sha256`
- **Script:** `research_round203_part4.py`
- **Result:** **`5/5`** real `SIGKILL` boundaries (`ec=-9`) left strictly valid JSON (`ver=1` pre-replace, `ver=2` post-replace), recovered cleanly to `ver=2`, and confirmed duplicate recovery is an idempotent noop (`dup_noop=True`).

