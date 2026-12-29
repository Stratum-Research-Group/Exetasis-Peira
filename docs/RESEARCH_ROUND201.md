# Research Round 201 — 15-Item Programme (`bbb41d9` Response)

- **Review baseline:** `bbb41d9` (`Round 200 independently reviewed`)
- **Code baseline commit:** `39c44fddd5b1c4f88f30a418bb0e057fa0abee74`
- **Artifacts:**
  - `runs_v3/research_round201_phase1/results.json` (`sha256=7015bcc153b36b4ac0124a4a61837e0e69b44593ec05153c9793f3fe7486a260`) — `#1–#7`, `all_ok=True`
  - `runs_v3/research_round201_phase2/results.json` (`sha256=d1c47397f7cbfe25deeb4061fbd38f8a275df7148ef034f0d8f532c7c26925bb`) — `#8–#11`, `all_ok=True`
  - `runs_v3/research_round201_phase3/results.json` (`sha256=d24f2ccf38aea0b7f0866d2fccd3e01c2d189d1ae3c0dfabff22c4b7293a8ff4`) — `#12–#15`, `all_ok=True`
- **Preregistration:** `runs_v3/research_round201_phase3/prereg_utility.json` (`sha256=5b6cacd1ad3a...`)
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 15 Round 201 Investigations

| # | Investigation | Phase | Status | Key Verified Evidence |
|---|---|---|---|---|
| 1 | Cross-process publication serialization | P1 | **Resolved** | `write_sidecar_xproc_v201` (`fcntl.flock` POSIX / `msvcrt.locking` Windows): real 2-process `multiprocessing` test blocks stale `gen=2` (`skipped_stale=True`), keeps disk at **`gen=3`**. |
| 2 | Unreadable metadata recovery | P1 | **Resolved** | Corrupt `.meta.json` (`"{corrupt"`) returns `unreadable_existing_meta` with **`mutated=False`**. |
| 3 | Equal-version publication integrity | P1 | **Resolved** | Same version + identical SHA → `idempotent_noop=True`; conflicting SHA → `equal_version_conflict`; `bool`/`float`/`-1` → `invalid_ckpt_version`. |
| 4 | Interrupted publication recovery | P1 | **Resolved** | Simulated crash + single retry recovers cleanly at `gen=2`; duplicate retry is idempotent noop. |
| 5 | Independent store provenance | P1 | **Verified** | Cross-store `store-A` → `store-B` substitution rejected. |
| 6 | Frozen availability schedules | P1 | **Resolved** | `evaluate_frozen_schedule_v201` rejects empty & incomplete schedules; enforces 100% stable, ≥90% transition. |
| 7 | Integrated concurrent lifecycle | P1 | **Verified** | **`64,000/64,000`** requests served, **`avail=1.0`**, **`err=0`**. |
| 8 | Exact overlapping touched-byte accounting | P2 | **Resolved** | `unique_touched_bytes_2d_v201`: `a[::2]+a[1::2]` → **`1,024 B`**; `a[::2]+a[::4]` → **`512 B`** (vs naive `768 B`). |
| 9 | Memory retention under 10,000 lifetimes | P2 | **Verified** | `retained_entries_samples=[0, 0, 0, 0]`. |
| 10 | Numerical rank-boundary risk | P2 | **Verified** | **`0/1,000`** order & set mismatches on all available unique queries in `real_100k_fiqa_tcov_minilm.npz`, **`ub95=0.002991`** (0.299%). |
| 11 | Selective FP64 precision fallback | P2 | **Verified** | `tau=1e-5` triggers FP64 on only **`0.2%`** of queries; `tau=1e-4` on **`3.5%`** (0 residual mismatches). |
| 12 | Preregistered utility policy | P3 | **Frozen** | `prereg_utility.json` frozen before eval (`p=9`, `w_adopt=0.10`, `max_ub95=0.05`). |
| 13 | Untouched Quora `[4000:6000]` holdout | P3 | **Verified** | `2,000` disjoint queries (`overlap=0`, `50k` docs): **`ΔU=+0.09604`**, **`max_ub95=0.00345`** (passes prereg!). |
| 14 | Complete timed-response validation | P3 | **Resolved** | Rejects wrong `revs`, swapped channels, AND bad `auth_rev` even with identical doc IDs. |
| 15 | Isolated retained-`Y` economics | P3 | **Verified** | Full oracle-validated 3-arm: `57,638` → `423.96 / 24.91 / 4.336 ms` (**`17.02×`** Y × **`5.74×`** slice); `100,000` → `720.96 / 47.47 / 7.532 ms` (**`15.19×`** Y × **`6.30×`** slice). |

## Part 4 — High-Power 3,000-Query `#10/#11` Expansion (`quora[6000:9000]`)

- **Artifact:** `runs_v3/research_round201_part4/results.json` (`sha256=1279a818fbeb6a84609b08532673b386963a69e7ba906a39a4ce0f9eb1459b76`), verified via `MANIFEST.sha256`
- **Script:** `research_round201_part4.py` (`3,000` disjoint Quora queries `[6000:9000]` × `57,638` real MiniLM docs, `qid_overlap=0`)
- **Results:**
  - **`set_mismatches = 0 / 3,000`** → **`ub95_set = 0.000998`** (**`0.0998%`**)
  - **`order_mismatches = 1 / 3,000`** → **`ub95_ord = 0.001580`** (`0.158%`)
  - **Key `#11` insight:** The 1 order mismatch was **not** caught by the rank-10/11 boundary gap trigger (`residual_mismatches=1` even at `tau=1e-3`), proving selective FP64 reranking must check **all adjacent gaps `min_{j=1..10} (s_j - s_{j+1})`**, not only `s_10 - s_11`.

## Part 5 — Remaining Quora Holdout `[9000:10000]` & Combined `5,000`-Query Bounds

- **Artifact:** `runs_v3/research_round201_part5/results.json` (`sha256=0f1fc1d5d436f20571b9731fcbfa228dedd57efeac99b1f0f38f313e49bd5ca6`), verified via `MANIFEST.sha256`
- **Script:** `research_round201_part5.py` (`quora[9000:10000]`, `1,000` remaining untouched queries, `qid_overlap=0`)
- **Results:**
  - `quora[9000:10000]`: **`0/1,000`** order mismatches, **`0/1,000`** set mismatches (`ub95=0.002991`).
  - `all_adjacent_10` trigger overhead at `tau=1e-5`: only **`1.4%`** of queries routed to FP64 (vs `0.4%` cutoff-only).
  - **Combined `5,000` real queries** (Phase 2 `1,000` + Part 4 `3,000` + Part 5 `1,000`): **`0/5,000`** set mismatches (**`ub95_set=0.000599`**), **`1/5,000`** order mismatches (**`ub95_ord=0.000949`** — **`<0.10%`!**).

## Part 6 — Implemented Selective FP64 Reranker (`rerank_selective_fp64_v201`)

- **Artifact:** `runs_v3/research_round201_part6/results.json` (`sha256=6a44a51d8f862c5458eb84f52a21b523c30b8382f61842452d82705ffd9bc758`), verified via `MANIFEST.sha256`
- **Script:** `research_round201_part6.py`
- **Interior rank 2/3 near-tie control (`delta=1e-7`):** Triggered `fp64_cand` and returned exact `[0, 1, 2]` (`ok=True`).
- **Real `57,638`-doc benchmark (`200` queries, `tau=1e-5`):**
  - `modes = {'fp32': 198, 'fp64_cand': 2, 'fp64_full': 0}` (**1.0%** FP64 fallback rate)
  - **`mismatches_vs_fp64 = 0 / 200`**
  - Median latency: **`selective_fp64 = 4.025 ms`** (uses `np.argpartition` top-11) vs `fp32` full sort `7.657 ms` vs `full_fp64` **`9.173 ms`** (**`2.28×`** faster than full FP64).

## Part 7 — Dual-Channel 7+3 Selective FP64 at `57,638` & `100,000` Docs

- **Artifact:** `runs_v3/research_round201_part7/results.json` (`sha256=83c7cb88993c42cf1d692bbe42753a55200a386350b2091685ed58e34b3a86d1`), verified via `MANIFEST.sha256`
- **Script:** `research_round201_part7.py` (`100` real queries/scale, exact FP64 merge on the 10 winning candidates)
- **`57,638` docs:** **`0/100`** mismatches vs full FP64, **`p50=3.860 ms`**, **`p99=4.923 ms`** vs full FP64 `8.590 ms` (**`2.23×`** speedup).
- **`100,000` docs:** **`0/100`** mismatches vs full FP64, **`p50=6.868 ms`**, **`p99=8.425 ms`** vs full FP64 `15.509 ms` (**`2.26×`** speedup); dormant channel naturally exercised all 3 modes (`fp32: 97`, `fp64_cand: 2`, `fp64_full: 1`).




