# Research Round 156 (Part 5) — Hard-Exit Barrier Races, Bounded Reader Unavailability & 3-Domain Consolidation

Completes the final 4 items (`#3`, `#4`, `#6`, `#12`) of review **`10c511e`** (parent commit **`327579bd6ebf22bbba6a1610e87b892108605c07`**). **All `15 / 15` Round 156 overnight investigations are now executed, verified (`all_ok: true`), and pushed.**

## Artifacts & Verification
- **Worker:** `round156_worker.py` (SHA-256: `439d9c58e7b77cc797b9cb928220699e1f3f0a6fc5f851f944cdd826396fe3fd`)
- **Script:** `research_round156_part5.py` (SHA-256: `e7137514f70eff7fb24bcc76a837e9806c5b720de8c2b29da8d6aa664cd900cc`)
- **Results:** `runs_v3/research_round156_part5/results.json` (SHA-256: `a8542422ecd25754fd44efdf3f887dff025aba85e2c05b8053d698bdc96d0679`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `2.54 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary
- **`#3` (Critical) — Hard-exit barrier races (`os.fork` + `os._exit(73)` → `Barrier(3)` reader/retry/writer):**
  - **`30 / 30` passed** (`10` seeds × `3` boundaries: `after_recon_mem`, `after_recon_idx`, `after_recon_journal`) — strict **unsorted** `[1, 2, 3, 4]`, `pending_intents = 0`, `top1_score = 0.125`. (`17` transient fail-closed reader refusals, `0` incorrect reads.)
- **`#4` (Critical) — Bounded reader unavailability (`{0, 5, 25, 100} ms` delays):**
  - Immediate pre-reconciliation reads **always refused** (`0` unverified rows served); `100%` recovered to `fact 0 = 0.125` after reconciliation across all 4 delays.
- **`#6` & `#12` (High) — 3-domain real-corpus consolidation:**
  - **SciFact:** `5,183` docs, `1,109` queries (`300` test), `INT8` `300/300` exact top-5, `nDCG@10 = 0.6451`, `Recall@10 = 0.7833`.
  - **NFCorpus:** `3,633` docs, `3,237` queries (`323` test), `INT8` `323/323` exact top-5, `nDCG@10 = 0.3173`, `Recall@10 = 0.1550`.
  - **FiQA + TREC-COVID (`100k`):** `100,000` distinct docs, `1,000` held-out queries, `INT8` `10,000/10,000` exact top-10, `nDCG@10 = 0.3777`, `Recall@10 = 0.4521`, `"no_break_even"` switching to `INT4`.
