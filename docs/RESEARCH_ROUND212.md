# Round 212 Research Results (Review Baseline `e4f1405`)

- **Base commit:** `182332a50b7af0392d87e66599baa03afcc47182`
- **Review baseline:** `e4f1405` (Rounds 210–211 independently reviewed + 15 Round 212 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 213 review.
- **Frozen shared worker:** `round212_worker.py` (`sha256=885aafe56246ea46619440b60490e04af51a6be996f8ddbf130d8d243c2f5e12`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `e4f1405` Results

- Confirmed all **5** Round 210–211 commits, manifests, and frozen worker hashes; **60/60** native Windows unit tests; mixed-generation snapshot resolved; cross-store substitution passed; ordinary idempotent replay passed; 8-process Windows publication race passed; non-commit sidecar advancement resolved.

## Phase A — Priority Fixes `#1–#6`, `#9`, `#12` (`research_round212_phaseA.py`, `0.043s`)

- **Script:** `research_round212_phaseA.py` (`sha256=cd9bb443815fef4399e170ce6de6e42411eac472d520df798a3b2e74118c5b93`)
- **Results:** `runs_v3/research_round212_phaseA/results.json` (`sha256=aacded4ace320ee878abf931e0ee1e08b0e035e4964db54109f5d90fb93f8a63`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`e4f1405`) | Fix in `round212_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1–#6` Successful reads after incomplete publication | `query_coherent_snapshot_v212` refuses reads whenever `pending_ckpt_intents` is non-empty; `recover_and_reconcile_v212` reconciles verified intent, marks proposal `committed`, and clears intent table | Blocked: `incomplete_publication_pending_intent`; `rec1_recovered=true`, `rec2_noop=true`, `served_after_recovery=true` |
| `#9` Response schema gaps | `validate_response_schema_v212` enforces `^[0-9a-f]{64}$` `ckpt_sha256`, non-blank `store_id`, `reason is None` on served, strict non-bool ints, exact keys | All 5 negative controls rejected, valid response accepted (`ok=true`) |
| `#12` Cached-norm FP32 interior ordering swap (`[0,1,2,3,...]` vs `[0,1,3,2,...]`) | `rerank_cached_norms_v212` checks **both** boundary membership (`min_top_lo > max_other_hi`) **and** every interior adjacent pair (`s32[a] - s32[b] > E[a] + E[b]`) | `mode="fp64_cand"`, `converted_rows=10`, **`top10=[0, 1, 3, 2, 4, 5, 6, 7, 8, 9]`**, `match_fp64=true` |

## Phase B — Dynamic 64k Lifecycle, Interior-Safe Higham & Memory (`research_round212_phaseB.py`, `46.584s`)

- **Script:** `research_round212_phaseB.py` (`sha256=a4ac5a180835a34d063feaaf7d739436ba36feb0f16966337251688986d07dd2`)
- **Results:** `runs_v3/research_round212_phaseB/results.json` (`sha256=32867e967f516c29861e19f0c7ace283b84f13721fd9e49229b5ab65f5298ba3`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#10` Genuine dynamic 64,000-request lifecycle (`mv 1→2` rotation + mid-run doc `2` revocation):** **`served_or_transient=64000`**, **`errors=0`**, **`disclosures=0`**, `ok=true`.
- **`#12` Interior-safe cached-norm Higham bound (`57,638` docs, `n_queries=30`):** **`mismatches=0`**, **`median_ms=4.773`**, `mean_rows_converted=0.4`, `ok=true`.
- **`#11` Lock lifetime reclamation (`1,000` lifetimes):** **`retained=0`**, **`rss_delta_kb=0`**, `ok=true`.

## Part 3 — High-Power Untouched External BEIR Confirmation (`climate-fever`, `87.081s`)

- **Script:** `research_round212_part3.py` (`sha256=45523fa3fee5a9b0770577000f7ac26a688c846dc118fe0715007023a928f635`)
- **Prereg (anchored BEFORE download):** `runs_v3/research_round212_part3/prereg_round212_climate_fever.json` (`sha256=dff46b8e65eb05e891b8818b2d749df425726d285cac5dd98f535249de364127`, `MANIFEST.sha256: OK`)
- **Results:** `runs_v3/research_round212_part3/results.json` (`sha256=fd11b887a917c4354dd2d9270e261762949a9c2b5bd981b63411dec3a5c76cc5`, `MANIFEST.sha256: OK`)
- **Dataset:** `climate-fever` (`50,000` docs, **`n_queries=1,535`**, **`mean_base_ok=974.0`** — nearly `2×` the `>= 500` target; **`total_overlap=0`** against all 8 prior BEIR collections).
- **Gate verdict:** **`pass_5pct_gate=true`**, **`pass_1pct_gate=false`** — `p9_merged` is the **only** policy clearing the preregistered 5% active-loss ceiling:
  - `active_only_10_0`: `act=0.68498`, `dor=0.00000`, `ndcg=0.27402`, `ub95=0.00359`
  - `global_p0`: `act=0.62421`, `dor=0.48903`, `ndcg=0.35506`, `max_losses=112`, `ub95=0.13638`
  - `p7_merged`: `act=0.64142`, `dor=0.45042`, `ndcg=0.35141`, `max_losses=71`, `ub95=0.09648`
  - `p8_merged`: `act=0.65565`, `dor=0.39644`, `ndcg=0.34560`, `max_losses=48`, `ub95=0.07280`
  - **`p9_merged`:** `act=0.66878`, **`dor=0.29102`**, **`ndcg=0.33255`**, `max_losses=30`, **`ub95=0.04859`**, **`ΔU(w=0.10)=+0.01290`**

## Verification & Open Gates

- **Shared worker consistency:** All **3** Round 212 manifests (`phaseA`, `phaseB`, `part3`) report exact `worker_sha256=885aafe56246ea46619440b60490e04af51a6be996f8ddbf130d8d243c2f5e12`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.538s`).
- **Open gates:**
  - Full 500-trial crash matrix exercising the *actual* staged worker end-to-end (`#7`) and native Windows confirmation of `round212_worker.py` remain open for independent Round 213 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
