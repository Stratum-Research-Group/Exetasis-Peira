# Research Round 243

- **Review baseline:** `44c4d5b` (independent native Windows review of Round 242 through `46acb55`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — Hierarchical Routing Sensitivity & Genuine Financial Parity Oracle (`#1`, `#2`, `#3`, `research_round243_part1_routing_and_oracle.py`)

- **Script:** `research_round243_part1_routing_and_oracle.py`
- **Results:** `runs_v3/research_round243_part1_routing_and_oracle/results.json` (`sha256=5b1f8e71fe27db2ba3a9086822dd258f9bd0b6e6ad041bf98f174d1cbf234191`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`#1/#2` Hierarchical routing sensitivity (closes review `44c4d5b` finding):**
  - `_route_and_rerank` gathers candidates **strictly from `sel_c`** (no discarded centroid selection!).
  - Shuffled 16 centroids (4 tied winners + 12 lower-score decoys) + 51-way tied winning docs + 24 decoys in physical SQ4-residual inverted lists:
    - Positive check: **`100/100`** exact ordered global-ID matches.
    - Negative control (`force_empty_sel=True`, replacing `sel_c` with `[]`): **`0` docs returned**, **`0/100`** matches (fails as required!).
- **`#3` Genuine financial parity oracle:**
  - Independently inspects `led.db.reservations` (`decision_id`, `family_alpha`, `payload_hash`), `stg.db` (`store_meta`, `proposals`, `pending_ckpt_intents`, `pending_op_digests_json`, receipt ledgers), `pub.db.publications`, and physical `idx.npz` SHA-256.
  - Positive check passed after 2 serial writes + 2 identical retries (exact reservation count & total charged).
  - Negative controls **both rejected**: (a) synthetic extra reservation row `p0_dup` (`alloc_j=99`) in `led.db.reservations` (`reservation_ops_mismatch`), (b) synthetic duplicate receipt `p0_dup` in `stg.db.op_receipt_ledger_json` (`receipt_ledger_divergence`).

## Part 2 — Effective Dimensionality Mechanism Ablation (`#13`, `research_round243_part2_dproxy_mechanism.py`)

- **Script:** `research_round243_part2_dproxy_mechanism.py`
- **Results:** `runs_v3/research_round243_part2_dproxy_mechanism/results.json` (`sha256=67cb43375542fd32c88f73b09f56d94decf7c15e4a0ce6ba78b728c20a90d121`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Mechanistic finding across all 36 pairs (9 corpora × 4 encoders):**
  - **`inv_mu_sq = 1/μ²` (inverse anisotropy)** — NOT `inv_sigma_sq = 1/σ²` — drives the `d_proxy` correlation:
    - `inv_mu_sq`: `r_pooled=+0.5550`, **`r_within_corpus=+0.6765`**, `r_within_encoder=+0.5230`
    - `d_proxy = 1/(μ²+σ²)`: `r_pooled=+0.4980`, `r_within_corpus=+0.5890`, `r_within_encoder=+0.5025`
    - `abs_kurtosis`: `r_pooled=+0.3762`, `r_within_corpus=+0.4965`, `r_within_encoder=+0.3165`
    - `anisotropy_frac = μ²/(μ²+σ²)`: `r_pooled=-0.3901`, `r_within_corpus=-0.4612`, `r_within_encoder=-0.4709`
    - `inv_sigma_sq = 1/σ²`: `r_pooled=-0.1006`, `r_within_corpus=-0.1543`, `r_within_encoder=-0.0769`
  - **Interaction matters:** `d_proxy` alone scores `LOCO=0.037628` / `LOEO=0.038610`; **combining `(g1, g2, d_proxy)`** drops to **`LOCO=0.034041` / `LOEO=0.031487`** (beating both `always_gaussian=0.037484` and `always_mbcf=0.034283`).
  - **Physical interpretation:** Isotropic embeddings (`μ ≈ 0`, large `1/μ²`) exhibit non-Gaussian upper tails where MB-CF excels; anisotropic embeddings (`μ` large, shifted cone) behave nearly Gaussian.

## Part 3 — Concurrent Dual-Store 64k Lifecycle with Complete Snapshot Provenance (`#4`, `#5`, `research_round243_part3_concurrent_64k.py`)

- **Script:** `research_round243_part3_concurrent_64k.py`
- **Results:** `runs_v3/research_round243_part3_concurrent_64k/results.json` (`sha256=50f21e5ee28cf07b13279909cae3a374aaf9ec1dd9d51964d566d231b8b08d44`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Two independent stores (`st-A`, `st-B`) executed **concurrently** (`Barrier(2)`, `ThreadPoolExecutor(2)`, `32,000` reqs/store = **`64,000`** total, `0.804 s`) with overlapping doc IDs `0..63` and distinct top-1 winners (`st-A`=`5`, `st-B`=`50`).
- Every response carried `{store_id, ckpt_version, journal_len, auth_rev, ordered_doc_ids}`: **`0`** disclosures, **`0`** cross-store substitutions, **`0`** provenance errors; both stores ended at `ckpt_version=4`, `reservations=4`, `op_ledger == op_receipt_ledger`, `pending_digests=0`.

## Part 4 — Two-Sided Dirty Transaction Crash Recovery (`#8`, `research_round243_part4_twosided_dirty_crash.py`)

- **Script:** `research_round243_part4_twosided_dirty_crash.py`
- **Results:** `runs_v3/research_round243_part4_twosided_dirty_crash/results.json` (`sha256=197f0607bf3bbc6f4b8df0f3356ce7119f063403d0a57df4c0206186ca4b4c61`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **`before_commit` (`os._exit(77)`):** uncommitted receipt-ledger writes rolled back atomically (`keys=[]`), then 2× recovery (`rec1_mutated=True`, `rec2_noop=True`) and 2× idempotent retry of `p0` → `op_ledger == op_receipt_ledger == ['p0']`, `reservations=1`.
- **`after_commit` (`os._exit(78)`):** durable commit survived (`keys=['p0']`), then 2× recovery (`rec1_noop=True`, `rec2_noop=True`) and 2× idempotent retry of `p0` → `op_ledger == op_receipt_ledger == ['p0']`, `reservations=1`.

## Part 5 — Double-Held-Out & Chronological Transfer EVT Validation (`#12`, `#14`, `research_round243_part5_double_holdout_evt.py`)

- **Script:** `research_round243_part5_double_holdout_evt.py`
- **Results:** `runs_v3/research_round243_part5_double_holdout_evt/results.json` (`sha256=48878a694e5ccf64e3135e87e11f24f359da4cdc65a9c4cc54ef9491dae15055`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Reproduces review `44c4d5b` exactly:**
  - Double-held-out `ridge_g1_g2_dproxy`: `0.034802` (`55.6%` acc; `always_mbcf=0.034283`, `always_gaussian=0.037484`, `oracle=0.028541`).
  - Chronological `ridge_g1_g2_dproxy` (orig 5 → new 4): `0.035614` (`11/16`), refit-boot vs Gaussian `CI95=[-0.015003, +0.002369]`.
- **New Part 2 hypothesis test (`inv_mu_sq = 1/μ²` replacing `d_proxy`):**
  - Chronological **`ridge_g1_g2_inv_mu_sq`**: **`0.034453` (`12/16`, `75.0%`)**, beating both `always_gaussian` (`0.040293`) and `always_mbcf` (`0.038666`), with refit-inside-bootstrap **`CI95=[-0.016105, 0.000000]`** vs Gaussian.
  - Double-held-out `ridge_g1_g2_inv_mu_sq`: `0.034888` (`55.6%` acc — slightly trails `always_mbcf=0.034283`).

## Open Gates
- Independent native Windows confirmation of Round 243 Parts 1–5 and prior open Windows deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
