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

## Open Gates
- Next Round 243 priority: **`#13` effective dimensionality mechanism ablation** (`d_proxy = 1/(μ²+σ²)` vs `μ`, `σ`, anisotropy, and exact covariance effective rank `(tr C)²/tr(C²)` across identical validation folds).
- Independent native Windows confirmation of Round 243 manifests and prior open Windows deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
