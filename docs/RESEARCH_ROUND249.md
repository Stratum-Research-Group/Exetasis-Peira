# Research Round 249

- **Review baseline:** `942f048` (independent Windows review of Rounds 247–248)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 31-Control Strict Validation Suite (`#1–#7`, `research_round249_phaseA_31controls.py`)

- **Script:** `research_round249_phaseA_31controls.py`
- **Results:** `runs_v3/research_round249_phaseA_31controls/results.json` (`sha256=cf9ed227260a1e8583e37656a0d6e72f41318c792677fecfe58bd34ef8927e7b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`31/31` negative controls rejected** (`12/12` metadata + `19/19` storage), positive controls accepted.
- **5 newly closed review `942f048` deficiencies:**
  1. `neg_null_receipts_both` — strict `dict`, exact key set `{"op_sha", "ckpt_version", "ckpt_sha256"}`, and type checks on both `op_ledger_json` and `op_receipt_ledger_json`.
  2. `neg_wrong_ckpt_sha_both` — per-generation `ckpt_sha256` verification against recorded pre-tamper digests plus terminal disk digest match.
  3. `neg_journal_ver_1_0` — SQLite `typeof(version)`, `typeof(fid)`, `typeof(vid)` checked directly to reject genuine stored `REAL 1.0` (fixture recreates an untyped `version` column and asserts `typeof(version) == 'real'`).
  4. `neg_journal_wrong_session` — full `publications` table scan without `WHERE session_id=?` filtering.
  5. `neg_journal_wrong_payload_hash` — cross-table `payload_hash` binding against pre-tamper expectations, plus independent `value_sha256` and `prev_event_hash → event_hash` SHA-256 chain recomputation from `"GENESIS"` using original pre-write target vectors.

## Part 2 — Fine `k_σ` Multiplier Sweep on `nfcorpus` (`#11`, `research_round249_part2_ksigma_fine.py`)

- **Script:** `research_round249_part2_ksigma_fine.py`
- **Results:** `runs_v3/research_round249_part2_ksigma_fine/results.json` (`sha256=c91c48adba8c4726256bdfc444aecd957e1ed7a75361e49945eb9f67feaf6573`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Grid: `k_σ ∈ {1.625, 1.75, 1.875, 2.0}` (`k=128, p_min=8, p_max=80, C=50`, `Δ_NI = -0.005` vs `fixed_p40`):
  - `k_σ = 1.625`: **`3/4`** (`minilm_l6` fails: `Δ=+0.00003, CI95=[-0.007454, +0.007828]`, `ni=False`)
  - **`k_σ = 1.750`:** **`4/4` NI passes** (`minilm_l6` `97.56%`, `bge_small` `99.52%`, `e5_small` `98.89%` superior, `bge_base` `99.85%` superior)
  - `k_σ = 1.875`: **`4/4`** (`3/4` strictly superior `CI95 > 0`)
  - `k_σ = 2.000`: **`4/4`** (`3/4` strictly superior `CI95 > 0`)
- **Qualification:** Review `942f048` correctly noted that Round 248 Part 4 (`k_σ = 1.5`) did not establish `2.0` as the minimum viable multiplier. On `nfcorpus`, **`k_σ = 1.75`** is the minimum passing value in the `{1.625, 1.75, 1.875, 2.0}` grid; disjoint validation (`scidocs` / `fiqa`) remains open before any universal claim.

## Open Gates
- Independent native Windows confirmation of Round 249 Phase A (`31/31`) and prior open Windows SQLite deadline/commit items (`#8–#9`).
- Disjoint zero-shot confirmation of `k_σ = 1.75` and equal-byte / encoder-aware routing (`#10`, `#12–#15`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
