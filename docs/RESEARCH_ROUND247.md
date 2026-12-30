# Research Round 247

- **Review baseline:** `0f7c539` (independent native Windows review of Round 246 through `5ea26b9`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 26-Control Strict Validation Suite (`#1`–`#7`, `research_round247_phaseA_26controls.py`)

- **Script:** `research_round247_phaseA_26controls.py`
- **Results:** `runs_v3/research_round247_phaseA_26controls/results.json` (`sha256=b1f4b42fa1d471a5480550d1215b189758cbf4e33d921c8aa05805f6751fa496`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Positive control:** accepted (`ok=True`).
- **Negative controls:** **`26/26` rejected** (`12/12` metadata + `14/14` storage):
  - `12` malformed metadata controls (`True`, `1.0`, `-1`, `"1"` × `ckpt_version`, `journal_len`, `auth_rev`)
  - `8` prior financial/storage controls (`+0.001` bump, extra reservation, missing `p1`, wrong session, same-total swap, deleted pub gen 2, changed res `payload_hash`, emptied both receipt ledgers)
  - **`6` new review `0f7c539` controls (ALL rejected):**
    1. Deleted proposal `p1` (`proposal_set_mismatch`)
    2. Both receipt copies changed to `ckpt_version=99` (`receipt_gen_mismatch`)
    3. Both receipt copies changed `op_sha` (`receipt_op_sha_mismatch`)
    4. Publication `fid` changed to `99` (`journal_fact_id_mismatch`)
    5. Journal `version` changed to `2.5` (`invalid_journal_version_type`)
    6. Reservation `family_alpha` changed to textual `'NaN'` (`nonfinite_or_nonnumeric_charge`)

## Part 2 — Universal Routing-Law Validation: `τ = 2.5 · σ_cos` (`#14`, `research_round247_part2_universal_tau_law.py`)

- **Script:** `research_round247_part2_universal_tau_law.py`
- **Results:** `runs_v3/research_round247_part2_universal_tau_law/results.json` (`sha256=7d7812ffeb492f76d3338f137753398eca16c37249501cab3c68534c58855041`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Zero-parameter `τ = 2.5 · σ_cos` strictly saves bytes vs hardcoded `τ = 0.30` on **`6/6`** anisotropic encoder–corpus pairs (`bge-small`, `e5-small`, 768-d `bge-base` × `nfcorpus`/`scifact`) while holding **`99.62%–100.12%`** `nDCG@10` retention:
  - `e5_small` `nfcorpus` (`τ=0.0633`): `0.776 MB` (`100.12%` ret) vs `0.30` `0.788 MB` (`100.14%`) vs `p40` `0.547 MB` (`95.68%`).
  - `e5_small` `scifact` (`τ=0.0596`): `0.942 MB` (`99.62%` ret) vs `0.30` `0.955 MB` (`99.62%`) vs `p40` `0.625 MB` (`98.54%`).
  - `bge_base` `nfcorpus` (`τ=0.1776`): `1.607 MB` (`99.95%` ret) vs `0.30` `1.626 MB` (`100.02%`) vs `p40` `1.125 MB` (`97.69%`).
  - `bge_base` `scifact` (`τ=0.1570`): **`1.710 MB` (`-8.8%`, `100.00%` ret)** vs `0.30` `1.874 MB` (`100.00%`) vs `p40` `1.236 MB` (`99.57%`).

## Part 3 — Individual FiQA Routing Rescue Verification (`#11`, `research_round247_part3_fiqa_rescue_verify.py`)

- **Script:** `research_round247_part3_fiqa_rescue_verify.py`
- **Results:** `runs_v3/research_round247_part3_fiqa_rescue_verify/results.json` (`sha256=d02e97e63e068d4c9b8c3addb64005e736b1d2dc2646dca8c6063bd4e75f1122`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Moving `p_min` from `8` → `25` across all `324` held-out `fiqa` queries: **`gains=1, losses=0`** (**zero new regressions!**).
  - **`qid=10812`:** **rescued** (`0.3904 → 0.5856`, **`+0.195190`**, matching `fixed_p36`).
  - `qid=2076`: unchanged (`0.6131 → 0.6131`).
  - Both big adaptive wins (`8271`: `0.6131`, `7178`: `0.5000`) fully preserved.

## Open Gates
- Independent native Windows confirmation of Round 247 Parts 1–3 + prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
