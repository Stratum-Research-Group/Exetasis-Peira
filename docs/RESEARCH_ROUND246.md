# Research Round 246

- **Review baseline:** `75ff9c0` (independent native Windows review of Rounds 244–245 through `68fa3ab`)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Strict Metadata Types & Complete Financial/Journal Binding (`#1`, `#2`, `#3`, `research_round246_phaseA_strict_oracles.py`)

- **Script:** `research_round246_phaseA_strict_oracles.py`
- **Results:** `runs_v3/research_round246_phaseA_strict_oracles/results.json` (`sha256=798dbdde209259ad3d66a40b595a1a19cd91deab09de786444b965fc8f72bf60`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Finding B (`#1`) Strict metadata types:** Requires `type(v) is int and v >= 0` across `ckpt_version`, `journal_len`, and `auth_rev`. Positive passed; **`12/12` malformed controls rejected** (`True`, `1.0`, `-1`, `"1"` × 3 fields).
- **Finding A (`#2`, `#3`) Complete financial + journal + receipt binding:** Independently verifies `led.db.reservations` (session, op set, analytical α-spending $\alpha_j = 0.05/(j(j+1))$, `payload_hash`), `stg.db` (`proposals` status & hash, `ckpt_version`, `ckpt_sha256`, **both** `op_ledger_json` and `op_receipt_ledger_json` matching expected op set), and `pub.db.publications` (contiguous `[1..len(ops)]`, op order, `payload_hash` parity). Positive passed; **`8/8` negative controls rejected**, including all 3 new review `75ff9c0` controls:
  - Deleted publication generation 2 (`journal_versions_mismatch`)
  - Changed reservation `payload_hash` (`payload_hash_mismatch`)
  - Emptied both receipt ledgers (`op_ledger_keys_mismatch`, `receipt_ledger_keys_mismatch`)

## Part 2 — Tie-Aware Nested EVT Model Selection (`#14`, `research_round246_part2_tieaware_nested_evt.py`)

- **Script:** `research_round246_part2_tieaware_nested_evt.py`
- **Results:** `runs_v3/research_round246_part2_tieaware_nested_evt/results.json` (`sha256=c782485ec8cb686b6492c5bc1229aa7f472f1c7e47c96626647002fb40b6c2c4`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Evaluates `forward`, `reversed`, and `parsimony` tie rules across `LOCO`, `LOEO`, and `DHO` (**exact reproduction of review `75ff9c0`**):
  - **`LOCO` (`2/9` inner ties):** 100% tie-invariant (`0.036408`, `17/36` under all 3 rules).
  - **`LOEO` (`2/4` inner ties):** 100% tie-invariant (**`0.031487`, `22/36`** under all 3 rules).
  - **`DHO` (`17/36` inner ties):** `forward=0.035379 (17/36)`, `reversed=0.035752 (16/36)`, `parsimony=0.035752 (16/36)`.

## Part 3 — Per-Query Failure Decomposition on `fiqa` (`#10`, `research_round246_part3_fiqa_failure_decomp.py`)

- **Script:** `research_round246_part3_fiqa_failure_decomp.py`
- **Results:** `runs_v3/research_round246_part3_fiqa_failure_decomp/results.json` (`sha256=4f5e73810f6cafb30c3c96c50951b127ff11045325bcb430bbcf317e649591b4`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Decomposed all **`6/6`** changed held-out `fiqa` queries (`adaptive_cap80` vs `fixed_p36`):
  - **`routing` (`4/6`):** `adaptive_cap80` won `qid=8271` (`+0.613147`, `80` vs `36`) and `qid=7178` (`+0.500000`, `80` vs `36`); `fixed_p36` won `qid=10812` (`-0.195190`, `21` vs `36`) and `qid=2076` (`-0.386853`, `24` vs `36`).
  - **`sq4_or_cand` (`0/6`):** **zero** SQ4 quantization or `C=50` candidate losses.
  - **`rerank` (`2/6`):** `qid=6554` (`-0.008851`, `54` vs `36`) and `qid=7590` (`-0.268800`, `80` vs `36`) — extra non-relevant docs displaced a relevant doc's rank.
- **Actionable insight:** Raising `p_min` from `8` → `25` targets both routing regressions (`21`, `24` probes) while keeping both big adaptive wins (`80` probes).

## Part 4 — `p_min=25` Routing-Rescue Ablation on `fiqa` (`research_round246_part4_pmin25_ablation.py`)

- **Script:** `research_round246_part4_pmin25_ablation.py`
- **Results:** `runs_v3/research_round246_part4_pmin25_ablation/results.json` (`sha256=12a0de8435c0bf7a89b4467ef29e7202042ecab309ef3162db598dd4db1a0e88`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Tests Part 3's hypothesis on the exact same 324 held-out `fiqa` queries:
  - `adaptive_p8_80`: `2.092 MB`, `p50=1.383 ms`, `p99=4.592 ms`, `98.87%` `nDCG@10` ret, `98.89%` overlap.
  - **`adaptive_p25_80`:** `2.308 MB`, **`p50=1.474 ms` (`1.28×` faster vs `fixed_p36`)**, `p99=4.627 ms` (`+0.035 ms` vs `p8_80`), **`99.03%` `nDCG@10` ret**, **`99.07%` overlap**.
  - `fixed_p36`: `2.158 MB`, `p50=1.892 ms`, `p99=2.580 ms`, `98.65%` `nDCG@10` ret, `98.58%` overlap.

## Part 5 — Scale-Normalized Margin `τ = 2.5 · σ_cos` on `bge-small` (`research_round246_part5_sigma_normalized_tau.py`)

- **Script:** `research_round246_part5_sigma_normalized_tau.py`
- **Results:** `runs_v3/research_round246_part5_sigma_normalized_tau/results.json` (`sha256=4fa909c308d8560a411a7891b7074c42aceaf8800ce05e1ac84d47593ac88c45`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Zero-parameter `τ = 2.5 · σ_cos` vs hardcoded `τ = 0.30` on anisotropic `BAAI/bge-small-en-v1.5` (`k=128`):
  - **`nfcorpus` (`σ=0.06639`, `τ=0.1660`):** `0.791 MB` (`-0.9%`), `p50=1.045 ms`, **`p99=1.356 ms` (`-25.0%` vs `1.809 ms`)**, **`99.81%` ret** (zero loss).
  - **`scifact` (`σ=0.06187`, `τ=0.1547`):** **`0.887 MB` (`-6.9%` vs `0.953 MB`)**, `p50=1.159 ms`, **`100.00%` ret** (zero loss).

## Open Gates
- Independent native Windows confirmation of Round 246 Parts 1–5 (`f1ecbd7` → this commit) and prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
