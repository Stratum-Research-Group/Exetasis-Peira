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

## Open Gates
- Independent native Windows confirmation of Round 246 Parts 1–2 + prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
