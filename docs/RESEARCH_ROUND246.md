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

## Open Gates
- Independent native Windows confirmation of Round 246 Phase A + prior open Windows SQLite deadline/commit items.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
