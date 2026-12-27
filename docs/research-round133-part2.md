# Research Round 133 (Part 2) — 120 Confirmed Crashes on `unified_staged_worker_v133` and 10,075-Record SQL/JSON Parity Check

Addresses Critical items **#1, #2, #3** from review commit `004baee` against parent `e85bbe99a60cfdbf3dc60c929de6085d65fcaf7d`.

## Summary

- **Worker:** `round133_worker.py` (`worker_sha256`: `1661c6e1e4a545aa4bf2c510e6ea814015dbfa0f06b9d934a9244a655a200bff`).
- **Script:** `research_round133_part2.py` (`OPENBLAS_NUM_THREADS=2`, `125.53s`, `script_sha256`: `7c216edfe534ffee14a98bc133ff49712029fbc5494dc9e0144c0121445cf53c`).
- **Artifact:** `runs_v3/research_round133_part2/results.json` (`SHA-256: 2fbfe0d0c4956d3796e9b03ee61fb01b3bfad8b91f7194488985d23d1cd16134`, `MANIFEST.sha256`: `results.json: OK`).

## #1 & #2 · Critical · 120 confirmed crashes directly on `unified_staged_worker_v133`

Ready-flag handshake ensures writer 1 (`p0`, fact 0) enters the exact cut before writer 2 (`p1`, fact 1) actively contends behind the lock, exits `73`, followed by double retry of `p0` and full SQL + JSON + memory + index verification:

| Cut | Actual crashes | Passed | `ok` |
|---|---:|---:|---|
| `after_stage_saved` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_mem_replace` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_idx_save` | **`30 / 30`** | **`30 / 30`** | **`True`** |
| `after_journal` | **`30 / 30`** | **`30 / 30`** | **`True`** |

- **`total_actual_crashes`: `120 / 120`**, **`ok`: `True`** (every run reconciled to `ver=2, jnl=2, pending_apply=0, fact0=0.30, fact1=0.30` in both `mem` and `idx`).

## #3 · Critical · Full seed `132400` repeat (`10,000` sessions, `10,075` SQL records)

Every SQL column (`fid`, `vid`, `version`, `doc_id`, `payload_hash`) verified against JSON `record_json` after independent reload:

- `sessions`: **`10,000`**
- **`total_sql_records`: `10,075`**
- **`sql_json_mismatches`: `0 / 10,075`**
- `strict_improvements`: **`10,000 / 10,000`**
- `breakeven_accepts`: **`75`**
- `strict_harm_accepts`: **`0 / 10,000`**
- `defers`: **`6`**
- `non_imp_sessions`: **`75 / 10,000`** (`one_sided_95_upper = 0.0091 <= 0.05`)
- `ok`: **`True`**

## Remaining open items

- Cross-platform Windows replay of `round133_worker.py` (`#1–#5`).
- `#6` High: End-to-end retrieval under genuine bounded physical cache pressure (backing-store hard faults).
