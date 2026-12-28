# Research Round 157 (Part 3) — Persistent On-Disk Worker Replay & Positive Controls

Addressing review **`1324d5b`** Critical item **`#4`** (parent commit **`127c68ef92784c135fd8c08826dcb8c868bdbad0`**). Combined with Part 1 (`#1`–`#3`) and Part 2 (`#5`–`#8`), **all `8 / 8` Round 157 items from review `1324d5b` are complete and verified (`all_ok: true`).**

## Artifacts & Verification
- **Worker:** `round157_worker.py` (SHA-256: `3731d0c5bbf48634e4579217590e364f4d70d85f4015cf8fae6e7253aeba4dc2`)
- **Script:** `research_round157_part3.py` (SHA-256: `e8129e18651ac2b41e4f573a51978e6a792993b87e4335a863480777d0f31cc6`)
- **Results:** `runs_v3/research_round157_part3/results.json` (SHA-256: `22b076cb745ec40669ef618c3ca48503572989bb57510aa3e247b37edefbbd00`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.63 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary
- Executed **`20` real `unified_staged_worker_v157` operations** persisted to disk (`led.db`, `stg.db`, `pub.db`, `idx.npz`, `mem.json`) across **`5` real `os.fork()` child-process restarts** (`15` accepted, `5` rejected).
- **Clean disk parity:** `n_records = 15`, `strictly_monotonic = true` (`1..15`), `count_ok = true`, `mem_idx_ok = true`.
- **Positive control A (`dropped_publication_detected`):** **`true`** (deleted last journal row → immediately flagged!).
- **Positive control B (`tampered_value_detected`):** **`true`** (perturbed `mem[0, 0] += 0.5` → immediately flagged!).
