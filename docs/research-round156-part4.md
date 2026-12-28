# Research Round 156 (Part 4) — 10k Journal Replay Parity, Selective Forgetting & 100k Shadow Soak

Addressing review **`10c511e`** Critical `#5` and Advanced items `#14`–`#15` (parent commit **`ecdf877af2d9ce983155ed50f9da6472b22f7589`**).

## Artifacts & Verification
- **Script:** `research_round156_part4.py` (SHA-256: `6efe5aab19af876094a9f62c5ec2eef681d54f191203f0f37c0e84a3894d22af`)
- **Results:** `runs_v3/research_round156_part4/results.json` (SHA-256: `82a1fa0e1164ebd57a7c83f1c2edbcf55ea57fbbe1a018c44aa6855a451a1993`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `0.57 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary
- **`#5` (Critical) — Independent 10,000-event journal replay parity:** replayed `6,009` durable records (`write`, `retire`, `restore`, with idempotent duplicate skips and rejections) into an empty reference store every `100` generations — **`60 / 60` checks passed, `0` divergences**.
- **`#14` (Advanced) — Selective forgetting through retrieval:** labelled `retain (200)`, `retire (200)`, `restore (200)` sets; **`0` retired facts returned pre-authorization**; reactivation sweep `λ ∈ [0.0, 1.0]` found `λ = 0.5` achieving **`retain_recall = 1.0`, `restore_recall = 1.0`**.
- **`#15` (Advanced) — 100,000-event resumable shadow soak:** mixed reads, shadow updates, and idempotent duplicate retries — **`100 / 100` parity checks passed, `0` divergences, `0` harmful writes**.
