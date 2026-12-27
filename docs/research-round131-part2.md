# Research Round 131 (Part 2) — Durable Stage Recovery and Idempotent Publication Matrix

Addresses Critical item **#2** from review commit `6efeac6` against parent `590b3ae785ff5370829e262ede5794df1704a9f5`.

## Summary

- **Script:** `research_round131_part2.py` (`OPENBLAS_NUM_THREADS=2`, `0.43s`, `script_sha256`: `7e2441999bb7bd2c627c1e45067338c2a60651e53c5ebca83ae90763be556e3e`).
- **Artifact:** `runs_v3/research_round131_part2/results.json` (`SHA-256: a78f19c82643e38b2a2f6215135dabdfff6790d98b532f60c6cb263a7cd0bfac`, `MANIFEST.sha256`: `results.json: OK`).

## #2 · Critical · Crash matrix with double recovery (one charge, at most one publication)

Fixture where stage 1 rejects and stage 2 accepts (`reference = {'decision': 'accept', 'stages': 2, 'spent': 0.025}`):

| Crash point | `crash_rc` | Stages | Spend | Version | Journal len | `mem` / `idx` | `ok` |
|---|---:|---:|---:|---:|---:|---:|---|
| `after_stage_1` | `73` | `2` | `0.025` | `1` | `1` | `0.30 / float32(0.30)` | **`True`** |
| `before_publish` | `73` | `2` | `0.025` | `1` | `1` | `0.30 / float32(0.30)` | **`True`** |
| `after_mem_replace` | `73` | `2` | `0.025` | `1` | `1` | `0.30 / float32(0.30)` | **`True`** |

Every crash boundary recovered identically across two retries with **one reservation charge (`0.025`)** and **one publication (`version = 1, journal_len = 1`)**.
