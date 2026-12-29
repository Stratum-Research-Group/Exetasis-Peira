# Round 209 Research Results (Review Baseline `3b1b4c6`)

- **Base commit:** `057f5be48c603a83c3a057a8b36b2c856c0a715f`
- **Review baseline:** `3b1b4c6` (Round 208 independently reviewed + 15 Round 209 research directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 210 review.
- **Frozen shared worker:** `round209_worker.py` (`sha256=a1d581b3e7e09e7be06aea10c4dbe13d5e85015d282b98d9819e01650c22da11`) — frozen before Phase A execution.

## Acknowledged Native Windows Review `3b1b4c6` Results

- Confirmed **4/4** Round 208 manifests & frozen worker SHA, **60/60** native Windows unit tests, unified publication locking resolved, **64,000/64,000** replay, **10,000/10,000** numerical near-ties, sparse retrieval passed, and historical utility frontier reproduced.

## Phase A — Priority Engineering Fixes `#1–#6` (`research_round209_phaseA.py`, `0.072s`)

- **Script:** `research_round209_phaseA.py` (`sha256=2060cc63743785c0007ed8e147eef65fb4f5abb6502cb4e0e556a63357386676`)
- **Results:** `runs_v3/research_round209_phaseA/results.json` (`sha256=5f8340ed9fd403b7e3ef67be8d828f8d0fc0e9c160c93083811448244a10d5d9`, `MANIFEST.sha256: OK`, `all_ok=true`)

| Finding (`3b1b4c6`) | Fix in `round209_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| Rejected writes still mutated SQLite/sidecar/journal | `unified_staged_worker_v209` reads authoritative SQLite `store_meta.ckpt_version` + sidecar version inside the lock and validates **strictly before** calling `unified_staged_worker_v186` | `v0`, `v1`, `gap=5`, `bool=True`, and conflicting `v2` all rejected with **ZERO mutation** (`unchanged=true`); `auto` advanced cleanly to `db_ver=2`, `meta_ver=2` |
| Revoked knowledge resurfaced (stale caller `elig_set`) | `AuthBoundCompactCacheV209.query_authoritative_snapshot_v209` reads `row_eligibility` (`status != 'revoked'` AND `eligible == 1`), `channel_membership`, and committed `proposals` revisions straight from ONE SQLite `BEGIN`/`COMMIT` snapshot | `doc2_present_before=true` → **`doc2_present_after=false`**, `schema_ok_after=true` |
| Nonexistent `gen`/`mv` & cross-store checkpoint binding | Strictly validates `expected_gen == db_gen == meta_ver`, `expected_mv` exists in `channel_membership`, `expected_store_id == db_store_id`, and `ckpt_sha256 == sidecar == expected` | `bad_gen="generation_mismatch"`, `bad_mv="membership_version_mismatch"`, `bad_store="ranking_store_provenance_mismatch"`, `bad_ckpt="ckpt_digest_mismatch"` |

## Phase B — Competing Writers, Live Mid-Run Revocation & `SIGKILL` (`research_round209_phaseB.py`, `0.473s`)

- **Script:** `research_round209_phaseB.py` (`sha256=de55e0bc872fa5365eed3d59a4a9b6af3d831e6812943d1d55e5ceb4c3dc7e85`)
- **Results:** `runs_v3/research_round209_phaseB/results.json` (`sha256=e1904af044226a48ea787bb42eff23db9ed0d047d921703ed6bfad6946739cce`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **8-way competing version-2 race:** `winners=1`, `7` rejected, `db_ver=2`, `meta_ver=2`, **`proposals_total=2`** (zero leaked proposals from rejected writers).
- **Live mid-run revocation (`1,000` queries, doc `2` revoked at query `200`):** **`disclosures=0`**, **`schema_errors=0`**.
- **5-boundary Linux `SIGKILL` recovery:** `recovered="5/5"`, `dup_idempotent=true`.

## Phase C — 100% Output-Validated Serving Economics (`research_round209_phaseC.py`, `22.718s`)

- **Script:** `research_round209_phaseC.py` (`sha256=0665751b692c2e9030c6cb6244eb5dbfff8c88d31db2d62da9c413c01e056aa8`)
- **Results:** `runs_v3/research_round209_phaseC/results.json` (`sha256=fe3ec39ffa633c88722c4e8317e42bb9b87ccc0831cebdb8f92bddd23da807f8`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **1,000/1,000 validated warm kernel requests:**
  - `57,638` docs: `0/1000` mismatches, `p50=4.052 ms`, `p95=4.885 ms`, `p99=5.163 ms`.
  - `100,000` docs: `0/1000` mismatches, `p50=7.246 ms`, `p95=8.323 ms`, `p99=8.899 ms`.
- **1,000 live end-to-end `query_authoritative_snapshot_v209` requests (256-doc SQLite + SHA-256 + schema validation):** `errors=0`, `p50=0.428 ms`, `p95=0.515 ms`, `p99=0.592 ms`.

## Verification & Open Gates

- **Shared worker consistency:** All **3** Round 209 manifests (`phaseA`, `phaseB`, `phaseC`) report exact `worker_sha256=a1d581b3e7e09e7be06aea10c4dbe13d5e85015d282b98d9819e01650c22da11`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.664s`).
- **Open gates:**
  - Native Windows confirmation of `unified_staged_worker_v209` rejected-write immutability and `query_authoritative_snapshot_v209` live revocation/binding remains open for independent Round 210 review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
