# Research Round 148 — Atomic Digest Commit, Pre-Commit Provenance, Genuine Dual Incidents & Geometry Phase Transition

Addressing review **`fe24859`** items `#1`–`#5` (parent commit **`7bd51b2cdbbd678396768da9a65b90b5d9597b57`**).

## Artifacts & Verification
- **Worker:** `round148_worker.py` (SHA-256 recorded in `runs_v3/research_round148/results.json`)
- **Script:** `research_round148.py` (SHA-256 recorded in `runs_v3/research_round148/results.json`)
- **Results:** `runs_v3/research_round148/results.json` (SHA-256: `7d9c06e0585765d31acd8e4fbffbcea5a63fd5992997978db399f5fd30aacac4`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `0.98 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #1 (Critical) — Atomic Checkpoint Digest & Eligibility Recovery
`reconstruct_origin_verified_v148` commits `ckpt_version`, `ckpt_sha256`, `row_eligibility.eligible = 1`, and `origin_reconstructions.status = 'done'` inside **one SQLite transaction**.
- Crash at `after_recon_journal` (`exit_code: 73`): reads were blocked (**`mid_read_blocked: true`**, never exposing damaged `0.725`), and retry completed cleanly with **`sha_match: true`** (`ok: true`).

### #2 (Critical) — Durable Replacement Provenance Before Decisions
`unified_staged_worker_v148` persists the immutable `replacement_links` row immediately when `put_proposal` runs (before verification/commit), and finalizes `decision`/`status` on both fresh completion and `replayed=True` recovery.
- Crashes at `after_stage_saved` and `after_journal` (`exit_code: 73`): **`2 / 2` passed** — provenance link existed immediately post-crash and finalized to `('succ', 'accept', 'committed')` on retry (`ok: true`).
- *(Testing caught and fixed two real defects in `round148_worker.py`: `all_known_proposal_ids_for_fact` now includes `'pending_apply'`, and `if status == "committed":` now finalizes `replacement_links`.)*

### #3 (Critical) — Two Genuine, Independently Detected Quarantine Incidents
No manual SQL inserts into `row_eligibility`:
- Incident 1 (`fact 0`, empty-key R134 fault + R135 successor): autonomously marked `unresolved_corrupt`, reconstructed cleanly.
- Incident 2 (`fact 3`, negative `fact_id=-1` R134 fault + R135 successor): autonomously marked `unresolved_corrupt`, reconstructed cleanly.
- Final state: both `eligible: true`, **`ckpt_version = 6 == journal_count = 6`** (`ok: true`).

### #4 (High) — Generalised Bounded Top-k (`< k` Eligible Candidates)
- `N=10, 3 eligible, k=5` → `[9, 5, 2]`
- `N=10, 0 eligible, k=5` → `[]` (`ok: true`)

### #5 (High) — Mathematical Explanation of Candidate Growth (`d = 384`, `N = 10,000`, `50` Queries)
| Geometry | Mean Residual `r` | Mean Score Gap `Δ(5 vs 100)` | Mean Certified Candidates |
| --- | ---: | ---: | ---: |
| `clustered_0.005` | `0.129` | `0.787` | **`100.0`** |
| `clustered_0.01` | `0.129` | `0.754` | **`100.0`** |
| `clustered_0.05` | `0.129` | `0.338` | **`98.6`** |
| `clustered_0.2` | `0.129` | **`0.055`** | **`1,976.1`** |
| `isotropic` | `0.129` | **`0.054`** | **`2,129.0`** |

The INT4 residual norm `r = 0.129` is invariant across all five geometries. The `21.3×` candidate explosion (`100.0 → 2,129.0`) is a sharp phase transition governed by whether the score gap `Δ` exceeds **`2r ≈ 0.258`**: when `Δ > 2r` (`σ ≤ 0.05`), the certified bound isolates the cluster; when `Δ < 2r` (`σ ≥ 0.2`), unrelated vectors overlap the top-5 cutoff.

## Remaining Open Item
- `#6` (High): Real-world bounded retrieval under constrained memory (pending external corpus staging).
