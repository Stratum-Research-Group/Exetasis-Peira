# Round 228 Research Results (Review Baseline `15621fa`)

- **Base commit:** `8b066960aaa0907fb4e39c1da5e52145895175a9`
- **Review baseline:** `15621fa` (Round 227 independently reviewed + 15 Round 228 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round228_worker.py` (`sha256=c6a5f9e0489be189b6dd7fc63c97fd6b489bf0fadc6aa9ef415d9aca6eed178a`) — frozen before Phase A completion. **DO NOT edit** so all Round 228 manifests share one SHA-256.

## Phase A — All Five P0 Critical Correctness Fixes `#1`–`#5` (`research_round228_phaseA.py`, `0.106s`)

- **Script:** `research_round228_phaseA.py` (`sha256=9ed661e54f149a60ffbbb2723652894d235a2a89dc6a5845ef1031b5e644b5c1`)
- **Results:** `runs_v3/research_round228_phaseA/results.json` (`sha256=c5561ad405a97776323dbedb00a1fa717847596beccf181a73b51e360e5e3767`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.611s`)

| Finding (`15621fa`) | Fix in `round228_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` False `ok=True` on conflicting `idempotency_conflict` | `unified_staged_worker_v228` returns `ok=False, committed=False, mutated=False, outcome="unchanged"` immediately on conflict and checks exact `ev["op_sha"] == op_sha` before EVER claiming `committed` | **`PASS`** (reusing `p0` on fact `3` → `ok=false, reason="idempotency_conflict", mutated=false, outcome="unchanged"`; fact `3` untouched; identical retry → `idempotent_replay=true`). |
| `#2` Transactional outcome classification | Strictly distinguishes `unchanged`, `pending`, `committed`, and `indeterminate` | **`PASS`** (`r0: committed`, lock timeout: `unchanged, mutated=false`). |
| `#3` `auth_rev=999` accepted | `validate_response_oracle_v228` rejects non-int/bool `auth_rev` and checks exact `expected_auth_rev` | **`PASS`** (`auth_rev=999` → `expected_auth_rev_mismatch`; `auth_rev=True` → `invalid_auth_rev_type`). |
| `#4` Complete membership integrity | Single-lock reader enforces strict non-bool ints, uniqueness, channel disjointness, and `[0, n_docs)` bounds while preserving empty membership | **`5 / 5 PASS`** (`empty→[]`, `dup`, `overlap`, `bool_id`, `oob` all refused with empty channels). |
| `#5` Distinct `fixed_quota` vs `protected` | `select_fixed_quota_tiesafe_v228` implemented distinctly with exact `(-score, global_doc_id)` tie resolution | **`PASS`** (`[7, 8, 9, 0, 1, 2, 3, 4, 5, 6]`). |

## Part 2 — `#13` Multi-Feature Semantic-Interference Prediction & `#14` 6-Policy BEIR `nq` (`research_round228_part2_science.py`, `154.037s`)

- **Script:** `research_round228_part2_science.py` (`sha256=f7370aa64dd084aaf5c82bc794438a451a846ac19908992a516b106df4073009`)
- **Results:** `runs_v3/research_round228_part2_science/results.json` (`sha256=ed2df7e96f09c189a1e9ce54fe0986cb7219aef09a44f14600e63f2ff55592cd`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `2f9f8dea75144e3f76980566b9dbe6bbfdfdd336`

### `#13` Multi-Feature Interference Prediction (`10` disjoint `5,000`-doc pairs; `5` train / `5` held-out)

| Model | Held-out MAE | Out-of-Sample `R²` | Beats Constant Baseline |
| --- | --- | --- | --- |
| `train_mean_baseline` | `0.054776` | `0.00000` | — |
| **`lid_median` (local intrinsic dim.)** | **`0.053736`** | `-0.01775` | **`True`** |
| **`nn_cos_mean` (within-slice NN conc.)** | **`0.053780`** | `-0.01838` | **`True`** |
| `spectral_entropy` | `0.094719` | `-2.45961` | `False` |
| `d_eff` | `0.115096` | `-3.73963` | `False` |
| `ridge_all_5` *(overfit on `n=5`)* | `0.583274` | `-134.04996` | `False` |
| `anisotropy` | `0.702583` | `-187.08836` | `False` |

- **Scientific insight:** Local neighborhood geometry (`lid_median`, `nn_cos_mean`) outperforms global spectral measures (`d_eff`, `spectral_entropy`, `anisotropy`) out-of-sample, though `oos_r2` remains slightly negative (`n=5` held-out pairs).

### `#14` Six-Policy BEIR `nq` Evaluation (fresh seeds `301..305`, `3,452` queries)

| Policy | Mean `nDCG@10` | Mean Active Loss | Max CP 95% Upper | `1%` / `5%` Gate | Mean Dormant Hit@10 |
| --- | --- | --- | --- | --- | --- |
| `active_only_p10` | `0.47255` | `0.0000%` | `0.1628%` | **`PASS` / `PASS`** | `0.000%` |
| **`protected_p9`** | **`0.83832`** | **`0.2146%`** | **`0.7835%`** | **`PASS` / `PASS`** | **`45.718%`** |
| `protected_p8` | `0.87189` | `0.4273%` | `1.0551%` | **`FAIL` / `PASS`** | `50.290%` |
| `protected_p7` | `0.87803` | `0.6079%` | `1.2532%` | **`FAIL` / `PASS`** | `51.443%` |
| `fixed_7_3` | `0.87802` | `0.6394%` | `1.2532%` | **`FAIL` / `PASS`** | `51.460%` |
| `unrestricted_p0` | `0.88082` | `1.4599%` | `2.3992%` | **`FAIL` / `PASS`** | `52.567%` |

- **Policy confirmation:** **`protected_p9`** is the **only** dormant-enabled policy passing the strict `1%` gate on fresh `nq` seeds `301..305` (`0.7835% < 1.0%`), reinforcing keeping **`p=9`** as the conservative default.

## Part 3 — `#6`, `#8`, `#9`, `#11` Cross-Store, Queue Drain, Genuine Recursive Recovery & Backup/Revoke/Restore (`research_round228_part3_durability.py`, `1.215s`)

- **Script:** `research_round228_part3_durability.py`
- **Results:** `runs_v3/research_round228_part3_durability/results.json` (`sha256=70000a0bf23422322189a85001cdd2fa28b7e7715fa92982697a022bd62f6279`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Base commit:** `9fee130b86c9913fc8a2ee5dc877a7d1154a68c9`

| Item | Result | Key Measurement |
| --- | --- | --- |
| `#6` Cross-store isolation & `os.replace` restore | **`PASS`** | Writer B committed in **`7.18 ms`** *(budget `150 ms`)* while Writer A paused `400 ms`; `os_replace_restored=true`. |
| `#8` Multi-pending queue drain (`2, 4, 8, 16`) | **`PASS`** | All 4 queues drained sequentially to exact contiguous journals `[1..n+1]`. |
| `#9` Genuine recursive recovery (`d=1, 2, 4, 8, 16`) | **`PASS`** | All 5 depths execute real recovery inside child processes exiting `137` and converge cleanly to `[1, 2]` with `idempotent_noop=true`. |
| `#11` Backup → revoke → restore checkpoint | **`PASS`** | Restoring pre-revocation checkpoint bytes preserves live SQLite revocation (`revoked_doc2_absent=true`, `oracle_ok=true`). |

## Verification & Open Gates

- **Manifests & frozen worker:** All **3** Round 228 manifests (`phaseA`, `part2_science`, `part3_durability`) pass `sha256sum -c MANIFEST.sha256` and share identical `worker_sha256=c6a5f9e0489be189b6dd7fc63c97fd6b489bf0fadc6aa9ef415d9aca6eed178a`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.611s`).
- **Open gates:**
  - Independent Round 229 review (including native Windows confirmation of `round228_worker.py` across `2f9f8de..HEAD`).
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
