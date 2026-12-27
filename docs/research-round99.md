# Research Round 99 — Addressing Review Commit `671733e`

- **Baseline commit:** `38ee3c30dad2eb1eed900d397cb979e1feb79f64`
- **Review addressed:** `imf-engineering-review-temp` @ `671733ea342eca7d70b01732f08dcfb4e5a7e959`
- **Script:** `research_round99.py`
- **Artifact:** `runs_v3/research_round99/results.json` (`SHA-256: dcca956da5f325d9593df255eafacb2e58476e0d8dbadcd5f85be7f9b9165e1a`, verified against `runs_v3/research_round99/MANIFEST.sha256`)
- **Runtime:** `24.81 s` (`exit 0`)
- **Unit tests:** `30/30 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.271 s`)

## Code Changes (`manifold_v2.py`)

1. **Added `pooled_T(R_m, X_m)`:** direction-free Frobenius normalized cross-moment `||X^T R||_F^2 / ||R||_F^2 - 1` with `1e-24` zero-residual guard.
2. **Stale-branch lineage protection (`ImmutableIndexStoreV2`):**
   - Tracked `_parent_digest` (digest of last acknowledged durable checkpoint loaded or saved).
   - Under `_dest_lock`, even when `disk_ver < ver`, saving raises `ValueError` if `self._parent_digest is not None and self._parent_digest != disk_digest`.
3. **Exact duplicate vs expired classification after gaps (`VersionedProvisionalMemoryV2`):**
   - Added bounded `_fb_recent` set (cutoff `max_vid - max_feedback_lateness`) tracked independently of `_fb_watermark` so retries inside the lateness window after missing IDs are always classified as `duplicate_feedback` instead of `expired_late_feedback`.

## Verification Results

### Q1 — `pooled_T` Sweep (Exact `512` Rows, Disjoint `800` Cal / `1,000` Eval)
Zero fitted directions; 128 replicate pairs + 256 singles; angles `{0°, 15°, 30°, 45°, 60°, 75°, 90°}`.

| `ρ` | `thr_97.5` | Strength | `gen_acc` (`lo95`) | `worst_wrong` (`hi95`) | Both 95% bounds cleared? |
| ---: | ---: | ---: | ---: | ---: | :---: |
| `0.00` | `+0.056` | `0.10` | `0.9650` (`0.9517`) | `0.5170` (`0.5478`) | No |
| `0.00` | `+0.056` | `0.15` | `0.9650` (`0.9517`) | `0.0570` (`0.0731`) | No |
| `0.00` | `+0.056` | **`0.20`** | **`0.9650` (`0.9517`)** | **`0.0010` (`0.0056`)** | **Yes** |
| `0.00` | `+0.056` | **`0.30`** | **`0.9650` (`0.9517`)** | **`0.0000` (`0.0038`)** | **Yes** |
| `0.25` | `+0.193` | `0.10` | `0.9780` (`0.9669`) | `0.6120` (`0.6417`) | No |
| `0.25` | `+0.193` | `0.15` | `0.9780` (`0.9669`) | `0.1210` (`0.1427`) | No |
| `0.25` | `+0.193` | **`0.20`** | **`0.9780` (`0.9669`)** | **`0.0020` (`0.0073`)** | **Yes** |
| `0.25` | `+0.193` | **`0.30`** | **`0.9780` (`0.9669`)** | **`0.0000` (`0.0038`)** | **Yes** |
| `0.50` | `+0.329` | `0.10` | `0.9850` (`0.9754`) | `0.7490` (`0.7749`) | No |
| `0.50` | `+0.329` | `0.15` | `0.9850` (`0.9754`) | `0.2080` (`0.2343`) | No |
| `0.50` | `+0.329` | **`0.20`** | **`0.9850` (`0.9754`)** | **`0.0100` (`0.0183`)** | **Yes** |
| `0.50` | `+0.329` | **`0.30`** | **`0.9850` (`0.9754`)** | **`0.0000` (`0.0038`)** | **Yes** |

### Q2 — Measured-Evidence Admission Gate (`pooled_T`, No Simulated Labels)

| Arm | Mean served MSE | Mean perm MSE | Useful / Harmful | Mean target rank |
| --- | ---: | ---: | ---: | ---: |
| `feedback_only` | `0.5705` | `0.7456` | `0 / 0` | `5.31` |
| `forced_reject` | `0.7456` | `0.7456` | `0 / 0` | `5.31` |
| `gate_disabled` | `0.8104` | `0.8104` | `927 / 1,473` | `7.48` |
| `rate_matched_random` | `0.7286` | `0.7286` | `122 / 225` | `5.72` |
| **`gate_enabled`** | **`0.2101`** | **`0.2101`** | **`338 / 46`** | **`1.44`** |

### Q3 — Stale Checkpoint Branch Rejection (`v1..v10`)
- `stale_rejected = 10/10`, `disk_version = 1`, `row0_intact = True`

### Q4 — Gap Retry Telemetry & 100-Fact Delayed-Audit Hedge
- Exact `671733e` repro (`lateness=4`, IDs `1,2,3,4,5,5` missing `0`): `duplicate_feedback = 1`, `expired_late_feedback = 0`
- 100 facts, `25%` delayed audit probability (`20` seeds, `1,500` steps):
  - `global`: `hot = 0.2531`, `rare = 0.2474`
  - `pooled_50`: `hot = 0.3343`, `rare = 0.1097`
  - `local`: `hot = 0.4307`, `rare = 0.0283`

## Regression Tests Added (`test_manifold_v2.py`)

- `test_stale_branch_higher_version_rejected`
- `test_feedback_gap_retry_classified_as_duplicate`
- `test_pooled_T_basic_and_zero_guard`
