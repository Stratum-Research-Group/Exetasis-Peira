# Research Round 98 — Addressing Review Commit `0a3e95c`

- **Baseline commit:** `802bc7b27dc10a8cf34e302b8adc690b72ea2be2`
- **Review addressed:** `imf-engineering-review-temp` @ `0a3e95cc65e3d0b78148c7fdf7476cae`
- **Script:** `research_round98.py`
- **Artifact:** `runs_v3/research_round98/results.json` (`SHA-256: bcafebac27b73987dd3c067e54c527de4e5f9c20de36dea928340edc6f8eb51a`, verified against `runs_v3/research_round98/MANIFEST.sha256`)
- **Runtime:** `455.37 s` (`exit 0`)
- **Unit tests:** `27/27 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.262 s`)

## Fixes Applied to `manifold_v2.py`

1. **Equal-version checkpoint conflict detection (`ImmutableIndexStoreV2.save_checkpoint`):**
   - Added canonical SHA-256 snapshot digest (`_snapshot_digest`) persisted alongside every checkpoint (`digest` field in `.npz`, with backward-compatible on-the-fly computation for legacy checkpoints).
   - `disk_ver > ver`: refuse rollback, return `disk_ver`.
   - `disk_ver == ver` and matching digest: idempotent retry, return `ver` without rewriting.
   - `disk_ver == ver` and divergent digest: raise `ValueError` instead of silently overwriting.
2. **Exact duplicate vs expired-late feedback tracking (`VersionedProvisionalMemoryV2`):**
   - Added `_fb_contiguous_wm` separate from `_fb_watermark`.
   - Known duplicates (`vid <= _fb_contiguous_wm` or `vid in _fb_ooo`) increment `duplicate_feedback`.
   - Unclassifiable late arrivals (`_fb_contiguous_wm < vid <= _fb_watermark`) increment `expired_late_feedback`.

## Results

### Q1 — Equal-Version Checkpoint Conflicts (Critical)
- `A_then_B`: `conflict_rejected = True`, `retry_ok = True`, `disk_matches_first = True`
- `B_then_A`: `conflict_rejected = True`, `retry_ok = True`, `disk_matches_first = True`

### Q2 — Unified Write & Downstream Retrieval (Critical)
Parameters: `60` seeds, `40` steps/seed, `24` docs (`d=16`), genuine `A → B` change (`t=10..12`), reversal `B → A` (`t=25..27`), read **after** resolution, published to `ImmutableIndexStoreV2` for retrieval rank evaluation.

| Arm | Mean served MSE | Mean perm MSE | Useful / Harmful writes | Mean target rank | Stale after resolve |
| --- | ---: | ---: | ---: | ---: | ---: |
| `feedback_only` | `0.5811` | `0.7543` | `0 / 0` | `5.41` | `2,400` |
| `forced_reject` | `0.7543` | `0.7543` | `0 / 0` | `5.41` | `0` |
| `gate_disabled` | `0.8189` | `0.8189` | `938 / 1,462` | `7.44` | `0` |
| **`gate_enabled`** | **`0.3540`** | **`0.3540`** | **`324 / 273`** | **`2.11`** | **`0`** |

### Q3 — Autonomous Second-Direction Learning Under Exact `N=512` Budget (High)
Reusable offline threshold fitting is completely separated. Online phase spends `2 * n_rep` rows (`n_rep` replicate pairs) to estimate `u_2` orthogonally to `u_1` from the pair-averaged residual matrix (zero oracle access), and **exactly `512 - 2 * n_rep`** rows on recall.

| `n_rep` (axis / recall / total) | Strength | `90°` wrong `learned` | `90°` wrong `oracle` | `90°` wrong `blind` | Genuine accept |
| --- | ---: | ---: | ---: | ---: | ---: |
| `16` (`32 / 480 / 512`) | `0.15` | `0.295` | `0.000` | `0.980` | `0.978` |
| `16` (`32 / 480 / 512`) | `0.30` | `0.007` | `0.000` | `0.980` | `0.983` |
| `32` (`64 / 448 / 512`) | `0.15` | `0.092` | `0.000` | `0.975` | `0.983` |
| `32` (`64 / 448 / 512`) | `0.30` | **`0.000`** | `0.000` | `0.975` | `0.980` |
| `64` (`128 / 384 / 512`) | `0.15` | **`0.025`** | `0.000` | `0.985` | `0.973` |
| `64` (`128 / 384 / 512`) | `0.30` | **`0.000`** | `0.000` | `0.985` | `0.973` |
| **`128` (`256 / 256 / 512`)** | **`0.15`** | **`0.000`** | `0.000` | `0.973` | **`0.975`** |
| **`128` (`256 / 256 / 512`)** | **`0.30`** | **`0.000`** | `0.000` | `0.973` | **`0.970`** |

**Takeaway:** With `n_rep=128` (`256` axis rows + `256` recall rows = **`512` exact online observations**), autonomously estimating `u_2` matches the oracle upper bound at **`0.000` wrong restores** (`vs 0.973` blind) across both weak (`0.15`) and strong (`0.30`) perpendicular shifts while maintaining `97.0–97.5%` genuine acceptance.

### Q4 — Feedback Expiry & Hedge Pooling (High)
- `per_fact_contiguous` (`100k` decisions): `676 B`, `ooo=0`, `updates=100,000`
- `global_sparse` (`100k` decisions): `20,143 B`, `ooo=1,024`, `updates=100,000`
- Rare vs common MSE (`150` seeds, `10%` rare):
  - `global`: `common=0.2523`, `rare=0.2481`
  - `pooled_50`: `common=0.2520`, `rare=0.0839`
  - `local`: `common=0.2517`, `rare=0.0073`

## Regression Tests Added (`test_manifold_v2.py`)

- `test_equal_version_checkpoint_conflict_rejected`
- `test_feedback_duplicate_vs_expired_late_counters`
