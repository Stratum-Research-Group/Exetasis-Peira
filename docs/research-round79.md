# Research Round 79 — Response to Review Commit `7ae55da`

- **Protocol:** `research_round79_review_7ae55da`
- **Base commit:** `6065f702f49d6a595dd4e7af4fa95bed093cdef3`
- **Module (patched):** [manifold_v1.py](../manifold_v1.py) (`sha256: 7ade62aae9a0f158f0b9d24e24a9704aa1b87b95a2535c24cdb2c424bf011c3b`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) (`Ran 7 tests in 0.069s — OK`)
- **Script:** [research_round79.py](../research_round79.py) (`sha256: c01416a552d19b11312018b6216b2bdd228b549232676f8aec0957155eee9dcd`)
- **Artifact:** [runs_v3/research_round79/results.json](../runs_v3/research_round79/results.json) (`sha256: 8c4a7e18bddc81ff1d685e1674fbbaae9053a63acc96f1ad00d5b844c45dc50`, verified via `MANIFEST.sha256`)
- **Runtime:** `62.28 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Fixes Applied to `manifold_v1.py` (All 4 Regressions Verified in `test_manifold_v1.py`)

1. **Pending-state reset on gap, learner start, and cache replacement (`test_gapped_match_resets_pending`):**
   - Exact `7ae55da` repro (`[0.5, 0, 0, 0, 0, 0, 0.5]`, `wait_rel = 0.096`): `reset_pending_on_gap=True` yields **`0` switches** (legacy `False` yields **`1` switch**).
2. **Full byte breakdown (`test_facade_telemetry_keys`):**
   - Added `byte_breakdown()` and `peak_total_bytes` reporting `F0_bytes`, `active_factors_bytes`, `cache_bytes`, `temporaries_bytes`, `svd_workspace_bytes`, `idle_dynamic_bytes`, and `total_bytes` separately.
3. **Small-pool validation & atomic refit (`test_migrator_small_pool_and_atomic_refit`):**
   - `RollingIndexMigrator.fit()` validates `shape[0] > n_probe_q`, finiteness, and non-constant variance **before** mutating state. `32` and `40` pairs (with default `n_probe_q = 40`) and constant vectors raise `ValueError` with the prior fit untouched; `41` pairs produces finite calibrated scores.
4. **Single-source `NaN` guard (`test_auditor_single_source_guard`):**
   - `TokenBucketAuditor.observe()` rejects `< 2` observations or non-finite inputs without mutating `tokens`, `hist`, `used`, or `total`; next valid observation matches a clean control identically.

---

## Q1 — Consecutive Paired-Loss Recall Confirmation (`100` Fresh Paired Streams)

Tuned margins on separate seeds `79100–79119`: `g_margin = 0.03`, `g_min_step = 0.015`, `rel_err_ratio = 0.45`. Evaluated frozen on `100` fresh paired streams `79200–79299`, tracking **exact `D0` identity restore rate** (not just any cache hit).

| Method | `clean` | `n08` | `n15` | `blend` | `decoy_ws` | `unrel_ws` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_0.12_K2` | **1.00** | **1.00** | 0.00 | 0.52 | 0.33 | 0.05 |
| `paired_loss_K2` | **1.00** | **1.00** | **0.90** | 0.91 | 0.79 | 0.29 |
| `paired_loss_K4` | **1.00** | **1.00** | 0.74 | 0.77 | 0.55 | 0.05 |
| `paired_loss_K8` | **1.00** | **1.00** | 0.54 | 0.63 | 0.32 | **0.00** |

Mean restore delay for `paired_loss_K8`: `7.43` (`clean`), `7.39` (`n08`), `7.37` (`n15`), `7.49` (`blend`), `7.38` (`decoy`).

**Honest verdict:** `paired_loss_K8` clears the `≥ 90%` recall target at `σ = 0.08` (`1.00`), eliminates unrelated switches completely (`0.00`), and recovers `0.54` of `σ = 0.15` returns (vs `0.00` for `fixed_0.12`). It does **not** meet the `≤ 5%` decoy target (`decoy_ws = 0.32`), because a shared-direction decoy genuinely lowers paired MSE versus the stale operator `cur`.

---

## Q2 — Dimension-Aware Autonomous Learning & Promotion (`5` Seeds Each)

Noiseless rank-16 projections comparing fixed `140`-step cap vs proportional `2d` cap:

| `d` | `cap_mode` | `leverage` promos | `rank` | `pre → post` held-out err | `F0` (B) | `temporaries` (B) | `svd_ws` (B) | `total` (B) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | `fixed_140` | `5/5` | 16.0 | `0.499 → 0.009` | 16,384 | 32,768 | 9,216 | 59,392 |
| 64 | `prop_2d` | `5/5` | 16.0 | `0.499 → 0.009` | 16,384 | 32,768 | 9,216 | 59,392 |
| 128 | `fixed_140` | **`0/5`** | 16.0 | `0.343 → 0.048` | 65,536 | 131,072 | 17,408 | 216,064 |
| 128 | `prop_2d` | **`5/5`** | 16.0 | `0.350 → 0.008` | 65,536 | 131,072 | 17,408 | 216,064 |
| 256 | `fixed_140` | **`0/5`** | 16.0 | `0.245 → 0.163` | 262,144 | 524,288 | 33,792 | 824,320 |
| 256 | `prop_2d` | **`5/5`** | 16.0 | `0.250 → 0.006` | 262,144 | 524,288 | 33,792 | 824,320 |
| 384 | `fixed_140` | **`0/5`** | 16.0 | `0.200 → 0.161` | 589,824 | 1,179,648 | 50,176 | 1,825,792 |
| 384 | `prop_2d` | **`5/5`** | 16.0 | `0.200 → 0.005` | 589,824 | 1,179,648 | 50,176 | 1,825,792 |

Short-domain control (`d = 128`, `dwell = 80`, `max_temp_steps = 256`): `promoted = False`, `temp_active_at_end = True` (correctly abstains from premature promotion).

---

## Q3 — Multi-Qrel BEIR `SciFact` & `NFCorpus` + Selective Re-encoding (`f = 0.75`)

`all-MiniLM-L6-v2` (384D) → `BAAI/bge-small-en-v1.5` (384D), **all relevant docs per query** (`n_q = 100`), disjoint calibration/evaluation:

| Dataset | Native tgt `R@1/MRR` | `uncal R@1/MRR` | `gz R@1/MRR` | Paired `ΔMRR` 95% CI | `reenc 5%` | `reenc 10%` | `reenc 25%` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact** | `0.770 / 0.815` | `0.250 / 0.367` | **`0.520 / 0.645`** | **`[+0.210, +0.347]`** | `0.659` | `0.669` | **`0.700`** |
| **NFCorpus** | `0.480 / 0.548` | `0.370 / 0.425` | `0.330 / 0.434` | `[-0.055, +0.083]` | `0.442` | `0.454` | **`0.458`** |

**Honest finding:** On multi-qrel `SciFact`, `global_fixed_zscore` gives a large, highly significant gain (`+0.278 MRR`, 95% CI `[+0.210, +0.347]`). On multi-qrel `NFCorpus`, the gain is smaller and the 95% CI spans zero (`[-0.055, +0.083]`). Selective re-encoding of the most uncertain migrated docs (target-free confidence proxy) monotonically improves MRR on both datasets.

---

## Q4 — Connected Evidence Auditing & Permanent Memory Protection (`20` Seeds, `25%` Budget)

Single timestamped stream connecting retrieval, auditing, delayed evidence, and permanent writes (`40` facts, `160` events/seed):

| Policy | Harmful permanent writes | `poisoned_fact_mse` | `untouched_mse` | Audits used |
| :--- | ---: | ---: | ---: | ---: |
| `blind_write` | `80.00` | `1.706` | `0.0077` | `0.0` |
| `random_audit` | `58.80` | `1.559` | `0.0077` | `40.0` |
| **`targeted_audit`** | **`42.60`** | **`0.968`** | `0.0077` | `37.4` |

- **Paired 95% CI `harmful(targeted − random)`:** **`−16.20` `[−18.10, −14.45]`** (strictly excludes zero; **`−27.6%`** fewer harmful writes and **`−37.9%`** lower poisoned-fact MSE than random auditing using fewer audits, with identical untouched-fact MSE `0.0077`).
