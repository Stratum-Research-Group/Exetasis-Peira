# Research Round 90 — Response to Review Commit `7ae7400`

- **Protocol:** `research_round90_review_7ae7400`
- **Base commit:** `41143f63ec477c93bc91c2e62846e2f9bcc020e9`
- **Module (patched):** [manifold_v2.py](../manifold_v2.py) (`sha256: d59b536364ce48a17176cc6a69bc1a2c8772196bfaf46797dcbc4ad39b801c9e`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 16 tests in 0.117s — OK`)
- **Script:** [research_round90.py](../research_round90.py) (`sha256: f1f5176dc08ea3d0b6eac55f6d9b3ce4c67eb7bd45c53c82d0c35b7121ec5bac`)
- **Artifact:** [runs_v3/research_round90/results.json](../runs_v3/research_round90/results.json) (`sha256: 5ae91939722b5dd3eb96d1c351313a6a4ef8f5450bf4b923fab6c85084b433b7`, verified via `MANIFEST.sha256`)
- **Runtime:** `21.36 s` (exit `0`)

---

## Fixes Applied to `manifold_v2.py` (All Covered by Regression Tests)
1. **Stale-stage invalidation on accept (`test_direct_accept_clears_older_stage`):**
   - Direct accept of `v2` (`-1`) after staging `v1` (`+1`) clears `v1` immediately; `read(0)` returns `-0.30` (NOT `-0.02375`).
2. **Atomic validation before mutation (`test_invalid_shape_does_not_consume_retry_id`):**
   - Shape and finiteness checks run on `prop`, `indep_target`, and `saved_cands` **before** updating `seen_commit_ids`, `seen_feedback_ids`, `log_w`, or `mem`. Invalid 3-element retry raises `ValueError` without consuming `(0, 1)`, so valid 2-element retry succeeds.
3. **Separate `max_accepted_vid` and `max_resolved_vid` + `save_state()` / `load_state()` (`test_save_reload_preserves_version_guards`):**
   - JSON round-trip preserves memory, provisional store, and version/deduplication guards cleanly.

---

## Q1 — Atomic Validation, Stale-Stage & Reload Stress (`100` Trials)
- `stale_reads = 0`, `poisoned_ids = 0`, `reload_errors = 0`.

---

## Q2 — Permanent Write Quality Under Single `90`-Check Budget (`40` Paired Streams)

Counts a correction as `useful` only when `post_loss < pre_loss` against truth at resolution:

| `p_rand` | `served_mse` | `perm_vs_unchanged` | `useful` corrections | `harmful_to_fact` |
| ---: | ---: | ---: | ---: | ---: |
| `0.02` | `0.2819` | `-0.0127` | `1.40` | `5.15` |
| `0.10` | `0.2711` | `-0.0097` | `0.93` | `3.12` |
| **`0.15`** | **`0.2700`** | `-0.0072` | `0.57` | `1.93` |
| `0.25` | `0.2755` | `0.0000` | `0.00` | **`0.00`** |

**Honest takeaway:** `p_rand = 0.15` achieves the lowest served MSE (`0.2700`), and permanent updates reduce overall matrix MSE vs unchanged (`-0.0072` to `-0.0127`), yet **every** targeted-write split still commits more harmful-to-fact writes (`1.93–5.15`) than useful ones (`0.57–1.40`). Keep permanent autonomous writes experimental/gated.

---

## Q3 — Repeated Observations per Input (`400` Fresh Paired Windows/Cell, Pooled Whitener)

| `m` | `K` | Total obs | `ρ` | Genuine recall | Wrong aligned restores |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `64` | `64` | `0.00` | `97.50%` | `85.50%` |
| `2` | `64` | `128` | `0.00` | `97.50%` | `49.25%` |
| **`4`** | `64` | `256` | `0.00` | **`97.50%`** | **`4.75%`** |
| **`8`** | `64` | `512` | `0.00` | **`97.50%`** | **`0.00%`** |
| `4` | `64` | `256` | `0.25` | `97.50%` | `41.00%` |
| `8` | `64` | `512` | `0.25` | `97.50%` | `22.00%` |
| `1` | `512` | `512` | `0.00` | `0.00%` | `0.00%` |

**Result:** Reproduces `7ae7400` cleanly — `m = 4` independent repeats hit `4.75%` wrong aligned restores (`< 5%`), and **`m = 8` independent repeats hit `0.00%` (`97.50%` genuine recall)**. Under correlated noise (`ρ = 0.25`), `m = 8` still leaks `22.00%` wrong restores, confirming observation independence is critical. (Note: the `m = 1, K = 512` control used a hard-coded `thr_k = 0.025` below the empirical null cutoff, yielding `0/0`.)

---

## Q4 — True Mid-Scoring Snapshot Interleaving (`32` Publications, `128` Reads)
- Paused `4` readers via barrier **after** lock-guarded snapshot capture and **before** score matrix computation while the writer published the next batch.
- **`reads = 128`, `mismatches = 0`** against independent per-version manifests; **`neg_ctrl_caught = True`**.
