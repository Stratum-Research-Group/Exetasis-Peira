# Research Round 135 — Pre-Mutation Validation, Stranded-Intent Quarantine, Evidence-Verified Replay, and Shortlist Batch Latency

Addresses Critical items **#1, #2, #3** and High item **#5** from review commit `68a1e8f` against parent `2eb4dc5dc0e4c357e106037cc468ccc687833dfd`.

## Summary

- **Worker:** `round135_worker.py` (`worker_sha256`: `dd6146d6921c846ce415f367b29803bc629b2d05c2e0c70f4d645950131fe963`).
- **Verification script:** `research_round135.py` (`OPENBLAS_NUM_THREADS=2`, `4.68s`, `script_sha256`: `a60d3c52a655767d8caf8966ec5101bb44e78eebfb8a909b6101a8bf0fc4adcd`).
- **Artifact:** `runs_v3/research_round135/results.json` (`SHA-256: d6aaa4c64adca8a831aab8e72f94d08a0309639e14632f99179e8c3361c02cac`, `MANIFEST.sha256`: `results.json: OK`).

## Fixes in `round135_worker.py`

1. **Validate before mutation (`#1`):** Rejects non-int/bool/negative/OOB `fact_id`, empty/whitespace `prop_id`, non-finite or wrongly shaped arrays, and zero/negative/non-unit-sum `stage_weights` **before** any reservation, intent write, or file mutation.
2. **Quarantine stranded invalid intents (`#2`):** `_drain_pending_owned_v135` marks legacy invalid `pending_apply` intents (negative/OOB `fact_id`, empty `prop_id`) as `invalid_quarantined` (retaining the audit row) so subsequent valid writes are never wedged.
3. **Revalidate consumed evidence on committed replay (`#3`):** `_revalidate_consumed_stages` checks every saved stage's `batch_order_json` and `prefix_hash` before returning committed replay success (appending unrelated batches remains allowed; editing consumed rows raises `ValueError`).

## Verification results

- **`#1` Validate before mutation:** `neg_fact_id`, `oob_fact_id`, `empty_prop_id`, `zero_weight` all raised with `spent_before = 0.0`, and the next valid request received the **first** allowance (`0.025`) (`ok = True`).
- **`#2` Quarantine stranded intents:** `stranded_neg_fid` and `stranded_empty_pid` both transitioned to `invalid_quarantined`, and the next valid write accepted (`ok = True`).
- **`#3` Replay evidence validation:** `append_allowed = True`, `edit_rejected = True` (`ok = True`).

## #5 · High · Shortlist batch latency (`100k × 384`, `k = 16`, INT4 unpack vs predecoded FP32)

| Batch size | INT4 unpack batch (ms) | INT4 amort (ms/q) | Predecoded batch (ms) | Predecoded amort (ms/q) | Speedup |
|---:|---:|---:|---:|---:|---:|
| **`1`** | `58.76` | `58.76` | **`7.37`** | **`7.37`** | **`8.0×`** |
| **`10`** | `76.54` | `7.65` | **`22.76`** | **`2.28`** | **`3.4×`** |
| **`50`** | `126.05` | `2.52` | **`69.87`** | **`1.40`** | **`1.8×`** |

At single-query latency (`batch = 1`), unpacking INT4 on the fly accounts for **87.5%** of shortlist latency (`58.76 ms` vs `7.37 ms` predecoded).

## Remaining open items from `68a1e8f`

- `#4` High: Replay seed `132400` with incremental arrivals, out-of-order completions, skipped revisions, and competing facts.
- `#6` High: Unsupervised learned-layout locality benchmark on held-out queries.
