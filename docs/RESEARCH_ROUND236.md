# Round 236 Research Results (Review Baseline `1d13d69`)

- **Base commit:** `33f87f61eed5c7dbc31f0c57eda0be7fe958ee26`
- **Review baseline:** `1d13d69` (Round 235 independently verified; migration defects `#1` & `#2` flagged)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round236_worker.py` (`sha256=37e5632909b3806a68a2d9e1ca0471ecffa281ce5f3c818ad79e539c0e53c9dc`) — frozen before Phase A completion. **DO NOT edit** so all Round 236 manifests share one SHA-256.

## Phase A — Automatic Legacy Receipt Preservation & Serialized Atomic Migration (`#1`, `#2`, `#3`, `research_round236_phaseA.py`, `0.192s`)

- **Script:** `research_round236_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round236_phaseA/results.json` (`sha256=2ab8f376e33bb1440c5e9f789e61f125727fabdbc8b1495842f0216b02c2675b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.573s`)

| Finding (`1d13d69`) | Fix in `round236_worker.py` | Verified Phase A Result |
| --- | --- | --- |
| `#1` Legacy Round 234 receipt loss on first R235 write | Runs `_reconcile_receipts_in_txn(conn_w)` inside `BEGIN IMMEDIATE` before every new commit, merging valid receipts from both `op_ledger_json` and `op_receipt_ledger_json` | **`PASS`** (`legacy_g1` + `new_g2` preserved identically in both ledgers; `legacy_g1` retry returns `idempotent_replay`). |
| `#2` Concurrent migration overwrites committed receipt | `reconcile_and_isolate_receipts_v236` acquires the exact same `cross_process_and_local_lock_deadline_v206` store lock + `BEGIN IMMEDIATE` | **`PASS`** (`24` concurrent migrations raced against `g3..g8`; **`8/8`** receipts intact, all retries return `idempotent_replay`). |
| `#3` Recovery ledger synchronization | `recover_and_reconcile_v236` calls `reconcile_and_isolate_receipts_v236` under the store lock immediately after recovery | Exported & ready for Windows 5-boundary verification. |

## Part 2 — Adaptive Physical IVF + Frozen Exact FP32 Rerank (`C=50`) (`#10` & `#11`, `research_round236_part2_adaptive_ivf_rerank.py`, `88.278s`)

- **Script:** `research_round236_part2_adaptive_ivf_rerank.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round236_part2_adaptive_ivf_rerank/results.json` (`sha256=dce972f5f2b6d7925d8605bc845b1ff50ed62497d259ab595bb9869b8c61824a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Full BEIR `fiqa` (`57,638` docs, `648` human queries, `k=256` physical `SQ4`-residual inverted lists) paired with frozen exact FP32 reranking depth `C = 50` (deterministic global-ID ties).

| Margin `tau` | Rows Decoded | `p50` Latency | Raw `nDCG` Ret | **`C=50` Rerank `nDCG` Ret** | Top-10 Overlap | Exact Set Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | `6.8%` | `0.55 ms` | `97.65%` | `98.10%` | `95.5%` | `71.0%` |
| **`0.25`** | **`10.7%`** | **`0.89 ms`** | `98.78%` | **`99.17%`** | **`97.8%`** | **`83.0%`** |
| **`0.30`** | **`16.6%`** | **`1.45 ms`** | `98.96%` | **`99.40%`** | **`99.0%`** | **`92.0%`** |
| **`0.35`** | **`24.6%`** | **`2.44 ms`** | `99.16%` | **`99.72%`** | **`99.6%`** | **`96.5%`** |

- **Result:** Crosses the **`>= 99%` `nDCG@10` retention target** at **`10.7%` decoded rows / `0.89 ms`** (`tau=0.25`: **`99.17%`**), **`16.6%` / `1.45 ms`** (`tau=0.30`: **`99.40%`**, `99.0%` overlap), and **`24.6%` / `2.44 ms`** (`tau=0.35`: **`99.72%`**, `99.6%` overlap, `96.5%` exact set match).

## Part 3 — Zero-Shot Validation of Frozen `tau=0.30, C=50` Policy (`#11`, `research_round236_part3_frozen_adaptive_val.py`, `60.395s`)

- **Script:** `research_round236_part3_frozen_adaptive_val.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round236_part3_frozen_adaptive_val/results.json` (`sha256=b6a6ca07132b492d43908bad1432d0289163d5a0ebfa4e215575030995673606`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Zero-shot replication across all 3 BEIR corpora (frozen `tau=0.30, C=50` chosen on `fiqa`):**

| Corpus | Docs | Human Queries | Rows Decoded | `p50` Latency | `nDCG@10` Ret | Top-10 Overlap | Exact Set (Wilson LB95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fiqa` (design, Part 2) | `57,638` | `648` | `16.6%` | `1.45 ms` | **`99.40%`** | **`99.0%`** | `92.0%` |
| **`scidocs` (untouched)** | `25,657` | `1,000` | **`15.7%`** | **`0.89 ms`** | **`99.42%`** | **`99.3%`** | **`936/1000`** (`LB95=91.9%`) |
| **`scifact` (untouched)** | `5,183` | `300` | `42.4%` | **`0.84 ms`** | **`99.99%`** | **`99.1%`** | **`279/300`** (`LB95=89.5%`) |

- Every corpus achieves **`>= 99.40%` `nDCG@10` retention** and **`>= 99.0%` top-10 ID overlap** in **`0.84–1.45 ms` CPU** (note higher decoded share on small `scifact` because `k=80` has broader inter-centroid cosine margins).

## Open Gates
- Independent native Windows confirmation of `round236_worker.py` (all 3 Round 236 manifests: `phaseA`, `part2_adaptive_ivf_rerank`, `part3_frozen_adaptive_val`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
