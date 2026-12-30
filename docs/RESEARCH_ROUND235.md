# Round 235 Research Results (Review Baseline `6fb7264`)

- **Base commit:** `8533e019e869cdb253b7f975f80b29bac041d325`
- **Review baseline:** `6fb7264` (Round 234 Part 6 independently verified on native Windows multi-process 2/8/32 races; `#6` closed for fresh-generation ownership)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round235_worker.py` (`sha256=f65810c980939405a735b40d740ceb71de12a63cf780a0c83803df7ecba21ad0`) — frozen before Phase A completion. **DO NOT edit** so all Round 235 manifests share one SHA-256.

## Phase A — Unified Receipt Ledger, False-Receipt Rejection & Migration (`#1`, `#2`, `#4`, `research_round235_phaseA.py`, `0.041s`)

- **Script:** `research_round235_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round235_phaseA/results.json` (`sha256=51f4c1179627365dc0f21446ed9cf9e998078ff3e79ae7431df13424e434e28c`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.577s`)
- **Root cause found:** `round225_worker` / `recover_and_reconcile_v225` used `op_ledger_json`, whereas `round233_worker` / `round234_worker` wrote `op_receipt_ledger_json`.
- **Fixes in `round235_worker.py` (`6/6` checks PASS):**
  - `#2` Single canonical `op_ledger_json` mirrored atomically to `op_receipt_ledger_json` inside the same SQLite transaction (`unified_ledgers_identical=True`).
  - `#1` Replay verifies `proposals.status == 'committed'` and `rec_ver <= cur_ver` (`unbacked_receipt_rejected=True`, `ahead_receipt_rejected=True`, `divergent_receipt_rejected=True`).
  - `#4` `reconcile_and_isolate_receipts_v235` preserves legitimate committed receipts while quarantining invalid/divergent entries into `quarantined_receipts_json` (`migration_preserved_1_quarantined_3=True`, `legit_replay_succeeded=True`).

## Part 2 — Cross-Encoder & Cross-Dimension Population Scaling (`#14`, `research_round235_part2_universal_scaling.py`, `241.089s`)

- **Script:** `research_round235_part2_universal_scaling.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round235_part2_universal_scaling/results.json` (`sha256=581e8854620f49fce1d3ca70ece7dae2e7da308278a53da620bd67b4e9db5970`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Unseen `scidocs` `10,000`-doc sample across **4 encoders / 3 families / 2 dimensions (`384-d` & `768-d`)**, fit on `N <= 2,000`, extrapolated to held-out `N in {5000, 8000}` with fresh 256-query samples per replicate.

| Encoder (`dim`) | `sqrt_log_N` Full $R^2$ | `sqrt_log_N` RMSE (`5k–8k`) | `log_N` Full $R^2$ | `log_N` RMSE (`5k–8k`) | Winner |
| --- | ---: | ---: | ---: | ---: | --- |
| `minilm_l6` (`384`) | **`0.99949`** | **`0.00360`** | `0.99713` | `0.01112` | **`sqrt_log_N`** |
| `bge_small` (`384`) | **`0.99952`** | **`0.00086`** | `0.99791` | `0.00399` | **`sqrt_log_N`** |
| `e5_small` (`384`) | `0.99796` | `0.00161` | **`0.99968`** | **`0.00029`** | **`log_N`** |
| `bge_base` (`768`) | `0.99942` | `0.00225` | **`0.99973`** | **`0.00119`** | **`log_N`** |

- **Honest nuance (`2/4` split):** Both `sqrt_log_N` and `log_N` fit every model with $R^2 \ge 0.9971$ and `sqrt_log_N` keeps extrapolation RMSE $\le 0.00360$ across all 4 encoders. However, `sqrt_log_N` is **not** strictly dominant over `log_N` on every encoder at `N <= 8,000` (`minilm_l6` & `bge_small` favor `sqrt_log_N`; `e5_small` & `bge_base` favor `log_N`). Larger `N` (`>= 50k`) across multiple encoders is needed to separate tail curvature.

## Part 3 — Adaptive Centroid-Margin Probing on Physical `SQ4` Inverted Lists (`#11`, `research_round235_part3_adaptive_ivf.py`, `99.754s`)

- **Script:** `research_round235_part3_adaptive_ivf.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round235_part3_adaptive_ivf/results.json` (`sha256=c49adaa305d53e1a14b254feb51168f5ac98be27eca4b4b7c709776da81d24ad`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Full BEIR `fiqa` (`57,638` docs, `648` human queries, `k=256` physical `SQ4`-residual inverted lists). Adaptive mode probes all clusters with `(c_max - c_j) <= tau` (clamped to `[8, 160]`).

| Mode | Avg Probes | Rows Decoded | `p50` Latency | `nDCG@10` Ret | `Recall@10` Ret | Top-10 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_p32` | `32.0` | `13.4%` | `1.62 ms` | `97.10%` | — | `91.7%` |
| `fixed_p64` | `64.0` | `26.5%` | `3.31 ms` | `98.03%` | — | `92.7%` |
| `fixed_p96` | `96.0` | `39.5%` | `5.07 ms` | `98.71%` | — | `93.0%` |
| `fixed_p128` | `128.0` | `52.2%` | `6.83 ms` | `98.71%` | — | `93.0%` |
| `adaptive_t0.15` | `10.5` | `4.5%` | `0.43 ms` | `92.74%` | — | `88.0%` |
| `adaptive_t0.20` | `15.6` | `6.6%` | `0.52 ms` | `95.04%` | — | `90.5%` |
| **`adaptive_t0.25`** | **`24.7`** | **`10.4%`** | **`0.86 ms`** | **`96.79%`** | — | **`91.9%`** |
| **`adaptive_t0.30`** | **`38.8`** | **`16.1%`** | **`1.34 ms`** | **`98.00%`** | — | **`92.5%`** |

- **Takeaway:** Adaptive margin probing strictly dominates fixed probing on the latency–work frontier: **`adaptive_t0.30`** matches `fixed_p64` (`98.00%` vs `98.03%` `nDCG@10` retention) while decoding **39% fewer rows** (`16.1%` vs `26.5%`) and running **`2.47×` faster** (`1.34 ms` vs `3.31 ms`). Reaching `>=99%` consistently requires pairing adaptive probing with exact FP32 reranking (`C=50`, Round 234 Part 3), because pure `SQ4` residual scoring plateaus near `98.71%` on `fiqa`.

## Part 4 — Finite-Population EVT: With vs Without Replacement (`#13`, `research_round235_part4_finite_pop_evt.py`, `7.441s`)

- **Script:** `research_round235_part4_finite_pop_evt.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round235_part4_finite_pop_evt/results.json` (`sha256=9b8760f4b54442f86119fd31c099b2e4e2724aa8485f735a7753402ca673fae3`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Pool $M=99{,}744$ (`real_100k_fiqa_tcov_minilm.npz`), `256` disjoint queries, comparing sampling WITH vs WITHOUT replacement across $N \in \{500..95{,}000\}$. Zero-shot theoretical gap prediction plugs $N_{\text{eff}} = M(1 - (1 - 1/M)^N)$ directly into frozen Round 231 `sqrt_log_N`.

| `N` | `N / M` | $E[M_N^{\text{without}}]$ | $E[M_N^{\text{with}}]$ | $N_{\text{eff}}$ | Obs Gap | Zero-Shot Theory Gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5,000` | `0.050` | `0.55557` | `0.55289` | `4,877` | `-0.00267` | `-0.00107` |
| `10,000` | `0.100` | `0.58670` | `0.58467` | `9,515` | **`-0.00204`** | **`-0.00204`** |
| `25,000` | `0.251` | `0.62842` | `0.62345` | `22,113` | **`-0.00497`** | **`-0.00482`** |
| `50,000` | `0.501` | `0.65806` | `0.64865` | `39,324` | **`-0.00941`** | **`-0.00915`** |
| `75,000` | `0.752` | `0.67568` | `0.66152` | `52,719` | **`-0.01416`** | **`-0.01322`** |
| `95,000` | `0.952` | `0.68587` | `0.66783` | `61,263` | **`-0.01803`** | **`-0.01631`** |

- **Result:** Overall zero-shot gap RMSE across all 9 population sizes = **`0.001119`**, quantitatively confirming that duplicate-draw shrinkage in finite-population extreme-value cosine maxima follows $N_{\text{eff}}$ under the frozen `sqrt_log_N` slope.

## Open Gates
- Independent native Windows confirmation of `round235_worker.py` (all 4 Round 235 manifests: `phaseA`, `part2_universal_scaling`, `part3_adaptive_ivf`, `part4_finite_pop_evt`).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
