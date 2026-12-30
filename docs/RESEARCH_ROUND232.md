# Round 232 Research Results (Review Baseline `c23b277`)

- **Base commit:** `9abd9e868006e77fae2517ef51f0f35da67da79b`
- **Review baseline:** `c23b277` (Round 231 independently reviewed + 15 Round 232 directions)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent review.
- **Frozen shared worker:** `round232_worker.py` (`sha256=009c4ec1f26ce3c9703de468f84099a3841a8d497ebb198b45ed1633b799ccce`) — frozen before Phase A completion. **DO NOT edit** so all Round 232 manifests share one SHA-256.

## Phase A — Strict Expected Scalar Metadata Validation (`#1`, `research_round232_phaseA.py`, `0.0022s`)

- **Script:** `research_round232_phaseA.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round232_phaseA/results.json` (`sha256=246002d31df886d13831c3d2900f2667060935b1192e2af725e077386f810955`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → **`60/60 OK`** (`0.566s`)
- **Fix:** `validate_response_oracle_v232` enforces `_is_strict_nonneg_int` (`not isinstance(x, bool) and isinstance(x, int) and x >= 0`) on **both** expected and returned `gen`, `mv`, and `auth_rev`, plus `expected_store_id`, `expected_ckpt_sha256`, and `revoked_ids`.
- **Verification:** **`26/26`** negative controls rejected cleanly with structured `{"ok": False, "reason": ...}` (zero uncaught exceptions): `True`, `1.5`, `"1"`, `-1`, and `None` rejected for each of `expected_gen`, `expected_mv`, `expected_auth_rev`, plus all 8 prior channel/list/type controls and 3 extra scalar/ID controls.

## Part 2 — Exact Serialized-Codec Verification (`#10`) & Candidate Reranking (`#11`) (`research_round232_part2_exact_codec_and_rerank.py`, `27.658s`)

- **Script:** `research_round232_part2_exact_codec_and_rerank.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round232_part2_exact_codec_and_rerank/results.json` (`sha256=ff29a8b71fb6e60708b7dc0c5ffb93957aff275d441da939330f0db0d290fea5`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Every codec was serialized to physical `.npz` bytes, **reloaded exclusively from those bytes**, and reconstructed/scored only from reloaded arrays on full BEIR `scifact` (`5,183` docs, `300` queries) and `nfcorpus` (`3,633` docs, `323` queries).

### `#10` FP32-Scale vs Reloaded-FP16-Scale Precision Drift (Real Corpora)
Directly reproduces review `c23b277`'s synthetic finding:

| Corpus | Codec | Max `|Δscore|` | Ordered Top-10 Changes | Set Top-10 Changes | Reloaded `nDCG@10` Ret |
| --- | --- | ---: | ---: | ---: | ---: |
| `scifact` | `sq8` | `0.000308` | `26/300` | `7/300` | `100.0%` |
| `scifact` | `sq4` | `0.000285` | `21/300` | `4/300` | `100.2%` |
| `nfcorpus` | `sq8` | `0.000323` | `23/323` | `4/323` | `99.8%` |
| `nfcorpus` | `sq4` | `0.000304` | `23/323` | `4/323` | `99.0%` |

### `#11` Two-Stage Candidate Retrieval + Exact FP32 Reranking
| Stage-1 Index | Depth `C` | `scifact` `nDCG` Ret | `scifact` Exact Set Match | `nfcorpus` `nDCG` Ret | `nfcorpus` Exact Set Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sq4` (`8.89×`) | `20` | `100.0%` | `99.67%` | `100.0%` | `98.76%` |
| **`sq4` (`8.89×`)** | **`50`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| `bq_1bit` (`28.8×`) | `50` | `100.13%` | `79.33%` | `99.79%` | `68.11%` |
| **`bq_1bit` (`28.8×`)** | **`100`** | **`99.94%`** | **`94.33%`** | **`99.91%`** | **`85.76%`** |
| `bq_1bit` (`28.8×`) | `200` | `100.04%` | `98.33%` | `99.91%` | `96.59%` |
| `bq_1bit` (`28.8×`) | `500` | `100.0%` | `100.0%` | `100.0%` | `99.38%` |

## Part 3 — Independent 120-Response Delta Reconstruction (`#2`, `research_round232_part3_indep_120.py`, `0.189s`)

- **Script:** `research_round232_part3_indep_120.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round232_part3_indep_120/results.json` (`sha256=a5d1182c8d1399eb236d56d67b893bb42eb6011cd2837e8493b94bae33586f77`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Verification:** Reconstructs `Y_ref` strictly from store origin `0.0` + writer deltas (`checkpoint_npz_read_in_oracle=false`), uses independent `_ref_fixed_quota` and `_ref_protected` rankers, validates all 6 policies × 20 steps via `validate_response_oracle_v232`.
  - **`120 / 120` checks PASS**, **`0` mismatches**, **`0` disclosures**, **`wrong_vector_control_caught=true`**.

## Part 4 — Frozen `sqrt_log_N` vs Bounded Models (`#13`, `research_round232_part4_evt_models.py`, `1.552s`)

- **Script:** `research_round232_part4_evt_models.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round232_part4_evt_models/results.json` (`sha256=6ef7cd570be698b3acca1da84454033b4ba9d629df579a4af798d6150b60bf73`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Protocol:** Evaluates the **frozen** Round 231 model `M(N) = -0.167396 + 0.249281 sqrt(ln N)` on fresh independent draws from `real_100k_fiqa_tcov_minilm.npz` up to `N=95,000` against bounded `tanh(a + b sqrt(ln N))` (fit on `N <= 2,000`) and naive unnormalized empirical CDF `F_q(s)^N` (`n_ref=10,000`).

| Model | Held-Out RMSE (`5k–95k`) | Key Observation |
| --- | ---: | --- |
| **Frozen R231 `sqrt_log_N`** | **`0.003807`** | `N=50k`: obs `0.65352` vs pred `0.65258`; `N=95k`: obs `0.68407` vs pred `0.67655` |
| Model C `tanh(a + b sqrt(ln N))` | `0.019750` | 5.2× worse — curves downward too aggressively in `[0.45, 0.70]` |
| Model D naive empirical CDF `F_q(s)^N` | `0.470967` | Finite-sample tail truncation: for `N > n_ref`, `((n_ref-0.5)/n_ref)^N → 0` (requires parametric tail fit / EVT Gumbel-Weibull) |

## Part 5 — Continuous `os.replace` Identity Audit & Local Prototype (`#4`, `research_round232_part5_replace_isolation.py`, `15.831s`)

- **Script:** `research_round232_part5_replace_isolation.py` (`sha256` in committed file)
- **Results:** `runs_v3/research_round232_part5_replace_isolation/results.json` (`sha256=f26853a848d8ba9c950dde397e16a19fe67a831ec3fe13831169a7ff705b3cc2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Finding:** Confirms review `c23b277` `#4` with continuous background identity sampling across `2`, `8`, and `32` simultaneous stores:

| Implementation | Stores | Samples | Mid-Exec Mismatches | Restored After | All Writes OK |
| --- | ---: | ---: | ---: | --- | --- |
| Legacy `round225_worker` swap | `2` | `59,351,302` | `29,630,292` (`49.9%`) | `True` | `True` |
| Legacy `round225_worker` swap | `8` | `42,080,270` | `32,869,018` (`78.1%`) | `True` | `True` |
| Legacy `round225_worker` swap | `32` | `48,905,920` | `34,041,637` (`69.6%`) | `True` | `True` |
| **Local `replace_local_v232`** | **`2`** | `1,290,882` | **`0`** | `True` | `True` |
| **Local `replace_local_v232`** | **`8`** | `2,151,454` | **`0`** | `True` | `True` |
| **Local `replace_local_v232`** | **`32`** | `6,506,209` | **`0`** | `True` | `True` |

- Timeout negative control passed (`replace_timeout`, predecessor preserved untouched). Next engineering step (Round 233 Phase A): wire `replace_local` directly into the writer path so `os.replace` is never swapped process-wide.

## Open Gates
- Integrate `replace_local` into `round233_worker.py` (closes `#4` inside the production writer path) and run larger `N >= 100k–1M` scaling (`#13`/`#15`).
- Independent native Windows confirmation of `round232_worker.py`.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
