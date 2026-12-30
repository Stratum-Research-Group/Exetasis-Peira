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

## Open Gates
- Round 232 remaining priorities: `#2` (120-response independent delta reconstruction), `#4` (operation-local `os.replace` isolation), `#13` (frozen `sqrt_log_N` vs bounded `tanh(a + b sqrt(ln N))` at larger $N$).
- Independent native Windows confirmation of `round232_worker.py`.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
