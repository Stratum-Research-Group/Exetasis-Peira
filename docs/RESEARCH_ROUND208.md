# Round 208 Research Results (Review Baseline `717aa13`)

- **Base commit:** `1f183af52683533953e10d7f0617197b4220188b`
- **Review baseline:** `717aa13` (Round 207 independently reviewed + 15-item Round 208 overnight programme)
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent Round 209 review.
- **Frozen shared worker:** `round208_worker.py` (`sha256=bbb3fef8c5ef17ff991d8a6d3cc581edb671809cc02e2fd38250a4701c7010be`) — verified identical across all **4** Round 208 manifests (`phaseA`, `phaseB`, `phaseC`, `part4`).

## Item-by-Item Status (15-Item Programme)

| # | Investigation | Status | Key Verified Evidence |
| ---: | --- | --- | --- |
| 1 | Unified publication locking (`v186`/`v207`) | **Completed** | `1,000` randomized interleavings via `unified_staged_worker_v208`: **`0` inconsistencies** |
| 2 | Conflicting version ownership | **Completed** | `8` competing writers at same version: **`1` accepted, `7` rejected** |
| 3 | Complete durable-state consistency | **Completed** | `durable_sha_match=true` (checkpoint SHA-256 == sidecar SHA-256) |
| 4 | Integrated crash recovery (`5 × 100`) | **Completed** | **`500/500`** `SIGKILL` recoveries + idempotent replay |
| 5 | Authoritative ranking provenance | **Completed** | `store-A` `reason=null`; spoofed `store-B`/`store-C` → `ranking_store_provenance_mismatch`; wrong digest → `ckpt_digest_mismatch` |
| 6 | Strict response schema | **Completed** | All 7 negative controls rejected (missing, extra, bool, dup, overlap, comb mismatch, revs mismatch) |
| 7 | Dynamic concurrent lifecycle (64k) | **Completed** | **`64,000/64,000`** served, **`0` errors** across 2 stores & all 7 nonempty change combos |
| 8 | Long-duration memory stability (10k) | **Completed** | `10,000` lifetimes: `retained_lock_entries=0`, `rss_delta_kb=4636` |
| 9 | Selective precision + Higham bound | **Completed** | `10,000` synthetic near-ties: `0` mismatches (`10,000` Higham fallbacks); `57,638`-doc MiniLM: `0` mismatches, `mean_rows_converted=0.4` (`42.389 ms` uncached `x_norms` vs `4.421 ms` `fixed_1e-5` and `20.193 ms` `fp64_ref`) |
| 10 | Sparse retrieval correctness (`0%–100%`) | **Completed** | Exact deterministic tie ordering at all 7 densities (`0.0` to `1.0`) on `100,000` docs |
| 11 | GPU FP16/FP32/FP64 Quora displacement | **Completed** | `200q`: `50k` `FP16 vs FP64`: `23` ord / `3` set, `FP32 vs FP64`: `1` ord / `0` set; `523k` `FP16 vs FP64`: `38` ord / `5` set, `FP32 vs FP64`: `9` ord / `0` set |
| 12 | Prospective external validation | **Completed (reused prereg)** | `prereg_round208.json` (`sha256=682504125d38dd5bd7fa447bb1a8119a1523f177863fb2d5da0a83afb848a60e`) anchored before reading dataset JSONs |
| 13 | Dormant-memory utility frontier $U(p,w)$ | **Completed** | Identical phase transition on both Quora 523k splits: `p9` (`w≤0.025`) → `p8` (`w=0.05`) → `p7` (`w=0.10–0.25`) → `global_p0` (`w≥0.50`); SciDocs 25k: `p9` only feasible policy |
| 14 | Natural corpus expansion (`50k/100k/250k/523k`) | **Completed** | `50k→100k`: `global +544/−5` (`+539`), `p9 +502/−18` (`+484`); `100k→250k`: `global +1282/−32` (`+1250`), `p9 +1147/−90` (`+1057`); `250k→523k`: `global +2049/−73` (`+1976`), `p9 +1851/−146` (`+1705`) |
| 15 | Warm serving economics (`1,000` reqs/size) | **Completed** | `57,638`: `p50=4.036 ms`, `p95=4.901 ms`, `p99=5.261 ms`, `0/20` mismatches; `100,000`: `p50=7.459 ms`, `p95=8.939 ms`, `p99=10.727 ms`, `0/20` mismatches |

## Artifact & Script Provenance

| Phase | Script | Script SHA-256 | Result File | Result SHA-256 | Manifest |
| --- | --- | --- | --- | --- | --- |
| Phase A | `research_round208_phaseA.py` | `61109bba39f29a71f6f156eccba813ef1d2fb460b5538e478e510d515340a4f4` | `runs_v3/research_round208_phaseA/results.json` | `5ab1305be6e57d9ef8ec69b92f6a8c46a1d2f2ea19bc6b1e39108d6156b65ce8` | `OK` |
| Phase B | `research_round208_phaseB.py` | `931af9b1bc13f682343ad67a4c2f80a015099770cbe9e752765457b8f01bed76` | `runs_v3/research_round208_phaseB/results.json` | `5985782e212b58bbc28a7bb010ee862e6a4e7475db436679e5faf2b071c225b2` | `OK` |
| Phase C | `research_round208_phaseC.py` | `722fecfcb8f149fd79296dc186a5318951b488996117b3a2aaa0070a7efd8b54` | `runs_v3/research_round208_phaseC/results.json` | `6691b83836c2f5a5e0b79abbb1256bbad72ca115e96d432132377715199a8c88` | `OK` |
| Part 4 (`#11/#14`) | `research_round208_part4.py` | `63b710e443348968b2420ab71bd18d5afd01ac29920cfae1d7f7da7c62cd1ee6` | `runs_v3/research_round208_part4/results.json` | `0012ff65157851a52ece28432cf330f4eaa7fcb9c7e73735b8c343808091659f` | `OK` |

## Verification & Open Gates

- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.708s`).
- **Open gates:**
  - Native Windows confirmation of `unified_staged_worker_v208`, `query_bound_snapshot_v208`, and `validate_response_schema_v208` remains open for independent Round 209 review.
  - Precomputing `x_norms` once at index load would remove the uncached `42.389 ms` overhead in `rerank_uncertainty_bound_v208`.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
