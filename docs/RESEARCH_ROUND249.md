# Research Round 249

- **Review baseline:** `942f048` (independent Windows review of Rounds 247–248)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Consolidated 31-Control Strict Validation Suite (`#1–#7`, `research_round249_phaseA_31controls.py`)

- **Script:** `research_round249_phaseA_31controls.py`
- **Results:** `runs_v3/research_round249_phaseA_31controls/results.json` (`sha256=cf9ed227260a1e8583e37656a0d6e72f41318c792677fecfe58bd34ef8927e7b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`31/31` negative controls rejected** (`12/12` metadata + `19/19` storage), positive controls accepted.
- **5 newly closed review `942f048` deficiencies:**
  1. `neg_null_receipts_both` — strict `dict`, exact key set `{"op_sha", "ckpt_version", "ckpt_sha256"}`, and type checks on both `op_ledger_json` and `op_receipt_ledger_json`.
  2. `neg_wrong_ckpt_sha_both` — per-generation `ckpt_sha256` verification against recorded pre-tamper digests plus terminal disk digest match.
  3. `neg_journal_ver_1_0` — SQLite `typeof(version)`, `typeof(fid)`, `typeof(vid)` checked directly to reject genuine stored `REAL 1.0` (fixture recreates an untyped `version` column and asserts `typeof(version) == 'real'`).
  4. `neg_journal_wrong_session` — full `publications` table scan without `WHERE session_id=?` filtering.
  5. `neg_journal_wrong_payload_hash` — cross-table `payload_hash` binding against pre-tamper expectations, plus independent `value_sha256` and `prev_event_hash → event_hash` SHA-256 chain recomputation from `"GENESIS"` using original pre-write target vectors.

## Part 2 — Fine `k_σ` Multiplier Sweep on `nfcorpus` (`#11`, `research_round249_part2_ksigma_fine.py`)

- **Script:** `research_round249_part2_ksigma_fine.py`
- **Results:** `runs_v3/research_round249_part2_ksigma_fine/results.json` (`sha256=c91c48adba8c4726256bdfc444aecd957e1ed7a75361e49945eb9f67feaf6573`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Grid: `k_σ ∈ {1.625, 1.75, 1.875, 2.0}` (`k=128, p_min=8, p_max=80, C=50`, `Δ_NI = -0.005` vs `fixed_p40`):
  - `k_σ = 1.625`: **`3/4`** (`minilm_l6` fails: `Δ=+0.00003, CI95=[-0.007454, +0.007828]`, `ni=False`)
  - **`k_σ = 1.750`:** **`4/4` NI passes** (`minilm_l6` `97.56%`, `bge_small` `99.52%`, `e5_small` `98.89%` superior, `bge_base` `99.85%` superior)
  - `k_σ = 1.875`: **`4/4`** (`3/4` strictly superior `CI95 > 0`)
  - `k_σ = 2.000`: **`4/4`** (`3/4` strictly superior `CI95 > 0`)
- **Qualification:** Review `942f048` correctly noted that Round 248 Part 4 (`k_σ = 1.5`) did not establish `2.0` as the minimum viable multiplier. On `nfcorpus`, **`k_σ = 1.75`** is the minimum passing value in the `{1.625, 1.75, 1.875, 2.0}` grid; disjoint validation (`scidocs` / `fiqa`) remains open before any universal claim.

## Part 3 — `scifact` Paired CIs & Equal-Byte Frontier (`#10` & `#12`, `research_round249_part3_scifact_matched_bytes.py`)

- **Script:** `research_round249_part3_scifact_matched_bytes.py`
- **Results:** `runs_v3/research_round249_part3_scifact_matched_bytes/results.json` (`sha256=8650dfebf73d9d2fe2c317643a662a37000f526844e410508cd3c9c923bb85a2`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Zero-shot `k_σ = 1.75`** (selected on `nfcorpus` in Part 2, evaluated disjointly on `scifact`, `Δ_NI = -0.005` vs `fixed_p40`): **`4/4` NI passes (`99.30%–100.00%` ret)**:
  - `minilm_l6` (`0.514 MB`, `99.30%`): vs `p40` `Δ=+0.00120, CI95=[-0.004789, +0.007785]` (`ni=True`); vs equal-byte **`fixed_p28`** (`0.515 MB`, `97.51%`): **`Δ=+0.01157, CI95=[+0.002673, +0.022543]`** (strictly superior at matched bytes!).
  - `bge_small` (`0.699 MB`, `100.00%`): vs `p40` `Δ=+0.00667, CI95=[0.000000, +0.016667]` (`ni=True`); vs equal-byte `fixed_p50` (`0.696 MB`, `99.54%`): `Δ=+0.00333, CI95=[0.000000, +0.010000]`.
  - `e5_small` (`0.877 MB`, `99.35%`): vs `p40` `Δ=+0.01146, CI95=[+0.001460, +0.024796]` (`ni=True`); vs equal-byte `fixed_p67` (`0.875 MB`, `99.33%`): `Δ=+0.00008, CI95=[0.000000, +0.000229]`.
  - `bge_base` (`1.308 MB`, `99.94%`): vs `p40` `Δ=-0.00062, CI95=[-0.001684, 0.000000]` (`ni=True`); vs equal-byte `fixed_p44` (`1.304 MB`, `100.03%`): `Δ=-0.00062, CI95=[-0.001684, 0.000000]`.
- **Calibration `k_σ = 2.0`** (explicitly labeled calibration corpus from R248p1): `4/4` NI vs `p40`; equal-byte deltas: `minilm_l6` `+0.00187` vs `p35`, `bge_small` `+0.00333` vs `p60`, `e5_small` `0.00000` vs `p73`, `bge_base` `-0.00015` vs `p54`.
- **Key finding:** At matched physical decoded bytes, adaptive probing gives a statistically significant gain on isotropic `minilm_l6` (`+0.01157`), while tracking `fixed_p_match` closely on anisotropic encoders (`bge_small`, `e5_small`, `bge_base`).

## Part 4 — Causal Encoder-Aware Routing Fallback (`#14`, `research_round249_part4_encoder_aware_router.py`)

- **Script:** `research_round249_part4_encoder_aware_router.py`
- **Results:** `runs_v3/research_round249_part4_encoder_aware_router/results.json` (`sha256=54d6a5ccdd3d2fb18c4fd42c6d98d2ef88f17586466923267cb9213d9d4bc991`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Causal policy** (uses only index-time corpus sample `(μ_cos, σ_cos)`, zero query/qrel access):
  - `μ_cos <= 0.25` (isotropic): `adaptive(τ = 1.75 · σ_cos, p_min=8, p_max=80)`
  - `μ_cos > 0.25` (anisotropic cone): `fixed_p40`
- **Clean geometry separation** across all 8 encoder–corpus pairs (`nfcorpus`, `scifact`):
  - Isotropic (`μ_cos = 0.1326–0.2070`): both `minilm_l6` pairs route to `adaptive_1p75s`.
  - Anisotropic (`μ_cos = 0.5795–0.8195`): all 6 `bge_small`, `e5_small`, `bge_base` pairs route to `fixed_p40` (saving `2.2%–27.0%` bytes vs adaptive).
- **8-pair aggregate:**
  - Mean bytes/query: **`0.721 MB`** (router) vs `0.851 MB` (adaptive, **`-15.2%`**) vs `0.732 MB` (`fixed_p40`).
  - Mean `p99` latency: **`1.035 ms`** (router) vs `1.499 ms` (adaptive, **`-31.0%`**) vs `0.886 ms` (`fixed_p40`).
- **Honest trade-off:** Falling back to `fixed_p40` reduces `nDCG@10` retention on `nfcorpus | e5_small` (`94.78%`) and `nfcorpus | bge_small` (`96.88%`) compared with `adaptive_1p75s` — suggesting `p_fallback` should be parameterized by the target retention floor (e.g. `p=48..50`).

## Part 5 — FiQA `2076` & `10812` Per-Stage Trace (`#13`, `research_round249_part5_fiqa_trace.py`)

- **Script:** `research_round249_part5_fiqa_trace.py`
- **Results:** `runs_v3/research_round249_part5_fiqa_trace/results.json` (`sha256=236964279c47c0ffcd819e6f0d73f4170194e4815411961dc25d255b190c8ee4`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Both misses are **pure centroid-routing cutoffs** just `0.02` past `τ = 0.30` (zero SQ4 error, zero `C=50` truncation, zero reranking error):
  - **`qid=2076`** (`exact=1.0000`, `p8[p=24]=0.6131`, `p25[p=25]=0.6131`, `fixed_p36=1.0000`): `doc=184646` (exact rank `2`) sits in centroid `6` at **`c_rank=29`**, gap `0.3201` — missed by both `p_min=8` and `p_min=25`, rescued to rank `2` once probed (`fixed_p36`).
  - **`qid=10812`** (`exact=0.5856`, `p8[p=21]=0.3904`, `p25[p=25]=0.5856`, `fixed_p36=0.5856`): `doc=342756` (exact rank `3`) sits in centroid `178` at **`c_rank=24`**, gap `0.3216` — missed by `p_min=8`, rescued to rank `3` by `p_min=25`.

## Part 6 — `p_fallback` Pareto Frontier for `μ_cos ≤ 0.25` Router (`#14` follow-up, `research_round249_part6_pfallback_sweep.py`)

- **Script:** `research_round249_part6_pfallback_sweep.py`
- **Results:** `runs_v3/research_round249_part6_pfallback_sweep/results.json` (`sha256=e4f5a66e62542f79c5183b1203610f25ff2e8063fc4ceb86add2aa607800d3ed`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **8-pair aggregate vs pure `adaptive(1.75σ)`** (`0.856 MB`, `p99=1.827 ms`):
  - `p_fallback=40`: `0.722 MB` (`-15.6%`), `p99=1.228 ms` (`-32.8%`), `ret mean=98.44%`, `min=96.54%`.
  - **`p_fallback=48` (Pareto sweet spot):** **`0.783 MB` (`-8.5%`), `p99=1.356 ms` (`-25.8%`), `ret mean=98.99%`, `min=97.71%`** (`6/6` anisotropic pairs `>= 97.80%`, `5/6` `>= 98.71%`).
  - `p_fallback=56`: `0.843 MB` (`-1.5%`), `p99=1.474 ms` (`-19.3%`), `ret mean=99.19%`, `min=97.71%`.
  - `p_fallback=64`: `0.902 MB` (`+5.4%`), `p99=1.665 ms` (`-8.9%`), `ret mean=99.33%`, `min=97.71%`.

## Part 7 — 1M-Doc Authenticated GPU Serving with Live Authorization Churn (`#15`, `research_round249_part7_1m_live_auth.py`)

- **Script:** `research_round249_part7_1m_live_auth.py`
- **Results:** `runs_v3/research_round249_part7_1m_live_auth/results.json` (`sha256=ff428765021d6396ae16f5c7ddb22eda1be50e91e8be424c075e8df9ae63bd6d`, `MANIFEST.sha256: OK`, `all_ok=true`, `total_disclosures=0`)
- **Setup:** `128` real `scifact` queries encoded with `all-MiniLM-L6-v2`; starts at `20%` revoked and toggles `500` docs **before every request** with full H2D mask transfer timed explicitly.
  - **`100,000` real docs (`real_100k_fiqa_tcov_minilm.npz`):**
    - `gpu_fp32`: `tot=0.628 / 1.007 ms` (`h2d=0.106 ms`), `peak_vram=179.35 MB`, `0` disclosures.
    - `gpu_fp16`: `tot=0.299 / 0.454 ms` (`h2d=0.044 ms`), `peak_vram=106.48 MB`, `99.84%` top-10 set, **`88.28%` exact ordered top-10**, `0` disclosures.
  - **`1,000,000` docs (explicitly labeled `sign_flipped_augmentation_of_real_100k`):**
    - `gpu_fp32`: `tot=4.122 / 5.976 ms` (`h2d=0.193 ms`), `peak_vram=1,505.43 MB`, `0` disclosures.
    - `gpu_fp16`: `tot=2.147 / 2.489 ms` (`h2d=0.177 ms`), **`peak_vram=769.19 MB`**, `99.92%` top-10 set, **`87.50%` exact ordered top-10**, `0` disclosures.

## Open Gates
- Independent native Windows review of Round 249 (`#1–#7` `31/31` validator controls + `#10–#15` research artifacts) and Windows-only items `#8–#9` (SQLite deadline/commit & recovery convergence).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
