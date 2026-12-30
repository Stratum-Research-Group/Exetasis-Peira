# Research Round 253

- **Review baseline:** `2844ff1` (independent Windows review of Round 252)
- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Phase A — Complete Queue Accounting & Sparse CUDA Boundary Expansion (`#2–#5`, `research_round253_phaseA_queue_and_sparse_gpu.py`)

- **Script:** `research_round253_phaseA_queue_and_sparse_gpu.py`
- **Results:** `runs_v3/research_round253_phaseA_queue_and_sparse_gpu/results.json` (`sha256=b0c6068331f87a6071f8953e5680ae9f0cd5071b533f6b0b0d405129facb5c01`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Queue batch accounting (`#2`):** `pos=True`, **`3/3` negatives rejected** (`[0,0,2]` → `duplicate_qid_in_batch`, `[0,9,2]` → `invalid_or_unscheduled_qid`, `[0,2]` → `batch_schedule_mismatch`).
- **Sparse GPU boundary expansion (`#4–#5`) on real CUDA (`RTX 5060 Ti`):**
  - Reproduced review `2844ff1`'s exact finding: raw `sc_masked >= kth_val` returned **`10` ineligible IDs** whenever `eligible_count < C=20` (`{0, 1, 4, 9, 10, 19}`).
  - Fixed by explicit eligibility intersection: **`(~rev_g) & (sc_masked >= kth_val)`** → **`0` ineligible IDs returned and `9/9` exact `min(10, eligible_count)` ascending global-ID matches!**

## Part 2 — Cost-Neutral `F_eff` Entropy Routing Law (`#14`, `research_round253_part2_budgeted_feff_law.py`)

- **Script:** `research_round253_part2_budgeted_feff_law.py`
- **Results:** `runs_v3/research_round253_part2_budgeted_feff_law/results.json` (`sha256=fe0882ac060f31daa633e4effd07b33e80afc0a6ac023d33c3bdc19ef17c1c09`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Bisected `k_0` on **500 calibration queries ONLY** subject to `E[B_adaptive] <= E[B_baseline]` for `τ(q) = σ_cos [k_0 + β (exp(H(q))/K - F_bar_cal)]`; evaluated zero-shot on **500 held-out BEIR `scidocs` queries** (`K=128`, `all-MiniLM-L6-v2`):
  - `β=0.0` (`k_0=1.750`): `0.744 MB (+0.00%)`, `99.54%`, `miss=8`.
  - `β=0.5` (`k_0=1.661`): `0.744 MB (-0.03%)`, `99.61%`, `miss=8`, `Δ=+0.00014, CI95=[0.000000, +0.000408]`.
  - `β=1.0` (`k_0=1.564`): `0.744 MB (-0.02%)`, `99.61%`, `miss=8`, `Δ=+0.00014, CI95=[0.000000, +0.000408]`.
  - **`β=2.0` (`k_0=1.346`):** **`0.739 MB (-0.63%)`**, **`99.63%`**, `miss=8`, **`Δ=+0.00018, CI95=[0.000000, +0.000533]`** (fewer bytes & higher retention, zero regressions!).
  - `β=4.0` (`k_0=0.883`): `0.739 MB (-0.71%)`, `99.26%`, `miss=11`, `Δ=-0.00060` (over-redistributed; brackets interior optimum at `β ∈ [1.0, 2.0]`).

## Part 3 — Sparse-Safe 1M Distinct Real BEIR `nq` Benchmark (`#15`, `research_round253_part3_real_1m_nq_sparse_safe.py`)

- **Script:** `research_round253_part3_real_1m_nq_sparse_safe.py`
- **Results:** `runs_v3/research_round253_part3_real_1m_nq_sparse_safe/results.json` (`sha256=6ebfc66fbc8616fd434f93a039503590b65810e1478e15208f65d50c6f9713ed`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Re-runs the cached **`1,000,000` distinct real BEIR `nq`** corpus (`~/.cache/exetasis_beir/real_1m_nq_minilm_fp16.npy`, zero augmentation) using the corrected sparse-safe selection rule **`(~m_g) & (sc16 >= kth_val)`** (`C=20`):
  - Exact ordered agreement vs independent CPU FP32 `np.lexsort` reference: **`128/128 (100.0%)`**.
  - `sparse_4_eligible_ok=True` (exact 4 allowed IDs), `empty_0_eligible_ok=True` (exact `[]`).
  - `p50=8.127 ms`, `p99=9.420 ms`, **`peak_vram=767.28 MB`**, `0` disclosures.

## Part 4 — Dependency-Aware Paired Entropy AUC-Difference Bootstrap (`#13`, `research_round253_part4_paired_entropy_ci.py`)

- **Script:** `research_round253_part4_paired_entropy_ci.py`
- **Results:** `runs_v3/research_round253_part4_paired_entropy_ci/results.json` (`sha256=24f490da494e196f2921619aea642e4fc1c1d9027e4e2de327c064ce3ba03a18`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Corpus-stratified, query-clustered `2,000`-resample bootstrap keeping each query's `K=128` and `K=256` observations paired (`856` unique queries = `217 fiqa + 639 scidocs`, `1,712` observations):
  - **`AUC(H_norm) - AUC(H_raw)`:** **`+0.0453, CI95=[+0.0204, +0.0710]`** (strongly significant!)
  - **`AUC(F_eff) - AUC(H_raw)`:** **`+0.0506, CI95=[+0.0192, +0.0838]`** (strongly significant!)
  - `AUC(F_eff) - AUC(H_norm)`: `+0.0052, CI95=[-0.0029, +0.0136]` (indistinguishable).

## Part 5 — `nfcorpus | e5_small` Worst-Seed Decomposition (`#12`, `research_round253_part5_e5_nfcorpus_decomp.py`)

- **Script:** `research_round253_part5_e5_nfcorpus_decomp.py`
- **Results:** `runs_v3/research_round253_part5_e5_nfcorpus_decomp/results.json` (`sha256=bafeab34a2bd5a1ef6aa6577ca67c5e7de49aa7a0c4bb4afc04f237685fd2bcd`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Worst seed at `p=64` (`seed=902`, `96.70%` ret): **`23` centroid-routing misses, `0` SQ4 truncation misses, `0` rerank misses** (100% pure routing cutoff).
- Corrective sweep across all 5 seeds `[901..905]`:
  - `p=64`: `mean=98.14%`, `min=96.70%` (`meets_97=False`).
  - **`p=72`:** **`mean=98.45%`, `min=97.29%` (`meets_97=True`)**.
  - **`p=80`:** **`mean=99.33%`, `min=98.77%` (`meets_97=True`)**.
  - `p=96`: `mean=100.17%`, `min=99.87%` (`meets_97=True`).

## Part 6 — Constant-Probe-Fraction (`f=0.25`) `K`-Invariance on `fiqa` (`#10`, `research_round253_part6_fiqa_const_frac.py`)

- **Script:** `research_round253_part6_fiqa_const_frac.py`
- **Results:** `runs_v3/research_round253_part6_fiqa_const_frac/results.json` (`sha256=dec6a185cdebf67532ca7b6c511772c9e33103a84dec341c06f1ae9701a43ebb`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Replicates R252p6 (`scidocs`) on **`fiqa`** (`57,638` docs, `324` held-out q, 3 paired seeds `[11, 22, 33]`):
  - `minilm_l6`: `K=64/p=16` `3.220±0.0944 MB` / `99.25±0.52%`; `K=128/p=32` `3.297±0.0315 MB` / **`99.55±0.38%`**; `K=256/p=64` `3.514±0.0351 MB` / `99.35±0.42%`.
  - `bge_small`: `K=64/p=16` `3.210±0.0685 MB` / `98.83±0.65%`; `K=128/p=32` `3.492±0.1444 MB` / **`99.13±0.17%`**; `K=256/p=64` `3.622±0.0680 MB` / `99.06±0.14%`.
- **Combined (`scidocs` + `fiqa`):** **`4/4` `(corpus, encoder)` pairs peak at `K=128`** and stay invariant within `~0.3–0.4 pp` across a `4×` range of `K` when `probe_frac` is held constant.

## Part 7 — Independent Pre-Write `policy_hash` Derivation & `49/49` Suite (`#1`, `research_round253_part7_independent_49controls.py`)

- **Script:** `research_round253_part7_independent_49controls.py`
- **Results:** `runs_v3/research_round253_part7_independent_49controls/results.json` (`sha256=f309114de7ea440e71742774471a5a0b49298d626e084c4007e7b88c000c7399`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Result:** **`49/49` negative controls rejected** (`12/12` metadata + `37/37` storage), `positive=True`, `repeated_fact_positive=True`.
- **Item `#1` closed:** Both validation fixtures now derive `exp_payload_hashes[op]` **strictly before calling the worker** via `_derive_policy_hash_prewrite(...)` — zero reads from `proposals` to construct any expected hash, digest, vector, revision, or charge.

## Part 8 — Linux 48-Trial SQLite Deadline Matrix (`#7`, `research_round253_part8_linux_deadline_matrix.py`)

- **Script:** `research_round253_part8_linux_deadline_matrix.py`
- **Results:** `runs_v3/research_round253_part8_linux_deadline_matrix/results.json` (`sha256=aba3c2cf6e5867e28cffdf26a4cd2535f268a170c5ddc24a0f854d9a23126c49`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **48/48 timely** (`sqlite=3.55.0`, `{25, 50, 100, 200} ms × {DELETE, WAL} × {reader, writer} × 3`, NO injected delays) using `timeout=0.0`, `PRAGMA busy_timeout=0`, and a single monotonic remaining-time retry loop across `BEGIN IMMEDIATE` and `COMMIT`:
  - `timely_commit`: **`12/48`** (all `WAL | reader`: **`0.09–0.15 ms`**).
  - `timely_timeout`: **`36/48`** (max overshoot **`+0.13 ms`**).
  - `late_commit`: **`0/48`**, `late_timeout`: **`0/48`**.
- **Next engineering step:** Promote this exact bounded retry pattern into a versioned worker (`round254_worker.py`) for independent native Windows verification.

## Open Gates
- Independent native Windows review of Round 253 (`f52a862..` — `#1–#5`, `#7` Linux ref, `#10`, `#12–#15`).
- Items `#6`, `#8–#9`: Integrate the `busy_timeout=0` monotonic retry pattern into a versioned worker and re-verify the 48-trial matrix on native Windows alongside repeated post-`COMMIT` interruption.
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
