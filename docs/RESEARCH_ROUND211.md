# Round 211 Research Results

- **Base commit:** `04f8f4cb996ff97b4ae44904f7f742a363809e9c`
- **Status:** **Shadow mode maintained** for autonomous permanent writes and shared production serving pending independent native Windows verification.
- **Frozen shared worker:** `round211_worker.py` (`sha256=3c515b421ddc8cee6a88d4e9a17f3f5f4e85b45607f0c666351517c8a111e5ab`) — frozen before Phase A execution.

## Phase A — Round 210 Phase B `#9` Non-Commit Sidecar Guard (`research_round211_phaseA.py`, `0.101s`)

- **Script:** `research_round211_phaseA.py` (`sha256=443c6f5bac062742dab15cf4eb7d7f4e440eafb62fe3af89c40e1106180aeaee`)
- **Results:** `runs_v3/research_round211_phaseA/results.json` (`sha256=8812a80b55fec488d1e80595c355720cd7e7eb1e0ce0ae0f344c522801d3b86a`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Root cause fixed:** `unified_staged_worker_v211` verifies `db_ver_after == new_ver` inside the unified lock immediately after `unified_staged_worker_v186`. Non-commits (e.g., `awaiting_evidence`) return `reason="staged_not_committed"` without advancing `.meta.json` or recording `op_ledger_json`.
- **Non-commit guard (`awaiting_evidence` on zero `Xa, Ya`):** `reason="staged_not_committed"`, `db_ver=1`, `meta_ver=1`, `ok=true`.
- **8-process barrier race (`mp.Barrier(8)`, valid evidence arrays):** `winners=1`, `db_ver=2`, `meta_ver=2`, `sha_consistent=true`, `ok=true`.

## Part 2 — Preregistered Untouched External BEIR Collection (`webis-touche2020`, `78.33s`)

- **Script:** `research_round211_part2.py` (`sha256=7dd8e418bea7777f58eb0fae60231c4844018cc67ec1caaa42ad7337985b4c66`)
- **Prereg (anchored BEFORE download):** `runs_v3/research_round211_part2/prereg_round211_external.json` (`sha256=cfe19812236dbcd0e8bb254d051391b9cee628de2ff55e923df0157a191cfc9e`, `MANIFEST.sha256: OK`)
- **Results:** `runs_v3/research_round211_part2/results.json` (`sha256=e208528144d63aa100505989513b00924600707c438b722f85b0c8d866416735`, `MANIFEST.sha256: OK`)
- **Dataset:** `webis-touche2020` (`50,000` docs, `n_queries=49`, `total_overlap=1` — 1 normalized query match with `quora`, 0 with the other 6 collections).
- **Honest gate verdict:** **`pass_5pct_gate=false`**, **`pass_1pct_gate=false`** due to insufficient statistical power (`mean_base_ok=45.8` — even `active_only_10_0` with `0` losses has `max_ub95=0.06582 > 0.05`!).
- **Directional utility:** All score-merged policies improved nDCG@10 (`0.42402 → 0.44381–0.47870`) and dormant Hit@10 (`0.45306–0.74286`); `p9_merged` achieved `ΔU(w=0.10)=+0.04123`, `max_losses=1`, `max_ub95=0.10334`.

## Verification & Open Gates

- **Shared worker consistency:** Both Round 211 manifests (`phaseA`, `part2`) report exact `worker_sha256=3c515b421ddc8cee6a88d4e9a17f3f5f4e85b45607f0c666351517c8a111e5ab`.
- **Unit tests:** `OPENBLAS_NUM_THREADS=2 ~/clutch-venv/bin/python -m unittest test_manifold_v1 test_manifold_v2` → `60/60 OK` (`0.552s`).
- **Open gates:**
  - High-power untouched external confirmation (`n >= 500` baseline-hit queries) remains open (`webis-touche2020` has only `49` test queries).
  - Native Windows confirmation of `round210_worker.py` and `round211_worker.py` cannot execute on this Linux host and remains open for independent review.
  - Autonomous permanent writes and shared production serving remain in **shadow mode**.
