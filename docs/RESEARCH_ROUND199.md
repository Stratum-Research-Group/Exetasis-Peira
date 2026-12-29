# Research Round 199 — Review `485db19` Response

- **Review baseline:** `485db19` (`Round 198 independently reviewed`; confirmed `600/600` real Windows atomic replacements)
- **Code baseline commit:** `2155782b10480f59c5b267fd55703d746e2bee9d`
- **Artifacts:** `runs_v3/research_round199/results.json` (`sha256=7991ef88ab840f761d1164ae8bb02349f76f987963a691f4901c1f532e1031f1`), verified via `MANIFEST.sha256`
- **Scripts:** `round199_worker.py`, `research_round199.py`
- **Unit tests:** `60/60 OK`
- **Deployment status:** Autonomous permanent writes and shared production serving remain in **shadow mode**.

## Summary of All 7 Round 199 Recommendations

| # | Priority (`485db19`) | Status | Key Verified Evidence |
|---|---|---|---|
| 1–3 | Integrated bounded retry + full per-gen oracle + transition availability | **Verified** | `publish_gen_with_retry_v199` under simulated `WinError 5`: **`gen={1: 79, 2: 95, 3: 3,791}`**, **`served=3,965/4,000`**, **`err=0`**, **`corrupted_len10_rejected=True`**, **`avail_3_of_4000_rejected=True`**. |
| 4 | Separated physical memory accounting | **Resolved** | `accounting_report_v199` (order-independent `fwd == rev`): `unique_ndarray_bytes=512`, `unique_mmap_handle_bytes=2,560`, `unique_file_span_bytes=1,536`. |
| 5 | Real rank-10 numerical instability (`57,638` docs, `200` queries) | **Verified** | Real MiniLM embeddings: **`min_rank10_11_margin=1.34e-05`**, **`order_mismatches=0/200`**, **`set_mismatches=0/200`**. |
| 6 | Frozen dormant utility policy (`w_adopt=0.10`, `ub95<=0.05`) | **Verified** | Disjoint Quora: **`ΔU=+0.08211`** (`ub95=0.00654`, pass); SciDocs: **`ΔU=+0.00375`** (`ub95=0.04615`, pass). |
| 7 | Validated latency gate (`summarize_validated_latency_v199`) | **Verified** | All-refused latency run rejected (`True`). `57,638` docs → cold **`838.241 ms`**, Y-only **`26.365 ms`**, warm **`4.555 ms`**; `100,000` docs → cold **`1,229.293 ms`**, Y-only **`48.914 ms`**, warm **`7.855 ms`**. |
