# Research Round 139 (Part 2) — Migration with Real Process Exits & End-to-End Retrieval Benchmark

Completing Round 139 items `#4` and `#6` from review **`90e45f1`** (parent commit **`d586610efa9183875017d055308e859bb649e3ef`**).

## Artifacts & Verification
- **Worker:** `round139_worker.py` (SHA-256: `3ef4355c29b8f66e4eae65a2b776c1c3de406f143c6ad16cdfbd22f3d3844326`)
- **Script:** `research_round139_part2.py` (SHA-256: `051de27ea10ed87d2c176862979ba1f3ee2f2d61e099570a40cb977cd033c532`)
- **Results:** `runs_v3/research_round139_part2/results.json` (SHA-256: `f8450f5a9bebd0915b65eece8f43093309db0612d80bf11d6515a8537f1a021b`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `30.71 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary

### #4 (High) — Migration of Damaged Histories Combined with Genuine OS Process Exits
Tested `120` legacy stores combining `empty`/`negative` `round134_worker` faults and `round135_worker` successors (both `-0.30` gain-reversal corrections and `+0.30` forward increments), forced to exit via `os.fork()` + `os._exit(73)` across all four repair cuts, followed by retry and unrelated `fact 1` writes.

| Repair Cut | Passed / Total | Exit Code `73` |
| --- | ---: | ---: |
| `after_repair_mem_replace` | `30 / 30` | `30 / 30` |
| `after_repair_idx_save` | `30 / 30` | `30 / 30` |
| `after_repair_journal` | `30 / 30` | `30 / 30` |
| `after_repair_status` | `30 / 30` | `30 / 30` |
| **Total** | **`120 / 120`** | **`120 / 120`** |

Every single store had `failures = []`, `mem[affected] = 0.0`, `idx[affected] = 0.0`, `mem[1] = 0.3`, `succ.status = 'needs_revalidation'`, `ckpt_version == journal_count`, and zero extra risk spend on retry (`ok: true`).

### #6 (High) — End-to-End Search + Rerank (`100k × 384`, Unified Norm-Scaled FP32-Safe Bounds)
Full end-to-end timing including scan, bound construction, candidate selection, and exact FP64 smallest-ID rerank across `250` held-out queries (`50` for Python-unpacked tiled INT4).

Resident array bytes (excluding Python/OS overhead):
- `direct_fp32`: **`153.6 MB`**
- `packed_int4 + metadata`: **`21.8 MB`** (`85.8%` smaller)
- `predecode_int4 + metadata`: **`156.0 MB`**

| Workload | `direct_fp32` `p50 / p95` ms (Agree) | `predecode_int4` `p50 / p95` ms (Cands, Agree) | `tiled_packed_int4` `p50 / p95` ms (Agree) |
| --- | --- | --- | --- |
| `original` | **`5.76 / 6.40 ms`** (`250/250`) | `10.19 / 13.02 ms` (`4,683`, `250/250`) | `77.53 / 114.22 ms` (`50/50`) |
| `similar_0.010` | **`5.77 / 6.46 ms`** (`250/250`) | `7.39 / 8.83 ms` (`100`, `250/250`) | `79.00 / 92.30 ms` (`50/50`) |
| `near_dup_0.003` | **`5.89 / 6.90 ms`** (`250/250`) | `7.39 / 8.36 ms` (`100`, `250/250`) | `76.33 / 89.98 ms` (`50/50`) |

**Honest conclusion:** When the full FP32 matrix fits in RAM (`153.6 MB`), `direct_fp32` BLAS remains faster end-to-end (`6.40–6.90 ms` `p95`) than `predecode_int4` (`8.36–13.02 ms`) and Python-unpacked `tiled_packed_int4` (`89.98–114.22 ms`). Packed INT4 + exact-score cutoffs are justified specifically under **strict RAM caps** where `21.8 MB` fits in memory and `153.6 MB` does not (or once replaced with a fused C/SIMD INT4 dot-product kernel).
