# Research Round 140 (Part 2) — Evidence-Based Revalidation, Disk-Mapped Rerank & LUT Tile Sweep

Completing Round 140 items `#4`, `#5`, and `#6` from review **`cdd6bd9`** (parent commit **`7567beb20f2bf7c2a1c1327c3c69a619f8064ac7`**).

## Artifacts & Verification
- **Worker:** `round140_worker.py` (SHA-256: `25cfe863c32e8159bd5f2916e2377eec11b3a3cc80149da6919d83783853dc02`)
  - Re-verified Part 1 (`runs_v3/research_round140/results.json`, SHA-256: `918200e015957500fb0409ed08688e5756f9a2687b79a7d55ac76971739380ed`, `480/480` crossed exits & `12/12` nonzero origins OK).
- **Script:** `research_round140_part2.py` (SHA-256: `b596f99491deb73bb0024e2f2d4e62c06884dc769804091d400bc24a068326e2`)
- **Results:** `runs_v3/research_round140_part2/results.json` (SHA-256: `ae28644170bcd65b92a1e683a7e9b46c728dcb3ac6b23aae8a5431fdd144d6e3`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `56.03 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Results Summary

### #4 (High) — Evidence-Based Successor Revalidation
| Scenario | Old Request Replay | Fresh Replacement Decision (`rev 1 → 2`) | New Publications | Final `mem[0]` | OK |
| --- | --- | --- | ---: | ---: | --- |
| `harmful_correction_rejected` | `needs_revalidation` | **`reject`** | `0` | `0.000` | `true` |
| `helpful_forward_accepted` | `needs_revalidation` | **`accept`** | `1` | `0.300` | `true` |

Replaying the suspended original request never spends extra risk budget or alters state; a fresh replacement proposal against the repaired base `0.0` is accepted only when justified by evidence.

### #5 (High) — Disk-Mapped Exact Rerank on Real Linux `btrfs` (`100k × 384`, `50` Queries)
Resident packed INT4 index (`21.8 MB`) + disk `pread` for exact FP64 reranking on survivors only vs disk-mapped `direct_fp32` (`153.6 MB`):

| `fadvise` | `mmap_fp32` `read_bytes` (`p95`) | `packed + pread` `read_bytes` (`p95`) | Backing I/O Saving | Exact Winners |
| --- | --- | --- | ---: | --- |
| `POSIX_FADV_NORMAL` | `153.60 MB` (`22.27 ms`) | `56.64 MB` (`231.09 ms`) | **`-63.1%`** | `50/50` |
| `POSIX_FADV_RANDOM` | `153.60 MB` (`8.67 ms`) | **`7.77 MB`** (`253.71 ms`) | **`-94.9%`** | `50/50` |

### #6 (High) — Pure-NumPy LUT vs `_unpack_int4` Tile Sweep (`100k × 384`, `30` Queries)
`max_unpack_diff = 0.0` (numerically identical).

| Tile Size | Scratch MB | Baseline `_unpack_int4` `p95` ms | LUT Gather `p95` ms | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `1,024` | `1.57 MB` | **`57.79 ms`** | `180.77 ms` | `0.32×` |
| `4,096` | `6.29 MB` | `60.09 ms` | `172.47 ms` | `0.35×` |
| `16,384` | `25.17 MB` | `128.73 ms` | `350.99 ms` | `0.37×` |
| `32,768` | `50.33 MB` | `137.63 ms` | `286.98 ms` | `0.48×` |

**Honest negative result:** NumPy's per-element LUT gather (`lut[pk & 0x0F]`) is `2.1×–3.1×` slower than `_unpack_int4`. Within pure NumPy, `tile = 1,024–4,096` (`1.57–6.29 MB` scratch) is fastest; beating `direct_fp32` on latency requires a compiled C/SIMD fused INT4 dot-product kernel.
