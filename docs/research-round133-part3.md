# Research Round 133 (Part 3) — End-to-End Retrieval with Real `btrfs` Backing-Store Reads & Hard Page Faults

Addresses High item **#6** from review commit `004baee` against parent `9fcb318355e8553f6812dd1cefe6f0f5d0c92757`.

## Why Round 132 saw zero physical reads

`tempfile.TemporaryDirectory()` defaulted to `/tmp` (**`tmpfs`**, RAM-backed), where `POSIX_FADV_DONTNEED` is a no-op. Placing the `153.6 MB` (`N = 100,000, d = 384`) FP32 corpus on **`/dev/mapper/root` (`btrfs`, `/home`)** induces genuine page-cache eviction, real `/proc/self/io` `read_bytes`, and real `ru_majflt` hard faults without root or machine-wide cache changes.

## Summary

- **Script:** `research_round133_part3.py` (`OPENBLAS_NUM_THREADS=2`, `3.59s`, `script_sha256`: `037b3ce48c14da712b4bc079363d46ef479cf5e7481a1944872f8ff0b098c652`).
- **Artifact:** `runs_v3/research_round133_part3/results.json` (`SHA-256: ce48eba51746a2aab3d31a2bbb338b12ec3058e31ee8b90bdaa285c861e9ce10`, `MANIFEST.sha256`: `results.json: OK`).
- **Candidate construction (INT4 scan over 100k vectors):** `387.62 ms` total (`1.550 ms/query`).
- **Exact FP32 winner agreement:** **`250 / 250`** across all 8 cells.

## Real backing-store results (`btrfs`, `153.6 MB` corpus, `n_q = 250`)

| Policy | Evicted | Rerank `p50` | Rerank `p95` | Rerank `p99` | End-to-end `p95` | Major faults | `read_bytes` |
|---|---|---:|---:|---:|---:|---:|---:|
| `evicted_memmap_f16` | Yes | `0.033 ms` | `0.672 ms` | `11.867 ms` | `2.222 ms` | **`54`** | **`153,456,640 B`** |
| `evicted_memmap_adapt` | Yes | `0.031 ms` | `0.492 ms` | `4.822 ms` | `2.042 ms` | **`54`** | **`153,600,000 B`** |
| `evicted_memmap_f32` | Yes | `0.031 ms` | `0.306 ms` | `9.428 ms` | `1.857 ms` | **`55`** | **`153,600,000 B`** |
| **`evicted_coalesced_f16`** | Yes | `1.398 ms` | **`1.721 ms`** | **`1.911 ms`** | `3.271 ms` | `0` | **`22,978,560 B`** |
| `evicted_coalesced_f32` | Yes | `2.665 ms` | `3.352 ms` | `4.855 ms` | `4.902 ms` | `0` | `40,349,696 B` |
| `evicted_direct_f16` | Yes | `1.497 ms` | `2.101 ms` | `2.990 ms` | `3.652 ms` | `0` | `22,978,560 B` |
| `warm_memmap_f16` | No | `0.024 ms` | **`0.042 ms`** | **`0.049 ms`** | **`1.592 ms`** | `0` | `0 B` |
| `warm_memmap_f32`\* | No | `0.033 ms` | `0.967 ms` | `5.846 ms` | `2.518 ms` | `53` | `130,621,440 B` |

*\*`warm_memmap_f32` faulted in the remaining `130.6 MB` (`153.6 MB - 23.0 MB`) not yet cached by the preceding `f16` passes.*

## Key engineering takeaways

1. **Page-coalesced `pread` cuts backing-store I/O `6.68×`** (`22.98 MB` vs `153.46 MB` for evicted `memmap_f16`), eliminates the `11.87 ms` `p99` mmap fault tail (`1.91 ms` `p99`!), and beats per-candidate `direct_pread_f16` (`1.721 ms` vs `2.101 ms` `p95`, **`-18.1%`**).
2. **When warm in RAM**, `memmap_f16` dominates (`0.042 ms` rerank `p95`, `1.592 ms` end-to-end `p95`, `0 B` physical reads).
3. **Rule of thumb:** use `memmap_f16` when the FP32 corpus fits in RAM; use **page-coalesced `pread` (`f16`)** when cold/memory-constrained to avoid `6.7×` readahead amplification and tail-latency spikes.
