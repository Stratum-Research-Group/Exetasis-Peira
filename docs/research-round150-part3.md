# Research Round 150 (Part 3) — Compiled Fused-Packed C `INT8` vs `INT4` vs `FP32` Under Cgroup v2 `btrfs` Memory Pressure

Partial progress toward review **`57a4077`** High item `#6` (parent commit **`185d0307329fc70bb3ba237b326cd1cc006ab07d`**). Tests compiled scalar C packed kernels (`fused_int8_dot_f64_masked`, `fused_int4_dot_f64_masked`) against `direct_fp32_mmap` BLAS with a separate FP64 oracle across randomized paired runs on real Linux **`btrfs`** (`MemoryMax in {128M, 160M, 192M}`, `MemorySwapMax=0`, `3` reps × `20` held-out queries per cell).

> **Scope note:** Uses a synthetic `100,000 × 384` mixed clustered corpus (`146.48 MiB` FP32 backing). Review `57a4077` `#6`'s requirement for `>= 100,000` distinct **real** documents remains explicitly open until an external `100k+` retrieval corpus is staged locally.

## Artifacts & Verification
- **Script:** `research_round150_part3.py` (SHA-256: `a531fba52583645fcf36befd186f00974d6d5860ce93b44bddc79fa5f80b65e4`)
- **Results:** `runs_v3/research_round150_part3/results.json` (SHA-256: `1a4cb367764cf5b25e45414c2f76d7a37d82d968796b11a5de47864325fe7137`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` — `18.52 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`, `gcc -O3 -march=native`)

## Cgroup v2 `btrfs` Results (`100,000 × 384`, `MemorySwapMax=0`, 3 Randomized Paired Reps)

| `MemoryMax` | Method | p50 ms | p95 ms | `read_mb` | `VmHWM` | Mean Cands | `majflt` | Exact FP64 Winners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`128M`** | `direct_fp32_mmap` | `52.56` | `66.76` | `2,166.3 MB` | `141.0 MB` | `100,000.0` | `244.7` | `60 / 60` |
| **`128M`** | **`fused_c_int4_pread`** | **`14.28`** | **`15.74`** | **`0.5 MB`** | **`52.4 MB`** | **`5.0`** | **`0.0`** | `60 / 60` |
| **`128M`** | **`fused_c_int8_pread`** | **`25.25`** | **`27.47`** | **`0.5 MB`** | **`70.7 MB`** | **`5.0`** | **`0.0`** | `60 / 60` |
| **`160M`** | `direct_fp32_mmap` | `27.09` | `41.20` | `456.4 MB` | `173.3 MB` | `100,000.0` | `448.0` | `60 / 60` |
| **`160M`** | **`fused_c_int4_pread`** | **`13.71`** | **`15.44`** | **`0.5 MB`** | **`52.4 MB`** | **`5.0`** | **`0.0`** | `60 / 60` |
| **`160M`** | **`fused_c_int8_pread`** | **`25.53`** | **`27.36`** | **`0.5 MB`** | **`70.7 MB`** | **`5.0`** | **`0.0`** | `60 / 60` |
| **`192M`** | **`direct_fp32_mmap`** | **`5.93`** | **`8.52`** | `146.5 MB` | `175.6 MB` | `100,000.0` | `2.0` | `60 / 60` |
| **`192M`** | `fused_c_int4_pread` | `13.97` | `17.69` | `0.5 MB` | `52.4 MB` | `5.0` | `0.0` | `60 / 60` |
| **`192M`** | `fused_c_int8_pread` | `25.74` | `27.77` | `0.5 MB` | `70.7 MB` | `5.0` | `0.0` | `60 / 60` |

## Key Findings
- At **`128M`** (`MemorySwapMax=0`), **`fused_c_int4_pread`** is **`3.68×` faster p50 / `4.24×` faster p95** and **`fused_c_int8_pread`** is **`2.08×` faster p50 / `2.43×` faster p95** vs thrashing `direct_fp32_mmap`, reducing backing reads from **`2,166.3 MB` to `0.5 MB`** (`0.0` major faults).
- At **`192M`** (above the `146.48 MiB` backing file + overhead), `direct_fp32_mmap` BLAS wins (`5.93 ms` vs `13.97 ms` scalar C `INT4` / `25.74 ms` scalar C `INT8`).
- `fused_c_int4_pread` uses **`52.4 MB` `VmHWM`** and `fused_c_int8_pread` uses **`70.7 MB` `VmHWM`** vs `175.6 MB` for `direct_fp32_mmap`.
- Note: moving the temporary backing file off `tmpfs` (`/tmp`) onto real `btrfs` was required to observe real kernel major page faults and backing reads.

## Remaining Open Item
- `#6` (High): `>= 100,000` distinct **real**-document constrained-memory benchmark (pending external corpus staging).
