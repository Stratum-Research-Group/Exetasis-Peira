# Research Round 137 (Part 2) — 10,000 Interrupted Sessions & `btrfs` `k=1,000` Readahead Control

Completing Round 137 items `#4` and `#6` from review **`0a246b3`** (parent commit **`1cc2a2674fcc3a870071f7bb4db655ca3118e7f2`**).

## Artifacts & Verification
- **Worker:** `round137_worker.py` (SHA-256: `e1115e56ca09668788c46a8d8ec03916dd3cac166212966d05abbefc94b2e0da`)
- **Script:** `research_round137_part2.py` (SHA-256: `0c3bfdd7942c9098a64738d6f562832e5feeb525388002b1a2fdf3cecba3ed26`)
- **Results:** `runs_v3/research_round137_part2/results.json` (SHA-256: `98e3dba146485606e338ddb9fc9cc28a63e110721dc843d67499925a887f9458`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `226.16 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Results Summary

### #4 (High) — 10,000 Randomized Interrupted Sessions with Serial Reconciliation
Executed `10,000` independent sessions (seed `137400`) on `round137_worker.unified_staged_worker_v137` with randomized batch permutations, delayed lower batch IDs, revision gaps (`+2`), duplicate retries (`s % 5 == 0`), competing fact-1 writes (`s % 20 == 0`), and `2,500` preselected random early partial-evidence interruptions (`s % 4 == 0`).

| Metric | Value |
| --- | ---: |
| Sessions | `10,000` |
| Preselected interruptions injected | `2,500` |
| Total published records | `10,561` |
| Strict improvements | `10,000` |
| Breakeven acceptances | `61` |
| Strict harm | `0` |
| Defers | `1,383` |
| Non-improving sessions (`u95`) | `61 / 10,000` (`0.007521` ≤ `0.05`) |
| State mismatches | `0` |
| SQL / JSON mismatches | `0` |
| Serial reconciliation mismatches | `0` |
| Overall | **`ok: true`** |

### #6 (High) — `btrfs` Physical Locality (`k_learn = 1,000`) & Readahead Control
Measured on real Linux **`btrfs`** (`100,000 × 384`, `1,000` true clusters, `250` held-out queries, `250/250` exact FP32 winner agreement across every condition).

| `σ` | Mean True Clusters / Shortlist | Merged Calls (Rand → Learn) | Call Red. | `read_bytes` Rand (`NORMAL`) | `read_bytes` Learn (`NORMAL`) | `read_bytes` Learn (`RANDOM`) | Byte Red. (`NORMAL`) | Byte Red. (`RANDOM`) | `p95` ms (Rand / `NORMAL` / `RANDOM`) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0.04` | `1.000` | `3,998 → 2,275` | `+43.10%` | `19.86 MB` | `45.57 MB` | `16.50 MB` | `-129.43%` | **`+16.91%`** | `1.69 / 1.21 / 1.18` |
| `0.08` | `1.000` | `3,997 → 2,459` | `+38.48%` | `19.66 MB` | `37.90 MB` | `16.74 MB` | `-92.79%` | **`+14.83%`** | `1.64 / 1.36 / 1.43` |
| `0.15` | `12.304` | `4,000 → 3,948` | `+1.30%` | `19.67 MB` | `20.53 MB` | `19.03 MB` | `-4.39%` | **`+3.23%`** | `4.69 / 4.30 / 4.04` |

**Key finding:** With default kernel readahead (`POSIX_FADV_NORMAL`), clustered layout at `k=1,000` reduces merged `pread` calls by up to `43.1%` but **inflates `btrfs` physical `read_bytes` by `+129.4%`** (`45.57 MB` vs `19.86 MB` random). Setting `POSIX_FADV_RANDOM` eliminates the excess readahead penalty and turns that into a net **`-16.9%` physical `read_bytes` reduction** (`16.50 MB`) with lower `p95` latency (`1.18 ms` vs `1.69 ms` random).
