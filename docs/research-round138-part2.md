# Research Round 138 (Part 2) — 10,000 Sessions with Real Process Exits & 2×2 `btrfs` Factorial

Completing Round 138 items `#3` and `#6` from review **`45621dd`** (parent commit **`b8b66501d5ede5d8525203d8618b335052043aff`**).

## Artifacts & Verification
- **Worker:** `round138_worker.py` (SHA-256: `acc2c0d775eba722ac438c5a9ace495953530db91e40de2cc81ef72b3830de5b`)
- **Script:** `research_round138_part2.py` (SHA-256: `a075c3effd420a99049d8d59dfd0f41bdef7c2b5bc853c4460c3771b78cab5e5`)
- **Results:** `runs_v3/research_round138_part2/results.json` (SHA-256: `12b5dd2cf436ddf3bd41c31ade493b567226a1cd8f01aec6b9b0530e504606dc`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Elapsed:** `251.39 s` (`OPENBLAS_NUM_THREADS=2`, Linux `btrfs`)

## Results Summary

### #3 (High) — 10,000 Randomized Sessions with 2,500 Genuine OS Process Exits
Executed `10,000` sessions (seed `138300`) on `round138_worker.unified_staged_worker_v138` with **`2,500` genuine child-process exits** (`os.fork()` + `os._exit(73)`, kernel-reaped via `os.waitpid`) distributed evenly across all four transaction cuts (`625` each at `after_stage_saved`, `after_mem_replace`, `after_idx_save`, and `after_journal`), interleaved immediately with competing fact-1 writes and reconciled against an independent serial reference.

| Metric | Value |
| --- | ---: |
| Sessions | `10,000` |
| Genuine exits injected / exit code `73` | `2,500 / 2,500` |
| Cut counts (`stage / mem / idx / journal`) | `625 / 625 / 625 / 625` |
| Total published records | `12,567` |
| Strict improvements | `10,000` |
| Breakeven acceptances | `66` |
| Strict harm | `1` |
| Defers | `1,379` |
| Non-improving sessions (`u95`) | `67 / 10,000` (`0.008182` ≤ `0.05`) |
| State / SQL / Serial reconciliation mismatches | `0 / 0 / 0` |
| Overall | **`ok: true`** |

### #6 (High) — Full 2×2 Factorial (`layout × readahead`) on Linux `btrfs`
Same `100,000 × 384` corpus (`σ = 0.04`, `k_learn = 1,000`, `250` held-out queries), **10 randomized paired cold repetitions**, `250/250` exact FP32 winner agreement across every condition and repetition.

| Condition | Calls | Pages | `read_bytes` (mean ± SD) | `p95` ms (mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| `rand_normal` (`random × NORMAL`) | `3,995` | `4,956` | `19.08 ± 0.00 MB` | `5.50 ± 5.96 ms` |
| `rand_random` (`random × RANDOM`) | `3,995` | `4,956` | `18.74 ± 0.00 MB` | `4.43 ± 1.68 ms` |
| `learn_normal` (`learned × NORMAL`) | `2,213` | `4,286` | `54.35 ± 0.00 MB` | `2.03 ± 1.02 ms` |
| `learn_random` (`learned × RANDOM`) | `2,213` | `4,286` | **`16.41 ± 0.00 MB`** | **`2.29 ± 0.94 ms`** |

Paired factorial effects (`read_bytes`):
- **Layout main effect (`learned − random`):** `+16.47 ± 0.00 MB`
- **Readahead main effect (`RANDOM − NORMAL`):** `-19.14 ± 0.00 MB`
- **Interaction effect:** **`-37.59 ± 0.00 MB`**

The missing control (`rand_random = 18.74 MB`) cleanly separates the two effects: `POSIX_FADV_RANDOM` alone saves only `0.34 MB` (`-1.8%`) on random layout, while **combining learned `k=1,000` layout with `POSIX_FADV_RANDOM` saves `2.33 MB` (`-12.4%`) below `rand_random`** and avoids the `+35.27 MB` kernel readahead blow-up seen in `learn_normal`.
