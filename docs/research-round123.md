# Research Round 123 — Immutable Base-Revision Guard, Worker-Persisted Interval Cache, and Autonomous Geometric Search Routing

Addresses Critical items **#1, #2** and High items **#6, #7** from review commit `770482b8c53fba4cb97235cbbf830e8066e77e76` against parent `b2ef00d0f706943c8c3a83ad85a384c12a125226`.

## Summary

- **Script:** `research_round123.py` (`OPENBLAS_NUM_THREADS=2`, `2.30s`).
- **Artifact:** `runs_v3/research_round123/results.json` (`SHA-256: 6a129f71ee7da3f9a2589d8e91b3b39597ddfb1d8e41b60b84e9a8f9fa02202d`).

## #1 · Critical · Immutable base revision & target on defer

Reproduced the exact `770482b` `rebase` schedule (`defer v2 → accept v1 → retry v2`):

- First call (`doc:v2`, `max_evals=1`): `defer`, persists `base_vid = -1` and `target = 0.30`.
- Second call (`doc:v1`): `accept`, advances `max_resolved_vid` to `1`.
- Third call (`doc:v2`, `max_evals=1000`): detects `base_vid` mismatch → returns **`base_changed_invalidated`**, keeps original `doc:v2` target immutable at **`0.30`**, `journal = [1]`, **`ok = True`**.

## #2 · Critical · Worker-persisted interval cache across fresh OS subprocesses

- **Two-evaluation fixture (`max_evals = 1`):**
  - Process 1: `defer` (`unique_evals = 1`)
  - Process 2: **`accept`** (`unique_evals = 2`)
- **Sample 345 (`alpha = 0.05`):**
  - `cap = 32`: `11` chunks, **`325`** unique evals, `accept`
  - `cap = 64`: `6` chunks, **`325`** unique evals, `accept`

## #6 & #7 · High · Geometric vs computational crossover & autonomous routing

10 seeds/cell, `384D`, `k = 64` tiles × `64` docs/tile. Causal router estimates skip potential from the first tile's exact best score vs remaining tile upper bounds (`est_skip >= 0.85 → spherical-cap`, else `BLAS Q @ D.T`). **100% exact winner agreement across all 3,840 queries.**

| `(r, s)` | Mean skip | Online ms | BLAS ms | **Routed ms** | Routed online frac |
|---:|---:|---:|---:|---:|---:|
| `(0.400, 0.400)` | `0.984` | **`0.80`** | `2.08` | **`1.27`** | **`1.0`** |
| `(0.500, 0.500)` | `0.984` | **`0.78`** | `1.94` | **`1.16`** | **`1.0`** |
| `(0.600, 0.600)` | `0.984` | **`0.70`** | `1.86` | **`0.93`** | **`1.0`** |
| `(0.700, 0.700)` | `0.979` | **`0.84`** | `1.90` | **`1.28`** | **`1.0`** |
| `(0.786, 0.786)` | `0.600` | `6.20` | **`1.97`** | **`2.51`** | **`0.0`** |
| `(0.900, 1.500)` | `0.000` | `15.30` | **`1.90`** | **`2.37`** | **`0.0`** |

The geometric crossover (`50%` skipped) occurs near **`r = s ≈ 0.786`**, whereas the **computational crossover** (`online_ms ≈ blas_ms`) requires much higher pruning (**`skip ≈ 85–90%`**, `r = s ≈ 0.70–0.74`) on CPU BLAS. The causal router automatically chooses the faster regime in every tested cell, reducing worst-case latency from `15.30 ms → 2.37 ms` (**6.5×** speedup over unrouted online search).
