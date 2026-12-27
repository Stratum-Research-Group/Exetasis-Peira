# Research Round 148 (Part 2) — Testing the `Δ vs 2r` Prediction: `INT4` vs `INT8` (`292.4×` Fewer Candidates)

Testing the quantitative phase-transition prediction from Round 148 `#5` (parent commit **`43f13883f991e2b6515bc7b7fb80031164f23ee3`**).

## Artifacts & Verification
- **Script:** `research_round148_part2.py`
- **Results:** `runs_v3/research_round148_part2/results.json` (SHA-256: `ab2a981bf18cdbef50848ec5c755ccd854ddadc3629ae558bed7a9aea2587aae`)
- **Manifest check:** `sha256sum -c MANIFEST.sha256` -> `results.json: OK`
- **Overall:** `all_ok: true` (script exits non-zero on any failure) — `1.09 s` (`OPENBLAS_NUM_THREADS=2`, Linux)

## Results Summary (`d = 384`, `N = 10,000`, `50` Queries, Certified Higham-Bounded Exact Top-5)

Because symmetric per-row `INT8` reduces the residual norm `r` by `17.9×` (`0.129 → 0.0072`), **`2r_INT8 = 0.0144 < Δ (0.054)`** even on `clustered_0.2` and `isotropic`:

| Geometry | `INT4` `r` | `INT4` Cands (`50/50`) | `INT8` `r` | **`INT8` Cands (`50/50`)** | **Reduction** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clustered_0.01` | `0.129` | `100.0` | `0.0072` | **`51.5`** | **`1.9×`** |
| `clustered_0.05` | `0.129` | `98.6` | `0.0072` | **`7.4`** | **`13.3×`** |
| `clustered_0.2` | `0.129` | `1,976.1` | `0.0072` | **`7.3`** | **`272.2×`** |
| `isotropic` | `0.129` | `2,129.0` | `0.0072` | **`7.3`** | **`292.4×`** |

**Practical design rule for the AI Manifold:**
- When **`Δ > 2r_INT4 ≈ 0.258`** (tightly clustered knowledge, `σ ≤ 0.05`), `INT4` (`8×` compression) cleanly isolates the cluster.
- When **`Δ < 2r_INT4`** (`σ ≥ 0.2` or isotropic embeddings), switching to `INT8` (`4×` compression) cuts exact-reranking candidates by up to **`292.4×`** (`2,129.0 → 7.3`) with **`100%` exact ordered top-5**.
