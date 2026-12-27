# Research Round 130 (Part 3) — Early-Futility Stop Rule Across Noise Correlations (`ρ ∈ [0.00, 0.75]`)

Deepens Round 130 High item **#5** from review commit `60fe2a0` against parent `03fcb7fa62df9fd752a282e763736c514b98b94f`.

## Summary

- **Script:** `research_round130_part3.py` (`OPENBLAS_NUM_THREADS=2`, `5.84s`, `script_sha256`: `37fbfaf53093bb04f7ff3d12131327728fc5ff556159f1415707a29b5b29f7da`).
- **Artifact:** `runs_v3/research_round130_part3/results.json` (`SHA-256: 930980f0f7bd8eb789f5d49c3048955a1e0f7c10e1fa9614a45ddaeae2ee7325`, `MANIFEST.sha256`: `results.json: OK`).

## #5 · High · Frozen futility stop (`stage-1 e1 mean < 0.05`) across `ρ ∈ {0.00, 0.25, 0.50, 0.75}` (`500` trials/cell)

| `ρ` | `β` | Plain staged | Staged mean `B` | Futility staged | Futility mean `B` | Batch savings | Power diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `0.15` | `0.022` | `31.6` | **`0.022`** | **`25.9`** | `18.2%` | **`+0.00 pp`** |
| `0.00` | `0.40` | `0.862` | `21.8` | **`0.862`** | **`21.7`** | `0.2%` | **`+0.00 pp`** |
| `0.25` | `0.15` | `0.014` | `31.8` | **`0.014`** | **`25.8`** | `18.7%` | **`+0.00 pp`** |
| `0.25` | `0.40` | `0.760` | `23.4` | **`0.760`** | **`23.3`** | `0.6%` | **`+0.00 pp`** |
| `0.50` | `0.15` | `0.020` | `31.6` | **`0.020`** | **`26.1`** | `17.6%` | **`+0.00 pp`** |
| `0.50` | `0.40` | `0.650` | `24.2` | **`0.650`** | **`24.0`** | `0.8%` | **`+0.00 pp`** |
| `0.75` | `0.15` | `0.016` | `31.7` | **`0.016`** | **`25.5`** | `19.5%` | **`+0.00 pp`** |
| `0.75` | `0.40` | `0.586` | `25.1` | **`0.586`** | **`24.5`** | `2.1%` | **`+0.00 pp`** |

Across every tested correlation level (`ρ = 0.00` through `0.75`), the frozen futility stop rule saved **`17.6–19.5%`** of batches at the break-even boundary with **`0.00 pp`** change in detection or acceptance rate (`all_breakeven_u95_le_05 = True`).
