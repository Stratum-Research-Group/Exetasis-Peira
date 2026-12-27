# Research Round 106 — Addressing Review Commit `aec3498`

- **Baseline commit:** `9461ff233fc13e74dab85914a5026fb8d15c2c8e`
- **Review addressed:** `imf-engineering-review-temp` @ `aec3498950c528734ad1b3865f339fc1751f009b`
- **Script:** `research_round106.py`
- **Artifact:** `runs_v3/research_round106/results.json` (`SHA-256: 44cbed8c6dea1b5425cb8e80de76f6f1c59a0eb25c02951ab5cab9cc81bc1397`, verified against `runs_v3/research_round106/MANIFEST.sha256`)
- **Runtime:** `8.56 s` (`exit 0`)
- **Unit tests:** `38/38 OK` (`test_manifold_v1.py` + `test_manifold_v2.py` in `0.327 s`)

## Code Changes (`manifold_v2.py`)

1. **Exact Student-`t` upper-tail inverter (`_student_t_upper_tail`, `_t_crit_alpha`):** Simpson integration over `t = sqrt(nu) * tan(theta)` + bisection (zero SciPy dependency), achieving `< 1e-16` tail error at `nu=16`.
2. **GLS variance weighting for unequal evidence groups:** Added optional `group_corr` (`ρ ∈ [0, 1]`) to `verify_write_with_coverage(...)`, scaling each group centroid `(X_g, Y_g)` by `[ρ + (1 - ρ) / n_g]^(-1/2)`.

## Results

### Q1 — Exact Cumulative Write-Risk Thresholds (`ν=16`)

| `K` | Old `t` (Implied FWER) | **Exact `t` (Implied FWER)** | Tail abs error |
| ---: | ---: | ---: | ---: |
| `1` | `1.745884` (`5.0000%`) | **`1.745884`** (`5.0000%`) | `1.39e-17` |
| `5` | `2.583487` (`4.9010%`) | **`2.583487`** (`4.9010%`) | `1.73e-17` |
| `20` | `3.196574` (`5.4706%`) | **`3.251993`** (`4.8830%`) | `1.73e-18` |
| `100` | `3.849516` (`6.8411%`) | **`4.014996`** (`4.8782%`) | `1.08e-19` |

Anytime alpha-spending sum over `j=1..100`: `0.049505 <= 0.05`.

### Q2 — Unequal Evidence Groups (`1, 18×2, 3`, `4,000` Trials/Cell)

| `ρ` | Equal group mean | **GLS weighted (`group_corr=ρ`)** |
| ---: | ---: | ---: |
| `0.00` | `8.03%` | **`5.05%`** |
| `0.25` | `6.85%` | **`4.90%`** |
| `0.50` | `6.22%` | **`4.95%`** |
| `1.00` | `5.42%` | **`5.42%`** |

### Q3 — Active Missing-Evidence Acquisition (`+1` vs `-1` on Omitted `e_16`)
- `0` probes (no credible bound): **`False (insufficient_coverage)`** — abstains on both indistinguishable operators.
- Aimed probe along normalized missing direction: **`pos = 1.000`**, **`neg = 0.000`**.

### Q4 — Signed Temporal Evidence Reversal (`60` Seeds, `1,500` Steps, `25%` Audits, `delay=100`)

| Regime | `const_0.5` | `decay_250` | `signed_c` | `clipped_c` |
| --- | ---: | ---: | ---: | ---: |
| `no_rev` | `0.2500 / 0.2500` | `0.1341 / 0.2264` | **`0.1016 / 0.2136`** | **`0.1016 / 0.2136`** |
| `rev=750` | `0.2500 / 0.2500` | **`0.1850 / 0.2404`** | `0.2141 / 0.2439` | `0.2138 / 0.2458` |
| `rev=250` | `0.2500 / 0.2500` | `0.3186 / 0.2622` | **`0.2333 / 0.2437`** | `0.2545 / 0.2489` |

**Takeaway:** At `rev=250`, unclipped `signed_c` (`0.2333 / 0.2437`) beats both `const_0.5` (`0.2500 / 0.2500`) and zero-clipped `clipped_c` (`0.2545 / 0.2489`), confirming that learning negative correlation weights drives the rapid-reversal gain.

## Regression Test Added (`test_manifold_v2.py`)

- `test_exact_t_crit_alpha_tail_accuracy`
