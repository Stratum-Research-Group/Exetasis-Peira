# Research Round 50 — Persistent 3-Cycle Reactivation, Zero-Leakage 3-Way Proof, Frequency Switching, and Hedging vs Explicit Negation

- **Parent commit:** `1570d8a12be07dacdc3bd17995f878b7c38b09af` (Round 49)
- **Script:** [`research_round50.py`](../research_round50.py)
- **Artifact:** [`runs_v3/research_round50/results.json`](../runs_v3/research_round50/results.json)
  (`results.json` SHA-256: `d2f7855d102f3554376b4388ab1e6e756f7c95a62b0a40a23e55f4053786171d`, verified against [`MANIFEST.sha256`](../runs_v3/research_round50/MANIFEST.sha256))
- **Elapsed runtime:** `356.73 s`

## Summary

| Priority | Investigation | Key Finding | Verdict |
|---|---|---|---|
| **Critical** | **Q1 — Persistent 3-cycle reactivation** (real weight updates, `30` seeds) | Recalls `Q0` **`2.7×–3.3×`** on every cycle (`0.2020`, `0.2569`, `0.2876` vs suppressed `0.6629`, `0.7321`, `0.7653`) with only **`+0.0097`** cumulative `Q1_static` drift after `720` extra steps & 3 toggles. | **Closed** |
| **Critical** | **Q2 — Zero-leakage 3-way isolation** (SVD-16 fit ONLY on `K_mem`, `30` seeds) | `Var(Q0)` matched to **`0.3%`** (`0.7654 vs 0.7677`). `exp_probe` beats `exact_rnd` by **`2.1×–4.4×`** across `Δt = 64..640` (**`-0.2850 [-0.3246, -0.2480]`**). | **Airtight proof** |
| **High** | **Q3 — Autonomous frequency switching** (`P: 25→150→25→stat`, `60` seeds) | `v5_freq_switch` (`0.9877`) beats `v3_delay4` (**`+0.00105 [+0.00092, +0.00117]`**) and ties `fixed_0.85` (`+0.00014 [-0.00014, +0.00042]`); `fixed_0.70` leads (`0.9900`) on this high-frequency stream. | **Closed** |
| **High** | **Q4 — Hedging vs explicit `"not"` vs domain vs relevance** (`n=209`) | **Domain dominates (`~3×`)**: `nonbio` `0.316–0.431` vs `biomed` `0.139–0.158`. Only explicit `"do not address"` lowers `nonbio` false contradictions (`0.431 → 0.316`); `"unrelated"` hedging without `"not"` does not. Only relevant gold evidence yields real `supported` counts (`38` vs `0–2`). | **Closed** |

---

## Q1 — Persistent 3-Cycle Reactivation (`suppress 160 → recall 80 × 3`, `30` Seeds)

| `Δt` | Phase | `Q0`: `cycle` vs `base` | `Q1_static`: `cycle` vs `base` | `cycle − base` (`Q1`) |
|---:|---|---:|---:|---:|
| `160` | `post_suppress` | `0.6049` vs `0.6049` | `0.1230` vs `0.1230` | `+0.0000` |
| `240` | `post_recall` | **`0.2020`** vs `0.6629` | **`0.1110`** vs `0.1136` | **`-0.0026`** |
| `400` | `post_suppress` | `0.6415` vs `0.7180` | `0.1107` vs `0.1063` | `+0.0044` |
| `480` | `post_recall` | **`0.2569`** vs `0.7321` | `0.1095` vs `0.1036` | `+0.0059` |
| `640` | `post_suppress` | `0.6445` vs `0.7557` | `0.1064` vs `0.1011` | `+0.0053` |
| `720` | `post_recall` | **`0.2876`** vs `0.7653` | `0.1082` vs `0.0985` | **`+0.0097`** |

---

## Q2 — Zero-Leakage 3-Way Isolation (`SVD-16` Fit ONLY on `K_mem`, `30` Seeds)

- `Var(Q0)` on `K_mem`: `exp = 0.7654` vs `exact_rnd = 0.7677`.

| `Δt` | `exp_probe` | `exact_rnd_probe` | `erased_probe` | `exp − exact_rnd` (95% CI) |
|---:|---:|---:|---:|---|
| `64` | **0.1064** | `0.4704` | `0.5436` | **`-0.3640 [-0.4057, -0.3263]`** (`4.4×`) |
| `256` | **0.1810** | `0.5217` | `0.5454` | **`-0.3407 [-0.3810, -0.3002]`** (`2.9×`) |
| `640` | **0.2703** | `0.5553` | `0.5492` | **`-0.2850 [-0.3246, -0.2480]`** (`2.1×`) |

---

## Q3 — Autonomous Frequency-Dependent Retention Switching (`P: 25→150→25→stat`, `60` Seeds)

| Controller | Mean overlap |
|---|---:|
| `fixed_0.70` | **0.9900** |
| `fixed_0.65` | `0.9898` |
| `v5_freq_switch` | `0.9877` |
| `fixed_0.85` | `0.9875` |
| `v3_delay4` | `0.9866` |

- `v5_freq_switch − fixed_0.85 = +0.00014` (`95% CI [-0.00014, +0.00042]`)
- `v5_freq_switch − v3_delay4 = +0.00105` (`95% CI [+0.00092, +0.00117]`)

---

## Q4 — Separating Hedging, Explicit `"not"`, Domain & Relevance (`n=209`)

| Condition | `supported` | `contradicted` | `neutral` | `con_rate` | `neu_rate` |
|---|---:|---:|---:|---:|---:|
| `nonbio_assertive` | `2` | `87` | `120` | `0.416` | `0.574` |
| `nonbio_hedge_no_not` | `0` | `90` | `119` | `0.431` | `0.569` |
| `nonbio_explicit_not` | `0` | `66` | `143` | **`0.316`** | `0.684` |
| `biomed_assertive` | `0` | `29` | `180` | `0.139` | `0.861` |
| `biomed_hedge_no_not` | `0` | `33` | `176` | `0.158` | `0.842` |
| `biomed_explicit_not` | `0` | `29` | `180` | `0.139` | `0.861` |
| **`relevant_gold_evidence`** | **`38`** | `42` | `129` | `0.201` | `0.617` |

---

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round50.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
