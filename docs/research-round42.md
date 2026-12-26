# Research Round 42 — Selective Forgetting, Bounded Streaming Memory, Entity Alignment Audit, and Persistence-Gated Retention

- **Parent commit:** `9dab26a0ebb91852b7cc63d28afe95f4e410bec5` (Round 40)
- **Script:** [`research_round42.py`](../research_round42.py)
- **Artifact:** [`runs_v3/research_round42/results.json`](../runs_v3/research_round42/results.json)
  (`results.json` SHA-256: `12f5c38d3b73f490babb60f7945811d15aa3be1d4c1d56c22794ef3c985862b1`, verified against [`MANIFEST.sha256`](../runs_v3/research_round42/MANIFEST.sha256))
- **Elapsed runtime:** `345.96 s`

## Summary

| Question | Key Finding | Verdict |
|---|---|---|
| **Q1 (`1A/1B/1C`) — Entity alignment & qualification audit** | `1A` (`n=209` SciFact dev): `top-3` rationale hit **`0.809` vs `0.488`** for `top-1` (`+32.1 pp`). `1B`: strict SV preserves **`6/6`** qualifications vs **`6/6` FALSE supports** for naive stripped alignment. `1C`: bare SV `0/6` → resolved **`4/6`**. | **Closed** |
| **Q2 (`2A/2B/2C`) — True streaming memory efficiency** | Zero `z_hist` in **both** forward and reverse passes. Peak traced memory stays **flat (`19.0–20.2 KiB` adaptive, `18.2 KiB` fixed)** across a `16×` horizon increase (`H = 4,096 → 65,536`) with `z0_err ≤ 3.165e-14`. | **Closed** |
| **Q3 (`3A/3B/3C`) — Selective forgetting vs reversal vs rotation** | Hypothesis **confirmed** on real SciFact SVD-16 (`30` seeds each): **`auto_geo_int` wins decisively on `erasure` (`y'P=0`)**: **`chg -35.3%`, `sta -5.9%`, overall `-0.01164 [-0.01341, -0.01008]`**, ties on `partial_50`, and loses on `reversal` and `rotation`. | **Breakthrough confirmed** |
| **Q4 (`4A/4B/4C`) — Noise spikes vs genuine shifts** | `unified_v2` loses to `fixed_0.85` under noise spikes (`0.9833` vs `0.9879`, `45.35` false switches). Persistence-gated **`unified_v3_persist`** cuts false switches by **`-10.00`** (`35.35`) and **beats both** (`0.9901`, **`v3−v2 = +0.00685 [+0.00656, +0.00714]`**). | **Closed** |

---

## Q1 — Scientific Entity Alignment Audit

- **1A (`n=209` real AI2 SciFact dev claim-doc pairs):**
  - `top-1` sentence selection: rationale hit rate **`0.488`**, extractable **`0.464`**.
  - `top-3` sentence selection: rationale hit rate **`0.809` (`+32.1 pp`)**, extractable **`0.665` (`+20.1 pp`)**.
- **1B (`n=6` qualification preservation):**
  - Strict `scientific_verifier.py` preserved **`6/6`** (negation, unit, precision, direction, causal jump, logical condition).
  - Naive token-stripped aligner emitted **`6/6` FALSE `supported` verdicts**.
- **1C (`n=6` abbreviation/pronoun/alias resolution):**
  - Bare `scientific_verifier.py`: **`0/6`** → with abbreviation + leading-`It` + alias resolution: **`4/6`**.

---

## Q2 — True Streaming Memory Efficiency (`d=16, K=16`, Zero `z_hist`)

| `H` | Adaptive peak (`tracemalloc`) | Adaptive `z0_err` | Fixed peak (`tracemalloc`) | Fixed `z0_err` |
|---:|---:|---:|---:|---:|
| `4,096` | `20.2 KiB` | `5.626e-15` | `18.2 KiB` | `4.916e-15` |
| `16,384` | `19.0 KiB` | `1.208e-14` | `18.2 KiB` | `9.484e-15` |
| `65,536` | **`19.0 KiB`** | **`3.165e-14`** | **`18.2 KiB`** | **`2.132e-14`** |

Working memory is **strictly `O(1)` in `H`** across a `16×` trajectory expansion.

---

## Q3 — Selective Forgetting: Separating Erasure, Partial Attenuation, Reversal, and Rotation

Evaluated on real BEIR/SciFact `all-MiniLM-L6-v2` SVD-16 embeddings (`30` seeds per regime, `T=1,600`, `T1=960`, 15% sign-flip corruption).

| Transformation | Realized `eigengap` | Changed (`geo` vs `hedge`) | Static (`geo` vs `hedge`) | Overall `geo − hedge` (95% CI) | Winner |
|---|---:|---:|---:|---|---|
| **`erasure` (`y'P = 0`)** | **`0.1146`** | **`0.0293` vs `0.0453` (`-0.0160`, `-35.3%`)** | **`0.1150` vs `0.1222` (`-0.0072`, `-5.9%`)** | **`-0.01164 [-0.01341, -0.01008]`** | **`auto_geo_int`** |
| `partial_50` (`y'P = 0.5 yP`) | `0.0894` | `0.0297` vs `0.0286` (`+0.0011`) | `0.1093` vs `0.1093` (`+0.0000`) | `+0.00057 [-0.00026, +0.00141]` | Tie |
| `reversal` (`y'P = -yP`) | `0.0719` | `0.4167` vs `0.4059` (`+0.0108`) | `0.1592` vs `0.1490` (`+0.0102`) | `+0.01050 [+0.00707, +0.01391]` | Hedge |
| `rotation` (`π/2` in `Q0`) | `0.0609` | `0.2910` vs `0.2904` (`+0.0006`) | `0.1281` vs `0.1238` (`+0.0043`) | `+0.00244 [+0.00058, +0.00445]` | Hedge |

**Interpretation:** Your `y'P = (1 - s)yP` insight is **confirmed directly**. `auto_geo_int` operates as a **selective-forgetting mechanism**: when obsolete changed-subspace components are erased (`y'P = 0`), it simultaneously clears the obsolete subspace (`-35.3%` MSE) and improves static-subspace preservation (`-5.9%` MSE). On pure sign reversal or norm-preserving rotation, Hedge remains superior.

---

## Q4 — Autonomous Retention Under Temporary Noise Spikes (`60` Seeds)

| Controller | Overall | Stationary (+spikes) | Post-shift | False switches | Recovery steps (`≥0.98`) |
|---|---:|---:|---:|---:|---:|
| `fixed_0.85` | 0.9879 | 0.9853 | 0.9928 | `0.00` | — |
| `unified_v2` | 0.9833 | 0.9765 | **0.9959** | `45.35` | **`3.5`** |
| **`unified_v3_persist`** | **0.9901** | **0.9877** | 0.9946 | **`35.35`** | `5.1` |

- `unified_v3_persist − unified_v2` overall: **`+0.00685` (`95% CI [+0.00656, +0.00714]`)**
- False-switch reduction: **`-10.00` (`95% CI [-10.17, -9.82]`)**, trading only `+1.6` recovery steps for significantly higher stationary stability.

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round42.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
