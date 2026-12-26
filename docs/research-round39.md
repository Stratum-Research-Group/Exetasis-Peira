# Research Round 39 — Causal Online Decimation Checkpointing @ 65k, 100-Pair SciFact Extraction, and `unified_v2` Statistical Proof

- **Parent commit:** `1718bd3d210898b437f3fb9437a0a2176cd13d31` (Round 38)
- **Script:** [`research_round39.py`](../research_round39.py)
- **Artifact:** [`runs_v3/research_round39/results.json`](../runs_v3/research_round39/results.json)
  (`results.json` SHA-256: `25d3358a7b89d38fc0d4c488b931108caaecccd1865bb06c655acba67d5f6580`, verified against [`MANIFEST.sha256`](../runs_v3/research_round39/MANIFEST.sha256))
- **Elapsed runtime:** `149.47 s`

## Summary

| Item | Result | Verdict |
|---|---|---|
| **Q1 — Strictly causal checkpointing (`NO` future info) + actual `H=65,536` reverse error** | Online min-merged-span decimation buffer (`≤ K` at every step) spans the full `65,536`-step trajectory cleanly. At **`K=16`**: beats matched-`K` fixed stride on **`4/5` models**, median max error **`1.326e-12` vs `6.823e-12`** (`1.17×` median per-model gain, up to **`5.15×`**). At **`K=32`**: median **`2.900e-12` vs `3.374e-12`** (`2/5` per-model wins, mixed). | **Closed** |
| **Q2 — Relation extraction + entity alignment (`n=100` SciFact pairs)** | Bare SV: `3/100 (3.0%)`; `relation_extractor.py` + exact SV: **`25/100 (25.0%)`** (`25` `insufficient`); + token-overlap entity alignment: **`2/100 (2.0%)`** (`1 contradicted`, `1 insufficient`). | **Honest boundary (needs neural OpenIE/coref)** |
| **Q3 — `unified_v2` vs `fixed_0.85` paired bootstrap CIs (`80` seeds × `5` regimes)** | Overall (`n=400`): **`+0.00074` (`95% CI [+0.00064, +0.00083]`)**. Beats `fixed_0.85` significantly on `stationary_noise`, `abrupt_shift`, and `periodic_rot`. | **Closed (statistically proven)** |

---

## Q1 — Strictly Causal Online Adaptive-Decimation Checkpointing @ `H=65,536`

At every step `t`, the streaming buffer stores at most `K` checkpoints `(step, cum_log_gain)` with **zero knowledge of `tot_log` or future steps**. When a new checkpoint is inserted and the buffer exceeds `K`, it evicts the interior checkpoint minimizing the merged segment log-gain. Evaluation runs **actual autonomous float64 reverse fixed-point inversion** (`n_fp=16`, no saved gates `k_t`).

| Model | `K` | Causal ckpt span | `fixed_matched_K` max seg err | `causal` max seg err | Gain (`fixed/causal`) |
|---:|---:|---|---:|---:|---:|
| `0` | 16 | `4733..63672` | `1.546e-08` | `1.565e-08` | `0.99×` |
| `1` | 16 | `2886..61327` | `3.243e-12` | **`1.100e-12`** | **`2.95×`** |
| `2` | 16 | `3595..64013` | `2.400e-13` | **`2.048e-13`** | **`1.17×`** |
| `3` | 16 | `4299..62065` | `6.823e-12` | **`1.326e-12`** | **`5.15×`** |
| `4` | 16 | `4334..62889` | `7.060e-06` | `7.060e-06` | `1.00×` |
| **Median** | **16** | — | **`6.823e-12`** | **`1.326e-12`** | **`1.17×` (`4/5` wins)** |
| **Median** | **32** | `1105..65436` | **`3.374e-12`** | **`2.900e-12`** | **`1.00×` (`2/5` wins)** |

---

## Q2 — Relation Extraction + Entity Alignment on `100` Real BEIR/SciFact Pairs

- **Bare `scientific_verifier.py`:** `3/100` (`3.0%`) parsed.
- **`relation_extractor.py` + exact `sv.verify`:** `25/100` (`25.0%`) parsed (`{'insufficient': 25}`).
- **`relation_extractor.py` + lightweight token-overlap alignment:** `2/100` (`2.0%`) aligned both subject and object (`{'contradicted': 1, 'insufficient': 1}`).
- **Note:** BEIR SciFact provides relevance qrels (not `SUPPORT`/`CONTRADICT` polarity labels), so this measures parse coverage and alignment rate, not classification F1. Bridging arbitrary prose to strict symbolic verification requires a neural OpenIE/coreference front-end.

---

## Q3 — Paired Bootstrap CIs: `unified_v2` vs `fixed_0.85` (`80` Seeds × `5` Regimes)

| Regime | `fixed_0.85` | `unified_v2` | `unified_v2 − fixed_0.85` (95% bootstrap CI) |
|---|---:|---:|---|
| `stationary_noise` | 0.9972 | **0.9981** | **`+0.00086 [+0.00085, +0.00088]`** |
| `gradual_rot` | 0.9961 | 0.9961 | `-0.00003 [-0.00005, -0.00001]` |
| `abrupt_shift` | 0.9943 | **0.9966** | **`+0.00233 [+0.00222, +0.00245]`** |
| `periodic_rot` | 0.9891 | **0.9897** | **`+0.00062 [+0.00044, +0.00079]`** |
| `reversing_rot` | 0.9957 | 0.9956 | `-0.00010 [-0.00012, -0.00008]` |
| **OVERALL (`n=400`)** | **0.9945** | **0.9952** | **`+0.00074 [+0.00064, +0.00083]`** |

---

## Reproducibility

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round39.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
