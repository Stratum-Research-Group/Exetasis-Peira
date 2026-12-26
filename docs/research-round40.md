# Research Round 40 — Real Human-Labelled AI2 SciFact Polarity Benchmark (`n=209`)

- **Parent commit:** `82e7e10ac9040b1fb7c2d09fdef7a4a4ac6beeda` (Round 41)
- **Script:** [`research_round40.py`](../research_round40.py) (uses `~/.cache/exetasis_data` on `/home`; no USB SSD access)
- **Artifact:** [`runs_v3/research_round40/results.json`](../runs_v3/research_round40/results.json)
  (`results.json` SHA-256: `4fb95b3d243b6349a1eb50fba8b172d1dac40dc49ff16428cb2a914f87a9f0b4`, verified against [`MANIFEST.sha256`](../runs_v3/research_round40/MANIFEST.sha256))
- **Dataset:** Original AI2 SciFact (`release/latest/data.tar.gz`, `claims_dev.jsonl`, `corpus.jsonl`) — `n=209` deduplicated `(claim_id, doc_id)` pairs with human-labelled `SUPPORT=138`, `CONTRADICT=71` and exact human-cited evidence sentences.
- **Elapsed runtime:** `399.09 s`

## Results

| Method | Coverage (decided / 209) | Acc (all) | Acc (when decided) | Macro-F1 (when decided) |
|---|---:|---:|---:|---:|
| `bare_sv` | `0.000` (`0/209`) | 0.000 | 0.000 | 0.000 |
| `rule_extractor_sv` | `0.000` (`0/209`) | 0.000 | 0.000 | 0.000 |
| `qwen15b_sv` (zero-shot) | `0.000` (`0/209`, `2/209` SV-parsed) | 0.000 | 0.000 | 0.000 |
| **`nli_3way`** (`cross-encoder/nli-MiniLM2-L6-H768`) | `0.383` (`80/209`) | 0.316 | **0.825** | **0.825** |
| **`nli_binary`** (`contradiction` vs `entailment`) | **`1.000` (`209/209`)** | **0.703** | 0.703 | 0.702 |
| `hybrid_qwen_sv_then_nli` | `1.000` (`209/209`) | 0.703 | 0.703 | 0.702 |

## Honest Diagnosis of Zero-Shot `Qwen/Qwen2.5-1.5B-Instruct` Failure

Inspecting `qwen_samples` in `results.json` shows why `qwen15b_sv` produced only `2/209` SV-parseable outputs and `0/209` decided verdicts: **under a zero-shot prompt, the 1.5B model mostly copied the original multi-clause evidence and claim sentences verbatim into the JSON fields** rather than rewriting them into canonical `<subject> <relation> <object>.` triples. This is a prompt/capacity failure (zero-shot 1.5B without few-shot examples or schema-constrained decoding), not proof that neural extraction cannot feed `scientific_verifier.py`.

Meanwhile, on the **real human-labelled SciFact dev polarity pairs**:
- `cross-encoder/nli-MiniLM2-L6-H768` achieves **`82.5%` accuracy / `0.825` macro-F1** on the `38.3%` of pairs where it emits a non-neutral verdict, and **`70.3%` accuracy / `0.702` macro-F1** across all `209/209` pairs in forced-binary mode.
- Symbolic `scientific_verifier.py` remains complementary (strong on structured symbolic units, intervals, directionality, and context scoping in R37 `220/240`), not a standalone replacement for NLI on free-form biomedical prose.

## Reproducibility

```bash
HF_HOME=$HOME/.cache/exetasis_data/hf_cache PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/clutch-venv/bin/python research_round40.py
```

Historical baselines (`runs/`, `runs_v3/A4/`, `runs_v3/ledger.csv`) were not modified.
