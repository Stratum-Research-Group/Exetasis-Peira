# Research Round 165 Part 3 — 300-Trial Competing-Update Restoration (`#7`)

**Review commit addressed:** `ba4a1bf` (High item #7 — `n=300` zero-loss 1% one-sided 95% upper bound)
**Base commit:** `315b456257bac3108e88c5468bf94910e1b6a107`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`real_100k_fiqa_tcov_minilm.npz`, `D[:6000]` normalized)

## Results — `research_round165_part3.py` (`runs_v3/research_round165_part3/results.json`)
| Method | Active Recall | Dormant Recall | Active Losses | 1-Sided 95% UB | Meets <1% |
| --- | ---: | ---: | ---: | ---: | :---: |
| `additive_c_0.00` | `1.0000` | `1.0000` | `0/300` | `0.00994` | Yes |
| `additive_c_0.05` | `1.0000` | `1.0000` | `0/300` | `0.00994` | Yes |
| `additive_c_0.10` | `1.0000` | `1.0000` | `0/300` | `0.00994` | Yes |
| `additive_c_0.15` | `1.0000` | `1.0000` | `0/300` | `0.00994` | Yes |
| `multiplicative_w_0.80` | `1.0000` | `0.9967` | `0/300` | `0.00994` | Yes |

*Note:* These synthetic-perturbation queries on real MiniLM embeddings confirm the `n=300` zero-loss bound (`0.00994 < 0.01`). Independent human-written paraphrase validation remains open as future work.
