# Research Round 166 Part 2 — Margin-Stratified Restoration on Non-Saturated Queries (`#8`)

**Review commit addressed:** `999df68` (High item #8 — discriminating restoration)
**Base commit:** `fd0129654bb52866dd3971c7ca0f9db79730e2cc`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`real_100k_fiqa_tcov_minilm.npz`, `D[:6000]` normalized)

## Results — `research_round166_part2.py` (`runs_v3/research_round166_part2/results.json`)
Verified the exact analytical switch law: a dormant winner with unpenalized margin `m = best_dormant − best_active > 0` flips to active **iff `c ≥ m`** (**`0` prediction mismatches** across both noise regimes).

- **`sigma=0.8`** (`p50_cos=0.7803`, `mean_margin=0.3266`, `base_wins=400/400`):
  - `c=0.00`: `win_rate=1.0000`, `obs_flips=0`, `pred=0`, `mis=0`
  - `c=0.05`: `win_rate=0.9950`, `obs_flips=2`, `pred=2`, `mis=0`
  - `c=0.10`: `win_rate=0.9950`, `obs_flips=2`, `pred=2`, `mis=0`
  - `c=0.15`: `win_rate=0.9825`, `obs_flips=7`, `pred=7`, `mis=0`
  - `c=0.25`: `win_rate=0.8500`, `obs_flips=60`, `pred=60`, `mis=0`
- **`sigma=1.2`** (`p50_cos=0.6421`, `mean_margin=0.2569`, `base_wins=400/400`):
  - `c=0.00`: `win_rate=1.0000`, `obs_flips=0`, `pred=0`, `mis=0`
  - `c=0.05`: `win_rate=0.9950`, `obs_flips=2`, `pred=2`, `mis=0`
  - `c=0.10`: `win_rate=0.9950`, `obs_flips=2`, `pred=2`, `mis=0`
  - `c=0.15`: `win_rate=0.9550`, `obs_flips=18`, `pred=18`, `mis=0`
  - `c=0.25`: `win_rate=0.5425`, `obs_flips=183`, `pred=183`, `mis=0`
