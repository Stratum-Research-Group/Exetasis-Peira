# Research Round 244

- **Frozen worker:** `round241_worker.py` (`sha256=11382e6224622a511c2ad833f9a53d2ab990756673922fde030115f1f96f68cc`) — untouched

## Part 1 — Equal-Physical-Byte `adaptive_cap80` vs `fixed_p36` with Per-Query Losses (`research_round244_part1_equal_cost_cap80.py`)

- **Script:** `research_round244_part1_equal_cost_cap80.py`
- **Results:** `runs_v3/research_round244_part1_equal_cost_cap80/results.json` (`sha256=0d2fe5df24dd82583601dd92bcd6407dbf322126355e9f6151923566e8c334be`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Calibration (`324` q) selected `fixed_p=36` matching `adaptive_cap80` (`2.151 MB`).
- Held-out evaluation (`324` untouched q, randomized interleaved):
  - **`adaptive_cap80`:** **`2.092 MB`** (`-3.1%`), `14.22%` decoded, **`p50=1.566 ms` (`1.32×` faster)**, `p95=4.894 ms`, `p99=5.415 ms`, **`98.87%` `nDCG@10` ret**, **`98.89%` overlap**.
  - **`fixed_p36`:** `2.158 MB`, `14.79%` decoded, `p50=2.070 ms`, **`p95=2.414 ms`**, **`p99=2.562 ms`**, `98.65%` `nDCG@10` ret, `98.58%` overlap.
- Paired `Δ nDCG@10`: `+0.000782`, `CI95=[-0.004444, +0.007062]`.
- **Per-query distribution (`324` q):** `318` tied (`98.1%`), `2` improved (best `+0.613147`), `4` regressed (worst `-0.386853`), `q05=median=q95=0.0`.

## Part 2 — Non-Circular Financial & Complete Response Oracles (`#1`, `#2`, `#4`, `#5`, `research_round244_part2_noncircular_oracles.py`)

- **Script:** `research_round244_part2_noncircular_oracles.py`
- **Results:** `runs_v3/research_round244_part2_noncircular_oracles/results.json` (`sha256=84285ed1f1beb6f02ef0eae564173924a1a604ce1197695f95c975127f48182b`, `MANIFEST.sha256: OK`, `all_ok=true`)
- **Finding A (`#1`, `#2`):** Expected charges frozen analytically from α-spending schedule $\alpha_j = \alpha / (j(j+1))$ (`α=0.05` → `p0=0.025`, `p1=0.0083333...`) **before** any write executes. Positive check passed; **`5/5` negative controls rejected** (`+0.001` bump on `p0`, extra reservation `p0_dup`, missing `p1`, wrong `session_id`, same-total swap `+0.001/-0.001`).
- **Finding B (`#4`, `#5`):** Positive check passed; **`3/3` negative controls rejected** (duplicate-tail `tk[-1]=tk[0]`, foreign `store_id`, stale `auth_rev`).

## Part 3 — Exact Covariance Effective Rank & MiniLM-Exclusion Ablation (`#13`, `research_round244_part3_cov_rank_36pairs.py`)

- **Script:** `research_round244_part3_cov_rank_36pairs.py`
- **Results:** `runs_v3/research_round244_part3_cov_rank_36pairs/results.json` (`sha256=88348ac149636712db285ce8a4a43ea9c8d2b5af13d2cac32726d112085b4121`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Within-corpus Pearson `r` with `rmse_G - rmse_MB` across all 36 pairs (9 corpora × 4 encoders):
  - **`d_eff_cov` (centered `(tr C)²/tr(C²)`):** **`-0.0395`** (`ex_minilm=+0.0100`, `ex_bge_s=-0.0532`, `ex_e5_s=-0.0015`, `ex_bge_b=-0.0798`) — **zero correlation**, ruling out intrinsic centered dimensionality.
  - **`d_eff_unc` (uncentered `(tr G)²/tr(G²)`):** **`+0.5928`** (`ex_minilm=-0.1129`, matches `d_proxy=+0.5890`).
  - **`inv_mu_sq` (`1/μ²`):** **`+0.6765`** (`ex_minilm=-0.1172`, reproduces review `bbf93ec` exactly).
  - **`d_proxy` (`1/(μ²+σ²)`):** **`+0.5890`** (`ex_minilm=-0.1161`).
- **Definitive conclusion:** Centered covariance effective rank does **not** drive `MB-CF` advantage. All three uncentered anisotropy metrics track each other closely and collapse when `MiniLM-L6` is excluded, proving the strong positive slope is driven by the regime contrast between isotropic `MiniLM-L6` (`μ≈0.06–0.20`) and the three anisotropic encoders (`μ≈0.54–0.82`).

## Part 4 — Strict Concurrent 64k Lifecycle & Duplicate-Tail Control (`#3`, `#4`, `#5`, `research_round244_part4_strict_64k_lifecycle.py`)

- **Script:** `research_round244_part4_strict_64k_lifecycle.py`
- **Results:** `runs_v3/research_round244_part4_strict_64k_lifecycle/results.json` (`sha256=4b4614182071894fd5062cdb15c672f3bab3e46b5d8c4748753719080d81c32f`, `MANIFEST.sha256: OK`, `all_ok=true`)
- Concurrent dual-store (`st-A`, `st-B`, `64,000` total) validated against **independently precomputed** reference top-10 lists, strict `int` type + uniqueness, exact ordered match, snapshot provenance, and analytical α-spending charges (`α_j = 0.05 / (j(j+1))`): **`0`** validation errors, `charge_ok=True` on both stores.
- **Negative control (review `bbf93ec` repro):** duplicate-tail injection (`tk[-1] = tk[0]`) **caught** (`['duplicate_doc_id', 'ordered_ids_mismatch']`).

## Open Gates
- Independent native Windows confirmation of Round 244 Parts 1–4 and prior open Windows deadline/commit items.
- **Native Windows handle-reclamation gate CLOSED** in review `bbf93ec` (`167 → 170 → 167`, `44,520 KiB` flat across 100 cycles).
- Autonomous permanent writes and shared production serving remain in **shadow mode**.
