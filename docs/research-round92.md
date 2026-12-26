# Research Round 92 — Real-Embedding `input_dependent_T`, End-to-End `manifold_v2.py` Pipeline, Write-Damping Root Cause, and Crash-Safe Checkpointing

- **Protocol:** `research_round92_v1`
- **Base commit:** `19fd9bc575bc7e187b42091df75b47c10f0bac3b`
- **Module (patched):** [manifold_v2.py](../manifold_v2.py) (`sha256: 4893a27021e55f72a4764b89c4048e4a24d6ef1bf317188092de99509539b60a`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 19 tests in 0.091s — OK`)
- **Script:** [research_round92.py](../research_round92.py) (`sha256: 5f54cbfc81220d7453638f0cb64f09a4fa8183c7c4d19d6c3b0c4146a79668bc`)
- **Artifact:** [runs_v3/research_round92/results.json](../runs_v3/research_round92/results.json) (`sha256: 3e570ea1ffbb300c001f7b233831dfc544a95ff75daf2d5056bf58a7d5597433`, verified via `MANIFEST.sha256`)
- **Runtime:** `37.48 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Q1 — `input_dependent_T` on Real Clustered BEIR `SciFact` Embeddings (`all-MiniLM-L6-v2` PCA-64D)

`600` separate null windows for `97.5th`-pct calibration, `400` eval windows/cell:

| Config (`K × m`, variant) | `thr_97.5` | Genuine accepted (95% Wilson CI) | Wrong accepted (95% Wilson CI) |
| :--- | ---: | ---: | ---: |
| `128 × 4` `raw_X` (`ρ=0.25`) | `+0.720` | `390/400` (`97.50%`, `[95.5, 98.6]`) | `18/400` (`4.50%`, `[2.9, 7.0]`) |
| `128 × 4` `centered_X` (`ρ=0.25`) | `+0.555` | `388/400` (`97.00%`, `[94.8, 98.3]`) | `16/400` (`4.00%`, `[2.5, 6.4]`) |
| `512 × 1` `raw_X` (`ρ=0.00`) | `+0.767` | `384/400` (`96.00%`, `[93.6, 97.5]`) | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |
| **`512 × 1` `centered_X` (`ρ=0.00`)** | `+0.586` | **`389/400` (`97.25%`, `[95.1, 98.5]`)** | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |

**Breakthrough:** On **real clustered SciFact embeddings**, **`512 × 1 centered_X`** simultaneously clears **both** strict 95% Wilson bounds (**`> 95%` genuine lower bound AND `< 5%` wrong upper bound**). Mean-centering `X` also drops the empirical null threshold materially (`+0.767 → +0.586`).

---

## Q2 — Full End-to-End `manifold_v2.py` Continuous Pipeline
Wired all 4 components (`RecallGateV2`, `InterruptibleRangefinderV2`, `VersionedProvisionalMemoryV2` with mid-stream `save_state()`/`load_state()`, and `ImmutableIndexStoreV2`) in one continuous stream:
- `rf_fits = 3`, `gate_clean_ok = True`, `gate_coupled_rejected = True`, `store_v = 8`, **`store_mismatches = 0`**.

---

## Q3 — Root Cause: Why `no_write` Beat `current_write` on Served MSE (`40` Paired Streams, `90`-Check Cap)

| Policy | `served_mse` | `perm_mse` |
| :--- | ---: | ---: |
| **`no_write`** | **`0.2792`** | `0.6177` |
| `damped_a0.05` (`clear_on_reject=True`) | `0.3155` | `0.6107` |
| `damped_a0.15` (`clear_on_reject=True`) | `0.3145` | **`0.6025`** |
| `current_a0.30` (`clear_on_reject=True`) | `0.3166` | `0.6037` |
| **`keep_on_reject_a0.30`** (`clear_on_reject=False`) | **`0.2835`** | `0.6037` |

**Clean root-cause discovery:** **`88.5%`** of the served-MSE gap (`0.3166 → 0.2835` of `0.3166 → 0.2792`) comes from **clearing provisional vectors on resolution/rejection**, NOT from the permanent write step size `α` (`0.05, 0.15, 0.30` all cluster at `0.3145–0.3166`).

---

## Q4 — Crash-Safe Disk Checkpointing (`ImmutableIndexStoreV2`)
Added atomic `save_checkpoint(path)` (temp file + `fsync` + `os.replace`) and `load_checkpoint(path)`:
- Simulated crash leaving a stray corrupt `.tmp.npz` artifact alongside the live checkpoint.
- `v_saved = 1`, `v_loaded = 1`, **`exact_match = True`**, **`stray_tmp_ignored = True`**.
