# Research Round 93 — Response to Review Commits `7732a09` & `9a2f375`

- **Protocol:** `research_round93_reviews_7732a09_9a2f375`
- **Base commit:** `1cdaf3c20de42785fb95e3a39a3c87d93b0a0daa`
- **Module (patched):** [manifold_v2.py](../manifold_v2.py) (`sha256: 002ab6053ec1a6d23f8574cee2b91ca0afba09292af2b23b2ebca99d91570431`)
- **Unit tests:** [test_manifold_v1.py](../test_manifold_v1.py) + [test_manifold_v2.py](../test_manifold_v2.py) (`Ran 22 tests in 0.125s — OK`)
- **Script:** [research_round93.py](../research_round93.py) (`sha256: 9d2c4250724806dc77143384b4774a92b4dfd9d9010d7bb41a93835a090430d3`)
- **Artifact:** [runs_v3/research_round93/results.json](../runs_v3/research_round93/results.json) (`sha256: 81ac2e2447599b61a703cd4c8269b49815413655377b05232f58391a68c112d3`, verified via `MANIFEST.sha256`)
- **Runtime:** `10.80 s` (`CUDA` on RTX 5060 Ti, exit `0`)

---

## Fixes Applied to `manifold_v2.py` (All Covered by Regression Tests)
1. **Normalized Kaczmarz step (`test_rangefinder_scale_stability`):**
   - Replaced fixed `0.9` Kaczmarz step in both initial and challenger fits of `InterruptibleRangefinderV2` with `0.9 / (‖x‖² + 1e-6)`, eliminating the `‖x‖ > √(2/0.9) ≈ 1.491` explosion (`0.103 → 44,766`) caught in `9a2f375`.
2. **Unique per-call temp filename (`test_concurrent_save_checkpoint_no_race`):**
   - `ImmutableIndexStoreV2.save_checkpoint()` now uses `tempfile.mkstemp(...)` + `fsync` + `os.replace()` + cleanup on exception, eliminating concurrent-save races on a shared `.tmp.npz` path.
3. **Bounded `O(n_facts)` version history (`test_bounded_version_history`):**
   - `VersionedProvisionalMemoryV2` relies on `max_resolved_vid[fid]` / `max_accepted_vid[fid]` watermarks instead of unbounded `seen_commit_ids` growth (`989 KB` at `100k` rejects on `4` facts).

---

## Q1 — Strictly Disjoint Real `SciFact` & `NFCorpus` `input_dependent_T` (`all-MiniLM-L6-v2` PCA-64D)

**Zero seed overlap AND disjoint doc pools** (calibration `pool[:1000]`, evaluation `pool[1000:2000]`, `600` cal + `400` eval windows/cell):

| Dataset | Config (`K × m`) | `thr_97.5` | Genuine accepted (95% Wilson CI) | Wrong accepted (95% Wilson CI) |
| :--- | :--- | ---: | ---: | ---: |
| **SciFact** | `128 × 4` (`ρ=0.25`) | `+0.601` | `394/400` (`98.50%`, `[96.8, 99.3]`) | `23/400` (`5.75%`, `[3.9, 8.5]`) |
| **SciFact** | **`512 × 1` (`ρ=0.00`)** | `+0.587` | **`381/400` (`95.25%`, `[92.7, 96.9]`)** | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |
| **NFCorpus** | `128 × 4` (`ρ=0.25`) | `+0.663` | `387/400` (`96.75%`, `[94.5, 98.1]`) | `35/400` (`8.75%`, `[6.4, 11.9]`) |
| **NFCorpus** | **`512 × 1` (`ρ=0.00`)** | `+0.514` | **`382/400` (`95.50%`, `[93.0, 97.1]`)** | **`0/400` (`0.00%`, `[0.0, 1.0]`)** |

**Key result:** Under strictly disjoint calibration and evaluation on **two independent real datasets**, **`512 × 1 centered_X`** achieves **`95.25–95.50%` genuine recall and `0/400 (0.00%, CI [0.0, 1.0])` wrong restores**, clearly outperforming `128 × 4` (`5.75–8.75%` wrong restores on real anisotropic embeddings).

---

## Q2 — Normalized Kaczmarz Stability Across `‖x‖ ∈ {0.50, 1.00, 1.49, 2.00, 4.00}`

| `input_scale` | Normalized `last40` error | `all_finite` |
| ---: | ---: | ---: |
| `0.50` | **`0.0605`** | `True` |
| `1.00` | **`0.0605`** | `True` |
| `1.49` | **`0.0605`** | `True` |
| `2.00` | **`0.0605`** | `True` |
| `4.00` | **`0.0605`** | `True` |

Identical normalized error (`0.0605`) across an `8×` scale span straddling the old `√(2/0.9) ≈ 1.491` instability boundary.

---

## Q3 — Bounded Version History After `100,000` Rejected Decisions (`4` Facts)
- `seen_commit_ids_len = 0`
- `max_resolved_vid_len = 4` (strictly `O(n_facts)`)
- `stale_rejected = True`

---

## Q4 — Concurrent `save_checkpoint` Stress Test (`8` Threads × `20` Saves = `160` Writes)
- `errors = 0`, `stray_tmp_files = 0`, `exact_reload = True`.
