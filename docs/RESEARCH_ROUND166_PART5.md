# Research Round 166 Part 5 — Tiled Packed INT8 + Bounded Rerank vs FP32 GEMM Crossover (`#7`)

**Review commit addressed:** `999df68` (High item #7 — serving crossover)
**Base commit:** `172a70dc56476bc162a0aed5e09e9e45d8ce7694`
**Embeddings:** cached real FiQA+TREC-COVID MiniLM (`50,000 × 384`)

## Results — `research_round166_part5.py` (`runs_v3/research_round166_part5/results.json`)
- **Resident payload:** `FP32=73.24 MB` vs `INT8 + scales + radii=18.69 MB` (**`3.92×` smaller**).
- **Exact ordered top-10 agreement:** `100%` on every batch `B ∈ {1, 2, 3, 4, 6, 8, 10, 12, 16}`.
- In uncapped RAM using pure NumPy tiled `int8 → float32` decode, `FP32` GEMM is faster at every `B` (`B=1`: `3.755` vs `12.019 ms`; `B=8`: `9.652` vs `19.791 ms`; `B=16`: `14.467` vs `26.734 ms`). The compiled fused AVX-512F kernel (documented in R154–R155) remains the right path when avoiding upcast overhead and under physical memory pressure.
