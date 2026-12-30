#!/usr/bin/env python3
"""
research_round253_part3_real_1m_nq_sparse_safe.py — Round 253 Part 3 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Re-runs the GENUINE **1,000,000 distinct real BEIR `nq`** GPU benchmark
  (`~/.cache/exetasis_beir/real_1m_nq_minilm_fp16.npy`, zero augmentation)
  with the corrected **sparse-safe boundary expansion**:
      `(~rev_g) & (sc16 >= kth_val)`
  Includes:
    - 128 real `nq` queries under live authorization churn (20% revoked,
      500 docs toggled per request, H2D mask transfer timed explicitly)
    - Explicit sparse-auth check (`eligible=4`) -> exact 4 docs, 0 ineligible
    - Explicit empty-auth check (`eligible=0`)  -> exact `[]`, 0 ineligible
    - Independent deterministic CPU FP32 reference (`np.lexsort`) over all 1M!

Writes runs_v3/research_round253_part3_real_1m_nq_sparse_safe/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part3_real_1m_nq_sparse_safe"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
CACHE_FP16 = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.npy"
CACHE_META = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.meta.json"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

GATED_C = 20
N_QUERIES = 128
CHURN_DOCS_PER_REQ = 500


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_nq_queries(n: int) -> np.ndarray:
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    q_texts: List[str] = []
    with (NQ_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            q_texts.append(str(json.loads(line)["text"]))
            if len(q_texts) >= n:
                break
    with torch.inference_mode():
        Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return Q


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(CACHE_META.read_text())
    X16 = np.load(CACHE_FP16)
    n = int(X16.shape[0])
    assert n == 1_000_000
    Q = _load_nq_queries(N_QUERIES)
    X32_ref = X16.astype(np.float32)
    ids_all = np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(25303)
    init_rev = rng.random(n) < 0.20
    churn_idx = np.array([rng.choice(n, size=CHURN_DOCS_PER_REQ, replace=False) for _ in range(N_QUERIES)], dtype=np.int32)

    torch.cuda.reset_peak_memory_stats()
    X_g = torch.from_numpy(X16).to(device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    resident_mb = float(X_g.numel() * X_g.element_size()) / (1024.0 * 1024.0)

    def _query_gpu(q_vec: np.ndarray, rev_mask: np.ndarray) -> List[int]:
        q_g = torch.from_numpy(q_vec).to(device="cuda", dtype=torch.float16)
        m_g = torch.from_numpy(rev_mask).to(device="cuda")
        sc16 = torch.mv(X_g, q_g).masked_fill(m_g, -6e4)
        kth_val = torch.topk(sc16, GATED_C).values[-1]
        cand_loc = torch.nonzero((~m_g) & (sc16 >= kth_val), as_tuple=False).squeeze(-1).cpu().numpy()
        if cand_loc.size == 0:
            return []
        sc32_c = X32_ref[cand_loc] @ q_vec
        return [int(x) for x in cand_loc[np.lexsort((cand_loc, -sc32_c))[:10]].tolist()]

    # Warmup
    _ = _query_gpu(Q[0], init_rev)
    torch.cuda.synchronize()

    rev = init_rev.copy()
    lats = []
    exact_matches = 0
    disclosures = 0
    for i in range(N_QUERIES):
        rev[churn_idx[i]] = ~rev[churn_idx[i]]
        sc_ref = X32_ref @ Q[i]
        sc_ref[rev] = -1e9
        ref10 = ids_all[np.lexsort((ids_all, -sc_ref))[:10]].tolist()

        ts = time.perf_counter()
        got10 = _query_gpu(Q[i], rev)
        lats.append((time.perf_counter() - ts) * 1000.0)

        if any(bool(rev[x]) for x in got10):
            disclosures += 1
        if got10 == ref10:
            exact_matches += 1

    # Explicit sparse (4 eligible) & empty (0 eligible) controls on real 1M NQ!
    rev_sparse = np.ones(n, dtype=bool)
    allow4 = sorted(rng.choice(n, size=4, replace=False).tolist())
    rev_sparse[allow4] = False
    got_sparse = _query_gpu(Q[0], rev_sparse)
    sparse_ok = bool(len(got_sparse) == 4 and set(got_sparse) == set(allow4))

    rev_empty = np.ones(n, dtype=bool)
    got_empty = _query_gpu(Q[0], rev_empty)
    empty_ok = bool(got_empty == [])

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    all_ok = bool(exact_matches == N_QUERIES and disclosures == 0 and sparse_ok and empty_ok)

    payload: Dict[str, Any] = {
        "round": "253_part3_real_1m_nq_sparse_safe",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus_meta": meta,
        "gated_c": GATED_C,
        "selection_rule": "(~m_g) & (sc16 >= kth_val)",
        "resident_vram_mb": round(resident_mb, 2),
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "exact_matches": f"{exact_matches}/{N_QUERIES}",
        "exact_ordered_pct": round(exact_matches / N_QUERIES * 100.0, 2),
        "sparse_4_eligible_ok": sparse_ok,
        "empty_0_eligible_ok": empty_ok,
        "disclosures": disclosures,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R253p3 ok={all_ok} exact={payload['exact_matches']} sparse4={sparse_ok} empty0={empty_ok} "
        f"p50={payload['p50_ms']}ms p99={payload['p99_ms']}ms vram={payload['peak_vram_mb']}MB disc={disclosures}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
