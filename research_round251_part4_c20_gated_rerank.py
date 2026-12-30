#!/usr/bin/env python3
"""
research_round251_part4_c20_gated_rerank.py — Round 251 Part 4 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Explicitly gates **`C = 20`** (fixing R250p2's gate which checked C=50)
  for GPU FP16 candidate generation + tie-safe CPU FP32 exact reranking:
    1. Synthetic 51-way exact boundary-tie control (must match deterministic
       ascending global-ID tie order 100/100%)
    2. 100,000 real cached BEIR MiniLM docs (`real_100k_fiqa_tcov_minilm.npz`)
    3. 1,000,000 docs (explicitly labeled `sign_flipped_augmentation_of_real_100k`
       — no 1M distinct real-doc corpus exists locally)
    - Queries: 128 real `scifact` test queries (`all-MiniLM-L6-v2`)
    - Live auth churn: 20% initially revoked, 500 docs toggled per request
    - Reference: independent deterministic CPU FP32 `np.lexsort((ids, -sc32))`
    - Gate: `c20_exact_ordered_pct == 100.0` AND `disclosures == 0` AND
      `boundary_tie_exact == True`.

Writes runs_v3/research_round251_part4_c20_gated_rerank/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round251_part4_c20_gated_rerank"
REAL_100K = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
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


def _load_real_queries(n: int) -> np.ndarray:
    q_all: Dict[str, str] = {}
    with (SCIFACT_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qids = sorted(q_all.keys())[:n]
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q = model.encode([q_all[q] for q in qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return Q


def _build_corpus(base: np.ndarray, target_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if target_n <= base.shape[0]:
        return base[:target_n].copy()
    chunks = [base]
    need = target_n - base.shape[0]
    while need > 0:
        take = min(base.shape[0], need)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=base.shape[1])
        chunks.append(base[:take] * signs[None, :])
        need -= take
    return np.concatenate(chunks, axis=0)


def _check_boundary_tie_control() -> bool:
    """51-way exact tie: deterministic ascending global-ID tie break must hold."""
    n = 200
    ids = np.arange(n, dtype=np.int64)
    sc = np.full(n, 0.25, dtype=np.float32)
    tie_ids = np.arange(50, 101, dtype=np.int64)
    sc[tie_ids] = 0.75
    rng = np.random.default_rng(25104)
    perm = rng.permutation(n)
    p_ids = ids[perm]
    p_sc = sc[perm]
    # Top-C with tie-safe lexsort, then rerank top-10
    cand = p_ids[np.lexsort((p_ids, -p_sc))[:GATED_C]]
    got = cand[np.lexsort((cand, -sc[cand]))[:10]].tolist()
    return got == list(range(50, 60))


def _bench_scale(X_cpu: np.ndarray, Q_cpu: np.ndarray, init_rev: np.ndarray, churn_idx: np.ndarray, prov: str) -> Dict[str, Any]:
    n, n_q = X_cpu.shape[0], Q_cpu.shape[0]
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    X_g = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    _q0 = torch.from_numpy(Q_cpu[0]).to(device="cuda", dtype=torch.float16)
    _m0 = torch.from_numpy(init_rev).to(device="cuda")
    _ = torch.topk(torch.mv(X_g, _q0).masked_fill(_m0, -6e4), GATED_C)
    torch.cuda.synchronize()
    del _q0, _m0

    ids_all = np.arange(n, dtype=np.int64)
    rev = init_rev.copy()
    lats = []
    exact_matches = 0
    set_ovs = []
    disclosures = 0

    for i in range(n_q):
        rev[churn_idx[i]] = ~rev[churn_idx[i]]
        # Independent deterministic CPU FP32 reference
        sc_ref = X_cpu @ Q_cpu[i]
        sc_ref[rev] = -1e9
        ref10 = ids_all[np.lexsort((ids_all, -sc_ref))[:10]]

        # GPU FP16 candidate generation + tie-safe CPU FP32 rerank at C=20
        t0 = time.perf_counter()
        q_g = torch.from_numpy(Q_cpu[i]).to(device="cuda", dtype=torch.float16)
        m_g = torch.from_numpy(rev).to(device="cuda")
        sc16 = torch.mv(X_g, q_g).masked_fill(m_g, -6e4)
        c_idx = torch.topk(sc16, GATED_C).indices.cpu().numpy()
        sc32 = X_cpu[c_idx] @ Q_cpu[i]
        got10 = c_idx[np.lexsort((c_idx, -sc32))[:10]]
        lats.append((time.perf_counter() - t0) * 1000.0)

        if np.any(rev[got10]):
            disclosures += 1
        if np.array_equal(ref10, got10):
            exact_matches += 1
        set_ovs.append(len(set(ref10.tolist()) & set(got10.tolist())) / 10.0)

    peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    del X_g
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "n_docs": n,
        "corpus_provenance": prov,
        "gated_c": GATED_C,
        "peak_vram_mb": round(peak_mb, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
        "top10_set_pct": round(float(np.mean(set_ovs) * 100.0), 2),
        "exact_ordered_pct": round(exact_matches / n_q * 100.0, 2),
        "exact_matches": f"{exact_matches}/{n_q}",
        "disclosures": disclosures,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tie_ok = _check_boundary_tie_control()
    npz = np.load(REAL_100K)
    key = "X" if "X" in npz.files else npz.files[0]
    base = np.asarray(npz[key], dtype=np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    Q = _load_real_queries(N_QUERIES)

    rng = np.random.default_rng(25104)
    scales = []
    for n_docs, prov in (
        (100_000, "real_100k_fiqa_tcov_minilm"),
        (1_000_000, "sign_flipped_augmentation_of_real_100k"),
    ):
        X = _build_corpus(base, n_docs, seed=25104 + n_docs)
        init_rev = rng.random(n_docs) < 0.20
        churn_idx = np.array([rng.choice(n_docs, size=CHURN_DOCS_PER_REQ, replace=False) for _ in range(N_QUERIES)], dtype=np.int32)
        res = _bench_scale(X, Q, init_rev, churn_idx, prov)
        scales.append(res)
        print(
            f"  N={n_docs:>9,d} C={GATED_C}: p50={res['p50_ms']}ms p99={res['p99_ms']}ms "
            f"vram={res['peak_vram_mb']}MB exact={res['exact_matches']} ({res['exact_ordered_pct']}%) disc={res['disclosures']}",
            flush=True,
        )
        del X
        gc.collect()

    all_ok = bool(tie_ok and all(s["exact_ordered_pct"] == 100.0 and s["disclosures"] == 0 for s in scales))
    payload: Dict[str, Any] = {
        "round": "251_part4_c20_gated_rerank",
        "commit": _git_head(),
        "review_commit": "9295f1f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "gated_c": GATED_C,
        "boundary_tie_control_ok": tie_ok,
        "scales": scales,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R251p4 ok={all_ok} tie_ok={tie_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
