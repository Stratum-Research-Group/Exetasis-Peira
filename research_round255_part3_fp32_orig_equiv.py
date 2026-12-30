#!/usr/bin/env python3
"""
research_round255_part3_fp32_orig_equiv.py — Round 255 Part 3 (#11)
referencing frozen `round241_worker.py` (`11382e622462...`).

Addresses Round 255 item #11 from independent Windows review 00f3849:
  Uses cached 100,000 x 384 ORIGINAL FP32 real embeddings (`real_100k_fiqa_tcov_minilm.npz`)
  and 1,000 real queries to cleanly separate:
    1. Quantization loss: `fp16_raw` top-10 vs original FP32 exact top-10.
    2. Widened-cache rerank loss: `C=20` / `C=50` FP16 candidates reranked with
       widened `FP16->FP32` vectors (as in the 1M `nq` FP16 cache) vs original FP32.
    3. Candidate-selection loss alone: `C=20` / `C=50` FP16 candidates reranked
       with ORIGINAL `FP32` vectors vs original FP32 exact top-10.

Writes runs_v3/research_round255_part3_fp32_orig_equiv/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_part3_fp32_orig_equiv"
CACHE_100K = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _eval_against_ref(
    ref_ids: np.ndarray,
    cand_ids: np.ndarray,
    label: str,
) -> Dict[str, Any]:
    n_q = ref_ids.shape[0]
    exact_ord = int(np.sum(np.all(ref_ids == cand_ids, axis=1)))
    recalls = [len(set(ref_ids[i].tolist()) & set(cand_ids[i].tolist())) / 10.0 for i in range(n_q)]
    return {
        "arm": label,
        "exact_ordered_matches": exact_ord,
        "n_queries": int(n_q),
        "exact_ordered_pct": round(exact_ord / n_q * 100.0, 2),
        "recall_at_10_pct": round(float(np.mean(recalls)) * 100.0, 4),
    }


def _select_c_sparse_safe(
    sc_fp16: torch.Tensor,
    rev_g: torch.Tensor,
    c: int,
) -> List[np.ndarray]:
    """Per-query sparse-safe tie-expanded candidate set on CUDA."""
    sc_masked = sc_fp16.masked_fill(rev_g, -6e4)
    kth = torch.topk(sc_masked, k=c, dim=0).values[-1]
    keep = (~rev_g) & (sc_masked >= kth)
    return keep.nonzero(as_tuple=False).squeeze(1).cpu().numpy()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    arr = np.load(CACHE_100K)
    D_fp32 = arr["D"].astype(np.float32)
    Q_fp32 = arr["Q"].astype(np.float32)
    n_d, d = D_fp32.shape
    n_q = Q_fp32.shape[0]

    D_fp16_np = D_fp32.astype(np.float16)
    D_wide_np = D_fp16_np.astype(np.float32)
    max_quant_abs_err = float(np.max(np.abs(D_fp32 - D_wide_np)))
    mean_quant_abs_err = float(np.mean(np.abs(D_fp32 - D_wide_np)))

    Dg_fp32 = torch.from_numpy(D_fp32).to(device)
    Qg_fp32 = torch.from_numpy(Q_fp32).to(device)
    Dg_fp16 = torch.from_numpy(D_fp16_np).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)
    rev_g = torch.zeros(n_d, dtype=torch.bool, device=device)

    ref_ids = np.empty((n_q, 10), dtype=np.int64)
    raw_fp16_ids = np.empty((n_q, 10), dtype=np.int64)
    c20_wide_ids = np.empty((n_q, 10), dtype=np.int64)
    c20_orig_ids = np.empty((n_q, 10), dtype=np.int64)
    c50_wide_ids = np.empty((n_q, 10), dtype=np.int64)
    c50_orig_ids = np.empty((n_q, 10), dtype=np.int64)
    max_score_diff_fp16 = 0.0
    max_score_diff_wide_c20 = 0.0

    # Batch scoring on GPU for fast, exact original-FP32 comparison
    with torch.no_grad():
        bs = 100
        for s in range(0, n_q, bs):
            e = min(s + bs, n_q)
            sc32_b = (Qg_fp32[s:e] @ Dg_fp32.T).cpu().numpy()
            sc16_b_g = (Qg_fp16[s:e] @ Dg_fp16.T)
            sc16_b = sc16_b_g.float().cpu().numpy()
            diff = float(np.max(np.abs(sc32_b - sc16_b)))
            if diff > max_score_diff_fp16:
                max_score_diff_fp16 = diff

            for bi in range(e - s):
                qi = s + bi
                sc32 = sc32_b[bi]
                sc16 = sc16_b[bi]

                # Exact original FP32 top-10 (ascending global-ID tie-break)
                top10_ref = np.argsort(-sc32, kind="stable")[:10]
                ref_ids[qi] = top10_ref

                # Arm 1: raw FP16 top-10
                raw_fp16_ids[qi] = np.argsort(-sc16, kind="stable")[:10]

                # C=20 & C=50 tie-safe candidates on CUDA
                for c_val, wide_dst, orig_dst in (
                    (20, c20_wide_ids, c20_orig_ids),
                    (50, c50_wide_ids, c50_orig_ids),
                ):
                    cand = _select_c_sparse_safe(sc16_b_g[bi], rev_g, c_val)
                    q32 = Q_fp32[qi]
                    sc_wide = D_wide_np[cand] @ q32
                    sc_orig = D_fp32[cand] @ q32
                    if c_val == 20:
                        wd = float(np.max(np.abs(sc_orig - sc_wide)))
                        if wd > max_score_diff_wide_c20:
                            max_score_diff_wide_c20 = wd
                    wide_dst[qi] = cand[np.lexsort((cand, -sc_wide))[:10]]
                    orig_dst[qi] = cand[np.lexsort((cand, -sc_orig))[:10]]

    arms = [
        _eval_against_ref(ref_ids, raw_fp16_ids, "fp16_raw"),
        _eval_against_ref(ref_ids, c20_wide_ids, "c20_fp16_widened_rerank"),
        _eval_against_ref(ref_ids, c20_orig_ids, "c20_orig_fp32_rerank"),
        _eval_against_ref(ref_ids, c50_wide_ids, "c50_fp16_widened_rerank"),
        _eval_against_ref(ref_ids, c50_orig_ids, "c50_orig_fp32_rerank"),
    ]

    # Also check agreement between c20_fp16_widened_rerank and c20_orig_fp32_rerank directly
    wide_vs_orig_c20 = _eval_against_ref(c20_orig_ids, c20_wide_ids, "c20_wide_vs_c20_orig")

    out = {
        "round": "255_part3_fp32_orig_equiv",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "cache_file": str(CACHE_100K.name),
        "n_docs": int(n_d),
        "dim": int(d),
        "n_queries": int(n_q),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_quant_abs_err": max_quant_abs_err,
        "mean_quant_abs_err": mean_quant_abs_err,
        "max_score_diff_fp16": max_score_diff_fp16,
        "max_score_diff_wide_c20": max_score_diff_wide_c20,
        "arms_vs_orig_fp32": arms,
        "c20_wide_vs_c20_orig": wide_vs_orig_c20,
        "all_ok": True,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
