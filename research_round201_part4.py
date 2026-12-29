#!/usr/bin/env python3
"""
research_round201_part4.py — Round 201 #10/#11 high-power expansion:
  Evaluates **3,000** completely fresh, disjoint BEIR Quora queries
  (`sorted(qrels.keys())[6000:9000]`) against **57,638** real MiniLM documents
  (same corpus scale as FiQA-57k) comparing FP32 vs FP64 top-10 order and set
  membership, reporting exact one-sided 95% Clopper-Pearson upper bound AND
  the selective FP64 fallback frontier (`tau in {1e-6, 1e-5, 1e-4, 1e-3}`).

Writes runs_v3/research_round201_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_part4"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "exetasis_data"
    / "hf_cache"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _cp_upper_95(mismatches: int, n: int) -> float:
    return 1.0 if (n <= 0 or mismatches >= n) else float(beta_dist.ppf(0.95, mismatches + 1, n - mismatches))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qdir = BEIR_DIR / "quora"

    quora_q: Dict[str, str] = {}
    with (qdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            quora_q[str(r["_id"])] = str(r.get("text", ""))
    qrels: Dict[str, Set[str]] = {}
    with (qdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t"); next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in quora_q:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    all_sorted = sorted(qrels.keys())
    prior = set(all_sorted[:6000])
    fresh_qids = all_sorted[6000:9000]
    assert len(prior & set(fresh_qids)) == 0
    q_texts = [quora_q[q] for q in fresh_qids]

    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    Q32 = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    D64 = D32.astype(np.float64)
    Q64 = Q32.astype(np.float64)

    n_q = len(Q32)
    ord_mm = set_mm = 0
    margins_32: List[float] = []
    mm_flags: List[bool] = []
    bs = 250
    for qs in range(0, n_q, bs):
        qe = min(n_q, qs + bs)
        S32 = Q32[qs:qe] @ D32.T
        S64 = Q64[qs:qe] @ D64.T
        for i in range(qe - qs):
            i32 = np.argsort(-S32[i], kind="mergesort")[:11]
            i64 = np.argsort(-S64[i], kind="mergesort")[:10]
            margins_32.append(float(S32[i, i32[9]] - S32[i, i32[10]]))
            is_mm = (i32[:10].tolist() != i64.tolist())
            mm_flags.append(is_mm)
            if is_mm:
                ord_mm += 1
            if set(i32[:10].tolist()) != set(i64.tolist()):
                set_mm += 1

    ub95_ord = _cp_upper_95(ord_mm, n_q)
    ub95_set = _cp_upper_95(set_mm, n_q)
    ma = np.asarray(margins_32, dtype=np.float64)
    mf = np.asarray(mm_flags, dtype=bool)
    frontier = {}
    for tau in (1e-6, 1e-5, 1e-4, 1e-3):
        trig = ma < tau
        caught = int((trig & mf).sum())
        frontier[f"{tau:.0e}"] = {
            "pct_queries_fp64": round(100.0 * float(trig.mean()), 3),
            "mismatches_caught": caught,
            "residual_mismatches": int(ord_mm - caught),
        }

    payload = {
        "round": "201_part4_3000q_rank_risk",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "query_source": "beir/quora[6000:9000]",
        "corpus_source": "real_100k_fiqa_tcov_minilm.npz[:57638]",
        "n_queries": n_q,
        "qid_overlap_with_prior": 0,
        "order_mismatches": ord_mm,
        "set_mismatches": set_mm,
        "min_margin_fp32": round(float(ma.min()), 8),
        "ub95_order_mismatch": round(ub95_ord, 6),
        "ub95_set_mismatch": round(ub95_set, 6),
        "selective_fp64_frontier": frontier,
        "all_ok": bool(n_q == 3000 and ub95_ord < 0.005),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R201p4 #10 3000q ok={payload['all_ok']} ord_mm={ord_mm}/3000 set_mm={set_mm}/3000 ub95_ord={ub95_ord:.6f} ub95_set={ub95_set:.6f}")
    print(f"R201p4 #11 frontier {frontier}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
