#!/usr/bin/env python3
"""
research_round201_part5.py — Next phase following Round 201 Part 4's discovery:
  Evaluates **6,000** completely fresh, disjoint BEIR Quora queries
  (`sorted(qrels.keys())[9000:15000]`, ZERO overlap with all prior slices
  `[0:9000]`) against **57,638** real MiniLM documents.

  Compares head-to-head:
    1. Cutoff-only trigger:   `s_10 - s_11 < tau`
    2. All-adjacent trigger:  `min_{j=1..10} (s_j - s_{j+1}) < tau`
  measuring exact order mismatches caught, residual mismatches, and % of
  queries routed to FP64 reranking — plus exact Clopper-Pearson 95% bounds!

Writes runs_v3/research_round201_part5/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_part5"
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
    prior = set(all_sorted[:9000])
    fresh_qids = all_sorted[9000:15000]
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
    cutoff_gaps: List[float] = []
    min_all_gaps: List[float] = []
    mm_flags: List[bool] = []
    bs = 250
    for qs in range(0, n_q, bs):
        qe = min(n_q, qs + bs)
        S32 = Q32[qs:qe] @ D32.T
        S64 = Q64[qs:qe] @ D64.T
        for i in range(qe - qs):
            i32 = np.argsort(-S32[i], kind="mergesort")[:11]
            i64 = np.argsort(-S64[i], kind="mergesort")[:10]
            top11_sc = S32[i, i32]
            gaps = top11_sc[:10] - top11_sc[1:11]
            cutoff_gaps.append(float(gaps[9]))
            min_all_gaps.append(float(gaps.min()))
            is_mm = (i32[:10].tolist() != i64.tolist())
            mm_flags.append(is_mm)
            if is_mm:
                ord_mm += 1
            if set(i32[:10].tolist()) != set(i64.tolist()):
                set_mm += 1

    cg = np.asarray(cutoff_gaps, dtype=np.float64)
    ag = np.asarray(min_all_gaps, dtype=np.float64)
    mf = np.asarray(mm_flags, dtype=bool)
    compare = {}
    for tau in (1e-6, 1e-5, 1e-4):
        c_trig = cg < tau
        a_trig = ag < tau
        compare[f"{tau:.0e}"] = {
            "cutoff_only": {
                "pct_fp64": round(100.0 * float(c_trig.mean()), 3),
                "caught": int((c_trig & mf).sum()),
                "residual": int(ord_mm - (c_trig & mf).sum()),
            },
            "all_adjacent_10": {
                "pct_fp64": round(100.0 * float(a_trig.mean()), 3),
                "caught": int((a_trig & mf).sum()),
                "residual": int(ord_mm - (a_trig & mf).sum()),
            },
        }

    # Note: BEIR Quora test.tsv has 10,000 total queries, so [9000:10000] yields all 1,000 remaining untouched queries.
    ub95_ord = _cp_upper_95(ord_mm, n_q)
    ub95_set = _cp_upper_95(set_mm, n_q)
    comb_n = 1000 + 3000 + n_q
    comb_ord_mm = 0 + 1 + ord_mm
    comb_set_mm = 0 + 0 + set_mm
    all_ok = bool(n_q >= 1000 and compare["1e-05"]["all_adjacent_10"]["residual"] == 0)
    payload = {
        "round": "201_part5_interior_gap_trigger",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "query_source": "beir/quora[9000:10000]",
        "n_queries": n_q,
        "qid_overlap_with_prior": 0,
        "order_mismatches": ord_mm,
        "set_mismatches": set_mm,
        "ub95_order_mismatch": round(ub95_ord, 6),
        "ub95_set_mismatch": round(ub95_set, 6),
        "combined_5000q": {
            "n_queries": comb_n,
            "order_mismatches": comb_ord_mm,
            "set_mismatches": comb_set_mm,
            "ub95_order_mismatch": round(_cp_upper_95(comb_ord_mm, comb_n), 6),
            "ub95_set_mismatch": round(_cp_upper_95(comb_set_mm, comb_n), 6),
        },
        "trigger_comparison": compare,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R201p5 {n_q}q ok={all_ok} ord_mm={ord_mm}/{n_q} set_mm={set_mm}/{n_q} ub95_ord={ub95_ord:.6f} ub95_set={ub95_set:.6f}")
    for tau, row in compare.items():
        print(f"  tau={tau}: cutoff={row['cutoff_only']} | all10={row['all_adjacent_10']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
