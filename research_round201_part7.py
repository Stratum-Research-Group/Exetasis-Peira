#!/usr/bin/env python3
"""
research_round201_part7.py — Live dual-channel 7+3 score-merged selective FP64
retrieval at `57,638` and `100,000` documents (`real_100k_fiqa_tcov_minilm.npz`):
  - Uses `rerank_selective_fp64_v201` independently on active (65%) and
    dormant (35%) channels, then merges the top-7 active + top-3 dormant
    candidates in exact FP64 (only 10 dot products!)!
  - Verifies **0 mismatches** vs independent full-corpus FP64 reference oracle
    across 100 real queries per scale (200 total), reporting `p50/p95/p99` ms,
    fallback rates, and speedup vs full-corpus FP64!

Writes runs_v3/research_round201_part7/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from research_round201_part6 import rerank_selective_fp64_v201

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_part7"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"][:100], dtype=np.float32)

    benchmarks: Dict[str, Dict] = {}
    for n_docs in (57_638, 100_000):
        n_act = int(n_docs * 0.65)
        D_act = D_all[:n_act]
        D_dor = D_all[n_act:n_docs]
        D_act64 = D_act.astype(np.float64)
        D_dor64 = D_dor.astype(np.float64)

        t_sel: List[float] = []
        t_f64: List[float] = []
        act_modes: Dict[str, int] = {"fp32": 0, "fp64_cand": 0, "fp64_full": 0}
        dor_modes: Dict[str, int] = {"fp32": 0, "fp64_cand": 0, "fp64_full": 0}
        mismatches = 0

        for i in range(len(Q_all)):
            q32 = Q_all[i]
            q64 = q32.astype(np.float64)

            ts = time.perf_counter()
            ia, ma = rerank_selective_fp64_v201(D_act, q32, k=7, tau=1e-5)
            id_, md = rerank_selective_fp64_v201(D_dor, q32, k=3, tau=1e-5)
            # Exact FP64 merge on only 10 winning candidates!
            cand_ids = ia + [n_act + j for j in id_]
            cand_sc = D_all[cand_ids].astype(np.float64) @ q64
            comb_sel = [idx for _, idx in sorted([(float(cand_sc[m]), int(cand_ids[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_sel.append((time.perf_counter() - ts) * 1000.0)
            act_modes[ma] += 1
            dor_modes[md] += 1

            ts = time.perf_counter()
            sa64 = D_act64 @ q64
            sd64 = D_dor64 @ q64
            ia64 = [int(x) for x in np.argsort(-sa64, kind="mergesort")[:7]]
            id64 = [n_act + int(x) for x in np.argsort(-sd64, kind="mergesort")[:3]]
            ref_sc = D_all[ia64 + id64].astype(np.float64) @ q64
            comb_ref = [idx for _, idx in sorted([(float(ref_sc[m]), int((ia64 + id64)[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_f64.append((time.perf_counter() - ts) * 1000.0)

            if comb_sel != comb_ref:
                mismatches += 1

        ms = float(np.median(t_sel))
        mf = float(np.median(t_f64))
        benchmarks[str(n_docs)] = {
            "n_docs": n_docs,
            "n_queries": len(Q_all),
            "mismatches_vs_fp64": mismatches,
            "act_modes": act_modes,
            "dor_modes": dor_modes,
            "sel_p50_ms": round(ms, 3),
            "sel_p95_ms": round(float(np.percentile(t_sel, 95)), 3),
            "sel_p99_ms": round(float(np.percentile(t_sel, 99)), 3),
            "full_fp64_p50_ms": round(mf, 3),
            "speedup_vs_full_fp64": round(mf / max(ms, 1e-6), 2),
            "ok": bool(mismatches == 0 and ms < mf),
        }

    all_ok = all(v["ok"] for v in benchmarks.values())
    payload = {
        "round": "201_part7_dual_channel_selective_fp64",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "benchmarks": benchmarks,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for k, v in benchmarks.items():
        print(f"R201p7 dc_{k}: ok={v['ok']} mm={v['mismatches_vs_fp64']}/100 sel={v['sel_p50_ms']}ms p99={v['sel_p99_ms']}ms f64={v['full_fp64_p50_ms']}ms spd={v['speedup_vs_full_fp64']}x act={v['act_modes']} dor={v['dor_modes']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
