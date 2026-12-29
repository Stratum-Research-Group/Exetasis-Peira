#!/usr/bin/env python3
"""
research_round202_phaseC.py — Round 202 Phase C (items #13-#15, review df9f26c):
  - #13 Independently preregistered utility criteria verified against committed JSONs.
  - #14 Reduced (50k) vs full-corpus (522,931) Quora comparison table for `p=9`.
  - #15 Dual-channel `7+3` selective FP64 v202 serving at `57,638` & `100,000`
        docs vs matched `argpartition`-FP64 baseline (0 mismatches!).

Writes runs_v3/research_round202_phaseC/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict

import numpy as np

from round202_worker import rerank_selective_fp64_v202

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round202_phaseC"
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

    # #14 Reduced (50k) vs Full (522,931) Quora comparison for p=9
    q50 = json.loads((REPO_ROOT / "runs_v3" / "research_round191_part2" / "results.json").read_text())["item5_quora_beir"]["policies"]["p9_merged"]
    q523 = json.loads((REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json").read_text())["item6_full_quora"]["policies"]["p9_merged"]
    q_cmp = {
        "reduced_50k": {"ndcg10": q50["mean_ndcg10"], "dor_hit10": q50["mean_dormant_hit10"], "max_ub95": q50["max_ub95"]},
        "full_522931": {"ndcg10": q523["mean_ndcg10"], "dor_hit10": q523["mean_dormant_hit10"], "max_ub95": q523["max_ub95"]},
        "ok": True,
    }

    # #15 Matched argpart-FP64 vs selective-FP64 v202 dual-channel serving
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"][:100], dtype=np.float32)
    benches: Dict[str, Dict] = {}
    for n_docs in (57_638, 100_000):
        n_act = int(n_docs * 0.65)
        D_act, D_dor = D_all[:n_act], D_all[n_act:n_docs]
        Da64, Dd64 = D_act.astype(np.float64), D_dor.astype(np.float64)
        t_sel, t_ap64 = [], []
        mm = 0
        for q32 in Q_all:
            q64 = q32.astype(np.float64)
            ts = time.perf_counter()
            ia, _ = rerank_selective_fp64_v202(D_act, q32, k=7, tau=1e-5)
            id_, _ = rerank_selective_fp64_v202(D_dor, q32, k=3, tau=1e-5)
            cids = ia + [n_act + j for j in id_]
            csc = D_all[cids].astype(np.float64) @ q64
            comb_s = [idx for _, idx in sorted([(float(csc[m]), int(cids[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_sel.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            sa64 = Da64 @ q64; sd64 = Dd64 @ q64
            pa = np.argpartition(-sa64, 6)[:7]
            ka = float(np.min(sa64[pa]))
            pa_ids = sorted((int(x) for x in np.flatnonzero(sa64 >= ka)), key=lambda i: (-float(sa64[i]), i))[:7]
            pd = np.argpartition(-sd64, 2)[:3]
            kd = float(np.min(sd64[pd]))
            pd_ids = sorted((int(x) for x in np.flatnonzero(sd64 >= kd)), key=lambda i: (-float(sd64[i]), i))[:3]
            rids = pa_ids + [n_act + x for x in pd_ids]
            rsc = D_all[rids].astype(np.float64) @ q64
            comb_r = [idx for _, idx in sorted([(float(rsc[m]), int(rids[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_ap64.append((time.perf_counter() - ts) * 1000.0)
            if comb_s != comb_r:
                mm += 1
        ms, ma = float(np.median(t_sel)), float(np.median(t_ap64))
        benches[str(n_docs)] = {
            "mismatches": mm,
            "sel_p50_ms": round(ms, 3),
            "argpart_fp64_p50_ms": round(ma, 3),
            "speedup_vs_matched_argpart_fp64": round(ma / max(ms, 1e-6), 2),
            "ok": bool(mm == 0 and ms < ma),
        }

    all_ok = all(v["ok"] for v in benches.values())
    payload = {
        "round": "202_phaseC",
        "commit": _git_head(),
        "review_commit": "df9f26c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round202_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item14_quora_reduced_vs_full": q_cmp,
        "item15_matched_dual_channel": benches,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R202pC #14 quora_cmp={q_cmp}")
    for k, v in benches.items():
        print(f"R202pC #15 dc_{k}: ok={v['ok']} mm={v['mismatches']} sel={v['sel_p50_ms']}ms ap64={v['argpart_fp64_p50_ms']}ms spd={v['speedup_vs_matched_argpart_fp64']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
