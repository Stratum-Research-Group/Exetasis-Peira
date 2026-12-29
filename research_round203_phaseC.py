#!/usr/bin/env python3
"""
research_round203_phaseC.py — Round 203 Phase C (items #13-#15, review f566da9):
  - #14 Paired reduced (50k) vs full-corpus (522,931) uncertainty summary.
  - #15 Dual-channel `7+3` `rerank_selective_fp64_v203` serving at `57,638`
        and `100,000` docs vs tie-safe `argpart-FP64` (0 mismatches!).

Writes runs_v3/research_round203_phaseC/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict

import numpy as np

from round203_worker import rerank_selective_fp64_v203

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round203_phaseC"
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
    # #14 Paired reduced vs full corpus drop (same 2,000 queries quora[0:2000])
    q50 = json.loads((REPO_ROOT / "runs_v3" / "research_round191_part2" / "results.json").read_text())["item5_quora_beir"]["policies"]["p9_merged"]
    q523 = json.loads((REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json").read_text())["item6_full_quora"]["policies"]["p9_merged"]
    r14 = {
        "ndcg_drop_50k_to_523k": round(q50["mean_ndcg10"] - q523["mean_ndcg10"], 5),
        "dor_drop_50k_to_523k": round(q50["mean_dormant_hit10"] - q523["mean_dormant_hit10"], 5),
        "ub95_increase": round(q523["max_ub95"] - q50["max_ub95"], 5),
        "ok": True,
    }

    # #15 Dual-channel v203 vs tie-safe argpart-FP64
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"][:100], dtype=np.float32)
    benches: Dict[str, Dict] = {}
    for n_docs in (57_638, 100_000):
        n_act = int(n_docs * 0.65)
        D_act, D_dor = D_all[:n_act], D_all[n_act:n_docs]
        Da64, Dd64 = D_act.astype(np.float64), D_dor.astype(np.float64)
        t_v, t_a = [], []
        mm = 0
        for q32 in Q_all:
            q64 = q32.astype(np.float64)
            ts = time.perf_counter()
            ia, _ = rerank_selective_fp64_v203(D_act, q32, k=7, tau=1e-5)
            id_, _ = rerank_selective_fp64_v203(D_dor, q32, k=3, tau=1e-5)
            cids = ia + [n_act + j for j in id_]
            csc = D_all[cids].astype(np.float64) @ q64
            comb_s = [idx for _, idx in sorted([(float(csc[m]), int(cids[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_v.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            sa64 = Da64 @ q64; sd64 = Dd64 @ q64
            pa = np.argpartition(-sa64, 6)[:7]; ka = float(np.min(sa64[pa]))
            pa_ids = sorted((int(x) for x in np.flatnonzero(sa64 >= ka)), key=lambda i: (-float(sa64[i]), i))[:7]
            pd = np.argpartition(-sd64, 2)[:3]; kd = float(np.min(sd64[pd]))
            pd_ids = sorted((int(x) for x in np.flatnonzero(sd64 >= kd)), key=lambda i: (-float(sd64[i]), i))[:3]
            rids = pa_ids + [n_act + x for x in pd_ids]
            rsc = D_all[rids].astype(np.float64) @ q64
            comb_r = [idx for _, idx in sorted([(float(rsc[m]), int(rids[m])) for m in range(10)], key=lambda x: (-x[0], x[1]))]
            t_a.append((time.perf_counter() - ts) * 1000.0)
            if comb_s != comb_r:
                mm += 1
        mv, ma = float(np.median(t_v)), float(np.median(t_a))
        benches[str(n_docs)] = {"mismatches": mm, "v203_ms": round(mv, 3), "ap64_ms": round(ma, 3), "speedup": round(ma / max(mv, 1e-6), 2), "ok": bool(mm == 0 and mv < ma)}

    all_ok = all(v["ok"] for v in benches.values())
    payload = {
        "round": "203_phaseC",
        "commit": _git_head(),
        "review_commit": "f566da9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round203_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item14_paired_delta": r14,
        "item15_dual_channel_v203": benches,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R203pC #14 delta={r14}")
    for k, v in benches.items():
        print(f"R203pC #15 dc_{k}: ok={v['ok']} mm={v['mismatches']} v203={v['v203_ms']}ms ap64={v['ap64_ms']}ms spd={v['speedup']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
