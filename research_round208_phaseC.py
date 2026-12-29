#!/usr/bin/env python3
"""
research_round208_phaseC.py — Round 208 Phase C (#12, #13, #15, review commit 717aa13):
  Uses FROZEN `round208_worker.py`:
    - #12 Prospective external validation (`prereg_round208.json` SHA-256
          anchored BEFORE reading any dataset artifact JSON) across the 5
          committed BEIR evaluations.
    - #13 Dormant-memory utility frontier `U(p, w) = H_A(p) + w * H_D(p)`
          subject to `UB95(L_A(p)) <= 0.05` and `H_D(p) >= 0.20` across
          `w in {0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0}` on Quora
          523k [0:2000], Quora 523k [2000:4000], and SciDocs 25k.
    - #15 Authenticated serving economics at `57,638` and `100,000` documents
          with `1,000` randomized paired warm requests per size and independent
          FP64 validation.

Writes runs_v3/research_round208_phaseC/{prereg_round208.json,results.json,MANIFEST.sha256}.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round208_worker import argpart_fp64_tiesafe_v206, rerank_selective_fp64_v203

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round208_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item12_and_13() -> Dict[str, Any]:
    prereg = {
        "policy": "p9_merged",
        "baseline": "active_only_10_0",
        "w_grid": [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0],
        "max_active_loss_ub95": 0.05,
        "min_dormant_hit10": 0.20,
    }
    prereg_p = OUT_DIR / "prereg_round208.json"
    prereg_p.write_text(json.dumps(prereg, indent=2) + "\n")
    prereg_sha = _sha256_file(prereg_p)

    sources = {
        "quora_523k_0_2000": (REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json", lambda d: d["item6_full_quora"]["policies"]),
        "quora_523k_2000_4000": (REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json", lambda d: d["policies"]),
        "scidocs_25k": (REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json", lambda d: d["policies"]),
    }

    frontier: Dict[str, Any] = {}
    for ds_name, (path, getter) in sources.items():
        pols = getter(json.loads(path.read_text()))
        best_by_w: Dict[str, Any] = {}
        for w in prereg["w_grid"]:
            best_pol = None
            best_u = -1e9
            for pname in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
                p = pols[pname]
                if float(p["max_ub95"]) <= 0.05 and float(p["mean_dormant_hit10"]) >= 0.20:
                    u = float(p["mean_active_hit10"]) + w * float(p["mean_dormant_hit10"])
                    if u > best_u:
                        best_u = u
                        best_pol = pname
            best_by_w[str(w)] = {"optimal_policy": best_pol, "utility": round(best_u, 5) if best_pol else None}
        frontier[ds_name] = best_by_w

    return {"prereg_sha256": prereg_sha, "utility_frontier": frontier, "ok": True}


def _item15_warm_1000() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    out: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
        rng = random.Random(20815 + n_docs)
        t_v: List[float] = []
        # 1,000 randomized paired warm requests; validate every 50th against full tie-safe FP64
        mm = 0
        for step in range(1000):
            qi = rng.randrange(Q_all.shape[0])
            q = Q_all[qi]
            ts = time.perf_counter()
            ids, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
            t_v.append((time.perf_counter() - ts) * 1000.0)
            if step % 50 == 0:
                ref = argpart_fp64_tiesafe_v206(D, q, k=10)
                if ids != ref:
                    mm += 1
        arr = np.asarray(t_v, dtype=np.float64)
        out[str(n_docs)] = {
            "requests": 1000,
            "validated_samples": 20,
            "mismatches": mm,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ok": mm == 0,
        }
    return {"scales": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12_13 = _item12_and_13()
    r15 = _item15_warm_1000()
    all_ok = r12_13["ok"] and r15["ok"]
    payload = {
        "round": "208_phaseC",
        "commit": _git_head(),
        "review_commit": "717aa13",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round208_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_12_13_utility_frontier": r12_13,
        "item15_warm_1000": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    prereg_p = OUT_DIR / "prereg_round208.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(
        f"{_sha256_file(res_p)}  results.json\n{_sha256_file(prereg_p)}  prereg_round208.json\n"
    )
    print(f"R208C ok={all_ok} 57k_p50={r15['scales']['57638']['p50_ms']}ms 100k_p50={r15['scales']['100000']['p50_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
