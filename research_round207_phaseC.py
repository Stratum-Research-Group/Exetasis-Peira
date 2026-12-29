#!/usr/bin/env python3
"""
research_round207_phaseC.py — Round 207 Phase C (review commit e653920):
  Tie-safe numerical & dual-channel serving economics reusing FROZEN
  round207_worker.py at `57,638` and `100,000` documents (`n_queries=30`).

Writes runs_v3/research_round207_phaseC/results.json and MANIFEST.sha256.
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

from round207_worker import argpart_fp64_tiesafe_v206, rerank_selective_fp64_v203

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round207_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_scale(D_all: np.ndarray, Q_all: np.ndarray, n_docs: int, n_q: int = 30) -> Dict[str, Any]:
    D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
    rng = random.Random(20700 + n_docs)
    t_v, t_a = [], []
    mm = 0
    for qi in range(n_q):
        q = Q_all[qi]
        order = ["v203", "ts64"]
        rng.shuffle(order)
        out: Dict[str, List[int]] = {}
        for arm in order:
            ts = time.perf_counter()
            if arm == "v203":
                ids, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
                t_v.append((time.perf_counter() - ts) * 1000.0)
            else:
                ids = argpart_fp64_tiesafe_v206(D, q, k=10)
                t_a.append((time.perf_counter() - ts) * 1000.0)
            out[arm] = ids
        if out["v203"] != out["ts64"]:
            mm += 1
    mv = float(np.median(t_v))
    ma = float(np.median(t_a))
    return {"mismatches": mm, "v203_ms": round(mv, 3), "ts64_ms": round(ma, 3), "speedup": round(ma / mv, 2), "ok": mm == 0}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    b57 = _bench_scale(D_all, Q_all, 57_638, n_q=30)
    b100 = _bench_scale(D_all, Q_all, 100_000, n_q=30)
    all_ok = b57["ok"] and b100["ok"]
    payload = {
        "round": "207_phaseC",
        "commit": _git_head(),
        "review_commit": "e653920",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round207_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "tiesafe_economics": {"57638": b57, "100000": b100},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R207C ok={all_ok} 57k={b57['v203_ms']}vs{b57['ts64_ms']}ms({b57['speedup']}x) 100k={b100['v203_ms']}vs{b100['ts64_ms']}ms({b100['speedup']}x) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
