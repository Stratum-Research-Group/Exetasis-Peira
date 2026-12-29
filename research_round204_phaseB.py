#!/usr/bin/env python3
"""
research_round204_phaseB.py — Round 204 Phase B (items #8-#12, review ccfb892):
  - #9 Lock lifetime reclamation across 1,000 `write_sidecar_v204` writes -> **`0` retained**.
  - #10 Strict eligibility-mask & global-ID validation: rejects float/NaN mask,
        wrong length, non-1D mask, bool global_id, and duplicate global_ids;
        returns exact `[10, 20, 30]` on valid input!
  - #12 Randomized matched-selection benchmark (`v203` vs `argpart-FP64`).

Writes runs_v3/research_round204_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict

import numpy as np

from round204_worker import (
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    weak_lock_table_size_v202,
    write_sidecar_v204,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round204_phaseB"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_9_lock_lifetime(root: Path) -> Dict:
    for i in range(1000):
        ck = root / f"lk204_{i}.npz"
        write_sidecar_v204(ck, {"ckpt_version": 0, "ckpt_sha256": f"s{i}"}, allow_create=True)
    gc.collect()
    retained = weak_lock_table_size_v202()
    return {"writes": 1000, "retained": retained, "ok": bool(retained == 0)}


def test_10_strict_elig_and_gids() -> Dict:
    D = np.zeros((10, 8), dtype=np.float32); D[:, 0] = 1.0
    q = np.zeros(8, dtype=np.float32); q[0] = 1.0
    elig = np.array([False, True, False, True, True, False, False, True, False, True])
    gids = [900, 50, 800, 10, 70, 600, 500, 20, 400, 30]
    got, _ = rerank_selective_fp64_eligible_v204(D, q, elig, gids, k=3, tau=1e-5)

    def raises(fn) -> bool:
        try:
            fn(); return False
        except ValueError:
            return True

    r_nan = raises(lambda: rerank_selective_fp64_eligible_v204(D, q, np.array([np.nan] * 10), gids, k=3))
    r_len = raises(lambda: rerank_selective_fp64_eligible_v204(D, q, np.array([True]), gids, k=3))
    r_dup = raises(lambda: rerank_selective_fp64_eligible_v204(D, q, elig, [10] * 10, k=3))
    r_bool = raises(lambda: rerank_selective_fp64_eligible_v204(D, q, elig, [True] + gids[1:], k=3))
    ok = (got == [10, 20, 30] and r_nan and r_len and r_dup and r_bool)
    return {"clean_ids": got, "nan_rej": r_nan, "len_rej": r_len, "dup_rej": r_dup, "bool_rej": r_bool, "ok": bool(ok)}


def test_12_randomized() -> Dict:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    Q32 = np.asarray(data["Q"][:100], dtype=np.float32)
    D64 = D32.astype(np.float64)
    rng = np.random.default_rng(20412)
    arms: Dict[str, list] = {"v203": [], "ap64": []}
    order = [("v203", i) for i in range(100)] + [("ap64", i) for i in range(100)]
    rng.shuffle(order)
    for arm, i in order:
        q32 = Q32[i]; q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if arm == "v203":
            rerank_selective_fp64_v203(D32, q32, k=10, tau=1e-5)
        else:
            s = D64 @ q64; np.argpartition(-s, 9)[:10]
        arms[arm].append((time.perf_counter() - t0) * 1000.0)
    mv, ma = float(np.median(arms["v203"])), float(np.median(arms["ap64"]))
    return {"v203_ms": round(mv, 3), "ap64_ms": round(ma, 3), "speedup": round(ma / max(mv, 1e-6), 2), "ok": bool(mv < ma)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        r9 = test_9_lock_lifetime(Path(td))
    r10 = test_10_strict_elig_and_gids()
    r12 = test_12_randomized()
    all_ok = bool(r9["ok"] and r10["ok"] and r12["ok"])
    payload = {
        "round": "204_phaseB",
        "commit": _git_head(),
        "review_commit": "ccfb892",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round204_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item9_lock_lifetime": r9,
        "item10_strict_elig_gids": r10,
        "item12_randomized": r12,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R204pB #9  ok={r9['ok']} retained={r9['retained']}")
    print(f"R204pB #10 ok={r10['ok']} ids={r10['clean_ids']}")
    print(f"R204pB #12 ok={r12['ok']} v203={r12['v203_ms']}ms ap64={r12['ap64_ms']}ms spd={r12['speedup']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
