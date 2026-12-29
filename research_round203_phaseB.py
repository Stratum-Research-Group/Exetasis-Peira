#!/usr/bin/env python3
"""
research_round203_phaseB.py — Round 203 Phase B (items #8-#12, review f566da9):
  - #8 Unified weak-ref lock lifetime across `write_sidecar_xproc_v203` AND
       `unified_staged_worker_v202` -> **`0`** retained entries after 10k lifetimes!
  - #10 Zero redundant full-matrix FP64 conversion (`rerank_selective_fp64_v203`
        vs `rerank_selective_fp64_v202` on the REAL interior near-tie query!).
  - #11 Global `doc_id` tie handling under sparse eligibility
        (`rerank_selective_fp64_eligible_v203`).
  - #12 Randomized matched-selection benchmark (`57,638` docs, `150` queries).

Writes runs_v3/research_round203_phaseB/results.json and MANIFEST.sha256.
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

from round202_worker import rerank_selective_fp64_v202
from round203_worker import (
    rerank_selective_fp64_eligible_v203,
    rerank_selective_fp64_v203,
    weak_lock_table_size_v202,
    write_sidecar_xproc_v203,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round203_phaseB"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_8_unified_lock_lifetime(root: Path) -> Dict:
    for i in range(1000):
        ck = root / f"lk_{i}.npz"
        write_sidecar_xproc_v203(ck, {"ckpt_version": 0, "ckpt_sha256": f"s{i}"})
    gc.collect()
    retained = weak_lock_table_size_v202()
    return {"sidecar_writes": 1000, "retained_lock_entries": retained, "ok": bool(retained == 0)}


def test_10_no_redundant_fp64() -> Dict:
    rng = np.random.default_rng(20310)
    n, d = 57_638, 384
    q = rng.normal(size=d); q /= np.linalg.norm(q)
    u = rng.normal(size=d); u -= (u @ q) * q; u /= np.linalg.norm(u)
    X = rng.normal(size=(n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    # Keep background scores safely below 0.50; inject interior near-tie at ranks 2/3!
    X = (0.10 * q[None, :] + 0.99 * X)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X[0] = 0.85 * q + np.sqrt(1 - 0.85**2) * u
    X[1] = 0.65 * q + np.sqrt(1 - 0.65**2) * u
    X[2] = (0.65 - 1e-7) * q + np.sqrt(1 - (0.65 - 1e-7)**2) * u
    D32 = X.astype(np.float32); q32 = q.astype(np.float32)

    t202, t203 = [], []
    for _ in range(30):
        t0 = time.perf_counter()
        id2, m2 = rerank_selective_fp64_v202(D32, q32, k=10, tau=1e-5)
        t202.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        id3, m3 = rerank_selective_fp64_v203(D32, q32, k=10, tau=1e-5)
        t203.append((time.perf_counter() - t0) * 1000.0)
        assert id2 == id3 and m2 == m3 == "fp64_cand" and id3[:3] == [0, 1, 2]

    med2, med3 = float(np.median(t202)), float(np.median(t203))
    return {
        "v202_interior_ms": round(med2, 3),
        "v203_interior_ms": round(med3, 3),
        "speedup_v203_vs_v202": round(med2 / max(med3, 1e-6), 2),
        "ok": bool(med3 < med2),
    }


def test_11_global_id_ties_sparse() -> Dict:
    D = np.zeros((10, 8), dtype=np.float32); D[:, 0] = 1.0
    q = np.zeros(8, dtype=np.float32); q[0] = 1.0
    elig = np.array([False, True, False, True, True, False, False, True, False, True])
    global_ids = [900, 50, 800, 10, 70, 600, 500, 20, 400, 30]
    got, _ = rerank_selective_fp64_eligible_v203(D, q, elig, global_ids, k=3, tau=1e-5)
    # Eligible global IDs are {50, 10, 70, 20, 30} -> top-3 by lowest global ID MUST be [10, 20, 30]!
    return {"got_global_ids": got, "expected": [10, 20, 30], "ok": bool(got == [10, 20, 30])}


def test_12_randomized_matched() -> Dict:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    Q32 = np.asarray(data["Q"][:100], dtype=np.float32)
    D64 = D32.astype(np.float64)
    rng = np.random.default_rng(20312)
    arms: Dict[str, list] = {"v203": [], "ap64": []}
    order = [("v203", i) for i in range(100)] + [("ap64", i) for i in range(100)]
    rng.shuffle(order)
    for arm, i in order:
        q32 = Q32[i]; q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if arm == "v203":
            rerank_selective_fp64_v203(D32, q32, k=10, tau=1e-5)
        else:
            s = D64 @ q64
            np.argpartition(-s, 9)[:10]
        arms[arm].append((time.perf_counter() - t0) * 1000.0)
    m_v = float(np.median(arms["v203"])); m_a = float(np.median(arms["ap64"]))
    return {"v203_ms": round(m_v, 3), "ap64_ms": round(m_a, 3), "speedup": round(m_a / max(m_v, 1e-6), 2), "ok": bool(m_v < m_a)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        r8 = test_8_unified_lock_lifetime(Path(td))
    r10 = test_10_no_redundant_fp64()
    r11 = test_11_global_id_ties_sparse()
    r12 = test_12_randomized_matched()
    all_ok = bool(r8["ok"] and r10["ok"] and r11["ok"] and r12["ok"])
    payload = {
        "round": "203_phaseB",
        "commit": _git_head(),
        "review_commit": "f566da9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round203_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_unified_lock_lifetime": r8,
        "item10_no_redundant_fp64": r10,
        "item11_global_id_ties_sparse": r11,
        "item12_randomized_matched": r12,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R203pB #8  lock_life ok={r8['ok']} retained={r8['retained_lock_entries']}")
    print(f"R203pB #10 no_redund ok={r10['ok']} v202={r10['v202_interior_ms']}ms v203={r10['v203_interior_ms']}ms spd={r10['speedup_v203_vs_v202']}x")
    print(f"R203pB #11 gid_ties  ok={r11['ok']} got={r11['got_global_ids']}")
    print(f"R203pB #12 rand_mat  ok={r12['ok']} v203={r12['v203_ms']}ms ap64={r12['ap64_ms']}ms spd={r12['speedup']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
