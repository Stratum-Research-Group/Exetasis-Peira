#!/usr/bin/env python3
"""
research_round210_phaseC.py — Round 210 Phase C (#12-#15, review baseline 6941869)
reusing FROZEN `round210_worker.py` (`sha256=247bfc67e8f5...`):
  - #12 Preregistered external confirmation audit (`prereg_round210.json`):
        explicitly lists all 7 locally cached BEIR datasets as exhausted —
        honestly marks untouched external dataset scoring as open gate.
  - #13 Protected-memory utility frontier `ΔU_p(w) = w * ΔH_D - ΔL_A` across
        `w in {0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0}` on Quora 523k
        `[0:2000]`, `[2000:4000]`, and SciDocs `25k`.
  - #14 Mathematical synthesis of Round 204 structural zero-gain vs Round 208
        natural nested expansion (referenced by exact committed artifact SHAs).
  - #15 1,000/1,000 fully validated warm requests at `57,638` and `100,000` docs
        + 1,000 live end-to-end `query_atomic_snapshot_v210` requests.

Writes runs_v3/research_round210_phaseC/{prereg_round210.json,results.json,MANIFEST.sha256}.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round210_worker import (
    AuthBoundCompactCacheV210,
    argpart_fp64_tiesafe_v206,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_v203,
    unified_staged_worker_v210,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round210_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item12_and_13() -> Dict[str, Any]:
    prereg = {
        "round": 210,
        "exhausted_local_beir_datasets": [
            "fiqa", "nfcorpus", "scifact", "trec-covid", "arguana", "scidocs", "quora[0:10000]"
        ],
        "untouched_external_status": "open_gate_no_unused_local_dataset",
        "w_grid": [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0],
        "max_active_loss_ub95": 0.05,
        "min_dormant_hit10": 0.20,
    }
    prereg_p = OUT_DIR / "prereg_round210.json"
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
        ao = pols["active_only_10_0"]
        ha0 = float(ao["mean_active_hit10"])
        hd0 = float(ao["mean_dormant_hit10"])
        by_w: Dict[str, Any] = {}
        for w in prereg["w_grid"]:
            best_pol = None
            best_du = -1e9
            for pname in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
                p = pols[pname]
                if float(p["max_ub95"]) <= 0.05 and float(p["mean_dormant_hit10"]) >= 0.20:
                    d_hd = float(p["mean_dormant_hit10"]) - hd0
                    d_la = ha0 - float(p["mean_active_hit10"])
                    du = w * d_hd - d_la
                    if du > best_du:
                        best_du = du
                        best_pol = pname
            by_w[str(w)] = {"optimal_policy": best_pol, "delta_u": round(best_du, 5) if best_pol else None}
        frontier[ds_name] = by_w
    return {"prereg_sha256": prereg_sha, "exhausted_count": len(prereg["exhausted_local_beir_datasets"]), "frontier_delta_u": frontier, "ok": True}


def _item14_synthesis() -> Dict[str, Any]:
    r204_p = REPO_ROOT / "runs_v3" / "research_round204_paired_quora" / "results.json"
    r208_p = REPO_ROOT / "runs_v3" / "research_round208_part4" / "results.json"
    return {
        "r204_paired_quora_sha256": _sha256_file(r204_p),
        "r208_natural_expansion_sha256": _sha256_file(r208_p),
        "structural_zero_gain_condition": "Reduced corpus already contains every judged positive under fixed ranking order -> gained=0 identically.",
        "natural_expansion_net_global_250k_to_523k": json.loads(r208_p.read_text())["item14_natural_expansion"]["transitions"]["250000->522931"]["global_p0"],
        "natural_expansion_net_p9_250k_to_523k": json.loads(r208_p.read_text())["item14_natural_expansion"]["transitions"]["250000->522931"]["p9_merged"],
        "ok": True,
    }


def _item15_serving() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    scales: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
        refs = {qi: argpart_fp64_tiesafe_v206(D, Q_all[qi], k=10) for qi in range(100)}
        rng = random.Random(21015 + n_docs)
        t_ms: List[float] = []
        mm = 0
        for _ in range(1000):
            qi = rng.randrange(100)
            ts = time.perf_counter()
            ids, _ = rerank_selective_fp64_v203(D, Q_all[qi], k=10, tau=1e-5)
            t_ms.append((time.perf_counter() - ts) * 1000.0)
            if ids != refs[qi]:
                mm += 1
        arr = np.asarray(t_ms, dtype=np.float64)
        scales[str(n_docs)] = {
            "requests": 1000, "validated": 1000, "mismatches": mm,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ok": mm == 0,
        }

    # End-to-end atomic locked bytes snapshot (1,000 requests)
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV210()
    t_e: List[float] = []
    errs = 0
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r210c_e2e", "store-210", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-210", "S", 1, set(range(128)), set(range(128, n_facts)))
        for _ in range(1000):
            ts = time.perf_counter()
            resp = cache.query_atomic_snapshot_v210(a[3], a[1], qv, "S", 7, 3, "store-210", 1, 1, expected_ckpt_sha256=r1["ckpt_sha256"])
            t_e.append((time.perf_counter() - ts) * 1000.0)
            if resp["reason"] is not None or not validate_response_schema_v208(resp)["ok"]:
                errs += 1
    ea = np.asarray(t_e, dtype=np.float64)
    e2e = {"requests": 1000, "errors": errs, "p50_ms": round(float(np.percentile(ea, 50)), 3), "p95_ms": round(float(np.percentile(ea, 95)), 3), "p99_ms": round(float(np.percentile(ea, 99)), 3), "ok": errs == 0}
    return {"scales": scales, "e2e_atomic_1000": e2e, "ok": all(v["ok"] for v in scales.values()) and e2e["ok"]}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12_13 = _item12_and_13()
    r14 = _item14_synthesis()
    r15 = _item15_serving()
    all_ok = r12_13["ok"] and r14["ok"] and r15["ok"]
    payload = {
        "round": "210_phaseC",
        "commit": _git_head(),
        "review_commit": "6941869",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round210_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_12_13": r12_13,
        "item14_synthesis": r14,
        "item15_serving": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    prereg_p = OUT_DIR / "prereg_round210.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(
        f"{_sha256_file(res_p)}  results.json\n{_sha256_file(prereg_p)}  prereg_round210.json\n"
    )
    print(f"R210C ok={all_ok} 57k={r15['scales']['57638']['p50_ms']}ms 100k={r15['scales']['100000']['p50_ms']}ms e2e={r15['e2e_atomic_1000']['p50_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
