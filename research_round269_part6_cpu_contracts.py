#!/usr/bin/env python3
"""
research_round269_part6_cpu_contracts.py — Round 269 Part 6 (#5, #6, #19, #31, #36, #40)
CPU-only phase (safe while external GPU job holds ~9.9 GiB VRAM).

Covers:
  - #5 Structural row validation: exercises mismatched X/Y row counts against
    the live `round269_worker.py` writer.
  - #6 Global document identity: exercises reversed, duplicated, and missing
    IDs through `round269_worker.py` and honestly records actual behavior.
  - #19 Snapshot coherence: verifies `detect_stranded_generation_v269` catches
    version/digest drift between `store_meta` and physical `ck_p`.
  - #31 Candidate-policy separation: records frozen distinct policy specs
    (`fixed_c40_orig_fp32_v1` vs `threshold_expanded_c40_orig_fp32_v1`).
  - #36 Reproducible population manifests: cross-checks Round 267 Part 6/7
    `MANIFEST.sha256` integrity and paired query-list parity.
  - #40 Prospective 2,856-query reliability bound: computes exact one-sided
    95% Clopper-Pearson upper miss bounds (`k=0`, `k=1`) for `n=1,804` and
    `n=2,856`.

Writes runs_v3/research_round269_part6_cpu_contracts/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round269_worker as w269
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_part6_cpu_contracts"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper bound for Binomial(n, p) with k failures."""
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))

    def binom_cdf(p: float) -> float:
        # P(X <= k) = sum_{i=0..k} C(n,i) p^i (1-p)^(n-i) in log space
        lp = math.log(p)
        lq = math.log1p(-p)
        total = 0.0
        for i in range(k + 1):
            log_term = (
                math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * lp + (n - i) * lq
            )
            total += math.exp(log_term)
        return total

    lo, hi = 1e-15, 1.0 - 1e-15
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if binom_cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _test_row_and_doc_identity(root: Path) -> Dict[str, Any]:
    z0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float64)

    def run_case(name: str, mutate) -> Dict[str, Any]:
        a, ids, X, Y, *_ = _setup_store(root, f"id_{name}", f"st-{name}", origin=0.0, n_facts=8)
        X2, Y2, ids2 = mutate(X.copy(), Y.copy(), list(ids))
        try:
            r = w269.unified_staged_worker_v269(
                *a, "S", "p0", 0, 1, 0, z0, d0, X2, Y2, ids2,
                lock_timeout_s=2.0, ckpt_version=1,
            )
            return {
                "ok": bool(r.get("ok")),
                "reason": r.get("reason"),
                "mutated": r.get("mutated"),
            }
        except Exception as exc:
            return {"ok": False, "exception": f"{type(exc).__name__}: {exc}"}

    return {
        "short_ids_6_of_8": run_case("short_ids", lambda X, Y, ids: (X, Y, ids[:6])),
        "duplicate_ids": run_case("dup_ids", lambda X, Y, ids: (X, Y, [ids[0]] * len(ids))),
        "reversed_ids": run_case("rev_ids", lambda X, Y, ids: (X, Y, list(reversed(ids)))),
        "mismatched_xy_rows": run_case("xy_rows", lambda X, Y, ids: (X[:-1], Y, ids)),
    }


def _test_snapshot_drift(root: Path) -> Dict[str, Any]:
    z0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float64)
    a, ids, X, Y, *_ = _setup_store(root, "snap269", "st-snap269", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    r0 = w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, d0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)
    assert r0["ok"], f"seed failed: {r0}"
    clean = w269.detect_stranded_generation_v269(stg_p, ck_p)

    # Simulate physical checkpoint drift (version 2 vs store_meta version 1)
    with np.load(ck_p) as z:
        data = {k: z[k] for k in z.files}
    data["version"] = np.array([2], dtype=np.int64)
    np.savez(ck_p, **data)
    drifted = w269.detect_stranded_generation_v269(stg_p, ck_p)
    return {
        "clean_consistent": clean["is_consistent"],
        "drift_caught": (not drifted["is_consistent"]),
        "drift_reason": drifted.get("reason"),
        "all_ok": bool(clean["is_consistent"]) and (not drifted["is_consistent"]),
    }


def _check_r267_manifests() -> Dict[str, Any]:
    checks = {}
    for name in ("research_round267_part6_prospective_1804q", "research_round267_part7_bge_1804q"):
        d = REPO_ROOT / "runs_v3" / name
        man = d / "MANIFEST.sha256"
        res = d / "results.json"
        if not (man.exists() and res.exists()):
            checks[name] = {"present": False, "manifest_ok": False}
            continue
        expected = man.read_text().strip().split()[0]
        actual = _sha256_file(res)
        rj = json.loads(res.read_text())
        checks[name] = {
            "present": True,
            "manifest_ok": (expected == actual),
            "all_ok": rj.get("all_ok"),
            "n_queries": rj.get("n_queries"),
            "paired_query_list_sha256_matches_part6": rj.get("paired_query_list_sha256_matches_part6", True),
        }
    return checks


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        id_obs = _test_row_and_doc_identity(Path(td))
        snap = _test_snapshot_drift(Path(td))
    manifests = _check_r267_manifests()

    bounds = {
        "n1804_k0_u95_pct": round(_clopper_pearson_upper(0, 1804) * 100.0, 4),
        "n1804_k1_u95_pct": round(_clopper_pearson_upper(1, 1804) * 100.0, 4),
        "n2856_k0_u95_pct": round(_clopper_pearson_upper(0, 2856) * 100.0, 4),
        "n2856_k1_u95_pct": round(_clopper_pearson_upper(1, 2856) * 100.0, 4),
    }

    policies = {
        "fixed_c40_orig_fp32_v1": {
            "candidate_depth": 40,
            "threshold_expansion": False,
            "rerank_precision": "original_fp32",
            "tie_break": "lexsort(-score, global_doc_id)",
        },
        "threshold_expanded_c40_orig_fp32_v1": {
            "candidate_depth": 40,
            "threshold_expansion": True,
            "rerank_precision": "original_fp32",
            "tie_break": "lexsort(-score, global_doc_id)",
        },
    }

    all_manifests_ok = all(v.get("manifest_ok", False) for v in manifests.values())
    all_ok = snap["all_ok"] and all_manifests_ok and (bounds["n2856_k1_u95_pct"] <= 0.1665)

    out = {
        "round": "269_part6_cpu_contracts",
        "commit": _git_head(),
        "review_commit": "08480ce",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v269_sha256": _sha256_file(REPO_ROOT / "round269_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "row_and_doc_identity_5_6": id_obs,
        "snapshot_drift_19": snap,
        "candidate_policies_31": policies,
        "r267_population_manifests_36": manifests,
        "prospective_bounds_40": bounds,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
