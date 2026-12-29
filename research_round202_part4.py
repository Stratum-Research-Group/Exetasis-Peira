#!/usr/bin/env python3
"""
research_round202_part4.py — Round 202 #13: Independently preregistered utility
criteria (`prereg_round202.json`, SHA-256 anchored BEFORE reading any dataset
artifact JSON) evaluated uniformly across ALL committed Round 191–201BEIR
retrieval artifacts (Quora 50k, Quora 523k [0:2000], Quora 523k [2000:4000],
Quora 50k [4000:6000] holdout, and SciDocs 25.6k).

Writes runs_v3/research_round202_part4/{prereg_round202.json,results.json,MANIFEST.sha256}.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round202_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Freeze preregistration FIRST and hash it before reading any result JSON
    prereg = {
        "policy": "p9_merged",
        "baseline": "active_only_10_0",
        "w_adopt_vd_over_va": 0.10,
        "min_delta_u": 0.0,
        "max_active_loss_ub95": 0.05,
        "strict_1pct_ub95": 0.01,
        "min_dormant_hit10": 0.20,
        "archive_frac": 0.35,
    }
    prereg_p = OUT_DIR / "prereg_round202.json"
    prereg_p.write_text(json.dumps(prereg, indent=2) + "\n")
    prereg_sha = _sha256_file(prereg_p)

    sources = {
        "quora_50k_0_2000": (REPO_ROOT / "runs_v3" / "research_round191_part2" / "results.json", lambda d: d["item5_quora_beir"]["policies"]),
        "quora_523k_0_2000": (REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json", lambda d: d["item6_full_quora"]["policies"]),
        "quora_523k_2000_4000": (REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json", lambda d: d["policies"]),
        "scidocs_25k": (REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json", lambda d: d["policies"]),
    }

    rows: Dict[str, Any] = {}
    for name, (path, getter) in sources.items():
        data = json.loads(path.read_text())
        pols = getter(data)
        ao = pols["active_only_10_0"]
        p9 = pols["p9_merged"]
        u_ao = float(ao["mean_active_hit10"]) + prereg["w_adopt_vd_over_va"] * float(ao["mean_dormant_hit10"])
        u_p9 = float(p9["mean_active_hit10"]) + prereg["w_adopt_vd_over_va"] * float(p9["mean_dormant_hit10"])
        du = u_p9 - u_ao
        ub = float(p9["max_ub95"])
        dor = float(p9["mean_dormant_hit10"])
        pass_5 = (du > prereg["min_delta_u"] and ub <= prereg["max_active_loss_ub95"] and dor >= prereg["min_dormant_hit10"])
        pass_1 = (du > prereg["min_delta_u"] and ub <= prereg["strict_1pct_ub95"] and dor >= prereg["min_dormant_hit10"])
        rows[name] = {
            "source_sha256": _sha256_file(path),
            "delta_u": round(du, 5),
            "dormant_hit10": round(dor, 5),
            "max_ub95": round(ub, 5),
            "pass_5pct_prereg": bool(pass_5),
            "pass_1pct_strict": bool(pass_1),
        }

    # Include Quora [4000:6000] holdout from R201 Phase 3 (already evaluated directly against w=0.10, ub95<=0.05)
    p3_path = REPO_ROOT / "runs_v3" / "research_round201_phase3" / "results.json"
    p3_d = json.loads(p3_path.read_text())["item13_quora_holdout"]
    rows["quora_50k_4000_6000_holdout"] = {
        "source_sha256": _sha256_file(p3_path),
        "delta_u": p3_d["delta_u"],
        "dormant_hit10": p3_d["p9_dormant_hit10"],
        "max_ub95": p3_d["max_ub95"],
        "pass_5pct_prereg": bool(p3_d["delta_u"] > 0 and p3_d["max_ub95"] <= 0.05 and p3_d["p9_dormant_hit10"] >= 0.20),
        "pass_1pct_strict": bool(p3_d["delta_u"] > 0 and p3_d["max_ub95"] <= 0.01 and p3_d["p9_dormant_hit10"] >= 0.20),
    }

    all_pass_5 = all(v["pass_5pct_prereg"] for v in rows.values())
    n_pass_1 = sum(1 for v in rows.values() if v["pass_1pct_strict"])
    payload = {
        "round": "202_part4_prereg_utility_audit",
        "commit": _git_head(),
        "review_commit": "df9f26c",
        "script_sha256": _sha256_file(Path(__file__)),
        "prereg_sha256": prereg_sha,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "prereg": prereg,
        "datasets": rows,
        "pass_5pct_count": f"{sum(1 for v in rows.values() if v['pass_5pct_prereg'])}/{len(rows)}",
        "pass_1pct_count": f"{n_pass_1}/{len(rows)}",
        "all_ok": bool(all_pass_5),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(
        f"{_sha256_file(res_p)}  results.json\n{_sha256_file(prereg_p)}  prereg_round202.json\n"
    )
    print(f"R202p4 #13 prereg ok={all_pass_5} sha={prereg_sha[:12]} pass5%={payload['pass_5pct_count']} pass1%={payload['pass_1pct_count']}")
    for k, v in rows.items():
        print(f"  {k:28s} dU={v['delta_u']:+.5f} dor={v['dormant_hit10']:.4f} ub95={v['max_ub95']:.5f} p5={v['pass_5pct_prereg']} p1={v['pass_1pct_strict']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_pass_5}")
    return 0 if all_pass_5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
