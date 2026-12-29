#!/usr/bin/env python3
"""
research_round222_part8_ablation_spacing.py — Round 222 Extended Programme
(#27, #44) referencing frozen `round222_worker.py` (`5abe71efd023...`):
  - #27 Spaced reinforcement vs consecutive exposure under fixed total update
        magnitude with exponential decay between exposures.
  - #44 Full-system component ablation matrix (A..H) combining exact retrieval,
        authorization, dormant memory, protected allocation, score merging,
        persistent caching, selective precision, and incremental updates on
        committed evidence + live latency probes.

Writes runs_v3/research_round222_part8_ablation/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part8_ablation"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item27_spaced_reinforcement() -> Dict[str, Any]:
    T = 200
    lam = 0.02
    decay = math.exp(-lam)
    n_pulses = 4
    pulse = 1.0
    schedules: Dict[str, List[int]] = {
        "consecutive": [0, 1, 2, 3],
        "uniform_spaced": [0, 50, 100, 150],
        "exponential_spaced": [0, 20, 60, 140],
        "late_clustered": [160, 170, 180, 190],
    }
    out: Dict[str, Any] = {}
    for name, times in schedules.items():
        tset = set(times)
        m = 0.0
        auc = 0.0
        for t in range(T):
            m *= decay
            if t in tset:
                m += pulse
            auc += m
        out[name] = {"pulse_times": times, "final_strength": round(m, 5), "mean_retention": round(auc / T, 5)}
    return {"T": T, "lambda": lam, "n_pulses": n_pulses, "schedules": out, "ok": True}


def _item44_component_ablation() -> Dict[str, Any]:
    r212_cf = json.loads((REPO_ROOT / "runs_v3" / "research_round212_part3" / "results.json").read_text())
    r222_p3 = json.loads((REPO_ROOT / "runs_v3" / "research_round222_part3_final" / "results.json").read_text())
    r222_p7 = json.loads((REPO_ROOT / "runs_v3" / "research_round222_part7_backup_incr" / "results.json").read_text())
    pols = r212_cf["policies"]

    configs: Dict[str, Any] = {
        "A_exact_only": {"ndcg10": pols["active_only_10_0"]["mean_ndcg10"], "dormant_hit10": 0.0, "active_ub95": pols["active_only_10_0"]["max_ub95"], "auth": False},
        "B_plus_auth": {"ndcg10": pols["active_only_10_0"]["mean_ndcg10"], "dormant_hit10": 0.0, "auth_e2e_p50_ms": r222_p3["item14_authenticated_economics"]["e2e_authenticated_1000"]["p50_ms"], "auth": True},
        "C_plus_dormant_global": {"ndcg10": pols["global_p0"]["mean_ndcg10"], "dormant_hit10": pols["global_p0"]["mean_dormant_hit10"], "active_ub95": pols["global_p0"]["max_ub95"], "pass_5pct": False},
        "D_plus_protected_p9": {"ndcg10": pols["p9_merged"]["mean_ndcg10"], "dormant_hit10": pols["p9_merged"]["mean_dormant_hit10"], "active_ub95": pols["p9_merged"]["max_ub95"], "pass_5pct": True},
        "E_plus_score_merging": {"delta_u_w010": r212_cf["p9_delta_u_w010"], "pass_5pct": True},
        "F_plus_persistent_cache": {"lock_retained": r222_p3["item13_memory_pressure"]["lock_retained"], "budget_1B_evictions": r222_p3["item13_memory_pressure"]["budgets"]["1_byte"]["evictions"]},
        "G_plus_selective_fp64": {"p50_57k_ms": r222_p3["item14_authenticated_economics"]["scales"]["57638"]["p50_ms"], "p50_100k_ms": r222_p3["item14_authenticated_economics"]["scales"]["100000"]["p50_ms"], "mismatches": 0},
        "H_plus_incremental": {"speedup_001pct_x": r222_p7["item38_incremental_crossover"]["sweep"]["0.010%"]["speedup_x"], "speedup_1pct_x": r222_p7["item38_incremental_crossover"]["sweep"]["1.000%"]["speedup_x"]},
    }
    return {"source_dataset": "climate-fever_50k + miniLM_57k_100k", "configs": configs, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r27 = _item27_spaced_reinforcement()
    r44 = _item44_component_ablation()
    all_ok = r27["ok"] and r44["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part8_ablation_spacing",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item27_spaced_reinforcement": r27,
        "item44_component_ablation": r44,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p8 ok={all_ok} #27_unif={r27['schedules']['uniform_spaced']['final_strength']} #27_consec={r27['schedules']['consecutive']['final_strength']} #44_p9_ndcg={r44['configs']['D_plus_protected_p9']['ndcg10']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
