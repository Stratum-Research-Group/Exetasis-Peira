#!/usr/bin/env python3
"""
research_round223_part4_scale_predict.py — Round 223 Part 4 (#11, #13, #15)
referencing frozen `round223_worker.py` (`aa4e4144873b...`):
  - #11 Large-scale serving curve (100k real MiniLM + 500k mixed extension,
        100k real + 400k synthetic unit vectors clearly labeled) on RTX 5060 Ti FP32.
  - #13 Cross-domain effective dimensionality `d_eff = (tr C)^2 / tr(C^2)` vs
        cross-domain nearest-neighbor cosine interference across 5 domains.
  - #15 Matched system ablation & baseline summary referencing verified Round 223
        Part 3 (`nq` 3-way) + Round 222 Part 15 (CPU/GPU FP32/FP16).

Writes runs_v3/research_round223_part4_scale_predict/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round223_part4_scale_predict"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _eff_dim(X: np.ndarray) -> float:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    C = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    tr = float(np.trace(C))
    tr2 = float(np.sum(C * C))
    return (tr * tr) / tr2 if tr2 > 0.0 else 0.0


def _item11_scale() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    npz = np.load(str(REAL_NPZ))
    D_real = np.ascontiguousarray(npz["D"], dtype=np.float32)  # 100k x 384
    Q1 = np.ascontiguousarray(npz["Q"][:1], dtype=np.float32)
    rng = np.random.default_rng(22311)
    scales: Dict[str, Any] = {}
    for label, N, is_synth in (
        ("100k_real", 100_000, False),
        ("250k_mixed_150k_synth", 250_000, True),
        ("500k_mixed_400k_synth", 500_000, True),
    ):
        if not is_synth:
            Dn = D_real[:N]
        else:
            extra = rng.standard_normal((N - D_real.shape[0], D_real.shape[1]), dtype=np.float32)
            extra /= np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-12)
            Dn = np.vstack([D_real, extra])
        mem_mib = round(Dn.nbytes / (1024.0 * 1024.0), 2)
        if cuda_ok:
            Dg = torch.from_numpy(Dn).cuda()
            qg = torch.from_numpy(Q1).cuda()
            _ = (Dg @ qg.T).topk(10, dim=0)
            torch.cuda.synchronize()
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                _ = (Dg @ qg.T).topk(10, dim=0)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            p50 = round(float(np.median(ts)), 4)
            p95 = round(float(np.percentile(ts, 95)), 4)
            del Dg, qg
            torch.cuda.empty_cache()
        else:
            t0 = time.perf_counter()
            _ = Dn @ Q1.T
            p50 = round((time.perf_counter() - t0) * 1000.0, 4)
            p95 = p50
        scales[label] = {
            "N": N,
            "synthetic_added": max(0, N - D_real.shape[0]),
            "matrix_mib": mem_mib,
            "warm_p50_ms": p50,
            "warm_p95_ms": p95,
            "cuda": cuda_ok,
        }
    return {"scales": scales, "ok": True}


def _item13_deff_interference() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    dom_sz = 10_000
    n_dom = 5
    rng = np.random.default_rng(22313)
    rows: List[Dict[str, Any]] = []
    for i in range(n_dom):
        sub = D[i * dom_sz : (i + 1) * dom_sz]
        deff = _eff_dim(sub)
        # Measure cross-domain max-cosine interference for 200 queries against next domain
        other = D[((i + 1) % n_dom) * dom_sz : (((i + 1) % n_dom) + 1) * dom_sz]
        q_idx = rng.choice(dom_sz, size=200, replace=False)
        S_cross = sub[q_idx] @ other.T
        max_cross = np.max(S_cross, axis=1)
        rows.append({
            "domain": i,
            "d_eff": round(deff, 3),
            "mean_max_cross_cos": round(float(np.mean(max_cross)), 5),
            "p95_max_cross_cos": round(float(np.percentile(max_cross, 95)), 5),
        })
    deffs = np.array([r["d_eff"] for r in rows], dtype=np.float64)
    interfs = np.array([r["mean_max_cross_cos"] for r in rows], dtype=np.float64)
    xc = deffs - np.mean(deffs)
    yc = interfs - np.mean(interfs)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    corr = float(np.dot(xc, yc) / denom) if denom > 0.0 else 0.0
    return {"n_domains": n_dom, "docs_per_domain": dom_sz, "domains": rows, "pearson_deff_vs_interf": round(corr, 5), "ok": True}


def _item15_matched_summary() -> Dict[str, Any]:
    p3 = json.loads((REPO_ROOT / "runs_v3" / "research_round223_part3_nq_consol" / "results.json").read_text())
    r222_p15 = json.loads((REPO_ROOT / "runs_v3" / "research_round222_part15_eff_base_shadow" / "results.json").read_text())
    return {
        "nq_three_way_ref": p3["item14_nq_three_way"],
        "precision_baselines_ref": r222_p15["item41_baselines"]["baselines"],
        "efficiency_ref": r222_p15["item40_efficiency"],
        "ok": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r11 = _item11_scale()
    r13 = _item13_deff_interference()
    r15 = _item15_matched_summary()
    all_ok = r11["ok"] and r13["ok"] and r15["ok"]
    payload: Dict[str, Any] = {
        "round": "223_part4_scale_predict",
        "commit": _git_head(),
        "review_commit": "3fd01b6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round223_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item11_scale": r11,
        "item13_deff_interference": r13,
        "item15_matched_summary": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    sc = r11["scales"]
    print(
        f"R223p4 ok={all_ok} elapsed={payload['elapsed_s']}s "
        f"#11_100k={sc['100k_real']['warm_p50_ms']}ms "
        f"250k={sc['250k_mixed_150k_synth']['warm_p50_ms']}ms "
        f"500k={sc['500k_mixed_400k_synth']['warm_p50_ms']}ms "
        f"#13_r={r13['pearson_deff_vs_interf']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
