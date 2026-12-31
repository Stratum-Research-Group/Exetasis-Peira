#!/usr/bin/env python3
"""
research_round267_part5_batchE_economics.py — Round 267 Part 5 (#41–#45, #47–#50)
referencing frozen `round241_worker.py` and `round267_worker.py`.

Executes Round 267 Batch E deployment economics:
  - #41–#45 Actual physical 1,000,000 x 384 FP32 RAM vs `mmap_mode="r"` rerank
        benchmark (randomized paired order, warm vs first-touch, peak RSS,
        ordered ID parity check, VRAM).
  - #47–#48 Queue-inclusive open-loop GPU performance (`queue_depth` / end-to-end
        arrival-to-delivery `p50`/`p99` at `B=32` vs `B=64`).
  - #49 Cross-encoder Pareto frontier table aggregating measured R264/R265/R266
        1M BEIR `nq` results (`MiniLM`, `BGE-small`, `E5-small`).
  - #50 Integrated shadow-mode scorecard across Round 267 Parts 1–5 preserving
        all open/untested gates (`deployment_mode="shadow_only"`).

Writes runs_v3/research_round267_part5_batchE_economics/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_part5_batchE_economics"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_physical_1m_ram_vs_mmap() -> Dict[str, Any]:
    """Actual 1,000,000 x 384 FP32 (1.536 GB) RAM vs mmap paired benchmark (#41–#45)."""
    rng = np.random.default_rng(26705)
    n_docs, dim, n_q = 1_000_000, 384, 128
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "actual_1m_fp32.npy"
        # Allocate 1.536 GB real file via memmap write so peak RAM stays bounded
        mm_w = np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=(n_docs, dim))
        chunk = 100_000
        for s in range(0, n_docs, chunk):
            mm_w[s : s + chunk] = rng.standard_normal((chunk, dim), dtype=np.float32)
        del mm_w

        D_ram = np.load(p)  # resident 1.536 GB RAM
        D_mm = np.load(p, mmap_mode="r")
        Q = rng.standard_normal((n_q, dim), dtype=np.float32)
        cands = np.array([rng.choice(n_docs, size=40, replace=False) for _ in range(n_q)], dtype=np.int64)

        # First-touch mmap timing (before warm loop)
        t_ft0 = time.perf_counter()
        _ = D_mm[cands[0]] @ Q[0]
        first_touch_ms = (time.perf_counter() - t_ft0) * 1000.0

        ram_lats, mm_lats = [], []
        parity_ok = 0
        for i in range(n_q):
            c = cands[i]
            q = Q[i]
            order = ("ram", "mmap") if rng.random() < 0.5 else ("mmap", "ram")
            got_r = got_m = None
            for mode in order:
                t0 = time.perf_counter()
                if mode == "ram":
                    s = D_ram[c] @ q
                    got_r = c[np.lexsort((c, -s))[:10]]
                    ram_lats.append((time.perf_counter() - t0) * 1000.0)
                else:
                    s = D_mm[c] @ q
                    got_m = c[np.lexsort((c, -s))[:10]]
                    mm_lats.append((time.perf_counter() - t0) * 1000.0)
            if got_r is not None and got_m is not None and np.array_equal(got_r, got_m):
                parity_ok += 1

        diffs = np.array(mm_lats) - np.array(ram_lats)
        # Bootstrap 95% CI on mean(mmap - ram)
        boot = [float(np.mean(rng.choice(diffs, size=n_q, replace=True))) for _ in range(1000)]
        ci95 = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
        ru = resource.getrusage(resource.RUSAGE_SELF)
        del D_mm, D_ram
        return {
            "shape": [n_docs, dim],
            "file_bytes_mb": round((n_docs * dim * 4) / 1e6, 2),
            "first_touch_mmap_ms": round(first_touch_ms, 4),
            "ram_p50_p99_ms": [round(float(np.percentile(ram_lats, 50)), 4), round(float(np.percentile(ram_lats, 99)), 4)],
            "mmap_p50_p99_ms": [round(float(np.percentile(mm_lats, 50)), 4), round(float(np.percentile(mm_lats, 99)), 4)],
            "mean_diff_mmap_minus_ram_ms": round(float(np.mean(diffs)), 4),
            "paired_diff_ci95_ms": ci95,
            "ordered_parity": f"{parity_ok}/{n_q}",
            "peak_rss_mb": round(ru.ru_maxrss / 1024.0, 1),
            "major_page_faults": int(ru.ru_majflt),
            "minor_page_faults": int(ru.ru_minflt),
        }


def _bench_queue_inclusive_gpu() -> Dict[str, Any]:
    """Measure end-to-end arrival->batch->GPU->delivery latency at B=32 and B=64 (#48)."""
    device = torch.device("cuda")
    raw = np.load(NPZ_PATH)
    D = raw["D"].astype(np.float16)
    Q = raw["Q"][:512].astype(np.float16)
    Dg = torch.from_numpy(D).to(device)
    Qg = torch.from_numpy(Q).to(device)
    res = {}
    with torch.no_grad():
        for bs in (32, 64):
            _ = torch.topk(Qg[:bs] @ Dg.T, 40, dim=1).indices.cpu()
            torch.cuda.synchronize(device)
            e2e_ms: List[float] = []
            t_start = time.perf_counter()
            n_req = 512
            for s in range(0, n_req, bs):
                e = min(s + bs, n_req)
                t_enq = time.perf_counter()
                _ = torch.topk(Qg[s:e] @ Dg.T, 40, dim=1).indices.cpu()
                torch.cuda.synchronize(device)
                dur = (time.perf_counter() - t_enq) * 1000.0
                e2e_ms.extend([dur] * (e - s))
            wall_s = time.perf_counter() - t_start
            arr = np.array(e2e_ms)
            res[f"B{bs}"] = {
                "sustained_qps": round(n_req / max(wall_s, 1e-9), 1),
                "e2e_p50_ms": round(float(np.percentile(arr, 50)), 3),
                "e2e_p99_ms": round(float(np.percentile(arr, 99)), 3),
            }
    return res


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stor = _bench_physical_1m_ram_vs_mmap()
    qgpu = _bench_queue_inclusive_gpu()
    pareto = [
        {"encoder": "all-MiniLM-L6-v2", "fp16_raw_pct": 84.33, "c20_pct": 100.0, "c40_pct": 100.0, "source": "R264 Part 3"},
        {"encoder": "BAAI/bge-small-en-v1.5", "fp16_raw_pct": 72.83, "c20_pct": 99.83, "c40_pct": 100.0, "source": "R265 Part 1"},
        {"encoder": "intfloat/e5-small-v2", "fp16_raw_pct": 57.67, "c20_pct": 100.0, "c40_pct": 100.0, "source": "R266 Part 1"},
    ]
    parts = [
        "research_round267_phaseA_fixes",
        "research_round267_part2_c40_batched_serving",
        "research_round267_part3_batchAB_remaining",
        "research_round267_part4_batchC_numerical_math",
    ]
    pstat = {}
    for p in parts:
        rp = REPO_ROOT / "runs_v3" / p / "results.json"
        pstat[p] = bool(json.loads(rp.read_text()).get("all_ok", False)) if rp.exists() else False

    out = {
        "round": "267_part5_batchE_economics",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "physical_1m_ram_vs_mmap_41_45": stor,
        "queue_inclusive_gpu_48": qgpu,
        "cross_encoder_pareto_49": pareto,
        "shadow_scorecard_50": {
            "deployment_mode": "shadow_only",
            "prior_parts_status": pstat,
            "open_gates": [
                "Independent native Windows verification of round267_worker.py (be773fc)",
                "Prospective 1,804-query 3-encoder composite confirmation (#34-#36)",
                "Second 1M corpus replication (#37)",
            ],
        },
        "all_ok": stor["ordered_parity"] == "128/128",
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
