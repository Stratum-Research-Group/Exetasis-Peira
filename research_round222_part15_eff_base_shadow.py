#!/usr/bin/env python3
"""
research_round222_part15_eff_base_shadow.py — Round 222 Extended Programme
(#40, #41, #45) referencing frozen `round222_worker.py` (`5abe71efd023...`):
  - #40 Compute & energy-efficiency measurement on real 100k x 384 MiniLM
        (RTX 5060 Ti whole-board nvidia-smi power.draw readout, QPS, ms/query,
        PyTorch allocated VRAM MiB, estimated J / 1,000 queries).
  - #41 Baseline comparison (NumPy FP32, PyTorch CUDA FP32, PyTorch CUDA FP16
        vs independent exact NumPy FP64 reference) on 200 real queries x 100k docs.
  - #45 Integrated shadow-mode dual-store simulation (2,000 ops) against frozen
        `round222_worker.py` with staged writes, retries, revocations,
        reinstatements, membership migrations, recovery checks, and full oracle
        validation on every served read.

Writes runs_v3/research_round222_part15_eff_base_shadow/results.json and MANIFEST.sha256.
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
import torch

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v222,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part15_eff_base_shadow"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _sample_gpu_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _exact_topk_np(scores: np.ndarray, k: int = 10):
    n_q = scores.shape[0]
    ids = np.empty((n_q, k), dtype=np.int64)
    vals = np.empty((n_q, k), dtype=np.float64)
    for i in range(n_q):
        row = scores[i]
        # Deterministic tie-safe order: descending score, ascending global ID
        part = np.argpartition(-row, k)[:k]
        # Include any exact ties at boundary
        thresh = row[part].min()
        cands = np.flatnonzero(row >= thresh)
        gids = cands
        order = np.lexsort((gids, -row[cands]))[:k]
        chosen = cands[order]
        ids[i] = chosen
        vals[i] = row[chosen]
    return ids, vals


def _run_items_40_41() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D_f32 = np.ascontiguousarray(npz["D"], dtype=np.float32)  # (100000, 384)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    n_q = min(200, Q_all.shape[0])
    Q_f32 = Q_all[:n_q]
    N, d = D_f32.shape
    D_f32 = D_f32 / np.maximum(np.linalg.norm(D_f32, axis=1, keepdims=True), 1e-12)
    Q_f32 = Q_f32 / np.maximum(np.linalg.norm(Q_f32, axis=1, keepdims=True), 1e-12)

    # Exact FP64 oracle (ground truth)
    D_f64 = D_f32.astype(np.float64)
    Q_f64 = Q_f32.astype(np.float64)
    t0 = time.perf_counter()
    S_ref = Q_f64 @ D_f64.T
    ref_ids, ref_vals = _exact_topk_np(S_ref, k=10)
    oracle_total_ms = (time.perf_counter() - t0) * 1000.0

    # Baseline 1: NumPy FP32 (batch=1 warm timings for p50/p95 + full batch accuracy)
    S_np32 = Q_f32 @ D_f32.T
    np32_ids, np32_vals = _exact_topk_np(S_np32.astype(np.float64), k=10)
    ts_np = []
    for i in range(50):
        t_s = time.perf_counter()
        _ = D_f32 @ Q_f32[i]
        ts_np.append((time.perf_counter() - t_s) * 1000.0)
    np_p50 = float(np.median(ts_np))
    np_p95 = float(np.percentile(ts_np, 95))

    def _eval(ids: np.ndarray, vals: np.ndarray) -> Dict[str, Any]:
        ord_agree = float(np.mean(np.all(ids == ref_ids, axis=1)))
        rec_list = []
        for i in range(n_q):
            rec_list.append(len(set(ids[i].tolist()) & set(ref_ids[i].tolist())) / 10.0)
        max_err = float(np.max(np.abs(vals.astype(np.float64) - ref_vals)))
        return {
            "exact_ordered_top10_rate": round(ord_agree, 5),
            "recall_at_10": round(float(np.mean(rec_list)), 5),
            "max_abs_top10_score_err": round(max_err, 8),
        }

    baselines: Dict[str, Any] = {
        "numpy_fp64_oracle": {
            "n_queries": int(n_q),
            "batch_total_ms": round(oracle_total_ms, 2),
            "exact_ordered_top10_rate": 1.0,
            "recall_at_10": 1.0,
            "max_abs_top10_score_err": 0.0,
        },
        "numpy_fp32": {
            "single_q_p50_ms": round(np_p50, 4),
            "single_q_p95_ms": round(np_p95, 4),
            "matrix_mib": round(D_f32.nbytes / (1024.0 * 1024.0), 2),
            **_eval(np32_ids, np32_vals),
        },
    }

    eff: Dict[str, Any] = {
        "N_docs": int(N),
        "dim": int(d),
        "n_queries_bench": int(n_q),
        "cpu_fp32_qps": round(1000.0 / np_p50, 2) if np_p50 > 0 else 0.0,
        "cpu_fp32_ms_per_q": round(np_p50, 4),
        "cuda_available": bool(torch.cuda.is_available()),
        "power_note": "nvidia-smi reports whole-board power draw including any concurrent host GPU load.",
    }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        power_idle_w = _sample_gpu_power_w()

        # GPU FP32
        Dg = torch.from_numpy(D_f32).cuda()
        Qg = torch.from_numpy(Q_f32).cuda()
        _ = (Qg @ Dg.T).topk(10, dim=1)
        torch.cuda.synchronize()
        ts_g32: List[float] = []
        for i in range(50):
            qg1 = Qg[i : i + 1]
            t_s = time.perf_counter()
            _ = (qg1 @ Dg.T).topk(10, dim=1)
            torch.cuda.synchronize()
            ts_g32.append((time.perf_counter() - t_s) * 1000.0)
        # Batched throughput run for energy/QPS
        t_b0 = time.perf_counter()
        for _ in range(5):
            tv, ti = (Qg @ Dg.T).topk(10, dim=1)
            torch.cuda.synchronize()
        dt_b = time.perf_counter() - t_b0
        power_load_w = _sample_gpu_power_w()
        peak_vram_f32_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        g32_vals = tv.cpu().numpy()
        g32_ids = ti.cpu().numpy()
        g32_qps = (5 * n_q) / dt_b
        baselines["torch_cuda_fp32"] = {
            "single_q_p50_ms": round(float(np.median(ts_g32)), 4),
            "single_q_p95_ms": round(float(np.percentile(ts_g32, 95)), 4),
            "batched_qps": round(g32_qps, 1),
            "peak_allocated_vram_mib": peak_vram_f32_mib,
            **_eval(g32_ids, g32_vals),
        }

        # GPU FP16
        Dg16 = Dg.half()
        Qg16 = Qg.half()
        _ = (Qg16 @ Dg16.T).topk(10, dim=1)
        torch.cuda.synchronize()
        ts_g16: List[float] = []
        for i in range(50):
            qg1 = Qg16[i : i + 1]
            t_s = time.perf_counter()
            _ = (qg1 @ Dg16.T).topk(10, dim=1)
            torch.cuda.synchronize()
            ts_g16.append((time.perf_counter() - t_s) * 1000.0)
        tv16, ti16 = (Qg16 @ Dg16.T).topk(10, dim=1)
        torch.cuda.synchronize()
        baselines["torch_cuda_fp16"] = {
            "single_q_p50_ms": round(float(np.median(ts_g16)), 4),
            "single_q_p95_ms": round(float(np.percentile(ts_g16, 95)), 4),
            "matrix_mib": round((Dg16.numel() * 2) / (1024.0 * 1024.0), 2),
            **_eval(ti16.cpu().numpy(), tv16.cpu().numpy()),
        }

        eff.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_power_idle_w": power_idle_w,
                "gpu_power_load_w": power_load_w,
                "gpu_fp32_batched_qps": round(g32_qps, 1),
                "gpu_fp32_single_p50_ms": round(float(np.median(ts_g32)), 4),
                "gpu_fp32_peak_allocated_vram_mib": peak_vram_f32_mib,
                "est_board_joules_per_1k_q_batched": (
                    round((power_load_w * 1000.0) / g32_qps, 4)
                    if (power_load_w is not None and g32_qps > 0)
                    else None
                ),
            }
        )
        del Dg, Qg, Dg16, Qg16, tv, ti, tv16, ti16
        torch.cuda.empty_cache()

    return {
        "item40_efficiency": {**eff, "ok": True},
        "item41_baselines": {"baselines": baselines, "ok": True},
    }


def _item45_shadow_simulation() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    rng = random.Random(22245)
    n_ops = 2_000
    stats = {
        "reads_served": 0,
        "writes_ok": 0,
        "retries_ok": 0,
        "revocations": 0,
        "reinstatements": 0,
        "migrations": 0,
        "recoveries_ok": 0,
        "disclosures": 0,
        "errors": 0,
    }

    with tempfile.TemporaryDirectory() as td:
        stores = {}
        for label, sid in (("A", "shadow-A"), ("B", "shadow-B")):
            a, ids, X, Y, *_ = _setup_store(Path(td), label, sid, origin=0.0, n_facts=n_facts)
            r0 = unified_staged_worker_v214(*a, "S", f"init_{label}", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
            assert r0["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(32)), set(range(32, n_facts)))
            stores[label] = {
                "a": a,
                "sid": sid,
                "ids": ids,
                "X": X,
                "Y": Y,
                "gen": 1,
                "sha": r0["ckpt_sha256"],
                "f_revs": {2: 1},
                "last_w": (f"init_{label}", 2, 1, 0, 0.35 * z0, 1),
                "auth_rev": 1,
                "mv": 1,
                "revoked": False,
            }

        for i in range(1, n_ops + 1):
            label = "A" if (i % 2 == 0) else "B"
            st = stores[label]
            a = st["a"]
            u = rng.random()
            if u < 0.03:
                fid = 2 + (i % 8)
                pr = st["f_revs"].get(fid, 0)
                nr = pr + 1
                ng = st["gen"] + 1
                op_id = f"sw_{label}_{ng}"
                delta = 0.002 * z0
                rw = unified_staged_worker_v214(*a, "S", op_id, fid, nr, pr, z0, delta, st["X"], st["Y"], st["ids"], ckpt_version=ng)
                if rw.get("ok"):
                    st["gen"], st["sha"] = ng, rw["ckpt_sha256"]
                    st["f_revs"][fid] = nr
                    st["last_w"] = (op_id, fid, nr, pr, delta, ng)
                    stats["writes_ok"] += 1
                else:
                    stats["errors"] += 1
            elif u < 0.06:
                op_id, fid, nr, pr, dl, gg = st["last_w"]
                rr = unified_staged_worker_v214(*a, "S", op_id, fid, nr, pr, z0, dl, st["X"], st["Y"], st["ids"], ckpt_version=gg)
                if rr.get("ok") and rr.get("idempotent_replay"):
                    stats["retries_ok"] += 1
                else:
                    stats["errors"] += 1
            elif u < 0.08:
                st["auth_rev"] += 1
                st["revoked"] = not st["revoked"]
                update_eligibility_atomic_v166(a[1], "S", 2, st["auth_rev"], "revoked" if st["revoked"] else "eligible", f"sh_{i}")
                if st["revoked"]:
                    stats["revocations"] += 1
                else:
                    stats["reinstatements"] += 1
            elif u < 0.10:
                st["mv"] += 1
                if st["mv"] % 2 == 0:
                    publish_membership_snapshot_v179(a[1], st["sid"], "S", st["mv"], set(range(32)) - {2}, set(range(32, n_facts)) | {2})
                else:
                    publish_membership_snapshot_v179(a[1], st["sid"], "S", st["mv"], set(range(32)), set(range(32, n_facts)))
                stats["migrations"] += 1
            elif u < 0.105:
                rc = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if rc.get("ok"):
                    stats["recoveries_ok"] += 1
                else:
                    stats["errors"] += 1
            else:
                res = cache.query_atomic_coherent_snapshot_v222(
                    a[3], a[1], qv, "S", 7, 3, st["sid"], st["gen"], st["mv"],
                    expected_ckpt_sha256=st["sha"],
                )
                if st["revoked"] and (2 in res.get("ids", [])):
                    stats["disclosures"] += 1
                chk = validate_response_oracle_v218(
                    res, st["sid"], st["gen"], st["mv"],
                    revoked_ids=[2] if st["revoked"] else [],
                )
                if chk.get("ok"):
                    stats["reads_served"] += 1
                else:
                    stats["errors"] += 1

    ok = (stats["disclosures"] == 0) and (stats["errors"] == 0) and (stats["reads_served"] > 1500)
    return {"n_ops": n_ops, "stats": stats, "ok": bool(ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r40_41 = _run_items_40_41()
    r45 = _item45_shadow_simulation()
    all_ok = r40_41["item40_efficiency"]["ok"] and r40_41["item41_baselines"]["ok"] and r45["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part15_eff_base_shadow",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item40_efficiency": r40_41["item40_efficiency"],
        "item41_baselines": r40_41["item41_baselines"],
        "item45_shadow_simulation": r45,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    e40 = payload["item40_efficiency"]
    b41 = payload["item41_baselines"]["baselines"]
    print(
        f"R222p15 ok={all_ok} elapsed={payload['elapsed_s']}s "
        f"#40_gpu_qps={e40.get('gpu_fp32_batched_qps')} J/1kq={e40.get('est_board_joules_per_1k_q_batched')} "
        f"#41_fp32_ord={b41['numpy_fp32']['exact_ordered_top10_rate']} "
        f"fp16_ord={b41.get('torch_cuda_fp16', {}).get('exact_ordered_top10_rate')} "
        f"#45_reads={r45['stats']['reads_served']} disc={r45['stats']['disclosures']} err={r45['stats']['errors']} "
        f"worker={payload['worker_sha256'][:12]}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
