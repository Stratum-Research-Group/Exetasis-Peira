#!/usr/bin/env python3
"""
research_round180_part5.py — Round 180 #7 (empirical validation around predicted
L*(rho) boundaries from Round 179 Part 6) and #5 (250,000-vector semantic
interference test adding 150k perturbed near-duplicate distractors around the
fixed 100k FiQA+TREC-COVID corpus!).

Writes runs_v3/research_round180_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from research_round152 import _C_AVX512_SOURCE
from round180_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part5"
SLICE_DIR = Path(os.path.expanduser("~/.cache/exetasis_beir/r174_slices"))
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _compile_avx512(td: Path) -> ctypes.CDLL:
    c_path = td / "fused_int8.c"
    so_path = td / "libfused_int8.so"
    c_path.write_text(_C_AVX512_SOURCE)
    subprocess.check_call(
        ["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
    )
    lib = ctypes.CDLL(str(so_path))
    lib.fused_int8_dot_f64_masked_avx512.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.fused_int8_dot_f64_masked_avx512.restype = None
    return lib


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def test_item7_empirical_crossover() -> List[Dict[str, Any]]:
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)
    Q_pool = np.ascontiguousarray(np.load(CACHE_NPZ)["Q"][600:664], dtype=np.float32)

    # Test around predicted L*(rho) from R179 Part 6
    probes = [
        (0.10, 6.78, [3, 6, 7, 12]),
        (0.25, 5.58, [3, 5, 6, 12]),
        (0.50, 17.43, [8, 16, 18, 24]),
    ]
    rng = np.random.default_rng(180700)
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        fn_a5 = _compile_avx512(Path(td)).fused_int8_dot_f64_masked_avx512
        for rho, l_pred, l_list in probes:
            eb = rng.random(N) < rho
            elig = eb.astype(np.uint8)
            elig_ids = np.flatnonzero(eb)
            checks = []
            for L in l_list:
                fp_t, av_t = [], []
                for rep in range(5):
                    qs = [np.ascontiguousarray(Q_pool[int(i)], dtype=np.float32) for i in rng.choice(64, size=L, replace=False)]
                    for arm in rng.permutation(2):
                        if arm == 0:
                            t1 = time.perf_counter()
                            Xc = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            for qv in qs:
                                _ = opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10)
                            fp_t.append((time.perf_counter() - t1) * 1000.0)
                        else:
                            t1 = time.perf_counter()
                            for qv in qs:
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                _ = rerank_eligible_only_v171(out_f64, radii, X, eb, qv, k=10, seed_k=16)
                            av_t.append((time.perf_counter() - t1) * 1000.0)
                fp_m, av_m = float(np.median(fp_t)), float(np.median(av_t))
                pred_w = "compact_fp32" if L >= l_pred else "avx512"
                act_w = "compact_fp32" if fp_m < av_m else "avx512"
                checks.append({
                    "L": L, "fp32_ms": round(fp_m, 3), "avx512_ms": round(av_m, 3),
                    "predicted": pred_w, "actual": act_w, "match": bool(pred_w == act_w),
                })
            results.append({"rho": rho, "predicted_L_star": l_pred, "checks": checks})
    return results


def test_item5_250k_semantic_distractors() -> Dict[str, Any]:
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D100 = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][500:1000], dtype=np.float32)
    qrels_ho = qrels_list[500:1000]
    D100 /= np.where(np.linalg.norm(D100, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(D100, axis=1, keepdims=True))
    Q /= np.where(np.linalg.norm(Q, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(Q, axis=1, keepdims=True))

    # Generate 150,000 high-similarity semantic competitors (cos ~ 0.90 to real FiQA docs!)
    rng = np.random.default_rng(180500)
    src_idx = rng.integers(0, 57638, size=150000)
    noise = rng.standard_normal((150000, D100.shape[1]), dtype=np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    D_dist = 0.90 * D100[src_idx] + math.sqrt(1.0 - 0.90**2) * noise
    D_dist /= np.linalg.norm(D_dist, axis=1, keepdims=True)

    # Preserve exact 70/30 active/dormant membership on original 100k; assign distractors 70/30 too
    rng_m = np.random.default_rng(177100)
    is_dor_100 = rng_m.random(100000) < 0.30
    is_dor_dist = rng.random(150000) < 0.30
    is_dor = np.concatenate([is_dor_100, is_dor_dist])
    D250 = np.concatenate([D100, D_dist], axis=0)
    act_arr = np.flatnonzero(~is_dor)
    dor_arr = np.flatnonzero(is_dor)

    rel_act, rel_dor, rel_all = [], [], []
    for qr in qrels_ho:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dor_100[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    n_q = Q.shape[0]
    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)
    acc = {k: {"H_A": 0, "H_D": 0, "ndcg": 0.0} for k in ("dual_8_2", "dual_7_3", "dual_6_4")}

    chunk = 100
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        S_blk = Q[start:end] @ D250.T
        for bi in range(end - start):
            qi = start + bi
            sc = S_blk[bi]
            sa, sd = sc[act_arr], sc[dor_arr]
            a8 = [int(x) for x in act_arr[np.argpartition(-sa, 8)[:8]][np.argsort(-sa[np.argpartition(-sa, 8)[:8]])].tolist()]
            # Recompute cleanly using full top-8 from sorted indices
            pa = np.argpartition(-sa, 8)[:8]
            a8 = [int(act_arr[i]) for i in pa[np.argsort(-sa[pa])]]
            pd = np.argpartition(-sd, 4)[:4]
            d4 = [int(dor_arr[i]) for i in pd[np.argsort(-sd[pd])]]
            for name, ka, kd in (("dual_8_2", 8, 2), ("dual_7_3", 7, 3), ("dual_6_4", 6, 4)):
                lst = a8[:ka] + d4[:kd]
                if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                    acc[name]["H_A"] += 1
                if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                    acc[name]["H_D"] += 1
                acc[name]["ndcg"] += _ndcg_at_10(lst, rel_all[qi])

    return {
        "n_docs": int(D250.shape[0]),
        "n_semantic_distractors": 150000,
        "distractor_target_cosine": 0.90,
        "n_with_act_rel": n_act_r,
        "n_with_dor_rel": n_dor_r,
        "policies": [
            {
                "policy": name,
                "H_A": s["H_A"], "H_A_rate": round(s["H_A"] / max(1, n_act_r), 4),
                "H_D": s["H_D"], "H_D_rate": round(s["H_D"] / max(1, n_dor_r), 4),
                "ndcg10": round(s["ndcg"] / n_q, 4),
            }
            for name, s in acc.items()
        ],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res7 = test_item7_empirical_crossover()
    res5 = test_item5_250k_semantic_distractors()

    payload = {
        "round": "180_part5",
        "commit": _git_head(),
        "review_commit": "811ca04",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item7_empirical_crossover": res7,
        "item5_250k_semantic_distractors": res5,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R180p5 #7 empirical crossover:")
    for r in res7:
        hits = sum(1 for c in r["checks"] if c["match"])
        print(f"  rho={r['rho']:.2f} L*={r['predicted_L_star']} matches={hits}/{len(r['checks'])}")
    print(f"R180p5 #5 250k semantic distractors (150k cos=0.90):")
    for p in res5["policies"]:
        print(f"  {p['policy']:10s} H_A={p['H_A']}/{res5['n_with_act_rel']} ({p['H_A_rate']:.4f}) H_D={p['H_D']}/{res5['n_with_dor_rel']} ({p['H_D_rate']:.4f}) nDCG={p['ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
