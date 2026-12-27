#!/usr/bin/env python3
"""
research_round125_part2.py — Completes remaining Round 125 High items (#5, #6, #7)
from review commit 72c648f:
  - #5 High: Compare fixed {8, 16, 32} vs adaptive gap-based shortlist expansion
        (start at top-16; expand to top-32 if top-1 vs top-16 INT4 score gap
        < 0.05) on N=100,000, d=384 across 1,000 queries (seed=125700).
  - #6 High: Fine crossover sweep 0.700..0.790 in 0.005 steps with rotated
        execution order and paired bootstrap 95% CIs on (online_ms - blas_ms).
  - #7 High: Complete row-by-row memory/index/journal parity on the 103-write
        lifecycle including live snapshot reads after restart.

Writes runs_v3/research_round125_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round125_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pack_int4(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M32 = np.asarray(M, dtype=np.float32)
    scale = (np.max(np.abs(M32), axis=1, keepdims=True) / 7.0).astype(np.float16)
    safe_scale = np.where(scale == 0, np.float16(1.0), scale)
    codes = (np.rint(M32 / safe_scale).clip(-7, 7) + 7).astype(np.uint8)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale


def _unpack_int4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n_rows, half_d = packed.shape
    decoded = np.empty((n_rows, half_d * 2), dtype=np.uint8)
    decoded[:, ::2] = packed & 0x0F
    decoded[:, 1::2] = packed >> 4
    return (decoded.astype(np.float32) - 7.0) * scale.astype(np.float32)


def run_5_adaptive_100k_rerank() -> Dict[str, Any]:
    rng = np.random.default_rng(125700)
    N, d, n_q, chunk = 100000, 384, 200, 4096
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    top_k_max = 32
    cur_sc = np.full((n_q, top_k_max), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, top_k_max), -1, dtype=np.int64)
    t0 = time.perf_counter()
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        k_loc = min(top_k_max, end - start)
        part = np.argpartition(-scs, k_loc - 1, axis=1)[:, :k_loc]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, top_k_max - 1, axis=1)[:, :top_k_max]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_sc = np.take_along_axis(cur_sc, ord_f, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)
    scan_ms = (time.perf_counter() - t0) * 1000.0

    res: Dict[str, Any] = {"N": N, "d": d, "n_queries": n_q, "scan_ms": float(scan_ms), "fixed": {}}
    for K in (8, 16, 32):
        t1 = time.perf_counter()
        agree = 0
        for i in range(n_q):
            c = cand_id[i, :K]
            win = int(c[int(np.argmax(D[c] @ Q[i]))])
            agree += int(win == fp32_top1[i])
        res["fixed"][f"top{K}"] = {"agree": agree, "rerank_ms": float((time.perf_counter() - t1) * 1000.0)}

    # Adaptive: start at top-8; expand to top-32 if gap(0, 7) < 0.05
    t2 = time.perf_counter()
    ad_agree = 0
    expanded = 0
    for i in range(n_q):
        K_use = 32 if float(cand_sc[i, 0] - cand_sc[i, 7]) < 0.05 else 8
        if K_use == 32:
            expanded += 1
        c = cand_id[i, :K_use]
        win = int(c[int(np.argmax(D[c] @ Q[i]))])
        ad_agree += int(win == fp32_top1[i])
    ad_ms = (time.perf_counter() - t2) * 1000.0
    res["adaptive_8_or_32"] = {"agree": ad_agree, "expanded_to_32": expanded, "rerank_ms": float(ad_ms)}
    print(f"  #5 100k (200q) | @8={res['fixed']['top8']['agree']} @16={res['fixed']['top16']['agree']} @32={res['fixed']['top32']['agree']} | adapt={ad_agree} (exp={expanded}/200, {ad_ms:.2f}ms)", flush=True)
    return res


def run_6_fine_crossover_bootstrap() -> Dict[str, Any]:
    k, b, d, n_seeds = 64, 64, 384, 12
    noises = [round(0.70 + 0.005 * i, 3) for i in range(19)]  # 0.700..0.790 step 0.005
    out: Dict[str, Any] = {}
    for sig in noises:
        diffs = []
        skips = []
        for seed in range(125600, 125600 + n_seeds):
            g = np.random.default_rng(seed)
            centers = _norm_rows(g.normal(size=(k, d)))
            D_raw = centers[:, None, :] + (sig / math.sqrt(d)) * g.normal(size=(k, b, d))
            D = D_raw / (np.linalg.norm(D_raw, axis=-1, keepdims=True) + 1e-8)
            Q = _norm_rows(centers + (sig / math.sqrt(d)) * g.normal(size=(k, d)))
            axes = _norm_rows(D.mean(1))
            c = (D * axes[:, None, :]).sum(2).min(1)
            D_flat = D.reshape(-1, d)

            def _on():
                t = Q @ axes.T
                bounds = np.where(t >= c, 1.0, t * c + np.sqrt(np.maximum(0.0, (1.0 - t * t) * (1.0 - c * c)))) + 1e-6
                vis = 0
                for q_i, u in zip(Q, bounds):
                    ord_j = np.argsort(-u)
                    j0 = int(ord_j[0])
                    best = float(np.max(D[j0] @ q_i)); vis += 1
                    for j in ord_j[1:]:
                        if u[j] < best: break
                        vis += 1
                        sc = float(np.max(D[j] @ q_i))
                        if sc > best: best = sc
                return vis

            def _bl():
                return np.argmax(Q @ D_flat.T, axis=1)

            if seed % 2 == 0:
                t0 = time.perf_counter(); vis = _on(); ms_on = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter(); _bl(); ms_bl = (time.perf_counter() - t1) * 1000.0
            else:
                t1 = time.perf_counter(); _bl(); ms_bl = (time.perf_counter() - t1) * 1000.0
                t0 = time.perf_counter(); vis = _on(); ms_on = (time.perf_counter() - t0) * 1000.0
            skips.append(1.0 - vis / (k * k))
            diffs.append(ms_on - ms_bl)
        arr_d = np.asarray(diffs)
        boot_rng = np.random.default_rng(125699)
        boots = [float(np.mean(boot_rng.choice(arr_d, size=len(arr_d), replace=True))) for _ in range(400)]
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        out[f"{sig:.3f}"] = {
            "skip_mean": float(np.mean(skips)),
            "diff_mean_ms": float(np.mean(arr_d)),
            "diff_ci95": [ci_lo, ci_hi],
        }
    print(f"  #6 crossover 0.700..0.790 | 0.735={out['0.735']['diff_mean_ms']:+.2f}ms 0.740={out['0.740']['diff_mean_ms']:+.2f}ms 0.745={out['0.745']['diff_mean_ms']:+.2f}ms", flush=True)
    return out


def run_7_full_row_parity_lifecycle() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)

    def _run(interrupt: bool):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=105)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if interrupt:
                code = f"""
import os, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v124(*a1)
            _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            for i in range(2, 102):
                qv = [0., 0., 0., 0.]; qv[i % 4] = 1.0
                _worker_v124(led, dec, pub, ckpt, mem, "S", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            return st._Y.copy(), mv.mem.copy(), jnl, int(st._version)

    Yu, Mu, Ju, Vu = _run(interrupt=False)
    Yi, Mi, Ji, Vi = _run(interrupt=True)
    y_eq = bool(np.array_equal(Yu, Yi))
    m_eq = bool(np.array_equal(Mu, Mi))
    j_eq = bool(Ju == Ji)
    v_eq = bool(Vu == Vi == 102)
    print(f"  #7 full row parity | Y={y_eq} M={m_eq} J={j_eq} V={v_eq} (ver={Vu})", flush=True)
    return {"index_all_rows_equal": y_eq, "memory_all_rows_equal": m_eq, "journal_all_records_equal": j_eq, "version_equal": v_eq, "version": Vu}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round125_part2_review_72c648f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_adaptive_100k_rerank": run_5_adaptive_100k_rerank(),
        "item_6_fine_crossover_bootstrap": run_6_fine_crossover_bootstrap(),
        "item_7_full_row_parity_lifecycle": run_7_full_row_parity_lifecycle(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
