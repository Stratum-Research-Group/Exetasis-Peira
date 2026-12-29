#!/usr/bin/env python3
"""
research_round205_phaseB.py — Round 205 Phase B (review commit cb82d7b):
  Numerical & resource experiments reusing the FROZEN round205_worker.py:
    1. Multi-process local+OS lock-deadline contention stress (`12` contenders vs
       `50 ms` deadline + `8 x 25` concurrent monotonic advance + weak-ref
       reclamation `retained=0`).
    2. Strict eligibility-mask & global-ID validation (`[10, 20, 30]`, rejecting
       NaN, wrong length, duplicates, bool IDs).
    3. Selective FP64 fallback regimes (`clear_gap`, `near_tie`, `exact_tie`) +
       randomized correctness-matched benchmark on `real_100k_fiqa_tcov_minilm.npz`.

Writes runs_v3/research_round205_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round205_worker import (
    cross_process_and_local_lock_v205,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    weak_lock_table_size_v202,
    write_sidecar_v205,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round205_phaseB"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _deadline_contender(ck_str: str, timeout_s: float, q: mp.Queue) -> None:
    t0 = time.perf_counter()
    timed_out = False
    err = ""
    try:
        with cross_process_and_local_lock_v205(ck_str, timeout_s=timeout_s):
            pass
    except TimeoutError:
        timed_out = True
    except Exception as exc:  # pragma: no cover
        err = repr(exc)
    q.put({"timed_out": timed_out, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "err": err})


def _writer_worker(ck_str: str, n_iters: int, q: mp.Queue) -> None:
    ok_writes = 0
    stale_blocked = 0
    corrupt_seen = 0
    errors: List[str] = []
    for step in range(1, n_iters + 1):
        ver = 1 + step
        try:
            r = write_sidecar_v205(
                ck_str, {"ckpt_version": ver, "ckpt_sha256": f"v{ver}_sha"}, allow_create=False, lock_timeout_s=2.0
            )
            if r.get("ok"):
                ok_writes += 1
            elif r.get("skipped_stale"):
                stale_blocked += 1
            elif r.get("reason") in ("unreadable_existing_meta", "corrupt_existing_meta_schema"):
                corrupt_seen += 1
            else:
                errors.append(str(r))
        except Exception as exc:
            errors.append(repr(exc))
    q.put({"ok_writes": ok_writes, "stale_blocked": stale_blocked, "corrupt_seen": corrupt_seen, "errors": errors})


def _full_fp64_topk(D32: np.ndarray, q32: np.ndarray, k: int = 10) -> List[int]:
    sc = D32.astype(np.float64) @ q32.astype(np.float64)
    return sorted(range(sc.shape[0]), key=lambda i: (-float(sc[i]), i))[:k]


def _argpart_fp64_topk(D32: np.ndarray, q32: np.ndarray, k: int = 10) -> List[int]:
    sc = D32.astype(np.float64) @ q32.astype(np.float64)
    if k >= sc.shape[0]:
        return sorted(range(sc.shape[0]), key=lambda i: (-float(sc[i]), i))
    part = np.argpartition(-sc, k)[:k]
    return sorted((int(i) for i in part), key=lambda i: (-float(sc[i]), i))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")

    # 1. Contention stress + weak-ref reclamation
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "storm.npz"
        ck.write_bytes(b"stub")
        q1: mp.Queue = ctx.Queue()
        procs: List[mp.Process] = []
        with cross_process_and_local_lock_v205(ck, timeout_s=1.0):
            for _ in range(12):
                p = ctx.Process(target=_deadline_contender, args=(str(ck), 0.05, q1))
                p.start()
                procs.append(p)
            time.sleep(0.20)
        for p in procs:
            p.join(timeout=5.0)
        res1 = [q1.get(timeout=2.0) for _ in procs]

    n_to = sum(1 for r in res1 if r["timed_out"])
    min_ms = min(r["elapsed_ms"] for r in res1)
    max_ms = max(r["elapsed_ms"] for r in res1)
    storm_ok = (n_to == 12) and all(r["err"] == "" for r in res1) and (max_ms < 200.0)

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "race.npz"
        ck.write_bytes(b"stub")
        meta_p = Path(str(ck) + ".meta.json")
        assert write_sidecar_v205(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=True)["ok"]
        q2: mp.Queue = ctx.Queue()
        procs2 = [ctx.Process(target=_writer_worker, args=(str(ck), 25, q2)) for _ in range(8)]
        for p in procs2:
            p.start()
        for p in procs2:
            p.join(timeout=20.0)
        res2 = [q2.get(timeout=2.0) for _ in procs2]
        final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    corrupt = sum(r["corrupt_seen"] for r in res2)
    errs = sum(len(r["errors"]) for r in res2)
    race_ok = (final_ver == 26 and corrupt == 0 and errs == 0 and retained == 0)

    # 2. Strict eligibility & global-ID validation
    q_s = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    D_s = np.array([[0.5, 0, 0, 0], [0.5, 0, 0, 0], [0.5, 0, 0, 0]], dtype=np.float32)
    clean_ids, _ = rerank_selective_fp64_eligible_v204(D_s, q_s, np.array([True, True, True]), [30, 10, 20], k=3)
    def _rejects(*args: Any) -> bool:
        try:
            rerank_selective_fp64_eligible_v204(*args)
            return False
        except ValueError:
            return True
    elig_ok = (
        clean_ids == [10, 20, 30]
        and _rejects(D_s, q_s, np.array([np.nan, True, True]), [10, 20, 30])
        and _rejects(D_s, q_s, np.array([True, True]), [10, 20, 30])
        and _rejects(D_s, q_s, np.array([True, True, True]), [10, 10, 30])
        and _rejects(D_s, q_s, np.array([True, True, True]), [True, 10, 30])
    )

    # 3. Selective fallback regimes + randomized real-matrix benchmark
    d = 64
    qv = np.zeros(d, dtype=np.float32); qv[0] = 1.0
    D_clear = np.zeros((200, d), dtype=np.float32)
    for i in range(200): D_clear[i, 0] = np.float32(1.0 - 0.004 * i)
    D_near = np.zeros((200, d), dtype=np.float32)
    for i in range(9): D_near[i, 0] = np.float32(1.0 - 0.01 * i)
    D_near[9, 0] = np.float32(0.5); D_near[10, 0] = np.float32(0.5) + np.float32(1e-7)
    D_tie = np.zeros((50, d), dtype=np.float32); D_tie[:, 0] = np.float32(0.75)

    ic, mc = rerank_selective_fp64_v203(D_clear, qv, k=10, tau=1e-5)
    in_, mn = rerank_selective_fp64_v203(D_near, qv, k=10, tau=1e-5)
    it, mt = rerank_selective_fp64_v203(D_tie, qv, k=10, tau=1e-5)
    fb_ok = (ic == _full_fp64_topk(D_clear, qv, 10) and in_ == _full_fp64_topk(D_near, qv, 10) and it == _full_fp64_topk(D_tie, qv, 10))

    npz = np.load(str(REAL_NPZ))
    D57 = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    Q_sub = np.ascontiguousarray(npz["Q"][:30], dtype=np.float32)
    rng = random.Random(20512)
    t_v203, t_ap64 = [], []
    mismatches = 0
    for qi in range(Q_sub.shape[0]):
        q_row = Q_sub[qi]
        order = ["v203", "ap64"]
        rng.shuffle(order)
        res_map: Dict[str, List[int]] = {}
        for arm in order:
            ts = time.perf_counter()
            if arm == "v203":
                ids, _ = rerank_selective_fp64_v203(D57, q_row, k=10, tau=1e-5)
                t_v203.append((time.perf_counter() - ts) * 1000.0)
            else:
                ids = _argpart_fp64_topk(D57, q_row, k=10)
                t_ap64.append((time.perf_counter() - ts) * 1000.0)
            res_map[arm] = ids
        if res_map["v203"] != res_map["ap64"]:
            mismatches += 1
    med_v = float(np.median(t_v203))
    med_a = float(np.median(t_ap64))
    bench_ok = (mismatches == 0)

    all_ok = all((storm_ok, race_ok, elig_ok, fb_ok, bench_ok))
    payload = {
        "round": "205_phaseB",
        "commit": _git_head(),
        "review_commit": "cb82d7b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round205_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_storm": {"timed_out": f"{n_to}/12", "min_ms": min_ms, "max_ms": max_ms, "ok": bool(storm_ok)},
        "concurrent_advance": {"final_version": final_ver, "corrupt": corrupt, "errors": errs, "retained": retained, "ok": bool(race_ok)},
        "strict_elig_gids": {"clean_ids": clean_ids, "ok": bool(elig_ok)},
        "selective_fallback": {"clear_mode": mc, "near_mode": mn, "tie_mode": mt, "ok": bool(fb_ok)},
        "randomized_bench_57638": {"n_queries": 30, "mismatches": mismatches, "v203_ms": round(med_v, 3), "ap64_ms": round(med_a, 3), "speedup": round(med_a / med_v, 2), "ok": bool(bench_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R205B ok={all_ok} storm={n_to}/12 [{min_ms:.1f},{max_ms:.1f}]ms final_v={final_ver} retained={retained} mm={mismatches} {med_v:.3f}vs{med_a:.3f}ms ({med_a/med_v:.2f}x)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
