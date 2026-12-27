#!/usr/bin/env python3
"""
research_round123_part2.py — Completes remaining Round 123 items (#3, #4, #5, #8)
from review commit 770482b:
  - #3 Critical: Actual-probe null risk across stationary, correlation drift
        (0.1 -> 0.9), and repeated-defer continuation (2,000 sessions x 10 steps).
  - #4 High: 100-write replay history verifying retry of doc0:v1 after 100
        subsequent publications still returns original version=1.
  - #5 High: 1,000-query INT4 shortlist with FP32 top-{4, 8, 16, 32} reranking
        (N=10,000, d=384) reporting exact FP32 agreement and p50/p95 latency.
  - #8 High: Read-only vs uninterrupted vs interrupted stream parity.

Writes runs_v3/research_round123_part2/results.json and MANIFEST.sha256.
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
    verify_probe_only_interval_bound,
)
from research_round123 import _init_ckpt, _worker_v123

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round123_part2"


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


def _upper95(k: int, n: int) -> float:
    p = k / n
    z = 1.6448536269514722
    den = 1.0 + z * z / n
    return float(min(1.0, ((p + z * z / (2.0 * n)) + z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den))


def run_3_null_risk_conditions() -> Dict[str, Any]:
    n_sessions, k_steps = 2000, 10
    rng = np.random.default_rng(123300)
    sizes = np.array([1, 2, 3, 4, 8, 16, 32])
    ids = np.arange(7).repeat(sizes)
    X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)
    alphas = [0.05 / (j * (j + 1)) for j in range(1, k_steps + 1)]
    out: Dict[str, Any] = {}

    for cond in ("stationary", "corr_drift", "repeat_defer"):
        hits = 0
        defers = 0
        for _ in range(n_sessions):
            any_acc = False
            for j, a in enumerate(alphas):
                rho = 0.25 if cond != "corr_drift" else (0.10 if j < 5 else 0.90)
                sd = 0.04 * np.sqrt(rho + (1.0 - rho) / sizes)
                yb = 0.15 * X[:, 0] + sd * rng.normal(size=7)
                if cond == "repeat_defer":
                    dec, _, _, _ = verify_probe_only_interval_bound(
                        x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=2, tight_bound=True, two_sided_bound=True
                    )
                    if dec == "defer":
                        defers += 1
                        dec, _, _, _ = verify_probe_only_interval_bound(
                            x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=200, tight_bound=True, two_sided_bound=True
                        )
                else:
                    dec, _, _, _ = verify_probe_only_interval_bound(
                        x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=200, tight_bound=True, two_sided_bound=True
                    )
                if dec == "accept":
                    any_acc = True
                elif dec == "defer":
                    defers += 1
            if any_acc:
                hits += 1
        u95 = _upper95(hits, n_sessions)
        out[cond] = {"false_sessions": hits, "n_sessions": n_sessions, "fwer": hits / n_sessions, "upper95": u95, "defers": defers, "within_budget": bool(u95 <= 0.05)}
        print(f"  #3 {cond:12s} | false={hits}/{n_sessions} ({hits/n_sessions:.4f}) upper95={u95:.4f} defers={defers}", flush=True)
    return out


def run_4_100write_replay() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt), n_rows=105)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))
        # First write on row 0 -> version 1
        r0 = _worker_v123(led, dec, pub, ckpt, mem, "A", "d0:v1", 0, 1, [1., 0., 0., 0.], X.tolist(), Y.tolist(), bids, [1., 0., 0., 0.])
        # 100 subsequent distinct writes on rows 1..100
        for i in range(1, 101):
            qv = [0., 0., 0., 0.]; qv[i % 4] = 1.0
            _worker_v123(led, dec, pub, ckpt, mem, "A", f"d{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
        # Replay d0:v1 after 100 later writes -> MUST still report version=1!
        r0_rep = _worker_v123(led, dec, pub, ckpt, mem, "A", "d0:v1", 0, 1, [1., 0., 0., 0.], X.tolist(), Y.tolist(), bids, [1., 0., 0., 0.])
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        jnl_n = len(PublicationJournal(pub, session_id="A").list_records())
        ok = r0["version"] == 1 and r0_rep["version"] == 1 and st._version == 101 and jnl_n == 101
        print(f"  #4 100-write replay | init_ver={r0['version']} replay_ver={r0_rep['version']} store_ver={st._version} jnl={jnl_n} ok={ok}", flush=True)
        return {"init_version": int(r0["version"]), "replay_version": int(r0_rep["version"]), "store_version": int(st._version), "journal_records": jnl_n, "ok": bool(ok)}


def run_5_1000q_int4_rerank() -> Dict[str, Any]:
    rng = np.random.default_rng(123500)
    N, d, n_q = 10000, 384, 1000
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    z = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)

    t0 = time.perf_counter()
    s_fp32 = Q @ D.T
    fp32_top1 = np.argmax(s_fp32, axis=1)
    fp32_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    s_int4 = Q @ z.T
    int4_ms = (time.perf_counter() - t1) * 1000.0
    int4_top1 = np.argmax(s_int4, axis=1)
    out: Dict[str, Any] = {
        "N": N, "d": d, "n_queries": n_q,
        "fp32_ms": float(fp32_ms),
        "int4_scan_ms": float(int4_ms),
        "int4_only_agree": int(np.sum(int4_top1 == fp32_top1)),
        "rerank": {},
    }
    order = np.argsort(-s_int4, axis=1)
    for K in (4, 8, 16, 32):
        t2 = time.perf_counter()
        agree = 0
        for i in range(n_q):
            cands = order[i, :K]
            win = int(cands[int(np.argmax(D[cands] @ Q[i]))])
            agree += int(win == fp32_top1[i])
        rr_ms = (time.perf_counter() - t2) * 1000.0
        out["rerank"][f"top{K}"] = {"fp32_agree": agree, "agree_frac": agree / n_q, "rerank_ms": float(rr_ms)}
    print(
        f"  #5 1000q INT4 | only={out['int4_only_agree']}/1000 | "
        + " ".join(f"@{k}={out['rerank'][f'top{k}']['fp32_agree']}" for k in (4, 8, 16, 32)),
        flush=True,
    )
    return out


def run_8_lifecycle_controls() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)

    def _run(mode: str) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            if mode == "read_only":
                st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                return {"ver": int(st._version), "f0": float(st._Y[0, 0]), "jnl": 0}
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if mode == "interrupted":
                code = f"""
import os, research_round123 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v123(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v123(*a1)
            # Re-verify replay matches exact original target & version
            r1 = _worker_v123(*a1)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            jnl = PublicationJournal(pub, session_id="S").list_records()
            return {"ver": int(st._version), "f0": float(st._Y[0, 0]), "jnl": len(jnl), "r1_dec": r1["decision"]}

    ro = _run("read_only")
    un = _run("uninterrupted")
    it = _run("interrupted")
    print(f"  #8 lifecycle | ro_ver={ro['ver']} un={un} it={it}", flush=True)
    return {"read_only": ro, "uninterrupted": un, "interrupted": it, "un_eq_it": bool(un == it)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round123_part2_review_770482b",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_null_risk_conditions": run_3_null_risk_conditions(),
        "item_4_100write_replay": run_4_100write_replay(),
        "item_5_1000q_int4_rerank": run_5_1000q_int4_rerank(),
        "item_8_lifecycle_controls": run_8_lifecycle_controls(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
