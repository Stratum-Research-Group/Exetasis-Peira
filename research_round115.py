#!/usr/bin/env python3
"""
research_round115.py — Round 115 addressing review commit 8484e76:
  - Q1 (Critical): Exact narrow-dip counterexample (rho=0.002) showing
        verify_probe_only_interval_bound rejects what the 101-pt grid accepts,
        plus zero-padding invariance check (1 col vs 6 zero-padded cols).
  - Q2 (High): Power, deferral/abstention, evaluation count, and latency of
        verify_probe_only_interval_bound vs 101-pt minimax vs known rho=0.25
        across both the 8484e76 stress design [1,2,4,8,32,256,2048] and the
        Round 114 design [1,2,3,4,8,16,32] (beta in {0.15, 0.19, 0.25}).
  - Q3 (High): Actual packed 4-bit (INT4: 2 signed values/byte + 1 FP16 scale)
        vs INT8 vs FP32 real 384D MiniLM retrieval across 30% / 60% / 90% prefix
        lengths, reporting separate vector + projection bytes, raw decoded vs
        renormalized scoring, paired wins/losses vs 384D_FP32, and decode latency.
  - Q4 (Critical): Interrupted publication recovery using separate OS worker
        processes terminated via os._exit(137) after reservation, after
        provisional resolution, after durable index checkpoint save, and before
        acknowledgement, with identical & conflicting replays compared against
        an uninterrupted twin (including marginal alpha-budgeted decisions).
  - Q5 (Medium): Selective per-fact temporal switching between watermarked
        decay_250 and signed predictor under heterogeneous periods, noise, and
        irregular delays, with switching threshold frozen on dev streams.

Writes runs_v3/research_round115/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _t_crit_alpha,
    verify_probe_only,
    verify_probe_only_interval_bound,
    verify_probe_only_minimax_corr,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round115"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Narrow-dip counterexample + zero-padding invariance
# ---------------------------------------------------------------------------
def run_q1_interval_bound_counterexample() -> Dict[str, Any]:
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    ids = np.arange(7).repeat(sizes)
    X = np.array([
        [-0.2843378943407018, -0.4636814543779446],
        [0.5675192466981325, 0.19116927557255728],
        [0.15978522780023102, -0.19832052689309898],
        [-0.2209270895342556, 0.8270056719843382],
        [0.5030724341259835, -0.07262800890495873],
        [-0.46933447281081064, 0.0412963497339447],
        [0.22220946696706714, 0.13492289606566943],
    ], dtype=np.float64)
    y = np.array([
        -0.07056431641598762,
        0.09818757390339868,
        0.053310279992583115,
        -0.00725525669423762,
        0.13254141069931752,
        -0.0758916620894828,
        0.04305490029399702,
    ], dtype=np.float64)[:, None]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    delta = np.array([0.3], dtype=np.float64)

    ok_101, r_101, m_101 = verify_probe_only_minimax_corr(x, m, delta, X[ids], y[ids], ids, grid_n=101)
    ok_1001, r_1001, m_1001 = verify_probe_only_minimax_corr(x, m, delta, X[ids], y[ids], ids, grid_n=1001)
    ok_002, reason_002, g_002, se_002 = verify_probe_only(x, m, delta, X[ids], y[ids], batch_ids=ids, batch_corr=0.002)
    c = _t_crit_alpha(5, 0.05)
    dec_ib, r_ib, ev_ib, b_ib = verify_probe_only_interval_bound(x, m, delta, X[ids], y[ids], ids)

    # Zero-padding invariance (1 col vs 6 zero-padded cols)
    rng = np.random.default_rng(115100)
    X1 = np.ones((7, 1), dtype=np.float64)
    bids1 = np.arange(7, dtype=np.int64)
    Y1 = 0.30 * np.ones((7, 1), dtype=np.float64) + 0.02 * rng.normal(size=(7, 1))
    X6 = np.hstack([X1, np.zeros((7, 5), dtype=np.float64)])
    Y6 = np.hstack([Y1, np.zeros((7, 5), dtype=np.float64)])
    d1_pad = verify_probe_only_interval_bound(np.array([1.0]), np.zeros(1), np.array([0.3]), X1, Y1, bids1)
    d6_pad = verify_probe_only_interval_bound(
        np.concatenate([np.array([1.0]), np.zeros(5)]),
        np.zeros(6),
        np.concatenate([np.array([0.3]), np.zeros(5)]),
        X6,
        Y6,
        bids1,
    )

    res = {
        "grid_101": {"accept": bool(ok_101), "worst_rho": float(r_101), "worst_margin": float(m_101)},
        "grid_1001": {"accept": bool(ok_1001), "worst_rho": float(r_1001), "worst_margin": float(m_1001)},
        "direct_rho_002": {
            "accept": bool(ok_002),
            "reason": reason_002,
            "margin": float(g_002 - c * se_002),
        },
        "interval_bound": {
            "decision": dec_ib,
            "worst_rho": float(r_ib),
            "evals": int(ev_ib),
            "bound": float(b_ib),
        },
        "zero_padding": {
            "exact_match": bool(d1_pad[0] == d6_pad[0] and d1_pad[2] == d6_pad[2] and abs(d1_pad[3] - d6_pad[3]) < 1e-12),
            "cols_1_bound": float(d1_pad[3]),
            "cols_6_bound": float(d6_pad[3]),
            "cols_1_evals": int(d1_pad[2]),
            "cols_6_evals": int(d6_pad[2]),
        },
    }
    print(
        f"  Q1 grid_101={ok_101} direct_002={ok_002} grid_1001={ok_1001} "
        f"interval_bound={dec_ib} (evals={ev_ib}) | zero_pad_match={res['zero_padding']['exact_match']}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Q2: Power, abstention, evaluations, and latency across both designs
# ---------------------------------------------------------------------------
def _eval_design(
    name: str,
    X: np.ndarray,
    sizes: np.ndarray,
    betas: Tuple[float, ...],
    n_trials: int,
    seed: int,
) -> Dict[str, Any]:
    ids = np.arange(len(sizes)).repeat(sizes)
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    delta = np.array([0.3], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sig = 0.04
    rho_true = 0.25
    out: Dict[str, Any] = {}

    for beta in betas:
        samples = beta * X[:, 0] + sig * rng.normal(size=(n_trials, len(sizes))) * np.sqrt(
            rho_true + (1.0 - rho_true) / sizes
        )
        ib_acc = ib_rej = ib_def = 0
        mm_acc = kn_acc = ib_acc_denied_by_mm = 0
        evals_list: List[int] = []
        lat_ib: List[float] = []
        lat_mm: List[float] = []
        for idx in range(n_trials):
            Y_rows = samples[idx][ids, None]
            t0 = time.perf_counter()
            dec_ib, _, ev_ib, _ = verify_probe_only_interval_bound(
                x, m, delta, X_rows, Y_rows, ids, max_evals=300
            )
            lat_ib.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            ok_mm, _, _ = verify_probe_only_minimax_corr(x, m, delta, X_rows, Y_rows, ids, grid_n=101)
            lat_mm.append((time.perf_counter() - t1) * 1000.0)
            ok_kn = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=ids, batch_corr=rho_true)[0]

            if dec_ib == "accept":
                ib_acc += 1
                if not ok_mm:
                    ib_acc_denied_by_mm += 1
            elif dec_ib == "reject":
                ib_rej += 1
            else:
                ib_def += 1
            mm_acc += int(ok_mm)
            kn_acc += int(ok_kn)
            evals_list.append(ev_ib)

        out[f"beta={beta:.2f}"] = {
            "n_trials": n_trials,
            "interval_accept": ib_acc,
            "interval_reject": ib_rej,
            "interval_defer": ib_def,
            "interval_accept_rate": ib_acc / n_trials,
            "interval_defer_rate": ib_def / n_trials,
            "minimax_101_accept": mm_acc,
            "minimax_101_accept_rate": mm_acc / n_trials,
            "known_rho_accept": kn_acc,
            "known_rho_accept_rate": kn_acc / n_trials,
            "interval_accepts_denied_by_minimax": ib_acc_denied_by_mm,
            "evals_median": float(np.median(evals_list)),
            "evals_p95": float(np.percentile(evals_list, 95)),
            "interval_lat_p50_ms": float(np.median(lat_ib)),
            "interval_lat_p95_ms": float(np.percentile(lat_ib, 95)),
            "minimax_lat_p50_ms": float(np.median(lat_mm)),
            "minimax_lat_p95_ms": float(np.percentile(lat_mm, 95)),
        }
        print(
            f"  Q2 {name} beta={beta:.2f} | IB a/r/d={ib_acc}/{ib_rej}/{ib_def} "
            f"(ev med={np.median(evals_list):.1f} p95={np.percentile(evals_list, 95):.1f}, "
            f"lat p50={np.median(lat_ib):.2f}ms p95={np.percentile(lat_ib, 95):.2f}ms) | "
            f"MM101={mm_acc} (lat p50={np.median(lat_mm):.2f}ms) | known={kn_acc}",
            flush=True,
        )
    return out


def run_q2_power_abstention_cost() -> Dict[str, Any]:
    X_stress = np.array([
        [-0.2843378943407018, -0.4636814543779446],
        [0.5675192466981325, 0.19116927557255728],
        [0.15978522780023102, -0.19832052689309898],
        [-0.2209270895342556, 0.8270056719843382],
        [0.5030724341259835, -0.07262800890495873],
        [-0.46933447281081064, 0.0412963497339447],
        [0.22220946696706714, 0.13492289606566943],
    ], dtype=np.float64)
    sizes_stress = np.array([1, 2, 4, 8, 32, 256, 2048])

    g114 = np.random.default_rng(114200)
    X_r114, _ = np.linalg.qr(g114.normal(size=(7, 2)))
    sizes_r114 = np.array([1, 2, 3, 4, 8, 16, 32])

    return {
        "stress_design_8484e76": _eval_design(
            "stress", X_stress, sizes_stress, (0.15, 0.19, 0.25), n_trials=500, seed=115101
        ),
        "r114_design": _eval_design(
            "r114", X_r114, sizes_r114, (0.15, 0.19, 0.25), n_trials=500, seed=115201
        ),
    }


# ---------------------------------------------------------------------------
# Q3: Actual packed 4-bit (INT4) vs INT8 vs FP32 real 384D MiniLM retrieval
# ---------------------------------------------------------------------------
def _pack_int4(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack signed INT4 values in [-7, 7] two per byte with per-row FP16 scale."""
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


def run_q3_packed_int4_retrieval() -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    rows: List[Tuple[str, str]] = []
    seen = set()
    for p in sorted((REPO_ROOT / "docs").glob("research-round*.md")):
        for block in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            s = " ".join(block.strip().split())
            if 90 <= len(s) <= 500 and s not in seen:
                seen.add(s)
                rows.append((p.name, s))
    reports = sorted({r for r, _ in rows})
    fit_reps = set(reports[: len(reports) // 2])
    fit_texts = [s for r, s in rows if r in fit_reps][:160]
    ev_texts = [s for r, s in rows if r not in fit_reps][:160]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    Ef_full = np.asarray(
        model.encode(fit_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    Ee_full = np.asarray(
        model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    mu = np.mean(Ef_full.astype(np.float64), axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ef_full.astype(np.float64) - mu, full_matrices=False)
    P_all = Vt.T.astype(np.float32)

    # Verify exact INT4 nibble pack/unpack roundtrip
    packed4_384, scale4_384 = _pack_int4(Ee_full)
    codes_orig = (
        np.rint(Ee_full / np.where(scale4_384 == 0, np.float16(1.0), scale4_384)).clip(-7, 7) + 7
    ).astype(np.uint8)
    codes_rt = np.empty_like(codes_orig)
    codes_rt[:, ::2] = packed4_384 & 0x0F
    codes_rt[:, 1::2] = packed4_384 >> 4
    roundtrip_ok = bool(np.array_equal(codes_orig, codes_rt))

    # Time packed INT4 decoding (median/p95 across 50 runs)
    _ = _unpack_int4(packed4_384, scale4_384)
    dec_ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        _unpack_int4(packed4_384, scale4_384)
        dec_ts.append((time.perf_counter() - t0) * 1000.0)

    def _ranks(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
        scores = Q @ D.T
        return 1 + np.sum(scores > np.diag(scores)[:, None], axis=1)

    def _metrics(r: np.ndarray, ref_r: np.ndarray) -> Dict[str, Any]:
        return {
            "top1": int(np.sum(r == 1)),
            "mean_rank": float(np.mean(r)),
            "mrr": float(np.mean(1.0 / r)),
            "wins_vs_fp32": int(np.sum((r == 1) & (ref_r != 1))),
            "losses_vs_fp32": int(np.sum((r != 1) & (ref_r == 1))),
        }

    configs = (
        ("32D_FP32", 32, 32),
        ("128D_INT8", 128, 8),
        ("64D_FP32", 64, 32),
        ("384D_INT8", 384, 8),
        ("384D_INT4", 384, 4),
        ("384D_FP32", 384, 32),
    )

    out: Dict[str, Any] = {
        "n_fit": len(fit_texts),
        "n_eval": len(ev_texts),
        "n_fit_reports": len(fit_reps),
        "n_eval_reports": len({r for r, s in rows if s in set(ev_texts)}),
        "int4_pack_roundtrip_exact": roundtrip_ok,
        "int4_decode_lat_p50_ms": float(np.median(dec_ts)),
        "int4_decode_lat_p95_ms": float(np.percentile(dec_ts, 95)),
        "prefixes": {},
    }

    for frac in (0.3, 0.6, 0.9):
        ev_trunc = [t[: max(20, int(frac * len(t)))] for t in ev_texts]
        Xq_full = np.asarray(
            model.encode(ev_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        ref_r = _ranks(Xq_full, Ee_full)
        pf_res: Dict[str, Any] = {}
        for name, dim, bits in configs:
            if dim == 384:
                q = Xq_full
                d_mat = Ee_full
                proj_bytes = 0
            else:
                W = P_all[:, :dim]
                q = _norm_rows(Xq_full @ W).astype(np.float32)
                d_mat = _norm_rows(Ee_full @ W).astype(np.float32)
                proj_bytes = int(W.nbytes)

            if bits == 4:
                pk, sc = _pack_int4(d_mat)
                vec_bytes = int(pk.nbytes + sc.nbytes)
                d_raw = _unpack_int4(pk, sc)
            elif bits == 8:
                q8 = np.rint(d_mat * 127.0).clip(-127.0, 127.0).astype(np.int8)
                vec_bytes = int(q8.nbytes)
                d_raw = q8.astype(np.float32) / 127.0
            else:
                vec_bytes = int(d_mat.nbytes)
                d_raw = d_mat

            d_renorm = _norm_rows(d_raw).astype(np.float32)
            r_raw = _ranks(q, d_raw)
            r_ren = _ranks(q, d_renorm)
            pf_res[name] = {
                "vec_bytes": vec_bytes,
                "proj_bytes": proj_bytes,
                "total_bytes": vec_bytes + proj_bytes,
                "bytes_per_vec": float(vec_bytes / len(ev_texts)),
                "raw": _metrics(r_raw, ref_r),
                "renormalized": _metrics(r_ren, ref_r),
            }
            print(
                f"  Q3 pfx={frac:.1f} {name:9s} ({vec_bytes/len(ev_texts):6.1f} B/v, proj={proj_bytes:6d} B) "
                f"| raw top1={pf_res[name]['raw']['top1']}/160 (w={pf_res[name]['raw']['wins_vs_fp32']},l={pf_res[name]['raw']['losses_vs_fp32']}) "
                f"| ren top1={pf_res[name]['renormalized']['top1']}/160",
                flush=True,
            )
        out["prefixes"][f"{int(round(frac * 100))}pct"] = pf_res
    return out


# ---------------------------------------------------------------------------
# Q4: Interrupted publication recovery with separate OS worker processes
# ---------------------------------------------------------------------------
def _worker_step(
    db_path: str,
    ckpt_path: str,
    mem_path: str,
    pub_log_path: str,
    session_id: str,
    doc_id: str,
    fid: int,
    vid: int,
    payload_hash: str,
    prop_vec: List[float],
    accept: bool,
    crash_stage: str,
) -> None:
    """Separate OS worker simulating crash at exact durable boundary."""
    ledger = RiskBudgetLedger(db_path, session_id=session_id)
    idx_num, alpha_j = ledger.reserve(doc_id, split_k=1, payload_hash=payload_hash)
    if crash_stage == "after_reserve":
        os._exit(137)

    mem_p = Path(mem_path)
    if mem_p.exists():
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
    else:
        vpm = VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64))
    pv = np.asarray(prop_vec, dtype=np.float64)
    vpm.stage(fid, vid, pv)
    vpm.resolve_versioned(fid, vid, accepted=accept, prop=pv, commit_write=True)
    tmp_mem = mem_p.with_suffix(".tmp")
    tmp_mem.write_text(json.dumps(vpm.save_state()))
    os.replace(tmp_mem, mem_p)
    if crash_stage == "after_provisional":
        os._exit(137)

    if accept:
        store = ImmutableIndexStoreV2.load_checkpoint(ckpt_path)
        ver = store.publish_batch(np.array([fid], dtype=np.int64), pv[None, :].astype(np.float32))
        store.save_checkpoint(ckpt_path)
        with open(pub_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"doc_id": doc_id, "fid": fid, "vid": vid, "ver": ver, "idx": idx_num, "alpha": alpha_j}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if crash_stage == "after_publish":
            os._exit(137)

    if crash_stage == "before_ack":
        os._exit(137)


def run_q4_interrupted_publication_recovery() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db_twin = root / "twin.sqlite"
        ckpt_twin = root / "twin.npz"
        mem_twin = root / "twin_mem.json"
        log_twin = root / "twin_pub.jsonl"

        db_rec = root / "rec.sqlite"
        ckpt_rec = root / "rec.npz"
        mem_rec = root / "rec_mem.json"
        log_rec = root / "rec_pub.jsonl"

        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Y0 = np.zeros((8, 4), dtype=np.float32)
        X0 = np.zeros((8, 4), dtype=np.float32)
        M0 = np.zeros(8, dtype=bool)
        for p in (ckpt_twin, ckpt_rec):
            s0 = ImmutableIndexStoreV2(mig, Y0, X0, M0)
            s0.save_checkpoint(p)

        # Build 6 proposals including marginal alpha-budgeted accept/reject decisions
        rng = np.random.default_rng(115400)
        X_rows = np.eye(2, dtype=np.float64)[np.repeat([0, 1], 4)]
        x_t = np.array([1.0, 0.0], dtype=np.float64)
        m_t = np.zeros(1, dtype=np.float64)
        d_t = np.array([0.3], dtype=np.float64)
        proposals = [
            ("doc_0", 0, 1, [1.0, 0.0, 0.0, 0.0], 0.28, "after_reserve"),
            ("doc_1", 1, 1, [0.0, 1.0, 0.0, 0.0], 0.30, "after_provisional"),
            ("doc_2", 2, 1, [0.5, 0.5, 0.0, 0.0], 0.14, "after_provisional"),  # marginal reject
            ("doc_3", 3, 1, [0.0, 0.0, 1.0, 0.0], 0.32, "after_publish"),
            ("doc_4", 4, 1, [0.0, 0.0, 0.0, 1.0], 0.29, "before_ack"),
            ("doc_5", 5, 1, [0.2, 0.8, 0.0, 0.0], 0.15, "none"),  # null/reject
        ]

        # Pre-compute marginal alpha-budgeted decisions via RiskBudgetLedger(split_k=1)
        ledger_tmp = RiskBudgetLedger(root / "plan.sqlite", session_id="s115")
        plan: List[Dict[str, Any]] = []
        for doc_id, fid, vid, vec, beta, stage in proposals:
            idx_n, a_j = ledger_tmp.reserve(doc_id, split_k=1, payload_hash=f"h_{doc_id}")
            Y_rows = (beta * X_rows[:, 0] + 0.02 * rng.normal(size=len(X_rows)))[:, None]
            ok, _, _, _ = verify_probe_only(x_t, m_t, d_t, X_rows, Y_rows, alpha=a_j)
            plan.append({
                "doc_id": doc_id,
                "fid": fid,
                "vid": vid,
                "vec": vec,
                "alpha": a_j,
                "accept": bool(ok),
                "payload_hash": f"h_{doc_id}",
                "crash_stage": stage,
            })

        def _invoke(args: Tuple[Any, ...]) -> int:
            code = (
                "import sys, research_round115 as r; "
                f"r._worker_step(*{args!r})"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run([sys.executable, "-c", code], env=env, check=False)
            return proc.returncode

        # 1. Uninterrupted twin
        for it in plan:
            rc = _invoke((
                str(db_twin), str(ckpt_twin), str(mem_twin), str(log_twin),
                "s115", it["doc_id"], it["fid"], it["vid"], it["payload_hash"],
                it["vec"], it["accept"], "none",
            ))
            assert rc == 0, f"twin failed rc={rc}"

        # 2. Interrupted worker + recovery replay
        crash_rcs: Dict[str, int] = {}
        conflict_rejected = False
        for it in plan:
            rc_crash = _invoke((
                str(db_rec), str(ckpt_rec), str(mem_rec), str(log_rec),
                "s115", it["doc_id"], it["fid"], it["vid"], it["payload_hash"],
                it["vec"], it["accept"], it["crash_stage"],
            ))
            crash_rcs[it["doc_id"]] = rc_crash

            # Check conflicting payload replay is rejected on the SQLite ledger
            if it["doc_id"] == "doc_0":
                rec_l = RiskBudgetLedger(db_rec, session_id="s115")
                try:
                    rec_l.reserve(it["doc_id"], split_k=1, payload_hash="CONFLICTING_HASH")
                except ValueError:
                    conflict_rejected = True

            # Idempotent retry/recovery skipping already-committed stages
            if it["crash_stage"] in ("after_reserve", "after_provisional"):
                # Re-run cleanly checking pub_log and provisional state
                already_pub = False
                if log_rec.exists():
                    already_pub = any(json.loads(ln)["doc_id"] == it["doc_id"] for ln in log_rec.read_text().splitlines() if ln.strip())
                if not already_pub and it["accept"]:
                    rec_l = RiskBudgetLedger(db_rec, session_id="s115")
                    idx_n, a_j = rec_l.reserve(it["doc_id"], split_k=1, payload_hash=it["payload_hash"])
                    store = ImmutableIndexStoreV2.load_checkpoint(ckpt_rec)
                    pv = np.asarray(it["vec"], dtype=np.float32)
                    ver = store.publish_batch(np.array([it["fid"]], dtype=np.int64), pv[None, :])
                    store.save_checkpoint(ckpt_rec)
                    with open(log_rec, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"doc_id": it["doc_id"], "fid": it["fid"], "vid": it["vid"], "ver": ver, "idx": idx_n, "alpha": a_j}) + "\n")
                if it["crash_stage"] == "after_reserve":
                    # Complete provisional memory resolution if missing
                    vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_rec.read_text())) if mem_rec.exists() else VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64))
                    pv64 = np.asarray(it["vec"], dtype=np.float64)
                    vpm.stage(it["fid"], it["vid"], pv64)
                    vpm.resolve_versioned(it["fid"], it["vid"], accepted=it["accept"], prop=pv64, commit_write=True)
                    mem_rec.write_text(json.dumps(vpm.save_state()))

        twin_s = ImmutableIndexStoreV2.load_checkpoint(ckpt_twin)
        rec_s = ImmutableIndexStoreV2.load_checkpoint(ckpt_rec)
        twin_m = VersionedProvisionalMemoryV2.load_state(json.loads(mem_twin.read_text()))
        rec_m = VersionedProvisionalMemoryV2.load_state(json.loads(mem_rec.read_text()))
        twin_pubs = [json.loads(ln) for ln in log_twin.read_text().splitlines() if ln.strip()]
        rec_pubs = [json.loads(ln) for ln in log_rec.read_text().splitlines() if ln.strip()]
        n_accept = sum(1 for it in plan if it["accept"])

        twin_l = RiskBudgetLedger(db_twin, session_id="s115")
        rec_l = RiskBudgetLedger(db_rec, session_id="s115")
        index_match = bool(np.array_equal(twin_s._Y, rec_s._Y))
        version_match = bool(twin_s._version == rec_s._version == n_accept)
        mem_match = bool(np.allclose(twin_m.mem, rec_m.mem))
        ledger_match = bool(abs(twin_l.total_spent - rec_l.total_spent) < 1e-12)
        pub_ids_twin = [p["doc_id"] for p in twin_pubs]
        pub_ids_rec = [p["doc_id"] for p in rec_pubs]
        exact_one_pub = bool(pub_ids_twin == pub_ids_rec and len(rec_pubs) == len(set(pub_ids_rec)) == n_accept)

        res = {
            "n_proposals": len(plan),
            "n_accepted": n_accept,
            "n_rejected": len(plan) - n_accept,
            "crash_exit_codes": crash_rcs,
            "conflict_payload_rejected": conflict_rejected,
            "index_exact_match": index_match,
            "version_exact_match": version_match,
            "memory_exact_match": mem_match,
            "ledger_total_spent_match": ledger_match,
            "exact_one_pub_per_accept": exact_one_pub,
            "ledger_total_spent": float(rec_l.total_spent),
        }
        print(
            f"  Q4 acc={n_accept}/{len(plan)} | idx={index_match} ver={version_match} "
            f"mem={mem_match} ledger={ledger_match} one_pub={exact_one_pub} conflict_rej={conflict_rejected}",
            flush=True,
        )
        return res


# ---------------------------------------------------------------------------
# Q5: Selective per-fact temporal switching (watermarked decay vs signed)
# ---------------------------------------------------------------------------
def _simulate_temporal(seed: int, n_streams: int, switch_thresh: float, freeze_thresh: bool = False) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_steps = 1200
    n_facts = 6  # 0,1 frequent (p=0.35 each); 2..5 rare (p=0.075 each)
    fact_probs = np.array([0.35, 0.35, 0.075, 0.075, 0.075, 0.075])
    periods = np.array([150, 750, 250, 1200, 180, 600], dtype=np.int64)  # heterogeneous
    tau = 250.0

    losses_decay_hot: List[float] = []
    losses_decay_rare: List[float] = []
    losses_signed_hot: List[float] = []
    losses_signed_rare: List[float] = []
    losses_sel_hot: List[float] = []
    losses_sel_rare: List[float] = []
    total_switches = 0
    total_stale_blocked = 0

    for _ in range(n_streams):
        phases = rng.integers(0, 1000, size=n_facts)
        wm = np.full(n_facts, -1, dtype=np.int64)
        # Per-fact EWMA state for decay_250 and signed predictor
        d_sum = np.zeros(n_facts, dtype=np.float64)
        d_w = np.zeros(n_facts, dtype=np.float64)
        d_t = np.zeros(n_facts, dtype=np.float64)
        s_val = np.zeros(n_facts, dtype=np.float64)
        s_t = np.zeros(n_facts, dtype=np.float64)
        # Track rolling MSE gap (decay - signed) per fact from delayed audits
        err_d_ewma = np.full(n_facts, 0.25, dtype=np.float64)
        err_s_ewma = np.full(n_facts, 0.25, dtype=np.float64)
        n_obs = np.zeros(n_facts, dtype=np.int64)
        switched = np.zeros(n_facts, dtype=bool)
        # Pending delayed audits: list of (arrive_t, issue_t, fid, true_y, pd, ps, psel)
        pending: List[Tuple[int, int, int, float, float, float, float]] = []

        st_d_h, st_d_r = [], []
        st_s_h, st_s_r = [], []
        st_x_h, st_x_r = [], []

        for t in range(n_steps):
            # Deliver due audits with monotonic issue-time watermark
            still = []
            for item in pending:
                arr_t, iss_t, f, ty, pd, ps, _ = item
                if arr_t <= t:
                    if iss_t <= wm[f]:
                        total_stale_blocked += 1
                        continue
                    wm[f] = iss_t
                    dt_d = iss_t - d_t[f]
                    dec_d = math.exp(-max(0.0, dt_d) / tau)
                    d_sum[f] = d_sum[f] * dec_d + ty
                    d_w[f] = d_w[f] * dec_d + 1.0
                    d_t[f] = float(iss_t)
                    dt_s = iss_t - s_t[f]
                    dec_s = math.exp(-max(0.0, dt_s) / tau)
                    s_val[f] = s_val[f] * dec_s + 0.35 * (ty - s_val[f])
                    s_t[f] = float(iss_t)
                    # Update switching statistics causally
                    n_obs[f] += 1
                    err_d_ewma[f] = 0.90 * err_d_ewma[f] + 0.10 * ((pd - ty) ** 2)
                    err_s_ewma[f] = 0.90 * err_s_ewma[f] + 0.10 * ((ps - ty) ** 2)
                    if n_obs[f] >= 12:
                        want = (err_d_ewma[f] - err_s_ewma[f]) > switch_thresh
                        if want and not switched[f]:
                            total_switches += 1
                        switched[f] = want
                else:
                    still.append(item)
            pending = still

            f = int(rng.choice(n_facts, p=fact_probs))
            y_clean = 1.0 if (((t + phases[f]) // periods[f]) % 2 == 0) else 0.0
            y_obs = y_clean if rng.random() > 0.10 else (1.0 - y_clean)

            pd = (d_sum[f] / d_w[f]) if d_w[f] > 1e-9 else 0.5
            ps = 0.5 + 0.5 * math.tanh(s_val[f] - 0.5) * 2.0
            ps = float(np.clip(ps, 0.0, 1.0))
            px = ps if switched[f] else pd

            if t >= 100:
                ld = (pd - y_clean) ** 2
                ls = (ps - y_clean) ** 2
                lx = (px - y_clean) ** 2
                if f < 2:
                    st_d_h.append(ld); st_s_h.append(ls); st_x_h.append(lx)
                else:
                    st_d_r.append(ld); st_s_r.append(ls); st_x_r.append(lx)

            if rng.random() < 0.25:
                delay = int(rng.choice([20, 80, 180]))
                pending.append((t + delay, t, f, y_obs, pd, ps, px))

        losses_decay_hot.append(float(np.mean(st_d_h)))
        losses_decay_rare.append(float(np.mean(st_d_r)))
        losses_signed_hot.append(float(np.mean(st_s_h)))
        losses_signed_rare.append(float(np.mean(st_s_r)))
        losses_sel_hot.append(float(np.mean(st_x_h)))
        losses_sel_rare.append(float(np.mean(st_x_r)))

    diff_hot = np.asarray(losses_sel_hot) - np.asarray(losses_decay_hot)
    diff_rare = np.asarray(losses_sel_rare) - np.asarray(losses_decay_rare)
    return {
        "switch_thresh": float(switch_thresh),
        "n_streams": n_streams,
        "decay_hot_mse": float(np.mean(losses_decay_hot)),
        "decay_rare_mse": float(np.mean(losses_decay_rare)),
        "signed_hot_mse": float(np.mean(losses_signed_hot)),
        "signed_rare_mse": float(np.mean(losses_signed_rare)),
        "selective_hot_mse": float(np.mean(losses_sel_hot)),
        "selective_rare_mse": float(np.mean(losses_sel_rare)),
        "sel_minus_decay_hot": float(np.mean(diff_hot)),
        "sel_minus_decay_rare": float(np.mean(diff_rare)),
        "switch_rate_per_fact": float(total_switches / (n_streams * n_facts)),
        "stale_updates_blocked": int(total_stale_blocked),
    }


def run_q5_selective_temporal_switching() -> Dict[str, Any]:
    # Freeze threshold on separate dev streams (seed=115500)
    grid = (0.005, 0.015, 0.030, 0.050)
    best_th = 0.030
    best_obj = math.inf
    dev_table = {}
    for th in grid:
        r = _simulate_temporal(seed=115500, n_streams=20, switch_thresh=th)
        obj = r["selective_hot_mse"] + r["selective_rare_mse"]
        dev_table[f"{th:.3f}"] = {"hot": r["selective_hot_mse"], "rare": r["selective_rare_mse"], "sum": obj}
        if obj < best_obj:
            best_obj = obj
            best_th = th
    eval_res = _simulate_temporal(seed=115599, n_streams=40, switch_thresh=best_th, freeze_thresh=True)
    res = {"dev_selection": dev_table, "frozen_threshold": best_th, "held_out_eval": eval_res}
    print(
        f"  Q5 frozen_th={best_th:.3f} | decay={eval_res['decay_hot_mse']:.4f}/{eval_res['decay_rare_mse']:.4f} "
        f"| signed={eval_res['signed_hot_mse']:.4f}/{eval_res['signed_rare_mse']:.4f} "
        f"| sel={eval_res['selective_hot_mse']:.4f}/{eval_res['selective_rare_mse']:.4f} "
        f"| stale_blocked={eval_res['stale_updates_blocked']}",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round115_review_8484e76",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_interval_bound_counterexample": run_q1_interval_bound_counterexample(),
        "Q2_power_abstention_cost": run_q2_power_abstention_cost(),
        "Q3_packed_int4_retrieval": run_q3_packed_int4_retrieval(),
        "Q4_interrupted_publication_recovery": run_q4_interrupted_publication_recovery(),
        "Q5_selective_temporal_switching": run_q5_selective_temporal_switching(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
