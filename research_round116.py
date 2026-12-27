#!/usr/bin/env python3
"""
research_round116.py — Round 116 addressing review commit 5937ee4:
  - Q1 (Critical): Idempotent single-entry-point recovery across the
        checkpoint-to-log crash gap (5937ee4 reproducer): two repeated retries
        keep version=1, log_records=1, reservations=1; conflicting payload
        rejected.
  - Q2 (Critical): Verify the exact committed-memory value that gets published
        (derive delta from actual committed vector so mem.mem[fid] == store._Y[fid]).
  - Q3 (High): Tighter endpoint-residual interval bound (tight_bound=True) vs
        Round 115 bound (tight_bound=False) on 500 draws/cell across
        beta in {0.15, 0.19, 0.25} + fresh random rotations vs 2,001-pt grid.
  - Q4 (High): Packed INT4 shortlist retrieval with selective FP32 reranking
        (top-2/4/8) across 30% / 60% / 90% prefixes, charging backing-store
        bytes separately and timing decode + rerank latency.
  - Q5 (High): Matched temporal baselines (last-label decay, neutral,
        R115 decay, R115 signed, selective switch initialized at neutral 0.5)
        crossing frequency (hot/rare) x period (150/750).

Writes runs_v3/research_round116/results.json and MANIFEST.sha256.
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

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _t_crit_alpha,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round116"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1 & Q2: Idempotent crash recovery & committed-memory parity (no crash label)
# ---------------------------------------------------------------------------
def _idempotent_worker(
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
    crash_after_ckpt: bool = False,
) -> None:
    """Single recovery entry point with no crash-stage parameter."""
    ledger = RiskBudgetLedger(db_path, session_id=session_id)
    idx_num, alpha_j = ledger.reserve(doc_id, split_k=1, payload_hash=payload_hash)
    idem_key = f"{session_id}:{doc_id}"

    mem_p = Path(mem_path)
    if mem_p.exists():
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
    else:
        vpm = VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64))

    pv = np.asarray(prop_vec, dtype=np.float64)
    # Resolve provisional memory only if this vid has not yet been resolved
    if vid > vpm.max_resolved_vid.get(fid, -1):
        vpm.stage(fid, vid, pv)
        vpm.resolve_versioned(fid, vid, accepted=accept, prop=pv, commit_write=True)
        tmp_mem = mem_p.with_suffix(".tmp")
        tmp_mem.write_text(json.dumps(vpm.save_state()))
        os.replace(tmp_mem, mem_p)

    # Publish the exact committed memory vector (Q2 parity) idempotently (Q1)
    if accept:
        committed_vec = vpm.mem[fid].astype(np.float32)[None, :]
        store = ImmutableIndexStoreV2.load_checkpoint(ckpt_path)
        ver, was_dup = store.publish_batch_idempotent(
            np.array([fid], dtype=np.int64),
            committed_vec,
            idempotency_key=idem_key,
            payload_hash=payload_hash,
        )
        if not was_dup:
            store.save_checkpoint(ckpt_path)
        if crash_after_ckpt:
            os._exit(73)
        # Reconcile publication log idempotently by idempotency_key
        log_p = Path(pub_log_path)
        existing_keys = set()
        if log_p.exists():
            for ln in log_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    existing_keys.add(json.loads(ln)["idempotency_key"])
        if idem_key not in existing_keys:
            with open(log_p, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "idempotency_key": idem_key,
                            "doc_id": doc_id,
                            "fid": fid,
                            "vid": vid,
                            "ver": ver,
                            "idx": idx_num,
                            "alpha": alpha_j,
                        }
                    )
                    + "\n"
                )
                f.flush()
                os.fsync(f.fileno())


def run_q1_q2_idempotent_recovery_and_parity() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "led.db"
        ckpt = root / "idx.npz"
        mem = root / "mem.json"
        log = root / "pub.jsonl"

        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        z = np.zeros((8, 4), dtype=np.float32)
        ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(8, dtype=bool)).save_checkpoint(ckpt)

        # Q2: Derive delta from actual committed vector before gating
        m_old = np.zeros(4, dtype=np.float64)
        prop = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        committed_expected = 0.7 * m_old + 0.3 * prop  # [0.3, 0, 0, 0]
        delta_vec = committed_expected - m_old  # actual committed delta!
        rng = np.random.default_rng(116200)
        X_rows = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        bids = np.repeat(np.arange(8), 2)
        Y_rows = 0.60 * X_rows + 0.02 * rng.normal(size=X_rows.shape)
        x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        dec_gate, _, ev_gate, b_gate = verify_probe_only_interval_bound(
            x_q, m_old, delta_vec, X_rows, Y_rows, bids, tight_bound=True
        )
        assert dec_gate == "accept", f"expected accept, got {dec_gate}"

        def _call(mode: str, p_hash: str = "same") -> int:
            crash = mode == "gap"
            args = (
                str(db), str(ckpt), str(mem), str(log),
                "test", "doc_0", 0, 1, p_hash, prop.tolist(), True, crash,
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            code = f"import research_round116 as r; r._idempotent_worker(*{args!r})"
            return subprocess.run([sys.executable, "-B", "-c", code], env=env, check=False).returncode

        steps: Dict[str, Any] = {}
        for mode in ("gap", "retry_1", "retry_2"):
            rc = _call(mode)
            store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem.read_text()))
            log_n = len(log.read_text().splitlines()) if log.exists() else 0
            res_n = len(RiskBudgetLedger(db, session_id="test").reservations)
            steps[mode] = {
                "exit_code": int(rc),
                "version": int(store._version),
                "log_records": int(log_n),
                "reservations": int(res_n),
                "memory_0_0": float(vpm.mem[0, 0]),
                "index_0_0": float(store._Y[0, 0]),
            }

        conflict_rc = _call("conflict", p_hash="CONFLICT")
        store_f = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        vpm_f = VersionedProvisionalMemoryV2.load_state(json.loads(mem.read_text()))

        q1 = {
            "steps": steps,
            "conflict_retry_failed": bool(conflict_rc != 0),
            "final_version_is_one": bool(store_f._version == 1),
            "final_log_records_is_one": bool(steps["retry_2"]["log_records"] == 1),
            "final_reservations_is_one": bool(steps["retry_2"]["reservations"] == 1),
        }
        q2 = {
            "gate_decision": dec_gate,
            "gate_evals": int(ev_gate),
            "gate_bound": float(b_gate),
            "expected_committed_0_0": float(committed_expected[0]),
            "memory_0_0": float(vpm_f.mem[0, 0]),
            "index_0_0": float(store_f._Y[0, 0]),
            "exact_parity": bool(np.allclose(vpm_f.mem[0], store_f._Y[0]) and np.allclose(store_f._Y[0], committed_expected)),
        }
        print(
            f"  Q1 gap/r1/r2 ver={[steps[k]['version'] for k in ('gap','retry_1','retry_2')]} "
            f"log={[steps[k]['log_records'] for k in ('gap','retry_1','retry_2')]} "
            f"conflict_fail={q1['conflict_retry_failed']}",
            flush=True,
        )
        print(
            f"  Q2 gate={dec_gate} mem[0,0]={q2['memory_0_0']:.3f} idx[0,0]={q2['index_0_0']:.3f} "
            f"exact_parity={q2['exact_parity']}",
            flush=True,
        )
        return q1, q2


# ---------------------------------------------------------------------------
# Q3: Tighter endpoint-residual interval bound vs Round 115 bound
# ---------------------------------------------------------------------------
def _compare_bounds_on_design(
    label: str,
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
    c = _t_crit_alpha(len(sizes) - 2, 0.05)
    rng = np.random.default_rng(seed)

    # Precompute 2,001-pt diagnostic grid designs
    grid_designs = []
    for r in np.linspace(0.0, 1.0, 2001):
        w = 1.0 / np.sqrt(r + (1.0 - r) / sizes)
        A = X * w[:, None]
        pinv = np.linalg.pinv(A)
        grid_designs.append((w, A, pinv, float(np.linalg.norm(pinv[0]))))

    out: Dict[str, Any] = {}
    for beta in betas:
        samples = beta * X[:, 0] + 0.04 * rng.normal(size=(n_trials, len(sizes))) * np.sqrt(
            0.25 + 0.75 / sizes
        )
        dense_ok = np.ones(n_trials, dtype=bool)
        for w, A, pinv, h in grid_designs:
            T = (samples * w) @ pinv.T
            dense_ok &= (T[:, 0] - 0.15) > (
                c * h * np.linalg.norm(samples * w - T @ A.T, axis=1) / math.sqrt(len(sizes) - 2)
            )
        row_res: Dict[str, Any] = {"n_trials": n_trials, "dense_2001_accepts": int(np.sum(dense_ok))}
        for tight in (False, True):
            acc = rej = dfr = denied = 0
            evs: List[int] = []
            lats: List[float] = []
            for idx in range(n_trials):
                t0 = time.perf_counter()
                dec, _, ev, _ = verify_probe_only_interval_bound(
                    x, m, delta, X_rows, samples[idx][ids, None], ids, max_evals=300, tight_bound=tight
                )
                lats.append((time.perf_counter() - t0) * 1000.0)
                evs.append(ev)
                if dec == "accept":
                    acc += 1
                    if not dense_ok[idx]:
                        denied += 1
                elif dec == "reject":
                    rej += 1
                else:
                    dfr += 1
            key = "tight" if tight else "original"
            row_res[key] = {
                "accept": acc,
                "reject": rej,
                "defer": dfr,
                "denied_by_dense_2001": denied,
                "evals_median": float(np.median(evs)),
                "evals_p95": float(np.percentile(evs, 95)),
                "lat_p50_ms": float(np.median(lats)),
                "lat_p95_ms": float(np.percentile(lats, 95)),
            }
        out[f"beta={beta:.2f}"] = row_res
        print(
            f"  Q3 {label} beta={beta:.2f} | orig a/r/d={row_res['original']['accept']}/{row_res['original']['reject']}/{row_res['original']['defer']} "
            f"(p95ev={row_res['original']['evals_p95']:.1f}) | tight a/r/d={row_res['tight']['accept']}/{row_res['tight']['reject']}/{row_res['tight']['defer']} "
            f"(p95ev={row_res['tight']['evals_p95']:.1f}, denied={row_res['tight']['denied_by_dense_2001']})",
            flush=True,
        )
    return out


def run_q3_tighter_interval_bound() -> Dict[str, Any]:
    X_stress = np.linalg.qr(np.random.default_rng(115100).normal(size=(7, 2)))[0]
    sizes_stress = np.array([1, 2, 4, 8, 32, 256, 2048])
    X_rot = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    return {
        "stress_design_115100": _compare_bounds_on_design(
            "stress", X_stress, sizes_stress, (0.15, 0.19, 0.25), n_trials=500, seed=115101
        ),
        "fresh_rotation_116300": _compare_bounds_on_design(
            "rot", X_rot, sizes_stress, (0.15, 0.19, 0.25), n_trials=500, seed=116301
        ),
    }


# ---------------------------------------------------------------------------
# Q4: Packed INT4 shortlist retrieval + selective FP32 reranking
# ---------------------------------------------------------------------------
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


def run_q4_int4_shortlist_reranking() -> Dict[str, Any]:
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
    ev_texts = [s for r, s in rows if r not in fit_reps][:160]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    docs_fp32 = np.asarray(
        model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    packed4, scale4 = _pack_int4(docs_fp32)
    docs_int4 = _norm_rows(_unpack_int4(packed4, scale4)).astype(np.float32)
    docs_int8 = _norm_rows(np.rint(docs_fp32 * 127.0).clip(-127.0, 127.0).astype(np.float32) / 127.0).astype(np.float32)

    out: Dict[str, Any] = {
        "n_eval": len(ev_texts),
        "int4_bytes": int(packed4.nbytes + scale4.nbytes),
        "int8_bytes": int(len(ev_texts) * docs_fp32.shape[1]),
        "fp32_backing_bytes": int(docs_fp32.nbytes),
        "prefixes": {},
    }

    for frac in (0.3, 0.6, 0.9):
        ev_trunc = [t[: max(20, int(frac * len(t)))] for t in ev_texts]
        Q = np.asarray(
            model.encode(ev_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        s_fp32 = Q @ docs_fp32.T
        s_int4 = Q @ docs_int4.T
        s_int8 = Q @ docs_int8.T
        fp32_top1 = np.argmax(s_fp32, axis=1)
        int4_order = np.argsort(-s_int4, axis=1)

        int4_agree_r1 = int(np.sum(int4_order[:, 0] == fp32_top1))
        in_top2 = int(np.sum([fp32_top1[i] in int4_order[i, :2] for i in range(len(ev_texts))]))
        in_top4 = int(np.sum([fp32_top1[i] in int4_order[i, :4] for i in range(len(ev_texts))]))
        in_top8 = int(np.sum([fp32_top1[i] in int4_order[i, :8] for i in range(len(ev_texts))]))

        rerank_stats: Dict[str, Any] = {}
        for K in (2, 4, 8):
            t0 = time.perf_counter()
            hits = 0
            agree = 0
            for i in range(len(ev_texts)):
                cands = int4_order[i, :K]
                scores_k = docs_fp32[cands] @ Q[i]
                win = int(cands[int(np.argmax(scores_k))])
                hits += int(win == i)
                agree += int(win == fp32_top1[i])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rerank_stats[f"top{K}"] = {
                "gold_top1": hits,
                "fp32_agreement": agree,
                "rerank_batch_ms": float(dt_ms),
            }

        pf = {
            "int4_fp32_r1_agree": int4_agree_r1,
            "fp32_winner_in_int4_top2": in_top2,
            "fp32_winner_in_int4_top4": in_top4,
            "fp32_winner_in_int4_top8": in_top8,
            "int4_gold_top1": int(np.sum(int4_order[:, 0] == np.arange(len(ev_texts)))),
            "int8_gold_top1": int(np.sum(np.argmax(s_int8, axis=1) == np.arange(len(ev_texts)))),
            "fp32_gold_top1": int(np.sum(fp32_top1 == np.arange(len(ev_texts)))),
            "rerank": rerank_stats,
        }
        out["prefixes"][f"{int(round(frac * 100))}pct"] = pf
        print(
            f"  Q4 pfx={frac:.1f} agree={int4_agree_r1}/160 in@2={in_top2} in@4={in_top4} in@8={in_top8} "
            f"| gold INT4={pf['int4_gold_top1']} rr4={rerank_stats['top4']['gold_top1']} FP32={pf['fp32_gold_top1']}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q5: Matched temporal baselines crossing frequency x reversal period
# ---------------------------------------------------------------------------
def _simulate_crossed(seed: int, n_streams: int, switch_thresh: float) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_steps = 1200
    # 4 facts crossing frequency (hot=0.40, rare=0.10) x period (fast=150, slow=750)
    names = ("hot_150", "hot_750", "rare_150", "rare_750")
    probs = np.array([0.40, 0.40, 0.10, 0.10])
    periods = np.array([150, 750, 150, 750], dtype=np.int64)
    tau = 250.0
    buckets: Dict[str, List[List[float]]] = {nm: [] for nm in names}
    switches_on = 0
    switches_off = 0

    for _ in range(n_streams):
        phases = rng.integers(0, 1000, size=4)
        wm = np.full(4, -1, dtype=np.int64)
        last = np.full(4, 0.5, dtype=np.float64)
        d_sum = np.zeros(4, dtype=np.float64)
        d_w = np.zeros(4, dtype=np.float64)
        d_t = np.zeros(4, dtype=np.float64)
        s_val = np.zeros(4, dtype=np.float64)
        s_t = np.zeros(4, dtype=np.float64)
        has_obs = np.zeros(4, dtype=bool)
        err_l = np.full(4, 0.25, dtype=np.float64)
        err_s = np.full(4, 0.25, dtype=np.float64)
        n_obs = np.zeros(4, dtype=np.int64)
        switched = np.zeros(4, dtype=bool)
        pending: List[Tuple[int, int, int, float, float, float]] = []

        for t in range(n_steps):
            still = []
            for arr_t, iss_t, f, ty, pl, ps in pending:
                if arr_t <= t:
                    if iss_t <= wm[f]:
                        continue
                    wm[f] = iss_t
                    last[f] = ty
                    has_obs[f] = True
                    dec_d = math.exp(-max(0.0, iss_t - d_t[f]) / tau)
                    d_sum[f] = d_sum[f] * dec_d + ty
                    d_w[f] = d_w[f] * dec_d + 1.0
                    d_t[f] = float(iss_t)
                    dec_s = math.exp(-max(0.0, iss_t - s_t[f]) / tau)
                    s_val[f] = s_val[f] * dec_s + 0.35 * (ty - s_val[f])
                    s_t[f] = float(iss_t)
                    n_obs[f] += 1
                    err_l[f] = 0.90 * err_l[f] + 0.10 * ((pl - ty) ** 2)
                    err_s[f] = 0.90 * err_s[f] + 0.10 * ((ps - ty) ** 2)
                    if n_obs[f] >= 12:
                        want = (err_l[f] - err_s[f]) > switch_thresh
                        if want and not switched[f]:
                            switches_on += 1
                        elif not want and switched[f]:
                            switches_off += 1
                        switched[f] = want
                else:
                    still.append((arr_t, iss_t, f, ty, pl, ps))
            pending = still

            f = int(rng.choice(4, p=probs))
            y_clean = 1.0 if (((t + phases[f]) // periods[f]) % 2 == 0) else 0.0
            y_obs = y_clean if rng.random() > 0.10 else (1.0 - y_clean)

            pd_avg = (d_sum[f] / d_w[f]) if d_w[f] > 1e-9 else 0.5
            pl = 0.5 + (last[f] - 0.5) * math.exp(-max(0.0, t - wm[f]) / tau) if has_obs[f] else 0.5
            ps = float(np.clip(0.5 + math.tanh(s_val[f] - 0.5), 0.0, 1.0)) if has_obs[f] else 0.5
            px = ps if switched[f] else pl

            if t >= 100:
                buckets[names[f]].append([(q - y_clean) ** 2 for q in (pd_avg, ps, pl, 0.5, px)])
            if rng.random() < 0.25:
                pending.append((t + int(rng.choice([20, 80, 180])), t, f, y_obs, pl, ps))

    res: Dict[str, Any] = {"switches_on": switches_on, "switches_off": switches_off, "cells": {}}
    for nm in names:
        arr = np.asarray(buckets[nm], dtype=np.float64)
        mu = np.mean(arr, axis=0)
        res["cells"][nm] = {
            "n_obs": int(arr.shape[0]),
            "r115_decay": float(mu[0]),
            "r115_signed": float(mu[1]),
            "last_label_decay": float(mu[2]),
            "neutral": float(mu[3]),
            "selective_vs_last_label": float(mu[4]),
        }
    return res


def run_q5_matched_temporal_baselines() -> Dict[str, Any]:
    grid = (0.005, 0.015, 0.030, 0.050)
    best_th = 0.030
    best_obj = math.inf
    for th in grid:
        r = _simulate_crossed(seed=116500, n_streams=20, switch_thresh=th)
        obj = sum(c["selective_vs_last_label"] for c in r["cells"].values())
        if obj < best_obj:
            best_obj = obj
            best_th = th
    ev = _simulate_crossed(seed=116599, n_streams=40, switch_thresh=best_th)
    for nm, c in ev["cells"].items():
        print(
            f"  Q5 {nm:8s} | last={c['last_label_decay']:.4f} neut={c['neutral']:.4f} "
            f"r115_d={c['r115_decay']:.4f} r115_s={c['r115_signed']:.4f} sel={c['selective_vs_last_label']:.4f}",
            flush=True,
        )
    return {"frozen_threshold": best_th, "held_out": ev}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1, q2 = run_q1_q2_idempotent_recovery_and_parity()
    payload = {
        "protocol": "research_round116_review_5937ee4",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_idempotent_recovery": q1,
        "Q2_committed_memory_parity": q2,
        "Q3_tighter_interval_bound": run_q3_tighter_interval_bound(),
        "Q4_int4_shortlist_reranking": run_q4_int4_shortlist_reranking(),
        "Q5_matched_temporal_baselines": run_q5_matched_temporal_baselines(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
