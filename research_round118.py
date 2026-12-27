#!/usr/bin/env python3
"""
research_round118.py — Round 118 addressing review commit 027074e:
  - Q1 (Critical): Cross-process serialized distinct writers with retry on
        stale parent conflict: two OS workers publishing distinct rows (0 & 1)
        concurrently must BOTH survive at distinct versions (1 & 2) with zero
        lost keys and exact journal/index/memory parity.
  - Q2 (Critical): Unified single-worker reserve -> verify (actual alpha_j,
        two-sided bound) -> commit -> idempotent publish -> journal pipeline
        exercising accept, reject, and defer (max_evals=1).
  - Q3 (High): Two-sided interval bound (left + right endpoint residual drift)
        vs right-only bound on the 500 rotated draws (fresh_rotation_116300,
        beta=0.19, max_evals=1000) including sample 345 and wall latency.
  - Q4 (High): Directional INT4 shortlist error bound
        q^T d <= c*s + ||e||_2 * sqrt(max(0, ||q||^2 - s^2)) vs Round 117
        isotropic bound on all 567 eligible held-out paragraphs across
        30% / 60% / 90% prefixes.
  - Q5 (High): Periodic hypothesis bank (21 periods x 32 phases) + adaptive
        Hedge mixture over {neutral, decay, periodic} across original, unseen,
        reset, and irregular regimes (60 streams each).

Writes runs_v3/research_round118/results.json and MANIFEST.sha256.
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
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _cross_process_file_lock,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round118"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1 & Q2: Serialized distinct-writer worker (reserve -> verify -> publish)
# ---------------------------------------------------------------------------
def _integrated_worker(
    led_db: str,
    pub_db: str,
    ckpt_path: str,
    mem_path: str,
    session_id: str,
    update_id: str,
    fid: int,
    vid: int,
    payload_hash: str,
    prop_vec: List[float],
    X_probe: List[List[float]],
    Y_probe: List[List[float]],
    batch_ids: List[int],
    x_query: List[float],
    max_evals: int = 1000,
) -> Dict[str, Any]:
    """Single integrated worker enforcing reservation before verification and
    cross-process serialization across memory, index, and publication journal.
    """
    ledger = RiskBudgetLedger(led_db, session_id=session_id)
    idx_num, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=payload_hash)
    idem_key = f"{session_id}:{update_id}"
    ckpt = Path(ckpt_path)
    mem_p = Path(mem_path)

    pv = np.asarray(prop_vec, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    bids = np.asarray(batch_ids, dtype=np.int64)
    xq = np.asarray(x_query, dtype=np.float64)

    # Serialize load -> verify -> commit -> checkpoint -> journal across OS processes
    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        if mem_p.exists():
            vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
        else:
            vpm = VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64))

        store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        m_old = vpm.mem[fid].copy()
        committed_cand = 0.7 * m_old + 0.3 * pv
        delta_vec = committed_cand - m_old

        dec, wr, ev, bnd = verify_probe_only_interval_bound(
            xq, m_old, delta_vec, Xp, Yp, bids,
            alpha=alpha_j, max_evals=max_evals, tight_bound=True, two_sided_bound=True,
        )
        if dec != "accept":
            return {"update_id": update_id, "decision": dec, "alpha": alpha_j, "evals": ev, "published": False}

        if vid > vpm.max_resolved_vid.get(fid, -1):
            vpm.stage(fid, vid, pv)
            vpm.resolve_versioned(fid, vid, accepted=True, prop=pv, commit_write=True)
            tmp = mem_p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(vpm.save_state()))
            os.replace(tmp, mem_p)

        ver, was_dup = store.publish_batch_idempotent(
            np.array([fid], dtype=np.int64),
            vpm.mem[fid].astype(np.float32)[None, :],
            idempotency_key=idem_key,
            payload_hash=payload_hash,
        )
        if not was_dup:
            store.save_checkpoint(ckpt)

        journal = PublicationJournal(pub_db, session_id=session_id)
        journal.record_once(
            idempotency_key=idem_key,
            doc_id=update_id,
            fid=fid,
            vid=vid,
            version=ver,
            payload_hash=payload_hash,
            record={"idempotency_key": idem_key, "update_id": update_id, "fid": fid, "vid": vid, "ver": ver, "alpha": alpha_j},
        )
        return {"update_id": update_id, "decision": dec, "alpha": alpha_j, "evals": ev, "version": ver, "published": True}


def run_q1_q2_concurrent_writers_and_pipeline() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((8, 4), dtype=np.float32)

    # Q1: Two distinct concurrent OS writers publishing rows 0 and 1
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led_db, pub_db, ckpt, mem = root / "led.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(8, dtype=bool)).save_checkpoint(ckpt)
        rng = np.random.default_rng(118100)
        Xp = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        bids = np.repeat(np.arange(8), 2)
        Yp = 0.80 * Xp + 0.02 * rng.normal(size=Xp.shape)
        xq = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _spawn(i: int) -> subprocess.Popen:
            pv = [1.0, 0.0, 0.0, 0.0] if i == 0 else [0.0, 1.0, 0.0, 0.0]
            xq_i = [1.0, 0.0, 0.0, 0.0] if i == 0 else [0.0, 1.0, 0.0, 0.0]
            args = (
                str(led_db), str(pub_db), str(ckpt), str(mem),
                "s118", f"doc{i}:v1", i, 1, f"h{i}", pv, Xp.tolist(), Yp.tolist(), bids.tolist(), xq_i, 1000,
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            code = f"import json, research_round118 as r; print(json.dumps(r._integrated_worker(*{args!r})))"
            return subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, text=True)

        p0, p1 = _spawn(0), _spawn(1)
        out0 = json.loads(p0.communicate(timeout=30)[0].strip())
        out1 = json.loads(p1.communicate(timeout=30)[0].strip())
        assert p0.returncode == 0 and p1.returncode == 0

        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(mem.read_text()))
        recs = PublicationJournal(pub_db, session_id="s118").list_records()
        vers = sorted(r["ver"] for r in recs)
        q1 = {
            "worker_0": out0,
            "worker_1": out1,
            "index_version": int(st._version),
            "committed_keys": sorted(st._committed_keys),
            "journal_versions": vers,
            "index_row0_0": float(st._Y[0, 0]),
            "index_row1_1": float(st._Y[1, 1]),
            "memory_row0_0": float(mv.mem[0, 0]),
            "memory_row1_1": float(mv.mem[1, 1]),
            "both_survived_distinct_versions": bool(
                st._version == 2
                and sorted(st._committed_keys) == ["s118:doc0:v1", "s118:doc1:v1"]
                and vers == [1, 2]
                and abs(st._Y[0, 0] - 0.3) < 1e-6
                and abs(st._Y[1, 1] - 0.3) < 1e-6
            ),
        }
        print(
            f"  Q1 ver={st._version} keys={q1['committed_keys']} jnl_vers={vers} "
            f"both_ok={q1['both_survived_distinct_versions']}",
            flush=True,
        )

    # Q2: Integrated accept / reject / defer in one worker
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led_db, pub_db, ckpt, mem = root / "led.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(8, dtype=bool)).save_checkpoint(ckpt)
        rng = np.random.default_rng(118200)
        Xp = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
        bids = np.repeat(np.arange(8), 2)
        Yp_good = 0.80 * Xp + 0.02 * rng.normal(size=Xp.shape)
        Yp_bad = 0.05 * Xp + 0.02 * rng.normal(size=Xp.shape)
        r_acc = _integrated_worker(
            str(led_db), str(pub_db), str(ckpt), str(mem), "s118q2", "d0:acc", 0, 1, "ha",
            [1.0, 0.0, 0.0, 0.0], Xp.tolist(), Yp_good.tolist(), bids.tolist(), [1.0, 0.0, 0.0, 0.0], max_evals=1000
        )
        r_rej = _integrated_worker(
            str(led_db), str(pub_db), str(ckpt), str(mem), "s118q2", "d1:rej", 1, 1, "hr",
            [0.0, 1.0, 0.0, 0.0], Xp.tolist(), Yp_bad.tolist(), bids.tolist(), [0.0, 1.0, 0.0, 0.0], max_evals=1000
        )
        r_def = _integrated_worker(
            str(led_db), str(pub_db), str(ckpt), str(mem), "s118q2", "d2:def", 2, 1, "hd",
            [0.0, 0.0, 1.0, 0.0], Xp.tolist(), Yp_good.tolist(), bids.tolist(), [0.0, 0.0, 1.0, 0.0], max_evals=1
        )
        jnl_n = len(PublicationJournal(pub_db, session_id="s118q2").list_records())
        st2 = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        q2 = {
            "accept": r_acc,
            "reject": r_rej,
            "defer": r_def,
            "journal_records": int(jnl_n),
            "index_version": int(st2._version),
            "only_accept_published": bool(jnl_n == 1 and st2._version == 1 and r_acc["published"] and not r_rej["published"] and not r_def["published"]),
        }
        print(
            f"  Q2 acc={r_acc['decision']}/pub={r_acc['published']} rej={r_rej['decision']}/pub={r_rej['published']} "
            f"def={r_def['decision']}/pub={r_def['published']} | jnl={jnl_n} ver={st2._version}",
            flush=True,
        )
    return q1, q2


# ---------------------------------------------------------------------------
# Q3: Two-sided interval bound vs right-only bound (fresh_rotation_116300)
# ---------------------------------------------------------------------------
def run_q3_two_sided_interval_bound() -> Dict[str, Any]:
    X = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    ids = np.arange(7).repeat(sizes)
    X_rows = X[ids]
    g = np.random.default_rng(116301)
    _ = g.normal(size=(500, 7))
    ys = 0.19 * X[:, 0] + 0.04 * g.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes)
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)

    out: Dict[str, Any] = {}
    for two_sided in (False, True):
        t0 = time.perf_counter()
        res = [
            verify_probe_only_interval_bound(
                x, m, d, X_rows, y[ids, None], ids, max_evals=1000, tight_bound=True, two_sided_bound=two_sided
            )
            for y in ys
        ]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        evs = [r[2] for r in res]
        key = "two_sided" if two_sided else "right_only"
        out[key] = {
            "accept": int(sum(r[0] == "accept" for r in res)),
            "reject": int(sum(r[0] == "reject" for r in res)),
            "defer": int(sum(r[0] == "defer" for r in res)),
            "total_evals": int(sum(evs)),
            "evals_median": float(np.median(evs)),
            "evals_p95": float(np.percentile(evs, 95)),
            "sample_345_evals": int(res[345][2]),
            "sample_345_bound": float(res[345][3]),
            "wall_500_ms": float(dt_ms),
        }
        print(
            f"  Q3 {key:10s} | acc={out[key]['accept']} tot_ev={out[key]['total_evals']} "
            f"p95_ev={out[key]['evals_p95']:.1f} s345={out[key]['sample_345_evals']} wall={dt_ms:.1f}ms",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Directional INT4 shortlist error bound on all 567 held-out docs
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


def run_q4_directional_int4_shortlist() -> Dict[str, Any]:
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
    ev_texts = [s for r, s in rows if r not in fit_reps]
    q_texts = ev_texts[:160]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    docs_fp32 = np.asarray(
        model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    packed4, scale4 = _pack_int4(docs_fp32)
    z = _norm_rows(_unpack_int4(packed4, scale4)).astype(np.float64)
    d64 = docs_fp32.astype(np.float64)
    # Isotropic bound (Round 117)
    iso_err = np.nextafter(np.linalg.norm(d64 - z, axis=1), np.inf)
    # Directional decomposition d = c*z + e, e _|_ z (Round 118)
    c_coef = np.sum(z * d64, axis=1)
    e_norm = np.linalg.norm(d64 - c_coef[:, None] * z, axis=1)
    cushion = 5e-5

    out: Dict[str, Any] = {
        "n_candidates": len(ev_texts),
        "n_queries_per_prefix": len(q_texts),
        "total_iso_checks": 0,
        "total_dir_checks": 0,
        "prefixes": {},
    }

    for frac in (0.3, 0.6, 0.9):
        q_trunc = [t[: max(20, int(frac * len(t)))] for t in q_texts]
        Q = np.asarray(
            model.encode(q_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float64,
        )
        s_fp32 = Q @ d64.T
        s_z = Q @ z.T
        fp32_top1 = np.argmax(s_fp32, axis=1)
        q_norm_sq = np.sum(Q * Q, axis=1)

        def _eval_bound(mode: str) -> Dict[str, Any]:
            t0 = time.perf_counter()
            checks: List[int] = []
            agree = 0
            gold = 0
            for i in range(len(q_texts)):
                s_i = s_z[i]
                if mode == "iso":
                    upper = s_i + iso_err
                else:
                    perp = np.sqrt(np.maximum(0.0, q_norm_sq[i] - s_i * s_i))
                    upper = c_coef * s_i + e_norm * perp + cushion
                order = np.argsort(-upper)
                best_sc = -1e9
                best_idx = -1
                ch = 0
                for j in order:
                    if upper[j] < best_sc:
                        break
                    sc = float(np.dot(d64[j], Q[i]))
                    ch += 1
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = int(j)
                checks.append(ch)
                agree += int(best_idx == fp32_top1[i])
                gold += int(best_idx == i)
            return {
                "fp32_agreement": agree,
                "gold_top1": gold,
                "total_checks": int(sum(checks)),
                "mean_checks": float(np.mean(checks)),
                "p95_checks": float(np.percentile(checks, 95)),
                "max_checks": int(np.max(checks)),
                "batch_ms": float((time.perf_counter() - t0) * 1000.0),
            }

        r_iso = _eval_bound("iso")
        r_dir = _eval_bound("dir")
        out["total_iso_checks"] += r_iso["total_checks"]
        out["total_dir_checks"] += r_dir["total_checks"]
        out["prefixes"][f"{int(round(frac * 100))}pct"] = {"isotropic": r_iso, "directional": r_dir}
        print(
            f"  Q4 pfx={frac:.1f} | iso={r_iso['total_checks']} (mean={r_iso['mean_checks']:.2f} max={r_iso['max_checks']}) "
            f"| dir={r_dir['total_checks']} (mean={r_dir['mean_checks']:.2f} max={r_dir['max_checks']}) "
            f"| agree={r_dir['fp32_agreement']}/160",
            flush=True,
        )
    out["pct_reduction"] = float(100.0 * (1.0 - out["total_dir_checks"] / out["total_iso_checks"]))
    print(f"  Q4 total checks: iso={out['total_iso_checks']} -> dir={out['total_dir_checks']} ({out['pct_reduction']:.1f}% fewer)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Periodic hypothesis bank + adaptive Hedge mixture across 4 regimes
# ---------------------------------------------------------------------------
def run_q5_periodic_adaptive_mixture() -> Dict[str, Any]:
    periods_grid = np.repeat(np.arange(100, 901, 40), 32)
    phases_grid = np.tile(np.arange(32) / 32.0, len(periods_grid) // 32)
    times = np.arange(1200)[:, None]
    H = (((times / periods_grid + 2.0 * phases_grid) // 1) % 2 == 0).astype(np.float64)
    out: Dict[str, Any] = {}

    for regime in ("original", "unseen", "reset", "irregular"):
        g = np.random.default_rng(118500)
        vals = []
        for _ in range(60):
            ph = g.integers(0, 1000, 4)
            p_true = np.array([150, 750, 150, 750]) if regime != "unseen" else np.array([215, 485, 215, 485])
            y = ((times + ph) // p_true) % 2 == 0
            if regime == "reset":
                y[600:] = ~y[600:]
            elif regime == "irregular":
                y = np.logical_xor.accumulate(g.random((1200, 4)) < 1.0 / p_true, axis=0)
            weights = np.ones((4, H.shape[1]), dtype=np.float64)
            # Adaptive Hedge log-weights over [neutral, decay, periodic] per fact
            log_m = np.zeros((4, 3), dtype=np.float64)
            last: Dict[int, Tuple[int, float]] = {}
            pending: Dict[int, List[Tuple[int, int, float, np.ndarray]]] = {}
            sums = np.zeros((4, 5), dtype=np.float64)
            cnt = np.zeros((4, 1), dtype=np.float64)

            for t in range(1200):
                for f, issued, obs, saved_preds in pending.pop(t, []):
                    weights[f] *= np.where(H[issued] == obs, 0.9, 0.1)
                    weights[f] /= np.sum(weights[f])
                    losses_exp = (saved_preds - obs) ** 2
                    log_m[f] = 0.95 * log_m[f] - 4.0 * losses_exp
                    log_m[f] -= np.max(log_m[f])
                    if f not in last or last[f][0] < issued:
                        last[f] = (issued, obs)
                f = int(g.choice(4, p=[0.4, 0.4, 0.1, 0.1]))
                truth = float(y[t, f])
                obs = truth if g.random() > 0.10 else (1.0 - truth)
                stamp, label = last.get(f, (t, 0.5))
                decay = 0.5 + (label - 0.5) * math.exp(-(t - stamp) / 250.0)
                prob = float(weights[f] @ H[t] / np.sum(weights[f]))
                p_exp = np.array([0.5, decay, prob], dtype=np.float64)
                w_m = np.exp(log_m[f])
                w_m /= np.sum(w_m)
                hedge = float(np.dot(w_m, p_exp))
                if t >= 100:
                    sums[f] += (np.array([0.5, decay, prob, 0.5 * (prob + decay), hedge]) - truth) ** 2
                    cnt[f] += 1.0
                if g.random() < 0.25:
                    pending.setdefault(t + int(g.choice([20, 80, 180])), []).append((f, t, obs, p_exp))
            vals.append(sums / cnt)
        mu = np.mean(np.array(vals), axis=0)
        out[regime] = {
            nm: {
                "neutral": float(mu[i, 0]),
                "decay": float(mu[i, 1]),
                "periodic": float(mu[i, 2]),
                "half_blend": float(mu[i, 3]),
                "adaptive_hedge": float(mu[i, 4]),
            }
            for i, nm in enumerate(("hot_fast", "hot_slow", "rare_fast", "rare_slow"))
        }
        print(
            f"  Q5 {regime:9s} | hot_slow: d={mu[1,1]:.5f} p={mu[1,2]:.5f} hedge={mu[1,4]:.5f} "
            f"| hot_fast: d={mu[0,1]:.5f} p={mu[0,2]:.5f} hedge={mu[0,4]:.5f}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1, q2 = run_q1_q2_concurrent_writers_and_pipeline()
    payload = {
        "protocol": "research_round118_review_027074e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_concurrent_distinct_writers": q1,
        "Q2_integrated_pipeline": q2,
        "Q3_two_sided_interval_bound": run_q3_two_sided_interval_bound(),
        "Q4_directional_int4_shortlist": run_q4_directional_int4_shortlist(),
        "Q5_periodic_adaptive_mixture": run_q5_periodic_adaptive_mixture(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
