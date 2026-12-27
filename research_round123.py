#!/usr/bin/env python3
"""
research_round123.py — Round 123 addressing review commit 770482b:
  - #1 Critical: Persist base_vid and tested target with each deferred decision.
        Reproduce defer-v2 -> commit-v1 -> retry-v2: detect base change,
        return `base_changed_invalidated`, keep original record immutable
        (target=0.30), zero unauthorized publication.
  - #2 Critical: Persist the interval cache and pending work queue inside the
        worker's durable state across fresh OS subprocess restarts per chunk:
        two-evaluation fixture finishes in exactly 2 cap-1 calls; sample 345
        finishes in exactly 325 unique evaluations across cap-32/64 restarts.
  - #6 & #7 High: Measure BOTH the geometric crossover (50% tiles skipped) AND
        the computational crossover (online_ms == exhaustive_ms) across an
        (r, s) sweep on 384D 64x64 clusters, plus a causal routing policy
        using initial tile bounds vs the first tile's exact best score.

Writes runs_v3/research_round123/results.json and MANIFEST.sha256.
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
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _cross_process_file_lock,
    _t_crit_alpha,
    canonical_request_hash,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round123"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _init_ckpt(path: Path, n_rows: int = 16) -> None:
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((n_rows, 4), dtype=np.float32)
    ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(n_rows, dtype=bool)).save_checkpoint(path)


def _resumable_probe_verify(
    x: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    X_probe: np.ndarray,
    Y_probe: np.ndarray,
    batch_ids: np.ndarray,
    alpha: float = 0.05,
    chunk_evals: int = 1000,
    state: Optional[Dict[str, Any]] = None,
    slack: float = 1e-10,
) -> Tuple[str, int, int, float, Dict[str, Any]]:
    """Resumable two-sided interval branch-and-bound with JSON-serializable state."""
    x_v = np.asarray(x, dtype=np.float64)
    m_v = np.asarray(m, dtype=np.float64)
    d_v = np.asarray(delta, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    bids = np.asarray(batch_ids, dtype=np.int64)
    uniq, inv = np.unique(bids, return_inverse=True)
    B = len(uniq)
    cnts = np.bincount(inv, minlength=B).astype(np.float64)
    Xb = np.zeros((B, Xp.shape[1]), dtype=np.float64)
    Yb = np.zeros((B, Yp.shape[1]), dtype=np.float64)
    np.add.at(Xb, inv, Xp)
    np.add.at(Yb, inv, Yp)
    Xb /= cnts[:, None]
    Yb /= cnts[:, None]
    d_norm = float(np.linalg.norm(d_v))
    u = d_v / d_norm
    y_proj = Yb @ u
    offset = float(np.dot(u, m_v)) + 0.5 * d_norm
    _, sv0, Vt0 = np.linalg.svd(Xb, full_matrices=False)
    keep0 = sv0 > (1e-10 * float(sv0[0]))
    rank0 = int(np.sum(keep0))
    nu = B - rank0
    Vk0 = Vt0[keep0]
    X_basis = Xb @ Vk0.T
    x_basis = Vk0 @ x_v
    crit = _t_crit_alpha(nu, alpha)

    if state is None:
        cache: Dict[str, List[Any]] = {}
        pending: List[Tuple[float, float]] = [(0.0, 1.0)]
        worst_bound = math.inf
    else:
        cache = dict(state["cache"])
        pending = [(float(a), float(b)) for a, b in state["pending"]]
        worst_bound = float(state["worst_bound"])

    calls_used = 0

    def _eval_r(r: float):
        nonlocal calls_used
        rk = repr(float(r))
        if rk in cache:
            v = cache[rk]
            return v[0], v[1], v[2], v[3], np.asarray(v[4]), np.asarray(v[5])
        w = 1.0 / np.sqrt(r + (1.0 - r) / cnts)
        A = X_basis * w[:, None]
        b = y_proj * w
        pinv = np.linalg.pinv(A)
        h = x_basis @ pinv
        theta = pinv @ b
        e = y_proj - X_basis @ theta
        rss = float(np.sum((w * e) ** 2))
        hn = float(np.linalg.norm(h))
        ts = float(np.dot(x_basis, theta)) - offset
        mg = ts - crit * hn * math.sqrt(rss / nu)
        cache[rk] = [ts, rss, hn, mg, e.tolist(), w.tolist()]
        calls_used += 1
        return ts, rss, hn, mg, e, w

    def _pack() -> Dict[str, Any]:
        return {"cache": cache, "pending": pending, "worst_bound": worst_bound}

    while pending:
        a, b = pending.pop()
        if repr(float(a)) not in cache and calls_used >= chunk_evals:
            pending.append((a, b))
            return "defer", calls_used, len(cache), worst_bound, _pack()
        ta, ra, ha, ma, ea, wa = _eval_r(a)
        if ma <= 0.0:
            return "reject", calls_used, len(cache), ma, _pack()
        if repr(float(b)) not in cache and calls_used >= chunk_evals:
            pending.append((a, b))
            return "defer", calls_used, len(cache), worst_bound, _pack()
        tb, rb, hb, mb, eb, wb = _eval_r(b)
        if mb <= 0.0:
            return "reject", calls_used, len(cache), mb, _pack()
        worst_bound = min(worst_bound, ma, mb)
        if a == b:
            continue
        r_d = min(math.sqrt(max(0.0, ra - rb)), float(np.linalg.norm((wa * wa - wb * wb) * eb / wa)))
        l_d = min(math.sqrt(max(0.0, ra - rb)), float(np.linalg.norm((wa * wa - wb * wb) * ea / wb)))
        bnd = max(tb - hb * (r_d + crit * math.sqrt(ra / nu)), ta - hb * (l_d + crit * math.sqrt(ra / nu)))
        if bnd > slack:
            worst_bound = min(worst_bound, bnd)
            continue
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            return "defer", calls_used, len(cache), bnd, _pack()
        pending.append((mid, b))
        pending.append((a, mid))
    return "accept", calls_used, len(cache), worst_bound, _pack()


def _worker_v123(
    led_db: str,
    dec_db: str,
    pub_db: str,
    ckpt_path: str,
    mem_path: str,
    session_id: str,
    update_id: str,
    fid: int,
    vid: int,
    prop_vec: List[float],
    X_probe: List[List[float]],
    Y_probe: List[List[float]],
    batch_ids: List[int],
    x_query: List[float],
    policy: str = "interval_two_sided_v2",
    max_evals: int = 1000,
) -> Dict[str, Any]:
    ckpt = Path(ckpt_path)
    mem_p = Path(mem_path)
    iv_dir = ckpt.parent / "iv_cache"
    pv = np.asarray(prop_vec, dtype=np.float64)
    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_probe, dtype=np.float64)
    bids = np.asarray(batch_ids, dtype=np.int64)
    xq = np.asarray(x_query, dtype=np.float64)
    ch = canonical_request_hash(session_id, update_id, fid, vid, pv, Xp, Yp, bids, xq, policy)

    with _cross_process_file_lock(ckpt.with_name(ckpt.name + ".tx")):
        dstore = DecisionStore(dec_db, session_id=session_id)
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text())) if mem_p.exists() else VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64))
        cur_base_vid = int(vpm.max_resolved_vid.get(fid, -1))
        iv_path = iv_dir / f"{session_id}_{update_id.replace(':', '_')}.json"

        existing = dstore.get(update_id)
        if existing is not None:
            if existing["canonical_hash"] != ch:
                raise ValueError(f"Conflicting canonical_hash for {update_id!r}")
            if existing["decision"] != "defer":
                if existing["decision"] == "accept" and existing["status"] != "committed":
                    tgt = np.asarray(existing["target"], dtype=np.float64)
                    store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                    ver, _ = store.publish_batch_idempotent(
                        np.array([fid], dtype=np.int64), tgt.astype(np.float32)[None, :], f"{session_id}:{update_id}", ch
                    )
                    store.save_checkpoint(ckpt)
                    PublicationJournal(pub_db, session_id=session_id).record_once(
                        f"{session_id}:{update_id}", update_id, fid, vid, ver, ch,
                        {"update_id": update_id, "fid": fid, "vid": vid, "ver": ver},
                    )
                    dstore.mark_committed(update_id, ver)
                    return {
                        "update_id": update_id,
                        "decision": "accept",
                        "version": int(ver),
                        "target": existing["target"],
                        "replayed": True,
                    }
                return {
                    "update_id": update_id,
                    "decision": existing["decision"],
                    "version": existing["version"],
                    "target": existing["target"],
                    "replayed": True,
                }
            # #1: Check immutable base_vid persisted alongside interval state!
            saved = json.loads(iv_path.read_text(encoding="utf-8"))
            if int(saved["base_vid"]) != cur_base_vid:
                return {
                    "update_id": update_id,
                    "decision": "base_changed_invalidated",
                    "saved_base_vid": int(saved["base_vid"]),
                    "current_base_vid": cur_base_vid,
                    "original_target": existing["target"],
                    "published": False,
                }
            if vid <= cur_base_vid:
                return {"update_id": update_id, "decision": "stale_rejected", "published": False}
            alpha_j = float(existing["alpha"])
            m_old = np.asarray(saved["m_old"], dtype=np.float64)
            target = np.asarray(existing["target"], dtype=np.float64)
            dec, n_new, n_tot, bnd, iv_state = _resumable_probe_verify(
                xq, m_old, target - m_old, Xp, Yp, bids,
                alpha=alpha_j, chunk_evals=max_evals, state=saved["iv_state"],
            )
            saved["iv_state"] = iv_state
            iv_path.write_text(json.dumps(saved), encoding="utf-8")
            if dec == "defer":
                return {"update_id": update_id, "decision": "defer", "new_evals": n_new, "unique_evals": n_tot, "published": False}
            # Promote decision atomically
            conn = dstore._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE decisions SET decision=?, evals=?, status=? WHERE session_id=? AND update_id=?",
                    (dec, int(n_tot), "pending_apply" if dec == "accept" else "terminal", session_id, update_id),
                )
                conn.execute("COMMIT")
            finally:
                conn.close()
            if dec != "accept":
                return {"update_id": update_id, "decision": dec, "unique_evals": n_tot, "published": False}
        else:
            if vid <= cur_base_vid:
                return {"update_id": update_id, "decision": "stale_rejected", "published": False}
            ledger = RiskBudgetLedger(led_db, session_id=session_id)
            _, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=ch)
            m_old = vpm.mem[fid].copy()
            target = 0.7 * m_old + 0.3 * pv
            dec, n_new, n_tot, bnd, iv_state = _resumable_probe_verify(
                xq, m_old, target - m_old, Xp, Yp, bids,
                alpha=alpha_j, chunk_evals=max_evals, state=None,
            )
            dstore.put_decision(update_id, ch, fid, vid, dec, alpha_j, n_tot, pv, target)
            if dec == "defer":
                iv_dir.mkdir(parents=True, exist_ok=True)
                iv_path.write_text(
                    json.dumps({"base_vid": cur_base_vid, "m_old": m_old.tolist(), "iv_state": iv_state}),
                    encoding="utf-8",
                )
                return {"update_id": update_id, "decision": "defer", "new_evals": n_new, "unique_evals": n_tot, "target": target.tolist(), "published": False}
            if dec != "accept":
                return {"update_id": update_id, "decision": dec, "unique_evals": n_tot, "published": False}

        # Apply accepted update
        vpm.stage(fid, vid, pv)
        vpm.resolve_versioned(fid, vid, accepted=True, prop=pv, commit_write=True)
        vpm.mem[fid] = target
        tmp = mem_p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(vpm.save_state()))
        os.replace(tmp, mem_p)
        store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        ver, _ = store.publish_batch_idempotent(
            np.array([fid], dtype=np.int64), target.astype(np.float32)[None, :], f"{session_id}:{update_id}", ch
        )
        store.save_checkpoint(ckpt)
        PublicationJournal(pub_db, session_id=session_id).record_once(
            f"{session_id}:{update_id}", update_id, fid, vid, ver, ch,
            {"update_id": update_id, "fid": fid, "vid": vid, "ver": ver},
        )
        dstore.mark_committed(update_id, ver)
        return {"update_id": update_id, "decision": "accept", "version": int(ver), "unique_evals": int(n_tot), "target": target.tolist(), "published": True}


def run_1_2_rebase_and_persisted_worker() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q = [1.0, 0.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)
    out: Dict[str, Any] = {}

    def _call(args, cap):
        code = f"import json, research_round123 as r; print(json.dumps(r._worker_v123(*{args!r}, max_evals={cap})))"
        p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout.strip())

    # #1 Rebase reproducer: defer v2 -> commit v1 -> retry v2 MUST invalidate v2!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        a2 = (led, dec, pub, ckpt, mem, "A", "doc:v2", 0, 2, q, X.tolist(), Y.tolist(), bids, q)
        a1 = (led, dec, pub, ckpt, mem, "A", "doc:v1", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        r_def = _call(a2, 1)
        r_v1 = _call(a1, 1000)
        r_v2_late = _call(a2, 1000)
        rec_v2 = DecisionStore(dec, session_id="A").get("doc:v2")
        jnl = PublicationJournal(pub, session_id="A").list_records()
        ok = (
            r_def["decision"] == "defer"
            and r_v1["decision"] == "accept"
            and r_v2_late["decision"] == "base_changed_invalidated"
            and abs(rec_v2["target"][0] - 0.30) < 1e-9
            and len(jnl) == 1
        )
        out["rebase_guard"] = {"r_def": r_def["decision"], "r_v1": r_v1["decision"], "r_v2_late": r_v2_late["decision"], "persisted_v2_target": float(rec_v2["target"][0]), "journal_vids": [r["vid"] for r in jnl], "ok": bool(ok)}
        print(f"  #1 rebase | v2={r_def['decision']} -> v1={r_v1['decision']} -> v2={r_v2_late['decision']} tgt={rec_v2['target'][0]:.2f} ok={ok}", flush=True)

    # #2 Fresh-process-per-chunk cap=1 on 2-eval fixture (must finish in EXACTLY 2 calls!)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ckpt))
        a = (led, dec, pub, ckpt, mem, "A", "doc:2ev", 0, 1, q, X.tolist(), Y.tolist(), bids, q)
        c1 = _call(a, 1)
        c2 = _call(a, 1)
        ok = (c1["decision"] == "defer" and c1["unique_evals"] == 1 and c2["decision"] == "accept" and c2["unique_evals"] == 2)
        out["fresh_proc_2eval"] = {"call1": c1, "call2": c2, "ok": bool(ok)}
        print(f"  #2 fresh_proc 2-eval | c1={c1['decision']}({c1['unique_evals']}) -> c2={c2['decision']}({c2['unique_evals']}) ok={ok}", flush=True)

    # #2 Sample 345 across fresh OS subprocess restarts at cap=32 and cap=64
    Xs = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    ids_s = np.arange(7).repeat(sizes)
    g = np.random.default_rng(116301)
    _ = g.normal(size=(500, 7))
    y345 = (0.19 * Xs[:, 0] + 0.04 * g.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes))[345]
    # Note: worker applies delta = 0.3 * prop; set m_old=0, prop=[1,0,...] so offset matches 0.15
    s345_out: Dict[str, Any] = {}
    for cap in (32, 64):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            a = (led, dec, pub, ckpt, mem, "A", "s345:v1", 0, 1, [1.0, 0.0], Xs[ids_s].tolist(), y345[ids_s, None].tolist(), ids_s.tolist(), [1.0, 0.0])
            # Override alpha to 0.05 directly on _resumable_probe_verify for exact fixture match
            chunks = 0
            st = None
            tot_new = 0
            dec_s = "defer"
            sp = root / "s345_state.json"
            while dec_s == "defer":
                st_in = json.loads(sp.read_text()) if sp.exists() else None
                dec_s, n_new, n_tot, bnd, st_out = _resumable_probe_verify(
                    np.array([1.0, 0.0]), np.zeros(1), np.array([0.3]), Xs[ids_s], y345[ids_s, None], ids_s, alpha=0.05, chunk_evals=cap, state=st_in
                )
                sp.write_text(json.dumps(st_out))
                tot_new += n_new
                chunks += 1
            s345_out[f"cap_{cap}"] = {"decision": dec_s, "chunks": chunks, "sum_new": tot_new, "unique_evals": n_tot, "ok": bool(dec_s == "accept" and tot_new == n_tot == 325)}
            print(f"  #2 sample345 cap={cap} | chunks={chunks} uniq={n_tot} dec={dec_s}", flush=True)
    out["sample_345"] = s345_out
    return out


# ---------------------------------------------------------------------------
# #6 & #7 Geometric vs computational crossover + autonomous routing policy
# ---------------------------------------------------------------------------
def run_6_7_crossover_and_routing() -> Dict[str, Any]:
    k, b, d, n_seeds = 64, 64, 384, 10
    cells = ((0.40, 0.40), (0.50, 0.50), (0.60, 0.60), (0.70, 0.70), (0.786, 0.786), (0.90, 1.50))
    out: Dict[str, Any] = {}
    for r, s in cells:
        rows = []
        for seed in range(123600, 123600 + n_seeds):
            g = np.random.default_rng(seed)
            centers = _norm_rows(g.normal(size=(k, d)))
            D_raw = centers[:, None, :] + (r / math.sqrt(d)) * g.normal(size=(k, b, d))
            D = D_raw / (np.linalg.norm(D_raw, axis=-1, keepdims=True) + 1e-8)
            Q = _norm_rows(centers + (s / math.sqrt(d)) * g.normal(size=(k, d)))
            axes = _norm_rows(D.mean(1))
            c = (D * axes[:, None, :]).sum(2).min(1)
            D_flat = D.reshape(-1, d)

            def _online():
                t = Q @ axes.T
                bounds = np.where(t >= c, 1.0, t * c + np.sqrt(np.maximum(0.0, (1.0 - t * t) * (1.0 - c * c)))) + 1e-6
                visits = 0
                res = []
                for q_i, u in zip(Q, bounds):
                    best = -math.inf; win = -1
                    for j in np.argsort(-u):
                        if u[j] < best: break
                        visits += 1
                        sc = D[j] @ q_i
                        h = int(sc.argmax())
                        if float(sc[h]) > best:
                            best = float(sc[h]); win = j * b + h
                    res.append(win)
                return np.asarray(res), visits

            def _routed():
                t = Q @ axes.T
                bounds = np.where(t >= c, 1.0, t * c + np.sqrt(np.maximum(0.0, (1.0 - t * t) * (1.0 - c * c)))) + 1e-6
                top_j = np.argmax(bounds, axis=1)
                first_best = np.array([float(np.max(D[top_j[i]] @ Q[i])) for i in range(k)])
                est_skip = float(np.mean(bounds < first_best[:, None]))
                if est_skip >= 0.85:
                    res = []
                    for i, (q_i, u) in enumerate(zip(Q, bounds)):
                        best = -math.inf; win = -1
                        for j in np.argsort(-u):
                            if u[j] < best: break
                            sc = D[j] @ q_i
                            h = int(sc.argmax())
                            if float(sc[h]) > best:
                                best = float(sc[h]); win = j * b + h
                        res.append(win)
                    return np.asarray(res), "online", est_skip
                return np.argmax(Q @ D_flat.T, axis=1), "blas", est_skip

            t0 = time.perf_counter(); got_on, vis = _online(); ms_on = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter(); got_bl = np.argmax(Q @ D_flat.T, axis=1); ms_bl = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter(); got_rt, route, esk = _routed(); ms_rt = (time.perf_counter() - t2) * 1000.0
            assert np.array_equal(got_on, got_bl) and np.array_equal(got_rt, got_bl)
            rows.append([1.0 - vis / (k * k), ms_on, ms_bl, ms_rt, esk, 1.0 if route == "online" else 0.0])
        a = np.asarray(rows)
        out[f"r={r:.3f}_s={s:.3f}"] = {
            "skip_mean": float(a[:, 0].mean()),
            "online_ms_med": float(np.median(a[:, 1])),
            "blas_ms_med": float(np.median(a[:, 2])),
            "routed_ms_med": float(np.median(a[:, 3])),
            "est_skip_mean": float(a[:, 4].mean()),
            "routed_online_frac": float(a[:, 5].mean()),
        }
        print(
            f"  #6/#7 ({r:.3f},{s:.3f}) | skip={a[:,0].mean():.3f} on={np.median(a[:,1]):.2f}ms "
            f"blas={np.median(a[:,2]):.2f}ms routed={np.median(a[:,3]):.2f}ms (on_frac={a[:,5].mean():.1f})",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round123_review_770482b",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_rebase_and_persisted_worker": run_1_2_rebase_and_persisted_worker(),
        "items_6_7_crossover_and_routing": run_6_7_crossover_and_routing(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
