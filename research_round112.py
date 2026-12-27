#!/usr/bin/env python3
"""
research_round112.py — Round 112 addressing review commit 75620ee:
  - Q1 (Critical): Enforce reserved `alpha_j` directly inside
        `verify_write_with_coverage(..., alpha=alpha_j)` on a mixture of
        genuinely stale and correct docs; persist ledger + index + provisional
        memory across midstream restart and verify EXACT parity with an
        uninterrupted twin replay (including ACCEPTED publications!).
  - Q2 (Critical): REAL `all-MiniLM-L6-v2` (384D, local cache only, zero
        `datasets` dependency!) encoding distinct paragraphs from `docs/*.md`.
        Strict document split before PCA/adapter fit. Compares normalized
        adapter output vs identity, shrinkage (`0.7 * orig`), and shuffled
        targets on cosine similarity, MSE, and retrieval rank.
  - Q3 (High): When assuming rho=1.0 is unsafe: sweep BOTH unequal layouts
        (`singleton_target_vs_6x8` and `8rep_target_vs_singles`) across
        true rho in {0.0, 0.5, 0.9} comparing rho=0.0, rho=1.0, and
        range-minimax (must accept at BOTH rho=0.0 and rho=1.0!).
  - Q4 (High): Monotonic issue-time watermark for out-of-order irregular
        delays U[20, 180] with decay_250 & neutral in the expert pool.
  - Q5 (High): Isolate SVD latency across OPENBLAS_NUM_THREADS in
        {1, 2, 4, default} in fresh subprocesses at d in {384, 768}.

Writes runs_v3/research_round112/results.json and MANIFEST.sha256.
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
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round112"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Risk-budget-enforced E2E pipeline with ACCEPTED writes + restart parity
# ---------------------------------------------------------------------------
def _run_e2e_twin(do_restart: bool, td: str) -> Dict[str, Any]:
    d, n_docs, n_steps = 16, 16, 24
    g = np.random.default_rng(112100)
    D_true, _ = np.linalg.qr(g.normal(size=(d, d)))
    doc_X = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
    Y_true = (doc_X @ D_true.T).astype(np.float32)
    # Half the docs start DELIBERATELY STALE (negated!) so valid writes improve them dramatically
    Y_init = Y_true.copy()
    Y_init[:8] = -Y_true[:8]
    mig = RollingIndexMigrator().fit(doc_X, Y_true, n_probe_q=8)

    db = Path(td) / ("led_r.db" if do_restart else "led_c.db")
    ckpt = Path(td) / ("idx_r.npz" if do_restart else "idx_c.npz")
    pm_p = Path(td) / ("pm_r.json" if do_restart else "pm_c.json")
    ledger = RiskBudgetLedger(db, session_id="r112", total_budget=0.05)
    pm = VersionedProvisionalMemoryV2(Y_init.astype(np.float64))
    store = ImmutableIndexStoreV2(mig, Y_init, mig.project_docs(doc_X), np.ones(n_docs, dtype=bool))
    decisions: List[bool] = []
    admitted = 0; rejected = 0

    for t in range(n_steps):
        fid = t % n_docs
        x_f = doc_X[fid].astype(np.float64)
        y_f = Y_true[fid].astype(np.float64)
        # Same-document proposal from noisy current mapping
        prop = y_f + 0.01 * g.normal(size=d) / math.sqrt(d)
        pm.stage(fid, 2 * t + 1, prop)
        _, cands = pm.read(fid)
        Xv = _norm_rows(g.normal(size=(40, d)))
        Yv = Xv @ D_true.T + 0.01 * g.normal(size=(40, d)) / math.sqrt(d)
        m_f = pm.mem[fid]
        delta = 0.3 * (prop - m_f)
        ph = hashlib.sha256(delta.tobytes() + str(store._version).encode()).hexdigest()[:24]
        _, alpha_j = ledger.reserve(f"dec-{t}", split_k=1, payload_hash=ph)
        # ACTUALLY ENFORCE reserved alpha_j inside the gate!
        ok, _, _, _ = verify_write_with_coverage(x_f, m_f, delta, Xv, Yv, mode="directional", alpha=alpha_j)
        decisions.append(bool(ok))
        pm.resolve_versioned(fid, 2 * t + 2, ok, prop, saved_cands=cands, indep_target=y_f)
        if ok:
            admitted += 1
            store.publish_batch(np.array([fid]), pm.mem[fid].astype(np.float32).reshape(1, d))
        else:
            rejected += 1
        if do_restart and t == 11:
            store.save_checkpoint(ckpt)
            pm_p.write_text(json.dumps(pm.save_state()))
            store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            pm = VersionedProvisionalMemoryV2.load_state(json.loads(pm_p.read_text()))
            ledger = RiskBudgetLedger(db, session_id="r112", total_budget=0.05)

    return {
        "admitted": admitted,
        "rejected": rejected,
        "decisions": decisions,
        "store_version": int(store._version),
        "final_Y": store._Y.copy(),
        "spent": float(ledger.total_spent),
    }


def run_q1_enforced_budget_e2e() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        cont = _run_e2e_twin(False, td)
        rest = _run_e2e_twin(True, td)
    exact_match = (
        cont["decisions"] == rest["decisions"]
        and cont["store_version"] == rest["store_version"]
        and bool(np.array_equal(cont["final_Y"], rest["final_Y"]))
        and math.isclose(cont["spent"], rest["spent"], abs_tol=1e-15)
    )
    res = {
        "admitted": cont["admitted"],
        "rejected": cont["rejected"],
        "store_version": cont["store_version"],
        "total_spent": cont["spent"],
        "restart_exact_match": exact_match,
    }
    print(
        f"  Q1 adm={cont['admitted']} rej={cont['rejected']} ver={cont['store_version']} "
        f"| spent={cont['spent']:.6f} | restart_exact_match={exact_match}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Q2: REAL 384D embeddings (all-MiniLM-L6-v2 on repo docs/*.md, NO datasets!)
# ---------------------------------------------------------------------------
def run_q2_real_embeddings_vs_shrinkage() -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    paras: List[str] = []
    for p in sorted((REPO_ROOT / "docs").glob("research-round*.md")):
        for block in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            s = " ".join(block.strip().split())
            if 90 <= len(s) <= 500:
                paras.append(s)
    # Deduplicate preserving order
    seen = set(); uniq = []
    for s in paras:
        if s not in seen:
            seen.add(s); uniq.append(s)
    texts = uniq[:256]
    # Real paired view: first 60% of each paragraph vs full paragraph
    texts_trunc = [t[: max(45, int(0.6 * len(t)))] for t in texts]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    E_full = np.asarray(model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    E_trunc = np.asarray(model.encode(texts_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

    # Strict document split: first half fit PCA + adapter, second half held out!
    n_fit = len(texts) // 2
    mu = np.mean(E_full[:n_fit], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(E_full[:n_fit] - mu, full_matrices=False)
    P32 = Vt[:32].T
    Xf = _norm_rows(E_trunc[:n_fit] @ P32)
    Yf = _norm_rows(E_full[:n_fit] @ P32)
    Xe = _norm_rows(E_trunc[n_fit:] @ P32)
    Ye = _norm_rows(E_full[n_fit:] @ P32)
    D_hat = np.linalg.lstsq(Xf, Yf, rcond=None)[0].T
    op_norm = float(np.linalg.svd(D_hat, compute_uv=False)[0])

    Y_pred = Xe @ D_hat.T
    Y_pred_norm = _norm_rows(Y_pred)
    Y_shrink = 0.7 * Xe
    rng = np.random.default_rng(112200)
    Y_shuf = Ye[rng.permutation(len(Ye))]

    def _metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
        mse = float(np.mean(np.sum((pred - truth) ** 2, axis=1)))
        p_n = _norm_rows(pred)
        cos = float(np.mean(np.sum(p_n * truth, axis=1)))
        imp = int(np.sum(np.sum((pred - truth) ** 2, axis=1) < np.sum((Xe - truth) ** 2, axis=1)))
        # Retrieval rank of true document among all held-out docs
        sims = p_n @ truth.T
        ranks = [int(np.sum(sims[i] > sims[i, i])) + 1 for i in range(len(truth))]
        return {"mean_mse": mse, "mean_cos": cos, "improved_vs_orig": imp, "mean_rank": float(np.mean(ranks))}

    res = {
        "source": "docs/research-round*.md + sentence-transformers/all-MiniLM-L6-v2 (offline, 384D)",
        "n_unique_docs": len(texts),
        "n_fit": n_fit,
        "n_eval": len(texts) - n_fit,
        "input_pair_cos_384d": float(np.mean(np.sum(E_trunc * E_full, axis=1))),
        "adapter_op_norm_32d": op_norm,
        "original": _metrics(Xe, Ye),
        "shrink_0.7": _metrics(Y_shrink, Ye),
        "adapter_raw": _metrics(Y_pred, Ye),
        "adapter_norm": _metrics(Y_pred_norm, Ye),
        "shuffled_null": _metrics(Y_shuf, Ye),
    }
    print(
        f"  Q2 REAL 384D (n={len(texts)}, pair_cos={res['input_pair_cos_384d']:.3f}) | "
        f"orig cos={res['original']['mean_cos']:.3f} mse={res['original']['mean_mse']:.3f} | "
        f"shrink mse={res['shrink_0.7']['mean_mse']:.3f} | "
        f"adapter_norm cos={res['adapter_norm']['mean_cos']:.3f} mse={res['adapter_norm']['mean_mse']:.3f} rank={res['adapter_norm']['mean_rank']:.2f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Q3: When assuming rho=1.0 is unsafe (both unequal layouts)
# ---------------------------------------------------------------------------
def run_q3_conservative_rho_failure() -> Dict[str, Any]:
    e0, e1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    m = np.zeros(2); delta = 0.3 * e0; y0 = 0.15 * e0
    sig = 0.05; n_trials = 3000
    g = np.random.default_rng(112300)
    out: Dict[str, Any] = {}

    for layout, sizes in (("singleton_target_vs_6x8", [1] + [8] * 6), ("8rep_target_vs_6x1", [8] + [1] * 6)):
        X_rows = np.vstack([np.repeat(e0.reshape(1, 2), sizes[0], axis=0)] + [np.repeat(e1.reshape(1, 2), sz, axis=0) for sz in sizes[1:]])
        bids = np.concatenate([np.full(sz, k, dtype=np.int64) for k, sz in enumerate(sizes)])
        l_res: Dict[str, Any] = {}
        for rho_true in (0.0, 0.5, 0.9):
            a0 = a1 = amin = 0
            for _ in range(n_trials):
                parts = []
                for k, sz in enumerate(sizes):
                    sh = sig * math.sqrt(rho_true) * g.normal(size=(1, 2))
                    ind = sig * math.sqrt(1.0 - rho_true) * g.normal(size=(sz, 2))
                    parts.append((y0[None, :] if k == 0 else np.zeros((1, 2))) + sh + ind)
                Y_rows = np.vstack(parts)
                ok0 = verify_probe_only(e0, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=0.0)[0]
                ok1 = verify_probe_only(e0, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=1.0)[0]
                a0 += int(ok0); a1 += int(ok1); amin += int(ok0 and ok1)
            l_res[f"rho={rho_true:.1f}"] = {"use_0.0": a0 / n_trials, "use_1.0": a1 / n_trials, "minimax_0_and_1": amin / n_trials}
        out[layout] = l_res
        print(
            f"  Q3 {layout:24s} | rho=0.0: u0={l_res['rho=0.0']['use_0.0']:.4f} u1={l_res['rho=0.0']['use_1.0']:.4f} mm={l_res['rho=0.0']['minimax_0_and_1']:.4f} "
            f"| rho=0.9: u0={l_res['rho=0.9']['use_0.0']:.4f} u1={l_res['rho=0.9']['use_1.0']:.4f} mm={l_res['rho=0.9']['minimax_0_and_1']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Monotonic issue-time watermark for irregular delays U[20, 180]
# ---------------------------------------------------------------------------
def run_q4_monotonic_watermark_temporal() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare = 40, 1800, 50, 50
    n_facts, n_bins = n_hot + n_rare, 16
    disc = math.exp(-1.0 / 250.0)
    out: Dict[str, Any] = {}

    for use_wm in (False, True):
        eh, er = [], []
        stale_prevented = 0
        for s in range(n_seeds):
            g = np.random.default_rng(112400 + s)
            rel0 = np.zeros(n_facts, dtype=bool)
            rel0[: n_hot // 2] = True; rel0[n_hot : n_hot + n_rare // 2] = True
            periods = g.choice([250, 750, 100_000], size=n_facts)
            phases = g.integers(0, 750, size=n_facts)
            last_z = np.full(n_facts, 0.5, dtype=np.float64)
            last_t = np.full(n_facts, -1, dtype=np.int64)
            b_sum = np.zeros(n_bins, dtype=np.float64)
            b_cnt = np.zeros(n_bins, dtype=np.float64)
            scores = np.zeros(3, dtype=np.float64)
            pending: List[Tuple[int, int, int, float, int, float, np.ndarray]] = []
            hot_e, rare_e = [], []

            for t in range(n_steps):
                scores *= disc; b_sum *= disc; b_cnt *= disc
                if pending:
                    due = [x for x in pending if x[0] <= t]
                    if due:
                        pending = [x for x in pending if x[0] > t]
                        for _, p_fid, p_t, obs_z, p_bin, z_old, ex_p in due:
                            if p_bin >= 0:
                                b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                                b_cnt[p_bin] += 1.0
                                scores -= (ex_p - obs_z) ** 2; scores -= np.max(scores)
                            if (not use_wm) or (p_t > last_t[p_fid]):
                                last_z[p_fid] = obs_z; last_t[p_fid] = p_t
                            else:
                                stale_prevented += 1
                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                flips = ((t + int(phases[fid])) // int(periods[fid])) % 2
                truth = float((not rel0[fid]) if flips else rel0[fid])
                age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                b = min(age // 100, n_bins - 1) if age >= 0 else -1
                if b < 0: ws = wd = 0.5
                else:
                    ws = 0.5 + (last_z[fid] - 0.5) * (b_sum[b] / (8.0 + b_cnt[b]))
                    wd = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                ex = np.array([ws, wd, 0.5])
                pw = np.exp(np.clip(scores, -30.0, 0.0)); pw /= np.sum(pw)
                w = float(np.dot(pw, ex))
                (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                if g.random() < 0.25:
                    pending.append((t + int(g.integers(20, 181)), fid, t, truth, b, float(last_z[fid]), ex))
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        key = "monotonic_wm" if use_wm else "arrival_overwrite"
        out[key] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er)), "stale_overwrites_blocked": stale_prevented}
        print(f"  Q4 {key:18s} | hot={np.mean(eh):.5f} rare={np.mean(er):.5f} | blocked={stale_prevented}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Isolate SVD latency via OPENBLAS_NUM_THREADS in fresh subprocesses
# ---------------------------------------------------------------------------
def run_q5_svd_thread_sweep() -> Dict[str, Any]:
    bench_code = (
        "import json, time, numpy as np\n"
        "from manifold_v1 import _norm_rows\n"
        "from manifold_v2 import verify_write_with_coverage\n"
        "g = np.random.default_rng(112500)\n"
        "out = {}\n"
        "for d in (384, 768):\n"
        "    X = _norm_rows(g.normal(size=(d+16, d)))\n"
        "    Y = g.normal(size=(d+16, d))\n"
        "    xq = _norm_rows(g.normal(size=(1, d)))[0]\n"
        "    mq = np.zeros(d); dq = 0.3 * xq\n"
        "    verify_write_with_coverage(xq, mq, dq, X, Y)\n"
        "    ts = []\n"
        "    for _ in range(5):\n"
        "        t0 = time.perf_counter()\n"
        "        verify_write_with_coverage(xq, mq, dq, X, Y)\n"
        "        ts.append((time.perf_counter() - t0) * 1000.0)\n"
        "    out[f'd={d}'] = {'median_ms': float(np.median(ts)), 'p95_ms': float(np.percentile(ts, 95))}\n"
        "print(json.dumps(out))\n"
    )
    out: Dict[str, Any] = {}
    for th in ("1", "2", "4", "default"):
        env = os.environ.copy()
        if th == "default":
            env.pop("OPENBLAS_NUM_THREADS", None); env.pop("OMP_NUM_THREADS", None)
        else:
            env["OPENBLAS_NUM_THREADS"] = th; env["OMP_NUM_THREADS"] = th
        raw = subprocess.check_output([sys.executable, "-c", bench_code], cwd=str(REPO_ROOT), env=env, text=True)
        rec = json.loads(raw.strip().splitlines()[-1])
        out[f"threads={th}"] = rec
        print(f"  Q5 threads={th:7s} | d=384 med={rec['d=384']['median_ms']:.1f}ms | d=768 med={rec['d=768']['median_ms']:.1f}ms", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round112_review_75620ee",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_enforced_budget_e2e": run_q1_enforced_budget_e2e(),
        "Q2_real_embeddings_vs_shrinkage": run_q2_real_embeddings_vs_shrinkage(),
        "Q3_conservative_rho_failure": run_q3_conservative_rho_failure(),
        "Q4_monotonic_watermark_temporal": run_q4_monotonic_watermark_temporal(),
        "Q5_svd_thread_sweep": run_q5_svd_thread_sweep(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
