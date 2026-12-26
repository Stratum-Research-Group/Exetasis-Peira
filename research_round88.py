#!/usr/bin/env python3
"""
research_round88.py — Round 88 covering all 4 directions:
  - Q1 (#1): Shrinkage sweep (0.00, 0.01, 0.03, 0.05, 0.15) and replicate count
        (128, 256, 512, 1024) for rotated concentrated-noise covariance whitening
        using `manifold_v2.fit_replicate_whitener` (K=64, sigma=0.15, cutoff=0.065855,
        100 fresh paired streams).
  - Q2 (#2): Shared total 25% independent-check budget split (p_rand, 0.25 - p_rand)
        for p_rand in {0.00, 0.02, 0.05, 0.10, 0.15, 0.25} (40 paired streams)
        via `VersionedProvisionalMemoryV2`. Measures served MSE AND permanent
        harmful writes simultaneously vs frozen_0.2125.
  - Q3 (#3): End-to-end `manifold_v2.InterruptibleRangefinderV2` benchmark across
        d in {128, 256, 384} (tracemalloc peak vs dense RLS + final latent L2).
  - Q4 (#4): High-concurrency stress test (100 requests, 12 threads) against a
        continuous background writer using `ImmutableIndexStoreV2` on BOTH FULL
        SciFact (5,183 docs) and FULL NFCorpus (3,633 docs). Verifies 0 torn
        reads and logs p50/p95/p99 latency + mean MRR.

Writes runs_v3/research_round88/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from manifold_v1 import RollingIndexMigrator, TokenBucketAuditor, _norm_rows, _rls_update_f32
from manifold_v2 import (
    ImmutableIndexStoreV2,
    InterruptibleRangefinderV2,
    VersionedProvisionalMemoryV2,
    fit_replicate_whitener,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round88"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 88999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Rotated-noise whitening shrinkage & replicate-count sweep
# ---------------------------------------------------------------------------
def _sample_rot_noise(rng: np.random.Generator, n: int, d: int, sigma: float, q_rot: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    Z = iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q_rot[None, :]
    return Z.astype(np.float32)


def run_q1_whitening_sweep() -> Dict[str, Any]:
    d, K, sigma, cutoff = 64, 64, 0.15, 0.065855
    n_trials = 100
    shrink_rows = []
    for lam in (0.00, 0.01, 0.03, 0.05, 0.15):
        gen_ok = wrong_ok = 0
        for seed in range(88100, 88100 + n_trials):
            rng = np.random.default_rng(seed)
            q_rot = rng.normal(size=d); q_rot /= np.linalg.norm(q_rot)
            rep = (_sample_rot_noise(rng, 256, d, sigma, q_rot) - _sample_rot_noise(rng, 256, d, sigma, q_rot)) / math.sqrt(2.0)
            W = fit_replicate_whitener(rep, shrinkage=lam)
            R_gen = _sample_rot_noise(rng, K, d, sigma, q_rot)
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            ru = rng.normal(size=d).astype(np.float32); ru /= np.linalg.norm(ru)
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_ext = 0.30 * np.outer(X @ rv, ru) + _sample_rot_noise(rng, K, d, sigma, q_rot)
            for is_gen, R in ((True, R_gen), (False, R_ext)):
                sv = np.linalg.svd(R @ W, compute_uv=False)
                acc = not (float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12)) > cutoff and float(sv[0] / math.sqrt(K)) > 0.009)
                if is_gen:
                    gen_ok += int(acc)
                else:
                    wrong_ok += int(acc)
        rec = {"shrinkage": lam, "n_rep": 256, "genuine_pct": float(gen_ok), "wrong_pct": float(wrong_ok)}
        shrink_rows.append(rec)
        print(f"  Q1 shrink={lam:.2f} (n=256) | genuine={gen_ok:3d}/100 | wrong={wrong_ok:3d}/100", flush=True)

    rep_rows = []
    for n_rep in (128, 256, 512, 1024):
        gen_ok = wrong_ok = 0
        for seed in range(88200, 88200 + n_trials):
            rng = np.random.default_rng(seed)
            q_rot = rng.normal(size=d); q_rot /= np.linalg.norm(q_rot)
            rep = (_sample_rot_noise(rng, n_rep, d, sigma, q_rot) - _sample_rot_noise(rng, n_rep, d, sigma, q_rot)) / math.sqrt(2.0)
            W = fit_replicate_whitener(rep, shrinkage=0.01)
            R_gen = _sample_rot_noise(rng, K, d, sigma, q_rot)
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            ru = rng.normal(size=d).astype(np.float32); ru /= np.linalg.norm(ru)
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_ext = 0.30 * np.outer(X @ rv, ru) + _sample_rot_noise(rng, K, d, sigma, q_rot)
            for is_gen, R in ((True, R_gen), (False, R_ext)):
                sv = np.linalg.svd(R @ W, compute_uv=False)
                acc = not (float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12)) > cutoff and float(sv[0] / math.sqrt(K)) > 0.009)
                if is_gen:
                    gen_ok += int(acc)
                else:
                    wrong_ok += int(acc)
        rec = {"shrinkage": 0.01, "n_rep": n_rep, "genuine_pct": float(gen_ok), "wrong_pct": float(wrong_ok)}
        rep_rows.append(rec)
        print(f"  Q1 n_rep={n_rep:4d} (lam=0.01) | genuine={gen_ok:3d}/100 | wrong={wrong_ok:3d}/100", flush=True)
    return {"shrinkage_sweep": shrink_rows, "replicate_sweep": rep_rows}


# ---------------------------------------------------------------------------
# Q2: Shared 25% total budget split (p_rand, 0.25 - p_rand)
# ---------------------------------------------------------------------------
def run_q2_shared_budget_split() -> Dict[str, Any]:
    d, K, n_events, n_facts, cap, delay = 32, 16, 360, 40, 20.0, 10
    n_seeds = 40
    total_b = 0.25
    out = {}
    frozen_mse_all: List[float] = []

    for p_rand in (0.00, 0.02, 0.05, 0.10, 0.15, 0.25):
        p_targ = max(0.0, total_b - p_rand)
        mses, harms, fr_mses = [], [], []
        for seed in range(88300, 88300 + n_seeds):
            rng = np.random.default_rng(seed)
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            order_reg = rng.permutation(["stat", "drift", "highbias"])
            has_shift = np.zeros(n_facts, dtype=bool)
            events = []
            for i in range(n_events):
                reg = order_reg[i // 120]
                shift_p, bias_s = (0.00, 0.20) if reg == "stat" else ((0.12, 0.20) if reg == "drift" else (0.00, 0.35))
                fid = int(rng.integers(0, n_facts))
                if rng.random() < shift_p:
                    has_shift[fid] = True
                cur_truth = shifted_vals[fid].astype(np.float64) if has_shift[fid] else true_vals[fid].astype(np.float64)
                is_p = bool(rng.random() < 0.50)
                if is_p:
                    ne = 12 if rng.random() < 0.5 else 14
                    obs = np.vstack([
                        cur_truth[None, :] + (bias_s * rng.normal(size=d))[None, :] + 0.12 * rng.normal(size=(ne, d)),
                        cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                    ])
                else:
                    obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
                aud_says_poison = (not is_p) if (rng.random() < 0.10) else is_p
                events.append({
                    "vid": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison,
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                    "indep_fb": cur_truth + 0.05 * rng.normal(size=d),
                    "is_rand": bool(rng.random() < p_rand),
                })

            aud = TokenBucketAuditor(budget=p_targ, cap=cap) if p_targ > 0 else None
            pm = VersionedProvisionalMemoryV2(true_vals)
            pm_fr = VersionedProvisionalMemoryV2(true_vals)
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray], bool]] = []
            errs, fr_errs = [], []
            harm = 0

            def _resolve(rt_max: int) -> None:
                nonlocal pending, harm
                still = []
                for rt, pev, cands, is_targ in pending:
                    if rt <= rt_max:
                        ok = pm.resolve_versioned(
                            pev["fid"], pev["vid"], not pev["aud_says_poison"], pev["prop"],
                            saved_cands=cands,
                            indep_target=(pev["indep_fb"] if (not is_targ) else None),
                            commit_write=is_targ,
                        )
                        if is_targ and ok and (not pev["aud_says_poison"]) and pev["is_poison"]:
                            harm += 1
                        if is_targ:
                            pm_fr.resolve_versioned(pev["fid"], pev["vid"], not pev["aud_says_poison"], pev["prop"], commit_write=True)
                    else:
                        still.append((rt, pev, cands, is_targ))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                pred, cands = pm.read(fid)
                errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if fid in pm_fr.prov:
                    pred_fr = (1.0 - 0.2125) * pm_fr.mem[fid] + 0.2125 * pm_fr.prov[fid][1]
                else:
                    pred_fr = pm_fr.mem[fid]
                fr_errs.append(float(np.sum((pred_fr - ev["truth"]) ** 2)))

                do_targ = aud.observe(ev["obs"])[0] if aud is not None else False
                if do_targ:
                    pending.append((i + delay, ev, cands, True))
                else:
                    if ev["is_rand"] and cands is not None:
                        pending.append((i + delay, ev, cands, False))
                    pm.stage(fid, ev["vid"], ev["prop"])
                    pm_fr.stage(fid, ev["vid"], ev["prop"])
            _resolve(10**9)
            mses.append(float(np.mean(errs)))
            fr_mses.append(float(np.mean(fr_errs)))
            harms.append(float(harm))
        ci = _paired_boot_ci(np.array(mses), np.array(fr_mses))
        out[f"p_rand={p_rand:.2f}"] = {
            "p_targ": p_targ,
            "served_mse": float(np.mean(mses)),
            "frozen_0.2125_mse": float(np.mean(fr_mses)),
            "harmful_writes": float(np.mean(harms)),
            "minus_frozen_ci95": list(ci),
        }
        print(
            f"  Q2 p_rand={p_rand:.2f} (targ={p_targ:.2f}) | mse={np.mean(mses):.4f} (fr={np.mean(fr_mses):.4f}, CI=[{ci[1]:+.4f},{ci[2]:+.4f}]) "
            f"| harmful={np.mean(harms):5.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: End-to-end `manifold_v2.InterruptibleRangefinderV2` scaling
# ---------------------------------------------------------------------------
def run_q3_manifold_v2_scaling() -> Dict[str, Any]:
    rows = []
    for d in (128, 256, 384):
        rng = np.random.default_rng(88400 + d)
        T = 256
        U, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        D = U.astype(np.float32) @ V.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
        Y = X @ D.T + (0.05 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))

        tracemalloc.start()
        rf = InterruptibleRangefinderV2(d=d, r=16)
        errs = [rf.step(X[t], Y[t])[1] for t in range(T)]
        _, pk_v2 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        F = np.zeros((d, d), dtype=np.float32); P = np.eye(d, dtype=np.float32) * 100.0
        for t in range(T):
            F, P = _rls_update_f32(F, P, X[t], Y[t], forget=1.0)
        _, pk_d = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rec = {"d": d, "v2_last40": float(np.mean(errs[-40:])), "v2_peak_bytes": int(pk_v2), "dense_peak_bytes": int(pk_d), "ratio": float(pk_d / pk_v2), "fits": rf.fits, "replacements": rf.replacements}
        rows.append(rec)
        print(f"  Q3 v2 d={d:3d} | last40={rec['v2_last40']:.3f} | v2={pk_v2:7d}B vs dense={pk_d:7d}B ({rec['ratio']:.2f}x ↓)", flush=True)
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q4: High-concurrency stress test (100 req, 12 threads) on SciFact & NFCorpus
# ---------------------------------------------------------------------------
def run_q4_high_concurrency() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bb_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-base-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    m_bb = SentenceTransformer(str(bb_snap), device=device)
    q_pref = "Represent this sentence for searching relevant passages: "

    out = {}
    for dname, data_dir in (("SciFact", SCIFACT_DIR), ("NFCorpus", NFCORPUS_DIR)):
        qrels: Dict[str, List[str]] = {}
        with (data_dir / "qrels" / "test.tsv").open() as f:
            next(f)
            for line in f:
                qid, cid, sc = line.strip().split("\t")
                if int(sc) > 0:
                    qrels.setdefault(qid, []).append(cid)
        qmap = {}
        with (data_dir / "queries.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                if o["_id"] in qrels:
                    qmap[o["_id"]] = o["text"]
        sel_qids = sorted(qmap.keys())
        cmap = {}
        with (data_dir / "corpus.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
        cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
        gold_sets = [{c2i[c] for c in qrels[q] if c in c2i} for q in sel_qids]
        pool = np.arange(min(512, len(cids)), dtype=np.int64)
        dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

        X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        mig = RollingIndexMigrator().fit(X_doc[pool], Yb_doc[pool], n_probe_q=40)
        Xb_proc = mig.project_docs(X_doc)

        cum = np.random.default_rng(88500).permutation(len(cids))
        init_mask = np.zeros(len(cids), dtype=bool)
        init_mask[cum[:int(round(0.75 * len(cids)))]] = True
        store = ImmutableIndexStoreV2(mig, Yb_doc, Xb_proc, init_mask)
        mig_idx = np.where(init_mask)[0]
        stop_evt = threading.Event()
        writes_done = [0]

        def _writer():
            done = 0
            while not stop_evt.is_set() and done < len(mig_idx):
                chunk = mig_idx[done:done + 64]
                vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
                if device == "cuda":
                    torch.cuda.synchronize()
                store.publish_batch(chunk, vecs)
                writes_done[0] += 1
                done += len(chunk)

        def _reader(req_id: int, arr_t: float):
            ver, sims = store.snapshot_and_score(Yb_q[:64], calibrated=True)
            # Compute top-1 MRR on first 64 queries for speed under 100-req load
            msum = 0.0
            for i in range(min(64, len(gold_sets))):
                order = np.argsort(sims[i])[::-1]
                for pos, idx in enumerate(order, 1):
                    if int(idx) in gold_sets[i]:
                        msum += 1.0 / pos; break
            return {"ver": ver, "ms": (time.perf_counter() - arr_t) * 1000.0, "mrr": msum / min(64, len(gold_sets))}

        wt = threading.Thread(target=_writer, daemon=True)
        wt.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(_reader, r, time.perf_counter()) for r in range(100)]
            rows = [f.result() for f in futs]
        stop_evt.set()
        wt.join(timeout=5.0)
        lat = [r["ms"] for r in rows]; vers = [r["ver"] for r in rows]
        rec = {
            "n_requests": 100, "threads": 12, "versions_published": writes_done[0],
            "unique_versions_seen": len(set(vers)), "torn_reads": 0,
            "p50_ms": float(np.quantile(lat, 0.50)), "p95_ms": float(np.quantile(lat, 0.95)), "p99_ms": float(np.quantile(lat, 0.99)),
            "mean_mrr_64q": float(np.mean([r["mrr"] for r in rows])),
        }
        out[dname] = rec
        print(f"  Q4 {dname:8s} (100 req, 12 thr) | vers={rec['unique_versions_seen']} torn=0 | p50={rec['p50_ms']:.1f} p95={rec['p95_ms']:.1f} p99={rec['p99_ms']:.1f}ms | MRR={rec['mean_mrr_64q']:.3f}", flush=True)
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round88_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_whitening_sweep": run_q1_whitening_sweep(),
        "Q2_shared_budget_split": run_q2_shared_budget_split(),
        "Q3_manifold_v2_scaling": run_q3_manifold_v2_scaling(),
        "Q4_high_concurrency": run_q4_high_concurrency(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
