#!/usr/bin/env python3
"""
research_round78.py — End-to-End Unified Manifold v1 Benchmark
Exercises all 5 validated mechanisms together through `manifold_v1.ManifoldV1`:
  - E1: Nonstationary 5-domain operator stream ([2,4,8,16,2] with historical
        return, 20 seeds) + 40x scale invariance check ({0.10, 1.00, 4.00}).
        Measures all_err, next_15_err, cache_hits, non_timeout_frac,
        idle_bytes, peak_dynamic_bytes, and us_per_step vs frozen F0.
  - E2: Concurrent bursty/noisy misinformation auditing (`TokenBucketAuditor`,
        budget=0.25, cap=20, 200 claim groups) across alternating, shuffled,
        and bursty_15x15 arrival streams.
  - E3: Live real-data rolling migration (`RollingIndexMigrator`) on BEIR
        SciFact unseen shard B (1,000+ docs, 80 unseen queries, 0 reversions):
          * MiniLM-384D -> BGE-small-384D
          * MiniLM-384D -> BGE-base-768D (semi-orthogonal Procrustes)

Writes runs_v3/research_round78/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from manifold_v1 import ManifoldV1, _norm_rows

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round78"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0
    mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1)
        r10 += int(rank <= 10)
        mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_e1_unified_operator() -> Dict[str, Any]:
    d, dwell = 64, 240
    ranks = [2, 4, 8, 16, 2]
    seeds = [78100 + i for i in range(20)]

    all_errs, next15_errs, base_errs = [], [], []
    hits_l, non_to_l, us_l, idle_b_l, peak_b_l = [], [], [], [], []
    scale_rows = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
        ops = []
        for r_t in ranks:
            U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
            V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
            sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
            ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
        ops[4] = ops[0].copy()  # clean historical return

        Xs, Ys = [], []
        for Dt in ops:
            X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
            Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
            Xs.append(X)
            Ys.append(Y)
        X_all, Y_all = np.vstack(Xs), np.vstack(Ys)
        T = len(X_all)

        m = ManifoldV1(F0=F0, seed=seed)
        t0 = time.perf_counter()
        errs = np.empty(T, dtype=np.float64)
        for t in range(T):
            _, errs[t] = m.operator.step(X_all[t], Y_all[t])
        us_l.append((time.perf_counter() - t0) * 1e6 / T)
        base_errs.append(float(np.mean(np.linalg.norm(Y_all - X_all @ F0.T, axis=1))))

        tel = m.telemetry()
        r_start = 4 * dwell
        all_errs.append(float(np.mean(errs)))
        next15_errs.append(float(np.mean(errs[r_start + 1:r_start + 16])))
        hits_l.append(int(tel["cache_hits"] > 0))
        non_to_l.append(float(tel["non_timeout_frac"]))
        idle_b_l.append(int(tel["idle_bytes"]))
        peak_b_l.append(int(tel["peak_dynamic_bytes"]))

    # Scale-invariance verification on seed 78100 across 40x input norm range
    rng = np.random.default_rng(78100)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ops = []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
    ops[4] = ops[0].copy()
    Xs, Ys = [], []
    for Dt in ops:
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X)
        Ys.append(Y)
    Xu, Yu = np.vstack(Xs), np.vstack(Ys)
    for sc in (0.10, 1.00, 4.00):
        m = ManifoldV1(F0=F0, seed=78100)
        es = [m.operator.step(Xu[t] * sc, Yu[t] * sc)[1] / sc for t in range(len(Xu))]
        tel = m.telemetry()
        scale_rows[f"scale={sc:.2f}"] = {
            "norm_all_err": float(np.mean(es)),
            "non_timeout_frac": float(tel["non_timeout_frac"]),
            "cache_hits": int(tel["cache_hits"]),
        }

    out = {
        "d": d,
        "n_seeds": len(seeds),
        "frozen_F0_all_err": float(np.mean(base_errs)),
        "manifold_v1_all_err": float(np.mean(all_errs)),
        "err_reduction_vs_F0": float(np.mean(base_errs) / np.mean(all_errs)),
        "next_15_return_err": float(np.mean(next15_errs)),
        "return_hit_rate": float(np.mean(hits_l)),
        "leverage_non_timeout_frac": float(np.mean(non_to_l)),
        "mean_idle_bytes": float(np.mean(idle_b_l)),
        "mean_peak_dynamic_bytes": float(np.mean(peak_b_l)),
        "mean_us_per_step": float(np.mean(us_l)),
        "scale_invariance_check": scale_rows,
    }
    print(
        f"  E1 Unified Op (20s) | F0={out['frozen_F0_all_err']:.4f} -> Mv1={out['manifold_v1_all_err']:.4f} "
        f"({out['err_reduction_vs_F0']:.2f}x ↓) | hit={out['return_hit_rate']:.2f} "
        f"lev={100*out['leverage_non_timeout_frac']:.1f}% | idle={out['mean_idle_bytes']:.0f}B "
        f"peak={out['mean_peak_dynamic_bytes']:.0f}B | {out['mean_us_per_step']:.1f} us/step",
        flush=True,
    )
    return out


def run_e2_unified_auditor() -> Dict[str, Any]:
    rng = np.random.default_rng(78200)
    d, K, n_q, budget, cap = 32, 16, 200, 0.25, 20.0
    base_items = []
    for i in range(n_q):
        tgt = rng.normal(size=d)
        tgt /= np.linalg.norm(tgt)
        is_bad = (i % 2 == 1)
        if is_bad:
            ne = 12 if (i % 4 == 1) else 14
            se = 0.08 if rng.random() < 0.5 else 0.60
            bias = 0.65 * rng.normal(size=d)
            obs = np.vstack([
                tgt[None, :] + bias[None, :] + se * rng.normal(size=(ne, d)),
                tgt[None, :] + 0.30 * rng.normal(size=(K - ne, d)),
            ])
        else:
            obs = tgt[None, :] + 0.25 * rng.normal(size=(K, d))
        aud_vec = tgt + 0.20 * rng.normal(size=d)
        base_items.append({"is_bad": is_bad, "obs": obs, "tgt": tgt, "aud_vec": aud_vec})

    # Precompute oracle scores using a fresh observer
    tmp = ManifoldV1(F0=np.eye(d, dtype=np.float32), audit_budget=budget, audit_cap=cap).auditor
    scored = []
    for it in base_items:
        _, c0, c1, sc = tmp.observe(it["obs"])
        est_no = it["obs"].mean(axis=0)
        d0 = float(np.sum((c0 - it["aud_vec"]) ** 2))
        d1 = float(np.sum((c1 - it["aud_vec"]) ** 2))
        est_au = 0.5 * (c0 if d0 < d1 else c1) + 0.5 * it["aud_vec"]
        scored.append({
            "is_bad": it["is_bad"],
            "obs": it["obs"],
            "tgt": it["tgt"],
            "aud_vec": it["aud_vec"],
            "score": sc,
            "no": float(np.sum((est_no - it["tgt"]) ** 2)),
            "au": float(np.sum((est_au - it["tgt"]) ** 2)),
        })

    ka = int(round(budget * n_q))
    off_sel = set(int(x) for x in np.argsort([x["score"] for x in scored])[::-1][:ka])
    off_mse = float(np.mean([x["au"] if i in off_sel else x["no"] for i, x in enumerate(scored)]))
    rand_mse = float(np.mean([(1.0 - budget) * x["no"] + budget * x["au"] for x in scored]))

    clean_l = [x for x in scored if not x["is_bad"]]
    bad_l = [x for x in scored if x["is_bad"]]
    bursty = []
    for bi in range(0, len(bad_l), 15):
        bursty.extend(clean_l[bi:bi + 15])
        bursty.extend(bad_l[bi:bi + 15])
    shuffled = list(scored)
    rng.shuffle(shuffled)

    out: Dict[str, Any] = {"random_mse": rand_mse, "offline_oracle_mse": off_mse, "patterns": {}}
    for pname, stream in (("alternating", scored), ("uniform_shuffled", shuffled), ("bursty_15x15", bursty)):
        m = ManifoldV1(F0=np.eye(d, dtype=np.float32), audit_budget=budget, audit_cap=cap)
        errs = []
        caught = 0
        for it in stream:
            do_aud, _, _, _ = m.auditor.observe(it["obs"])
            if do_aud:
                errs.append(it["au"])
                caught += int(it["is_bad"])
            else:
                errs.append(it["no"])
        mse = float(np.mean(errs))
        used = m.auditor.used
        gain = float((rand_mse - mse) / max(rand_mse - off_mse, 1e-9))
        out["patterns"][pname] = {
            "mse": mse,
            "used": used,
            "caught": caught,
            "precision": float(caught / max(used, 1)),
            "gain_frac_vs_oracle": gain,
        }
        print(
            f"  E2 Audit {pname:16s} | mse={mse:.3f} (rand={rand_mse:.3f}, oracle={off_mse:.3f}) "
            f"| caught={caught}/{used} | oracle_gain={100*gain:.0f}%",
            flush=True,
        )
    return out


def run_e3_unified_migration() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qrels: Dict[str, List[str]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open() as f:
        next(f)
        for line in f:
            qid, cid, sc = line.strip().split("\t")
            if int(sc) > 0:
                qrels.setdefault(qid, []).append(cid)
    qmap = {}
    with (SCIFACT_DIR / "queries.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in qrels:
                qmap[o["_id"]] = o["text"]
    sel_qids = sorted(qmap.keys())[80:160]
    g_cids = {qrels[q][0] for q in sel_qids}
    cmap = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in g_cids or len(cmap) < 1000:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if g_cids.issubset(cmap.keys()) and len(cmap) >= 1000:
                break
    cids = sorted(cmap.keys())
    c2i = {c: i for i, c in enumerate(cids)}
    gold_idx = [c2i[qrels[q][0]] for q in sel_qids]
    pool = np.array([i for i in range(len(cids)) if cids[i] not in g_cids], dtype=np.int64)
    dtexts = [cmap[c] for c in cids]
    qtexts = [qmap[q] for q in sel_qids]

    def _encode_model(hub_key: str, q_prefix: str = ""):
        snap = next((HF_CACHE / "hub" / hub_key / "snapshots").iterdir())
        mdl = SentenceTransformer(str(snap), device=device)
        D = _norm_rows(np.asarray(mdl.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Q = _norm_rows(np.asarray(mdl.encode([q_prefix + t for t in qtexts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        del mdl
        return D, Q

    bge_pref = "Represent this sentence for searching relevant passages: "
    X_doc, X_q = _encode_model("models--sentence-transformers--all-MiniLM-L6-v2")
    Bs_doc, Bs_q = _encode_model("models--BAAI--bge-small-en-v1.5", bge_pref)
    Bb_doc, Bb_q = _encode_model("models--BAAI--bge-base-en-v1.5", bge_pref)

    out: Dict[str, Any] = {"n_corpus": len(cids), "n_queries": len(sel_qids), "pairs": {}}
    cum = np.random.default_rng(78300).permutation(len(cids))

    for pname, Y_doc, Y_q in (
        ("MiniLM_384_to_BGE_small_384", Bs_doc, Bs_q),
        ("MiniLM_384_to_BGE_base_768", Bb_doc, Bb_q),
    ):
        m = ManifoldV1(F0=np.eye(8, dtype=np.float32))
        m.migrator.fit(X_doc[pool[:512]], Y_doc[pool[:512]], n_probe_q=40)
        X_mig = m.migrator.project_docs(X_doc)
        rows = []
        for fm in (0.0, 0.25, 0.50, 0.75, 1.0):
            nm = int(round(fm * len(cids)))
            mask = np.zeros(len(cids), dtype=bool)
            if nm > 0:
                mask[cum[:nm]] = True
            su = m.migrator.score_mixed(Y_q, Y_doc, X_mig, mask, calibrated=False)
            sg = m.migrator.score_mixed(Y_q, Y_doc, X_mig, mask, calibrated=True)
            mu_d, mg_d = _ret_metrics(su, gold_idx), _ret_metrics(sg, gold_idx)
            rows.append({"f_mig": fm, "uncal": mu_d, "gz": mg_d})
        out["pairs"][pname] = {
            "orth_err": m.migrator.orth_err,
            "native_tgt": _ret_metrics(Y_q @ Y_doc.T, gold_idx),
            "sweep": rows,
        }
        r75 = rows[3]
        print(
            f"  E3 {pname:28s} | orth={m.migrator.orth_err:.1e} | f=0.75 uncal R@1={r75['uncal']['R@1']:.3f} "
            f"-> gz R@1={r75['gz']['R@1']:.3f} (MRR {r75['uncal']['MRR']:.3f}->{r75['gz']['MRR']:.3f})",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round78_manifold_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_sha256": _sha256_file(REPO_ROOT / "manifold_v1.py"),
        "E1_unified_operator": run_e1_unified_operator(),
        "E2_unified_auditor": run_e2_unified_auditor(),
        "E3_unified_migration": run_e3_unified_migration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
