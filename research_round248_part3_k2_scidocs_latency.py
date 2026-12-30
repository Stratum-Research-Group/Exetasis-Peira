#!/usr/bin/env python3
"""
research_round248_part3_k2_scidocs_latency.py — Round 248 Part 3
referencing frozen `round241_worker.py` (`11382e622462...`):
  Preregistered zero-shot evaluation of frozen `tau = 2.0 * sigma_cos`
  (selected on `scifact` in Round 248 Part 1) across ALL 4 cached encoders
  (3 families, 384-d & 768-d) on untouched BEIR `scidocs` (25,657 docs,
  1,000 test queries, k=128, p_max=80, C=50), comparing:
    - `adaptive_pmin8`  (tau=2.0*sigma_cos, p_min=8)
    - `adaptive_pmin25` (tau=2.0*sigma_cos, p_min=25)
    - `fixed_p40`       (p=40)
  Reports physical bytes/query, randomized interleaved latency (p50/p99 ms),
  nDCG@10 retention vs exact FP32, and paired bootstrap CI95 vs fixed_p40
  (preregistered Δ_NI = -0.005).

Writes runs_v3/research_round248_part3_k2_scidocs_latency/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round248_part3_k2_scidocs_latency"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K_SIGMA = 2.0
FROZEN_K = 128
FROZEN_C = 50
FROZEN_P_MAX = 80
FIXED_P = 40
NI_MARGIN = -0.005

ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 128),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 128),
    ("e5_small", "models--intfloat--e5-small-v2", 128),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 64),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (SCIDOCS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (SCIDOCS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIDOCS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _ndcg10(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> float:
    dcg = 0.0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def _paired_ci(diff: np.ndarray, seed: int) -> Tuple[float, float, float]:
    bs_r = np.random.default_rng(seed)
    n_q = diff.shape[0]
    boot = np.array([float(np.mean(diff[bs_r.integers(0, n_q, size=n_q)])) for _ in range(10000)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
    print(f"Loaded scidocs: docs={len(doc_ids)} queries={len(q_ids)}")
    rows: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        te = time.perf_counter()
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        n, d = X.shape
        n_q = len(q_ids)
        k = FROZEN_K
        cids = np.arange(k, dtype=np.int32)
        cent_bytes = int(k * d * 4)

        rng_s = np.random.default_rng(24803)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        S = sub @ sub.T
        sig_cos = float(np.std(S[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        nd_ex = np.zeros(n_q)
        for qi in range(n_q):
            tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
            nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
        nd_ex_m = float(np.mean(nd_ex))

        seed = int.from_bytes(hashlib.sha256(f"r248_p3_{enc_name}".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
        R = X - cents[labels]
        lists, list_bytes = [], []
        for c in range(k):
            idx = np.flatnonzero(labels == c).astype(np.int32)
            if idx.size == 0:
                lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                list_bytes.append(0)
            else:
                pc, sc = _pack_sq4(R[idx])
                lists.append((idx, pc, sc))
                list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))

        def _query(q: np.ndarray, mode: str) -> Tuple[np.ndarray, int]:
            cs = cents @ q
            if mode == "adaptive_pmin8":
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                if sel.size < 8:
                    sel = cids[np.lexsort((cids, -cs))[:8]]
                elif sel.size > FROZEN_P_MAX:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
            elif mode == "adaptive_pmin25":
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                if sel.size < 25:
                    sel = cids[np.lexsort((cids, -cs))[:25]]
                elif sel.size > FROZEN_P_MAX:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
            else:
                sel = cids[np.lexsort((cids, -cs))[:FIXED_P]]
            cid_l, csc_l, pb = [], [], cent_bytes
            for c in sel:
                ci = int(c)
                idx_c, pc_c, sc_c = lists[ci]
                if idx_c.size == 0:
                    continue
                pb += list_bytes[ci]
                cid_l.append(idx_c)
                csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
            pb += int(cand.size * d * 4)
            return cand[np.lexsort((cand, -(X[cand] @ q)))[:10]], int(pb)

        modes = ["adaptive_pmin8", "adaptive_pmin25", "fixed_p40"]
        nd_map = {m: np.zeros(n_q) for m in modes}
        b_map = {m: np.zeros(n_q) for m in modes}
        lat_map = {m: np.zeros(n_q) for m in modes}

        # Warmup
        for m in modes:
            _query(Q[0], m)

        # Randomized interleaved execution per query
        rng_ord = np.random.default_rng(248030 + seed % 10000)
        for qi in range(n_q):
            rels = qrels[q_ids[qi]]
            perm = rng_ord.permutation(3)
            for pi in perm:
                m = modes[int(pi)]
                t_s = time.perf_counter()
                tk, pb = _query(Q[qi], m)
                lat_map[m][qi] = (time.perf_counter() - t_s) * 1000.0
                b_map[m][qi] = pb
                nd_map[m][qi] = _ndcg10(tk, doc_ids, rels)

        def _summary(m: str) -> Dict[str, Any]:
            d_obj: Dict[str, Any] = {
                "mb_mean": round(float(np.mean(b_map[m])) / 1e6, 3),
                "p50_ms": round(float(np.percentile(lat_map[m], 50)), 3),
                "p99_ms": round(float(np.percentile(lat_map[m], 99)), 3),
                "ndcg_ret_pct": round(float(np.mean(nd_map[m]) / nd_ex_m * 100.0), 2),
            }
            if m != "fixed_p40":
                dm, lo, hi = _paired_ci(nd_map[m] - nd_map["fixed_p40"], seed=248031)
                d_obj["delta_vs_p40"] = round(dm, 6)
                d_obj["ci95_vs_p40"] = [round(lo, 6), round(hi, 6)]
                d_obj["ni_pass"] = bool(lo > NI_MARGIN)
                d_obj["bytes_delta_pct"] = round(
                    (float(np.mean(b_map[m])) / float(np.mean(b_map["fixed_p40"])) - 1.0) * 100.0, 1
                )
            return d_obj

        r = {
            "encoder": enc_name,
            "dim": d,
            "exact_ndcg10": round(nd_ex_m, 5),
            "sigma_cos": round(sig_cos, 5),
            "tau_2p0_sigma": round(tau, 4),
            "elapsed_s": round(time.perf_counter() - te, 2),
            "adaptive_pmin8": _summary("adaptive_pmin8"),
            "adaptive_pmin25": _summary("adaptive_pmin25"),
            "fixed_p40": _summary("fixed_p40"),
        }
        rows.append(r)
        a8 = r["adaptive_pmin8"]
        a25 = r["adaptive_pmin25"]
        f40 = r["fixed_p40"]
        print(
            f"  [{enc_name:9s}] sig={sig_cos:.4f} tau={tau:.4f} ({r['elapsed_s']}s) | "
            f"pmin8={a8['mb_mean']}MB/{a8['p50_ms']}/{a8['p99_ms']}ms/{a8['ndcg_ret_pct']}% (ni={a8['ni_pass']}, Δ={a8['delta_vs_p40']:+.5f}) | "
            f"pmin25={a25['mb_mean']}MB/{a25['p50_ms']}/{a25['p99_ms']}ms/{a25['ndcg_ret_pct']}% (ni={a25['ni_pass']}, Δ={a25['delta_vs_p40']:+.5f}) | "
            f"p40={f40['mb_mean']}MB/{f40['p50_ms']}/{f40['p99_ms']}ms/{f40['ndcg_ret_pct']}%"
        )

    all_ok = all(r["adaptive_pmin8"]["ni_pass"] and r["adaptive_pmin25"]["ni_pass"] for r in rows)
    payload: Dict[str, Any] = {
        "round": "248_part3_k2_scidocs_latency",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs",
        "n_docs": len(doc_ids),
        "n_queries": len(q_ids),
        "frozen_k_sigma": FROZEN_K_SIGMA,
        "preregistered_ni_margin": NI_MARGIN,
        "encoders": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R248p3 ok={all_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
