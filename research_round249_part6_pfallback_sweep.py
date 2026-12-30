#!/usr/bin/env python3
"""
research_round249_part6_pfallback_sweep.py — Round 249 Part 6 (#14 follow-up)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Sweeps `p_fallback in {40, 48, 56, 64}` for the causal `mu_cos <= 0.25`
  encoder-aware router across ALL 4 cached encoders x 2 BEIR corpora
  (`nfcorpus`, `scifact`), comparing mean physical bytes/query, randomized
  interleaved `p99` latency, and min/mean `nDCG@10` retention against pure
  `adaptive(tau=1.75*sigma_cos)`.

Writes runs_v3/research_round249_part6_pfallback_sweep/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round249_part6_pfallback_sweep"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

CORPORA = ["nfcorpus", "scifact"]
MU_THRESH = 0.25
FROZEN_K_SIGMA = 1.75
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
P_FALLBACK_GRID = [40, 48, 56, 64]

ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_DIR / name
    doc_ids, doc_texts = [], []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (cdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {c: _load_beir(c) for c in CORPORA}
    pair_rows: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        for corp in CORPORA:
            doc_ids, doc_texts, q_ids, q_texts, qrels = data[corp]
            X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

            n, d = X.shape
            n_q = len(q_ids)
            k = 128
            cids = np.arange(k, dtype=np.int32)
            cent_bytes = int(k * d * 4)

            rng_s = np.random.default_rng(24906)
            sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
            S = sub @ sub.T
            off = S[np.triu_indices(sub.shape[0], k=1)]
            mu_cos = float(np.mean(off))
            sig_cos = float(np.std(off))
            tau = FROZEN_K_SIGMA * sig_cos
            is_iso = bool(mu_cos <= MU_THRESH)

            nd_ex = np.zeros(n_q)
            for qi in range(n_q):
                tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
                nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
            nd_ex_m = float(np.mean(nd_ex))

            seed = int.from_bytes(hashlib.sha256(f"r249_p6_{corp}_{enc_name}".encode()).digest()[:4], "big")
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

            def _q(q: np.ndarray, fixed_p: int | None) -> Tuple[np.ndarray, int]:
                cs = cents @ q
                if fixed_p is None:
                    sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                    if sel.size < FROZEN_P_MIN:
                        sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
                    elif sel.size > FROZEN_P_MAX:
                        sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
                else:
                    sel = cids[np.lexsort((cids, -cs))[:fixed_p]]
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

            modes: List[str] = ["adaptive"] + [f"p{p}" for p in P_FALLBACK_GRID]
            mode_arg: Dict[str, int | None] = {"adaptive": None, **{f"p{p}": p for p in P_FALLBACK_GRID}}
            for m in modes:
                _q(Q[0], mode_arg[m])
            nd_m = {m: np.zeros(n_q) for m in modes}
            b_m = {m: np.zeros(n_q) for m in modes}
            lat_m = {m: np.zeros(n_q) for m in modes}
            rng_o = np.random.default_rng(249060 + seed % 10000)
            for qi in range(n_q):
                rels = qrels[q_ids[qi]]
                for pi in rng_o.permutation(len(modes)):
                    m = modes[int(pi)]
                    ts = time.perf_counter()
                    tk, pb = _q(Q[qi], mode_arg[m])
                    lat_m[m][qi] = (time.perf_counter() - ts) * 1000.0
                    b_m[m][qi] = pb
                    nd_m[m][qi] = _ndcg10(tk, doc_ids, rels)

            res_modes = {
                m: {
                    "mb_mean": round(float(np.mean(b_m[m])) / 1e6, 3),
                    "p99_ms": round(float(np.percentile(lat_m[m], 99)), 3),
                    "ndcg_ret_pct": round(float(np.mean(nd_m[m]) / nd_ex_m * 100.0), 2),
                }
                for m in modes
            }
            pair_rows.append({
                "corpus": corp,
                "encoder": enc_name,
                "mu_cos": round(mu_cos, 5),
                "is_isotropic": is_iso,
                "modes": res_modes,
            })
            print(
                f"  [{corp:8s}|{enc_name:9s}] mu={mu_cos:.4f} iso={str(is_iso):5s} | "
                f"adapt={res_modes['adaptive']['mb_mean']}MB/{res_modes['adaptive']['p99_ms']}ms/{res_modes['adaptive']['ndcg_ret_pct']}% | "
                + " ".join(f"p{p}={res_modes[f'p{p}']['mb_mean']}/{res_modes[f'p{p}']['ndcg_ret_pct']}%" for p in P_FALLBACK_GRID)
            )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    adapt_mb = float(np.mean([r["modes"]["adaptive"]["mb_mean"] for r in pair_rows]))
    adapt_p99 = float(np.mean([r["modes"]["adaptive"]["p99_ms"] for r in pair_rows]))
    adapt_ret = float(np.mean([r["modes"]["adaptive"]["ndcg_ret_pct"] for r in pair_rows]))
    frontier = []
    for p in P_FALLBACK_GRID:
        key = f"p{p}"
        chosen_key = lambda r: "adaptive" if r["is_isotropic"] else key
        mbs = [r["modes"][chosen_key(r)]["mb_mean"] for r in pair_rows]
        p99s = [r["modes"][chosen_key(r)]["p99_ms"] for r in pair_rows]
        rets = [r["modes"][chosen_key(r)]["ndcg_ret_pct"] for r in pair_rows]
        f_obj = {
            "p_fallback": p,
            "mean_mb": round(float(np.mean(mbs)), 3),
            "bytes_delta_vs_adaptive_pct": round((float(np.mean(mbs)) / adapt_mb - 1.0) * 100.0, 1),
            "mean_p99_ms": round(float(np.mean(p99s)), 3),
            "p99_delta_vs_adaptive_pct": round((float(np.mean(p99s)) / adapt_p99 - 1.0) * 100.0, 1),
            "mean_ndcg_ret_pct": round(float(np.mean(rets)), 2),
            "min_ndcg_ret_pct": round(float(np.min(rets)), 2),
        }
        frontier.append(f_obj)
        print(f"  ROUTER(p_fb={p}): mb={f_obj['mean_mb']} ({f_obj['bytes_delta_vs_adaptive_pct']:+.1f}%) | p99={f_obj['mean_p99_ms']}ms ({f_obj['p99_delta_vs_adaptive_pct']:+.1f}%) | ret mean={f_obj['mean_ndcg_ret_pct']}% min={f_obj['min_ndcg_ret_pct']}%")

    payload: Dict[str, Any] = {
        "round": "249_part6_pfallback_sweep",
        "commit": _git_head(),
        "review_commit": "942f048",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "mu_threshold": MU_THRESH,
        "pure_adaptive_baseline": {
            "mean_mb": round(adapt_mb, 3),
            "mean_p99_ms": round(adapt_p99, 3),
            "mean_ndcg_ret_pct": round(adapt_ret, 2),
        },
        "router_frontier": frontier,
        "pairs": pair_rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R249p6 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
