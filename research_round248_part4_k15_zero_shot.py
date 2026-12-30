#!/usr/bin/env python3
"""
research_round248_part4_k15_zero_shot.py — Round 248 Part 4
referencing frozen `round241_worker.py` (`11382e622462...`):
  Zero-shot lower-byte frontier evaluation of `tau = 1.5 * sigma_cos`
  (p_min=8, p_max=80, C=50, k=128) across ALL 4 cached encoders
  (3 families, 384-d & 768-d) on untouched BEIR `nfcorpus` (3,633 docs,
  323 test queries) vs `fixed_p40` (preregistered Δ_NI = -0.005).

Writes runs_v3/research_round248_part4_k15_zero_shot/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round248_part4_k15_zero_shot"
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K_SIGMA = 1.5
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FIXED_P = 40
NI_MARGIN = -0.005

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


def _load_nfcorpus() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (NFC_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (NFC_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (NFC_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_nfcorpus()
    rows: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        n, d = X.shape
        n_q = len(q_ids)
        k = 128
        cids = np.arange(k, dtype=np.int32)
        cent_bytes = int(k * d * 4)

        rng_s = np.random.default_rng(24802)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        S = sub @ sub.T
        sig_cos = float(np.std(S[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        nd_ex = np.zeros(n_q)
        for qi in range(n_q):
            tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
            nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
        nd_ex_m = float(np.mean(nd_ex))

        # Match R248p2 centroid seed so Part 2 (k=2.0) and Part 4 (k=1.5) are directly comparable
        seed = int.from_bytes(hashlib.sha256(f"r248_p2_{enc_name}".encode()).digest()[:4], "big")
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

        def _q(q: np.ndarray, mode: str) -> Tuple[np.ndarray, int]:
            cs = cents @ q
            if mode == "adaptive":
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                if sel.size < FROZEN_P_MIN:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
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

        nd_a, nd_f = np.zeros(n_q), np.zeros(n_q)
        ba, bf = [], []
        for qi in range(n_q):
            rels = qrels[q_ids[qi]]
            ta, pa = _q(Q[qi], "adaptive")
            tf, pf = _q(Q[qi], "fixed")
            nd_a[qi], nd_f[qi] = _ndcg10(ta, doc_ids, rels), _ndcg10(tf, doc_ids, rels)
            ba.append(pa); bf.append(pf)

        diff = nd_a - nd_f
        bs_r = np.random.default_rng(248041)
        boot = np.array([float(np.mean(diff[bs_r.integers(0, n_q, size=n_q)])) for _ in range(10000)])
        ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        r = {
            "encoder": enc_name,
            "dim": d,
            "sigma_cos": round(sig_cos, 5),
            "tau_1p5_sigma": round(tau, 4),
            "adaptive_mb": round(float(np.mean(ba)) / 1e6, 3),
            "adaptive_ndcg_ret_pct": round(float(np.mean(nd_a) / nd_ex_m * 100.0), 2),
            "fixed_p40_mb": round(float(np.mean(bf)) / 1e6, 3),
            "fixed_p40_ndcg_ret_pct": round(float(np.mean(nd_f) / nd_ex_m * 100.0), 2),
            "bytes_delta_pct": round((float(np.mean(ba)) / float(np.mean(bf)) - 1.0) * 100.0, 1),
            "delta_ndcg": round(float(np.mean(diff)), 6),
            "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "ni_pass": bool(ci_lo > NI_MARGIN),
        }
        rows.append(r)
        print(
            f"  [{enc_name:9s}] sig={sig_cos:.4f} tau={tau:.4f} | "
            f"1.5s={r['adaptive_mb']}MB ({r['bytes_delta_pct']:+.1f}%)/{r['adaptive_ndcg_ret_pct']}% vs "
            f"p40={r['fixed_p40_mb']}MB/{r['fixed_p40_ndcg_ret_pct']}% | "
            f"Δ={r['delta_ndcg']:+.5f} CI95={r['ci95']} ni={r['ni_pass']}"
        )

    all_ok = all(r["ni_pass"] for r in rows)
    payload: Dict[str, Any] = {
        "round": "248_part4_k15_zero_shot",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "frozen_k_sigma": FROZEN_K_SIGMA,
        "preregistered_ni_margin": NI_MARGIN,
        "encoders": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R248p4 ok={all_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
