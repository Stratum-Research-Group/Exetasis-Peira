#!/usr/bin/env python3
"""
research_round258_part3_e5_small_k_scaling.py — Round 258 Part 3
referencing frozen `round241_worker.py` and `round257_worker.py`.

Completes the 4-encoder `scidocs` `K in {64, 128, 256}` equal-byte matrix
by testing anisotropic 384-d `intfloat/e5-small-v2` (with proper `query:` /
`passage:` prefixes) alongside measured geometry (`mu_cos`, `sigma_cos`) to
separate dimensionality (`768` vs `384`) from embedding anisotropy.

Writes runs_v3/research_round258_part3_e5_small_k_scaling/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round258_part3_e5_small_k_scaling"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

KS = [64, 128, 256]
SEEDS = [25831, 25832]
REF_K = 128
REF_P = 32
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (CORPUS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (CORPUS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (CORPUS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    Xg = torch.from_numpy(X).to(device="cuda")
    Cg = torch.from_numpy(cents).to(device="cuda")
    for _ in range(iters):
        labels = torch.argmax(Xg @ Cg.T, dim=1)
        new_C = torch.zeros_like(Cg)
        new_C.index_add_(0, labels, Xg)
        norms = torch.norm(new_C, dim=1, keepdim=True)
        empty = (norms.squeeze(1) <= 1e-12)
        if torch.any(empty):
            new_C[empty] = Cg[empty]
            norms[empty] = 1.0
        Cg = new_C / norms
    labels_np = torch.argmax(Xg @ Cg.T, dim=1).cpu().numpy().astype(np.int32)
    cents_np = Cg.cpu().numpy().astype(np.float32)
    del Xg, Cg
    return cents_np, labels_np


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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

    snap = sorted((HUB / "models--intfloat--e5-small-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    t_enc = time.perf_counter()
    X = model.encode([f"passage: {t}" for t in doc_texts], batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode([f"query: {t}" for t in q_texts], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    encode_s = time.perf_counter() - t_enc
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n, d = X.shape
    n_q = len(q_ids)
    rng_g = np.random.default_rng(25830)
    sub = X[rng_g.choice(n, size=1000, replace=False)]
    tri = (sub @ sub.T)[np.triu_indices(1000, k=1)]
    mu_cos = float(np.mean(tri))
    sig_cos = float(np.std(tri))

    cand_fixed_b = FROZEN_C * d * 4
    Xg = torch.from_numpy(X).to(device="cuda")
    Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
    sc_ex = (Qg @ Xg.T).cpu().numpy()
    del Xg, Qg
    nd_ex_m = float(np.mean([
        _ndcg10(np.argsort(-sc_ex[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
        for j in range(len(eval_idx))
    ]))

    target_b: Dict[int, float] = {}
    per_k: Dict[int, List[Dict[str, Any]]] = {k: [] for k in KS}
    for seed in SEEDS:
        for k in [REF_K] + [x for x in KS if x != REF_K]:
            tb0 = time.perf_counter()
            cents, labels = _spherical_kmeans(X, k, seed=seed + k, iters=10)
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
            build_s = time.perf_counter() - tb0
            lb_arr = np.array(list_bytes, dtype=np.int64)
            cent_bytes = int(k * d * 4)
            index_mb = (cent_bytes + int(lb_arr.sum())) / 1e6
            cs_all = Q @ cents.T
            cids = np.arange(k, dtype=np.int32)
            order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)

            if k == REF_K:
                target_b[seed] = cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :REF_P]].sum(axis=1)))
                p_use = REF_P
            else:
                tb = target_b[seed]
                best_d, p_use = float("inf"), 1
                for p_try in range(1, k + 1):
                    mb_try = cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :p_try]].sum(axis=1)))
                    if abs(mb_try - tb) < best_d:
                        best_d = abs(mb_try - tb)
                        p_use = p_try

            nd_v = np.zeros(len(eval_idx))
            b_v = np.zeros(len(eval_idx))
            l_v = np.zeros(len(eval_idx))
            ts_all = time.perf_counter()
            for j, qi_v in enumerate(eval_idx):
                qi = int(qi_v)
                q = Q[qi]
                cs = cs_all[qi]
                ts = time.perf_counter()
                cid_l, csc_l, pb = [], [], cent_bytes
                for c in order_all[qi, :p_use]:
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
                tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                l_v[j] = (time.perf_counter() - ts) * 1000.0
                b_v[j] = pb
                nd_v[j] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
            tot_s = time.perf_counter() - ts_all
            per_k[k].append({
                "p": p_use, "build_s": build_s, "index_mb": index_mb,
                "mb": float(np.mean(b_v)) / 1e6,
                "ret_pct": float(np.mean(nd_v) / nd_ex_m * 100.0),
                "p50_ms": float(np.percentile(l_v, 50)),
                "p99_ms": float(np.percentile(l_v, 99)),
                "qps": len(eval_idx) / max(tot_s, 1e-6),
            })

    ref_mb = float(np.mean([r["mb"] for r in per_k[REF_K]]))
    rows = []
    for k in KS:
        rs = per_k[k]
        mb_m = float(np.mean([r["mb"] for r in rs]))
        rec = {
            "k": k,
            "p_matched": [r["p"] for r in rs],
            "mean_build_s": round(float(np.mean([r["build_s"] for r in rs])), 3),
            "mean_index_mb": round(float(np.mean([r["index_mb"] for r in rs])), 3),
            "mean_mb": round(mb_m, 3),
            "byte_drift_pct": round((mb_m / ref_mb - 1.0) * 100.0, 2),
            "mean_ret_pct": round(float(np.mean([r["ret_pct"] for r in rs])), 2),
            "mean_p50_ms": round(float(np.mean([r["p50_ms"] for r in rs])), 3),
            "mean_p99_ms": round(float(np.mean([r["p99_ms"] for r in rs])), 3),
            "mean_qps": round(float(np.mean([r["qps"] for r in rs])), 1),
        }
        rows.append(rec)
        print(f"  [e5-small-384d | K={k:3d}] p={rec['p_matched']} build={rec['mean_build_s']}s idx={rec['mean_index_mb']}MB mb={rec['mean_mb']}({rec['byte_drift_pct']:+.2f}%) ret={rec['mean_ret_pct']}% p50/p99={rec['mean_p50_ms']}/{rec['mean_p99_ms']}ms qps={rec['mean_qps']}", flush=True)

    out = {
        "round": "258_part3_e5_small_k_scaling",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "corpus": "scidocs",
        "encoder": "e5_small_v2",
        "dim": int(d),
        "mu_cos": round(mu_cos, 5),
        "sigma_cos": round(sig_cos, 5),
        "n_docs": int(n),
        "n_eval": int(len(eval_idx)),
        "ks": KS,
        "seeds": SEEDS,
        "encode_s": round(encode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R258p3 ok=True mu_cos={mu_cos:.4f} sigma_cos={sig_cos:.4f} elapsed={out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
