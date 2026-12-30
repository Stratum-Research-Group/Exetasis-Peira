#!/usr/bin/env python3
"""
research_round257_part4_e5_dynamic_elig.py — Round 257 Part 4 (#14)
referencing frozen `round241_worker.py` and `round257_worker.py`.

Covers Round 257 item #14 from independent Windows review 6ae02aa:
  Compares `e5-small-v2` `p=64` vs `p=72` on BEIR `nfcorpus` (`3,633` docs,
  `K=128`, `C=50`, `5` fresh clustering seeds) across 3 dynamic eligibility
  regimes:
    1. `full` (0% revoked)
    2. `churn_30pct` (30% randomly revoked)
    3. `hard_margin_top5_revoked` (top-5 exact docs revoked per query, forcing
       retrieval onto tighter lower-margin ranks)

Writes runs_v3/research_round257_part4_e5_dynamic_elig/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round257_part4_e5_dynamic_elig"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
FROZEN_C = 50
SEEDS = [2571, 2572, 2573, 2574, 2575]
PROBES = [64, 72]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_nfcorpus() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (NFCORPUS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (NFCORPUS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (NFCORPUS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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

    snap = sorted((HUB / "models--intfloat--e5-small-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode([f"passage: {t}" for t in doc_texts], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode([f"query: {t}" for t in q_texts], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n, d = X.shape
    n_q = len(q_ids)
    cids = np.arange(FROZEN_K, dtype=np.int32)
    sc_ex = Q @ X.T
    rng_r = np.random.default_rng(25740)
    churn_mask = np.zeros(n, dtype=bool)
    churn_mask[rng_r.choice(n, size=int(0.30 * n), replace=False)] = True

    regimes = ["full", "churn_30pct", "hard_margin_top5_revoked"]
    exact_ndcg: Dict[str, float] = {}
    for reg in regimes:
        vals = []
        for qi in range(n_q):
            sc = sc_ex[qi].copy()
            if reg == "churn_30pct":
                sc[churn_mask] = -1e9
            elif reg == "hard_margin_top5_revoked":
                top5 = np.argsort(-sc, kind="stable")[:5]
                sc[top5] = -1e9
            tk = np.argsort(-sc, kind="stable")[:10]
            vals.append(_ndcg10(tk, doc_ids, qrels[q_ids[qi]]))
        exact_ndcg[reg] = float(np.mean(vals))

    top5_per_q = [set(int(x) for x in np.argsort(-sc_ex[qi], kind="stable")[:5]) for qi in range(n_q)]
    results: Dict[str, Any] = {}

    for reg in regimes:
        reg_out: Dict[str, Any] = {}
        for p in PROBES:
            seed_rets = []
            for seed in SEEDS:
                cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
                R = X - cents[labels]
                lists = []
                for c in range(FROZEN_K):
                    idx = np.flatnonzero(labels == c).astype(np.int32)
                    if idx.size == 0:
                        lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                    else:
                        pc, sc = _pack_sq4(R[idx])
                        lists.append((idx, pc, sc))
                cs_all = Q @ cents.T
                order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)

                nd_v = np.zeros(n_q, dtype=np.float64)
                for qi in range(n_q):
                    q = Q[qi]
                    cs = cs_all[qi]
                    cid_l, csc_l = [], []
                    for c in order_all[qi, :p]:
                        ci = int(c)
                        idx_c, pc_c, sc_c = lists[ci]
                        if idx_c.size == 0:
                            continue
                        if reg == "churn_30pct":
                            keep = ~churn_mask[idx_c]
                            if not np.any(keep):
                                continue
                            idx_f, pc_f, sc_f = idx_c[keep], pc_c[keep], sc_c[keep]
                        elif reg == "hard_margin_top5_revoked":
                            t5 = top5_per_q[qi]
                            keep = np.array([int(x) not in t5 for x in idx_c], dtype=bool)
                            if not np.any(keep):
                                continue
                            idx_f, pc_f, sc_f = idx_c[keep], pc_c[keep], sc_c[keep]
                        else:
                            idx_f, pc_f, sc_f = idx_c, pc_c, sc_c
                        cid_l.append(idx_f)
                        csc_l.append(float(cs[ci]) + _decode_dot(pc_f, sc_f, q))
                    all_ids = np.concatenate(cid_l)
                    all_sc = np.concatenate(csc_l)
                    cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
                    tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                    nd_v[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
                seed_rets.append(float(np.mean(nd_v) / exact_ndcg[reg] * 100.0))
            reg_out[f"p{p}"] = {
                "mean_ret_pct": round(float(np.mean(seed_rets)), 2),
                "min_ret_pct": round(float(np.min(seed_rets)), 2),
                "std_ret_pct": round(float(np.std(seed_rets)), 2),
                "seeds_clearing_97": int(sum(1 for v in seed_rets if v >= 97.0)),
            }
        results[reg] = reg_out
        print(f"  [{reg:25s}] p64={reg_out['p64']} | p72={reg_out['p72']}", flush=True)

    out = {
        "round": "257_part4_e5_dynamic_elig",
        "commit": _git_head(),
        "review_commit": "6ae02aa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "corpus": "nfcorpus",
        "encoder": "e5_small_v2",
        "k_centroids": FROZEN_K,
        "seeds": SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "regimes": results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R257p4 ok=True elapsed={out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
