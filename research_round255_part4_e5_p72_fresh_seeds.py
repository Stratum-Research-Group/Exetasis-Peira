#!/usr/bin/env python3
"""
research_round255_part4_e5_p72_fresh_seeds.py — Round 255 Part 4 (#12)
referencing frozen `round241_worker.py` (`11382e622462...`).

Addresses Round 255 item #12 from independent Windows review 00f3849:
  Freezes `e5-small-v2` `p=72` (selected in Round 253 Part 5) and evaluates
  the preregistered `97.0%` worst-case nDCG@10 retention floor across
  10 FRESH unseen clustering seeds (`1101..1110`) on BEIR `nfcorpus`
  (`3,633` docs, `K=128`, `C=50`), alongside `p=64` for direct comparison.

Writes runs_v3/research_round255_part4_e5_p72_fresh_seeds/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_part4_e5_p72_fresh_seeds"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
FROZEN_C = 50
FROZEN_FLOOR_PCT = 97.0
FRESH_SEEDS = list(range(1101, 1111))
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
    cids = np.arange(FROZEN_K, dtype=np.int32)
    sc_ex = Q @ X.T
    nd_ex_m = float(np.mean([
        _ndcg10(np.argsort(-sc_ex[qi], kind="stable")[:10], doc_ids, qrels[q_ids[qi]])
        for qi in range(len(q_ids))
    ]))

    per_probe: Dict[int, List[Dict[str, Any]]] = {p: [] for p in PROBES}
    for seed in FRESH_SEEDS:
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
        order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(len(q_ids))], dtype=np.int32)

        for p in PROBES:
            nd_p = np.zeros(len(q_ids), dtype=np.float64)
            for qi in range(len(q_ids)):
                q = Q[qi]
                cs = cs_all[qi]
                cid_l, csc_l = [], []
                for c in order_all[qi, :p]:
                    ci = int(c)
                    idx_c, pc_c, sc_c = lists[ci]
                    if idx_c.size == 0:
                        continue
                    cid_l.append(idx_c)
                    csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
                all_ids = np.concatenate(cid_l)
                all_sc = np.concatenate(csc_l)
                cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
                tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                nd_p[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
            ret_pct = float(np.mean(nd_p) / nd_ex_m * 100.0)
            per_probe[p].append({"seed": seed, "ret_pct": round(ret_pct, 2), "clears_97": ret_pct >= FROZEN_FLOOR_PCT})

    summary = {}
    for p in PROBES:
        vals = [r["ret_pct"] for r in per_probe[p]]
        n_pass = sum(1 for r in per_probe[p] if r["clears_97"])
        summary[f"p{p}"] = {
            "mean_ret_pct": round(float(np.mean(vals)), 2),
            "min_ret_pct": round(float(np.min(vals)), 2),
            "max_ret_pct": round(float(np.max(vals)), 2),
            "std_ret_pct": round(float(np.std(vals)), 2),
            "seeds_clearing_97": n_pass,
            "seeds_total": len(FRESH_SEEDS),
            "all_clear_97": n_pass == len(FRESH_SEEDS),
            "per_seed": per_probe[p],
        }

    out = {
        "round": "255_part4_e5_p72_fresh_seeds",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "corpus": "nfcorpus",
        "encoder": "e5_small_v2",
        "k_centroids": FROZEN_K,
        "fresh_seeds": FRESH_SEEDS,
        "floor_pct": FROZEN_FLOOR_PCT,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "all_ok": True,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
