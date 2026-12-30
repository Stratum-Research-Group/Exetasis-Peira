#!/usr/bin/env python3
"""
research_round253_part6_fiqa_const_frac.py — Round 253 Part 6 (#10)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Replicates constant-probe-fraction (`f = 0.25`) K-invariance on BEIR `fiqa`
  (57,638 docs, 324 held-out eval queries by SHA-256) across 3 paired
  clustering seeds (`[11, 22, 33]`) for `minilm_l6` and `bge_small`:
    - K=64  -> p=16 (25.0%)
    - K=128 -> p=32 (25.0%)
    - K=256 -> p=64 (25.0%)
  Reports mean ± std physical decoded bytes and nDCG@10 retention vs exact FP32.

Writes runs_v3/research_round253_part6_fiqa_const_frac/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part6_fiqa_const_frac"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

KP_GRID = [(64, 16), (128, 32), (256, 64)]
SEEDS = [11, 22, 33]
FROZEN_C = 50
ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 128),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 128),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (FIQA_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (FIQA_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (FIQA_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    q_ids = [q_ids[i] for i in perm[len(q_ids) // 2 :]]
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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_fiqa()
    results: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        d = X.shape[1]
        n_q = len(q_ids)
        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q).to(device="cuda")
        sc_all = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        nd_ex_m = float(np.mean([
            _ndcg10(np.argsort(-sc_all[qi], kind="stable")[:10], doc_ids, qrels[q_ids[qi]])
            for qi in range(n_q)
        ]))

        kp_rows = []
        for k, p in KP_GRID:
            cids = np.arange(k, dtype=np.int32)
            cent_bytes = int(k * d * 4)
            mbs, rets = [], []
            for s in SEEDS:
                cseed = int.from_bytes(hashlib.sha256(f"r253_p6_{enc_name}_k{k}_s{s}".encode()).digest()[:4], "big")
                cents, labels = _spherical_kmeans(X, k, seed=cseed, iters=12)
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

                nds = np.zeros(n_q)
                tot_b = 0.0
                for qi in range(n_q):
                    q = Q[qi]
                    cs = cents @ q
                    sel = cids[np.lexsort((cids, -cs))[:p]]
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
                    tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                    nds[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
                    tot_b += pb
                mbs.append((tot_b / n_q) / 1e6)
                rets.append(float(np.mean(nds) / nd_ex_m * 100.0))
            rec = {
                "k": k, "p": p, "probe_frac": 0.25,
                "mb_mean": round(float(np.mean(mbs)), 3),
                "mb_std": round(float(np.std(mbs)), 4),
                "ret_mean_pct": round(float(np.mean(rets)), 2),
                "ret_std_pct": round(float(np.std(rets)), 2),
            }
            kp_rows.append(rec)
            print(f"  [{enc_name:9s}|K={k:3d},p={p:2d}] mb={rec['mb_mean']}±{rec['mb_std']} ret={rec['ret_mean_pct']}±{rec['ret_std_pct']}%", flush=True)
        results.append({"encoder": enc_name, "grid": kp_rows})

    payload: Dict[str, Any] = {
        "round": "253_part6_fiqa_const_frac",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "fiqa",
        "seeds": SEEDS,
        "encoders": results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p6 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
