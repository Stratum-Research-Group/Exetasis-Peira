#!/usr/bin/env python3
"""
research_round247_part3_fiqa_rescue_verify.py — Round 247 Part 3 (#11)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Replays ALL 324 held-out BEIR `fiqa` queries comparing `adaptive_p8_80`,
  `adaptive_p25_80`, and `fixed_p36` to establish:
    - Whether `qid=10812` and `qid=2076` were individually rescued by `p_min=25`
    - Whether ANY new queries regressed when moving from `p_min=8` to `p_min=25`

Writes runs_v3/research_round247_part3_fiqa_rescue_verify/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round247_part3_fiqa_rescue_verify"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
WATCH_QIDS = {"6554", "8271", "7590", "10812", "2076", "7178"}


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
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    k = 256
    cids = np.arange(k, dtype=np.int32)

    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    eval_idx = perm[len(q_ids) // 2 :]

    seed = int.from_bytes(hashlib.sha256(b"r244_p1_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists = []
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))

    def _nd(q: np.ndarray, rels: Dict[str, float], p_min: int | None, p_max: int | None, fixed_p: int | None) -> float:
        cs = cents @ q
        if fixed_p is not None:
            sel = cids[np.lexsort((cids, -cs))[:fixed_p]]
        else:
            assert p_min is not None and p_max is not None
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= FROZEN_TAU)
            if sel.size < p_min:
                sel = cids[np.lexsort((cids, -cs))[:p_min]]
            elif sel.size > p_max:
                sel = cids[np.lexsort((cids, -cs))[:p_max]]
        cid_l, csc_l = [], []
        for c in sel:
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
        return _ndcg10(tk, doc_ids, rels)

    watch_rows = []
    new_gains = []
    new_losses = []
    for qi in eval_idx:
        qid = q_ids[qi]
        rels = qrels[qid]
        n8 = _nd(Q[qi], rels, 8, 80, None)
        n25 = _nd(Q[qi], rels, 25, 80, None)
        nf = _nd(Q[qi], rels, None, None, 36)
        d_25_8 = n25 - n8
        if abs(d_25_8) > 1e-12:
            rec = {"qid": qid, "p8": round(n8, 6), "p25": round(n25, 6), "fixed36": round(nf, 6), "delta_p25_minus_p8": round(d_25_8, 6)}
            if d_25_8 > 0:
                new_gains.append(rec)
            else:
                new_losses.append(rec)
        if qid in WATCH_QIDS:
            watch_rows.append({"qid": qid, "p8": round(n8, 6), "p25": round(n25, 6), "fixed36": round(nf, 6), "delta_p25_minus_p8": round(d_25_8, 6)})

    payload: Dict[str, Any] = {
        "round": "247_part3_fiqa_rescue_verify",
        "commit": _git_head(),
        "review_commit": "0f7c539",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_eval_queries": len(eval_idx),
        "watch_6_queries": watch_rows,
        "p25_vs_p8_gains": new_gains,
        "p25_vs_p8_losses": new_losses,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R247p3 ok=True gains={len(new_gains)} losses={len(new_losses)}")
    for r in watch_rows:
        print(f"  qid={r['qid']:5s} p8={r['p8']:.4f} p25={r['p25']:.4f} f36={r['fixed36']:.4f} Δ(25-8)={r['delta_p25_minus_p8']:+.6f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
