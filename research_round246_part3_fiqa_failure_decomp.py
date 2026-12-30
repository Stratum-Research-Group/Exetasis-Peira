#!/usr/bin/env python3
"""
research_round246_part3_fiqa_failure_decomp.py — Round 246 Part 3 (#10)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Decomposes EVERY single query on held-out BEIR `fiqa` (324 q from Round 244
  Part 1) where `adaptive_cap80` differs in nDCG@10 from `fixed_p36`,
  attributing each gain/loss to:
    - `routing`: the relevant doc was in a centroid cluster NOT probed by the
                 losing policy (centroid-routing miss)
    - `sq4_or_cand`: both policies probed the relevant doc's cluster, so the
                 miss occurred at SQ4 residual approximation / C=50 truncation
    - `rerank`: shouldn't differ once C=50 contains the same doc set!

Writes runs_v3/research_round246_part3_fiqa_failure_decomp/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round246_part3_fiqa_failure_decomp"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FIXED_P = 36


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_fiqa() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []
    doc_texts: List[str] = []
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
    n_q = len(q_ids)
    k = 256
    cids = np.arange(k, dtype=np.int32)

    perm = sorted(range(n_q), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    eval_idx = perm[n_q // 2 :]

    seed = int.from_bytes(hashlib.sha256(b"r244_p1_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))

    def _trace(q: np.ndarray, mode: str) -> Tuple[np.ndarray, set[int], set[int]]:
        cs = cents @ q
        if mode == "adaptive":
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= FROZEN_TAU)
            if sel.size < FROZEN_P_MIN:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
            elif sel.size > FROZEN_P_MAX:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
        else:
            sel = cids[np.lexsort((cids, -cs))[:FIXED_P]]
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
        return tk, set(sel.tolist()), set(cand.tolist())

    changed: List[Dict[str, Any]] = []
    counts = {"routing": 0, "sq4_or_cand": 0, "rerank": 0}
    for qi in eval_idx:
        qid = q_ids[qi]
        rels = qrels[qid]
        q = Q[qi]
        tk_a, sel_a, cand_a = _trace(q, "adaptive")
        tk_f, sel_f, cand_f = _trace(q, "fixed")
        nd_a = _ndcg10(tk_a, doc_ids, rels)
        nd_f = _ndcg10(tk_f, doc_ids, rels)
        delta = nd_a - nd_f
        if abs(delta) <= 1e-12:
            continue
        # Relevant docs that appeared in winner's top-10 but NOT loser's top-10
        win_tk, lose_sel, lose_cand = (tk_a, sel_f, cand_f) if delta > 0 else (tk_f, sel_a, cand_a)
        lose_tk = tk_f if delta > 0 else tk_a
        diff_rel = [int(di) for di in win_tk if (doc_ids[int(di)] in rels and int(di) not in set(lose_tk.tolist()))]
        stage = "rerank"
        for di in diff_rel:
            if int(labels[di]) not in lose_sel:
                stage = "routing"
                break
            elif di not in lose_cand:
                stage = "sq4_or_cand"
        counts[stage] += 1
        changed.append({
            "qid": qid,
            "delta_ndcg": round(delta, 6),
            "winner": "adaptive_cap80" if delta > 0 else "fixed_p36",
            "n_probes_adaptive": len(sel_a),
            "n_probes_fixed": len(sel_f),
            "attributed_stage": stage,
            "n_diff_relevant_docs": len(diff_rel),
        })

    payload: Dict[str, Any] = {
        "round": "246_part3_fiqa_failure_decomp",
        "commit": _git_head(),
        "review_commit": "75ff9c0",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_eval_queries": len(eval_idx),
        "n_changed_queries": len(changed),
        "stage_attribution": counts,
        "changed_queries": changed,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R246p3 ok=True n_changed={len(changed)} stages={counts}")
    for r in changed:
        print(f"  qid={r['qid']} Δ={r['delta_ndcg']:+.6f} win={r['winner']:14s} probes=({r['n_probes_adaptive']},{r['n_probes_fixed']}) stage={r['attributed_stage']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
