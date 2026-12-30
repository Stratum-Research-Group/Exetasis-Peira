#!/usr/bin/env python3
"""
research_round249_part5_fiqa_trace.py — Round 249 Part 5 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Exact per-stage trace of BEIR `fiqa` queries `2076` and `10812` through:
    1. Exact FP32 rank and cosine score
    2. Assigned centroid ID, centroid rank, and margin gap `max(cs) - cs[c]`
    3. Probe inclusion under `adaptive_p8`, `adaptive_p25`, and `fixed_p36`
    4. SQ4 candidate rank among probed docs & `C=50` inclusion
    5. Final exact FP32 reranked rank (top-10)

Matches `research_round247_part3_fiqa_rescue_verify.py` exactly (`k=256`,
seed=`r244_p1_fiqa_k256`, `tau=0.30`, `C=50`, `all-MiniLM-L6-v2`).

Writes runs_v3/research_round249_part5_fiqa_trace/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round249_part5_fiqa_trace"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
TRACE_QIDS = ["2076", "10812"]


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
    did_to_idx = {did: i for i, did in enumerate(doc_ids)}
    qid_to_idx = {qid: i for i, qid in enumerate(q_ids)}

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    k = 256
    cids = np.arange(k, dtype=np.int32)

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

    traces: List[Dict[str, Any]] = []
    for qid in TRACE_QIDS:
        qi = qid_to_idx[qid]
        q = Q[qi]
        rels = qrels[qid]
        exact_scores = X @ q
        exact_order = np.argsort(-exact_scores, kind="stable")
        exact_rank = {int(di): int(r + 1) for r, di in enumerate(exact_order)}
        exact_nd = _ndcg10(exact_order[:10], doc_ids, rels)

        cs = cents @ q
        c_order = cids[np.lexsort((cids, -cs))]
        c_rank = {int(c): int(r + 1) for r, c in enumerate(c_order)}
        c_max = float(np.max(cs))

        def _trace_mode(p_min: int | None, fixed_p: int | None) -> Tuple[float, int, Dict[int, Dict[str, Any]]]:
            if fixed_p is not None:
                sel = c_order[:fixed_p]
            else:
                assert p_min is not None
                sel = np.flatnonzero((c_max - cs) <= FROZEN_TAU)
                if sel.size < p_min:
                    sel = c_order[:p_min]
                elif sel.size > 80:
                    sel = c_order[:80]
            sel_set = {int(c) for c in sel}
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
            sq4_order = np.lexsort((all_ids, -all_sc))
            sq4_ids = all_ids[sq4_order]
            sq4_rank = {int(di): int(r + 1) for r, di in enumerate(sq4_ids)}
            cand = sq4_ids[:FROZEN_C]
            cand_set = {int(di) for di in cand}
            final_ids = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
            final_rank = {int(di): int(r + 1) for r, di in enumerate(final_ids)}
            nd = _ndcg10(final_ids, doc_ids, rels)

            per_rel: Dict[int, Dict[str, Any]] = {}
            for did in sorted(rels.keys()):
                if did not in did_to_idx:
                    continue
                di = did_to_idx[did]
                ci = int(labels[di])
                per_rel[di] = {
                    "probed": bool(ci in sel_set),
                    "sq4_rank": sq4_rank.get(di),
                    "in_c50": bool(di in cand_set),
                    "final_top10_rank": final_rank.get(di),
                }
            return nd, int(sel.size), per_rel

        nd8, p8_cnt, t8 = _trace_mode(8, None)
        nd25, p25_cnt, t25 = _trace_mode(25, None)
        nd36, p36_cnt, t36 = _trace_mode(None, 36)

        rel_docs = []
        for did in sorted(rels.keys()):
            if did not in did_to_idx:
                continue
            di = did_to_idx[did]
            ci = int(labels[di])
            rel_docs.append({
                "doc_id": did,
                "rel": rels[did],
                "exact_fp32_rank": exact_rank[di],
                "exact_fp32_cos": round(float(exact_scores[di]), 5),
                "centroid_id": ci,
                "centroid_rank": c_rank[ci],
                "centroid_gap": round(c_max - float(cs[ci]), 5),
                "adaptive_p8": t8[di],
                "adaptive_p25": t25[di],
                "fixed_p36": t36[di],
            })
        rel_docs.sort(key=lambda r: r["exact_fp32_rank"])

        t_obj = {
            "qid": qid,
            "query_text": q_texts[qi],
            "exact_ndcg10": round(exact_nd, 6),
            "adaptive_p8": {"n_probes": p8_cnt, "ndcg10": round(nd8, 6)},
            "adaptive_p25": {"n_probes": p25_cnt, "ndcg10": round(nd25, 6)},
            "fixed_p36": {"n_probes": p36_cnt, "ndcg10": round(nd36, 6)},
            "relevant_docs": rel_docs,
        }
        traces.append(t_obj)
        print(f"=== qid={qid} exact={exact_nd:.4f} p8(p={p8_cnt})={nd8:.4f} p25(p={p25_cnt})={nd25:.4f} f36={nd36:.4f} ===")
        for rd in rel_docs:
            print(
                f"  doc={rd['doc_id']:6s} exact_r={rd['exact_fp32_rank']:4d} c={rd['centroid_id']:3d} "
                f"c_rank={rd['centroid_rank']:3d} gap={rd['centroid_gap']:.4f} | "
                f"p8:pr={rd['adaptive_p8']['probed']}/c50={rd['adaptive_p8']['in_c50']}/top10={rd['adaptive_p8']['final_top10_rank']} | "
                f"p25:pr={rd['adaptive_p25']['probed']}/c50={rd['adaptive_p25']['in_c50']}/top10={rd['adaptive_p25']['final_top10_rank']} | "
                f"f36:pr={rd['fixed_p36']['probed']}/c50={rd['fixed_p36']['in_c50']}/top10={rd['fixed_p36']['final_top10_rank']}"
            )

    payload: Dict[str, Any] = {
        "round": "249_part5_fiqa_trace",
        "commit": _git_head(),
        "review_commit": "942f048",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "traces": traces,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R249p5 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
