#!/usr/bin/env python3
"""
research_round237_part3_ties_and_nfcorpus.py — Round 237 Part 3 (#10 & #11)
referencing frozen `round237_worker.py` (`8a96ca69f3aa...`):
  - #10 Deterministic 51-way tie boundary test at C=50 and final top-10:
        Uses `np.lexsort((ids, -scores))` at BOTH stage-1 candidate selection
        AND stage-2 exact reranking, tested across 100 random permutations of
        a 51-way exact score tie (requiring 100/100 exact `[0..49]` and `[0..9]`).
        Also demonstrates the buggy `argsort` fails on shuffled order!
  - #11 Fourth-corpus zero-shot validation of frozen `tau=0.30, C=50` on
        untouched graded-relevance BEIR `nfcorpus` (3,633 docs, 323 queries,
        k=80) with tie-safe `lexsort` at both stages.

Writes runs_v3/research_round237_part3_ties_and_nfcorpus/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round237_part3_ties_and_nfcorpus"
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"
FROZEN_TAU = 0.30
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_51_way_tie() -> Dict[str, Any]:
    rng = np.random.default_rng(23710)
    base_ids = np.arange(51, dtype=np.int32)
    base_scores = np.full(51, 0.75, dtype=np.float32)  # exact 51-way tie!
    exp_c50 = list(range(50))
    exp_top10 = list(range(10))

    lex_ok = 0
    argsort_buggy_ok = 0
    for _ in range(100):
        perm = rng.permutation(51)
        ids_p = base_ids[perm]
        sc_p = base_scores[perm]
        # Fixed: lexsort on (global_id, -score)
        c50 = ids_p[np.lexsort((ids_p, -sc_p))[:50]]
        top10 = c50[np.lexsort((c50, -sc_p[np.searchsorted(ids_p, c50) * 0]))[:10]]
        # Above score array is uniform 0.75; direct gather using index map:
        idx_c50 = np.lexsort((ids_p, -sc_p))[:50]
        c50_ids = ids_p[idx_c50]
        c50_sc = sc_p[idx_c50]
        t10_ids = c50_ids[np.lexsort((c50_ids, -c50_sc))[:10]]
        if c50_ids.tolist() == exp_c50 and t10_ids.tolist() == exp_top10:
            lex_ok += 1
        # Buggy reference: argsort(-sc_p, kind='stable') relies on input list order
        b50 = ids_p[np.argsort(-sc_p, kind="stable")[:50]]
        if b50.tolist() == exp_c50:
            argsort_buggy_ok += 1

    return {
        "trials": 100,
        "lexsort_exact_pass": f"{lex_ok}/100",
        "naive_argsort_pass": f"{argsort_buggy_ok}/100",
        "ok": (lex_ok == 100 and argsort_buggy_ok < 100),
    }


def _load_nfcorpus() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids: List[str] = []; doc_texts: List[str] = []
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


def _eval_one(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> Tuple[float, float]:
    dcg = 0.0; hits = 0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            hits += 1
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return (dcg / idcg if idcg > 0 else 0.0), (hits / float(len(rels)) if rels else 0.0)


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
    tie_res = _test_51_way_tie()
    print(f"[#10 51-way tie] lexsort={tie_res['lexsort_exact_pass']} naive_argsort={tie_res['naive_argsort_pass']} ok={tie_res['ok']}", flush=True)

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_nfcorpus()
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = len(q_ids)
    k = 80
    max_p = max(8, int(round(0.625 * k)))

    gids = np.arange(n, dtype=np.int32)
    ref_topk = np.empty((n_q, 10), dtype=np.int32)
    nd_ex = np.zeros(n_q); rc_ex = np.zeros(n_q)
    for qi in range(n_q):
        sc = X @ Q[qi]
        tk = np.lexsort((gids, -sc))[:10]
        ref_topk[qi] = tk.astype(np.int32)
        nd_ex[qi], rc_ex[qi] = _eval_one(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m, rc_ex_m = float(np.mean(nd_ex)), float(np.mean(rc_ex))

    seed = int.from_bytes(hashlib.sha256(b"r237_p3_nfc_k80").digest()[:4], "big")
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

    nd_rr = np.zeros(n_q); rc_rr = np.zeros(n_q)
    ov_rr = 0.0; exact_set = 0; rows_dec = 0; lats: List[float] = []
    for qi in range(n_q):
        q = Q[qi]
        t = time.perf_counter()
        c_sc = cents @ q
        mx = float(np.max(c_sc))
        sel = np.flatnonzero((mx - c_sc) <= FROZEN_TAU)
        if sel.size < 8:
            sel = np.argpartition(-c_sc, 7)[:8]
        elif sel.size > max_p:
            sel = np.argpartition(-c_sc, max_p - 1)[:max_p]
        cid_l = []; csc_l = []
        for c in sel:
            idx_c, pc_c, sc_c = lists[int(c)]
            if idx_c.size == 0:
                continue
            cid_l.append(idx_c)
            csc_l.append(float(c_sc[int(c)]) + _decode_dot(pc_c, sc_c, q))
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        rows_dec += int(all_ids.size)
        # Tie-safe lexsort at BOTH stage-1 C=50 and stage-2 top-10!
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        rr_sc = X[cand] @ q
        tk_rr = cand[np.lexsort((cand, -rr_sc))[:10]]
        if qi < 200:
            lats.append((time.perf_counter() - t) * 1000.0)
        nd_rr[qi], rc_rr[qi] = _eval_one(tk_rr, doc_ids, qrels[q_ids[qi]])
        ex_s = set(ref_topk[qi].tolist())
        ov_rr += len(ex_s & set(tk_rr.tolist())) / 10.0
        if ex_s == set(tk_rr.tolist()):
            exact_set += 1

    nfc_res = {
        "n_docs": n,
        "n_queries": n_q,
        "k_clusters": k,
        "avg_rows_decoded_pct": round(rows_dec / float(n_q * n) * 100.0, 2),
        "p50_ms": round(float(np.median(lats)), 3),
        "ndcg_retention_pct": round(float(np.mean(nd_rr) / nd_ex_m * 100.0), 2),
        "recall_retention_pct": round(float(np.mean(rc_rr) / rc_ex_m * 100.0), 2),
        "top10_overlap_pct": round(ov_rr / float(n_q) * 100.0, 2),
        "exact_set_match": f"{exact_set}/{n_q}",
    }
    print(
        f"[#11 frozen nfcorpus] decoded={nfc_res['avg_rows_decoded_pct']:>5.1f}% p50={nfc_res['p50_ms']:.2f}ms "
        f"nDCG_ret={nfc_res['ndcg_retention_pct']:.2f}% ov={nfc_res['top10_overlap_pct']:.2f}% exact_set={nfc_res['exact_set_match']}",
        flush=True,
    )

    all_ok = bool(tie_res["ok"] and nfc_res["ndcg_retention_pct"] >= 99.0)
    payload: Dict[str, Any] = {
        "round": "237_part3_ties_and_nfcorpus",
        "commit": _git_head(),
        "review_commit": "95da8ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round237_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item10_51way_tie": tie_res,
        "item11_frozen_nfcorpus": nfc_res,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R237p3 ok={all_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
