#!/usr/bin/env python3
"""
research_round244_part1_equal_cost_cap80.py — Round 244 Part 1
referencing frozen `round241_worker.py` (`11382e622462...`):
  Equal-physical-byte comparison of frozen `adaptive_cap80`
  (tau=0.30, p_min=8, p_max=80, C=50) vs calibration-matched `fixed_p`
  on full BEIR `fiqa` (57,638 docs, 50/50 split: 324 cal / 324 eval).
  Reports individual query-level Δ nDCG@10 distribution (improved, tied,
  regressed, worst loss, q05, median, p95) alongside physical bytes,
  p50/p95/p99 latency, nDCG@10 retention, and paired bootstrap 95% CI.

Writes runs_v3/research_round244_part1_equal_cost_cap80/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round244_part1_equal_cost_cap80"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80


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
    cent_bytes = int(k * d * 4)
    rerank_bytes = int(FROZEN_C * d * 4)

    perm = sorted(range(n_q), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = perm[: n_q // 2]
    eval_idx = perm[n_q // 2 :]

    seed = int.from_bytes(hashlib.sha256(b"r244_p1_fiqa_k256").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
    R = X - cents[labels]
    lists: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    list_bytes: List[int] = []
    for c in range(k):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
            list_bytes.append(0)
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))
            list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))

    # Exact FP32 reference for held-out eval_idx
    eval_ref = {}
    for qi in eval_idx:
        tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
        eval_ref[qi] = (tk, _ndcg10(tk, doc_ids, qrels[q_ids[qi]]))
    eval_ndcg_exact = float(np.mean([eval_ref[qi][1] for qi in eval_idx]))

    # Calibration ONLY: match adaptive_cap80 mean physical bytes
    cal_cs = [cents @ Q[qi] for qi in cal_idx]
    cal_b = []
    for cs in cal_cs:
        sel = np.flatnonzero((float(np.max(cs)) - cs) <= FROZEN_TAU)
        if sel.size < FROZEN_P_MIN:
            sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
        elif sel.size > FROZEN_P_MAX:
            sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
        cal_b.append(cent_bytes + sum(list_bytes[int(c)] for c in sel) + rerank_bytes)
    target_b = float(np.mean(cal_b))

    best_p, best_gap, best_cal_b = 8, float("inf"), 0.0
    for p in range(8, 81):
        mb = float(np.mean([cent_bytes + sum(list_bytes[int(c)] for c in cids[np.lexsort((cids, -cs))[:p]]) + rerank_bytes for cs in cal_cs]))
        if abs(mb - target_b) < best_gap:
            best_gap, best_p, best_cal_b = abs(mb - target_b), p, mb

    def _query(q: np.ndarray, mode: str) -> Tuple[np.ndarray, int, int, float]:
        t = time.perf_counter()
        cs = cents @ q
        if mode == "adaptive":
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= FROZEN_TAU)
            if sel.size < FROZEN_P_MIN:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
            elif sel.size > FROZEN_P_MAX:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
        else:
            sel = cids[np.lexsort((cids, -cs))[:best_p]]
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
        return tk, int(all_ids.size), int(pb), (time.perf_counter() - t) * 1000.0

    rng = np.random.default_rng(24401)
    n_e = len(eval_idx)
    nd_a, nd_f = np.zeros(n_e), np.zeros(n_e)
    ba, bf, la, lf = [], [], [], []
    ov_a = ov_f = 0.0
    dec_a = dec_f = 0
    for j, qi in enumerate(eval_idx):
        q, rels, ex_s = Q[qi], qrels[q_ids[qi]], set(eval_ref[qi][0].tolist())
        for m in (("adaptive", "fixed") if rng.random() < 0.5 else ("fixed", "adaptive")):
            tk, ndec, pb, ms = _query(q, m)
            if m == "adaptive":
                nd_a[j] = _ndcg10(tk, doc_ids, rels); ov_a += len(ex_s & set(tk.tolist())) / 10.0; dec_a += ndec; ba.append(pb); la.append(ms)
            else:
                nd_f[j] = _ndcg10(tk, doc_ids, rels); ov_f += len(ex_s & set(tk.tolist())) / 10.0; dec_f += ndec; bf.append(pb); lf.append(ms)

    diff = nd_a - nd_f
    bs = np.random.default_rng(244011)
    boot = np.array([float(np.mean(diff[bs.integers(0, n_e, size=n_e)])) for _ in range(10000)])
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    per_q = {
        "n_improved": int(np.sum(diff > 1e-12)),
        "n_tied": int(np.sum(np.abs(diff) <= 1e-12)),
        "n_regressed": int(np.sum(diff < -1e-12)),
        "worst_loss": round(float(np.min(diff)), 6),
        "q05": round(float(np.quantile(diff, 0.05)), 6),
        "median": round(float(np.median(diff)), 6),
        "q95": round(float(np.quantile(diff, 0.95)), 6),
        "best_gain": round(float(np.max(diff)), 6),
    }

    payload: Dict[str, Any] = {
        "round": "244_part1_equal_cost_cap80",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "cal_target_mb": round(target_b / 1e6, 3),
        "cal_selected_fixed_p": best_p,
        "cal_fixed_p_mb": round(best_cal_b / 1e6, 3),
        "eval_adaptive_cap80": {
            "mean_mb": round(float(np.mean(ba)) / 1e6, 3),
            "decoded_pct": round(dec_a / float(n_e * n) * 100.0, 2),
            "p50_ms": round(float(np.median(la)), 3),
            "p95_ms": round(float(np.quantile(la, 0.95)), 3),
            "p99_ms": round(float(np.quantile(la, 0.99)), 3),
            "ndcg_ret_pct": round(float(np.mean(nd_a) / eval_ndcg_exact * 100.0), 2),
            "overlap_pct": round(ov_a / float(n_e) * 100.0, 2),
        },
        "eval_fixed_matched": {
            "mean_mb": round(float(np.mean(bf)) / 1e6, 3),
            "decoded_pct": round(dec_f / float(n_e * n) * 100.0, 2),
            "p50_ms": round(float(np.median(lf)), 3),
            "p95_ms": round(float(np.quantile(lf, 0.95)), 3),
            "p99_ms": round(float(np.quantile(lf, 0.99)), 3),
            "ndcg_ret_pct": round(float(np.mean(nd_f) / eval_ndcg_exact * 100.0), 2),
            "overlap_pct": round(ov_f / float(n_e) * 100.0, 2),
        },
        "paired_delta_ndcg": {"mean": round(float(np.mean(diff)), 6), "ci95": [round(ci_lo, 6), round(ci_hi, 6)]},
        "per_query_delta_distribution": per_q,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R244p1 ok=True cal_p={best_p} ({payload['cal_target_mb']}MB)")
    print(f"  adaptive_cap80: {payload['eval_adaptive_cap80']}")
    print(f"  fixed_p{best_p:<2d}     : {payload['eval_fixed_matched']}")
    print(f"  Δ={payload['paired_delta_ndcg']['mean']:+.6f} CI95={payload['paired_delta_ndcg']['ci95']} per_q={per_q}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
