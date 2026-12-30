#!/usr/bin/env python3
"""
research_round246_part4_pmin25_ablation.py — Round 246 Part 4
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly tests Round 246 Part 3's hypothesis: raising `p_min` from 8 to 25
  to rescue the two premature-stop routing regressions (`qid=10812` @21,
  `qid=2076` @24) while keeping `p_max=80` and `tau=0.30, C=50`.
  Evaluates on the exact same 324 held-out BEIR `fiqa` queries:
    - `adaptive_p8_80`
    - `adaptive_p25_80`
    - `fixed_p36`

Writes runs_v3/research_round246_part4_pmin25_ablation/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round246_part4_pmin25_ablation"
FIQA_DIR = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50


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

    perm = sorted(range(n_q), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    eval_idx = perm[n_q // 2 :]
    n_e = len(eval_idx)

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

    eval_ref = {}
    for qi in eval_idx:
        tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
        eval_ref[qi] = (tk, _ndcg10(tk, doc_ids, qrels[q_ids[qi]]))
    nd_exact = float(np.mean([eval_ref[qi][1] for qi in eval_idx]))

    def _run(name: str, p_min: int | None, p_max: int | None, fixed_p: int | None) -> Dict[str, Any]:
        byt, lats = [], []
        nds = np.zeros(n_e)
        ov = 0.0
        for j, qi in enumerate(eval_idx):
            q = Q[qi]
            t = time.perf_counter()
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
            lats.append((time.perf_counter() - t) * 1000.0)
            byt.append(pb)
            nds[j] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
            ov += len(set(eval_ref[qi][0].tolist()) & set(tk.tolist())) / 10.0
        return {
            "policy": name,
            "mean_mb": round(float(np.mean(byt)) / 1e6, 3),
            "p50_ms": round(float(np.median(lats)), 3),
            "p95_ms": round(float(np.quantile(lats, 0.95)), 3),
            "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
            "ndcg_at_10": round(float(np.mean(nds)), 5),
            "ndcg_ret_pct": round(float(np.mean(nds) / nd_exact * 100.0), 2),
            "overlap_pct": round(ov / float(n_e) * 100.0, 2),
        }

    _ = _run("warmup", None, None, 36)
    rows = [
        _run("adaptive_p8_80", 8, 80, None),
        _run("adaptive_p25_80", 25, 80, None),
        _run("fixed_p36", None, None, 36),
    ]
    payload: Dict[str, Any] = {
        "round": "246_part4_pmin25_ablation",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_eval_queries": n_e,
        "results": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R246p4 ok=True elapsed={payload['elapsed_s']}s")
    for r in rows:
        print(f"  {r['policy']:16s} bytes={r['mean_mb']:.3f}MB p50={r['p50_ms']:.3f}ms p99={r['p99_ms']:.3f}ms nDCG_ret={r['ndcg_ret_pct']:.2f}% ov={r['overlap_pct']:.2f}%")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
