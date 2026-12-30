#!/usr/bin/env python3
"""
research_round242_part2_cap80_replication.py — Round 242 Part 2
referencing frozen `round241_worker.py` (`11382e622462...`):
  Preregistered zero-shot noninferiority replication of frozen
  `adaptive_cap80` (tau=0.30, p_min=8, p_max=80, C=50) vs `fixed_p40`
  on two additional untouched BEIR corpora:
    - `nfcorpus` (3,633 biomedical docs, 323 test queries, k=128)
    - `scifact`  (5,183 scientific docs, 300 test queries, k=128)
  Preregistered margin: Δ_NI = -0.005 nDCG@10.

Writes runs_v3/research_round242_part2_cap80_replication/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round242_part2_cap80_replication"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_TAU = 0.30
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FIXED_P = 40
NI_MARGIN = -0.005


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_DIR / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (cdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _eval_corpus(model: SentenceTransformer, name: str, k: int = 128) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = len(q_ids)
    cids = np.arange(k, dtype=np.int32)
    cent_bytes = int(k * d * 4)

    ref_topk = np.empty((n_q, 10), dtype=np.int32)
    nd_ex = np.zeros(n_q)
    for qi in range(n_q):
        se = Q[qi] @ X.T
        tk = np.argsort(-se, kind="stable")[:10]
        ref_topk[qi] = tk.astype(np.int32)
        nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m = float(np.mean(nd_ex))

    seed = int.from_bytes(hashlib.sha256(f"r242_p2_{name}_k{k}".encode()).digest()[:4], "big")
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

    def _query(q: np.ndarray, mode: str) -> Tuple[np.ndarray, int, float]:
        t = time.perf_counter()
        c_sc = cents @ q
        if mode == "adaptive":
            mx = float(np.max(c_sc))
            sel = np.flatnonzero((mx - c_sc) <= FROZEN_TAU)
            if sel.size < FROZEN_P_MIN:
                sel = cids[np.lexsort((cids, -c_sc))[:FROZEN_P_MIN]]
            elif sel.size > FROZEN_P_MAX:
                sel = cids[np.lexsort((cids, -c_sc))[:FROZEN_P_MAX]]
        else:
            sel = cids[np.lexsort((cids, -c_sc))[:FIXED_P]]
        cid_l = []
        csc_l = []
        pb = cent_bytes
        for c in sel:
            ci = int(c)
            idx_c, pc_c, sc_c = lists[ci]
            if idx_c.size == 0:
                continue
            pb += list_bytes[ci]
            cid_l.append(idx_c)
            csc_l.append(float(c_sc[ci]) + _decode_dot(pc_c, sc_c, q))
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        pb += int(cand.size * d * 4)
        rr_sc = X[cand] @ q
        tk = cand[np.lexsort((cand, -rr_sc))[:10]]
        return tk, int(pb), (time.perf_counter() - t) * 1000.0

    rng = np.random.default_rng(24202)
    nd_a = np.zeros(n_q)
    nd_f = np.zeros(n_q)
    ba: List[int] = []
    bf: List[int] = []
    la: List[float] = []
    lf: List[float] = []
    for qi in range(n_q):
        q = Q[qi]
        rels = qrels[q_ids[qi]]
        for m in (("adaptive", "fixed") if rng.random() < 0.5 else ("fixed", "adaptive")):
            tk, pb, ms = _query(q, m)
            if m == "adaptive":
                nd_a[qi] = _ndcg10(tk, doc_ids, rels)
                ba.append(pb)
                la.append(ms)
            else:
                nd_f[qi] = _ndcg10(tk, doc_ids, rels)
                bf.append(pb)
                lf.append(ms)

    diff = nd_a - nd_f
    bs = np.random.default_rng(242021)
    boot = np.array([float(np.mean(diff[bs.integers(0, n_q, size=n_q)])) for _ in range(10000)])
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    ni_pass = bool(ci_lo > NI_MARGIN)
    return {
        "corpus": name,
        "n_docs": n,
        "n_queries": n_q,
        "k": k,
        "adaptive_cap80": {
            "mean_mb": round(float(np.mean(ba)) / 1e6, 3),
            "p50_ms": round(float(np.median(la)), 3),
            "p99_ms": round(float(np.quantile(la, 0.99)), 3),
            "ndcg_ret_pct": round(float(np.mean(nd_a) / nd_ex_m * 100.0), 2),
        },
        "fixed_p40": {
            "mean_mb": round(float(np.mean(bf)) / 1e6, 3),
            "p50_ms": round(float(np.median(lf)), 3),
            "p99_ms": round(float(np.quantile(lf, 0.99)), 3),
            "ndcg_ret_pct": round(float(np.mean(nd_f) / nd_ex_m * 100.0), 2),
        },
        "delta_ndcg": round(float(np.mean(diff)), 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "ni_pass": ni_pass,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    rows = [_eval_corpus(model, c, k=128) for c in ("nfcorpus", "scifact")]
    all_ok = all(r["ni_pass"] for r in rows)

    payload: Dict[str, Any] = {
        "round": "242_part2_cap80_replication",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "preregistered_ni_margin": NI_MARGIN,
        "corpora": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R242p2 ok={all_ok} elapsed={payload['elapsed_s']}s")
    for r in rows:
        print(f"  {r['corpus']:8s} ni={r['ni_pass']} Δ={r['delta_ndcg']:+.6f} CI95={r['ci95']} | cap80={r['adaptive_cap80']['mean_mb']}MB/{r['adaptive_cap80']['p50_ms']}ms/{r['adaptive_cap80']['ndcg_ret_pct']}% vs p40={r['fixed_p40']['mean_mb']}MB/{r['fixed_p40']['p50_ms']}ms/{r['fixed_p40']['ndcg_ret_pct']}%")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
