#!/usr/bin/env python3
"""
research_round246_part5_sigma_normalized_tau.py — Round 246 Part 5
referencing frozen `round241_worker.py` (`11382e622462...`):
  Tests the encoder-invariant adaptive margin rule discovered in Round 245
  Part 2: replacing hardcoded `tau = 0.30` with scale-normalized
      `tau = 2.5 * sigma_cos`
  (zero fitted parameters — 2.5 matches MiniLM-L6's 0.30 / 0.12!).
  Evaluates anisotropic `BAAI/bge-small-en-v1.5` on `nfcorpus` and `scifact`
  (k=128, p_min=8, p_max=80, C=50) against hardcoded `tau=0.30` and `fixed_p40`.

Writes runs_v3/research_round246_part5_sigma_normalized_tau/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round246_part5_sigma_normalized_tau"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K_SIGMA = 2.5
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FIXED_P = 40


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_DIR / name
    doc_ids, doc_texts = [], []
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

    # Estimate pairwise cosine spread sigma_cos from deterministic 1,000-doc sample
    rng_s = np.random.default_rng(24605)
    sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
    S = sub @ sub.T
    sig_cos = float(np.std(S[np.triu_indices(sub.shape[0], k=1)]))
    tau_norm = FROZEN_K_SIGMA * sig_cos

    nd_ex = np.zeros(n_q)
    for qi in range(n_q):
        tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
        nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m = float(np.mean(nd_ex))

    seed = int.from_bytes(hashlib.sha256(f"r245_p2_{name}_bge".encode()).digest()[:4], "big")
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

    def _run(label: str, tau: float | None, fixed_p: int | None) -> Dict[str, Any]:
        byt, lats = [], []
        nds = np.zeros(n_q)
        for qi in range(n_q):
            q = Q[qi]
            t = time.perf_counter()
            cs = cents @ q
            if fixed_p is not None:
                sel = cids[np.lexsort((cids, -cs))[:fixed_p]]
            else:
                assert tau is not None
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                if sel.size < FROZEN_P_MIN:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
                elif sel.size > FROZEN_P_MAX:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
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
            nds[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
        return {
            "policy": label,
            "tau": round(tau, 4) if tau is not None else None,
            "mean_mb": round(float(np.mean(byt)) / 1e6, 3),
            "p50_ms": round(float(np.median(lats)), 3),
            "p99_ms": round(float(np.quantile(lats, 0.99)), 3),
            "ndcg_ret_pct": round(float(np.mean(nds) / nd_ex_m * 100.0), 2),
        }

    return {
        "corpus": name,
        "sigma_cos": round(sig_cos, 5),
        "tau_norm_2p5_sigma": round(tau_norm, 4),
        "runs": [
            _run("tau_hardcoded_0.30", 0.30, None),
            _run("tau_2.5_sigma", tau_norm, None),
            _run("fixed_p40", None, FIXED_P),
        ],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    rows = [_eval_corpus(model, c, k=128) for c in ("nfcorpus", "scifact")]

    payload: Dict[str, Any] = {
        "round": "246_part5_sigma_normalized_tau",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "encoder": "BAAI/bge-small-en-v1.5",
        "k_sigma": FROZEN_K_SIGMA,
        "corpora": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R246p5 ok=True elapsed={payload['elapsed_s']}s")
    for c in rows:
        print(f"  [{c['corpus']}] sigma_cos={c['sigma_cos']} tau_norm={c['tau_norm_2p5_sigma']}")
        for r in c["runs"]:
            print(f"    {r['policy']:20s} bytes={r['mean_mb']:.3f}MB p50={r['p50_ms']:.3f}ms p99={r['p99_ms']:.3f}ms nDCG_ret={r['ndcg_ret_pct']:.2f}%")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
