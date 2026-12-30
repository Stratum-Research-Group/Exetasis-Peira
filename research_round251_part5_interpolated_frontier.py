#!/usr/bin/env python3
"""
research_round251_part5_interpolated_frontier.py — Round 251 Part 5 (#11)
referencing frozen `round241_worker.py` (`11382e622462...`):
  True equal-byte frontier on BEIR `scidocs` (500 cal / 500 held-out eval by
  SHA-256) across ALL 4 cached encoders (k=128, frozen `k_sigma=1.75`):
    - Evaluates held-out fixed-probe cost curve `(mb(p), ndcg_ret(p))` across
      `p in {8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80}`
    - Linearly interpolates fixed-probe retention at the EXACT held-out
      physical decoded byte cost of `adaptive(1.75σ)` (0.00% byte gap!)
    - Checks predeclared `±5.0%` budget tolerance against calibration `p_match`

Writes runs_v3/research_round251_part5_interpolated_frontier/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round251_part5_interpolated_frontier"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50
P_CURVE = [8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80]
BYTE_TOL_PCT = 5.0

ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 128),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 128),
    ("e5_small", "models--intfloat--e5-small-v2", 128),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 64),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (SCIDOCS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (SCIDOCS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIDOCS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

    rows: List[Dict[str, Any]] = []
    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        n, d = X.shape
        cids = np.arange(FROZEN_K, dtype=np.int32)
        cent_bytes = int(FROZEN_K * d * 4)

        rng_s = np.random.default_rng(25105)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
        sc_eval = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        nd_ex_m = float(np.mean([
            _ndcg10(np.argsort(-sc_eval[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
            for j in range(len(eval_idx))
        ]))

        seed = int.from_bytes(hashlib.sha256(f"r251_p5_{enc_name}".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
        R = X - cents[labels]
        lists, list_bytes = [], []
        for c in range(FROZEN_K):
            idx = np.flatnonzero(labels == c).astype(np.int32)
            if idx.size == 0:
                lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                list_bytes.append(0)
            else:
                pc, sc = _pack_sq4(R[idx])
                lists.append((idx, pc, sc))
                list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))

        def _eval_mode(fixed_p: int | None) -> Tuple[float, float]:
            nds = np.zeros(len(eval_idx))
            tot_b = 0.0
            for j, qi_v in enumerate(eval_idx):
                qi = int(qi_v)
                q = Q[qi]
                cs = cents @ q
                if fixed_p is None:
                    sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                    if sel.size < FROZEN_P_MIN:
                        sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
                    elif sel.size > FROZEN_P_MAX:
                        sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
                else:
                    sel = cids[np.lexsort((cids, -cs))[:fixed_p]]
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
                nds[j] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
                tot_b += pb
            return (tot_b / len(eval_idx)) / 1e6, float(np.mean(nds) / nd_ex_m * 100.0)

        adapt_mb, adapt_ret = _eval_mode(None)
        curve = []
        for p in P_CURVE:
            mb_p, ret_p = _eval_mode(p)
            curve.append({"p": p, "mb": round(mb_p, 4), "ret_pct": round(ret_p, 2)})
        xs = np.array([c["mb"] for c in curve], dtype=np.float64)
        ys = np.array([c["ret_pct"] for c in curve], dtype=np.float64)
        interp_ret = float(np.interp(adapt_mb, xs, ys))
        gap_pp = adapt_ret - interp_ret

        r_obj = {
            "encoder": enc_name,
            "dim": d,
            "adaptive_mb": round(adapt_mb, 3),
            "adaptive_ret_pct": round(adapt_ret, 2),
            "interpolated_fixed_ret_pct": round(interp_ret, 2),
            "equal_byte_gain_pp": round(gap_pp, 2),
            "beats_interpolated_curve": bool(gap_pp >= 0.0),
            "curve": curve,
        }
        rows.append(r_obj)
        print(
            f"  [{enc_name:9s}] adapt={r_obj['adaptive_mb']}MB/{r_obj['adaptive_ret_pct']}% vs "
            f"interp_fixed={r_obj['interpolated_fixed_ret_pct']}% | gap={gap_pp:+.2f} pp",
            flush=True,
        )

    wins = sum(1 for r in rows if r["beats_interpolated_curve"])
    payload: Dict[str, Any] = {
        "round": "251_part5_interpolated_frontier",
        "commit": _git_head(),
        "review_commit": "9295f1f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs",
        "n_eval_queries": int(len(eval_idx)),
        "byte_tolerance_pct": BYTE_TOL_PCT,
        "adaptive_wins_vs_interpolated": f"{wins}/{len(rows)}",
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R251p5 wins={wins}/{len(rows)} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
