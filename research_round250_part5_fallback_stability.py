#!/usr/bin/env python3
"""
research_round250_part5_fallback_stability.py — Round 250 Part 5 (#12)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Multi-seed stability of the causal `mu_cos <= 0.25` encoder-aware router
  across `p_fallback in {40, 48, 56, 64}` and 3 clustering seeds
  (`seeds = [101, 202, 303]`) on BEIR `nfcorpus` and `scifact` across all
  4 cached encoders.
  Reports per-`p_fallback` mean/std bytes, mean retention, and
  worst-encoder-corpus retention across seeds.

Writes runs_v3/research_round250_part5_fallback_stability/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round250_part5_fallback_stability"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

CORPORA = ["nfcorpus", "scifact"]
SEEDS = [101, 202, 303]
MU_THRESH = 0.25
FROZEN_K_SIGMA = 1.75
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
P_FALLBACK_GRID = [40, 48, 56, 64]

ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 64),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 64),
    ("e5_small", "models--intfloat--e5-small-v2", 64),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 32),
]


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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {c: _load_beir(c) for c in CORPORA}
    # seed -> p_fb -> list of (mb, ret_pct)
    per_seed_fb: Dict[int, Dict[str, List[Tuple[float, float]]]] = {
        s: {f"p{p}": [] for p in P_FALLBACK_GRID} for s in SEEDS
    }
    per_seed_adapt: Dict[int, List[Tuple[float, float]]] = {s: [] for s in SEEDS}
    pair_details: List[Dict[str, Any]] = []

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        for corp in CORPORA:
            doc_ids, doc_texts, q_ids, q_texts, qrels = data[corp]
            X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

            n, d = X.shape
            n_q = len(q_ids)
            k = 128
            cids = np.arange(k, dtype=np.int32)
            cent_bytes = int(k * d * 4)

            rng_s = np.random.default_rng(25005)
            sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
            S = sub @ sub.T
            off = S[np.triu_indices(sub.shape[0], k=1)]
            mu_cos = float(np.mean(off))
            sig_cos = float(np.std(off))
            tau = FROZEN_K_SIGMA * sig_cos
            is_iso = bool(mu_cos <= MU_THRESH)

            Xg = torch.from_numpy(X).to(device="cuda")
            Qg = torch.from_numpy(Q).to(device="cuda")
            sc_all = (Qg @ Xg.T).cpu().numpy()
            del Xg, Qg
            nd_ex_m = float(np.mean([
                _ndcg10(np.argsort(-sc_all[qi], kind="stable")[:10], doc_ids, qrels[q_ids[qi]])
                for qi in range(n_q)
            ]))

            seed_recs = []
            for s in SEEDS:
                cseed = int.from_bytes(hashlib.sha256(f"r250_p5_{s}_{corp}_{enc_name}".encode()).digest()[:4], "big")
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

                def _eval(fixed_p: int | None) -> Tuple[float, float]:
                    nds = np.zeros(n_q)
                    tot_b = 0.0
                    for qi in range(n_q):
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
                        nds[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
                        tot_b += pb
                    return (tot_b / n_q) / 1e6, float(np.mean(nds) / nd_ex_m * 100.0)

                amb, aret = _eval(None)
                per_seed_adapt[s].append((amb, aret))
                rec_s: Dict[str, Any] = {"seed": s, "adaptive": {"mb": round(amb, 3), "ret_pct": round(aret, 2)}}
                for p in P_FALLBACK_GRID:
                    if is_iso:
                        mb, ret = amb, aret
                    else:
                        mb, ret = _eval(p)
                    per_seed_fb[s][f"p{p}"].append((mb, ret))
                    rec_s[f"p{p}"] = {"mb": round(mb, 3), "ret_pct": round(ret, 2)}
                seed_recs.append(rec_s)

            pair_details.append({"corpus": corp, "encoder": enc_name, "mu_cos": round(mu_cos, 5), "is_isotropic": is_iso, "seeds": seed_recs})
            print(f"  [{corp:8s}|{enc_name:9s}] iso={str(is_iso):5s} adapt_ret={[r['adaptive']['ret_pct'] for r in seed_recs]} p48_ret={[r['p48']['ret_pct'] for r in seed_recs]}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    adapt_mean_mb = float(np.mean([np.mean([x[0] for x in per_seed_adapt[s]]) for s in SEEDS]))
    summary = []
    for p in P_FALLBACK_GRID:
        k_p = f"p{p}"
        s_mbs = [float(np.mean([x[0] for x in per_seed_fb[s][k_p]])) for s in SEEDS]
        s_rets = [float(np.mean([x[1] for x in per_seed_fb[s][k_p]])) for s in SEEDS]
        s_mins = [float(np.min([x[1] for x in per_seed_fb[s][k_p]])) for s in SEEDS]
        obj = {
            "p_fallback": p,
            "mb_mean": round(float(np.mean(s_mbs)), 3),
            "mb_std": round(float(np.std(s_mbs)), 4),
            "bytes_delta_vs_adaptive_pct": round((float(np.mean(s_mbs)) / adapt_mean_mb - 1.0) * 100.0, 1),
            "ret_mean_pct": round(float(np.mean(s_rets)), 2),
            "ret_std_pct": round(float(np.std(s_rets)), 2),
            "worst_pair_ret_mean_pct": round(float(np.mean(s_mins)), 2),
            "worst_pair_ret_min_pct": round(float(np.min(s_mins)), 2),
        }
        summary.append(obj)
        print(f"  STABILITY p_fb={p}: mb={obj['mb_mean']}±{obj['mb_std']} ({obj['bytes_delta_vs_adaptive_pct']:+.1f}%) | ret={obj['ret_mean_pct']}±{obj['ret_std_pct']}% | worst_mean={obj['worst_pair_ret_mean_pct']}% worst_min={obj['worst_pair_ret_min_pct']}%")

    payload: Dict[str, Any] = {
        "round": "250_part5_fallback_stability",
        "commit": _git_head(),
        "review_commit": "a215434",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "seeds": SEEDS,
        "pure_adaptive_mb_mean": round(adapt_mean_mb, 3),
        "summary": summary,
        "pairs": pair_details,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R250p5 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
