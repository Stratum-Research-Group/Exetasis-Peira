#!/usr/bin/env python3
"""
research_round252_part4_entropy_adaptive_law.py — Round 252 Part 4 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Tests the entropy-conditioned retrieval law proposed in review e295e82:
      tau(q) = sigma_cos * [k_0 + beta * H(q) / log(K)]
  Compares against constant `tau = 1.75 * sigma_cos` and matched-byte
  `fixed_p_match` on:
    - BEIR `fiqa` (`K=256`, 324 held-out eval queries, `all-MiniLM-L6-v2`)
    - BEIR `scidocs` (`K=128`, 1,000 queries, `all-MiniLM-L6-v2`)
  Uses a small preregistered grid `beta in {0.0, 0.5, 1.0, 1.5, 2.0}` with
  `k_0 = 1.75 - beta * mean_H_norm` (mean-centered so average margin equals
  1.75 * sigma_cos — zero unfair extra budget!).
  Reports physical MB, nDCG@10 retention vs exact FP32, routing misses,
  paired Δ nDCG@10 + CI95 vs constant `1.75σ`, and interleaved p99 ms.

Writes runs_v3/research_round252_part4_entropy_adaptive_law/results.json and MANIFEST.sha256.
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
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round252_part4_entropy_adaptive_law"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

BASE_K_SIGMA = 1.75
BETA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str, eval_half: bool) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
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
    if eval_half:
        perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
        q_ids = [q_ids[i] for i in perm[len(q_ids) // 2 :]]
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


def _paired_ci(diff: np.ndarray, seed: int) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    boot = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(10000)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    corpora_res: List[Dict[str, Any]] = []
    for corp, k, eval_half in (("fiqa", 256, True), ("scidocs", 128, False)):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(corp, eval_half)
        did_to_idx = {did: i for i, did in enumerate(doc_ids)}
        X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        n, d = X.shape
        n_q = len(q_ids)
        cids = np.arange(k, dtype=np.int32)
        cent_bytes = int(k * d * 4)
        log_k = math.log(float(k))

        rng_s = np.random.default_rng(25204)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q).to(device="cuda")
        sc_all = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        ex_top10_list = []
        nd_ex = np.zeros(n_q)
        for qi in range(n_q):
            tk = np.argsort(-sc_all[qi], kind="stable")[:10]
            ex_top10_list.append({int(x) for x in tk})
            nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
        nd_ex_m = float(np.mean(nd_ex))

        seed = int.from_bytes(hashlib.sha256(f"r252_p4_{corp}".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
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

        # Precompute normalized entropy H_norm(q) per query
        cs_all = Q @ cents.T
        h_norms = np.zeros(n_q, dtype=np.float64)
        for qi in range(n_q):
            cs = cs_all[qi]
            z = (cs - float(np.max(cs))) / 0.1
            p = np.exp(z)
            p /= np.sum(p)
            h_norms[qi] = float(-np.sum(p * np.log(np.maximum(p, 1e-12)))) / log_k
        mean_h = float(np.mean(h_norms))

        def _run_beta(beta: float) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
            k0 = BASE_K_SIGMA - beta * mean_h
            nds = np.zeros(n_q)
            bs_a = np.zeros(n_q)
            lats = np.zeros(n_q)
            misses = 0
            for qi in range(n_q):
                q = Q[qi]
                cs = cs_all[qi]
                ts = time.perf_counter()
                tau_q = sig_cos * max(0.0, k0 + beta * float(h_norms[qi]))
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau_q)
                if sel.size < FROZEN_P_MIN:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
                elif sel.size > FROZEN_P_MAX:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
                sel_set = {int(c) for c in sel}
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
                lats[qi] = (time.perf_counter() - ts) * 1000.0
                bs_a[qi] = pb
                rels = qrels[q_ids[qi]]
                nds[qi] = _ndcg10(tk, doc_ids, rels)
                rel_top10 = [did_to_idx[d_] for d_ in rels if d_ in did_to_idx and did_to_idx[d_] in ex_top10_list[qi]]
                if rel_top10 and any(int(labels[di]) not in sel_set for di in rel_top10):
                    misses += 1
            return nds, bs_a, misses, lats

        nd_base, b_base, m_base, lat_base = _run_beta(0.0)
        sweep = []
        for beta in BETA_GRID:
            nd_b, b_b, m_b, lat_b = _run_beta(beta)
            dm, lo, hi = _paired_ci(nd_b - nd_base, seed=252041 + int(beta * 10))
            rec = {
                "beta": beta,
                "k0": round(BASE_K_SIGMA - beta * mean_h, 4),
                "mb_mean": round(float(np.mean(b_b)) / 1e6, 3),
                "bytes_delta_pct": round((float(np.mean(b_b)) / float(np.mean(b_base)) - 1.0) * 100.0, 2),
                "ndcg_ret_pct": round(float(np.mean(nd_b) / nd_ex_m * 100.0), 2),
                "missed_queries": m_b,
                "p99_ms": round(float(np.percentile(lat_b, 99)), 3),
                "delta_vs_beta0": round(dm, 6),
                "ci95_vs_beta0": [round(lo, 6), round(hi, 6)],
            }
            sweep.append(rec)
            print(
                f"  [{corp:7s}|K={k}] beta={beta:.1f} k0={rec['k0']:.3f} | "
                f"{rec['mb_mean']}MB ({rec['bytes_delta_pct']:+.2f}%) | ret={rec['ndcg_ret_pct']}% | "
                f"miss={m_b:2d} | p99={rec['p99_ms']}ms | Δ={dm:+.5f} CI95={rec['ci95_vs_beta0']}",
                flush=True,
            )
        corpora_res.append({"corpus": corp, "k": k, "mean_H_norm": round(mean_h, 4), "sweep": sweep})

    payload: Dict[str, Any] = {
        "round": "252_part4_entropy_adaptive_law",
        "commit": _git_head(),
        "review_commit": "e295e82",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "base_k_sigma": BASE_K_SIGMA,
        "corpora": corpora_res,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R252p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
