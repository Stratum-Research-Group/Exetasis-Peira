#!/usr/bin/env python3
"""
research_round249_part3_scifact_matched_bytes.py — Round 249 Part 3 (#10 & #12)
referencing frozen `round241_worker.py` (`11382e622462...`):
  On BEIR `scifact` (5,183 docs, 300 test queries, k=128, p_min=8, p_max=80, C=50)
  across ALL 4 cached encoders (3 families, 384-d & 768-d):
    1. (#10) Paired per-query bootstrap CI95 vs `fixed_p40` (Δ_NI = -0.005)
       for BOTH:
         - `k_sigma = 2.0`  (calibration corpus in R248p1 — explicitly labeled)
         - `k_sigma = 1.75` (selected on `nfcorpus` in R249p2 — disjoint zero-shot!)
    2. (#12) Equal-byte retrieval frontier: for each `(encoder, k_sigma)`,
       find the fixed probe count `p_match` whose mean physical decoded bytes
       most closely matches the adaptive policy's mean physical decoded bytes,
       and compute paired `Δ nDCG@10` and `CI95` vs `fixed_p_match`.

Writes runs_v3/research_round249_part3_scifact_matched_bytes/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round249_part3_scifact_matched_bytes"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

K_SIGMAS = [(1.75, "zero_shot_from_nfcorpus_r249p2"), (2.0, "calibration_corpus_r248p1")]
FROZEN_C = 50
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FIXED_P = 40
NI_MARGIN = -0.005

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


def _load_scifact() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (SCIFACT_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (SCIFACT_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _paired_ci(diff: np.ndarray, seed: int) -> Tuple[float, float, float]:
    bs_r = np.random.default_rng(seed)
    n_q = diff.shape[0]
    boot = np.array([float(np.mean(diff[bs_r.integers(0, n_q, size=n_q)])) for _ in range(10000)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scifact()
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
        n_q = len(q_ids)
        k = 128
        cids = np.arange(k, dtype=np.int32)
        cent_bytes = int(k * d * 4)

        rng_s = np.random.default_rng(24903)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        S = sub @ sub.T
        sig_cos = float(np.std(S[np.triu_indices(sub.shape[0], k=1)]))

        nd_ex = np.zeros(n_q)
        for qi in range(n_q):
            tk = np.argsort(-(Q[qi] @ X.T), kind="stable")[:10].astype(np.int32)
            nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
        nd_ex_m = float(np.mean(nd_ex))

        seed = int.from_bytes(hashlib.sha256(f"r249_p3_{enc_name}".encode()).digest()[:4], "big")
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
        list_bytes_arr = np.array(list_bytes, dtype=np.int64)

        # Precompute per-query centroid rankings
        cs_all = Q @ cents.T  # (n_q, k)
        order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)

        def _run_sel(sel_list: List[np.ndarray]) -> Tuple[np.ndarray, float]:
            nds = np.zeros(n_q)
            tot_b = 0.0
            for qi in range(n_q):
                q = Q[qi]
                cs = cs_all[qi]
                sel = sel_list[qi]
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
            return nds, tot_b / n_q

        # Mean physical bytes for every fixed p in [8..80] (fast lookup without reranking!)
        mean_fixed_bytes = np.zeros(FROZEN_P_MAX + 1, dtype=np.float64)
        cand_bytes_fixed = FROZEN_C * d * 4
        for p in range(FROZEN_P_MIN, FROZEN_P_MAX + 1):
            mean_fixed_bytes[p] = cent_bytes + cand_bytes_fixed + float(np.mean(list_bytes_arr[order_all[:, :p]].sum(axis=1)))

        nd_f40, mb_f40 = _run_sel([order_all[qi, :FIXED_P] for qi in range(n_q)])
        mb_f40 /= 1e6

        comps: List[Dict[str, Any]] = []
        for ks, role in K_SIGMAS:
            tau = ks * sig_cos
            sel_a: List[np.ndarray] = []
            for qi in range(n_q):
                cs = cs_all[qi]
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
                if sel.size < FROZEN_P_MIN:
                    sel = order_all[qi, :FROZEN_P_MIN]
                elif sel.size > FROZEN_P_MAX:
                    sel = order_all[qi, :FROZEN_P_MAX]
                sel_a.append(sel)
            nd_a, b_a = _run_sel(sel_a)
            mb_a = b_a / 1e6
            # Closest fixed probe count by mean physical decoded bytes
            p_match = int(FROZEN_P_MIN + np.argmin(np.abs(mean_fixed_bytes[FROZEN_P_MIN:] - b_a)))
            nd_fm, b_fm = _run_sel([order_all[qi, :p_match] for qi in range(n_q)])
            mb_fm = b_fm / 1e6

            d40, lo40, hi40 = _paired_ci(nd_a - nd_f40, seed=249031 + int(ks * 1000))
            dm, lom, him = _paired_ci(nd_a - nd_fm, seed=249032 + int(ks * 1000))

            c_obj = {
                "k_sigma": ks,
                "role": role,
                "tau": round(tau, 4),
                "adaptive_mb": round(mb_a, 3),
                "adaptive_ndcg_ret_pct": round(float(np.mean(nd_a) / nd_ex_m * 100.0), 2),
                "fixed_p40_mb": round(mb_f40, 3),
                "fixed_p40_ndcg_ret_pct": round(float(np.mean(nd_f40) / nd_ex_m * 100.0), 2),
                "delta_vs_p40": round(d40, 6),
                "ci95_vs_p40": [round(lo40, 6), round(hi40, 6)],
                "ni_vs_p40": bool(lo40 > NI_MARGIN),
                "matched_fixed_p": p_match,
                "matched_fixed_mb": round(mb_fm, 3),
                "matched_fixed_ndcg_ret_pct": round(float(np.mean(nd_fm) / nd_ex_m * 100.0), 2),
                "delta_vs_matched": round(dm, 6),
                "ci95_vs_matched": [round(lom, 6), round(him, 6)],
                "bytes_diff_vs_matched_pct": round((mb_a / mb_fm - 1.0) * 100.0, 2),
            }
            comps.append(c_obj)
            print(
                f"  [{enc_name:9s}] k={ks:.2f} ({'ZS' if 'zero' in role else 'CAL'}) | "
                f"{c_obj['adaptive_mb']}MB/{c_obj['adaptive_ndcg_ret_pct']}% | "
                f"vs p40 Δ={d40:+.5f} CI95={c_obj['ci95_vs_p40']} ni={c_obj['ni_vs_p40']} | "
                f"vs p{p_match}({c_obj['matched_fixed_mb']}MB/{c_obj['matched_fixed_ndcg_ret_pct']}%) Δ={dm:+.5f} CI95={c_obj['ci95_vs_matched']}"
            )

        rows.append({
            "encoder": enc_name,
            "dim": d,
            "sigma_cos": round(sig_cos, 5),
            "exact_ndcg10": round(nd_ex_m, 5),
            "comparisons": comps,
        })

    zs_passes = sum(1 for r in rows for c in r["comparisons"] if c["k_sigma"] == 1.75 and c["ni_vs_p40"])
    payload: Dict[str, Any] = {
        "round": "249_part3_scifact_matched_bytes",
        "commit": _git_head(),
        "review_commit": "942f048",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scifact",
        "n_docs": len(doc_ids),
        "n_queries": len(q_ids),
        "preregistered_ni_margin": NI_MARGIN,
        "zero_shot_k175_ni_passes": f"{zs_passes}/{len(ENCODERS)}",
        "encoders": rows,
        "all_ok": bool(zs_passes == len(ENCODERS)),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R249p3 zero_shot_k175={zs_passes}/{len(ENCODERS)} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
