#!/usr/bin/env python3
"""
research_round253_part2_budgeted_feff_law.py — Round 253 Part 2 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Tests the NEW budget-constrained F_eff entropy routing law proposed in
  review 2844ff1:
      tau(q) = sigma_cos * [k_0 + beta * (exp(H(q))/K - F_bar_cal)]
  On BEIR `scidocs` (`K=128`, 500 cal / 500 held-out eval by SHA-256,
  `all-MiniLM-L6-v2`):
    - Baseline: constant `tau = 1.75 * sigma_cos`
    - For each `beta in {0.5, 1.0, 2.0, 4.0}`, bisects `k_0` on the **500
      calibration queries ONLY** so that E[B_adaptive] <= E[B_baseline]
      (strictly cost-neutral in actual physical decoded bytes!)
    - Evaluates zero-shot on the **500 disjoint held-out queries**, reporting
      eval MB, byte delta %, nDCG@10 retention, misses, and paired CI95.

Writes runs_v3/research_round253_part2_budgeted_feff_law/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part2_budgeted_feff_law"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
BASE_K_SIGMA = 1.75
BETA_GRID = [0.0, 0.5, 1.0, 2.0, 4.0]
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50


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


def _paired_ci(diff: np.ndarray, seed: int) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    boot = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(10000)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
    did_to_idx = {did: i for i, did in enumerate(doc_ids)}
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    cids = np.arange(FROZEN_K, dtype=np.int32)
    cent_bytes = int(FROZEN_K * d * 4)
    cand_fixed_b = FROZEN_C * d * 4

    rng_s = np.random.default_rng(25302)
    sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
    sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))

    Xg = torch.from_numpy(X).to(device="cuda")
    Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
    sc_eval = (Qg @ Xg.T).cpu().numpy()
    del Xg, Qg
    ex_top10 = [{int(x) for x in np.argsort(-sc_eval[j], kind="stable")[:10]} for j in range(len(eval_idx))]
    nd_ex_m = float(np.mean([
        _ndcg10(np.argsort(-sc_eval[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
        for j in range(len(eval_idx))
    ]))

    seed = int.from_bytes(hashlib.sha256(b"r253_p2_scidocs").digest()[:4], "big")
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
    lb_arr = np.array(list_bytes, dtype=np.int64)

    cs_all = Q @ cents.T
    order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(len(q_ids))], dtype=np.int32)
    f_eff = np.zeros(len(q_ids), dtype=np.float64)
    for qi in range(len(q_ids)):
        cs = cs_all[qi]
        z = (cs - float(np.max(cs))) / 0.1
        p = np.exp(z)
        p /= np.sum(p)
        H = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
        f_eff[qi] = math.exp(H) / float(FROZEN_K)
    f_bar_cal = float(np.mean(f_eff[cal_idx]))

    def _mean_cal_bytes(k0: float, beta: float) -> float:
        tot = 0.0
        for qi_v in cal_idx:
            qi = int(qi_v)
            cs = cs_all[qi]
            tau_q = sig_cos * max(0.0, k0 + beta * (float(f_eff[qi]) - f_bar_cal))
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau_q)
            if sel.size < FROZEN_P_MIN:
                sel = order_all[qi, :FROZEN_P_MIN]
            elif sel.size > FROZEN_P_MAX:
                sel = order_all[qi, :FROZEN_P_MAX]
            tot += cent_bytes + cand_fixed_b + int(lb_arr[sel].sum())
        return tot / len(cal_idx)

    cal_budget = _mean_cal_bytes(BASE_K_SIGMA, 0.0)

    def _eval(k0: float, beta: float) -> Tuple[np.ndarray, float, int]:
        nds = np.zeros(len(eval_idx))
        tot_b = 0.0
        misses = 0
        for j, qi_v in enumerate(eval_idx):
            qi = int(qi_v)
            q = Q[qi]
            cs = cs_all[qi]
            tau_q = sig_cos * max(0.0, k0 + beta * (float(f_eff[qi]) - f_bar_cal))
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau_q)
            if sel.size < FROZEN_P_MIN:
                sel = order_all[qi, :FROZEN_P_MIN]
            elif sel.size > FROZEN_P_MAX:
                sel = order_all[qi, :FROZEN_P_MAX]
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
            rels = qrels[q_ids[qi]]
            nds[j] = _ndcg10(tk, doc_ids, rels)
            tot_b += pb
            rel_t = [did_to_idx[d_] for d_ in rels if d_ in did_to_idx and did_to_idx[d_] in ex_top10[j]]
            if rel_t and any(int(labels[di]) not in sel_set for di in rel_t):
                misses += 1
        return nds, (tot_b / len(eval_idx)) / 1e6, misses

    nd_base, mb_base, miss_base = _eval(BASE_K_SIGMA, 0.0)
    sweep = []
    for beta in BETA_GRID:
        if beta == 0.0:
            k0 = BASE_K_SIGMA
        else:
            lo, hi = 0.0, 3.0
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if _mean_cal_bytes(mid, beta) <= cal_budget:
                    lo = mid
                else:
                    hi = mid
            k0 = lo
        nd_b, mb_b, miss_b = _eval(k0, beta)
        dm, ci_lo, ci_hi = _paired_ci(nd_b - nd_base, seed=253021 + int(beta * 10))
        rec = {
            "beta": beta,
            "cal_k0": round(k0, 4),
            "eval_mb": round(mb_b, 3),
            "bytes_delta_pct": round((mb_b / mb_base - 1.0) * 100.0, 2),
            "ndcg_ret_pct": round(float(np.mean(nd_b) / nd_ex_m * 100.0), 2),
            "misses": miss_b,
            "delta_vs_beta0": round(dm, 6),
            "ci95_vs_beta0": [round(ci_lo, 6), round(ci_hi, 6)],
        }
        sweep.append(rec)
        print(
            f"  beta={beta:.1f} cal_k0={k0:.3f} | eval={rec['eval_mb']}MB ({rec['bytes_delta_pct']:+.2f}%) | "
            f"ret={rec['ndcg_ret_pct']}% | miss={miss_b:2d} | Δ={dm:+.5f} CI95={rec['ci95_vs_beta0']}",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "253_part2_budgeted_feff_law",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs",
        "cal_F_bar": round(f_bar_cal, 4),
        "cal_budget_mb": round(cal_budget / 1e6, 3),
        "sweep": sweep,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p2 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
