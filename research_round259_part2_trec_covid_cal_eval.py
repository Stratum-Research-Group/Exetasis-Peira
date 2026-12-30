#!/usr/bin/env python3
"""
research_round259_part2_trec_covid_cal_eval.py — Round 259 Part 2 (#12, #14)
referencing frozen `round241_worker.py` and `round258_worker.py`.

Covers Round 259 item #12 from independent review f786f56:
  Separates probe-budget calibration (25 queries by SHA-256) from held-out
  evaluation (25 queries) on BEIR `trec-covid` (`171,332` docs,
  `all-MiniLM-L6-v2`, `K in {128, 256, 512}`, `C=50`), with:
    - TRUE online centroid scoring & ordering INSIDE the timer
    - Randomized per-query `K` execution order
    - Paired bootstrap `CI95` for `Δ nDCG@10` and `Δ p99` (`K256 - K128`)
    - Falsifiable gates (`max_abs_drift_pct <= 2.5%`, `K=128,p=1 < 90%`).

Writes runs_v3/research_round259_part2_trec_covid_cal_eval/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round259_part2_trec_covid_cal_eval"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "trec-covid"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

KS = [128, 256, 512]
REF_K = 128
REF_P = 32
FROZEN_C = 50
SEED = 25902


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_trec_covid() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (CORPUS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (CORPUS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (CORPUS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    Xg = torch.from_numpy(X).to(device="cuda")
    Cg = torch.from_numpy(cents).to(device="cuda")
    for _ in range(iters):
        labels = torch.argmax(Xg @ Cg.T, dim=1)
        new_C = torch.zeros_like(Cg)
        new_C.index_add_(0, labels, Xg)
        norms = torch.norm(new_C, dim=1, keepdim=True)
        empty = (norms.squeeze(1) <= 1e-12)
        if torch.any(empty):
            new_C[empty] = Cg[empty]
            norms[empty] = 1.0
        Cg = new_C / norms
    labels_np = torch.argmax(Xg @ Cg.T, dim=1).cpu().numpy().astype(np.int32)
    cents_np = Cg.cpu().numpy().astype(np.float32)
    del Xg, Cg
    return cents_np, labels_np


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def _paired_mean_ci(diff: np.ndarray, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    boot = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(5000)])
    return [round(float(np.mean(diff)), 6), round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)]


def _paired_p99_ci(a: np.ndarray, b: np.ndarray, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    obs = float(np.percentile(a, 99) - np.percentile(b, 99))
    boot = np.array([float(np.percentile(a[idx], 99) - np.percentile(b[idx], 99)) for idx in (rng.integers(0, n, size=n) for _ in range(2000))])
    return [round(obs, 3), round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_trec_covid()
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    n, d = X.shape
    cand_fixed_b = FROZEN_C * d * 4
    Xg = torch.from_numpy(X).to(device="cuda")
    Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
    sc_ex = (Qg @ Xg.T).cpu().numpy()
    del Xg, Qg
    nd_ex_m = float(np.mean([
        _ndcg10(np.argsort(-sc_ex[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
        for j in range(len(eval_idx))
    ]))

    idxs: Dict[int, Any] = {}
    for k in KS:
        cents, labels = _spherical_kmeans(X, k, seed=SEED + k, iters=10)
        R = X - cents[labels]
        lists, list_bytes, list_rows = [], [], []
        for c in range(k):
            idx = np.flatnonzero(labels == c).astype(np.int32)
            if idx.size == 0:
                lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                list_bytes.append(0)
                list_rows.append(0)
            else:
                pc, sc = _pack_sq4(R[idx])
                lists.append((idx, pc, sc))
                list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))
                list_rows.append(int(idx.size))
        cids = np.arange(k, dtype=np.int32)
        cs_cal = Q[cal_idx] @ cents.T
        ord_cal = np.array([cids[np.lexsort((cids, -cs_cal[j]))] for j in range(len(cal_idx))], dtype=np.int32)
        idxs[k] = (cents, cids, lists, np.array(list_bytes, dtype=np.int64), np.array(list_rows, dtype=np.int64), int(k * d * 4), ord_cal)

    _, _, _, lb_r, _, cb_r, oc_r = idxs[REF_K]
    tgt_b = cb_r + cand_fixed_b + float(np.mean(lb_r[oc_r[:, :REF_P]].sum(axis=1)))
    p_byte: Dict[int, int] = {REF_K: REF_P}
    for k in KS:
        if k == REF_K:
            continue
        _, _, _, lb_k, _, cb_k, oc_k = idxs[k]
        best_db, pb_k = float("inf"), 1
        for pt in range(1, k + 1):
            mb = cb_k + cand_fixed_b + float(np.mean(lb_k[oc_k[:, :pt]].sum(axis=1)))
            if abs(mb - tgt_b) < best_db:
                best_db, pb_k = abs(mb - tgt_b), pt
        p_byte[k] = pb_k

    def _run_online(k: int, p_use: int, q: np.ndarray) -> Tuple[np.ndarray, int, int, float]:
        cents, cids, lists, lb_arr, lr_arr, cb, _ = idxs[k]
        ts = time.perf_counter()
        cs = cents @ q
        order = cids[np.lexsort((cids, -cs))[:p_use]]
        cid_l, csc_l = [], []
        pb, rw = cb, 0
        for c in order:
            ci = int(c)
            idx_c, pc_c, sc_c = lists[ci]
            if idx_c.size == 0:
                continue
            pb += int(lb_arr[ci])
            rw += int(lr_arr[ci])
            cid_l.append(idx_c)
            csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        pb += int(cand.size * d * 4)
        tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
        return tk, pb, rw, (time.perf_counter() - ts) * 1000.0

    neg_ret_pct = float(np.mean([_ndcg10(_run_online(128, 1, Q[int(qi)])[0], doc_ids, qrels[q_ids[int(qi)]]) for qi in eval_idx]) / nd_ex_m * 100.0)
    neg_ok = neg_ret_pct < 90.0

    rng_o = np.random.default_rng(259021)
    n_ev = len(eval_idx)
    nd_m = {k: np.zeros(n_ev) for k in KS}
    b_m = {k: np.zeros(n_ev) for k in KS}
    r_m = {k: np.zeros(n_ev) for k in KS}
    l_m = {k: np.zeros(n_ev) for k in KS}
    for j, qi_v in enumerate(eval_idx):
        qi = int(qi_v)
        q = Q[qi]
        rels = qrels[q_ids[qi]]
        for k in rng_o.permutation(KS):
            ki = int(k)
            tk, pb, rw, ms = _run_online(ki, p_byte[ki], q)
            nd_m[ki][j] = _ndcg10(tk, doc_ids, rels)
            b_m[ki][j] = pb
            r_m[ki][j] = rw
            l_m[ki][j] = ms

    ref_b = float(np.mean(b_m[REF_K]))
    by_k: Dict[str, Any] = {}
    max_drift = 0.0
    for k in KS:
        mb = float(np.mean(b_m[k]))
        drift = (mb / ref_b - 1.0) * 100.0
        max_drift = max(max_drift, abs(drift))
        by_k[f"K{k}"] = {
            "p": p_byte[k],
            "mean_mb": round(mb / 1e6, 3),
            "mean_rows": round(float(np.mean(r_m[k])), 1),
            "drift_pct": round(drift, 2),
            "ret_pct": round(float(np.mean(nd_m[k]) / nd_ex_m * 100.0), 2),
            "p50_ms": round(float(np.percentile(l_m[k], 50)), 3),
            "p99_ms": round(float(np.percentile(l_m[k], 99)), 3),
        }
        print(f"  [trec-covid | K={k:3d}] p={p_byte[k]:3d} mb={by_k[f'K{k}']['mean_mb']}({drift:+.2f}%) rows={by_k[f'K{k}']['mean_rows']} ret={by_k[f'K{k}']['ret_pct']}% p50/p99={by_k[f'K{k}']['p50_ms']}/{by_k[f'K{k}']['p99_ms']}ms", flush=True)

    drift_ok = max_drift <= 2.5
    all_ok = drift_ok and neg_ok

    out = {
        "round": "259_part2_trec_covid_cal_eval",
        "commit": _git_head(),
        "review_commit": "f786f56",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "corpus": "trec-covid",
        "n_docs": int(n),
        "n_cal": int(len(cal_idx)),
        "n_eval": int(n_ev),
        "online_routing_timed": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "neg_control_k128_p1_ret_pct": round(neg_ret_pct, 2),
        "neg_control_below_90_ok": neg_ok,
        "max_abs_drift_pct": round(max_drift, 2),
        "drift_gate_ok": drift_ok,
        "by_k": by_k,
        "k256_minus_k128_ndcg_ci95": _paired_mean_ci(nd_m[256] - nd_m[128], seed=259022),
        "k256_minus_k128_p99_ms_ci95": _paired_p99_ci(l_m[256], l_m[128], seed=259023),
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R259p2 ok={all_ok} neg_p1={neg_ret_pct:.2f}% elapsed={out['elapsed_s']}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
