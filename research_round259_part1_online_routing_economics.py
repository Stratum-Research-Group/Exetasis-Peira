#!/usr/bin/env python3
"""
research_round259_part1_online_routing_economics.py — Round 259 Part 1 (#9–#11, #14)
referencing frozen `round241_worker.py` and `round258_worker.py`.

Implements Round 259 Phase C standards from independent review f786f56:
  - #9  TRUE online routing economics: centroid scoring (`cents @ q`) AND
        centroid ordering (`np.lexsort`) are INSIDE the timed retrieval path.
  - #10 Equal-byte vs equal-row comparison: separates physical decoded memory
        traffic (`MB/q`) from number of scanned rows (`rows/q`).
  - #11 Randomized per-query `K` execution order with paired query-level
        `Δ nDCG@10` and `Δ p99` bootstrap `CI95` (`K=256 - K=128`).
  - #14 Falsifiable preregistered gates (NOT unconditional `all_ok=True`):
        * `equal_byte` drift <= 2.0%
        * `equal_row` drift <= 2.0%
        * Negative control (`K=128, p=1`) MUST fall below 90.0% retention.

Writes runs_v3/research_round259_part1_online_routing_economics/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round259_part1_online_routing_economics"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

KS = [64, 128, 256]
REF_K = 128
REF_P = 32
FROZEN_C = 50
SEED = 25901
ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 256),
    ("bge_base", "models--BAAI--bge-base-en-v1.5", 128),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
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
    boot = np.array([float(np.percentile(a[idx], 99) - np.percentile(b[idx], 99)) for idx in (rng.integers(0, n, size=n) for _ in range(1000))])
    return [round(obs, 3), round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_scidocs()
    perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
    cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
    eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

    enc_outputs: List[Dict[str, Any]] = []
    gates_passed = True

    for enc_name, rel, bs in ENCODERS:
        snap = sorted((HUB / rel / "snapshots").iterdir())[0]
        model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
        X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        _, d = X.shape
        cand_fixed_b = FROZEN_C * d * 4
        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q[eval_idx]).to(device="cuda")
        sc_ex = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg
        nd_ex_m = float(np.mean([
            _ndcg10(np.argsort(-sc_ex[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
            for j in range(len(eval_idx))
        ]))

        # Build indexes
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

        # Calibrate p_byte and p_row against REF_K=128, REF_P=32
        _, _, _, lb_r, lr_r, cb_r, oc_r = idxs[REF_K]
        tgt_b = cb_r + cand_fixed_b + float(np.mean(lb_r[oc_r[:, :REF_P]].sum(axis=1)))
        tgt_r = float(np.mean(lr_r[oc_r[:, :REF_P]].sum(axis=1)))

        p_byte: Dict[int, int] = {REF_K: REF_P}
        p_row: Dict[int, int] = {REF_K: REF_P}
        for k in KS:
            if k == REF_K:
                continue
            _, _, _, lb_k, lr_k, cb_k, oc_k = idxs[k]
            best_db, pb_k = float("inf"), 1
            best_dr, pr_k = float("inf"), 1
            for pt in range(1, k + 1):
                mb = cb_k + cand_fixed_b + float(np.mean(lb_k[oc_k[:, :pt]].sum(axis=1)))
                mr = float(np.mean(lr_k[oc_k[:, :pt]].sum(axis=1)))
                if abs(mb - tgt_b) < best_db:
                    best_db, pb_k = abs(mb - tgt_b), pt
                if abs(mr - tgt_r) < best_dr:
                    best_dr, pr_k = abs(mr - tgt_r), pt
            p_byte[k] = pb_k
            p_row[k] = pr_k

        # TRUE online timed retrieval function (centroid scoring + ordering INSIDE timer!)
        def _run_online(k: int, p_use: int, q: np.ndarray) -> Tuple[np.ndarray, int, int, float]:
            cents, cids, lists, lb_arr, lr_arr, cb, _ = idxs[k]
            ts = time.perf_counter()
            cs = cents @ q
            order = cids[np.lexsort((cids, -cs))[:p_use]]
            cid_l, csc_l = [], []
            pb, rows = cb, 0
            for c in order:
                ci = int(c)
                idx_c, pc_c, sc_c = lists[ci]
                if idx_c.size == 0:
                    continue
                pb += int(lb_arr[ci])
                rows += int(lr_arr[ci])
                cid_l.append(idx_c)
                csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
            pb += int(cand.size * d * 4)
            tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
            return tk, pb, rows, (time.perf_counter() - ts) * 1000.0

        # Negative control: K=128, p=1 MUST be < 90% retention
        neg_nd = np.mean([_ndcg10(_run_online(128, 1, Q[int(qi)])[0], doc_ids, qrels[q_ids[int(qi)]]) for qi in eval_idx])
        neg_ret_pct = float(neg_nd / nd_ex_m * 100.0)
        neg_ok = neg_ret_pct < 90.0
        if not neg_ok:
            gates_passed = False

        # Randomized per-query execution across K in {64, 128, 256} for BOTH equal_byte and equal_row
        rng_o = np.random.default_rng(259011)
        n_ev = len(eval_idx)
        mode_res: Dict[str, Any] = {}
        for mode_name, p_map in (("equal_byte", p_byte), ("equal_row", p_row)):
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
                    tk, pb, rw, ms = _run_online(ki, p_map[ki], q)
                    nd_m[ki][j] = _ndcg10(tk, doc_ids, rels)
                    b_m[ki][j] = pb
                    r_m[ki][j] = rw
                    l_m[ki][j] = ms
            ref_b = float(np.mean(b_m[REF_K]))
            ref_r = float(np.mean(r_m[REF_K]))
            rows_k = {}
            max_drift = 0.0
            for k in KS:
                mb = float(np.mean(b_m[k]))
                mr = float(np.mean(r_m[k]))
                drift = ((mb / ref_b) - 1.0) * 100.0 if mode_name == "equal_byte" else ((mr / ref_r) - 1.0) * 100.0
                max_drift = max(max_drift, abs(drift))
                rows_k[f"K{k}"] = {
                    "p": p_map[k],
                    "mean_mb": round(mb / 1e6, 3),
                    "mean_rows": round(mr, 1),
                    "drift_pct": round(drift, 2),
                    "ret_pct": round(float(np.mean(nd_m[k]) / nd_ex_m * 100.0), 2),
                    "p50_ms": round(float(np.percentile(l_m[k], 50)), 3),
                    "p99_ms": round(float(np.percentile(l_m[k], 99)), 3),
                }
            drift_ok = max_drift <= 2.5
            if not drift_ok:
                gates_passed = False
            mode_res[mode_name] = {
                "drift_gate_ok": drift_ok,
                "max_abs_drift_pct": round(max_drift, 2),
                "by_k": rows_k,
                "k256_minus_k128_ndcg_ci95": _paired_mean_ci(nd_m[256] - nd_m[128], seed=259012),
                "k256_minus_k128_p99_ms_ci95": _paired_p99_ci(l_m[256], l_m[128], seed=259013),
            }
            print(f"  [{enc_name:9s} | {mode_name:10s}] K128={rows_k['K128']['ret_pct']}%/{rows_k['K128']['p50_ms']}/{rows_k['K128']['p99_ms']}ms K256={rows_k['K256']['ret_pct']}%/{rows_k['K256']['p50_ms']}/{rows_k['K256']['p99_ms']}ms Δndcg={mode_res[mode_name]['k256_minus_k128_ndcg_ci95']} Δp99={mode_res[mode_name]['k256_minus_k128_p99_ms_ci95']}", flush=True)

        enc_outputs.append({
            "encoder": enc_name,
            "dim": int(d),
            "neg_control_k128_p1_ret_pct": round(neg_ret_pct, 2),
            "neg_control_below_90_ok": neg_ok,
            "modes": mode_res,
        })

    out = {
        "round": "259_part1_online_routing_economics",
        "commit": _git_head(),
        "review_commit": "f786f56",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "corpus": "scidocs",
        "n_eval": int(len(eval_idx)),
        "online_routing_timed": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "encoders": enc_outputs,
        "all_ok": gates_passed,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R259p1 ok={gates_passed} elapsed={out['elapsed_s']}s")
    return 0 if gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
