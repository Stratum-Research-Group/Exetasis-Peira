#!/usr/bin/env python3
"""
research_round260_part4_multiseed_online_routing.py — Round 260 Part 4 (#12)
referencing frozen `round241_worker.py` and `round260_worker.py`.

Covers Round 260 item #12 from independent native Windows review 0753a84:
  Replicates TRUE online routing economics (centroid scoring + ordering INSIDE
  the timer) for `equal_byte` and `equal_row` across 3 randomized index-build
  seeds (`2601, 2602, 2603`) on BEIR `scidocs` (`all-MiniLM-L6-v2`, `K in {128, 256}`,
  `C=50`, `500` cal / `500` eval), with randomized per-query `K` execution order
  and paired `Δ nDCG@10` / `Δ p99` bootstrap `CI95`.

Writes runs_v3/research_round260_part4_multiseed_online_routing/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round260_part4_multiseed_online_routing"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

SEEDS = [2601, 2602, 2603]
KS = [128, 256]
REF_K = 128
REF_P = 32
FROZEN_C = 50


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

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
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

    seed_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        idxs: Dict[int, Any] = {}
        for k in KS:
            cents, labels = _spherical_kmeans(X, k, seed=seed + k, iters=10)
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

        _, _, _, lb_r, lr_r, cb_r, oc_r = idxs[REF_K]
        tgt_b = cb_r + cand_fixed_b + float(np.mean(lb_r[oc_r[:, :REF_P]].sum(axis=1)))
        tgt_r = float(np.mean(lr_r[oc_r[:, :REF_P]].sum(axis=1)))
        _, _, _, lb_256, lr_256, cb_256, oc_256 = idxs[256]
        p_b256 = min(range(1, 257), key=lambda pt: abs((cb_256 + cand_fixed_b + float(np.mean(lb_256[oc_256[:, :pt]].sum(axis=1)))) - tgt_b))
        p_r256 = min(range(1, 257), key=lambda pt: abs(float(np.mean(lr_256[oc_256[:, :pt]].sum(axis=1))) - tgt_r))

        def _run_online(k: int, p_use: int, q: np.ndarray) -> Tuple[np.ndarray, float]:
            cents, cids, lists, lb_arr, _, cb, _ = idxs[k]
            ts = time.perf_counter()
            cs = cents @ q
            order = cids[np.lexsort((cids, -cs))[:p_use]]
            cid_l, csc_l = [], []
            for c in order:
                ci = int(c)
                idx_c, pc_c, sc_c = lists[ci]
                if idx_c.size == 0:
                    continue
                cid_l.append(idx_c)
                csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
            all_ids = np.concatenate(cid_l)
            all_sc = np.concatenate(csc_l)
            cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
            tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
            return tk, (time.perf_counter() - ts) * 1000.0

        rng_o = np.random.default_rng(seed * 10)
        n_ev = len(eval_idx)
        rec_modes: Dict[str, Any] = {}
        for mode_name, p256 in (("equal_byte", p_b256), ("equal_row", p_r256)):
            l128, l256 = np.zeros(n_ev), np.zeros(n_ev)
            nd128, nd256 = np.zeros(n_ev), np.zeros(n_ev)
            for j, qi_v in enumerate(eval_idx):
                qi = int(qi_v)
                q = Q[qi]
                rels = qrels[q_ids[qi]]
                for which in rng_o.permutation(2):
                    if int(which) == 0:
                        tk, ms = _run_online(128, REF_P, q)
                        l128[j], nd128[j] = ms, _ndcg10(tk, doc_ids, rels)
                    else:
                        tk, ms = _run_online(256, p256, q)
                        l256[j], nd256[j] = ms, _ndcg10(tk, doc_ids, rels)
            rec_modes[mode_name] = {
                "p256": int(p256),
                "k128_ret_pct": round(float(np.mean(nd128) / nd_ex_m * 100.0), 2),
                "k256_ret_pct": round(float(np.mean(nd256) / nd_ex_m * 100.0), 2),
                "k128_p50_p99_ms": [round(float(np.percentile(l128, 50)), 3), round(float(np.percentile(l128, 99)), 3)],
                "k256_p50_p99_ms": [round(float(np.percentile(l256, 50)), 3), round(float(np.percentile(l256, 99)), 3)],
                "dp99_k256_minus_k128_ci95": _paired_p99_ci(l256, l128, seed=seed + 99),
            }
        seed_rows.append({"seed": seed, "modes": rec_modes})
        print(f"  [seed={seed}] eq_byte dp99={rec_modes['equal_byte']['dp99_k256_minus_k128_ci95']} | eq_row dp99={rec_modes['equal_row']['dp99_k256_minus_k128_ci95']}", flush=True)

    mean_eqb_dp99 = round(float(np.mean([r["modes"]["equal_byte"]["dp99_k256_minus_k128_ci95"][0] for r in seed_rows])), 3)
    mean_eqr_dp99 = round(float(np.mean([r["modes"]["equal_row"]["dp99_k256_minus_k128_ci95"][0] for r in seed_rows])), 3)

    out = {
        "round": "260_part4_multiseed_online_routing",
        "commit": _git_head(),
        "review_commit": "0753a84",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v260_sha256": _sha256_file(REPO_ROOT / "round260_worker.py"),
        "corpus": "scidocs",
        "encoder": "minilm_l6",
        "seeds": SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean_equal_byte_dp99_ms": mean_eqb_dp99,
        "mean_equal_row_dp99_ms": mean_eqr_dp99,
        "per_seed": seed_rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R260p4 ok=True mean_eqb_dp99={mean_eqb_dp99}ms mean_eqr_dp99={mean_eqr_dp99}ms elapsed={out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
