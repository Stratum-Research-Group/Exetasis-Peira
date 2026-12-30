#!/usr/bin/env python3
"""
research_round261_part3_10seed_decomp.py — Round 261 Part 3 (#31–#32, #35)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch D items #31, #32, and #35 from review c1fd54b:
  - #31 Ten-seed hierarchical routing replication (`K=128` vs `K=256` across
        10 independent spherical k-means builds on BEIR `scidocs`, `minilm_l6`,
        `equal_byte` matched to `K=128, p=32`, online timing).
  - #32 Hierarchical variance decomposition separating query-level SD from
        index-build-seed SD for `Δ p50` and `Δ p99` (`K256 - K128`).
  - #35 Retrieval latency decomposition:
        `centroid_score_order`, `list_traverse_decode`, `candidate_select`,
        and `exact_rerank` (`ms/query`).

Writes runs_v3/research_round261_part3_10seed_decomp/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part3_10seed_decomp"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

SEEDS = list(range(26101, 26111))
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, doc_texts, q_ids, q_texts, _ = _load_scidocs()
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
    n_ev = len(eval_idx)

    dp50_seeds, dp99_seeds, dq_mean_seeds = [], [], []
    stage_totals = {
        128: {"route": [], "decode": [], "select": [], "rerank": []},
        256: {"route": [], "decode": [], "select": [], "rerank": []},
    }
    per_seed: List[Dict[str, Any]] = []

    for seed in SEEDS:
        idxs: Dict[int, Any] = {}
        for k in (128, 256):
            cents, labels = _spherical_kmeans(X, k, seed=seed + k, iters=10)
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
            cids = np.arange(k, dtype=np.int32)
            cs_cal = Q[cal_idx] @ cents.T
            ord_cal = np.array([cids[np.lexsort((cids, -cs_cal[j]))] for j in range(len(cal_idx))], dtype=np.int32)
            idxs[k] = (cents, cids, lists, np.array(list_bytes, dtype=np.int64), int(k * d * 4), ord_cal)

        _, _, _, lb_r, cb_r, oc_r = idxs[128]
        tgt_b = cb_r + cand_fixed_b + float(np.mean(lb_r[oc_r[:, :REF_P]].sum(axis=1)))
        _, _, _, lb_256, cb_256, oc_256 = idxs[256]
        p256 = min(range(1, 257), key=lambda pt: abs((cb_256 + cand_fixed_b + float(np.mean(lb_256[oc_256[:, :pt]].sum(axis=1)))) - tgt_b))

        lat = {128: np.zeros(n_ev), 256: np.zeros(n_ev)}
        st = {128: {"route": np.zeros(n_ev), "decode": np.zeros(n_ev), "select": np.zeros(n_ev), "rerank": np.zeros(n_ev)},
              256: {"route": np.zeros(n_ev), "decode": np.zeros(n_ev), "select": np.zeros(n_ev), "rerank": np.zeros(n_ev)}}

        rng_o = np.random.default_rng(seed * 7)
        for j, qi_v in enumerate(eval_idx):
            q = Q[int(qi_v)]
            for k, p_use in rng_o.permutation([(128, REF_P), (256, p256)]):
                ki, pi = int(k), int(p_use)
                cents, cids, lists, _, _, _ = idxs[ki]
                t_a = time.perf_counter()
                cs = cents @ q
                order = cids[np.lexsort((cids, -cs))[:pi]]
                t_b = time.perf_counter()
                cid_l, csc_l = [], []
                for c in order:
                    ci = int(c)
                    idx_c, pc_c, sc_c = lists[ci]
                    if idx_c.size == 0:
                        continue
                    cid_l.append(idx_c)
                    csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
                t_c = time.perf_counter()
                all_ids = np.concatenate(cid_l)
                all_sc = np.concatenate(csc_l)
                cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
                t_d = time.perf_counter()
                _ = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                t_e = time.perf_counter()
                st[ki]["route"][j] = (t_b - t_a) * 1000.0
                st[ki]["decode"][j] = (t_c - t_b) * 1000.0
                st[ki]["select"][j] = (t_d - t_c) * 1000.0
                st[ki]["rerank"][j] = (t_e - t_d) * 1000.0
                lat[ki][j] = (t_e - t_a) * 1000.0

        dp50 = float(np.percentile(lat[256], 50) - np.percentile(lat[128], 50))
        dp99 = float(np.percentile(lat[256], 99) - np.percentile(lat[128], 99))
        q_diff_sd = float(np.std(lat[256] - lat[128]))
        dp50_seeds.append(dp50)
        dp99_seeds.append(dp99)
        dq_mean_seeds.append(q_diff_sd)
        for ki in (128, 256):
            for sname in ("route", "decode", "select", "rerank"):
                stage_totals[ki][sname].append(float(np.mean(st[ki][sname])))
        per_seed.append({"seed": seed, "p256": int(p256), "dp50_ms": round(dp50, 3), "dp99_ms": round(dp99, 3), "query_diff_sd_ms": round(q_diff_sd, 3)})
        print(f"  [seed={seed}] p256={p256} dp50={dp50:+.3f}ms dp99={dp99:+.3f}ms q_sd={q_diff_sd:.3f}ms", flush=True)

    decomp_summary = {
        f"K{k}": {sname: round(float(np.mean(vals)), 4) for sname, vals in stage_totals[k].items()}
        for k in (128, 256)
    }
    out = {
        "round": "261_part3_10seed_decomp",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "scidocs",
        "encoder": "minilm_l6",
        "n_seeds": len(SEEDS),
        "n_eval": int(n_ev),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hierarchical_summary": {
            "dp50_mean_ms": round(float(np.mean(dp50_seeds)), 3),
            "dp50_between_seed_sd_ms": round(float(np.std(dp50_seeds)), 3),
            "dp99_mean_ms": round(float(np.mean(dp99_seeds)), 3),
            "dp99_between_seed_sd_ms": round(float(np.std(dp99_seeds)), 3),
            "mean_within_seed_query_diff_sd_ms": round(float(np.mean(dq_mean_seeds)), 3),
            "k256_faster_p50_seeds": int(sum(1 for x in dp50_seeds if x < 0)),
            "k256_faster_p99_seeds": int(sum(1 for x in dp99_seeds if x < 0)),
        },
        "stage_latency_decomposition_ms": decomp_summary,
        "per_seed": per_seed,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out["hierarchical_summary"], indent=2))
    print(json.dumps(decomp_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
