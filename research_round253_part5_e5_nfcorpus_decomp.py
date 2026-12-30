#!/usr/bin/env python3
"""
research_round253_part5_e5_nfcorpus_decomp.py — Round 253 Part 5 (#12)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Finds the exact worst seed in `[901..905]` for `nfcorpus | e5_small` under
  `p_fb=64` (from R252p8's `96.70%` min) and decomposes every lost nDCG@10
  query into:
    - centroid-routing miss (`probed=False`)
    - SQ4 candidate truncation (`probed=True, in_c50=False`)
    - rerank displacement (`in_c50=True`)
  Also tests `p_fb in {64, 72, 80, 96}` on all 5 seeds `[901..905]` to show
  which `p_fb` clears the `97.0%` floor.

Writes runs_v3/research_round253_part5_e5_nfcorpus_decomp/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part5_e5_nfcorpus_decomp"
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FRESH_SEEDS = [901, 902, 903, 904, 905]
P_SWEEP = [64, 72, 80, 96]
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_nfcorpus() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (NFC_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (NFC_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (NFC_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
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
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_nfcorpus()
    did_to_idx = {did: i for i, did in enumerate(doc_ids)}

    snap = sorted((HUB / "models--intfloat--e5-small-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    d = X.shape[1]
    n_q = len(q_ids)
    k = 128
    cids = np.arange(k, dtype=np.int32)

    Xg = torch.from_numpy(X).to(device="cuda")
    Qg = torch.from_numpy(Q).to(device="cuda")
    sc_all = (Qg @ Xg.T).cpu().numpy()
    del Xg, Qg
    nd_ex = np.zeros(n_q)
    ex_top10 = []
    for qi in range(n_q):
        tk = np.argsort(-sc_all[qi], kind="stable")[:10]
        ex_top10.append({int(x) for x in tk})
        nd_ex[qi] = _ndcg10(tk, doc_ids, qrels[q_ids[qi]])
    nd_ex_m = float(np.mean(nd_ex))

    sweep_rets: Dict[str, List[float]] = {str(p): [] for p in P_SWEEP}
    decomp_by_seed = {}
    for s in FRESH_SEEDS:
        cseed = int.from_bytes(hashlib.sha256(f"r252_p8_{s}_nfcorpus_e5_small".encode()).digest()[:4], "big")
        cents, labels = _spherical_kmeans(X, k, seed=cseed, iters=12)
        R = X - cents[labels]
        lists = []
        for c in range(k):
            idx = np.flatnonzero(labels == c).astype(np.int32)
            if idx.size == 0:
                lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
            else:
                pc, sc = _pack_sq4(R[idx])
                lists.append((idx, pc, sc))

        for p in P_SWEEP:
            nds = np.zeros(n_q)
            n_rt_miss = 0
            n_sq4_miss = 0
            n_rr_miss = 0
            for qi in range(n_q):
                q = Q[qi]
                cs = cents @ q
                sel = cids[np.lexsort((cids, -cs))[:p]]
                sel_set = {int(c) for c in sel}
                cid_l, csc_l = [], []
                for c in sel:
                    ci = int(c)
                    idx_c, pc_c, sc_c = lists[ci]
                    if idx_c.size == 0:
                        continue
                    cid_l.append(idx_c)
                    csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
                all_ids = np.concatenate(cid_l)
                all_sc = np.concatenate(csc_l)
                cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
                cand_set = {int(x) for x in cand}
                tk = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
                tk_set = {int(x) for x in tk}
                rels = qrels[q_ids[qi]]
                nds[qi] = _ndcg10(tk, doc_ids, rels)
                if p == 64 and nds[qi] < nd_ex[qi] - 1e-12:
                    for did in rels:
                        di = did_to_idx.get(did)
                        if di is None or di not in ex_top10[qi] or di in tk_set:
                            continue
                        if int(labels[di]) not in sel_set:
                            n_rt_miss += 1
                        elif di not in cand_set:
                            n_sq4_miss += 1
                        else:
                            n_rr_miss += 1
            ret = float(np.mean(nds) / nd_ex_m * 100.0)
            sweep_rets[str(p)].append(round(ret, 2))
            if p == 64:
                decomp_by_seed[str(s)] = {
                    "ret_pct": round(ret, 2),
                    "routing_misses": n_rt_miss,
                    "sq4_trunc_misses": n_sq4_miss,
                    "rerank_misses": n_rr_miss,
                }

    worst_seed = min(decomp_by_seed.keys(), key=lambda s_: decomp_by_seed[s_]["ret_pct"])
    print(f"Worst seed at p=64: {worst_seed} -> {decomp_by_seed[worst_seed]}")
    sweep_summary = {
        str(p): {"mean": round(float(np.mean(v)), 2), "min": round(float(np.min(v)), 2), "meets_97": bool(min(v) >= 97.0)}
        for p, v in sweep_rets.items()
    }
    for p, sv in sweep_summary.items():
        print(f"  p={p}: mean={sv['mean']}% min={sv['min']}% meets_97={sv['meets_97']}")

    payload: Dict[str, Any] = {
        "round": "253_part5_e5_nfcorpus_decomp",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "worst_seed_p64": worst_seed,
        "p64_decomp_by_seed": decomp_by_seed,
        "p_sweep_summary": sweep_summary,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p5 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
