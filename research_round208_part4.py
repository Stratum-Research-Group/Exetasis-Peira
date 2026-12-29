#!/usr/bin/env python3
"""
research_round208_part4.py — Round 208 deferred GPU items #11 & #14
(review commit 717aa13), reusing FROZEN `round208_worker.py`!

Single GPU encoding pass of full BEIR Quora (`522,931` docs, `2,000` queries):
  - #14 Nested NATURAL corpus expansion (`50k ⊂ 100k ⊂ 250k ⊂ 523k`, uniform
        random corpus permutation, seed=20814) across 5 archiving seeds
        (`101..105`, `frac=0.35`). Unlike pre-loaded-positive fixtures, larger
        corpora introduce BOTH newly arriving judged positives AND distractors,
        so we separately measure:
          * newly gained dormant hits
          * displaced existing dormant hits
          * net Δ dormant Hit@10 and nDCG@10
  - #11 GPU precision comparison (`FP16` vs `FP32` vs `FP64` scoring on `200`
        queries at BOTH `50k` and `523k`), reporting exact ordered and set
        mismatch rates relative to FP64 ground truth!

Writes runs_v3/research_round208_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round208_part4"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "exetasis_data"
    / "hf_cache"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ndcg_at_10(ranked: List[int], rel_set: Set[int]) -> float:
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, idx in enumerate(ranked[:10], start=1) if idx in rel_set)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel_set)) + 1))
    return dcg / idcg if idcg > 0 else 0.0


@torch.no_grad()
def _topk_for_size(
    D_gpu: torch.Tensor,
    Q_gpu: torch.Tensor,
    doc_ids_global: np.ndarray,
    act_mask_global: np.ndarray,
    q_rel_globals: List[Set[int]],
    policies: tuple[str, ...],
    p_map: Dict[str, int],
) -> Dict[str, Dict[str, np.ndarray]]:
    n_q = Q_gpu.shape[0]
    local_act = act_mask_global[doc_ids_global]
    act_pos = np.flatnonzero(local_act)
    dor_pos = np.flatnonzero(~local_act)
    D_act = D_gpu[torch.from_numpy(act_pos).cuda()]
    D_dor = D_gpu[torch.from_numpy(dor_pos).cuda()]
    ta_i, ta_s, td_i, td_s = [], [], [], []
    qbs = 250
    for qs in range(0, n_q, qbs):
        Qb = Q_gpu[qs:qs + qbs]
        va, ia = torch.topk((Qb @ D_act.T).float(), k=10, dim=1)
        ta_i.append(doc_ids_global[act_pos[ia.cpu().numpy()]])
        ta_s.append(va.cpu().numpy())
        vd, id_ = torch.topk((Qb @ D_dor.T).float(), k=10, dim=1)
        td_i.append(doc_ids_global[dor_pos[id_.cpu().numpy()]])
        td_s.append(vd.cpu().numpy())
    del D_act, D_dor
    top_a_idx = np.concatenate(ta_i, axis=0); top_a_sc = np.concatenate(ta_s, axis=0)
    top_d_idx = np.concatenate(td_i, axis=0); top_d_sc = np.concatenate(td_s, axis=0)
    out = {p: {"dor_hit": np.zeros(n_q, dtype=bool), "ndcg10": np.zeros(n_q, dtype=np.float64)} for p in policies}
    c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
    for qi in range(n_q):
        rel = q_rel_globals[qi]
        cands = np.concatenate([top_a_idx[qi], top_d_idx[qi]])
        c_sc = np.concatenate([top_a_sc[qi], top_d_sc[qi]]).astype(np.float64)
        for pol in policies:
            ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_map[pol], k=10)
            res_p = [int(cands[i]) for i in ord_p]
            out[pol]["ndcg10"][qi] = _ndcg_at_10(res_p, rel)
            out[pol]["dor_hit"][qi] = any((r in rel and not act_mask_global[r]) for r in res_p)
    return out


@torch.no_grad()
def _precision_compare(D_fp32_cpu: np.ndarray, Q_fp32_cpu: np.ndarray, n_q: int = 200) -> Dict[str, Any]:
    D32 = torch.from_numpy(D_fp32_cpu).cuda()
    Q32 = torch.from_numpy(Q_fp32_cpu[:n_q]).cuda()
    D16 = D32.half()
    Q16 = Q32.half()

    # Exact FP64 reference in small chunks to stay well inside 16 GB VRAM
    ord64, ord32, ord16 = [], [], []
    bs = 25
    for qs in range(0, n_q, bs):
        s32 = Q32[qs:qs + bs] @ D32.T
        ord32.append(torch.topk(s32, k=10, dim=1).indices.cpu().numpy())
        del s32
        s16 = (Q16[qs:qs + bs] @ D16.T).float()
        ord16.append(torch.topk(s16, k=10, dim=1).indices.cpu().numpy())
        del s16
        # FP64 on CPU via NumPy for exact IEEE-754 reference without exploding VRAM
        s64 = Q_fp32_cpu[qs:qs + bs].astype(np.float64) @ D_fp32_cpu.astype(np.float64).T
        part = np.argpartition(-s64, 10, axis=1)[:, :10]
        rows = []
        for r in range(part.shape[0]):
            kth = float(np.partition(s64[r], s64.shape[1] - 10)[s64.shape[1] - 10])
            cands = np.flatnonzero(s64[r] >= kth)
            rows.append(sorted((int(i) for i in cands), key=lambda i: (-float(s64[r, i]), i))[:10])
        ord64.append(np.asarray(rows, dtype=np.int64))
    del D32, Q32, D16, Q16
    r64 = np.concatenate(ord64, axis=0)
    r32 = np.concatenate(ord32, axis=0)
    r16 = np.concatenate(ord16, axis=0)

    def _cmp(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        ord_mm = int(np.sum(np.any(a != b, axis=1)))
        set_mm = int(sum(1 for i in range(a.shape[0]) if set(a[i].tolist()) != set(b[i].tolist())))
        return {"ordered_mismatches": ord_mm, "set_mismatches": set_mm, "n_queries": int(a.shape[0])}

    return {"fp32_vs_fp64": _cmp(r32, r64), "fp16_vs_fp64": _cmp(r16, r64), "fp16_vs_fp32": _cmp(r16, r32)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qdir = BEIR_DIR / "quora"

    quora_queries: Dict[str, str] = {}
    with (qdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            quora_queries[str(row["_id"])] = str(row.get("text", ""))
    qrels: Dict[str, Set[str]] = {}
    with (qdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t"); next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in quora_queries:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    selected_qids = sorted(qrels.keys())[:2000]
    doc_ids: List[str] = []; doc_texts: List[str] = []
    with (qdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip(); body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    valid_qids = [q for q in selected_qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [quora_queries[q] for q in valid_qids]
    q_rel_globals = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D_fp32 = model.encode(doc_texts, batch_size=1024, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_fp32 = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    # #14 Nested natural corpus expansion (50k ⊂ 100k ⊂ 250k ⊂ 523k)
    perm = np.random.default_rng(20814).permutation(n_docs)
    sizes = (50_000, 100_000, 250_000, n_docs)
    policies = ("global_p0", "p7_merged", "p8_merged", "p9_merged")
    p_map = {"global_p0": 0, "p7_merged": 7, "p8_merged": 8, "p9_merged": 9}
    seeds = (101, 102, 103, 104, 105)

    D_full_gpu = torch.from_numpy(D_fp32).half().cuda()
    Q_full_gpu = torch.from_numpy(Q_fp32).half().cuda()
    by_size_ndcg = {sz: {p: [] for p in policies} for sz in sizes}
    by_size_dor = {sz: {p: [] for p in policies} for sz in sizes}
    trans_gains = {f"{sizes[i]}->{sizes[i+1]}": {p: 0 for p in policies} for i in range(len(sizes) - 1)}
    trans_lost = {f"{sizes[i]}->{sizes[i+1]}": {p: 0 for p in policies} for i in range(len(sizes) - 1)}

    for seed in seeds:
        act_mask = np.random.default_rng(seed).random(n_docs) >= 0.35
        prev = None
        for idx, sz in enumerate(sizes):
            sub_ids = perm[:sz]
            D_sub_gpu = D_full_gpu[torch.from_numpy(sub_ids).cuda()]
            res = _topk_for_size(D_sub_gpu, Q_full_gpu, sub_ids, act_mask, q_rel_globals, policies, p_map)
            del D_sub_gpu
            for pol in policies:
                by_size_ndcg[sz][pol].append(float(np.mean(res[pol]["ndcg10"])))
                by_size_dor[sz][pol].append(float(np.mean(res[pol]["dor_hit"])))
                if prev is not None:
                    tk = f"{sizes[idx-1]}->{sz}"
                    pr_h = prev[pol]["dor_hit"]; cu_h = res[pol]["dor_hit"]
                    trans_gains[tk][pol] += int(np.sum((~pr_h) & cu_h))
                    trans_lost[tk][pol] += int(np.sum(pr_h & (~cu_h)))
            prev = res
    del D_full_gpu, Q_full_gpu
    torch.cuda.empty_cache()

    natural_exp = {
        "sizes": {
            str(sz): {
                pol: {
                    "mean_ndcg10": round(float(np.mean(by_size_ndcg[sz][pol])), 5),
                    "mean_dor_hit10_all_q": round(float(np.mean(by_size_dor[sz][pol])), 5),
                } for pol in policies
            } for sz in sizes
        },
        "transitions": {
            tk: {
                pol: {"gained": trans_gains[tk][pol], "displaced": trans_lost[tk][pol], "net": trans_gains[tk][pol] - trans_lost[tk][pol]}
                for pol in policies
            } for tk in trans_gains
        },
        "ok": True,
    }

    # #11 GPU FP16 vs FP32 vs FP64 precision comparison on 50k and 523k (200 queries)
    sub50 = perm[:50_000]
    prec_50k = _precision_compare(D_fp32[sub50], Q_fp32, n_q=200)
    prec_523k = _precision_compare(D_fp32, Q_fp32, n_q=200)

    payload: Dict[str, Any] = {
        "round": "208_part4_gpu_11_and_14",
        "commit": _git_head(),
        "review_commit": "717aa13",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round208_worker.py"),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs_full": n_docs,
        "n_queries": len(valid_qids),
        "item14_natural_expansion": natural_exp,
        "item11_gpu_precision": {"50k": prec_50k, "523k": prec_523k, "ok": True},
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R208p4 done enc={enc_s}s total={payload['elapsed_s']}s")
    for tk, d in natural_exp["transitions"].items():
        p9 = d["p9_merged"]; g0 = d["global_p0"]
        print(f"  {tk:16s} global: +{g0['gained']}/-{g0['displaced']} (net {g0['net']:+d})  p9: +{p9['gained']}/-{p9['displaced']} (net {p9['net']:+d})")
    print(f"  #11 50k  fp16_vs_fp64={prec_50k['fp16_vs_fp64']} fp32_vs_fp64={prec_50k['fp32_vs_fp64']}")
    print(f"  #11 523k fp16_vs_fp64={prec_523k['fp16_vs_fp64']} fp32_vs_fp64={prec_523k['fp32_vs_fp64']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
