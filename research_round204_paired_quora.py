#!/usr/bin/env python3
"""
research_round204_paired_quora.py — Follow-up 1:
  True query-level PAIRED reduced (50,000 docs) vs full (522,931 docs) Quora
  uncertainty analysis on the exact `2,000` sorted test queries (`[0:2000]`)
  and 5 archiving seeds `(101..105)` with `frac=0.35`, using a single GPU
  encoding pass of `all-MiniLM-L6-v2` (FP16 storage, FP32 scoring).

  Reports per policy (`global_p0`, `p7_merged`, `p8_merged`, `p9_merged`):
    - Exact query-level paired mean delta (`full - reduced`) averaged over seeds
    - Exact paired SE and 95% t-interval
    - Exact paired bootstrap 95% CI (10,000 resamples, seed=20414)
    - Exact query-level dormant Hit@10 and nDCG@10 discordant counts

Writes runs_v3/research_round204_paired_quora/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round204_paired_quora"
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


def _paired_stats(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000) -> Dict[str, float]:
    n = int(diffs.shape[0])
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    t_lo = mean - 1.96115 * se
    t_hi = mean + 1.96115 * se
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean_delta": round(mean, 5),
        "paired_se": round(se, 5),
        "t95_lo": round(t_lo, 5),
        "t95_hi": round(t_hi, 5),
        "boot95_lo": round(float(b_lo), 5),
        "boot95_hi": round(float(b_hi), 5),
    }


@torch.no_grad()
def _score_corpus(
    D_gpu: torch.Tensor,
    Q_gpu: torch.Tensor,
    doc_indices_map: np.ndarray,  # maps local pos -> global doc id (for identical seed masks)
    act_mask_global: np.ndarray,
    q_rel_globals: List[Set[int]],
    policies: tuple[str, ...],
    p_map: Dict[str, int],
) -> Dict[str, Dict[str, np.ndarray]]:
    n_q = Q_gpu.shape[0]
    local_act = act_mask_global[doc_indices_map]
    act_pos = np.flatnonzero(local_act)
    dor_pos = np.flatnonzero(~local_act)
    act_pos_gpu = torch.from_numpy(act_pos).cuda()
    dor_pos_gpu = torch.from_numpy(dor_pos).cuda()

    D_act = D_gpu[act_pos_gpu]
    D_dor = D_gpu[dor_pos_gpu]
    top_a_idx_l, top_a_sc_l, top_d_idx_l, top_d_sc_l = [], [], [], []
    qbs = 250
    for qs in range(0, n_q, qbs):
        Qb = Q_gpu[qs:qs + qbs]
        va, ia = torch.topk((Qb @ D_act.T).float(), k=10, dim=1)
        top_a_idx_l.append(doc_indices_map[act_pos[ia.cpu().numpy()]])
        top_a_sc_l.append(va.cpu().numpy())
        vd, id_ = torch.topk((Qb @ D_dor.T).float(), k=10, dim=1)
        top_d_idx_l.append(doc_indices_map[dor_pos[id_.cpu().numpy()]])
        top_d_sc_l.append(vd.cpu().numpy())
    del D_act, D_dor, act_pos_gpu, dor_pos_gpu

    top_a_idx = np.concatenate(top_a_idx_l, axis=0)
    top_a_sc = np.concatenate(top_a_sc_l, axis=0)
    top_d_idx = np.concatenate(top_d_idx_l, axis=0)
    top_d_sc = np.concatenate(top_d_sc_l, axis=0)

    out: Dict[str, Dict[str, np.ndarray]] = {
        p: {
            "ndcg10": np.zeros(n_q, dtype=np.float64),
            "dor_hit": np.zeros(n_q, dtype=np.float64),
            "dor_elig": np.zeros(n_q, dtype=bool),
            "act_loss": np.zeros(n_q, dtype=np.float64),
            "ao_hit": np.zeros(n_q, dtype=bool),
        }
        for p in policies
    }
    c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
    for qi in range(n_q):
        rel = q_rel_globals[qi]
        d_elig = any(not act_mask_global[r] for r in rel)
        cands = np.concatenate([top_a_idx[qi], top_d_idx[qi]])
        c_sc = np.concatenate([top_a_sc[qi], top_d_sc[qi]]).astype(np.float64)
        ord_ao = select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)
        res_ao = [int(cands[i]) for i in ord_ao]
        ao_hit = any((r in rel and act_mask_global[r]) for r in res_ao)
        for pol in policies:
            ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_map[pol], k=10)
            res_p = [int(cands[i]) for i in ord_p]
            out[pol]["ndcg10"][qi] = _ndcg_at_10(res_p, rel)
            out[pol]["dor_elig"][qi] = d_elig
            out[pol]["dor_hit"][qi] = 1.0 if any((r in rel and not act_mask_global[r]) for r in res_p) else 0.0
            out[pol]["ao_hit"][qi] = ao_hit
            out[pol]["act_loss"][qi] = 1.0 if (ao_hit and not any((r in rel and act_mask_global[r]) for r in res_p)) else 0.0
    return out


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
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in quora_queries:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    selected_qids = sorted(qrels.keys())[:2000]
    req_dids: Set[str] = set()
    for qid in selected_qids:
        req_dids.update(qrels[qid])

    doc_ids: List[str] = []
    doc_texts: List[str] = []
    rng_sub = np.random.default_rng(19105)
    bg_need = max(0, 50_000 - len(req_dids))
    bg_globals: List[int] = []
    seen_bg = 0
    with (qdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for g_idx, line in enumerate(f):
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_ids.append(did)
            doc_texts.append(f"{title} {body}".strip() if title else body)
            if did not in req_dids and bg_need > 0:
                seen_bg += 1
                if len(bg_globals) < bg_need:
                    bg_globals.append(g_idx)
                else:
                    j = int(rng_sub.integers(0, seen_bg))
                    if j < bg_need:
                        bg_globals[j] = g_idx

    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    req_globals = sorted(did_to_idx[d] for d in req_dids if d in did_to_idx)
    red_indices = np.asarray(req_globals + bg_globals, dtype=np.int64)
    full_indices = np.arange(n_docs, dtype=np.int64)

    valid_qids = [q for q in selected_qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [quora_queries[q] for q in valid_qids]
    q_rel_globals = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    n_q = len(valid_qids)

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D_chunks: List[torch.Tensor] = []
    bs = 1024
    for start in range(0, n_docs, bs):
        emb = model.encode(
            doc_texts[start:start + bs],
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        D_chunks.append(torch.from_numpy(emb.astype(np.float16)).cuda())
    D_full_gpu = torch.cat(D_chunks, dim=0)
    del D_chunks
    D_red_gpu = D_full_gpu[torch.from_numpy(red_indices).cuda()]
    Q_np = model.encode(
        q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float16)
    Q_gpu = torch.from_numpy(Q_np).cuda()
    enc_s = round(time.perf_counter() - t_enc, 2)

    policies = ("global_p0", "p7_merged", "p8_merged", "p9_merged")
    p_map = {"global_p0": 0, "p7_merged": 7, "p8_merged": 8, "p9_merged": 9}
    seeds = (101, 102, 103, 104, 105)

    ndcg_diff_sum = {p: np.zeros(n_q, dtype=np.float64) for p in policies}
    dor_diff_sum = {p: np.zeros(n_q, dtype=np.float64) for p in policies}
    dor_cnt = {p: np.zeros(n_q, dtype=np.float64) for p in policies}
    lost_in_full = {p: 0 for p in policies}
    gained_in_full = {p: 0 for p in policies}

    for seed in seeds:
        act_mask_global = np.random.default_rng(seed).random(n_docs) >= 0.35
        r_red = _score_corpus(D_red_gpu, Q_gpu, red_indices, act_mask_global, q_rel_globals, policies, p_map)
        r_full = _score_corpus(D_full_gpu, Q_gpu, full_indices, act_mask_global, q_rel_globals, policies, p_map)
        for pol in policies:
            ndcg_diff_sum[pol] += (r_full[pol]["ndcg10"] - r_red[pol]["ndcg10"])
            elig = r_red[pol]["dor_elig"]
            d_r = r_red[pol]["dor_hit"]
            d_f = r_full[pol]["dor_hit"]
            dor_diff_sum[pol][elig] += (d_f[elig] - d_r[elig])
            dor_cnt[pol][elig] += 1.0
            lost_in_full[pol] += int(np.sum((d_r[elig] == 1.0) & (d_f[elig] == 0.0)))
            gained_in_full[pol] += int(np.sum((d_r[elig] == 0.0) & (d_f[elig] == 1.0)))

    rng_boot = np.random.default_rng(20414)
    pol_results: Dict[str, Any] = {}
    for pol in policies:
        ndcg_q = ndcg_diff_sum[pol] / len(seeds)
        has_d = dor_cnt[pol] > 0
        dor_q = dor_diff_sum[pol][has_d] / dor_cnt[pol][has_d]
        pol_results[pol] = {
            "ndcg10_paired_full_minus_red": _paired_stats(ndcg_q, rng_boot),
            "dormant_hit10_paired_full_minus_red": _paired_stats(dor_q, rng_boot),
            "dormant_discordant_lost_in_full": lost_in_full[pol],
            "dormant_discordant_gained_in_full": gained_in_full[pol],
        }

    payload: Dict[str, Any] = {
        "round": "204_paired_quora_50k_vs_523k",
        "commit": _git_head(),
        "review_commit": "ccfb892",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round204_worker.py"),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs_reduced": int(red_indices.shape[0]),
        "n_docs_full": int(n_docs),
        "n_queries": n_q,
        "seeds": list(seeds),
        "policies": pol_results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R204 paired Quora done enc={enc_s}s total={payload['elapsed_s']}s n_q={n_q}")
    for pol, d in pol_results.items():
        nd = d["ndcg10_paired_full_minus_red"]
        dh = d["dormant_hit10_paired_full_minus_red"]
        print(
            f"  {pol:10s} d_ndcg={nd['mean_delta']:+.5f} [{nd['boot95_lo']:+.5f},{nd['boot95_hi']:+.5f}] "
            f"d_dor={dh['mean_delta']:+.5f} [{dh['boot95_lo']:+.5f},{dh['boot95_hi']:+.5f}] "
            f"lost={d['dormant_discordant_lost_in_full']} gained={d['dormant_discordant_gained_in_full']}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
