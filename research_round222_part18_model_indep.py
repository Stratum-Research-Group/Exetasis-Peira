#!/usr/bin/env python3
"""
research_round222_part18_model_indep.py — Round 222 Extended Programme
(#42 Embedding-model independence across 3 independent encoder families &
2 dimensionalities on the exact same BEIR `nq` 50,000-doc corpus from Part 17):
  - BAAI/bge-small-en-v1.5  (384-d, BGE query prefix)
  - intfloat/e5-small-v2    (384-d, E5 query:/passage: prefixes)
  - BAAI/bge-base-en-v1.5   (768-d, BGE query prefix)
Compared directly against Part 17's `sentence-transformers/all-MiniLM-L6-v2`
(384-d) baseline.

For each encoder:
  - Encodes the exact 50,000-doc `nq` corpus (seed 22243) & 3,452 queries
  - Runs the exact 5-seed protected p=9 protocol (`101..105`)
  - Computes Clopper-Pearson 95% upper bound (< 5% and < 1% gates),
    dormant Hit@10, active-only vs protected p=9 nDCG@10, and
    query-level FP32 vs FP64 outcome mismatches (17,260 pairs).

Writes runs_v3/research_round222_part18_model_indep/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import torch
from scipy.stats import beta  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part18_model_indep"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HF_HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

MODELS = [
    {
        "name": "BAAI/bge-small-en-v1.5",
        "path": HF_HUB / "models--BAAI--bge-small-en-v1.5" / "snapshots" / "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "q_prefix": "Represent this sentence for searching relevant passages: ",
        "d_prefix": "",
        "batch_size": 64,
    },
    {
        "name": "intfloat/e5-small-v2",
        "path": HF_HUB / "models--intfloat--e5-small-v2" / "snapshots" / "ffb93f3bd4047442299a41ebb6fa998a38507c52",
        "q_prefix": "query: ",
        "d_prefix": "passage: ",
        "batch_size": 64,
    },
    {
        "name": "BAAI/bge-base-en-v1.5",
        "path": HF_HUB / "models--BAAI--bge-base-en-v1.5" / "snapshots" / "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "q_prefix": "Represent this sentence for searching relevant passages: ",
        "d_prefix": "",
        "batch_size": 32,
    },
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def _ndcg_at_10(ranked_ids: List[int], rel: Set[int]) -> float:
    dcg = 0.0
    for r, did in enumerate(ranked_ids[:10]):
        if did in rel:
            dcg += 1.0 / math.log2(r + 2.0)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(10, len(rel))))
    return dcg / idcg if idcg > 0.0 else 0.0


def _eval_scores(S: np.ndarray, act_mask: np.ndarray, q_rel_idxs: List[Set[int]]):
    n_q = S.shape[0]
    act_idxs = np.flatnonzero(act_mask)
    dor_idxs = np.flatnonzero(~act_mask)
    top_a_pos = np.argpartition(-S[:, act_idxs], 10, axis=1)[:, :10]
    top_d_pos = np.argpartition(-S[:, dor_idxs], 10, axis=1)[:, :10]

    ao_arr = np.zeros(n_q, dtype=bool)
    p9_arr = np.zeros(n_q, dtype=bool)
    loss_arr = np.zeros(n_q, dtype=bool)
    dor_hit_arr = np.zeros(n_q, dtype=bool)
    ndcg_ao = 0.0
    ndcg_p9 = 0.0

    for qi in range(n_q):
        rel = q_rel_idxs[qi]
        cands = np.concatenate([act_idxs[top_a_pos[qi]], dor_idxs[top_d_pos[qi]]])
        c_sc = S[qi, cands].astype(np.float64)
        c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
        res_ao = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)]
        res_p9 = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=9, k=10)]
        ao_h = any((r in rel and act_mask[r]) for r in res_ao)
        p9_h = any((r in rel and act_mask[r]) for r in res_p9)
        ao_arr[qi] = ao_h
        p9_arr[qi] = p9_h
        loss_arr[qi] = (ao_h and not p9_h)
        dor_hit_arr[qi] = any((r in rel and not act_mask[r]) for r in res_p9)
        ndcg_ao += _ndcg_at_10(res_ao, rel)
        ndcg_p9 += _ndcg_at_10(res_p9, rel)

    return {
        "ao": ao_arr,
        "p9": p9_arr,
        "loss": loss_arr,
        "dor_hit": dor_hit_arr,
        "ndcg_ao": ndcg_ao / n_q,
        "ndcg_p9": ndcg_p9 / n_q,
    }


def _load_nq_corpus():
    ds_dir = BEIR_DIR / "nq"
    queries: Dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text", ""))

    qrels: Dict[str, Set[str]] = {}
    with (ds_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in queries:
                qrels.setdefault(str(row[0]), set()).add(str(row[1]))

    qids = sorted(qrels.keys())
    req_dids: Set[str] = set()
    for q in qids:
        req_dids.update(qrels[q])

    rng_samp = np.random.default_rng(22243)
    target_corpus = 50_000
    req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []
    bg_texts: Dict[str, str] = {}
    bg_need = max(0, target_corpus - len(req_dids))
    seen_bg = 0
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            if did in req_dids:
                req_texts[did] = txt
            elif bg_need > 0:
                seen_bg += 1
                if len(bg_ids) < bg_need:
                    bg_ids.append(did)
                    bg_texts[did] = txt
                else:
                    j = int(rng_samp.integers(0, seen_bg))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]
                        bg_ids[j] = did
                        bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    return doc_ids, doc_texts, valid_qids, q_texts, q_rel_idxs


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_texts, valid_qids, q_texts, q_rel_idxs = _load_nq_corpus()
    seeds = [101, 102, 103, 104, 105]
    results_models: List[Dict[str, Any]] = []

    for cfg in MODELS:
        tm = time.perf_counter()
        d_in = [cfg["d_prefix"] + t for t in doc_texts] if cfg["d_prefix"] else doc_texts
        q_in = [cfg["q_prefix"] + t for t in q_texts] if cfg["q_prefix"] else q_texts
        model = SentenceTransformer(str(cfg["path"]), device="cuda", local_files_only=True)
        D32 = model.encode(
            d_in, batch_size=cfg["batch_size"], normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype(np.float32)
        Q32 = model.encode(
            q_in, batch_size=cfg["batch_size"], normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype(np.float32)
        enc_s = round(time.perf_counter() - tm, 2)
        dim = int(D32.shape[1])

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        S32 = Q32 @ D32.T
        S64 = Q32.astype(np.float64) @ D32.astype(np.float64).T

        seed_rows: List[Dict[str, Any]] = []
        fp_mm = 0
        pairs = 0
        for seed in seeds:
            rng_p = np.random.default_rng(seed)
            act_mask = rng_p.random(len(doc_ids)) < 0.5
            r32 = _eval_scores(S32, act_mask, q_rel_idxs)
            r64 = _eval_scores(S64, act_mask, q_rel_idxs)
            mm = int(
                np.sum(r32["ao"] != r64["ao"])
                + np.sum(r32["p9"] != r64["p9"])
                + np.sum(r32["loss"] != r64["loss"])
            )
            fp_mm += mm
            pairs += len(valid_qids)
            bh = int(np.sum(r64["ao"]))
            ls = int(np.sum(r64["loss"]))
            dh = int(np.sum(r64["dor_hit"]))
            cp = _clopper_pearson_upper(ls, bh, alpha=0.05)
            seed_rows.append({
                "seed": seed,
                "baseline_hits": bh,
                "losses_p9": ls,
                "cp_95_upper": round(cp, 6),
                "dor_hit_rate": round(dh / len(valid_qids), 6),
                "ndcg10_ao": round(r64["ndcg_ao"], 5),
                "ndcg10_p9": round(r64["ndcg_p9"], 5),
                "fp32_fp64_mm": mm,
            })

        max_ub = max(r["cp_95_upper"] for r in seed_rows)
        mean_ao = float(np.mean([r["ndcg10_ao"] for r in seed_rows]))
        mean_p9 = float(np.mean([r["ndcg10_p9"] for r in seed_rows]))
        mean_dor = float(np.mean([r["dor_hit_rate"] for r in seed_rows]))
        mean_bh = float(np.mean([r["baseline_hits"] for r in seed_rows]))
        row = {
            "model": cfg["name"],
            "dim": dim,
            "encode_s": enc_s,
            "mean_baseline_hits": round(mean_bh, 1),
            "max_cp_95_upper": round(max_ub, 6),
            "gate_5pct_pass": bool(max_ub < 0.05),
            "gate_1pct_pass": bool(max_ub < 0.01),
            "mean_dormant_hit10_p9": round(mean_dor, 6),
            "mean_ndcg10_ao": round(mean_ao, 5),
            "mean_ndcg10_p9": round(mean_p9, 5),
            "rel_ndcg_gain_pct": round((mean_p9 - mean_ao) / mean_ao * 100.0, 2) if mean_ao > 0 else 0.0,
            "fp32_fp64_mismatches": fp_mm,
            "fp32_fp64_pairs": pairs,
            "seeds": seed_rows,
        }
        results_models.append(row)
        print(
            f"[#42] {cfg['name']} (d={dim}) enc={enc_s}s max_ub={max_ub:.5f} "
            f"gate5%={row['gate_5pct_pass']} gate1%={row['gate_1pct_pass']} "
            f"nDCG {mean_ao:.5f}->{mean_p9:.5f} (+{row['rel_ndcg_gain_pct']}%) mm={fp_mm}/{pairs}",
            flush=True,
        )
        del D32, Q32, S32, S64
        gc.collect()

    all_ok = all(r["gate_5pct_pass"] for r in results_models)
    payload: Dict[str, Any] = {
        "round": "222_part18_model_indep",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "dataset": "nq",
        "corpus_size": len(doc_ids),
        "n_valid_queries": len(valid_qids),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "reference_part17_minilm": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "dim": 384,
            "max_cp_95_upper": 0.005662,
            "mean_ndcg10_ao": 0.46624,
            "mean_ndcg10_p9": 0.84087,
            "fp32_fp64_mismatches": 0,
        },
        "models": results_models,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
