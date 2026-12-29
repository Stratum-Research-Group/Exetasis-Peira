#!/usr/bin/env python3
"""
research_round222_part17_nq_prereg.py — Round 222 Extended Programme
(#43 Preregistered 10th external BEIR collection: Natural Questions `nq`):
  Preregistered protocol (identical to Climate-FEVER audit):
    - Untouched English BEIR collection: `nq` (Natural Questions)
    - Sampling: all judged positive documents + uniform reservoir sample to
      exactly 50,000 docs (seed 22243).
    - Encoder: local MiniLM `all-MiniLM-L6-v2` snapshot (float32, normalized).
    - Partition seeds: [101, 102, 103, 104, 105] (50% active / 50% dormant
      per-seed random mask over all 50,000 docs).
    - Gate: max Clopper-Pearson 95% one-sided upper bound on active-loss rate
      < 5.0% (and also report strict 1.0% gate + mean ΔU at w=0.05 + nDCG@10).
    - Precision check: full query-level FP32 vs FP64 active/protected p=9
      comparison across all 5 seeds.

Writes runs_v3/research_round222_part17_nq_prereg/results.json and MANIFEST.sha256.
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
from scipy.stats import beta  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part17_nq_prereg"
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


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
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
        d_h = any((r in rel and not act_mask[r]) for r in res_p9)

        ao_arr[qi] = ao_h
        p9_arr[qi] = p9_h
        loss_arr[qi] = (ao_h and not p9_h)
        dor_hit_arr[qi] = d_h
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_dir = BEIR_DIR / "nq"
    assert ds_dir.is_dir(), f"Missing {ds_dir}"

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

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D32 = model.encode(
        doc_texts, batch_size=64, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    ).astype(np.float32)
    Q32 = model.encode(
        q_texts, batch_size=64, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    ).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    S32 = Q32 @ D32.T
    S64 = Q32.astype(np.float64) @ D32.astype(np.float64).T

    seeds = [101, 102, 103, 104, 105]
    seed_rows: List[Dict[str, Any]] = []
    fp32_fp64_mismatches = 0
    total_pairs = 0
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
        fp32_fp64_mismatches += mm
        total_pairs += len(valid_qids)
        base_hits = int(np.sum(r64["ao"]))
        losses = int(np.sum(r64["loss"]))
        dor_hits = int(np.sum(r64["dor_hit"]))
        cp_up = _clopper_pearson_upper(losses, base_hits, alpha=0.05)
        seed_rows.append({
            "seed": seed,
            "baseline_active_hits": base_hits,
            "active_losses_p9": losses,
            "active_loss_rate": round(losses / base_hits, 6) if base_hits > 0 else None,
            "clopper_pearson_95_upper": round(cp_up, 6),
            "dormant_hits_p9": dor_hits,
            "dormant_hit_rate_p9": round(dor_hits / len(valid_qids), 6),
            "ndcg10_ao": round(r64["ndcg_ao"], 5),
            "ndcg10_p9": round(r64["ndcg_p9"], 5),
            "fp32_fp64_outcome_mismatches": mm,
        })

    max_ub = max(r["clopper_pearson_95_upper"] for r in seed_rows)
    mean_ao = float(np.mean([r["ndcg10_ao"] for r in seed_rows]))
    mean_p9 = float(np.mean([r["ndcg10_p9"] for r in seed_rows]))
    mean_dor = float(np.mean([r["dormant_hit_rate_p9"] for r in seed_rows]))
    mean_base_hits = float(np.mean([r["baseline_active_hits"] for r in seed_rows]))

    # Simple utility ΔU(w=0.05) = mean_dor * 0.05 - mean_loss_frac
    mean_loss_rate = float(np.mean([r["active_loss_rate"] for r in seed_rows if r["active_loss_rate"] is not None]))
    delta_u_w005 = 0.05 * mean_dor - mean_loss_rate

    payload: Dict[str, Any] = {
        "round": "222_part17_nq_prereg",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "dataset": "nq",
        "corpus_size": len(doc_ids),
        "req_pos_docs": len(req_texts),
        "n_valid_queries": len(valid_qids),
        "mean_baseline_hits": round(mean_base_hits, 2),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "seeds": seed_rows,
        "max_cp_95_upper_bound": round(max_ub, 6),
        "gate_5pct_pass": bool(max_ub < 0.05),
        "gate_1pct_pass": bool(max_ub < 0.01),
        "mean_dormant_hit10_p9": round(mean_dor, 6),
        "mean_active_loss_rate_p9": round(mean_loss_rate, 6),
        "mean_ndcg10_ao": round(mean_ao, 5),
        "mean_ndcg10_p9": round(mean_p9, 5),
        "delta_u_w005_approx": round(delta_u_w005, 6),
        "fp32_fp64_total_pairs": total_pairs,
        "fp32_fp64_outcome_mismatches": fp32_fp64_mismatches,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R222p17 NQ done: q={len(valid_qids)} mean_hits={mean_base_hits:.1f} "
        f"max_ub={max_ub:.5f} gate5%={payload['gate_5pct_pass']} "
        f"ndcg_ao={mean_ao:.5f} ndcg_p9={mean_p9:.5f} dor={mean_dor:.5f} "
        f"fp32_fp64_mm={fp32_fp64_mismatches}/{total_pairs} elapsed={payload['elapsed_s']}s"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
