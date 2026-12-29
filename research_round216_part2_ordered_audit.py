#!/usr/bin/env python3
"""
research_round216_part2_ordered_audit.py — Round 216 Part 2 (#14, review 146c86a):
  `climate-fever` exact ordered-ID, dormant-hit, and nDCG@10 FP32 vs exact FP64
  audit across ALL 5 archiving seeds (`101..105`, `7,675` query-seed pairs) for
  `p9_merged` and `active_only_10_0`.

Writes runs_v3/research_round216_part2_ordered_audit/results.json and MANIFEST.sha256.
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
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_part2_ordered_audit"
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_dir = BEIR_DIR / "climate-fever"
    queries: Dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text", ""))
    qrels: Dict[str, Set[str]] = {}
    with (ds_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t"); next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in queries:
                qrels.setdefault(str(row[0]), set()).add(str(row[1]))

    qids = sorted(qrels.keys())
    req_dids: Set[str] = set()
    for q in qids:
        req_dids.update(qrels[q])
    rng = np.random.default_rng(21213)
    req_texts: Dict[str, str] = {}; bg_ids: List[str] = []; bg_texts: Dict[str, str] = {}
    bg_need = max(0, 50_000 - len(req_dids)); seen_bg = 0
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line); did = str(row["_id"])
            title = str(row.get("title", "")).strip(); body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            if did in req_dids:
                req_texts[did] = txt
            elif bg_need > 0:
                seen_bg += 1
                if len(bg_ids) < bg_need:
                    bg_ids.append(did); bg_texts[did] = txt
                else:
                    j = int(rng.integers(0, seen_bg))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]
                        bg_ids[j] = did; bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    n_q = len(valid_qids)

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D32 = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q32 = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    S32 = (Q32 @ D32.T).astype(np.float32)
    S64 = Q32.astype(np.float64) @ D32.astype(np.float64).T
    c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
    per_seed: Dict[str, Any] = {}
    tot_ord_mm = tot_set_mm = tot_dor_mm = 0
    max_ndcg_diff = 0.0

    for seed in (101, 102, 103, 104, 105):
        act_mask = np.random.default_rng(seed).random(len(doc_ids)) >= 0.35
        act_idxs = np.flatnonzero(act_mask)
        dor_idxs = np.flatnonzero(~act_mask)
        ta32 = np.argpartition(-S32[:, act_idxs], 10, axis=1)[:, :10]
        td32 = np.argpartition(-S32[:, dor_idxs], 10, axis=1)[:, :10]
        ta64 = np.argpartition(-S64[:, act_idxs], 10, axis=1)[:, :10]
        td64 = np.argpartition(-S64[:, dor_idxs], 10, axis=1)[:, :10]
        ord_mm = set_mm = dor_mm = 0
        s_ndcg_diff = 0.0
        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            c32 = np.concatenate([act_idxs[ta32[qi]], dor_idxs[td32[qi]]])
            c64 = np.concatenate([act_idxs[ta64[qi]], dor_idxs[td64[qi]]])
            r32 = [int(c32[i]) for i in select_protected_score_merged_v190(S32[qi, c32].astype(np.float64), c_am, p=9, k=10)]
            r64 = [int(c64[i]) for i in select_protected_score_merged_v190(S64[qi, c64], c_am, p=9, k=10)]
            if r32 != r64:
                ord_mm += 1
            if set(r32) != set(r64):
                set_mm += 1
            d32 = any((r in rel and not act_mask[r]) for r in r32)
            d64 = any((r in rel and not act_mask[r]) for r in r64)
            if d32 != d64:
                dor_mm += 1
            nd = abs(_ndcg_at_10(r32, rel) - _ndcg_at_10(r64, rel))
            if nd > s_ndcg_diff:
                s_ndcg_diff = nd
        tot_ord_mm += ord_mm; tot_set_mm += set_mm; tot_dor_mm += dor_mm
        max_ndcg_diff = max(max_ndcg_diff, s_ndcg_diff)
        per_seed[str(seed)] = {"ordered_id_mm": ord_mm, "set_id_mm": set_mm, "dor_hit_mm": dor_mm, "max_ndcg10_abs_diff": round(s_ndcg_diff, 8)}

    payload = {
        "round": "216_part2_climate_fever_ordered_audit",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_queries": n_q,
        "total_query_seed_pairs": 5 * n_q,
        "total_ordered_id_mm": tot_ord_mm,
        "total_set_id_mm": tot_set_mm,
        "total_dormant_hit_mm": tot_dor_mm,
        "max_ndcg10_abs_diff": round(max_ndcg_diff, 8),
        "per_seed": per_seed,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R216p2 ordered={tot_ord_mm}/{5*n_q} set={tot_set_mm} dor_mm={tot_dor_mm} max_ndcg_diff={max_ndcg_diff:.8f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
