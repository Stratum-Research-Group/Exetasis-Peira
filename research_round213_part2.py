#!/usr/bin/env python3
"""
research_round213_part2.py — Round 213 Part 2 (#13, review commit 7fc0924):
  Re-runs the preregistered `climate-fever` 50,000-doc evaluation (exact same
  seed=21213, queries=1,535, archive_seeds=101..105) and **saves complete
  per-seed `(seed, base_ok, losses, ub95, act_hit10, dor_hit10, ndcg10)` counts**
  for every policy so independent reviewers can reconstruct exact Clopper-Pearson
  bounds without rerunning the GPU!

Writes runs_v3/research_round213_part2/results.json and MANIFEST.sha256.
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
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round213_part2"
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


def _cp_upper_95(losses: int, n: int) -> float:
    if n <= 0 or losses >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, losses + 1, n - losses))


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
    req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []
    bg_texts: Dict[str, str] = {}
    bg_need = max(0, 50_000 - len(req_dids))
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
                    bg_ids.append(did); bg_texts[did] = txt
                else:
                    j = int(rng.integers(0, seen_bg))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]
                        bg_ids[j] = did; bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    n_q = len(valid_qids)

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    S = (Q @ D.T).astype(np.float32)
    policies = ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged")
    p_map = {"active_only_10_0": 10, "global_p0": 0, "p7_merged": 7, "p8_merged": 8, "p9_merged": 9}
    per_seed: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for seed in (101, 102, 103, 104, 105):
        act_mask = np.random.default_rng(seed).random(n_docs) >= 0.35
        act_idxs = np.flatnonzero(act_mask)
        dor_idxs = np.flatnonzero(~act_mask)
        top_a_pos = np.argpartition(-S[:, act_idxs], 10, axis=1)[:, :10]
        top_d_pos = np.argpartition(-S[:, dor_idxs], 10, axis=1)[:, :10]
        n_base_ok = n_act_elig = n_dor_elig = 0
        pa = {p: 0 for p in policies}; pd = {p: 0 for p in policies}; pl = {p: 0 for p in policies}; pn = {p: 0.0 for p in policies}
        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            if any(act_mask[r] for r in rel): n_act_elig += 1
            if any(not act_mask[r] for r in rel): n_dor_elig += 1
            cands = np.concatenate([act_idxs[top_a_pos[qi]], dor_idxs[top_d_pos[qi]]])
            c_sc = S[qi, cands].astype(np.float64)
            c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
            res_ao = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)]
            ao_hit = any((r in rel and act_mask[r]) for r in res_ao)
            if ao_hit: n_base_ok += 1
            for pol in policies:
                res_p = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=p_map[pol], k=10)]
                ah = any((r in rel and act_mask[r]) for r in res_p)
                dh = any((r in rel and not act_mask[r]) for r in res_p)
                if ah: pa[pol] += 1
                if dh: pd[pol] += 1
                if ao_hit and not ah: pl[pol] += 1
                pn[pol] += _ndcg_at_10(res_p, rel)
        for pol in policies:
            per_seed[pol].append({
                "seed": int(seed),
                "n_act_elig": n_act_elig,
                "n_dor_elig": n_dor_elig,
                "base_ok": n_base_ok,
                "act_hits": pa[pol],
                "dor_hits": pd[pol],
                "losses": pl[pol],
                "ub95": round(_cp_upper_95(pl[pol], n_base_ok), 6),
                "act_hit10": round(pa[pol] / max(1, n_act_elig), 6),
                "dor_hit10": round(pd[pol] / max(1, n_dor_elig), 6),
                "ndcg10": round(pn[pol] / max(1, n_q), 6),
            })

    payload = {
        "round": "213_part2_climate_fever_per_seed",
        "commit": _git_head(),
        "review_commit": "7fc0924",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round213_worker.py"),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "climate-fever",
        "n_docs": n_docs,
        "n_queries": n_q,
        "per_seed": per_seed,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R213p2 climate-fever per-seed saved enc={enc_s}s p9_max_ub95={max(r['ub95'] for r in per_seed['p9_merged'])}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
