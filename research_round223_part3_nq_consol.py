#!/usr/bin/env python3
"""
research_round223_part3_nq_consol.py — Round 223 Part 3 (#12, #14)
referencing frozen `round223_worker.py` (`aa4e4144873b...`):
  - #14 Preregistered BEIR `nq` comparison against UNRESTRICTED eligible top-10
        (isolating the exact contribution of the protected p=9 allocation):
          1. active_only (p=10)
          2. protected_p9 (p=9)
          3. unrestricted_eligible (p=0, global top-10 across active + dormant)
        Exact same 50,000-doc corpus (seed 22243), 3,452 queries, seeds 101..105.
  - #12 Consolidation fidelity & compression frontier (`k in {32, 64, 128, 256, 512}`
        on 2,000 x 384 real MiniLM docs): compression ratio, centroid mean cosine,
        medoid mean cosine (explicitly tracking where medoid crosses 0.40!).

Writes runs_v3/research_round223_part3_nq_consol/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round223_part3_nq_consol"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
REAL_NPZ = BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz"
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


def _cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 if (n <= 0 or k >= n) else float(beta.ppf(1.0 - alpha, k + 1, n - k))


def _ndcg10(ids: List[int], rel: Set[int]) -> float:
    dcg = sum(1.0 / math.log2(r + 2.0) for r, d in enumerate(ids[:10]) if d in rel)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(min(10, len(rel))))
    return dcg / idcg if idcg > 0.0 else 0.0


def _item12_consolidation_frontier() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    X = np.ascontiguousarray(npz["D"][:2000], dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n, d = X.shape
    rows = []
    for k in (32, 64, 128, 256, 512):
        rng = np.random.default_rng(22312 + k)
        cents = X[rng.choice(n, size=k, replace=False)].copy()
        for _ in range(15):
            sims = X @ cents.T
            labels = np.argmax(sims, axis=1)
            for c in range(k):
                idx = np.flatnonzero(labels == c)
                if idx.size > 0:
                    m = np.mean(X[idx], axis=0)
                    nm = float(np.linalg.norm(m))
                    cents[c] = m / nm if nm > 1e-12 else cents[c]
        sims = X @ cents.T
        labels = np.argmax(sims, axis=1)
        cent_cos = float(np.mean(sims[np.arange(n), labels]))
        med_sims = np.empty(n, dtype=np.float32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            sub = X[idx]
            d_to_c = sub @ cents[c]
            med = sub[int(np.argmax(d_to_c))]
            med_sims[idx] = sub @ med
        med_cos = float(np.mean(med_sims))
        rows.append({
            "k": k,
            "compression_ratio": round(n / float(k), 2),
            "centroid_mean_cosine": round(cent_cos, 5),
            "medoid_mean_cosine": round(med_cos, 5),
            "medoid_ge_0_40": bool(med_cos >= 0.40),
        })
    return {"n_docs": n, "dim": d, "frontier": rows, "ok": True}


def _item14_nq_three_way() -> Dict[str, Any]:
    ds_dir = BEIR_DIR / "nq"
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
    rng_s = np.random.default_rng(22243)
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
                    j = int(rng_s.integers(0, seen_bg))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]
                        bg_ids[j] = did; bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]

    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D32 = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q32 = model.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    S = Q32.astype(np.float64) @ D32.astype(np.float64).T
    n_q = len(valid_qids)

    agg: Dict[str, List[float]] = {
        "ndcg_ao": [], "ndcg_p9": [], "ndcg_unr": [],
        "ub_p9": [], "ub_unr": [],
        "dor_p9": [], "dor_unr": [],
        "loss_p9": [], "loss_unr": [],
    }
    for seed in (101, 102, 103, 104, 105):
        rng_p = np.random.default_rng(seed)
        act_mask = rng_p.random(len(doc_ids)) < 0.5
        act_idxs = np.flatnonzero(act_mask)
        dor_idxs = np.flatnonzero(~act_mask)
        top_a_pos = np.argpartition(-S[:, act_idxs], 10, axis=1)[:, :10]
        top_d_pos = np.argpartition(-S[:, dor_idxs], 10, axis=1)[:, :10]
        bh = lp9 = lunr = dp9 = dunr = 0
        nao = np9 = nunr = 0.0
        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            cands = np.concatenate([act_idxs[top_a_pos[qi]], dor_idxs[top_d_pos[qi]]])
            c_sc = S[qi, cands]
            c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
            r_ao = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)]
            r_p9 = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=9, k=10)]
            r_unr = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=0, k=10)]
            ao_h = any((r in rel and act_mask[r]) for r in r_ao)
            p9_h = any((r in rel and act_mask[r]) for r in r_p9)
            unr_h = any((r in rel and act_mask[r]) for r in r_unr)
            if ao_h:
                bh += 1
                if not p9_h:
                    lp9 += 1
                if not unr_h:
                    lunr += 1
            if any((r in rel and not act_mask[r]) for r in r_p9):
                dp9 += 1
            if any((r in rel and not act_mask[r]) for r in r_unr):
                dunr += 1
            nao += _ndcg10(r_ao, rel)
            np9 += _ndcg10(r_p9, rel)
            nunr += _ndcg10(r_unr, rel)
        agg["ndcg_ao"].append(nao / n_q)
        agg["ndcg_p9"].append(np9 / n_q)
        agg["ndcg_unr"].append(nunr / n_q)
        agg["ub_p9"].append(_cp_upper(lp9, bh))
        agg["ub_unr"].append(_cp_upper(lunr, bh))
        agg["dor_p9"].append(dp9 / n_q)
        agg["dor_unr"].append(dunr / n_q)
        agg["loss_p9"].append(lp9 / bh)
        agg["loss_unr"].append(lunr / bh)

    return {
        "dataset": "nq",
        "corpus_size": len(doc_ids),
        "n_valid_queries": n_q,
        "active_only_p10": {"mean_ndcg10": round(float(np.mean(agg["ndcg_ao"])), 5)},
        "protected_p9": {
            "mean_ndcg10": round(float(np.mean(agg["ndcg_p9"])), 5),
            "mean_active_loss_rate": round(float(np.mean(agg["loss_p9"])), 6),
            "max_cp_95_upper": round(max(agg["ub_p9"]), 6),
            "mean_dormant_hit10": round(float(np.mean(agg["dor_p9"])), 6),
            "gate_1pct_pass": bool(max(agg["ub_p9"]) < 0.01),
        },
        "unrestricted_eligible_p0": {
            "mean_ndcg10": round(float(np.mean(agg["ndcg_unr"])), 5),
            "mean_active_loss_rate": round(float(np.mean(agg["loss_unr"])), 6),
            "max_cp_95_upper": round(max(agg["ub_unr"]), 6),
            "mean_dormant_hit10": round(float(np.mean(agg["dor_unr"])), 6),
            "gate_1pct_pass": bool(max(agg["ub_unr"]) < 0.01),
        },
        "delta_ndcg_p9_minus_unr": round(float(np.mean(agg["ndcg_p9"]) - np.mean(agg["ndcg_unr"])), 5),
        "delta_loss_unr_minus_p9_pp": round((float(np.mean(agg["loss_unr"])) - float(np.mean(agg["loss_p9"]))) * 100.0, 4),
        "ok": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12 = _item12_consolidation_frontier()
    r14 = _item14_nq_three_way()
    all_ok = r12["ok"] and r14["ok"]
    payload: Dict[str, Any] = {
        "round": "223_part3_nq_consol",
        "commit": _git_head(),
        "review_commit": "3fd01b6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round223_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_consolidation_frontier": r12,
        "item14_nq_three_way": r14,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R223p3 ok={all_ok} elapsed={payload['elapsed_s']}s "
        f"nq_nDCG ao={r14['active_only_p10']['mean_ndcg10']} p9={r14['protected_p9']['mean_ndcg10']} unr={r14['unrestricted_eligible_p0']['mean_ndcg10']} "
        f"ub95 p9={r14['protected_p9']['max_cp_95_upper']:.5f} unr={r14['unrestricted_eligible_p0']['max_cp_95_upper']:.5f}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
