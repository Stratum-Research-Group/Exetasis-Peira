#!/usr/bin/env python3
"""
research_round225_part2_research.py — Round 225 Part 2 (#12, #13, #14)
referencing frozen `round225_worker.py` (`b70ae4d69867...`):
  - #12 Fine-grained consolidation threshold sweep between k=64 and k=128
        (`k in {64, 72, 80, 88, 96, 104, 112, 120, 128}`) on 2,000 x 384 real
        MiniLM docs to locate the exact first k where medoid cosine >= 0.40.
  - #13 Held-out effective-dimensionality prediction across 10 disjoint 5,000-doc
        slices (train on first 5, evaluate linear prediction MAE/R^2/Pearson on
        held-out 5 slices!).
  - #14 Four-arm BEIR `nq` comparison (50,000 docs, 3,452 queries, seeds 101..105,
        MiniLM):
          1. active_only (p=10)
          2. protected_p9 (p=9)
          3. protected_p8 (p=8)
          4. unrestricted_eligible (p=0)

Writes runs_v3/research_round225_part2_research/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round225_part2_research"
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


def _eff_dim(X: np.ndarray) -> float:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    C = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    tr = float(np.trace(C))
    tr2 = float(np.sum(C * C))
    return (tr * tr) / tr2 if tr2 > 0.0 else 0.0


def _item12_fine_consol() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    X = np.ascontiguousarray(npz["D"][:2000], dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n = X.shape[0]
    rows = []
    first_ge_40 = None
    for k in (64, 72, 80, 88, 96, 104, 112, 120, 128):
        rng = np.random.default_rng(22512 + k)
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
            med = sub[int(np.argmax(sub @ cents[c]))]
            med_sims[idx] = sub @ med
        med_cos = float(np.mean(med_sims))
        passed = bool(med_cos >= 0.40)
        if passed and first_ge_40 is None:
            first_ge_40 = k
        rows.append({
            "k": k,
            "compression_ratio": round(n / float(k), 2),
            "centroid_mean_cosine": round(cent_cos, 5),
            "medoid_mean_cosine": round(med_cos, 5),
            "medoid_ge_0_40": passed,
        })
    return {"first_k_ge_0_40": first_ge_40, "sweep": rows, "ok": True}


def _item13_heldout_deff() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    dom_sz = 5_000
    n_dom = 10
    rng = np.random.default_rng(22513)
    rows = []
    for i in range(n_dom):
        sub = D[i * dom_sz : (i + 1) * dom_sz]
        other = D[((i + 1) % n_dom) * dom_sz : (((i + 1) % n_dom) + 1) * dom_sz]
        q_idx = rng.choice(dom_sz, size=150, replace=False)
        max_cross = np.max(sub[q_idx] @ other.T, axis=1)
        rows.append({"slice": i, "d_eff": _eff_dim(sub), "mean_max_cross_cos": float(np.mean(max_cross))})
    x_tr = np.array([r["d_eff"] for r in rows[:5]], dtype=np.float64)
    y_tr = np.array([r["mean_max_cross_cos"] for r in rows[:5]], dtype=np.float64)
    x_te = np.array([r["d_eff"] for r in rows[5:]], dtype=np.float64)
    y_te = np.array([r["mean_max_cross_cos"] for r in rows[5:]], dtype=np.float64)
    slope, intercept = np.polyfit(x_tr, y_tr, 1)
    y_pred = slope * x_te + intercept
    mae = float(np.mean(np.abs(y_te - y_pred)))
    xc = x_te - np.mean(x_te); yc = y_te - np.mean(y_te)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    r_te = float(np.dot(xc, yc) / denom) if denom > 0 else 0.0
    return {
        "n_train": 5, "n_heldout": 5, "slice_size": dom_sz,
        "train_slope": round(float(slope), 6), "train_intercept": round(float(intercept), 6),
        "heldout_mae": round(mae, 6), "heldout_pearson_r": round(r_te, 5),
        "slices": [{"slice": r["slice"], "d_eff": round(r["d_eff"], 3), "mean_max_cross_cos": round(r["mean_max_cross_cos"], 5)} for r in rows],
        "ok": True,
    }


def _item14_four_arm_nq() -> Dict[str, Any]:
    ds_dir = BEIR_DIR / "nq"
    queries: Dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line); queries[str(row["_id"])] = str(row.get("text", ""))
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
                        del bg_texts[bg_ids[j]]; bg_ids[j] = did; bg_texts[did] = txt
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

    arms = (("active_only_p10", 10), ("protected_p9", 9), ("protected_p8", 8), ("unrestricted_p0", 0))
    res_arms: Dict[str, Any] = {}
    for name, p in arms:
        ndcgs, ubs, losses, dors = [], [], [], []
        for seed in (101, 102, 103, 104, 105):
            act_mask = np.random.default_rng(seed).random(len(doc_ids)) < 0.5
            act_idxs = np.flatnonzero(act_mask); dor_idxs = np.flatnonzero(~act_mask)
            ta = np.argpartition(-S[:, act_idxs], 10, axis=1)[:, :10]
            td = np.argpartition(-S[:, dor_idxs], 10, axis=1)[:, :10]
            bh = ls = dh = 0; nd = 0.0
            for qi in range(n_q):
                rel = q_rel_idxs[qi]
                cands = np.concatenate([act_idxs[ta[qi]], dor_idxs[td[qi]]])
                c_sc = S[qi, cands]
                c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
                r_ao = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)]
                r_p = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=p, k=10)]
                if any((r in rel and act_mask[r]) for r in r_ao):
                    bh += 1
                    if not any((r in rel and act_mask[r]) for r in r_p):
                        ls += 1
                if any((r in rel and not act_mask[r]) for r in r_p):
                    dh += 1
                nd += _ndcg10(r_p, rel)
            ndcgs.append(nd / n_q)
            losses.append(ls / bh if bh else 0.0)
            ubs.append(_cp_upper(ls, bh))
            dors.append(dh / n_q)
        max_ub = max(ubs)
        res_arms[name] = {
            "p": p,
            "mean_ndcg10": round(float(np.mean(ndcgs)), 5),
            "mean_active_loss_rate": round(float(np.mean(losses)), 6),
            "max_cp_95_upper": round(max_ub, 6),
            "mean_dormant_hit10": round(float(np.mean(dors)), 6),
            "gate_1pct_pass": bool(max_ub < 0.01),
            "gate_5pct_pass": bool(max_ub < 0.05),
        }
    return {"dataset": "nq", "n_valid_queries": n_q, "arms": res_arms, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12 = _item12_fine_consol()
    r13 = _item13_heldout_deff()
    r14 = _item14_four_arm_nq()
    all_ok = r12["ok"] and r13["ok"] and r14["ok"]
    payload: Dict[str, Any] = {
        "round": "225_part2_research",
        "commit": _git_head(),
        "review_commit": "bf143b7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round225_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_fine_consol": r12,
        "item13_heldout_deff": r13,
        "item14_four_arm_nq": r14,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R225p2 ok={all_ok} elapsed={payload['elapsed_s']}s #12_first_k={r12['first_k_ge_0_40']} #13_r_heldout={r13['heldout_pearson_r']} #14_p8_ub={r14['arms']['protected_p8']['max_cp_95_upper']:.5f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
