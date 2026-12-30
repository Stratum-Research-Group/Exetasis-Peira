#!/usr/bin/env python3
"""
research_round228_part2_science.py — Round 228 Part 2 (#13, #14)
referencing frozen `round228_worker.py` (`c6a5f9e0489b...`):
  - #13 Nonlinear & multi-feature semantic-interference prediction across
        10 COMPLETELY DISJOINT 5,000-doc pairs (100k real MiniLM docs, ZERO
        shared comparison docs; 5 train / 5 held-out):
          * d_eff, spectral_entropy, lid_median, nn_cos_mean, anisotropy
          * Compare each single feature + ridge multi-feature model vs
            constant training-mean baseline (MAE & out-of-sample R^2).
  - #14 Six-policy evaluation on BEIR `nq` with fresh seeds `301..305`:
        active_only (p=10), fixed_7_3, protected_p7, protected_p8,
        protected_p9, unrestricted (p=0).

Writes runs_v3/research_round228_part2_science/results.json and MANIFEST.sha256.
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
from round228_worker import select_fixed_quota_tiesafe_v228

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round228_part2_science"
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


def _features(A: np.ndarray, rng: np.random.Generator) -> Dict[str, float]:
    Xc = A - np.mean(A, axis=0, keepdims=True)
    C = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    evals = np.maximum(np.linalg.eigvalsh(C), 0.0)
    tr = float(np.sum(evals))
    tr2 = float(np.sum(evals * evals))
    d_eff = (tr * tr) / tr2 if tr2 > 0 else 0.0
    p_ev = (evals / tr).astype(np.float64) if tr > 0 else np.ones(len(evals), dtype=np.float64) / len(evals)
    p_pos = p_ev[p_ev > 0.0]
    spec_ent = float(-np.sum(p_pos * np.log(p_pos)))
    aniso = float(np.linalg.norm(np.mean(A, axis=0)))
    q_idx = rng.choice(A.shape[0], size=200, replace=False)
    S_in = A[q_idx] @ A.T
    # Exclude self (diagonal match at q_idx)
    S_in[np.arange(len(q_idx)), q_idx] = -2.0
    top20 = -np.sort(-S_in, axis=1)[:, :20]
    nn_cos = float(np.mean(top20[:, 0]))
    dists = np.sqrt(np.maximum(2.0 - 2.0 * top20.astype(np.float64), 1e-12))
    denom = np.mean(np.log(np.maximum(dists[:, -1:] / dists[:, :-1], 1.0 + 1e-12)), axis=1)
    lid_med = float(np.median(np.where(denom > 0, 1.0 / denom, np.nan)))
    return {
        "d_eff": d_eff,
        "spectral_entropy": spec_ent,
        "lid_median": lid_med,
        "nn_cos_mean": nn_cos,
        "anisotropy": aniso,
    }


def _item13_multifeature() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    sz = 5_000
    n_pairs = 10
    rng = np.random.default_rng(22813)
    feats_list = []
    targets = []
    for p in range(n_pairs):
        A = D[(2 * p) * sz : (2 * p + 1) * sz]
        B = D[(2 * p + 1) * sz : (2 * p + 2) * sz]
        f = _features(A, rng)
        q_idx = rng.choice(sz, size=150, replace=False)
        max_cross = float(np.mean(np.max(A[q_idx] @ B.T, axis=1)))
        feats_list.append(f)
        targets.append(max_cross)

    y_tr = np.array(targets[:5], dtype=np.float64)
    y_te = np.array(targets[5:], dtype=np.float64)
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    mae_base = float(np.mean(np.abs(y_te - float(np.mean(y_tr)))))

    models: Dict[str, Any] = {"train_mean_baseline": {"mae": round(mae_base, 6), "oos_r2": 0.0}}
    names = ("d_eff", "spectral_entropy", "lid_median", "nn_cos_mean", "anisotropy")
    for nm in names:
        x_tr = np.array([f[nm] for f in feats_list[:5]], dtype=np.float64)
        x_te = np.array([f[nm] for f in feats_list[5:]], dtype=np.float64)
        sl, ic = np.polyfit(x_tr, y_tr, 1)
        yp = sl * x_te + ic
        mae = float(np.mean(np.abs(y_te - yp)))
        r2 = (1.0 - float(np.sum((y_te - yp) ** 2)) / ss_tot) if ss_tot > 0 else 0.0
        models[nm] = {"mae": round(mae, 6), "oos_r2": round(r2, 5), "beats_baseline": bool(mae < mae_base)}

    # Standardized ridge multi-feature regression (alpha=1.0)
    X_tr = np.array([[f[nm] for nm in names] for f in feats_list[:5]], dtype=np.float64)
    X_te = np.array([[f[nm] for nm in names] for f in feats_list[5:]], dtype=np.float64)
    mu = np.mean(X_tr, axis=0); sd = np.maximum(np.std(X_tr, axis=0), 1e-12)
    Z_tr = (X_tr - mu) / sd; Z_te = (X_te - mu) / sd
    w = np.linalg.solve(Z_tr.T @ Z_tr + 1.0 * np.eye(len(names)), Z_tr.T @ (y_tr - np.mean(y_tr)))
    yp_r = Z_te @ w + np.mean(y_tr)
    mae_r = float(np.mean(np.abs(y_te - yp_r)))
    r2_r = (1.0 - float(np.sum((y_te - yp_r) ** 2)) / ss_tot) if ss_tot > 0 else 0.0
    models["ridge_all_5"] = {"mae": round(mae_r, 6), "oos_r2": round(r2_r, 5), "beats_baseline": bool(mae_r < mae_base)}
    any_beats = any(v.get("beats_baseline", False) for k, v in models.items() if k != "train_mean_baseline")
    return {"n_disjoint_pairs": n_pairs, "models": models, "any_beats_baseline": any_beats, "ok": True}


def _item14_six_policy_nq() -> Dict[str, Any]:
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
    rng_s = np.random.default_rng(22814)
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

    policies = [
        ("active_only_p10", "prot", 10),
        ("fixed_7_3", "fixed", 7),
        ("protected_p7", "prot", 7),
        ("protected_p8", "prot", 8),
        ("protected_p9", "prot", 9),
        ("unrestricted_p0", "prot", 0),
    ]
    out_pol: Dict[str, Any] = {}
    for pname, kind, pval in policies:
        ndcgs, ubs, losses, dors = [], [], [], []
        for seed in (301, 302, 303, 304, 305):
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
                if kind == "fixed":
                    r_p = select_fixed_quota_tiesafe_v228(S[qi], [int(x) for x in act_idxs[ta[qi]]], [int(x) for x in dor_idxs[td[qi]]], 7, 3)
                else:
                    r_p = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=pval, k=10)]
                if any((r in rel and act_mask[r]) for r in r_ao):
                    bh += 1
                    if not any((r in rel and act_mask[r]) for r in r_p):
                        ls += 1
                if any((r in rel and not act_mask[r]) for r in r_p):
                    dh += 1
                nd += _ndcg10(r_p, rel)
            ndcgs.append(nd / n_q); losses.append(ls / bh if bh else 0.0); ubs.append(_cp_upper(ls, bh)); dors.append(dh / n_q)
        max_ub = max(ubs)
        out_pol[pname] = {
            "mean_ndcg10": round(float(np.mean(ndcgs)), 5),
            "mean_active_loss_rate": round(float(np.mean(losses)), 6),
            "max_cp_95_upper": round(max_ub, 6),
            "mean_dormant_hit10": round(float(np.mean(dors)), 6),
            "gate_1pct_pass": bool(max_ub < 0.01),
            "gate_5pct_pass": bool(max_ub < 0.05),
        }
    return {"dataset": "nq", "seeds": [301, 302, 303, 304, 305], "n_valid_queries": n_q, "policies": out_pol, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r13 = _item13_multifeature()
    r14 = _item14_six_policy_nq()
    all_ok = r13["ok"] and r14["ok"]
    payload: Dict[str, Any] = {
        "round": "228_part2_science",
        "commit": _git_head(),
        "review_commit": "15621fa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round228_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item13_multifeature": r13,
        "item14_six_policy_nq": r14,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R228p2 ok={all_ok} elapsed={payload['elapsed_s']}s #13_any_beats={r13['any_beats_baseline']} #14_fixed73_ub={r14['policies']['fixed_7_3']['max_cp_95_upper']:.5f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
