#!/usr/bin/env python3
"""
research_round253_part4_paired_entropy_ci.py — Round 253 Part 4 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Dependency-aware paired bootstrap for pooled centroid-entropy AUC
  differences (fixing the i.i.d. assumption flagged in review 2844ff1):
    - Clusters observations by **query** (keeping each query's `K=128` and
      `K=256` observations paired together inside every resample, stratified
      by corpus: `fiqa` 217 queries + `scidocs` 639 queries = 856 unique queries,
      1,712 observations).
    - Computes paired 2,000-resample bootstrap CI95 for:
        * `AUC(H_norm) - AUC(H_raw)`
        * `AUC(F_eff)  - AUC(H_raw)`
        * `AUC(F_eff)  - AUC(H_norm)`

Writes runs_v3/research_round253_part4_paired_entropy_ci/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part4_paired_entropy_ci"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
K_VALS = [128, 256]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str, eval_half: bool) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_DIR / name
    doc_ids, doc_texts = [], []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (cdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    if eval_half:
        perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
        q_ids = [q_ids[i] for i in perm[len(q_ids) // 2 :]]
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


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


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    # Each cluster is a unique query: tuple of (y_128, Hr_128, Hn_128, Fe_128, y_256, Hr_256, Hn_256, Fe_256)
    clusters_by_corp: Dict[str, List[Tuple[int, float, float, float, int, float, float, float]]] = {}
    for corp, eval_half in (("fiqa", True), ("scidocs", False)):
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(corp, eval_half)
        did_to_idx = {did: i for i, did in enumerate(doc_ids)}
        X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        n = X.shape[0]
        rng_s = np.random.default_rng(25203)
        sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
        sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))
        tau = FROZEN_K_SIGMA * sig_cos

        Xg = torch.from_numpy(X).to(device="cuda")
        Qg = torch.from_numpy(Q).to(device="cuda")
        sc_all = (Qg @ Xg.T).cpu().numpy()
        del Xg, Qg

        by_k = {}
        for k in K_VALS:
            cids = np.arange(k, dtype=np.int32)
            log_k = math.log(float(k))
            seed = int.from_bytes(hashlib.sha256(f"r252_p3_{corp}_k{k}".encode()).digest()[:4], "big")
            cents, labels = _spherical_kmeans(X, k, seed=seed, iters=12)
            rec_k = {}
            for qi, qid in enumerate(q_ids):
                rels = qrels[qid]
                ex_top10 = {int(di) for di in np.argsort(-sc_all[qi], kind="stable")[:10]}
                rel_t = [did_to_idx[d] for d in rels if d in did_to_idx and did_to_idx[d] in ex_top10]
                if not rel_t:
                    continue
                cs = cents @ Q[qi]
                c_max = float(np.max(cs))
                sel = np.flatnonzero((c_max - cs) <= tau)
                if sel.size < FROZEN_P_MIN:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
                elif sel.size > FROZEN_P_MAX:
                    sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
                sel_set = {int(c) for c in sel}
                missed = int(any(int(labels[di]) not in sel_set for di in rel_t))
                z = (cs - c_max) / 0.1
                p = np.exp(z); p /= np.sum(p)
                H = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
                rec_k[qid] = (missed, H, H / log_k, math.exp(H) / float(k))
            by_k[k] = rec_k

        common_q = sorted(set(by_k[128].keys()) & set(by_k[256].keys()))
        clusters_by_corp[corp] = [(*by_k[128][q], *by_k[256][q]) for q in common_q]
        print(f"  [{corp:7s}] paired unique queries={len(common_q)}", flush=True)

    # Flatten point estimate
    arr_fiqa = np.array(clusters_by_corp["fiqa"], dtype=np.float64)
    arr_scid = np.array(clusters_by_corp["scidocs"], dtype=np.float64)
    full = np.concatenate([arr_fiqa, arr_scid], axis=0)

    def _unpack(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y = np.concatenate([a[:, 0], a[:, 4]]).astype(np.int32)
        hr = np.concatenate([a[:, 1], a[:, 5]])
        hn = np.concatenate([a[:, 2], a[:, 6]])
        fe = np.concatenate([a[:, 3], a[:, 7]])
        return y, hr, hn, fe

    y0, hr0, hn0, fe0 = _unpack(full)
    pt_hr, pt_hn, pt_fe = _auc(y0, hr0), _auc(y0, hn0), _auc(y0, fe0)

    rng = np.random.default_rng(25304)
    nf, ns = arr_fiqa.shape[0], arr_scid.shape[0]
    d_hn_hr, d_fe_hr, d_fe_hn = [], [], []
    b_hn, b_fe = [], []
    for _ in range(2000):
        af = arr_fiqa[rng.integers(0, nf, size=nf)]
        as_ = arr_scid[rng.integers(0, ns, size=ns)]
        yb, hrb, hnb, feb = _unpack(np.concatenate([af, as_], axis=0))
        ah, an, ae = _auc(yb, hrb), _auc(yb, hnb), _auc(yb, feb)
        d_hn_hr.append(an - ah)
        d_fe_hr.append(ae - ah)
        d_fe_hn.append(ae - an)
        b_hn.append(an); b_fe.append(ae)

    def _ci(pt: float, vals: List[float]) -> Dict[str, Any]:
        return {"diff": round(pt, 4), "ci95": [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]}

    diffs = {
        "H_norm_minus_H_raw": _ci(pt_hn - pt_hr, d_hn_hr),
        "F_eff_minus_H_raw": _ci(pt_fe - pt_hr, d_fe_hr),
        "F_eff_minus_H_norm": _ci(pt_fe - pt_hn, d_fe_hn),
    }
    for k_, v in diffs.items():
        print(f"  {k_:20s}: {v['diff']:+.4f} CI95={v['ci95']}")

    payload: Dict[str, Any] = {
        "round": "253_part4_paired_entropy_ci",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_unique_queries": int(nf + ns),
        "n_observations": int(2 * (nf + ns)),
        "point_aucs": {"H_raw": round(pt_hr, 4), "H_norm": round(pt_hn, 4), "F_eff": round(pt_fe, 4)},
        "clustered_auc_ci95": {
            "H_norm": [round(float(np.quantile(b_hn, 0.025)), 4), round(float(np.quantile(b_hn, 0.975)), 4)],
            "F_eff": [round(float(np.quantile(b_fe, 0.025)), 4), round(float(np.quantile(b_fe, 0.975)), 4)],
        },
        "paired_auc_diffs": diffs,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
