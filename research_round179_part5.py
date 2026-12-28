#!/usr/bin/env python3
"""
research_round179_part5.py — Round 179 #4 (independent NON-FiQA confirmation
dataset: BEIR NFCorpus biomedical retrieval, 3,633 docs, 2,590 train queries,
evaluating frozen `7+3`, `6+4`, `8+2`, and `active_only` policies against a
deterministic 70/30 active/dormant split independent of relevance!).

Writes runs_v3/research_round179_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round179_part5"
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper_95_binomial(k: int, n: int) -> float:
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = float(k) / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load NFCorpus docs
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with open(NFC_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            doc_ids.append(str(obj["_id"]))
            doc_texts.append((str(obj.get("title", "")) + " " + str(obj.get("text", ""))).strip())
    doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
    N = len(doc_ids)

    # Load NFCorpus queries & train qrels
    q_text: Dict[str, str] = {}
    with open(NFC_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    qrels: Dict[str, Set[int]] = {}
    with open(NFC_DIR / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if rel > 0 and qid in q_text and did in doc_to_idx:
                    qrels.setdefault(qid, set()).add(doc_to_idx[did])

    eval_qids = sorted(qrels.keys())
    eval_texts = [q_text[q] for q in eval_qids]
    n_q = len(eval_qids)

    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_dirs = sorted((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dirs[-1]), local_files_only=True)
    D = np.ascontiguousarray(model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    Q = np.ascontiguousarray(model.encode(eval_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    rng = np.random.default_rng(179400)
    is_dor = rng.random(N) < 0.30
    act_arr = np.flatnonzero(~is_dor)
    dor_arr = np.flatnonzero(is_dor)

    rel_act, rel_dor, rel_all = [], [], []
    for qid in eval_qids:
        ra = {i for i in qrels[qid] if not is_dor[i]}
        rd = {i for i in qrels[qid] if is_dor[i]}
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    S = Q @ D.T
    n_act_bc = 0
    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)
    policies = [("active_10_0", 10, 0), ("dual_8_2", 8, 2), ("dual_7_3", 7, 3), ("dual_6_4", 6, 4)]
    acc = {p[0]: {"id_loss": 0, "act_hit10": 0, "dor_hit10": 0, "ndcg": 0.0} for p in policies}

    for qi in range(n_q):
        sc = S[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        a10 = [int(x) for x in ga[np.lexsort((ga, -sa[ca]))[:10]].tolist()]
        td = float(np.partition(sd, sd.size - 4)[sd.size - 4])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        d4 = [int(x) for x in gd[np.lexsort((gd, -sd[cd]))[:4]].tolist()]

        bc = a10[0] in rel_act[qi]
        if bc:
            n_act_bc += 1
        for name, ka, kd in policies:
            lst = a10[:ka] + d4[:kd]
            if bc and lst[0] != a10[0]:
                acc[name]["id_loss"] += 1
            if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                acc[name]["act_hit10"] += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                acc[name]["dor_hit10"] += 1
            acc[name]["ndcg"] += _ndcg_at_10(lst, rel_all[qi])

    rows = []
    for name, ka, kd in policies:
        s = acc[name]
        ub = _upper_95_binomial(int(s["id_loss"]), n_act_bc)
        dr = s["dor_hit10"] / max(1, n_dor_r)
        rows.append({
            "policy": name,
            "k_A": ka,
            "k_D": kd,
            "active_id_losses": int(s["id_loss"]),
            "active_id_ub95": round(ub, 5),
            "active_hit10": int(s["act_hit10"]),
            "dormant_hit10": int(s["dor_hit10"]),
            "dormant_hit10_rate": round(dr, 4),
            "overall_ndcg10": round(s["ndcg"] / n_q, 4),
            "adoption_gate_passed": bool(n_act_bc >= 500 and ub <= 0.01 and dr >= 0.40),
        })

    payload = {
        "round": "179_part5",
        "dataset": "BEIR_NFCorpus_train",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "n_queries": n_q,
        "n_act_base_correct": n_act_bc,
        "n_with_act_rel": n_act_r,
        "n_with_dor_rel": n_dor_r,
        "policies": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R179p5 INDEPENDENT NFCorpus (N={N}, n_q={n_q}, n_act_bc={n_act_bc}, n_dor={n_dor_r}):")
    for r in rows:
        print(f"  {r['policy']:12s} id_loss={r['active_id_losses']}/{n_act_bc} (ub95={r['active_id_ub95']:.5f}) act@10={r['active_hit10']}/{n_act_r} dor@10={r['dormant_hit10']}/{n_dor_r} ({r['dormant_hit10_rate']:.4f}) ndcg={r['overall_ndcg10']:.4f} gate={r['adoption_gate_passed']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
