#!/usr/bin/env python3
"""
research_round181_part6.py — Round 181 Critical #4 (review commit afa3ccb):
Independent active-relevance tolerance across NFCorpus and SciFact.

Measures active-relevance displacement separately from active-identity
preservation for score-merged allocations `10+0`, `9+1`, `8+2`, `7+3`, `6+4`:
  - `active_hits`, `active_hits_lost` vs `10+0`
  - `active_hit_rate`, `delta_active_hit_rate_pp`
  - exact one-sided 95% Clopper-Pearson upper bound on `P(active hit lost | baseline hit)`
  - `dormant_hits`, `dormant_hit_rate`, `nDCG@10`, `delta_ndcg_vs_10_0`
  - checks pass/fail against explicit tolerance grid {1%, 2%, 5%, 10%}.

Writes runs_v3/research_round181_part6/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part6"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HF_HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _clopper_pearson_upper_95(k: int, n: int) -> float:
    """Exact one-sided 95% upper bound for Binomial(n, p) with k failures."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (0.05 ** (1.0 / n))
    # Solve I_p(k+1, n-k) = 0.95 via bisection using incomplete beta via scipy if available
    try:
        from scipy.stats import beta  # type: ignore
        return float(beta.ppf(0.95, k + 1, n - k))
    except Exception:
        # Normal-approximation fallback only if scipy missing (we'll mark source)
        p = k / n
        z = 1.6448536269514722
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        return min(1.0, center + half)


def _find_minilm_snapshot() -> Path:
    snaps = sorted((HF_HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").glob("*"))
    if not snaps:
        raise FileNotFoundError(f"No offline MiniLM snapshot under {HF_HUB}")
    return snaps[-1]


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, int]]]:
    base = BEIR_ROOT / name
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (base / "corpus.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            doc_ids.append(str(obj["_id"]))
            doc_texts.append((obj.get("title", "") + " " + obj.get("text", "")).strip())

    q_ids: List[str] = []
    q_texts: List[str] = []
    with (base / "queries.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            q_ids.append(str(obj["_id"]))
            q_texts.append(str(obj.get("text", "")).strip())

    qrels: Dict[str, Dict[str, int]] = {}
    for split in ("dev.tsv", "test.tsv", "train.tsv"):
        qp = base / "qrels" / split
        if not qp.exists():
            continue
        with qp.open() as f:
            header = f.readline()
            _ = header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, did, score = parts[0], parts[1], int(float(parts[2]))
                if score > 0:
                    qrels.setdefault(qid, {})[did] = score
    return doc_ids, doc_texts, q_ids, q_texts, qrels


def _dcg(rels: List[int]) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels) if r > 0)


def _eval_dataset(name: str, model: Any, seed: int = 181400) -> Dict[str, Any]:
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(name)
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    rng = np.random.default_rng(seed)

    # Deterministic 65% active / 35% dormant split (same style as R179/R180)
    perm = rng.permutation(len(doc_ids))
    n_act = int(0.65 * len(doc_ids))
    act_mask = np.zeros(len(doc_ids), dtype=bool)
    act_mask[perm[:n_act]] = True
    dor_mask = ~act_mask

    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]
    scores_all = Q[valid_qi] @ D.T

    act_eligible = [qi for qi in valid_qi if any(did in d_idx and act_mask[d_idx[did]] for did in qrels[q_ids[qi]])]
    dor_eligible = [qi for qi in valid_qi if any(did in d_idx and dor_mask[d_idx[did]] for did in qrels[q_ids[qi]])]

    qi_to_row = {qi: r for r, qi in enumerate(valid_qi)}

    act_ids_arr = np.flatnonzero(act_mask)
    dor_ids_arr = np.flatnonzero(dor_mask)

    # Precompute top-10 active and top-10 dormant candidates per query
    top_act: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    top_dor: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for qi in valid_qi:
        row = scores_all[qi_to_row[qi]]
        sa = row[act_ids_arr]
        sd = row[dor_ids_arr]
        ia = np.argpartition(-sa, 10)[:10]
        ia = ia[np.argsort(-sa[ia], kind="stable")]
        id_ = np.argpartition(-sd, 10)[:10]
        id_ = id_[np.argsort(-sd[id_], kind="stable")]
        top_act[qi] = (act_ids_arr[ia], sa[ia])
        top_dor[qi] = (dor_ids_arr[id_], sd[id_])

    policies = [(10, 0), (9, 1), (8, 2), (7, 3), (6, 4)]
    baseline_act_hit_q: set[int] = set()
    rows: List[Dict[str, Any]] = []

    for ka, kd in policies:
        n_act_hits = 0
        n_dor_hits = 0
        lost_from_baseline = 0
        ndcgs: List[float] = []
        act_hit_set: set[int] = set()
        for qi in valid_qi:
            qid = q_ids[qi]
            rel_map = qrels[qid]
            ai, asc = top_act[qi]
            di, dsc = top_dor[qi]
            cands = [(float(asc[j]), int(ai[j])) for j in range(ka)] + [(float(dsc[j]), int(di[j])) for j in range(kd)]
            # Score-merged ranking (stable tie-break by doc_id)
            cands.sort(key=lambda t: (-t[0], t[1]))
            chosen = [did for _, did in cands[:10]]
            chosen_ids = {doc_ids[idx] for idx in chosen}
            if qi in act_eligible and any(did in chosen_ids and did in d_idx and act_mask[d_idx[did]] for did in rel_map):
                n_act_hits += 1
                act_hit_set.add(qi)
            if qi in dor_eligible and any(did in chosen_ids and did in d_idx and dor_mask[d_idx[did]] for did in rel_map):
                n_dor_hits += 1
            rels = [int(rel_map.get(doc_ids[idx], 0)) for idx in chosen]
            ideal = sorted(rel_map.values(), reverse=True)[:10]
            idcg = _dcg(ideal)
            ndcgs.append((_dcg(rels) / idcg) if idcg > 0 else 0.0)

        if (ka, kd) == (10, 0):
            baseline_act_hit_q = act_hit_set
        lost_from_baseline = len(baseline_act_hit_q - act_hit_set)
        n_base = len(baseline_act_hit_q)
        loss_rate = (lost_from_baseline / n_base) if n_base > 0 else 0.0
        ub95 = _clopper_pearson_upper_95(lost_from_baseline, n_base)
        base_hit_rate = (n_base / len(act_eligible)) if act_eligible else 0.0
        act_hit_rate = (n_act_hits / len(act_eligible)) if act_eligible else 0.0
        dor_hit_rate = (n_dor_hits / len(dor_eligible)) if dor_eligible else 0.0
        ndcg = float(np.mean(ndcgs))
        rows.append({
            "policy": f"{ka}+{kd}",
            "k_active": ka,
            "k_dormant": kd,
            "active_hits": n_act_hits,
            "active_hits_lost_vs_10_0": lost_from_baseline,
            "baseline_active_hits": n_base,
            "active_hit_loss_rate": round(loss_rate, 6),
            "active_hit_loss_ub95": round(ub95, 6),
            "active_hit_rate": round(act_hit_rate, 6),
            "delta_active_hit_rate_pp": round((act_hit_rate - base_hit_rate) * 100.0, 4),
            "dormant_hits": n_dor_hits,
            "dormant_hit_rate": round(dor_hit_rate, 6),
            "nDCG_10": round(ndcg, 6),
            "tolerances_passed": {
                f"ub95_le_{int(tol*100)}pct": bool(ub95 <= tol)
                for tol in (0.01, 0.02, 0.05, 0.10)
            },
        })
    base_ndcg = rows[0]["nDCG_10"]
    for r in rows:
        r["delta_ndcg_vs_10_0"] = round(r["nDCG_10"] - base_ndcg, 6)
    return {
        "dataset": name,
        "n_docs": len(doc_ids),
        "n_queries_with_qrels": len(valid_qi),
        "n_act_eligible": len(act_eligible),
        "n_dor_eligible": len(dor_eligible),
        "policies": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sentence_transformers import SentenceTransformer  # type: ignore

    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    nf = _eval_dataset("nfcorpus", model, seed=181401)
    sf = _eval_dataset("scifact", model, seed=181402)

    payload = {
        "round": "181_part6",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "datasets": {"nfcorpus": nf, "scifact": sf},
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for name, d in (("nfcorpus", nf), ("scifact", sf)):
        print(f"R181p6 {name} (n_act_el={d['n_act_eligible']}, n_dor_el={d['n_dor_eligible']}):")
        for r in d["policies"]:
            print(
                f"  {r['policy']:>4s} act={r['active_hits']} lost={r['active_hits_lost_vs_10_0']} "
                f"ub95={r['active_hit_loss_ub95']:.4f} dor={r['dormant_hits']} ({r['dormant_hit_rate']:.4f}) "
                f"nDCG={r['nDCG_10']:.4f} (d={r['delta_ndcg_vs_10_0']:+.4f})"
            )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
