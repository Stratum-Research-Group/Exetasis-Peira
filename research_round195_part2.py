#!/usr/bin/env python3
"""
research_round195_part2.py — Round 195 #6 cross-domain expansion:
  Evaluates the frozen `p=9` (and `p=8`, `p=7`, `global_p0`, `active_only_10_0`)
  score-merged policies on the **7th untouched BEIR dataset: SciDocs**
  (scientific citation prediction; zero prior tuning or overlap with FiQA,
  NFCorpus, SciFact, TREC-COVID, ArguAna, or Quora).

  Reports exact individual AND 20-comparison Bonferroni-adjusted one-sided
  95% Clopper-Pearson upper bounds across 5 archiving seeds (`frac=0.35`).

Writes runs_v3/research_round195_part2/results.json and MANIFEST.sha256.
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
import torch
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from round195_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round195_part2"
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


def _norm_text(s: str) -> str:
    return " ".join(s.lower().strip().split())


def _cp_upper(losses: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or losses >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, losses + 1, n - losses))


def _ndcg_at_10(ranked: List[int], rel_set: Set[int]) -> float:
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, idx in enumerate(ranked[:10], start=1) if idx in rel_set)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel_set)) + 1))
    return dcg / idcg if idcg > 0 else 0.0


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sdir = BEIR_DIR / "scidocs"

    queries: Dict[str, str] = {}
    with (sdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text", ""))

    qrels: Dict[str, Set[str]] = {}
    with (sdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in queries:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    qids = sorted(qrels.keys())
    # Audit query-text overlap against all 6 prior BEIR collections
    q_norms = {_norm_text(queries[q]) for q in qids}
    overlaps: Dict[str, int] = {}
    for other in ("fiqa", "nfcorpus", "scifact", "trec-covid", "arguana", "quora"):
        p = BEIR_DIR / other / "queries.jsonl"
        if not p.exists():
            continue
        ot = set()
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                ot.add(_norm_text(str(json.loads(line).get("text", ""))))
        overlaps[other] = len(q_norms & ot)

    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (sdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)

    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    n_q = len(valid_qids)

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D_np = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_np = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    S = (torch.from_numpy(Q_np).cuda() @ torch.from_numpy(D_np).cuda().T)
    policies = ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged")
    agg: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for seed in (301, 302, 303, 304, 305):
        srng = np.random.default_rng(seed)
        act_mask_np = srng.random(n_docs) >= 0.35
        act_idxs = np.flatnonzero(act_mask_np)
        dor_idxs = np.flatnonzero(~act_mask_np)

        va, ia = torch.topk(S[:, torch.from_numpy(act_idxs).cuda()], k=10, dim=1)
        vd, id_ = torch.topk(S[:, torch.from_numpy(dor_idxs).cuda()], k=10, dim=1)
        top_a_idx = act_idxs[ia.cpu().numpy()]
        top_a_sc = va.cpu().numpy()
        top_d_idx = dor_idxs[id_.cpu().numpy()]
        top_d_sc = vd.cpu().numpy()

        per_pol_act = {p: 0 for p in policies}
        per_pol_dor = {p: 0 for p in policies}
        per_pol_loss = {p: 0 for p in policies}
        per_pol_ndcg = {p: 0.0 for p in policies}
        n_act_elig = n_dor_elig = n_base_ok = 0

        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            if any(act_mask_np[r] for r in rel):
                n_act_elig += 1
            if any(not act_mask_np[r] for r in rel):
                n_dor_elig += 1
            cands = np.concatenate([top_a_idx[qi], top_d_idx[qi]])
            c_sc = np.concatenate([top_a_sc[qi], top_d_sc[qi]]).astype(np.float64)
            c_am = np.array([True] * 10 + [False] * 10, dtype=bool)

            ord_ao = select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)
            res_ao = [int(cands[i]) for i in ord_ao]
            ao_hit = any((r in rel and act_mask_np[r]) for r in res_ao)
            if ao_hit:
                n_base_ok += 1
            per_pol_act["active_only_10_0"] += int(ao_hit)
            per_pol_ndcg["active_only_10_0"] += _ndcg_at_10(res_ao, rel)

            for pol, p_val in (("global_p0", 0), ("p7_merged", 7), ("p8_merged", 8), ("p9_merged", 9)):
                ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_val, k=10)
                res_p = [int(cands[i]) for i in ord_p]
                ah = any((r in rel and act_mask_np[r]) for r in res_p)
                dh = any((r in rel and not act_mask_np[r]) for r in res_p)
                per_pol_act[pol] += int(ah)
                per_pol_dor[pol] += int(dh)
                if ao_hit and not ah:
                    per_pol_loss[pol] += 1
                per_pol_ndcg[pol] += _ndcg_at_10(res_p, rel)

        for pol in policies:
            losses = per_pol_loss[pol]
            ub95 = _cp_upper(losses, n_base_ok, 0.05) if pol != "active_only_10_0" else 0.0
            ub95_b20 = _cp_upper(losses, n_base_ok, 0.05 / 20.0) if pol != "active_only_10_0" else 0.0
            agg[pol].append({
                "seed": seed,
                "n_base_ok": n_base_ok,
                "active_losses": losses,
                "ub95": round(ub95, 5),
                "ub95_bonf20": round(ub95_b20, 5),
                "pass_5pct": bool(ub95 < 0.05),
                "active_hit10": round(per_pol_act[pol] / max(n_act_elig, 1), 5),
                "dormant_hit10": round(per_pol_dor[pol] / max(n_dor_elig, 1), 5),
                "ndcg10": round(per_pol_ndcg[pol] / n_q, 5),
            })

    summary = {}
    for pol, rows in agg.items():
        summary[pol] = {
            "mean_n_base_ok": round(float(np.mean([r["n_base_ok"] for r in rows])), 1),
            "mean_active_losses": round(float(np.mean([r["active_losses"] for r in rows])), 2),
            "max_ub95": round(float(max(r["ub95"] for r in rows)), 5),
            "max_ub95_bonf20": round(float(max(r["ub95_bonf20"] for r in rows)), 5),
            "seeds_pass_5pct": sum(1 for r in rows if r["pass_5pct"]),
            "mean_active_hit10": round(float(np.mean([r["active_hit10"] for r in rows])), 5),
            "mean_dormant_hit10": round(float(np.mean([r["dormant_hit10"] for r in rows])), 5),
            "mean_ndcg10": round(float(np.mean([r["ndcg10"] for r in rows])), 5),
            "per_seed": rows,
        }

    total_ov = sum(overlaps.values())
    payload = {
        "round": "195_part2_scidocs_cross_domain",
        "commit": _git_head(),
        "review_commit": "68ba461",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "beir/scidocs",
        "corpus_docs": n_docs,
        "n_queries": n_q,
        "overlap_audit": {"overlaps": overlaps, "total_overlap": total_ov},
        "encode_s": enc_s,
        "archive_frac": 0.35,
        "n_seeds": 5,
        "policies": summary,
        "all_ok": bool(total_ov == 0 and n_q >= 990),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R195p2 #6 scidocs ok={payload['all_ok']} docs={n_docs} q={n_q} overlap={total_ov} enc={enc_s}s")
    for pol in policies:
        s = summary[pol]
        print(f"  {pol:18s} ndcg={s['mean_ndcg10']:.4f} act={s['mean_active_hit10']:.4f} dor={s['mean_dormant_hit10']:.4f} max_ub95={s['max_ub95']:.4f} b20={s['max_ub95_bonf20']:.4f} pass5%={s['seeds_pass_5pct']}/5")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
