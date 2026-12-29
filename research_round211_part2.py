#!/usr/bin/env python3
"""
research_round211_part2.py — Round 211 Part 2 (#12 untouched external BEIR):
  Evaluates the preregistered, genuinely untouched 8th BEIR collection
  `webis-touche2020` against `prereg_round211_external.json` (anchored BEFORE
  download, sha256=cfe19812236dbcd0e8bb254d051391b9cee628de2ff55e923df0157a191cfc9e).

  - Audits normalized query-text overlap against all 7 exhausted local BEIR
    collections (`fiqa`, `nfcorpus`, `scifact`, `trec-covid`, `arguana`,
    `scidocs`, `quora`).
  - Encodes all qrel documents + uniform random background documents up to
    50,000 total (seed=21112) with offline `all-MiniLM-L6-v2` on GPU.
  - Evaluates `active_only_10_0`, `global_p0`, `p7_merged`, `p8_merged`,
    `p9_merged` across 5 archiving seeds (`101..105`, `frac=0.35`).
  - Reports exact one-sided 95% Clopper-Pearson upper bounds, dormant Hit@10,
    active Hit@10, nDCG@10, `ΔU(w=0.10)`, and honest PASS/FAIL gate verdict!

Writes runs_v3/research_round211_part2/results.json and MANIFEST.sha256.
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

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round211_part2"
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


def _norm(s: str) -> str:
    return " ".join(s.lower().strip().split())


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
    prereg_p = OUT_DIR / "prereg_round211_external.json"
    prereg = json.loads(prereg_p.read_text(encoding="utf-8"))
    prereg_sha = _sha256_file(prereg_p)

    ds_dir = BEIR_DIR / "webis-touche2020"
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
    # Audit normalized query-text overlap against all 7 exhausted BEIR collections
    q_norms = {_norm(queries[q]) for q in qids}
    overlaps: Dict[str, int] = {}
    for other in prereg["exhausted_prior_datasets"]:
        op = BEIR_DIR / other / "queries.jsonl"
        if not op.exists():
            continue
        ot = set()
        with op.open("r", encoding="utf-8") as f:
            for line in f:
                ot.add(_norm(str(json.loads(line).get("text", ""))))
        overlaps[other] = len(q_norms & ot)

    req_dids: Set[str] = set()
    for q in qids:
        req_dids.update(qrels[q])

    target = int(prereg["target_corpus_docs"])
    rng = np.random.default_rng(int(prereg["bg_seed"]))
    req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []
    bg_texts: Dict[str, str] = {}
    bg_need = max(0, target - len(req_dids))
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
                    j = int(rng.integers(0, seen_bg))
                    if j < bg_need:
                        old = bg_ids[j]
                        del bg_texts[old]
                        bg_ids[j] = did
                        bg_texts[did] = txt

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
    agg: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for seed in prereg["archive_seeds"]:
        act_mask = np.random.default_rng(int(seed)).random(n_docs) >= float(prereg["archive_frac"])
        act_idxs = np.flatnonzero(act_mask)
        dor_idxs = np.flatnonzero(~act_mask)
        Sa = S[:, act_idxs]
        Sd = S[:, dor_idxs]
        top_a_pos = np.argpartition(-Sa, 10, axis=1)[:, :10]
        top_d_pos = np.argpartition(-Sd, 10, axis=1)[:, :10]

        n_base_ok = 0
        pol_act = {p: 0 for p in policies}
        pol_dor = {p: 0 for p in policies}
        pol_loss = {p: 0 for p in policies}
        pol_ndcg = {p: 0.0 for p in policies}
        n_act_elig = 0
        n_dor_elig = 0

        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            if any(act_mask[r] for r in rel):
                n_act_elig += 1
            if any(not act_mask[r] for r in rel):
                n_dor_elig += 1
            ai = act_idxs[top_a_pos[qi]]
            di = dor_idxs[top_d_pos[qi]]
            cands = np.concatenate([ai, di])
            c_sc = S[qi, cands].astype(np.float64)
            c_am = np.array([True] * 10 + [False] * 10, dtype=bool)

            ord_ao = select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)
            res_ao = [int(cands[i]) for i in ord_ao]
            ao_hit = any((r in rel and act_mask[r]) for r in res_ao)
            if ao_hit:
                n_base_ok += 1
            for pol in policies:
                ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_map[pol], k=10)
                res_p = [int(cands[i]) for i in ord_p]
                a_h = any((r in rel and act_mask[r]) for r in res_p)
                d_h = any((r in rel and not act_mask[r]) for r in res_p)
                if a_h:
                    pol_act[pol] += 1
                if d_h:
                    pol_dor[pol] += 1
                if ao_hit and not a_h:
                    pol_loss[pol] += 1
                pol_ndcg[pol] += _ndcg_at_10(res_p, rel)

        for pol in policies:
            agg[pol].append({
                "seed": int(seed),
                "base_ok": n_base_ok,
                "losses": pol_loss[pol],
                "ub95": _cp_upper_95(pol_loss[pol], n_base_ok),
                "act_hit10": pol_act[pol] / max(1, n_act_elig),
                "dor_hit10": pol_dor[pol] / max(1, n_dor_elig),
                "ndcg10": pol_ndcg[pol] / max(1, n_q),
            })

    pol_summary: Dict[str, Any] = {}
    for pol in policies:
        rows = agg[pol]
        pol_summary[pol] = {
            "mean_active_hit10": round(float(np.mean([r["act_hit10"] for r in rows])), 5),
            "mean_dormant_hit10": round(float(np.mean([r["dor_hit10"] for r in rows])), 5),
            "mean_ndcg10": round(float(np.mean([r["ndcg10"] for r in rows])), 5),
            "mean_base_ok": round(float(np.mean([r["base_ok"] for r in rows])), 1),
            "max_losses": int(max(r["losses"] for r in rows)),
            "max_ub95": round(float(max(r["ub95"] for r in rows)), 5),
        }

    ao = pol_summary["active_only_10_0"]
    p9 = pol_summary["p9_merged"]
    w = float(prereg["w_adopt_vd_over_va"])
    delta_u = (p9["mean_active_hit10"] + w * p9["mean_dormant_hit10"]) - (ao["mean_active_hit10"] + w * ao["mean_dormant_hit10"])
    pass_5pct = (delta_u > 0.0 and p9["max_ub95"] <= 0.05 and p9["mean_dormant_hit10"] >= 0.20)
    pass_1pct = (delta_u > 0.0 and p9["max_ub95"] <= 0.01 and p9["mean_dormant_hit10"] >= 0.20)

    payload: Dict[str, Any] = {
        "round": "211_part2_untouched_webis_touche2020",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round211_worker.py"),
        "prereg_sha256": prereg_sha,
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "webis-touche2020",
        "n_docs": n_docs,
        "n_queries": n_q,
        "query_overlap_audit": {"overlaps": overlaps, "total_overlap": sum(overlaps.values())},
        "policies": pol_summary,
        "p9_delta_u_w010": round(delta_u, 5),
        "pass_5pct_gate": bool(pass_5pct),
        "pass_1pct_gate": bool(pass_1pct),
        "all_ok": True,  # script executed cleanly; gate verdict reported explicitly above
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(
        f"{_sha256_file(res_p)}  results.json\n{_sha256_file(prereg_p)}  prereg_round211_external.json\n"
    )
    print(f"R211p2 webis-touche2020 done n_docs={n_docs} n_q={n_q} overlap={sum(overlaps.values())} enc={enc_s}s")
    print(f"  p9: dU={delta_u:+.5f} dor={p9['mean_dormant_hit10']:.4f} ub95={p9['max_ub95']:.5f} base_ok={p9['mean_base_ok']} pass5%={pass_5pct} pass1%={pass_1pct}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
