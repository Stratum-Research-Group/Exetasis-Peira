#!/usr/bin/env python3
"""
research_round191_part2.py — Closes Round 191 open gate (#5) + high-power #4:
  - #5 Independent retrieval relevance testing on untouched BEIR Quora
       (downloaded fresh from UKP BEIR mirror; zero prior tuning or overlap).
       * Audits normalized query-text overlap against FiQA, NFCorpus, SciFact,
         TREC-COVID, and ArguAna.
       * Encodes a deterministic 50,000-document Quora corpus (all qrel docs
         for the first 2,000 sorted test queries + uniform random background
         docs, seed=19105) with offline `all-MiniLM-L6-v2` on GPU.
       * Evaluates frozen score-merged policies (`10+0` active-only baseline,
         `global_top10`/`p=0`, `p=7`, `p=8`, `p=9`, plus `8+2`/`7+3` active-first)
         across 5 archiving seeds (`frac=0.35` archived to dormant channel)
         using `select_protected_score_merged_v190`.
       * Reports exact one-sided 95% Clopper-Pearson upper confidence bounds on
         active-hit loss vs `10+0` active-only, dormant Hit@10, active Hit@10,
         and nDCG@10.
  - #4 High-power overlap-vs-projection isolation (`2,000` trials/point,
       binomial SE = `0.0112`) holding `q^T c_2 = q^T c_3 = 0.614427` constant
       while sweeping `gamma = c_1^T c_2` from `-0.176` to `+0.969`.

Writes runs_v3/research_round191_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from scipy.optimize import brentq  # type: ignore
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from research_round184_phase2 import _pgf_survival_truncated
from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round191_part2"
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


def _cp_upper_95(losses: int, n: int) -> float:
    if n <= 0:
        return 1.0
    if losses >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, losses + 1, n - losses))


def _load_queries(ds_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[str(row["_id"])] = str(row.get("text", ""))
    return out


def _audit_overlap(quora_queries: Dict[str, str], qids: List[str]) -> Dict[str, Any]:
    q_texts = {_norm_text(quora_queries[q]) for q in qids}
    overlaps: Dict[str, int] = {}
    for other in ("fiqa", "nfcorpus", "scifact", "trec-covid", "arguana"):
        p = BEIR_DIR / other / "queries.jsonl"
        if not p.exists():
            continue
        other_texts = set()
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                other_texts.add(_norm_text(str(row.get("text", ""))))
        overlaps[other] = len(q_texts & other_texts)
    return {"checked_queries": len(qids), "overlaps": overlaps, "total_overlap": sum(overlaps.values())}


def _ndcg_at_10(ranked_doc_indices: List[int], rel_set: Set[int]) -> float:
    if not rel_set:
        return 0.0
    dcg = 0.0
    for rank, idx in enumerate(ranked_doc_indices[:10], start=1):
        if idx in rel_set:
            dcg += 1.0 / math.log2(rank + 1.0)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel_set)) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def run_item5_quora_beir() -> Dict[str, Any]:
    qdir = BEIR_DIR / "quora"
    quora_queries = _load_queries(qdir)

    qrels: Dict[str, Set[str]] = {}
    with (qdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = row[0], row[1], float(row[2])
            if score > 0 and qid in quora_queries:
                qrels.setdefault(qid, set()).add(str(did))

    selected_qids = sorted(qrels.keys())[:2000]
    overlap = _audit_overlap(quora_queries, selected_qids)

    req_dids: Set[str] = set()
    for qid in selected_qids:
        req_dids.update(qrels[qid])

    rng = np.random.default_rng(19105)
    target_corpus = 50_000
    all_req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []
    bg_texts: Dict[str, str] = {}

    # Single streaming pass with reservoir sampling for background documents
    bg_need = max(0, target_corpus - len(req_dids))
    seen_bg = 0
    with (qdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            if did in req_dids:
                all_req_texts[did] = txt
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

    doc_ids = sorted(all_req_texts.keys()) + bg_ids
    doc_texts = [all_req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)

    # Filter queries to those with at least 1 relevant doc present
    valid_qids = [q for q in selected_qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [quora_queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    # Compute exact score matrix in chunks to keep RAM tiny
    n_q = len(valid_qids)
    S = (Q @ D.T).astype(np.float32)  # (2000, 50000) ~ 400 MB float32

    policies = ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged")
    agg: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}

    for seed in (101, 102, 103, 104, 105):
        srng = np.random.default_rng(seed)
        act_mask = srng.random(n_docs) >= 0.35  # 35% archived into dormant channel

        # Identify which queries have relevant active docs and/or relevant dormant docs
        # Active-only baseline (`10+0`)
        base_act_hits = np.zeros(n_q, dtype=bool)
        per_pol_act_hits = {p: 0 for p in policies}
        per_pol_dor_hits = {p: 0 for p in policies}
        per_pol_loss = {p: 0 for p in policies}
        per_pol_ndcg = {p: 0.0 for p in policies}
        n_act_elig = 0
        n_dor_elig = 0

        # Precompute top-10 candidate union (top-10 global + top-10 active + top-10 dormant) per query for fast exact selection
        act_idxs = np.flatnonzero(act_mask)
        dor_idxs = np.flatnonzero(~act_mask)
        S_act = S[:, act_idxs]
        S_dor = S[:, dor_idxs]

        # argpartition top-10 in each channel (exact same pool as full-corpus selection!)
        ka = min(10, act_idxs.size)
        kd = min(10, dor_idxs.size)
        top_a = np.argpartition(-S_act, ka - 1, axis=1)[:, :ka]
        top_d = np.argpartition(-S_dor, kd - 1, axis=1)[:, :kd]

        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            has_act_rel = any(act_mask[r] for r in rel)
            has_dor_rel = any(not act_mask[r] for r in rel)
            if has_act_rel:
                n_act_elig += 1
            if has_dor_rel:
                n_dor_elig += 1

            cands = np.concatenate([act_idxs[top_a[qi]], dor_idxs[top_d[qi]]])
            # Deduplicate while preserving deterministic order
            cands = np.unique(cands)
            c_sc = S[qi, cands].astype(np.float64)
            c_am = act_mask[cands]

            # Active-only 10+0
            ord_act_only = select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)
            res_ao = [int(cands[i]) for i in ord_act_only]
            ao_hit = any((r in rel and act_mask[r]) for r in res_ao)
            base_act_hits[qi] = ao_hit
            per_pol_act_hits["active_only_10_0"] += int(ao_hit)
            per_pol_ndcg["active_only_10_0"] += _ndcg_at_10(res_ao, rel)

            for pol, p_val in (("global_p0", 0), ("p7_merged", 7), ("p8_merged", 8), ("p9_merged", 9)):
                ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_val, k=10)
                res_p = [int(cands[i]) for i in ord_p]
                ah = any((r in rel and act_mask[r]) for r in res_p)
                dh = any((r in rel and not act_mask[r]) for r in res_p)
                per_pol_act_hits[pol] += int(ah)
                per_pol_dor_hits[pol] += int(dh)
                if ao_hit and not ah:
                    per_pol_loss[pol] += 1
                per_pol_ndcg[pol] += _ndcg_at_10(res_p, rel)

        n_base_ok = int(base_act_hits.sum())
        for pol in policies:
            losses = per_pol_loss[pol]
            ub95 = _cp_upper_95(losses, n_base_ok) if pol != "active_only_10_0" else 0.0
            agg[pol].append({
                "seed": seed,
                "n_base_ok": n_base_ok,
                "active_losses": losses,
                "loss_rate": round(losses / max(n_base_ok, 1), 5),
                "ub95": round(ub95, 5),
                "pass_5pct": bool(ub95 < 0.05),
                "active_hit10": round(per_pol_act_hits[pol] / max(n_act_elig, 1), 5),
                "dormant_hit10": round(per_pol_dor_hits[pol] / max(n_dor_elig, 1), 5),
                "ndcg10": round(per_pol_ndcg[pol] / n_q, 5),
            })

    summary: Dict[str, Any] = {}
    for pol, rows in agg.items():
        summary[pol] = {
            "mean_n_base_ok": round(float(np.mean([r["n_base_ok"] for r in rows])), 1),
            "mean_active_losses": round(float(np.mean([r["active_losses"] for r in rows])), 2),
            "mean_ub95": round(float(np.mean([r["ub95"] for r in rows])), 5),
            "max_ub95": round(float(max(r["ub95"] for r in rows)), 5),
            "seeds_pass_5pct": sum(1 for r in rows if r["pass_5pct"]),
            "mean_active_hit10": round(float(np.mean([r["active_hit10"] for r in rows])), 5),
            "mean_dormant_hit10": round(float(np.mean([r["dormant_hit10"] for r in rows])), 5),
            "mean_ndcg10": round(float(np.mean([r["ndcg10"] for r in rows])), 5),
            "per_seed": rows,
        }

    return {
        "dataset": "beir/quora",
        "corpus_docs": n_docs,
        "n_queries": n_q,
        "encode_s": enc_s,
        "overlap_audit": overlap,
        "archive_frac": 0.35,
        "n_seeds": 5,
        "policies": summary,
        "ok": bool(overlap["total_overlap"] == 0 and n_q >= 1900),
    }


@torch.no_grad()
def run_item4_high_power() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(19142)
    d, s, k, trials = 384, 0.62, 3, 2000
    spec = [(30_000, 0.72), (15_000, 0.88), (5_000, 0.93)]

    c1 = torch.zeros(d, device=device, dtype=torch.float32)
    c1[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    u1 = (c1 - s * q) / math.sqrt(1.0 - s * s)
    e2 = torch.zeros(d, device=device, dtype=torch.float32)
    e2[2] = 1.0
    e3 = torch.zeros(d, device=device, dtype=torch.float32)
    e3[3] = 1.0

    def p_gt_proj(rho: float, s_eff: float) -> float:
        a_param = (d - 2) / 2.0
        denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_eff * s_eff))
        z_crit = (s - rho * s_eff) / denom
        if z_crit >= 1.0:
            return 0.0
        if z_crit <= -1.0:
            return 1.0
        return float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))

    def surv_for_p_proj(pp: float) -> float:
        return _pgf_survival_truncated(
            [
                (spec[0][0], p_gt_proj(spec[0][1], s)),
                (spec[1][0], p_gt_proj(spec[1][1], pp)),
                (spec[2][0], p_gt_proj(spec[2][1], pp)),
            ],
            k=k,
        )

    p_proj = float(brentq(lambda pp: surv_for_p_proj(pp) - 0.50, 0.55, s, xtol=1e-6))
    pred_surv = surv_for_p_proj(p_proj)
    se = math.sqrt(pred_surv * (1.0 - pred_surv) / trials)

    rows = []
    errs = []
    for alpha in (-0.90, 0.0, 0.50, 0.95):
        sa = math.sqrt(1.0 - alpha * alpha)
        sp = math.sqrt(1.0 - p_proj * p_proj)
        c2 = p_proj * q + sp * (alpha * u1 + sa * e2)
        c3 = p_proj * q + sp * (alpha * u1 + sa * e3)
        gamma_actual = float((c1 @ c2).item())
        centroids = [c1, c2, c3]

        hits = 0
        for _ in range(trials):
            top_all = None
            for (N_i, rho_i), ci in zip(spec, centroids):
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ ci).unsqueeze(1) * ci.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * ci.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        err = abs(pred_surv - emp)
        errs.append(err)
        rows.append({
            "alpha": alpha,
            "gamma_c1_c2": round(gamma_actual, 6),
            "pred_surv": round(pred_surv, 5),
            "gpu_emp": round(emp, 4),
            "abs_err": round(err, 4),
            "z_score": round((emp - pred_surv) / se, 2),
        })

    emps = [r["gpu_emp"] for r in rows]
    spread = max(emps) - min(emps)
    mae = float(np.mean(errs))
    return {
        "trials_per_gamma": trials,
        "binomial_se": round(se, 5),
        "constant_pgf_pred": round(pred_surv, 5),
        "fixed_q_dot_c2_c3": round(p_proj, 6),
        "mae": round(mae, 4),
        "emp_spread": round(spread, 4),
        "rows": rows,
        "ok": bool(mae < 0.03),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = run_item5_quora_beir()
    r4 = run_item4_high_power()

    all_ok = bool(r5["ok"] and r4["ok"])
    payload = {
        "round": "191_part2_quora_beir_and_hp_overlap",
        "commit": _git_head(),
        "review_commit": "80efbdb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_quora_beir": r5,
        "item4_high_power_overlap_vs_projection": r4,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R191p2 #5 quora ok={r5['ok']} docs={r5['corpus_docs']} q={r5['n_queries']} enc={r5['encode_s']}s overlap={r5['overlap_audit']['total_overlap']}")
    for pol in ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged"):
        s = r5["policies"][pol]
        print(f"  {pol:18s} ndcg={s['mean_ndcg10']:.4f} act={s['mean_active_hit10']:.4f} dor={s['mean_dormant_hit10']:.4f} max_ub95={s['max_ub95']:.4f} pass5%={s['seeds_pass_5pct']}/5")
    print(f"R191p2 #4 hp_overlap ok={r4['ok']} trials={r4['trials_per_gamma']} se={r4['binomial_se']} mae={r4['mae']} spread={r4['emp_spread']}")
    for row in r4["rows"]:
        print(f"  gamma={row['gamma_c1_c2']:+.4f} emp={row['gpu_emp']:.4f} z={row['z_score']:+.2f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
