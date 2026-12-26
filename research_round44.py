#!/usr/bin/env python3
"""
research_round44.py — Five-part Round 44 investigation:
  - Q1 (CRITICAL): Reversible selective forgetting (1A restored router, 1B independent
        ridge probe on frozen experts, 1C decay curve at dt in {8, 64, 256, 640}).
  - Q2 (CRITICAL): Scientific evidence integrity (2A full evidence trail, 2B gold-doc
        vs alternative-doc accuracy, 2C counterfactual unrelated-evidence replacement).
  - Q3 (HIGH): Autonomous hysteresis (3A ablation delay vs separate entry/exit,
        3B randomized disturbance durations/amplitudes/spacing, 3C frequency/duration/
        recovery/runtime).
  - Q4 (HIGH): Computational efficiency of reversible memory (4A K in {8, 16, 32},
        4B separate forward/reverse time, bytes, solver failures, 4C uniform vs
        clustered-burst instability).
  - Q5 (HIGH): Evidence-aware retrieval reranking over identical top-10/top-32
        SciFact candidates (5A dense vs lexical vs hybrid vs NLI-relevance rerank,
        5B failure funnel, 5C latency & throughput).

Writes structured JSON to runs_v3/research_round44/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round44"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_data" / "scifact_full" / "data"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _boot_ci_diff(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean_diff": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


# ---------------------------------------------------------------------------
# Shared SciFact loader & encoder
# ---------------------------------------------------------------------------
def _load_scifact_dev() -> Tuple[List[str], List[List[str]], List[str], List[Dict[str, Any]]]:
    doc_ids, doc_sents, doc_texts = [], [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            doc_ids.append(str(r["doc_id"]))
            doc_sents.append(r["abstract"])
            doc_texts.append((r.get("title", "") + " " + " ".join(r["abstract"])).strip())
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}

    pairs = []
    seen = set()
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = r["id"]; claim = r["claim"].strip()
            for did, ev_list in r.get("evidence", {}).items():
                key = (cid, str(did))
                if key in seen or str(did) not in id_to_idx:
                    continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1:
                    continue
                d_idx = id_to_idx[str(did)]
                s_idxs = sorted({i for e in ev_list for i in e.get("sentences", []) if 0 <= i < len(doc_sents[d_idx])})
                if not s_idxs:
                    continue
                seen.add(key)
                pairs.append({
                    "claim_id": cid, "gold_doc_id": str(did), "gold_doc_idx": d_idx,
                    "gold_sent_idxs": s_idxs, "claim": claim,
                    "gold": "supported" if "SUPPORT" in labels else "contradicted",
                })
    return doc_ids, doc_sents, doc_texts, pairs


# ---------------------------------------------------------------------------
# Q1: Reversible selective forgetting (1A restored router, 1B ridge probe, 1C curve)
# ---------------------------------------------------------------------------
def run_q1_reversible_forgetting(K_real: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1: Reversible Selective Forgetting (Active / Dormant / Probe @ dt={8,64,256,640}, 30 Seeds) ===", flush=True)
    N_k, dk, dv, B, Tw, T1 = K_real.shape[0], 16, 8, 32, 400, 960
    dts = (8, 64, 256, 640)
    T_max = T1 + max(dts)
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]

    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)

    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    # Track MSE against OLD pre-erasure Q0 target (lower = more recoverable!)
    stats = {
        dt: {"active_old_q0": [], "restored_old_q0": [], "probe_old_q0": [], "active_q1": [], "baseline_zero_q0": []}
        for dt in dts
    }
    pre_erasure_q0 = []

    for seed in range(44100, 44130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5

        # Fixed held-out probe train/test sets (64 each)
        q_tr = K_real[torch.randint(0, N_k, (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_real[torch.randint(0, N_k, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_te_old_q0 = y_te_base @ Q0
        y_te_q1 = y_te_base @ Q1
        zero_mse = float(y_te_old_q0.square().mean().item())

        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda"); lw_ag = torch.zeros(B, 2, 4, device="cuda")
            C_s = torch.zeros(dv, dv, device="cuda"); Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
            Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T

            snap_lw_ag = None; snap_Pa0 = None; snap_Pa1 = None

            def _eval_geo(sq_x, lw, p0, p1):
                # Mean across batch of expert matrices applied to held-out queries
                M_mean = [Ms[m].mean(dim=0) for m in experts]  # each (dv, Df)
                qp = torch.stack([sq_x @ mm.T for mm in M_mean], dim=2)  # (N, dv, 4)
                w0 = torch.softmax(lw[:, 0], -1).mean(dim=0)  # (4,)
                w1 = torch.softmax(lw[:, 1], -1).mean(dim=0)  # (4,)
                y0 = (qp * w0.view(1, 1, 4)).sum(-1) @ p0
                y1 = (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                return y0 + y1, qp

            for t in range(1, T_max + 1):
                kt = K_real[torch.randint(0, N_k, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= T1 else (base - (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                qp = torch.stack(preds, dim=2); ds = qp - vt.unsqueeze(-1)
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                if t > Tw:
                    er = ds[:, :, 1]; eh = er * torch.clamp(1.5 / er.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
                    C_s = 0.88 * C_s + 0.12 * ((eh.T @ eh) / B)
                    if t % 16 == 0:
                        _, ev = torch.linalg.eigh(C_s); Qa0 = ev[:, -4:]; Qa1 = ev[:, :4]; Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
                for si, Qs in ((0, Qa0), (1, Qa1)):
                    lw_ag[:, si] = 0.96 * lw_ag[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
                lw_ag -= lw_ag.max(-1, keepdim=True).values
                e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
                e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
                e2 = vt - preds[2]; ae2 = e2.abs()
                if t <= Tw:
                    Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae2
                else:
                    z2 = (ae2 - 1.4 * r_u) / r_u.clamp(min=0.05); c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = c_u > 1.2
                    Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                    r_u = 0.99 * r_u + 0.01 * torch.where(on2, r_u, torch.minimum(ae2, 2.5 * r_u))
                yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
                if t <= Tw:
                    Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae3
                else:
                    z3 = (ae3 - 1.4 * r_h) / r_h.clamp(min=0.05); c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                    pa_h = 0.93 * pa_h + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
                    on3 = (c_h > 1.2) & (pa_h > 0.35)
                    Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                    r_h = 0.99 * r_h + 0.01 * torch.where(on3, r_h, torch.minimum(ae3, 2.5 * r_h))

                if t == T1:
                    snap_lw_ag = lw_ag.clone()
                    snap_Pa0 = Pa0.clone()
                    snap_Pa1 = Pa1.clone()
                    p_pre, _ = _eval_geo(sq_te, lw_ag, Pa0, Pa1)
                    pre_erasure_q0.append(float((p_pre @ Q0 - y_te_old_q0).square().mean().item()))

                dt = t - T1
                if dt in dts:
                    p_act, qp_te = _eval_geo(sq_te, lw_ag, Pa0, Pa1)
                    p_rst, _ = _eval_geo(sq_te, snap_lw_ag, snap_Pa0, snap_Pa1)
                    # Independent ridge probe trained ONLY on frozen expert outputs at current step t
                    _, qp_tr = _eval_geo(sq_tr, lw_ag, Pa0, Pa1)
                    X_tr = qp_tr.reshape(64, dv * 4)
                    X_te = qp_te.reshape(64, dv * 4)
                    reg = 1.0 * torch.eye(dv * 4, device="cuda")
                    Wp = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr_old)
                    y_pr = X_te @ Wp

                    stats[dt]["active_old_q0"].append(float((p_act @ Q0 - y_te_old_q0).square().mean().item()))
                    stats[dt]["restored_old_q0"].append(float((p_rst @ Q0 - y_te_old_q0).square().mean().item()))
                    stats[dt]["probe_old_q0"].append(float((y_pr - y_te_old_q0).square().mean().item()))
                    stats[dt]["active_q1"].append(float((p_act @ Q1 - y_te_q1).square().mean().item()))
                    stats[dt]["baseline_zero_q0"].append(zero_mse)

    summary = {"pre_erasure_active_old_q0_mse": float(np.mean(pre_erasure_q0)), "horizons": {}}
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in stats[dt].items()}
        ci_rst = _boot_ci_diff(stats[dt]["restored_old_q0"], stats[dt]["active_old_q0"], seed=dt)
        ci_prb = _boot_ci_diff(stats[dt]["probe_old_q0"], stats[dt]["baseline_zero_q0"], seed=dt + 1)
        s["restored_minus_active"] = ci_rst
        s["probe_minus_zero_baseline"] = ci_prb
        summary["horizons"][f"dt={dt}"] = s
        print(
            f"  dt={dt:3d} | active={s['active_old_q0']:.4f} | restored={s['restored_old_q0']:.4f} ({ci_rst['mean_diff']:+.4f}) | "
            f"probe={s['probe_old_q0']:.4f} (vs zero={s['baseline_zero_q0']:.4f}) | Q1_static={s['active_q1']:.4f}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Q2 + Q5: Evidence integrity (2A/2B/2C) & top-10 reranking (5A/5B/5C)
# ---------------------------------------------------------------------------
_STOP = {"the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as", "at", "from", "is", "are", "was", "were", "that", "this"}


def _toks(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2 and t not in _STOP]


def _select_top3_str(sents: List[str], claim: str) -> str:
    ct = set(_toks(claim))
    scored = sorted(((len(ct & set(_toks(s))) / max(len(ct), 1), i, s) for i, s in enumerate(sents)), key=lambda x: -x[0])
    chosen = sorted(scored[:3], key=lambda x: x[1])
    return " ".join(s.strip() for _, _, s in chosen)


def run_q2_and_q5(
    doc_ids: List[str], doc_sents: List[List[str]], doc_texts: List[str],
    pairs: List[Dict[str, Any]], db_gpu: torch.Tensor,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== Q5: Reranking Top-10/Top-32 Real SciFact Candidates (5A/5B/5C) ===", flush=True)
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    qs_gpu = torch.tensor(emb.encode([p["claim"] for p in pairs], batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32), device="cuda")
    del emb; torch.cuda.empty_cache()

    sims = qs_gpu @ db_gpu.T
    top32_vals, top32_idx = torch.topk(sims, k=32, dim=-1)
    top32_vals_np = top32_vals.cpu().numpy()
    top32_idx_np = top32_idx.cpu().numpy()

    # Build lightweight IDF index for lexical BM25-lite reranking
    df = Counter()
    doc_tf = []
    for txt in doc_texts:
        c = Counter(_toks(txt))
        doc_tf.append(c)
        for t in c:
            df[t] += 1
    N_docs = len(doc_texts)
    idf = {t: math.log((N_docs + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    def _lex_score(claim: str, d_idx: int) -> float:
        ct = _toks(claim)
        tf = doc_tf[d_idx]
        return sum(idf.get(t, 0.0) * (tf[t] / (tf[t] + 1.5)) for t in ct if t in tf)

    def _eval_ranker(ranked_lists: List[List[int]]) -> Dict[str, float]:
        r1 = r5 = r10 = mrr = 0.0
        for p, rl in zip(pairs, ranked_lists):
            g = p["gold_doc_idx"]
            if g == rl[0]: r1 += 1
            if g in rl[:5]: r5 += 1
            if g in rl[:10]:
                r10 += 1
                mrr += 1.0 / (rl[:10].index(g) + 1)
        n = float(len(pairs))
        return {"R@1": r1 / n, "R@5": r5 / n, "R@10": r10 / n, "MRR@10": mrr / n}

    t0_lex = time.perf_counter()
    dense_lists = [top32_idx_np[i, :10].tolist() for i in range(len(pairs))]
    lex_lists = []
    hyb_lists = []
    for i, p in enumerate(pairs):
        cands = top32_idx_np[i, :10].tolist()
        d_s = top32_vals_np[i, :10]
        l_s = np.array([_lex_score(p["claim"], d) for d in cands], dtype=np.float64)
        l_n = l_s / max(l_s.max(), 1e-6)
        d_n = (d_s - d_s.min()) / max(float(d_s.max() - d_s.min()), 1e-6)
        lex_lists.append([cands[j] for j in np.argsort(-l_s)])
        hyb_lists.append([cands[j] for j in np.argsort(-(0.65 * d_n + 0.35 * l_n))])
    t_lex_ms = (time.perf_counter() - t0_lex) * 1000.0 / len(pairs)

    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    t0_ce = time.perf_counter()
    ce_pairs = []
    for i, p in enumerate(pairs):
        for d in top32_idx_np[i, :10]:
            ce_pairs.append((_select_top3_str(doc_sents[int(d)], p["claim"]), p["claim"]))
    ce_logits = nli.predict(ce_pairs, batch_size=64, show_progress_bar=False).reshape(len(pairs), 10, 3)
    t_ce_ms = (time.perf_counter() - t0_ce) * 1000.0 / len(pairs)

    ce_lists = []
    for i in range(len(pairs)):
        cands = top32_idx_np[i, :10].tolist()
        # Evidence-relevance score = max(contradiction, entailment) - neutral
        rel_sc = np.maximum(ce_logits[i, :, 0], ce_logits[i, :, 1]) - ce_logits[i, :, 2]
        ce_lists.append([cands[j] for j in np.argsort(-rel_sc)])

    q5_metrics = {
        "dense_top10": {**_eval_ranker(dense_lists), "rerank_ms_per_q": 0.0},
        "lexical_bm25lite": {**_eval_ranker(lex_lists), "rerank_ms_per_q": t_lex_ms},
        "hybrid_dense_lex": {**_eval_ranker(hyb_lists), "rerank_ms_per_q": t_lex_ms},
        "nli_relevance_rerank": {**_eval_ranker(ce_lists), "rerank_ms_per_q": t_ce_ms},
    }
    for k, m in q5_metrics.items():
        print(f"  {k:22s} | R@1={m['R@1']:.3f} R@5={m['R@5']:.3f} R@10={m['R@10']:.3f} MRR@10={m['MRR@10']:.3f} | {m['rerank_ms_per_q']:.2f} ms/q", flush=True)

    # ------------------------------------------------------------------
    # Q2: Evidence Integrity (2A trail, 2B gold-doc vs alt-doc, 2C counterfactual!)
    # ------------------------------------------------------------------
    print("\n=== Q2: Scientific Evidence Integrity (2A trail, 2B gold vs alt doc, 2C counterfactual) ===", flush=True)
    e2e_docs = [rl[0] for rl in hyb_lists]  # use best cheap hybrid top-1 doc
    e2e_evs = [_select_top3_str(doc_sents[d], p["claim"]) for d, p in zip(e2e_docs, pairs)]
    # Deterministic unrelated evidence (shift doc by +500 mod N_docs)
    unrel_evs = [_select_top3_str(doc_sents[(d + 500) % len(doc_sents)], p["claim"]) for d, p in zip(e2e_docs, pairs)]

    lg_e2e = nli.predict([(e, p["claim"]) for e, p in zip(e2e_evs, pairs)], batch_size=32, show_progress_bar=False)
    lg_unr = nli.predict([(e, p["claim"]) for e, p in zip(unrel_evs, pairs)], batch_size=32, show_progress_bar=False)

    id2 = {0: "contradicted", 1: "supported", 2: "neutral"}
    gold_hit_bin = gold_hit_tot = alt_bin = alt_tot = 0
    cf_unchanged_3 = cf_to_neu_3 = cf_false_sup_3 = cf_false_con_3 = 0
    cf_unchanged_bin = 0
    funnel = {"doc_miss": 0, "doc_hit_nli_neutral": 0, "doc_hit_nli_wrong_pol": 0, "doc_hit_nli_correct": 0}
    trail_sample = []

    for i, p in enumerate(pairs):
        is_gold = (e2e_docs[i] == p["gold_doc_idx"])
        p3 = id2[int(np.argmax(lg_e2e[i]))]
        pb = "contradicted" if lg_e2e[i][0] > lg_e2e[i][1] else "supported"
        u3 = id2[int(np.argmax(lg_unr[i]))]
        ub = "contradicted" if lg_unr[i][0] > lg_unr[i][1] else "supported"
        ok_b = (pb == p["gold"])

        if is_gold:
            gold_hit_tot += 1; gold_hit_bin += int(ok_b)
            if p3 == "neutral":
                funnel["doc_hit_nli_neutral"] += 1
            elif p3 == p["gold"]:
                funnel["doc_hit_nli_correct"] += 1
            else:
                funnel["doc_hit_nli_wrong_pol"] += 1
        else:
            alt_tot += 1; alt_bin += int(ok_b)
            funnel["doc_miss"] += 1

        if u3 == p3: cf_unchanged_3 += 1
        if u3 == "neutral": cf_to_neu_3 += 1
        if u3 == "supported": cf_false_sup_3 += 1
        if u3 == "contradicted": cf_false_con_3 += 1
        if ub == pb: cf_unchanged_bin += 1

        if i < 15:
            trail_sample.append({
                "claim_id": p["claim_id"], "claim": p["claim"], "gold": p["gold"],
                "gold_doc_id": p["gold_doc_id"], "retrieved_doc_id": doc_ids[e2e_docs[i]],
                "is_gold_doc": is_gold, "nli_3way": p3, "nli_binary": pb,
                "counterfactual_nli_3way": u3, "counterfactual_nli_binary": ub,
            })

    n = float(len(pairs))
    q2_res = {
        "2B_gold_doc_n": gold_hit_tot,
        "2B_gold_doc_bin_acc": float(gold_hit_bin / max(gold_hit_tot, 1)),
        "2B_alt_doc_n": alt_tot,
        "2B_alt_doc_bin_acc": float(alt_bin / max(alt_tot, 1)),
        "2C_counterfactual_n": len(pairs),
        "2C_3way_unchanged_rate": float(cf_unchanged_3 / n),
        "2C_3way_to_neutral_rate": float(cf_to_neu_3 / n),
        "2C_3way_false_supported_rate": float(cf_false_sup_3 / n),
        "2C_3way_false_contradicted_rate": float(cf_false_con_3 / n),
        "2C_binary_unchanged_rate": float(cf_unchanged_bin / n),
        "2A_trail_sample_15": trail_sample,
    }
    print(f"  2B: gold_doc ({gold_hit_tot}) bin_acc={q2_res['2B_gold_doc_bin_acc']:.3f} | alt_doc ({alt_tot}) bin_acc={q2_res['2B_alt_doc_bin_acc']:.3f}", flush=True)
    print(f"  2C (unrelated evidence): 3way->neutral={q2_res['2C_3way_to_neutral_rate']:.3f} | unchanged={q2_res['2C_3way_unchanged_rate']:.3f} | false_sup={q2_res['2C_3way_false_supported_rate']:.3f} false_con={q2_res['2C_3way_false_contradicted_rate']:.3f} | bin_unchanged={q2_res['2C_binary_unchanged_rate']:.3f}", flush=True)
    q5_res = {"rerankers": q5_metrics, "5B_failure_funnel": funnel}
    return q2_res, q5_res


# ---------------------------------------------------------------------------
# Q3: Autonomous hysteresis under randomized disturbances (80 seeds)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_autonomous_hysteresis() -> Dict[str, Any]:
    print("\n=== Q3: Autonomous Hysteresis under Randomized Disturbances (80 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 600, 80
    names = ("fixed_0.85", "v2_no_delay", "v3_delay_only", "v4_hyst_fixed", "v5_auto_hyst")
    res = {m: {"ov": [], "events": [], "steps": [], "rec": [], "ms": []} for m in names}

    for seed in range(n_seeds):
        rng = np.random.default_rng(44300 + seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy()
        U1 = _skew_rot(dv, 0, 4, 1.3) @ _skew_rot(dv, 1, 5, 1.0) @ U0
        t_shift = int(rng.integers(220, 320))
        # Randomize 5 disturbance bursts with variable durations [1, 8] & amplitudes [3.0, 12.0]
        spike_amp: Dict[int, float] = {}
        for _ in range(5):
            s0 = int(rng.integers(40, t_shift - 20)) if rng.random() < 0.6 else int(rng.integers(t_shift + 80, T - 20))
            dur = int(rng.integers(1, 9))
            amp = float(rng.uniform(3.0, 12.0))
            for k in range(s0, min(T, s0 + dur)):
                spike_amp[k] = amp

        # Pre-generate observations so all 5 controllers see the exact same data
        P_trues = [(U0 @ U0.T) if t < t_shift else (U1 @ U1.T) for t in range(T)]
        Cts = []
        for t in range(T):
            ns = spike_amp.get(t, 0.35)
            L = np.linalg.cholesky(2.0 * P_trues[t] + ns * np.eye(dv))
            S = rng.normal(size=(24, dv)) @ L.T
            Cts.append((S.T @ S) / 24.0)

        for m in names:
            t0 = time.perf_counter()
            C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
            persist = 0; fast = False; prev_fast = False
            ev_cnt = st_cnt = 0; rec_t = None; ovs = []
            # Adaptive persistence threshold for v5: starts at 3, bumps up when short bursts revert
            p_thr = 3.0; cur_run = 0
            for t in range(T):
                Ct = Cts[t]; Pt = P_trues[t]
                Cf = 0.65 * Cf + 0.35 * Ct; Cs = 0.92 * Cs + 0.08 * Ct
                _, ef = np.linalg.eigh(Cf); Pf = ef[:, -r:] @ ef[:, -r:].T
                _, es = np.linalg.eigh(Cs); Ps = es[:, -r:] @ es[:, -r:].T
                gap = float(np.linalg.norm(Pf - Ps, "fro"))
                if gap > 0.25:
                    persist = min(persist + 1, 12)
                    cur_run += 1
                else:
                    if 1 <= cur_run <= 6:
                        p_thr = min(6.0, 0.85 * p_thr + 0.15 * (cur_run + 1.0))
                    cur_run = 0
                    persist = max(persist - 1, 0)

                if m == "fixed_0.85":
                    gm = 0.85
                elif m == "v2_no_delay":
                    gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96))
                elif m == "v3_delay_only":
                    gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 3 else 0.95
                elif m == "v4_hyst_fixed":
                    if not fast and persist >= 4: fast = True
                    elif fast and gap < 0.18: fast = False
                    gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if fast else 0.95
                else:  # v5_auto_hyst
                    if not fast and persist >= p_thr: fast = True
                    elif fast and gap < 0.18: fast = False
                    gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if fast else 0.95

                is_fast = gm < 0.80
                if t < t_shift or t >= t_shift + 80:
                    if is_fast: st_cnt += 1
                    if is_fast and not prev_fast: ev_cnt += 1
                prev_fast = is_fast
                C = gm * C + (1.0 - gm) * Ct
                _, ec = np.linalg.eigh(C)
                om = float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r)
                ovs.append(om)
                if t >= t_shift and rec_t is None and om >= 0.98:
                    rec_t = t - t_shift
            res[m]["ov"].append(float(np.mean(ovs[30:])))
            res[m]["events"].append(float(ev_cnt))
            res[m]["steps"].append(float(st_cnt))
            res[m]["rec"].append(float(rec_t if rec_t is not None else 200))
            res[m]["ms"].append((time.perf_counter() - t0) * 1000.0)

    summary = {}
    for m in names:
        s = {k: float(np.mean(v)) for k, v in res[m].items()}
        summary[m] = s
        print(f"  {m:16s} | ov={s['ov']:.4f} | ev={s['events']:4.2f} steps={s['steps']:5.2f} | rec={s['rec']:4.1f} | {s['ms']:.1f} ms/run", flush=True)
    return {"n_seeds": n_seeds, "summary": summary}


# ---------------------------------------------------------------------------
# Q4: Computational efficiency of reversible memory (4A/4B/4C)
# ---------------------------------------------------------------------------
def run_q4_checkpoint_efficiency() -> Dict[str, Any]:
    print("\n=== Q4: Reversible Memory Computational Efficiency (Uniform vs Clustered, K={8,16,32}) ===", flush=True)
    H, d, alpha = 65536, 8, 0.25
    I = np.eye(d, dtype=np.float64)
    rng = np.random.default_rng(44400)
    R = rng.normal(size=(d, d))
    A = (R - R.T) * 0.12
    w = rng.normal(size=d) * 0.45
    z0 = rng.normal(size=d); z0 /= np.linalg.norm(z0)
    rows = []

    for regime in ("uniform", "clustered"):
        def _burst(t: int) -> bool:
            if regime == "uniform":
                return False
            return (12000 <= t < 13500) or (44000 <= t < 45500)

        for K in (8, 16, 32):
            for mode in ("fixed", "adaptive"):
                t0 = time.perf_counter()
                buf: List[Tuple[int, float, np.ndarray]] = []
                tau = 1.0; last_lg = 0.0; cum_lg = 0.0
                stride = max(1, H // (K + 1))
                z = z0.copy()
                for t in range(H):
                    wt = w * (4.0 if _burst(t) else 1.0)
                    k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, z))))))
                    M = I - 0.5 * alpha * k * A; P = I + 0.5 * alpha * k * A
                    Rm = np.linalg.solve(M, P)
                    zn = Rm @ z
                    if mode == "fixed":
                        if (t + 1) % stride == 0 and len(buf) < K and (t + 1) < H:
                            buf.append((t + 1, 0.0, zn.copy()))
                    else:
                        kp = k * (1.0 - k)
                        u = np.linalg.solve(M, alpha * kp * (A @ (0.5 * (z + zn))))
                        v = Rm.T @ u
                        denom = 1.0 + float(np.dot(wt, v))
                        lip = 1.0 + (float(np.linalg.norm(v)) * float(np.linalg.norm(wt))) / max(abs(denom), 1e-6)
                        cum_lg += math.log(lip)
                        if cum_lg - last_lg >= tau:
                            buf.append((t + 1, cum_lg, zn.copy()))
                            last_lg = cum_lg
                            while len(buf) > K:
                                bi = 0; bs = buf[1][1]
                                for i in range(1, len(buf) - 1):
                                    sp = buf[i + 1][1] - buf[i - 1][1]
                                    if sp < bs: bs = sp; bi = i
                                buf.pop(bi)
                            if len(buf) == K and cum_lg / float(K) > tau:
                                tau *= 1.5
                    z = zn
                t_fwd_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                ck_map = {st: arr for st, _, arr in buf}
                zc = z.copy()
                non_conv = 0
                for t in range(H - 1, -1, -1):
                    if (t + 1) in ck_map:
                        zc = ck_map[t + 1].copy()
                    wt = w * (4.0 if _burst(t) else 1.0)
                    zp = zc.copy()
                    for _ in range(12):
                        k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, zp))))))
                        zp_n = np.linalg.solve(I + 0.5 * alpha * k * A, (I - 0.5 * alpha * k * A) @ zc)
                        if float(np.linalg.norm(zp_n - zp)) < 1e-14:
                            zp = zp_n; break
                        zp = zp_n
                    else:
                        non_conv += 1
                    zc = zp
                t_rev_ms = (time.perf_counter() - t1) * 1000.0
                err = float(np.linalg.norm(zc - z0))
                rec = {
                    "regime": regime, "K": K, "mode": mode, "bytes": len(buf) * d * 8,
                    "fwd_ms": t_fwd_ms, "rev_ms": t_rev_ms, "total_ms": t_fwd_ms + t_rev_ms,
                    "solver_non_conv": non_conv, "z0_err": err,
                }
                rows.append(rec)
                print(f"  {regime:9s} K={K:2d} {mode:8s} | fwd={t_fwd_ms:6.0f}ms rev={t_rev_ms:6.0f}ms | err={err:.3e} | nc={non_conv}", flush=True)
    return {"H": H, "d": d, "rows": rows}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, doc_sents, doc_texts, pairs = _load_scifact_dev()

    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    db_np = emb.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del emb; torch.cuda.empty_cache()
    db_gpu = torch.tensor(db_np, device="cuda")
    _, _, Vt = np.linalg.svd(db_np, full_matrices=False)
    K_real = F.normalize(torch.tensor((db_np @ Vt[:16].T).astype(np.float32), device="cuda"), dim=-1)

    q1 = run_q1_reversible_forgetting(K_real)
    q2, q5 = run_q2_and_q5(doc_ids, doc_sents, doc_texts, pairs, db_gpu)
    q3 = run_q3_autonomous_hysteresis()
    q4 = run_q4_checkpoint_efficiency()

    payload = {
        "protocol": "research_round44_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_reversible_forgetting": q1,
        "Q2_evidence_integrity": q2,
        "Q3_autonomous_hysteresis": q3,
        "Q4_checkpoint_efficiency": q4,
        "Q5_reranking_and_funnel": q5,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
