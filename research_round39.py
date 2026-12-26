#!/usr/bin/env python3
"""
research_round39.py — Closing the two remaining locally-solvable Critical items
plus statistical hardening of unified_v2:
  - Q1 (CRITICAL): Online adaptive-decimation CAUSAL checkpointing (ZERO future info,
        strictly bounded buffer <= K checkpoints at EVERY step t in [1, H]) evaluated
        with ACTUAL autonomous float64 fixed-point reverse inversion (n_fp=16, no saved
        gates) across 5 trained Cayley-clutch models at H=65,536 (K=16 and K=32) vs
        matched-K fixed equal-stride checkpointing.
  - Q2 (CRITICAL): Relation extraction + lightweight token-overlap entity alignment
        feeding scientific_verifier.py on 100 real BEIR/SciFact abstract-claim pairs
        (reporting bare SV, extracted exact SV, and extracted entity-aligned SV).
  - Q3 (MEDIUM): Statistical significance of unified_v2 vs fixed_0.85 across all
        5 regimes (80 deterministic seeds/regime) with paired 95% bootstrap CIs.

Writes structured JSON to runs_v3/research_round39/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import harness as v2
import relation_extractor as re_ext
import scientific_verifier as sv

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round39"
DATA_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"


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
# Q1: Strictly causal online adaptive-decimation checkpointing @ H=65,536
# ---------------------------------------------------------------------------
def _cayley_step_t(z: torch.Tensor, A: torch.Tensor, w: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    k = torch.sigmoid(torch.dot(w, z) + b)
    I = torch.eye(z.shape[0], dtype=torch.float64, device=z.device)
    return torch.linalg.solve(I - 0.5 * alpha * k * A, (I + 0.5 * alpha * k * A) @ z)


def _reconstruct_segment_np(
    z_end: np.ndarray,
    A_fix: np.ndarray,
    w_fix: np.ndarray,
    b_fix: float,
    alpha: float,
    t_start: int,
    t_end: int,
    burst_mask: np.ndarray,
    z_ref_seg: np.ndarray,
    n_fp: int = 16,
) -> Tuple[float, float, np.ndarray]:
    d = z_end.shape[0]
    I = np.eye(d, dtype=np.float64)
    z_cur = z_end.copy()
    max_err = float(np.linalg.norm(z_cur - z_ref_seg[-1]))
    for t in range(t_end - 1, t_start - 1, -1):
        w_t = w_fix * (1.0 + 3.0 * burst_mask[t])
        z_prev = z_cur.copy()
        for _ in range(n_fp):
            arg = float(np.dot(w_t, z_prev) + b_fix)
            k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, arg))))
            z_prev = np.linalg.solve(I + 0.5 * alpha * k * A_fix, (I - 0.5 * alpha * k * A_fix) @ z_cur)
        z_cur = z_prev
        err = float(np.linalg.norm(z_cur - z_ref_seg[t - t_start]))
        if err > max_err:
            max_err = err
    start_err = float(np.linalg.norm(z_cur - z_ref_seg[0]))
    return max_err, start_err, z_cur


def _eval_plan(
    z_hist: np.ndarray,
    ck_list: List[int],
    A_fix: np.ndarray,
    w_fix: np.ndarray,
    b_fix: float,
    alpha: float,
    burst_mask: np.ndarray,
    H: int,
    n_fp: int = 16,
) -> Dict[str, Any]:
    pts = [0] + sorted(set(c for c in ck_list if 0 < c < H)) + [H]
    global_max_err = 0.0
    z0_hat = None
    for j in range(len(pts) - 1):
        ts, te = pts[j], pts[j + 1]
        me, _, zh = _reconstruct_segment_np(
            z_hist[te], A_fix, w_fix, b_fix, alpha, ts, te, burst_mask, z_hist[ts:te + 1], n_fp=n_fp
        )
        if me > global_max_err:
            global_max_err = me
        if ts == 0:
            z0_hat = zh
    z0 = z_hist[0]
    cos0 = float(np.dot(z0_hat, z0) / (np.linalg.norm(z0_hat) * np.linalg.norm(z0) + 1e-30))
    return {
        "n_ckpts": len(pts) - 2,
        "bytes_stored": int((len(pts) - 2) * z0.shape[0] * 8),
        "actual_max_seg_err": float(global_max_err),
        "actual_z0_err": float(np.linalg.norm(z0_hat - z0)),
        "actual_z0_cos": cos0,
    }


def _causal_decim_insert(buf: List[Tuple[int, float]], step: int, cum_lg: float, K_max: int) -> None:
    """
    Strictly causal streaming buffer of at most K_max checkpoints (step, cum_log_gain).
    When full (len == K_max + 1), evict the interior checkpoint whose removal yields
    the smallest merged segment log-gain — ZERO future information required!
    """
    buf.append((step, cum_lg))
    while len(buf) > K_max:
        if len(buf) <= 2:
            buf.pop(0)
            continue
        # Find interior index i (0 < i < len-1) minimizing (buf[i+1].lg - buf[i-1].lg)
        best_i = 0
        # For i=0, merged span from 0 to buf[1]
        best_span = buf[1][1]
        for i in range(1, len(buf) - 1):
            span = buf[i + 1][1] - buf[i - 1][1]
            if span < best_span:
                best_span = span
                best_i = i
        buf.pop(best_i)


def run_q1_causal_decim_65k() -> Dict[str, Any]:
    print("\n=== Q1: Strictly Causal Adaptive-Decimation Checkpointing @ H=65,536 (5 Trained Models, f64) ===", flush=True)
    H, d, alpha = 65536, 8, 0.25
    budgets = [16, 32]
    agg = {K: {"fixed": [], "causal": [], "ratios": []} for K in budgets}
    models_out = []

    for mi in range(5):
        seed = 39100 + mi
        g = torch.Generator(device="cpu").manual_seed(seed)
        R = torch.randn(d, d, generator=g, dtype=torch.float64)
        A = torch.nn.Parameter((R - R.T) * 0.12)
        w = torch.nn.Parameter(torch.randn(d, generator=g, dtype=torch.float64) * 0.45)
        b = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        opt = torch.optim.Adam([A, w, b], lr=0.04)
        z_in = F.normalize(torch.randn(d, generator=g, dtype=torch.float64), dim=0)
        tgt = F.normalize(torch.randn(d, generator=g, dtype=torch.float64), dim=0)
        for _ in range(35):
            opt.zero_grad()
            Ask = 0.5 * (A - A.T)
            z = z_in
            for _s in range(10):
                z = _cayley_step_t(z, Ask, w, b, alpha)
            loss = (z - tgt).square().sum()
            loss.backward()
            opt.step()

        A_fix = (0.5 * (A.detach() - A.detach().T)).cpu().numpy()
        w_fix = w.detach().cpu().numpy()
        b_fix = float(b.detach().item())

        # Single forward pass with strictly causal sensitivity accumulation & bounded buffer
        I = np.eye(d, dtype=np.float64)
        z = np.random.default_rng(seed + 777).normal(size=d)
        z /= np.linalg.norm(z)
        z_hist = np.empty((H + 1, d), dtype=np.float64)
        z_hist[0] = z

        burst_mask = np.zeros(H, dtype=np.float64)
        for bs in (8000, 27000, 51000):
            burst_mask[bs:bs + 1200] = 1.0

        # Online buffers (one per budget K), initialized with zero future knowledge
        bufs: Dict[int, List[Tuple[int, float]]] = {K: [] for K in budgets}
        tau: Dict[int, float] = {K: 1.0 for K in budgets}
        last_lg: Dict[int, float] = {K: 0.0 for K in budgets}
        cum_lg = 0.0

        for t in range(H):
            w_t = w_fix * (1.0 + 3.0 * burst_mask[t])
            arg = float(np.dot(w_t, z) + b_fix)
            k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, arg))))
            kp = k * (1.0 - k)
            M = I - 0.5 * alpha * k * A_fix
            P = I + 0.5 * alpha * k * A_fix
            R_mat = np.linalg.solve(M, P)
            z_next = R_mat @ z
            z_mid = 0.5 * (z + z_next)
            u = np.linalg.solve(M, alpha * kp * (A_fix @ z_mid))
            v = R_mat.T @ u
            denom = 1.0 + float(np.dot(w_t, v))
            lip = 1.0 + (float(np.linalg.norm(v)) * float(np.linalg.norm(w_t))) / max(abs(denom), 1e-6)
            cum_lg += math.log(lip)

            for K in budgets:
                if cum_lg - last_lg[K] >= tau[K]:
                    _causal_decim_insert(bufs[K], t + 1, cum_lg, K)
                    last_lg[K] = cum_lg
                    if len(bufs[K]) == K and cum_lg / float(K) > tau[K]:
                        tau[K] *= 1.5
            z = z_next
            z_hist[t + 1] = z

        mrec = {"model_id": mi, "seed": seed, "total_cum_lg": cum_lg, "budgets": {}}
        for K in budgets:
            ck_causal = [st for st, _ in bufs[K]]
            K_eff = len(ck_causal)
            ck_fixed = [int(round(i * H / (K_eff + 1))) for i in range(1, K_eff + 1)]
            ev_c = _eval_plan(z_hist, ck_causal, A_fix, w_fix, b_fix, alpha, burst_mask, H, n_fp=16)
            ev_f = _eval_plan(z_hist, ck_fixed, A_fix, w_fix, b_fix, alpha, burst_mask, H, n_fp=16)
            ratio = ev_f["actual_max_seg_err"] / max(ev_c["actual_max_seg_err"], 1e-30)
            agg[K]["fixed"].append(ev_f["actual_max_seg_err"])
            agg[K]["causal"].append(ev_c["actual_max_seg_err"])
            agg[K]["ratios"].append(ratio)
            mrec["budgets"][f"K={K}"] = {
                "K_eff": K_eff,
                "causal_ck_first5": ck_causal[:5],
                "causal_ck_last5": ck_causal[-5:],
                "causal": ev_c,
                "fixed_matched_K": ev_f,
                "gain_fixed_over_causal": float(ratio),
            }
            print(f"  m={mi} K={K_eff:2d} | ck={ck_causal[0]}..{ck_causal[-1]} | fixed={ev_f['actual_max_seg_err']:.3e} | causal={ev_c['actual_max_seg_err']:.3e} | gain={ratio:.2f}x", flush=True)
        models_out.append(mrec)

    summary = {}
    for K in budgets:
        fm = float(np.median(agg[K]["fixed"]))
        cm = float(np.median(agg[K]["causal"]))
        gm = float(np.median(agg[K]["ratios"]))
        wins = sum(1 for f, c in zip(agg[K]["fixed"], agg[K]["causal"]) if c < f)
        summary[f"K={K}"] = {
            "fixed_med_max_err": fm,
            "causal_med_max_err": cm,
            "median_per_model_gain": gm,
            "causal_wins_out_of_5": wins,
        }
        print(f"  SUMMARY K={K:2d} | med fixed={fm:.3e} vs causal={cm:.3e} | med gain={gm:.2f}x | causal wins={wins}/5", flush=True)
    return {
        "horizon": H, "d": d, "alpha": alpha, "uses_future_info": False,
        "policy": "online_min_merged_span_decimation",
        "summary": summary, "models": models_out,
    }


# ---------------------------------------------------------------------------
# Q2: Relation extraction + entity overlap alignment on 100 real SciFact pairs
# ---------------------------------------------------------------------------
_STOP = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as",
    "at", "from", "that", "this", "these", "those", "is", "are", "was", "were", "be",
}


def _ent_tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2 and t not in _STOP}


def _ent_match(a: str, b: str, thresh: float = 0.25) -> bool:
    ta, tb = _ent_tokens(a), _ent_tokens(b)
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    if inter == 0:
        return False
    return (inter / float(min(len(ta), len(tb)))) >= thresh


def run_q2_extraction_aligned_100() -> Dict[str, Any]:
    print("\n=== Q2: Relation Extraction + Entity Alignment on 100 Real SciFact Pairs ===", flush=True)
    doc_ids, doc_texts = [], []
    with open(DATA_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            doc_texts.append((row.get("title", "") + " " + row.get("text", "")).strip())
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    q_raw = {}
    with open(DATA_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_raw[str(row["_id"])] = row["text"].strip()
    qrels: Dict[str, Dict[int, int]] = {}
    with open(DATA_DIR / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd, None)
        for qid, did, rel in rd:
            if qid in q_raw and did in id_to_idx and int(rel) > 0:
                qrels.setdefault(qid, {})[id_to_idx[did]] = int(rel)

    pairs = []
    for qid in sorted(qrels.keys()):
        if len(pairs) >= 100:
            break
        rel_docs = list(qrels[qid].keys())
        if rel_docs:
            pairs.append((doc_texts[rel_docs[0]], q_raw[qid]))

    bare_sv = ext_sv = aligned_sv = 0
    exact_verdicts: Dict[str, int] = {}
    aligned_verdicts: Dict[str, int] = {}
    aligned_samples = []

    for abs_txt, claim in pairs:
        _, be = sv.verify(abs_txt[:512], claim)
        if be != "unparsed_or_invalid_statement":
            bare_sv += 1
        ev_c, cl_c, meta = re_ext.extract_pair(abs_txt, claim)
        if ev_c is not None and cl_c is not None:
            lbl, expl = sv.verify(ev_c, cl_c)
            if expl != "unparsed_or_invalid_statement":
                ext_sv += 1
                exact_verdicts[lbl] = exact_verdicts.get(lbl, 0) + 1
            # Now test lightweight entity-aligned canonicalization
            pe, pc = sv.parse_statement(ev_c), sv.parse_statement(cl_c)
            if pe is not None and pc is not None:
                if _ent_match(pe["s"], pc["s"]) and _ent_match(pe["o"], pc["o"]):
                    # Canonicalize matched entity slots to claim's strings before calling sv.verify
                    ev_al = f"{pc['s']} {pe['r']} {pc['o']}."
                    lbl_a, expl_a = sv.verify(ev_al, cl_c)
                    aligned_sv += 1
                    aligned_verdicts[lbl_a] = aligned_verdicts.get(lbl_a, 0) + 1
                    if len(aligned_samples) < 6:
                        aligned_samples.append({
                            "claim": claim,
                            "ev_extracted": ev_c,
                            "cl_extracted": cl_c,
                            "aligned_label": lbl_a,
                            "aligned_reason": expl_a,
                        })

    print(f"  n={len(pairs)} | bare_SV={bare_sv} ({bare_sv/len(pairs):.1%}) | ext+exact_SV={ext_sv} ({ext_sv/len(pairs):.1%}) | ext+entity_aligned={aligned_sv} ({aligned_sv/len(pairs):.1%})", flush=True)
    print(f"  exact verdicts: {exact_verdicts} | aligned verdicts: {aligned_verdicts}", flush=True)
    return {
        "n_pairs": len(pairs),
        "bare_sv_parsed": bare_sv,
        "ext_exact_sv_parsed": ext_sv,
        "ext_entity_aligned_count": aligned_sv,
        "exact_verdicts": exact_verdicts,
        "aligned_verdicts": aligned_verdicts,
        "aligned_samples": aligned_samples,
        "note": "BEIR SciFact provides relevance qrels (not SUPPORT/CONTRADICT polarity labels), so this measures parse coverage and alignment rate, not classification F1.",
    }


# ---------------------------------------------------------------------------
# Q3: Statistical hardening of unified_v2 vs fixed_0.85 (80 seeds/regime)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_unified_v2_ci() -> Dict[str, Any]:
    print("\n=== Q3: Paired Bootstrap CIs for unified_v2 vs fixed_0.85 (5 Regimes, 80 Seeds Each) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 300, 80
    regimes = ("stationary_noise", "gradual_rot", "abrupt_shift", "periodic_rot", "reversing_rot")
    sc_fix = {rg: [] for rg in regimes}
    sc_uni = {rg: [] for rg in regimes}

    for r_id, rg in enumerate(regimes):
        for seed in range(n_seeds):
            rng = np.random.default_rng(39300 + r_id * 1000 + seed)
            Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
            U_true = Q0[:, :r].copy()
            U_seq = []
            for t in range(T):
                if rg == "stationary_noise":
                    Ut = U_true
                elif rg == "gradual_rot":
                    Ut = _skew_rot(dv, 0, 4, 0.015 * t) @ U_true
                elif rg == "abrupt_shift":
                    Ut = U_true if t < T // 2 else (_skew_rot(dv, 0, 4, 1.2) @ _skew_rot(dv, 1, 5, 1.0) @ U_true)
                elif rg == "periodic_rot":
                    Ut = _skew_rot(dv, 0, 4, 0.7 * math.sin(2.0 * math.pi * t / 60.0)) @ U_true
                else:
                    ang = 0.018 * t if t < T // 2 else 0.018 * (T - t)
                    Ut = _skew_rot(dv, 0, 4, ang) @ U_true
                U_seq.append(Ut)

            C_f = np.zeros((dv, dv)); C_u = np.zeros((dv, dv))
            C_fast = np.zeros((dv, dv)); C_slow = np.zeros((dv, dv))
            ov_f, ov_u = [], []
            for t in range(T):
                P_true = U_seq[t] @ U_seq[t].T
                L = np.linalg.cholesky(2.0 * P_true + 0.35 * np.eye(dv))
                S = rng.normal(size=(24, dv)) @ L.T
                Ct = (S.T @ S) / 24.0
                C_f = 0.85 * C_f + 0.15 * Ct
                _, ef_v = np.linalg.eigh(C_f); P_est = ef_v[:, -r:] @ ef_v[:, -r:].T
                ov_f.append(float(np.trace(P_est @ P_true) / r))

                C_fast = 0.65 * C_fast + 0.35 * Ct
                C_slow = 0.92 * C_slow + 0.08 * Ct
                _, ef = np.linalg.eigh(C_fast); P_f = ef[:, -r:] @ ef[:, -r:].T
                _, es = np.linalg.eigh(C_slow); P_s = es[:, -r:] @ es[:, -r:].T
                gap_fs = float(np.linalg.norm(P_f - P_s, "fro"))
                g_t = float(np.clip(0.95 - 0.85 * max(0.0, gap_fs - 0.14), 0.68, 0.96))
                C_u = g_t * C_u + (1.0 - g_t) * Ct
                _, eu = np.linalg.eigh(C_u); P_u = eu[:, -r:] @ eu[:, -r:].T
                ov_u.append(float(np.trace(P_u @ P_true) / r))
            sc_fix[rg].append(float(np.mean(ov_f[40:])))
            sc_uni[rg].append(float(np.mean(ov_u[40:])))

    per_reg = {}
    all_f, all_u = [], []
    for rg in regimes:
        ci = _boot_ci_diff(sc_uni[rg], sc_fix[rg], seed=1)
        per_reg[rg] = {
            "fixed_0.85": float(np.mean(sc_fix[rg])),
            "unified_v2": float(np.mean(sc_uni[rg])),
            "uni_minus_fix": ci,
        }
        all_f.extend(sc_fix[rg]); all_u.extend(sc_uni[rg])
        print(f"  {rg:16s} | fix={per_reg[rg]['fixed_0.85']:.4f} uni={per_reg[rg]['unified_v2']:.4f} | diff={ci['mean_diff']:+.5f} [{ci['ci95_lo']:+.5f}, {ci['ci95_hi']:+.5f}]", flush=True)
    ov_ci = _boot_ci_diff(all_u, all_f, seed=2)
    print(f"  {'OVERALL':16s} | fix={np.mean(all_f):.4f} uni={np.mean(all_u):.4f} | diff={ov_ci['mean_diff']:+.5f} [{ov_ci['ci95_lo']:+.5f}, {ov_ci['ci95_hi']:+.5f}]", flush=True)
    return {"n_seeds_per_regime": n_seeds, "per_regime": per_reg, "overall_fixed_0.85": float(np.mean(all_f)), "overall_unified_v2": float(np.mean(all_u)), "overall_uni_minus_fix": ov_ci}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_causal_decim_65k()
    q2 = run_q2_extraction_aligned_100()
    q3 = run_q3_unified_v2_ci()
    payload = {
        "protocol": "research_round39_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_causal_decimation_65k": q1,
        "Q2_extraction_aligned_scifact_100": q2,
        "Q3_unified_v2_paired_cis": q3,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
