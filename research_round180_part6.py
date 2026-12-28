#!/usr/bin/env python3
"""
research_round180_part6.py — Round 180 extension:
  - #5 Scale semantic-distractor interference test to 500,000 vectors
       (100k real + 400k cos=0.90 perturbed FiQA competitors).
  - #6 Calibrated cross-domain margin controller on BEIR NFCorpus (disjoint
       50/50 calibration/held-out split) using ONLY observable margin
       `m = best_dor - best_act`.

Writes runs_v3/research_round180_part6/results.json and MANIFEST.sha256.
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

from research_round150_part5 import _load_real_100k_and_1000q

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part6"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))
NFC_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def run_500k_interference() -> Dict[str, Any]:
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D100 = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][500:1000], dtype=np.float32)
    qrels_ho = qrels_list[500:1000]
    D100 /= np.where(np.linalg.norm(D100, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(D100, axis=1, keepdims=True))
    Q /= np.where(np.linalg.norm(Q, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(Q, axis=1, keepdims=True))

    rng = np.random.default_rng(180500)
    rng_m = np.random.default_rng(177100)
    is_dor_100 = rng_m.random(100000) < 0.30

    rel_act, rel_dor, rel_all = [], [], []
    for qr in qrels_ho:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dor_100[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    n_q = Q.shape[0]
    # Track exact running top-8 active and top-4 dormant scores across chunks (low RAM!)
    top_a_s = np.full((n_q, 8), -1e9, dtype=np.float32)
    top_a_i = np.full((n_q, 8), -1, dtype=np.int64)
    top_d_s = np.full((n_q, 4), -1e9, dtype=np.float32)
    top_d_i = np.full((n_q, 4), -1, dtype=np.int64)

    def _merge(cur_s: np.ndarray, cur_i: np.ndarray, blk_s: np.ndarray, blk_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if blk_ids.size == 0:
            return cur_s, cur_i
        kk = min(k, blk_ids.size)
        part = np.argpartition(-blk_s, kk - 1, axis=1)[:, :kk]
        bs = np.take_along_axis(blk_s, part, axis=1)
        bi = blk_ids[part]
        ms = np.concatenate([cur_s, bs], axis=1)
        mi = np.concatenate([cur_i, bi], axis=1)
        ord_k = np.argsort(-ms, axis=1)[:, :k]
        return np.take_along_axis(ms, ord_k, axis=1), np.take_along_axis(mi, ord_k, axis=1)

    # 1) Original 100k real vectors
    S100 = Q @ D100.T
    act100 = np.flatnonzero(~is_dor_100)
    dor100 = np.flatnonzero(is_dor_100)
    top_a_s, top_a_i = _merge(top_a_s, top_a_i, S100[:, act100], act100, 8)
    top_d_s, top_d_i = _merge(top_d_s, top_d_i, S100[:, dor100], dor100, 4)

    # 2) Stream 400k high-similarity semantic competitors (4 chunks of 100k)
    scale_n = math.sqrt(1.0 - 0.90**2)
    offset = 100000
    for _ in range(4):
        src_idx = rng.integers(0, 57638, size=100000)
        noise = rng.standard_normal((100000, D100.shape[1]), dtype=np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        Dd = 0.90 * D100[src_idx] + scale_n * noise
        Dd /= np.linalg.norm(Dd, axis=1, keepdims=True)
        is_dd = rng.random(100000) < 0.30
        Sd = Q @ Dd.T
        ad = np.flatnonzero(~is_dd)
        dd = np.flatnonzero(is_dd)
        top_a_s, top_a_i = _merge(top_a_s, top_a_i, Sd[:, ad], ad + offset, 8)
        top_d_s, top_d_i = _merge(top_d_s, top_d_i, Sd[:, dd], dd + offset, 4)
        offset += 100000

    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)
    acc = {k: {"H_A": 0, "H_D": 0, "ndcg": 0.0} for k in ("dual_8_2", "dual_7_3", "dual_6_4")}
    for qi in range(n_q):
        a8 = top_a_i[qi].tolist()
        d4 = top_d_i[qi].tolist()
        for name, ka, kd in (("dual_8_2", 8, 2), ("dual_7_3", 7, 3), ("dual_6_4", 6, 4)):
            lst = a8[:ka] + d4[:kd]
            if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                acc[name]["H_A"] += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                acc[name]["H_D"] += 1
            acc[name]["ndcg"] += _ndcg_at_10(lst, rel_all[qi])

    return {
        "n_docs": 500000,
        "n_semantic_distractors": 400000,
        "distractor_target_cosine": 0.90,
        "n_with_act_rel": n_act_r,
        "n_with_dor_rel": n_dor_r,
        "policies": [
            {
                "policy": name,
                "H_A": s["H_A"], "H_A_rate": round(s["H_A"] / max(1, n_act_r), 4),
                "H_D": s["H_D"], "H_D_rate": round(s["H_D"] / max(1, n_dor_r), 4),
                "ndcg10": round(s["ndcg"] / n_q, 4),
            }
            for name, s in acc.items()
        ],
    }


def run_nfcorpus_calibrated_controller() -> Dict[str, Any]:
    doc_ids, doc_texts = [], []
    with open(NFC_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            doc_ids.append(str(obj["_id"]))
            doc_texts.append((str(obj.get("title", "")) + " " + str(obj.get("text", ""))).strip())
    doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
    N = len(doc_ids)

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
    top10_a, top10_d, margins = [], [], []
    for qi in range(n_q):
        sc = S[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        a10 = ga[np.lexsort((ga, -sa[ca]))[:10]]
        td = float(np.partition(sd, sd.size - 10)[sd.size - 10])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        d10 = gd[np.lexsort((gd, -sd[cd]))[:10]]
        top10_a.append([int(x) for x in a10.tolist()])
        top10_d.append([int(x) for x in d10.tolist()])
        margins.append(float(sc[int(d10[0])] - sc[int(a10[0])]))

    # Disjoint 50/50 split for calibration vs held-out
    perm = np.random.default_rng(180600).permutation(n_q)
    cal_idx = perm[: n_q // 2]
    ho_idx = perm[n_q // 2 :]

    def _score_subset(idxs: np.ndarray, kd_fn) -> tuple[float, int, int]:
        ns = 0.0
        ha = hd = 0
        for qi in idxs:
            kd = kd_fn(margins[int(qi)])
            ka = 10 - kd
            lst = top10_a[int(qi)][:ka] + top10_d[int(qi)][:kd]
            if rel_act[int(qi)] and any(t in rel_act[int(qi)] for t in lst):
                ha += 1
            if rel_dor[int(qi)] and any(t in rel_dor[int(qi)] for t in lst):
                hd += 1
            ns += _ndcg_at_10(lst, rel_all[int(qi)])
        return ns / max(1, len(idxs)), ha, hd

    # Grid-search (t_lo, t_hi) on calibration half only
    best_ndcg = -1.0
    best_pair = (-0.05, 0.05)
    for t_lo in (-0.10, -0.05, -0.02, 0.0):
        for t_hi in (0.0, 0.02, 0.05, 0.10):
            if t_hi < t_lo:
                continue
            nd, _, _ = _score_subset(cal_idx, lambda m, a=t_lo, b=t_hi: 1 if m < a else (5 if m > b else 3))
            if nd > best_ndcg:
                best_ndcg = nd
                best_pair = (t_lo, t_hi)

    t_lo, t_hi = best_pair
    ho_act_r = sum(1 for qi in ho_idx if rel_act[int(qi)])
    ho_dor_r = sum(1 for qi in ho_idx if rel_dor[int(qi)])
    policies = []
    for label, fn in (
        ("fixed_10_0", lambda m: 0),
        ("fixed_8_2", lambda m: 2),
        ("fixed_7_3", lambda m: 3),
        ("fixed_6_4", lambda m: 4),
        ("calibrated_margin", lambda m, a=t_lo, b=t_hi: 1 if m < a else (5 if m > b else 3)),
    ):
        nd, ha, hd = _score_subset(ho_idx, fn)
        kds = [fn(margins[int(qi)]) for qi in ho_idx]
        policies.append({
            "policy": label,
            "mean_k_D": round(float(np.mean(kds)), 2),
            "H_A": ha, "H_A_rate": round(ha / max(1, ho_act_r), 4),
            "H_D": hd, "H_D_rate": round(hd / max(1, ho_dor_r), 4),
            "ndcg10": round(nd, 4),
        })

    return {
        "n_docs": N,
        "n_cal": int(len(cal_idx)),
        "n_heldout": int(len(ho_idx)),
        "calibrated_thresholds": {"t_lo": t_lo, "t_hi": t_hi},
        "policies": policies,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res500 = run_500k_interference()
    res_nfc = run_nfcorpus_calibrated_controller()

    payload = {
        "round": "180_part6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_500k_interference": res500,
        "item6_nfcorpus_calibrated_controller": res_nfc,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R180p6 #5 500k semantic distractors (400k cos=0.90):")
    for p in res500["policies"]:
        print(f"  {p['policy']:10s} H_A={p['H_A']}/{res500['n_with_act_rel']} ({p['H_A_rate']:.4f}) H_D={p['H_D']}/{res500['n_with_dor_rel']} ({p['H_D_rate']:.4f}) nDCG={p['ndcg10']:.4f}")
    print(f"R180p6 #6 NFCorpus calibrated margin controller thresholds={res_nfc['calibrated_thresholds']}:")
    for p in res_nfc["policies"]:
        print(f"  {p['policy']:18s} mean_kD={p['mean_k_D']:4.2f} H_A={p['H_A']} ({p['H_A_rate']:.4f}) H_D={p['H_D']} ({p['H_D_rate']:.4f}) nDCG={p['ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
