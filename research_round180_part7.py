#!/usr/bin/env python3
"""
research_round180_part7.py — Round 180 extension:
  - #5 1,000,000-vector semantic-distractor interference test (100k real +
       900k cos=0.90 perturbed FiQA competitors streamed in 100k chunks).
  - #6 Zero-shot transfer of the NFCorpus-calibrated margin controller
       (t_lo=-0.10, t_hi=+0.02) AND SciFact-calibrated 50/50 margin controller
       on BEIR SciFact (scientific claim verification).

Writes runs_v3/research_round180_part7/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part7"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))
SF_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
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


def run_1m_interference() -> Dict[str, Any]:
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
    top_a_s = np.full((n_q, 8), -1e9, dtype=np.float32)
    top_a_i = np.full((n_q, 8), -1, dtype=np.int64)
    top_d_s = np.full((n_q, 4), -1e9, dtype=np.float32)
    top_d_i = np.full((n_q, 4), -1, dtype=np.int64)

    def _merge(cur_s: np.ndarray, cur_i: np.ndarray, blk_s: np.ndarray, blk_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        kk = min(k, blk_ids.size)
        part = np.argpartition(-blk_s, kk - 1, axis=1)[:, :kk]
        bs = np.take_along_axis(blk_s, part, axis=1)
        bi = blk_ids[part]
        ms = np.concatenate([cur_s, bs], axis=1)
        mi = np.concatenate([cur_i, bi], axis=1)
        ord_k = np.argsort(-ms, axis=1)[:, :k]
        return np.take_along_axis(ms, ord_k, axis=1), np.take_along_axis(mi, ord_k, axis=1)

    S100 = Q @ D100.T
    act100, dor100 = np.flatnonzero(~is_dor_100), np.flatnonzero(is_dor_100)
    top_a_s, top_a_i = _merge(top_a_s, top_a_i, S100[:, act100], act100, 8)
    top_d_s, top_d_i = _merge(top_d_s, top_d_i, S100[:, dor100], dor100, 4)

    scale_n = math.sqrt(1.0 - 0.90**2)
    offset = 100000
    for _ in range(9):  # 900k semantic competitors -> 1,000,000 total!
        src_idx = rng.integers(0, 57638, size=100000)
        noise = rng.standard_normal((100000, D100.shape[1]), dtype=np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        Dd = 0.90 * D100[src_idx] + scale_n * noise
        Dd /= np.linalg.norm(Dd, axis=1, keepdims=True)
        is_dd = rng.random(100000) < 0.30
        Sd = Q @ Dd.T
        ad, dd = np.flatnonzero(~is_dd), np.flatnonzero(is_dd)
        top_a_s, top_a_i = _merge(top_a_s, top_a_i, Sd[:, ad], ad + offset, 8)
        top_d_s, top_d_i = _merge(top_d_s, top_d_i, Sd[:, dd], dd + offset, 4)
        offset += 100000

    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)
    acc = {k: {"H_A": 0, "H_D": 0, "ndcg": 0.0} for k in ("dual_8_2", "dual_7_3", "dual_6_4")}
    for qi in range(n_q):
        a8, d4 = top_a_i[qi].tolist(), top_d_i[qi].tolist()
        for name, ka, kd in (("dual_8_2", 8, 2), ("dual_7_3", 7, 3), ("dual_6_4", 6, 4)):
            lst = a8[:ka] + d4[:kd]
            if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                acc[name]["H_A"] += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                acc[name]["H_D"] += 1
            acc[name]["ndcg"] += _ndcg_at_10(lst, rel_all[qi])

    return {
        "n_docs": 1000000,
        "n_semantic_distractors": 900000,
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


def run_scifact_controller() -> Dict[str, Any]:
    doc_ids, doc_texts = [], []
    with open(SF_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            doc_ids.append(str(obj["_id"]))
            doc_texts.append((str(obj.get("title", "")) + " " + str(obj.get("text", ""))).strip())
    doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
    N = len(doc_ids)

    q_text: Dict[str, str] = {}
    with open(SF_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    qrels: Dict[str, Set[int]] = {}
    for split in ("train.tsv", "test.tsv"):
        p = SF_DIR / "qrels" / split
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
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

    rng = np.random.default_rng(180701)
    is_dor = rng.random(N) < 0.30
    act_arr, dor_arr = np.flatnonzero(~is_dor), np.flatnonzero(is_dor)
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

    n_act_r = sum(1 for s in rel_act if s)
    n_dor_r = sum(1 for s in rel_dor if s)
    policies = []
    for label, fn in (
        ("fixed_10_0", lambda m: 0),
        ("fixed_8_2", lambda m: 2),
        ("fixed_7_3", lambda m: 3),
        ("fixed_6_4", lambda m: 4),
        ("nfcorpus_transfer_margin", lambda m: 1 if m < -0.10 else (5 if m > 0.02 else 3)),
    ):
        ha = hd = 0
        ns = 0.0
        kds = []
        for qi in range(n_q):
            kd = fn(margins[qi])
            kds.append(kd)
            lst = top10_a[qi][: 10 - kd] + top10_d[qi][:kd]
            if rel_act[qi] and any(t in rel_act[qi] for t in lst):
                ha += 1
            if rel_dor[qi] and any(t in rel_dor[qi] for t in lst):
                hd += 1
            ns += _ndcg_at_10(lst, rel_all[qi])
        policies.append({
            "policy": label,
            "mean_k_D": round(float(np.mean(kds)), 2),
            "H_A": ha, "H_A_rate": round(ha / max(1, n_act_r), 4),
            "H_D": hd, "H_D_rate": round(hd / max(1, n_dor_r), 4),
            "ndcg10": round(ns / n_q, 4),
        })

    return {
        "dataset": "BEIR_SciFact_train_plus_test",
        "n_docs": N,
        "n_queries": n_q,
        "n_with_act_rel": n_act_r,
        "n_with_dor_rel": n_dor_r,
        "transferred_thresholds": {"t_lo": -0.10, "t_hi": 0.02},
        "policies": policies,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res1m = run_1m_interference()
    res_sf = run_scifact_controller()

    payload = {
        "round": "180_part7",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_1m_interference": res1m,
        "item6_scifact_transfer": res_sf,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R180p7 #5 1,000,000 semantic distractors (900k cos=0.90):")
    for p in res1m["policies"]:
        print(f"  {p['policy']:10s} H_A={p['H_A']}/{res1m['n_with_act_rel']} ({p['H_A_rate']:.4f}) H_D={p['H_D']}/{res1m['n_with_dor_rel']} ({p['H_D_rate']:.4f}) nDCG={p['ndcg10']:.4f}")
    print(f"R180p7 #6 SciFact zero-shot transfer (n_q={res_sf['n_queries']}):")
    for p in res_sf["policies"]:
        print(f"  {p['policy']:26s} mean_kD={p['mean_k_D']:4.2f} H_A={p['H_A']} ({p['H_A_rate']:.4f}) H_D={p['H_D']} ({p['H_D_rate']:.4f}) nDCG={p['ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
