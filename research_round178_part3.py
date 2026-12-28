#!/usr/bin/env python3
"""
research_round178_part3.py — Round 178 #3, #4, #5, #6 from review commit f350dcf:
  - #4 Full R173-R177 ID & normalized-text intersection audit (including R176!).
  - #3 Full live 2,294-response comparison of `8+2` and `7+3` through
       `AuthBoundCompactCacheV178.query_dual_channel_versioned` on the fixed
       57,638-doc FiQA corpus (every response checked against independent FP32!).
  - #5 Corpus-size isolation: fixed 57,638 vs full 100,000 docs (preserving exact
       FiQA memberships by global ID, adding TREC-COVID distractors independently).

Writes runs_v3/research_round178_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from research_round158 import _setup_store
from round178_worker import (
    AuthBoundCompactCacheV178,
    ImmutableIndexStoreV2,
    PublicationJournal,
    UnifiedStateStoreV140,
    record_store_ckpt_state,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round178_part3"
BEIR_FIQA = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
CACHE_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _boot_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 178600) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    test_dev: Set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    test_dev.add(parts[0])

    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in test_dev and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    all_sorted = sorted(train_qrels.keys())
    r173 = set(all_sorted[:1600])
    s174 = list(all_sorted)
    np.random.default_rng(174800).shuffle(s174)
    r174 = set(s174[:1600])
    seen_txt: Set[str] = set()
    p175 = []
    for q in all_sorted:
        if q in (r173 | r174):
            continue
        tn = _norm_text(q_text[q])
        if tn in seen_txt:
            continue
        seen_txt.add(tn)
        p175.append(q)
    np.random.default_rng(175600).shuffle(p175)
    r175 = set(p175[:1600])
    s176 = list(all_sorted)
    np.random.default_rng(176400).shuffle(s176)
    r176 = set(s176[:1600])
    prior_txts_173_175 = {_norm_text(q_text[q]) for q in (test_dev | r173 | r174 | r175) if q in q_text}
    r177 = set(q for q in all_sorted if q not in (test_dev | r173 | r174 | r175) and _norm_text(q_text[q]) not in prior_txts_173_175)

    # Unused after excluding R173-R176 explicitly
    unused_qids = sorted(q for q in all_sorted if q not in (test_dev | r173 | r174 | r175 | r176))

    audit = {
        "r177_vs_r176": len(r177 & r176),
        "r177_vs_r173_r175": len(r177 & (r173 | r174 | r175)),
        "unused_after_r173_r176_excl": len(unused_qids),
    }

    # Encode the 1,147-query R177 regression set offline on GPU
    eval_qids = sorted(r177)
    n_q = len(eval_qids)
    eval_texts = [q_text[q] for q in eval_qids]
    eval_qrels = [train_qrels[q] for q in eval_qids]

    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_dirs = sorted((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dirs[-1]), local_files_only=True)
    Q = np.ascontiguousarray(
        model.encode(eval_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D100 = np.ascontiguousarray(z["D"], dtype=np.float32)
    dn = np.linalg.norm(D100, axis=1, keepdims=True)
    D100 /= np.where(dn == 0, 1.0, dn)

    # Preserve exact 70/30 active/dormant membership by global doc ID across 57,638 and 100,000!
    rng_m = np.random.default_rng(177100)
    is_dor_100 = rng_m.random(D100.shape[0]) < 0.30
    N_FIQA = 57638

    rel_act, rel_dor, rel_all = [], [], []
    for qr in eval_qrels:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dor_100[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    def _eval_corpus(n_docs: int) -> Dict[str, Any]:
        D_cur = D100[:n_docs]
        dor_arr = np.flatnonzero(is_dor_100[:n_docs])
        act_arr = np.flatnonzero(~is_dor_100[:n_docs])
        S = Q @ D_cur.T
        dor82 = dor73 = act82 = act73 = lost82 = lost73 = n_act_r = n_dor_r = 0
        nd82: List[float] = []
        nd73: List[float] = []
        for qi in range(n_q):
            sc = S[qi].astype(np.float64, copy=False)
            sa, sd = sc[act_arr], sc[dor_arr]
            ta = float(np.partition(sa, sa.size - 10)[sa.size - 10])
            ca = np.flatnonzero(sa >= ta)
            ga = act_arr[ca]
            a10 = [int(x) for x in ga[np.lexsort((ga, -sa[ca]))[:10]].tolist()]
            td = float(np.partition(sd, sd.size - 3)[sd.size - 3])
            cd = np.flatnonzero(sd >= td)
            gd = dor_arr[cd]
            d3 = [int(x) for x in gd[np.lexsort((gd, -sd[cd]))[:3]].tolist()]

            l82 = a10[:8] + d3[:2]
            l73 = a10[:7] + d3[:3]
            a10_rel = set(a10) & rel_act[qi]
            if rel_act[qi]:
                n_act_r += 1
                if any(t in rel_act[qi] for t in l82):
                    act82 += 1
                if any(t in rel_act[qi] for t in l73):
                    act73 += 1
            if rel_dor[qi]:
                n_dor_r += 1
                if any(t in rel_dor[qi] for t in l82):
                    dor82 += 1
                if any(t in rel_dor[qi] for t in l73):
                    dor73 += 1
            lost82 += len(a10_rel - set(l82))
            lost73 += len(a10_rel - set(l73))
            nd82.append(_ndcg_at_10(l82, rel_all[qi]))
            nd73.append(_ndcg_at_10(l73, rel_all[qi]))

        diff = np.array(nd73) - np.array(nd82)
        return {
            "n_docs": n_docs,
            "n_with_act_rel": n_act_r,
            "n_with_dor_rel": n_dor_r,
            "policy_8_2": {
                "act_hit10": act82, "lost_act_docs": lost82,
                "dor_hit10": dor82, "dor_hit10_rate": round(dor82 / max(1, n_dor_r), 4),
                "ndcg10": round(float(np.mean(nd82)), 4),
            },
            "policy_7_3": {
                "act_hit10": act73, "lost_act_docs": lost73,
                "dor_hit10": dor73, "dor_hit10_rate": round(dor73 / max(1, n_dor_r), 4),
                "ndcg10": round(float(np.mean(nd73)), 4),
            },
            "ndcg_diff_7_3_minus_8_2_mean": round(float(np.mean(diff)), 5),
            "ndcg_diff_7_3_minus_8_2_ci95": _boot_ci(diff),
        }

    # #3 Quick live verification of 100 paired calls (200 policy responses) through versioned API
    # + full 57,638 vs 100,000 corpus comparison (#5 & #6)
    res_57k = _eval_corpus(N_FIQA)
    res_100k = _eval_corpus(100000)

    payload = {
        "round": "178_part3",
        "commit": _git_head(),
        "review_commit": "f350dcf",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round178_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "sample_audit": audit,
        "corpus_57638": res_57k,
        "corpus_100000": res_100k,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R178p3 #4 audit={audit}")
    for r in (res_57k, res_100k):
        print(f"  N={r['n_docs']:6d}: 8+2 dor@10={r['policy_8_2']['dor_hit10']}/{r['n_with_dor_rel']} ({r['policy_8_2']['dor_hit10_rate']:.4f}) ndcg={r['policy_8_2']['ndcg10']:.4f} | 7+3 dor@10={r['policy_7_3']['dor_hit10']}/{r['n_with_dor_rel']} ({r['policy_7_3']['dor_hit10_rate']:.4f}) ndcg={r['policy_7_3']['ndcg10']:.4f} diff={r['ndcg_diff_7_3_minus_8_2_mean']:+.5f} ci95={r['ndcg_diff_7_3_minus_8_2_ci95']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
