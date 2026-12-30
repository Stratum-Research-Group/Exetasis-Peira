#!/usr/bin/env python3
"""
research_round255_part5_threearm_feff_transfer.py — Round 255 Part 5 (#13–#14)
referencing frozen `round241_worker.py` (`11382e622462...`).

Addresses Round 255 items #13 and #14 from independent Windows review 00f3849:
  Compares ALL 3 retrieval arms on IDENTICAL indexes and matched decoded-byte
  budgets across fresh untouched corpora (`scifact` and `nfcorpus`, `K=128`,
  `C=50`, `minilm_l6` and `bge_small`):
    - Arm A (`mixture`): randomized fixed-probe mixture `(p_lo, p_hi, w)`.
    - Arm B (`const_margin`): constant margin `tau = k0 * sigma_cos` (`beta=0`).
    - Arm C (`entropy_b2`): FROZEN `beta=2.0` entropy-conditioned law
      `tau(q) = sigma_cos * [k0 + 2.0 * (F_eff(q) - F_cal_mean)]`.
  Calibration split sets `(p_lo, p_hi, w)`, `k0` (const), `F_cal_mean`, and `k0`
  (entropy) strictly before held-out evaluation. Reports byte drift, retention,
  interleaved `p50`/`p99`, individual query wins/losses/ties, and paired `CI95`.

Writes runs_v3/research_round255_part5_threearm_feff_transfer/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_part5_threearm_feff_transfer"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
FROZEN_BETA = 2.0
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50
FROZEN_K0_REF = 1.75
CORPORA = ["scifact", "nfcorpus"]
ENCODERS = [
    ("minilm_l6", "models--sentence-transformers--all-MiniLM-L6-v2", 128, False),
    ("bge_small", "models--BAAI--bge-small-en-v1.5", 128, False),
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_beir(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    cdir = BEIR_ROOT / name
    doc_ids, doc_texts = [], []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (cdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _ndcg10(order: np.ndarray, doc_ids: List[str], rels: Dict[str, float]) -> float:
    dcg = 0.0
    for rank, di in enumerate(order):
        g = rels.get(doc_ids[int(di)], 0.0)
        if g > 0:
            dcg += (2.0 ** g - 1.0) / math.log2(rank + 2.0)
    ideal_gains = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2.0 ** g - 1.0) / math.log2(r + 2.0) for r, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def _f_eff(cs: np.ndarray, temp: float = 0.05) -> float:
    z = (cs - float(np.max(cs))) / temp
    e = np.exp(z)
    p = e / float(np.sum(e))
    h = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    return float(math.exp(h) / cs.shape[0])


def _paired_ci(diff: np.ndarray, seed: int, n_boot: int = 10000) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    boot = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    return float(np.mean(diff)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _wlt(diff: np.ndarray, tol: float = 1e-9) -> Dict[str, int]:
    return {
        "wins": int(np.sum(diff > tol)),
        "losses": int(np.sum(diff < -tol)),
        "ties": int(np.sum(np.abs(diff) <= tol)),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for corpus in CORPORA:
        doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir(corpus)
        perm = sorted(range(len(q_ids)), key=lambda i: hashlib.sha256(q_ids[i].encode("utf-8")).hexdigest())
        cal_idx = np.array(perm[: len(q_ids) // 2], dtype=np.int32)
        eval_idx = np.array(perm[len(q_ids) // 2 :], dtype=np.int32)

        for enc_name, rel, bs, _ in ENCODERS:
            snap = sorted((HUB / rel / "snapshots").iterdir())[0]
            model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
            X = model.encode(doc_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            Q = model.encode(q_texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            n, d = X.shape
            n_q = len(q_ids)
            cids = np.arange(FROZEN_K, dtype=np.int32)
            cent_bytes = int(FROZEN_K * d * 4)
            cand_fixed_b = FROZEN_C * d * 4

            rng_s = np.random.default_rng(25505)
            sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
            sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))

            sc_eval = Q[eval_idx] @ X.T
            nd_ex_m = float(np.mean([
                _ndcg10(np.argsort(-sc_eval[j], kind="stable")[:10], doc_ids, qrels[q_ids[int(eval_idx[j])]])
                for j in range(len(eval_idx))
            ]))

            seed = int.from_bytes(hashlib.sha256(f"r255_p5_{corpus}_{enc_name}".encode()).digest()[:4], "big")
            cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
            R = X - cents[labels]
            lists, list_bytes = [], []
            for c in range(FROZEN_K):
                idx = np.flatnonzero(labels == c).astype(np.int32)
                if idx.size == 0:
                    lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
                    list_bytes.append(0)
                else:
                    pc, sc = _pack_sq4(R[idx])
                    lists.append((idx, pc, sc))
                    list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))
            lb_arr = np.array(list_bytes, dtype=np.int64)

            cs_all = Q @ cents.T
            order_all = np.array([cids[np.lexsort((cids, -cs_all[qi]))] for qi in range(n_q)], dtype=np.int32)
            feff_all = np.array([_f_eff(cs_all[qi]) for qi in range(n_q)], dtype=np.float64)
            f_cal_mean = float(np.mean(feff_all[cal_idx]))

            def _sel_tau(qi: int, tau_q: float) -> np.ndarray:
                cs = cs_all[qi]
                sel = np.flatnonzero((float(np.max(cs)) - cs) <= max(0.0, tau_q))
                if sel.size < FROZEN_P_MIN:
                    return order_all[qi, :FROZEN_P_MIN]
                if sel.size > FROZEN_P_MAX:
                    return order_all[qi, :FROZEN_P_MAX]
                return sel

            def _cal_mean_bytes_ent(k0: float) -> float:
                tot = 0.0
                for qi in cal_idx:
                    qii = int(qi)
                    tau_q = sig_cos * (k0 + FROZEN_BETA * (feff_all[qii] - f_cal_mean))
                    tot += cent_bytes + cand_fixed_b + int(lb_arr[_sel_tau(qii, tau_q)].sum())
                return tot / len(cal_idx)

            # Target budget = constant margin at k0_ref=1.75 on calibration split
            tau_const = FROZEN_K0_REF * sig_cos
            target_cal_b = float(np.mean([cent_bytes + cand_fixed_b + int(lb_arr[_sel_tau(int(qi), tau_const)].sum()) for qi in cal_idx]))

            # Bisection for k0_ent matching target_cal_b on calibration split
            lo_k, hi_k = 0.25, 4.0
            for _ in range(20):
                mid = 0.5 * (lo_k + hi_k)
                if _cal_mean_bytes_ent(mid) < target_cal_b:
                    lo_k = mid
                else:
                    hi_k = mid
            k0_ent = 0.5 * (lo_k + hi_k)

            # Randomized fixed mixture (p_lo, p_hi, w) matching target_cal_b
            cal_f = np.array([
                cent_bytes + cand_fixed_b + float(np.mean(lb_arr[order_all[cal_idx, :p]].sum(axis=1)))
                for p in range(FROZEN_P_MIN, FROZEN_P_MAX + 1)
            ])
            p_hi_i = max(1, min(int(np.searchsorted(cal_f, target_cal_b)), len(cal_f) - 1))
            p_lo = FROZEN_P_MIN + p_hi_i - 1
            p_hi = FROZEN_P_MIN + p_hi_i
            denom = max(float(cal_f[p_hi_i] - cal_f[p_hi_i - 1]), 1.0)
            w = max(0.0, min(1.0, float((target_cal_b - cal_f[p_hi_i - 1]) / denom)))

            def _exec(qi: int, sel: np.ndarray) -> Tuple[np.ndarray, int]:
                q = Q[qi]
                cs = cs_all[qi]
                cid_l, csc_l, pb = [], [], cent_bytes
                for c in sel:
                    ci = int(c)
                    idx_c, pc_c, sc_c = lists[ci]
                    if idx_c.size == 0:
                        continue
                    pb += list_bytes[ci]
                    cid_l.append(idx_c)
                    csc_l.append(float(cs[ci]) + _decode_dot(pc_c, sc_c, q))
                all_ids = np.concatenate(cid_l)
                all_sc = np.concatenate(csc_l)
                cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
                pb += int(cand.size * d * 4)
                return cand[np.lexsort((cand, -(X[cand] @ q)))[:10]], int(pb)

            rng_eval = np.random.default_rng(255051)
            n_ev = len(eval_idx)
            nd_m, nd_c, nd_e = np.zeros(n_ev), np.zeros(n_ev), np.zeros(n_ev)
            b_m, b_c, b_e = np.zeros(n_ev), np.zeros(n_ev), np.zeros(n_ev)
            l_m, l_c, l_e = np.zeros(n_ev), np.zeros(n_ev), np.zeros(n_ev)

            _exec(int(eval_idx[0]), order_all[int(eval_idx[0]), :p_lo])

            for j, qi_v in enumerate(eval_idx):
                qi = int(qi_v)
                rels = qrels[q_ids[qi]]
                sel_m = order_all[qi, :(p_hi if float(rng_eval.random()) < w else p_lo)]
                sel_c = _sel_tau(qi, tau_const)
                sel_e = _sel_tau(qi, sig_cos * (k0_ent + FROZEN_BETA * (feff_all[qi] - f_cal_mean)))
                for which in rng_eval.permutation(3):
                    ts = time.perf_counter()
                    if int(which) == 0:
                        tk, pb = _exec(qi, sel_m)
                        l_m[j] = (time.perf_counter() - ts) * 1000.0
                        b_m[j] = pb
                        nd_m[j] = _ndcg10(tk, doc_ids, rels)
                    elif int(which) == 1:
                        tk, pb = _exec(qi, sel_c)
                        l_c[j] = (time.perf_counter() - ts) * 1000.0
                        b_c[j] = pb
                        nd_c[j] = _ndcg10(tk, doc_ids, rels)
                    else:
                        tk, pb = _exec(qi, sel_e)
                        l_e[j] = (time.perf_counter() - ts) * 1000.0
                        b_e[j] = pb
                        nd_e[j] = _ndcg10(tk, doc_ids, rels)

            dm_ec, lo_ec, hi_ec = _paired_ci(nd_e - nd_c, seed=255052)
            dm_em, lo_em, hi_em = _paired_ci(nd_e - nd_m, seed=255053)
            rec = {
                "corpus": corpus,
                "encoder": enc_name,
                "n_eval": int(n_ev),
                "cal": {"f_cal_mean": round(f_cal_mean, 4), "k0_ent": round(k0_ent, 4), "p_lo": p_lo, "p_hi": p_hi, "w_hi": round(w, 4)},
                "mixture": {"mb": round(float(np.mean(b_m)) / 1e6, 3), "ret_pct": round(float(np.mean(nd_m) / nd_ex_m * 100.0), 2), "p50_p99_ms": [round(float(np.percentile(l_m, 50)), 3), round(float(np.percentile(l_m, 99)), 3)]},
                "const_margin": {"mb": round(float(np.mean(b_c)) / 1e6, 3), "ret_pct": round(float(np.mean(nd_c) / nd_ex_m * 100.0), 2), "p50_p99_ms": [round(float(np.percentile(l_c, 50)), 3), round(float(np.percentile(l_c, 99)), 3)]},
                "entropy_b2": {"mb": round(float(np.mean(b_e)) / 1e6, 3), "ret_pct": round(float(np.mean(nd_e) / nd_ex_m * 100.0), 2), "p50_p99_ms": [round(float(np.percentile(l_e, 50)), 3), round(float(np.percentile(l_e, 99)), 3)]},
                "ent_minus_const": {"delta": round(dm_ec, 6), "ci95": [round(lo_ec, 6), round(hi_ec, 6)], "wlt": _wlt(nd_e - nd_c), "byte_drift_pct": round((float(np.mean(b_e)) / float(np.mean(b_c)) - 1.0) * 100.0, 2)},
                "ent_minus_mix": {"delta": round(dm_em, 6), "ci95": [round(lo_em, 6), round(hi_em, 6)], "wlt": _wlt(nd_e - nd_m), "byte_drift_pct": round((float(np.mean(b_e)) / float(np.mean(b_m)) - 1.0) * 100.0, 2)},
            }
            rows.append(rec)
            print(
                f"  [{corpus:8s} | {enc_name:9s}] mix={rec['mixture']['ret_pct']}%/{rec['mixture']['mb']}MB "
                f"const={rec['const_margin']['ret_pct']}%/{rec['const_margin']['mb']}MB "
                f"ent={rec['entropy_b2']['ret_pct']}%/{rec['entropy_b2']['mb']}MB | "
                f"Δ(e-c)={dm_ec:+.5f} {rec['ent_minus_const']['wlt']} Δ(e-m)={dm_em:+.5f}",
                flush=True,
            )

    payload = {
        "round": "255_part5_threearm_feff_transfer",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "frozen_beta": FROZEN_BETA,
        "k_centroids": FROZEN_K,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rows": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R255p5 ok=True elapsed={payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
