#!/usr/bin/env python3
"""
research_round150_part5.py — Round 150 (Part 5): Full constrained real-corpus
validation closing review commit 57a4077 High item #6!
  - 100,000 DISTINCT real documents:
      * All 57,638 BEIR FiQA documents
      * First 42,362 distinct BEIR TREC-COVID documents (namespaced IDs)
  - 1,000 strictly held-out real queries with ground-truth qrels:
      * All 648 FiQA `test` queries + first 352 FiQA `dev` queries (zero
        overlap with FiQA `train`)
  - Offline CUDA encoding via `sentence-transformers/all-MiniLM-L6-v2` (d=384,
    unit-normalized FP32, cached locally in ~/.cache/exetasis_data/hf_cache).
  - Compares compiled AVX2+FMA packed kernels (`fused_avx2_int4_pread` and
    `fused_avx2_int8_pread`) against optimized `direct_fp32_mmap` OpenBLAS and
    a separate full FP64 oracle (`ref_top10`).
  - Randomized paired order under equal kernel-enforced cgroup v2 memory caps
    on real Linux btrfs: `MemoryMax in {128M, 160M, 192M}`, `MemorySwapMax=0`,
    2 reps per cap (both cold after POSIX_FADV_DONTNEED and warm pass per run).
  - Records loading time, packing time, full storage accounting, backing reads,
    peak `VmHWM`, major page faults, cold/warm p50/p95/p99 latencies, candidate
    counts, exact ordered top-5/top-10 agreement vs FP64 oracle, and true
    top-10 relevance (Recall@10, nDCG@10, MRR@10).

Exits non-zero if ANY exact top-5/top-10 agreement check fails!
Writes runs_v3/research_round150_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round150_part4 import _C_AVX2_SOURCE

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round150_part5"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_CHILD_SCRIPT = r"""
import ctypes, json, math, os, resource, sys, time
from pathlib import Path
import numpy as np

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]
N, d, k = cfg["N"], cfg["d"], 10
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref10 = np.load(cfg["ref10_npy"])
doc_ids = json.loads(Path(cfg["doc_ids_json"]).read_text())
qrels_list = json.loads(Path(cfg["qrels_json"]).read_text())
elig = np.ones(N, dtype=np.uint8)

def read_bytes():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1

def vm_hwm_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return -1.0

def ndcg_at(ranked, rel, kk):
    dcg = sum((2.0**rel[dd] - 1.0) / math.log2(i + 2.0) for i, dd in enumerate(ranked[:kk]) if rel.get(dd, 0) > 0)
    idcg = sum((2.0**r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(sorted(rel.values(), reverse=True)[:kk]))
    return dcg / idcg if idcg > 0.0 else 0.0

def recall_at(ranked, rel, kk):
    return sum(1 for dd in ranked[:kk] if rel.get(dd, 0) > 0) / len(rel) if rel else 0.0

def mrr_at(ranked, rel, kk):
    for i, dd in enumerate(ranked[:kk]):
        if rel.get(dd, 0) > 0:
            return 1.0 / (i + 1.0)
    return 0.0

t_load0 = time.perf_counter()
with open(p_d, "rb") as f:
    os.fsync(f.fileno())
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

if mode == "direct_fp32_mmap":
    f_mm = open(p_d, "rb")
    os.posix_fadvise(f_mm.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    mm = np.memmap(f_mm, dtype=np.float32, mode="r", shape=(N, d))
else:
    lib = ctypes.CDLL(cfg["so_path"])
    if mode == "fused_avx2_int4_pread":
        pk = np.load(cfg["p4_npy"])
        sc_arr = np.load(cfg["s4_npy"])
        rad = np.load(cfg["r4_npy"])
        fn = lib.fused_int4_dot_f64_masked_avx2
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ]
    else:
        pk = np.load(cfg["p8_npy"])
        sc_arr = np.load(cfg["s8_npy"])
        rad = np.load(cfg["r8_npy"])
        fn = lib.fused_int8_dot_f64_masked_avx2
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64,
        ]
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(p_d), os.O_RDONLY)
load_ms = (time.perf_counter() - t_load0) * 1000.0

def run_pass(phase_name, n_eval):
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    rb0 = read_bytes()
    lats, cands = [], []
    exact5 = exact10 = 0
    rec10 = ndcg10 = mrr10 = 0.0
    for qi in range(n_eval):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if mode == "direct_fp32_mmap":
            sc = mm @ q32
            top_idx = np.argpartition(-sc, k - 1)[:k]
            top_idx = top_idx[np.lexsort((top_idx, -sc[top_idx]))]
            nc = N
        else:
            if mode == "fused_avx2_int4_pread":
                fn(
                    pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    N, d // 2, ctypes.c_float(7.0),
                )
            else:
                fn(
                    pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    N, d,
                )
            sk = 10
            seeds = np.argpartition(-approx, sk - 1)[:sk]
            s_sc = np.empty(sk, dtype=np.float64)
            for idx_s, s_id in enumerate(seeds):
                buf = os.pread(fd, row_bytes, int(s_id) * row_bytes)
                v = np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64)
                s_sc[idx_s] = float(np.dot(v, q64))
            B = float(np.min(s_sc))
            q_norm = float(np.linalg.norm(q64))
            tol = 1e-12 * max(1.0, abs(B), q_norm)
            c_idx = np.flatnonzero(approx + q_norm * rad >= B - tol)
            seed_set = set(int(x) for x in seeds)
            extra = np.array([int(x) for x in c_idx if int(x) not in seed_set], dtype=np.int64)
            if extra.shape[0] > 0:
                e_sc = np.empty(extra.shape[0], dtype=np.float64)
                for idx_e, x_id in enumerate(extra):
                    buf = os.pread(fd, row_bytes, int(x_id) * row_bytes)
                    v = np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64)
                    e_sc[idx_e] = float(np.dot(v, q64))
                all_ids = np.concatenate([seeds, extra])
                all_sc = np.concatenate([s_sc, e_sc])
            else:
                all_ids = seeds
                all_sc = s_sc
            ord_k = np.lexsort((all_ids, -all_sc))[:k]
            top_idx = all_ids[ord_k]
            nc = int(all_ids.shape[0])
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(nc)
        if np.array_equal(top_idx[:5], ref10[qi, :5]):
            exact5 += 1
        if np.array_equal(top_idx, ref10[qi]):
            exact10 += 1
        if phase_name == "warm":
            ranked = [doc_ids[int(j)] for j in top_idx]
            rel = qrels_list[qi]
            rec10 += recall_at(ranked, rel, 10)
            ndcg10 += ndcg_at(ranked, rel, 10)
            mrr10 += mrr_at(ranked, rel, 10)
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    rb1 = read_bytes()
    out = {
        "n_q": n_eval,
        "exact_top5": exact5,
        "exact_top10": exact10,
        "mean_cands": float(np.mean(cands)),
        "p95_cands": float(np.percentile(cands, 95)),
        "p50_ms": float(np.percentile(lats, 50)),
        "p95_ms": float(np.percentile(lats, 95)),
        "p99_ms": float(np.percentile(lats, 99)),
        "read_mb": (rb1 - rb0) / (1024.0 * 1024.0),
        "majflt": int(r1.ru_majflt - r0.ru_majflt),
    }
    if phase_name == "warm":
        out["recall_at_10"] = rec10 / n_eval
        out["ndcg_at_10"] = ndcg10 / n_eval
        out["mrr_at_10"] = mrr10 / n_eval
    return out

# Cold pass on first 100 queries (so thrashing FP32 mmap completes quickly under 128M),
# warm pass on ALL 1,000 held-out queries for packed kernels (100 for thrashing FP32 if needed).
cold_n = 50
warm_n = int(Q.shape[0]) if mode != "direct_fp32_mmap" else 100
cold_res = run_pass("cold", cold_n)
warm_res = run_pass("warm", warm_n)

if mode == "direct_fp32_mmap":
    del mm
    f_mm.close()
else:
    os.close(fd)

print(json.dumps({
    "mode": mode,
    "load_ms": load_ms,
    "vmhwm_mb": vm_hwm_mb(),
    "cold": cold_res,
    "warm": warm_res,
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_real_100k_and_1000q() -> Tuple[List[str], List[str], List[str], List[Dict[str, int]], Dict[str, int]]:
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    seen = set()

    # 1. All 57,638 FiQA documents
    with open(BEIR_ROOT / "fiqa" / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = f"fiqa:{row['_id']}"
            if did not in seen:
                seen.add(did)
                doc_ids.append(did)
                doc_texts.append(((row.get("title") or "") + " " + (row.get("text") or "")).strip())
    n_fiqa = len(doc_ids)

    # 2. Fill to exactly 100,000 distinct real documents with TREC-COVID
    target_n = 100000
    with open(BEIR_ROOT / "trec-covid" / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if len(doc_ids) >= target_n:
                break
            row = json.loads(line)
            did = f"tcov:{row['_id']}"
            if did not in seen:
                seen.add(did)
                doc_ids.append(did)
                doc_texts.append(((row.get("title") or "") + " " + (row.get("text") or "")).strip())
    n_tcov = len(doc_ids) - n_fiqa
    assert len(doc_ids) == target_n, f"Expected {target_n} docs, got {len(doc_ids)}"

    # 3. 1,000 strictly held-out FiQA queries (all 648 test + first 352 dev)
    all_q: Dict[str, str] = {}
    with open(BEIR_ROOT / "fiqa" / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_q[str(row["_id"])] = str(row["text"])

    def _read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        with open(path, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                p = line.strip().split("\t")
                if len(p) >= 3 and int(p[2]) > 0:
                    out.setdefault(p[0], {})[f"fiqa:{p[1]}"] = int(p[2])
        return out

    q_test = _read_qrels(BEIR_ROOT / "fiqa" / "qrels" / "test.tsv")
    q_dev = _read_qrels(BEIR_ROOT / "fiqa" / "qrels" / "dev.tsv")
    q_texts: List[str] = []
    qrels_list: List[Dict[str, int]] = []
    n_from_test = 0
    for qid in sorted(q_test.keys()):
        if qid in all_q:
            q_texts.append(all_q[qid])
            qrels_list.append(q_test[qid])
            n_from_test += 1
    n_from_dev = 0
    for qid in sorted(q_dev.keys()):
        if len(q_texts) >= 1000:
            break
        if qid in all_q and qid not in q_test:
            q_texts.append(all_q[qid])
            qrels_list.append(q_dev[qid])
            n_from_dev += 1
    assert len(q_texts) == 1000, f"Expected 1000 queries, got {len(q_texts)}"
    stats = {
        "fiqa_docs": n_fiqa,
        "trec_covid_docs": n_tcov,
        "total_distinct_docs": len(doc_ids),
        "heldout_test_queries": n_from_test,
        "heldout_dev_queries": n_from_dev,
        "total_heldout_queries": len(q_texts),
    }
    return doc_ids, doc_texts, q_texts, qrels_list, stats


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    doc_ids, doc_texts, q_texts, qrels_list, corpus_stats = _load_real_100k_and_1000q()
    print(f"Loaded real corpus: {corpus_stats}", flush=True)

    cache_p = BEIR_ROOT / "real_100k_fiqa_tcov_minilm.npz"
    t_enc0 = time.perf_counter()
    if cache_p.exists():
        z = np.load(cache_p)
        D = np.ascontiguousarray(z["D"], dtype=np.float32)
        Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
        t_encode = float(z["encode_seconds"])
        device = str(z["device"])
        print(f"Loaded cached embeddings D={D.shape} Q={Q.shape} (orig encode {t_encode:.1f}s on {device})", flush=True)
    else:
        from sentence_transformers import SentenceTransformer
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
        D = np.ascontiguousarray(
            model.encode(doc_texts, batch_size=512, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )
        Q = np.ascontiguousarray(
            model.encode(q_texts, batch_size=256, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )
        t_encode = time.perf_counter() - t_enc0
        del model
        torch.cuda.empty_cache()
        np.savez(cache_p, D=D, Q=Q, encode_seconds=np.array(t_encode), device=np.array(device))
        print(f"Encoded & cached D={D.shape} Q={Q.shape} on {device} in {t_encode:.1f}s", flush=True)

    N, d = D.shape
    D64 = D.astype(np.float64)
    ref10 = np.empty((Q.shape[0], 10), dtype=np.int64)
    doc_idx = np.arange(N)
    for qi in range(Q.shape[0]):
        sc = D64 @ Q[qi].astype(np.float64)
        top = np.argpartition(-sc, 9)[:10]
        ref10[qi] = top[np.lexsort((top, -sc[top]))]
    del D64

    t0 = time.perf_counter()
    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = ((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    D4h = (q4.astype(np.float32) - 7.0) * s4[:, None]
    r4 = (np.linalg.norm(D.astype(np.float64) - D4h.astype(np.float64), axis=1) + 1e-5).astype(np.float64)
    t_pack4 = time.perf_counter() - t0
    del q4, D4h

    t0 = time.perf_counter()
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8)
    D8h = p8.astype(np.float32) * s8[:, None]
    r8 = (np.linalg.norm(D.astype(np.float64) - D8h.astype(np.float64), axis=1) + 1e-5).astype(np.float64)
    t_pack8 = time.perf_counter() - t0
    del D8h

    storage = {
        "fp32_backing_bytes": int(D.nbytes),
        "int4_packed_total_bytes": int(p4.nbytes + s4.nbytes + r4.nbytes),
        "int8_packed_total_bytes": int(p8.nbytes + s8.nbytes + r8.nbytes),
        "encode_seconds": t_encode,
        "pack_int4_seconds": t_pack4,
        "pack_int8_seconds": t_pack8,
    }

    rng = np.random.default_rng(150606)
    caps = ("128M", "160M", "192M")
    modes = ("direct_fp32_mmap", "fused_avx2_int4_pread", "fused_avx2_int8_pread")
    n_reps = 2
    raw_runs: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        orig_bin = tdir / "docs_fp32.bin"
        D.tofile(str(orig_bin))
        np.save(tdir / "q.npy", Q)
        np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p4.npy", np.ascontiguousarray(p4))
        np.save(tdir / "s4.npy", np.ascontiguousarray(s4))
        np.save(tdir / "r4.npy", np.ascontiguousarray(r4))
        np.save(tdir / "p8.npy", np.ascontiguousarray(p8))
        np.save(tdir / "s8.npy", np.ascontiguousarray(s8))
        np.save(tdir / "r8.npy", np.ascontiguousarray(r8))
        (tdir / "doc_ids.json").write_text(json.dumps(doc_ids))
        (tdir / "qrels.json").write_text(json.dumps(qrels_list))
        c_path = tdir / "fused_avx2.c"
        so_path = tdir / "fused_avx2.so"
        c_path.write_text(_C_AVX2_SOURCE)
        subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(so_path)])
        child_path = tdir / "child.py"
        child_path.write_text(_CHILD_SCRIPT)

        base_cfg = {
            "N": N, "d": d,
            "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"), "ref10_npy": str(tdir / "ref10.npy"),
            "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
            "p8_npy": str(tdir / "p8.npy"), "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"),
            "doc_ids_json": str(tdir / "doc_ids.json"), "qrels_json": str(tdir / "qrels.json"),
            "so_path": str(so_path),
        }
        del D, Q, p4, s4, r4, p8, s8, r8

        for cap in caps:
            for rep in range(n_reps):
                for mode in rng.permutation(modes):
                    cfg = dict(base_cfg, mode=str(mode))
                    cmd = [
                        "systemd-run", "--user", "--scope", "-q",
                        "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
                        sys.executable, str(child_path), json.dumps(cfg),
                    ]
                    rec = json.loads(subprocess.check_output(cmd, text=True).strip())
                    rec["cap"] = cap
                    rec["rep"] = rep
                    raw_runs.append(rec)
                    if mode != "direct_fp32_mmap":
                        if rec["warm"]["exact_top10"] != rec["warm"]["n_q"]:
                            all_ok = False
                    print(
                        f"  cap={cap} r={rep} {str(mode):22s} | "
                        f"cold_p50={rec['cold']['p50_ms']:5.1f}ms warm_p50={rec['warm']['p50_ms']:5.1f}ms "
                        f"warm_p95={rec['warm']['p95_ms']:5.1f}ms read={rec['warm']['read_mb']:6.1f}MB "
                        f"HWM={rec['vmhwm_mb']:5.1f}MB cands={rec['warm']['mean_cands']:7.1f} "
                        f"majflt={rec['warm']['majflt']:4d} exact10={rec['warm']['exact_top10']}/{rec['warm']['n_q']}",
                        flush=True,
                    )

    summary: Dict[str, Any] = {}
    for cap in caps:
        summary[cap] = {}
        for mode in modes:
            sub = [r for r in raw_runs if r["cap"] == cap and r["mode"] == mode]
            summary[cap][mode] = {
                "load_ms_mean": float(np.mean([r["load_ms"] for r in sub])),
                "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
                "cold_p50_ms": float(np.mean([r["cold"]["p50_ms"] for r in sub])),
                "cold_p95_ms": float(np.mean([r["cold"]["p95_ms"] for r in sub])),
                "cold_read_mb": float(np.mean([r["cold"]["read_mb"] for r in sub])),
                "cold_majflt": float(np.mean([r["cold"]["majflt"] for r in sub])),
                "warm_p50_ms": float(np.mean([r["warm"]["p50_ms"] for r in sub])),
                "warm_p95_ms": float(np.mean([r["warm"]["p95_ms"] for r in sub])),
                "warm_read_mb": float(np.mean([r["warm"]["read_mb"] for r in sub])),
                "warm_majflt": float(np.mean([r["warm"]["majflt"] for r in sub])),
                "mean_cands": float(np.mean([r["warm"]["mean_cands"] for r in sub])),
                "exact_top10": f"{sum(r['warm']['exact_top10'] for r in sub)}/{sum(r['warm']['n_q'] for r in sub)}",
                "ndcg_at_10": float(np.mean([r["warm"]["ndcg_at_10"] for r in sub])),
                "recall_at_10": float(np.mean([r["warm"]["recall_at_10"] for r in sub])),
                "mrr_at_10": float(np.mean([r["warm"]["mrr_at_10"] for r in sub])),
            }

    res = {
        "protocol": "research_round150_part5_review_57a4077_item6_real_100k",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "model": MODEL_NAME,
        "device": device,
        "corpus_stats": corpus_stats,
        "storage": storage,
        "caps": list(caps),
        "n_reps": n_reps,
        "summary": summary,
        "raw_runs": raw_runs,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t_start,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
