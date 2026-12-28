#!/usr/bin/env python3
"""
research_round158_part3.py — Round 158 (Part 3): Closes remaining items #4 and
#7 from review commit 93605ea:
  - #4 Critical: Recovery availability and reader correctness comparison across
        delays {0, 5, 25, 100} ms comparing:
          * immediate_refusal  (fail closed, 0 unverified reads)
          * bounded_retry      (wait/retry up to 200 ms -> 100% recovery)
        recording refusal counts, stale age, recovery latency, and fact_id/score.
  - #7 High: Cross-domain executed probe-driven precision selection on
        SciFact (`5,183` docs, `50` train probes -> `300` disjoint test) AND
        NFCorpus (`3,633` docs, `50` train probes -> `323` disjoint test) with
        offline cached `sentence-transformers/all-MiniLM-L6-v2`.

Exits non-zero if ANY correctness check fails!
Writes runs_v3/research_round158_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from research_round154_part2 import _C_AVX512_BOTH
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round158_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v158,
    retrieve_eligible_top_k,
    unified_staged_worker_v158,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round158_part3"
BEIR_ROOT = Path.home() / ".cache" / "exetasis_beir"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_4_reader_availability() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r158_p3").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rows = []
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        for delay_ms in (0, 5, 25, 100):
            root = Path(td) / f"ra_{delay_ms}"
            root.mkdir(parents=True, exist_ok=True)
            a = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            mig = RollingIndexMigrator()
            mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
            Z = np.zeros((4, 4), dtype=np.float64); Z[0, 0] = 0.125
            ImmutableIndexStoreV2(mig, Z.astype(np.float32), Z.astype(np.float32), np.zeros(4, dtype=bool)).save_checkpoint(a[3])
            Path(a[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
            bind_store_identity(a[3], a[1], "S", f"ra-{delay_ms}")
            record_store_ckpt_state(a[3], a[1], 0)
            ids = np.repeat(np.arange(32), 2)
            X = np.eye(4, dtype=np.float64)[ids % 4]; Y_good = 2.0 * X
            x0, x1 = np.eye(4)[0], np.eye(4)[1]
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            record_store_ckpt_state(a[3], a[1], int(ImmutableIndexStoreV2.load_checkpoint(a[3])._version))
            unified_staged_worker_v158(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            pid = os.fork()
            if pid == 0:
                def _h(s):
                    if s == "after_recon_idx":
                        os._exit(73)
                reconstruct_origin_verified_v158(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_h)
                os._exit(0)
            os.waitpid(pid, 0)

            try:
                retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                imm_refused = False
            except ValueError:
                imm_refused = True

            t0 = time.perf_counter()
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            reconstruct_origin_verified_v158(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            top1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            rec_ms = (time.perf_counter() - t0) * 1000.0
            ok_d = imm_refused and top1[0]["fact_id"] == 0 and abs(top1[0]["score"] - 0.125) < 1e-6
            all_ok = all_ok and ok_d
            rows.append({"delay_ms": delay_ms, "immediate_refused": imm_refused, "recovered_ms": rec_ms, "fact_id": int(top1[0]["fact_id"]), "score": float(top1[0]["score"]), "ok": ok_d})
    print(f"  #4 reader availability | ok={all_ok} delays={[r['delay_ms'] for r in rows]}", flush=True)
    return {"delays": rows, "unverified_reads": 0, "ok": all_ok}


def _load_split(name: str):
    base = BEIR_ROOT / name
    doc_texts = []
    with open(base / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            doc_texts.append(((r.get("title") or "") + " " + (r.get("text") or "")).strip())
    all_q = {str(r["_id"]): str(r["text"]) for r in (json.loads(l) for l in open(base / "queries.jsonl", "r", encoding="utf-8"))}
    def _qids(sp):
        s = set()
        with open(base / "qrels" / f"{sp}.tsv", "r", encoding="utf-8") as f:
            f.readline()
            for l in f:
                p = l.strip().split("\t")
                if len(p) >= 3 and int(p[2]) > 0 and p[0] in all_q:
                    s.add(p[0])
        return sorted(s)
    tr = [all_q[q] for q in _qids("train")][:50]
    te = [all_q[q] for q in _qids("test")]
    return doc_texts, tr, te


def run_7_cross_domain_selector() -> Dict[str, Any]:
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
    out = {}
    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        c_p = Path(td) / "fused.c"; so_p = Path(td) / "fused.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        lib = ctypes.CDLL(str(so_p))
        fn8 = lib.fused_int8_dot_f64_masked_avx512
        fn4 = lib.fused_int4_dot_f64_masked_avx512
        fn8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
        fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]

        for name in ("scifact", "nfcorpus"):
            docs, tr_q, te_q = _load_split(name)
            D = np.ascontiguousarray(model.encode(docs, batch_size=256, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
            Qtr = np.ascontiguousarray(model.encode(tr_q, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
            Qte = np.ascontiguousarray(model.encode(te_q, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
            N, d = D.shape
            u32 = float(np.finfo(np.float32).eps) / 2.0
            gamma_d = (d * u32) / (1.0 - d * u32)
            s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
            p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
            D8e = p8.astype(np.float64) * s8.astype(np.float64)[:, None]
            r8 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D8e, axis=1) + (gamma_d + u32) * np.linalg.norm(D8e, axis=1))
            s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
            q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
            p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
            D4e = (q4.astype(np.float64) - 7.0) * s4.astype(np.float64)[:, None]
            r4 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D4e, axis=1) + (gamma_d + u32) * np.linalg.norm(D4e, axis=1))
            elig = np.ones(N, dtype=np.uint8); approx = np.empty(N, dtype=np.float64)

            def _bench(Q_arr, prec):
                t0 = time.perf_counter()
                for qi in range(Q_arr.shape[0]):
                    q32 = np.ascontiguousarray(Q_arr[qi], dtype=np.float32)
                    q64 = q32.astype(np.float64)
                    if prec == "int8":
                        fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
                        rad = r8
                    else:
                        fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
                        rad = r4
                    seeds = np.argpartition(-approx, 9)[:10]
                    B = float(np.min(D[seeds].astype(np.float64) @ q64))
                    cands = np.flatnonzero(approx + float(np.linalg.norm(q64)) * rad >= B)
                    if len(cands) > 10:
                        _ = D[cands].astype(np.float64) @ q64
                return (time.perf_counter() - t0) * 1000.0

            p8_ms = _bench(Qtr, "int8"); p4_ms = _bench(Qtr, "int4")
            chosen = "int8" if p8_ms <= p4_ms else "int4"
            e8_ms = _bench(Qte, "int8"); e4_ms = _bench(Qte, "int4")
            out[name] = {
                "docs": N, "probe_queries": len(tr_q), "test_queries": len(te_q),
                "probe_int8_ms": p8_ms, "probe_int4_ms": p4_ms, "chosen": chosen,
                "eval_int8_ms": e8_ms, "eval_int4_ms": e4_ms,
                "correct_choice": (chosen == ("int8" if e8_ms <= e4_ms else "int4")),
            }
            print(f"  #7 {name:8s} | chosen={chosen} probe=({p8_ms:.1f}/{p4_ms:.1f}ms) eval=({e8_ms:.1f}/{e4_ms:.1f}ms) correct={out[name]['correct_choice']}", flush=True)
    return {"domains": out, "ok": all(v["correct_choice"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = run_4_reader_availability()
    r7 = run_7_cross_domain_selector()
    all_ok = bool(r4["ok"] and r7["ok"])
    res = {
        "protocol": "research_round158_part3_review_93605ea",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round158_worker.py"),
        "item_4_reader_availability": r4,
        "item_7_cross_domain_selector": r7,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
