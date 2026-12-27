#!/usr/bin/env python3
"""
research_round117.py — Round 117 addressing review commit 6d785b9:
  - Q1 (Critical): Concurrent multi-process recovery (2 & 8 OS workers) backed
        by transactional SQLite PublicationJournal (version=1, reservations=1,
        journal_records=1) + equal-array distinct-key conflict check (A vs B).
  - Q2 (Critical): Reserve-first pipeline enforcing actual returned ledger
        alpha_j before evaluating the committed vector delta (accept at 0.05 vs
        reject at 0.025 for t=2.5, df=4; distinct update IDs on one doc).
  - Q3 (High): Characterize the single remaining tighter-bound deferral from
        Round 116 (fresh_rotation_116300, beta=0.19) across max_evals in
        {100, 300, 1000, 3000} and record spectral diagnostics.
  - Q4 (High): Adaptive INT4 shortlist with upward-rounded Cauchy-Schwarz
        per-document error bound ||d_i - d_hat_i||_2 across all eligible
        held-out paragraphs (~560 docs) at 30% / 60% / 90% prefixes.
  - Q5 (High): Age-conditioned temporal predictor (50-step bins, 8 neutral
        prior obs) on original 40 streams (116599) and 100 fresh streams (117500).

Writes runs_v3/research_round117/results.json and MANIFEST.sha256.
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

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _t_crit_alpha,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round117"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Concurrent multi-process recovery backed by PublicationJournal
# ---------------------------------------------------------------------------
def _journal_worker(
    led_db: str,
    pub_db: str,
    ckpt_path: str,
    mem_path: str,
    session_id: str,
    update_id: str,
    fid: int,
    vid: int,
    payload_hash: str,
    prop_vec: List[float],
    crash_after_ckpt: bool = False,
) -> None:
    ledger = RiskBudgetLedger(led_db, session_id=session_id)
    idx_num, alpha_j = ledger.reserve(update_id, split_k=1, payload_hash=payload_hash)
    idem_key = f"{session_id}:{update_id}"

    mem_p = Path(mem_path)
    if mem_p.exists():
        vpm = VersionedProvisionalMemoryV2.load_state(json.loads(mem_p.read_text()))
    else:
        vpm = VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64))

    pv = np.asarray(prop_vec, dtype=np.float64)
    if vid > vpm.max_resolved_vid.get(fid, -1):
        vpm.stage(fid, vid, pv)
        vpm.resolve_versioned(fid, vid, accepted=True, prop=pv, commit_write=True)
        tmp = mem_p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(vpm.save_state()))
        os.replace(tmp, mem_p)

    store = ImmutableIndexStoreV2.load_checkpoint(ckpt_path)
    ver, was_dup = store.publish_batch_idempotent(
        np.array([fid], dtype=np.int64),
        vpm.mem[fid].astype(np.float32)[None, :],
        idempotency_key=idem_key,
        payload_hash=payload_hash,
    )
    if not was_dup:
        store.save_checkpoint(ckpt_path)
    if crash_after_ckpt:
        os._exit(73)

    journal = PublicationJournal(pub_db, session_id=session_id)
    journal.record_once(
        idempotency_key=idem_key,
        doc_id=update_id,
        fid=fid,
        vid=vid,
        version=ver,
        payload_hash=payload_hash,
        record={
            "idempotency_key": idem_key,
            "update_id": update_id,
            "fid": fid,
            "vid": vid,
            "ver": ver,
            "idx": idx_num,
            "alpha": alpha_j,
        },
    )


def run_q1_concurrent_journal_recovery() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    z = np.zeros((8, 4), dtype=np.float32)

    for n_workers in (2, 8):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led_db = root / "led.db"
            pub_db = root / "pub.db"
            ckpt = root / "idx.npz"
            mem = root / "mem.json"
            ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(8, dtype=bool)).save_checkpoint(ckpt)

            def _spawn(crash: bool) -> subprocess.Popen:
                args = (
                    str(led_db), str(pub_db), str(ckpt), str(mem),
                    "s117", "doc_0:v1", 0, 1, "same_hash", [1.0, 0.0, 0.0, 0.0], crash,
                )
                env = dict(os.environ)
                env["PYTHONPATH"] = str(REPO_ROOT)
                code = f"import research_round117 as r; r._journal_worker(*{args!r})"
                return subprocess.Popen([sys.executable, "-B", "-c", code], env=env)

            # First worker crashes right after save_checkpoint before journal write
            p0 = _spawn(crash=True)
            assert p0.wait(timeout=30) == 73
            # Launch n_workers simultaneously to recover concurrently
            procs = [_spawn(crash=False) for _ in range(n_workers)]
            rcs = [p.wait(timeout=30) for p in procs]
            assert all(rc == 0 for rc in rcs), f"worker failures: {rcs}"

            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            led = RiskBudgetLedger(led_db, session_id="s117")
            jnl = PublicationJournal(pub_db, session_id="s117")
            recs = jnl.list_records()
            out[f"workers_{n_workers}"] = {
                "exit_codes": rcs,
                "version": int(st._version),
                "reservations": int(len(led.reservations)),
                "journal_records": int(len(recs)),
                "committed_keys": sorted(st._committed_keys),
                "exact_once": bool(st._version == 1 and len(led.reservations) == 1 and len(recs) == 1),
            }
            print(
                f"  Q1 workers={n_workers} | ver={st._version} res={len(led.reservations)} "
                f"jnl={len(recs)} exact_once={out[f'workers_{n_workers}']['exact_once']}",
                flush=True,
            )

    # Equal-array distinct-key conflict test (6d785b9 reproducer)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "branches.npz"
        ImmutableIndexStoreV2(mig, z, z.copy(), np.zeros(8, dtype=bool)).save_checkpoint(p)
        a = ImmutableIndexStoreV2.load_checkpoint(p)
        b = ImmutableIndexStoreV2.load_checkpoint(p)
        a.publish_batch_idempotent(np.array([0]), np.ones((1, 4), dtype=np.float32), "A", "hA")
        b.publish_batch_idempotent(np.array([0]), np.ones((1, 4), dtype=np.float32), "B", "hB")
        a.save_checkpoint(p)
        b_rejected = False
        try:
            b.save_checkpoint(p)
        except ValueError:
            b_rejected = True
        out["distinct_key_equal_array_conflict_rejected"] = b_rejected
        out["durable_keys_after_conflict"] = sorted(ImmutableIndexStoreV2.load_checkpoint(p)._committed_keys)
        print(f"  Q1 distinct_key_conflict_rejected={b_rejected} keys={out['durable_keys_after_conflict']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Reserve-before-evaluate enforcing returned ledger alpha_j
# ---------------------------------------------------------------------------
def run_q2_reserve_before_evaluate() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led = RiskBudgetLedger(root / "led.db", session_id="s117_q2")
        jnl = PublicationJournal(root / "pub.db", session_id="s117_q2")

        # Exact 6d785b9 t=2.5, df=4 stress case: accepts at 0.05, REJECTS at actual first alpha=0.025
        err = np.arange(-2.0, 3.0)
        values = 0.15 + err + 2.5 * err.std(ddof=1) / math.sqrt(5.0)
        dec_05, _, _, b_05 = verify_probe_only_interval_bound(
            np.ones(1), np.zeros(1), np.array([0.3]), np.ones((5, 1)), values[:, None], np.arange(5), alpha=0.05
        )
        j1, alpha_1 = led.reserve("docA:rev1", split_k=1, payload_hash="h_rev1")
        dec_a1, _, _, b_a1 = verify_probe_only_interval_bound(
            np.ones(1), np.zeros(1), np.array([0.3]), np.ones((5, 1)), values[:, None], np.arange(5), alpha=alpha_1
        )
        # Second distinct revision of the SAME document with strong evidence -> accepts
        j2, alpha_2 = led.reserve("docA:rev2", split_k=1, payload_hash="h_rev2")
        rng = np.random.default_rng(117200)
        X_good = np.ones((7, 1), dtype=np.float64)
        Y_good = 0.50 * X_good + 0.02 * rng.normal(size=(7, 1))
        dec_a2, _, _, b_a2 = verify_probe_only_interval_bound(
            np.ones(1), np.zeros(1), np.array([0.3]), X_good, Y_good, np.arange(7), alpha=alpha_2
        )
        if dec_a2 == "accept":
            jnl.record_once("s117_q2:docA:rev2", "docA:rev2", 0, 2, 1, "h_rev2", {"update_id": "docA:rev2", "ver": 1})
        res = {
            "t25_df4_at_default_005": {"decision": dec_05, "bound": float(b_05)},
            "t25_df4_at_ledger_first_alpha": {"alloc_j": int(j1), "alpha": float(alpha_1), "decision": dec_a1, "bound": float(b_a1)},
            "docA_rev2_at_ledger_alpha": {"alloc_j": int(j2), "alpha": float(alpha_2), "decision": dec_a2, "bound": float(b_a2)},
            "journal_records": int(len(jnl.list_records())),
            "zero_pubs_on_reject": bool(len(jnl.list_records()) == 1),
        }
        print(
            f"  Q2 alpha=0.05:{dec_05} | ledger alpha={alpha_1:.4f}:{dec_a1} | "
            f"rev2 alpha={alpha_2:.5f}:{dec_a2} | jnl_recs={len(jnl.list_records())}",
            flush=True,
        )
        return res


# ---------------------------------------------------------------------------
# Q3: Characterize the single remaining deferral from Round 116
# ---------------------------------------------------------------------------
def run_q3_characterize_deferral() -> Dict[str, Any]:
    X_rot = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    ids = np.arange(7).repeat(sizes)
    X_rows = X_rot[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    delta = np.array([0.3], dtype=np.float64)
    rng = np.random.default_rng(116301)
    # Skip beta=0.15 block to reproduce exact beta=0.19 draw sequence from R116
    _ = rng.normal(size=(500, 7))
    samples_19 = 0.19 * X_rot[:, 0] + 0.04 * rng.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes)

    def_idx = None
    for idx in range(500):
        dec, _, _, _ = verify_probe_only_interval_bound(
            x, m, delta, X_rows, samples_19[idx][ids, None], ids, max_evals=300, tight_bound=True
        )
        if dec == "defer":
            def_idx = idx
            break
    if def_idx is None:
        return {"found_deferral": False}

    y_def = samples_19[def_idx][ids, None]
    svs = np.linalg.svd(X_rot, compute_uv=False)
    caps = {}
    for cap in (100, 300, 1000, 3000):
        dec, wr, ev, bnd = verify_probe_only_interval_bound(
            x, m, delta, X_rows, y_def, ids, max_evals=cap, tight_bound=True
        )
        caps[f"cap_{cap}"] = {"decision": dec, "worst_rho": float(wr), "evals": int(ev), "bound": float(bnd)}
        print(f"  Q3 defer idx={def_idx} cap={cap:4d} -> {dec:6s} (evals={ev}, rho={wr:.6f}, bnd={bnd:.3e})", flush=True)
    return {
        "found_deferral": True,
        "sample_index": int(def_idx),
        "rank": 2,
        "smallest_sv": float(svs[-1]),
        "largest_sv": float(svs[0]),
        "caps": caps,
    }


# ---------------------------------------------------------------------------
# Q4: Adaptive INT4 shortlist with exact Cauchy-Schwarz error bound (~560 docs)
# ---------------------------------------------------------------------------
def _pack_int4(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M32 = np.asarray(M, dtype=np.float32)
    scale = (np.max(np.abs(M32), axis=1, keepdims=True) / 7.0).astype(np.float16)
    safe_scale = np.where(scale == 0, np.float16(1.0), scale)
    codes = (np.rint(M32 / safe_scale).clip(-7, 7) + 7).astype(np.uint8)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale


def _unpack_int4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n_rows, half_d = packed.shape
    decoded = np.empty((n_rows, half_d * 2), dtype=np.uint8)
    decoded[:, ::2] = packed & 0x0F
    decoded[:, 1::2] = packed >> 4
    return (decoded.astype(np.float32) - 7.0) * scale.astype(np.float32)


def run_q4_adaptive_int4_shortlist() -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    rows: List[Tuple[str, str]] = []
    seen = set()
    for p in sorted((REPO_ROOT / "docs").glob("research-round*.md")):
        for block in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            s = " ".join(block.strip().split())
            if 90 <= len(s) <= 500 and s not in seen:
                seen.add(s)
                rows.append((p.name, s))
    reports = sorted({r for r, _ in rows})
    fit_reps = set(reports[: len(reports) // 2])
    ev_texts = [s for r, s in rows if r not in fit_reps]  # ALL eligible held-out paragraphs!
    q_texts = ev_texts[:160]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    docs_fp32 = np.asarray(
        model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    packed4, scale4 = _pack_int4(docs_fp32)
    docs_int4 = _norm_rows(_unpack_int4(packed4, scale4)).astype(np.float32)
    # Upward-rounded per-document Cauchy-Schwarz dot-product error bound ||d_i - d_hat_i||_2
    raw_err = np.linalg.norm(docs_fp32 - docs_int4, axis=1).astype(np.float32)
    err_bound = np.nextafter(raw_err, np.float32(np.inf))

    out: Dict[str, Any] = {
        "n_candidates": len(ev_texts),
        "n_queries_per_prefix": len(q_texts),
        "int4_vec_scale_bytes": int(packed4.nbytes + scale4.nbytes),
        "err_bound_bytes": int(err_bound.nbytes),
        "fp32_backing_bytes": int(docs_fp32.nbytes),
        "err_bound_mean": float(np.mean(err_bound)),
        "err_bound_p95": float(np.percentile(err_bound, 95)),
        "prefixes": {},
    }

    for frac in (0.3, 0.6, 0.9):
        q_trunc = [t[: max(20, int(frac * len(t)))] for t in q_texts]
        Q = np.asarray(
            model.encode(q_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        s_fp32 = Q @ docs_fp32.T
        s_int4 = Q @ docs_int4.T
        fp32_top1 = np.argmax(s_fp32, axis=1)
        int4_order = np.argsort(-s_int4, axis=1)

        fixed: Dict[str, Any] = {}
        for K in (1, 2, 4, 8):
            hits = 0
            agree = 0
            for i in range(len(q_texts)):
                cands = int4_order[i, :K]
                win = int(cands[int(np.argmax(docs_fp32[cands] @ Q[i]))])
                hits += int(win == i)
                agree += int(win == fp32_top1[i])
            fixed[f"top{K}"] = {"gold_top1": hits, "fp32_agreement": agree}

        # Exact adaptive shortlist using upper bound U_j = s_int4[j] + err_bound[j]
        t0 = time.perf_counter()
        ad_hits = 0
        ad_agree = 0
        ad_counts: List[int] = []
        for i in range(len(q_texts)):
            upper = s_int4[i] + err_bound
            order = np.argsort(-upper)
            best_score = -1e9
            best_idx = -1
            checked = 0
            for j in order:
                if upper[j] < best_score:
                    break
                sc = float(np.dot(docs_fp32[j], Q[i]))
                checked += 1
                if sc > best_score:
                    best_score = sc
                    best_idx = int(j)
            ad_counts.append(checked)
            ad_hits += int(best_idx == i)
            ad_agree += int(best_idx == fp32_top1[i])
        ad_ms = (time.perf_counter() - t0) * 1000.0

        pf = {
            "fixed": fixed,
            "adaptive_exact": {
                "gold_top1": ad_hits,
                "fp32_agreement": ad_agree,
                "reranked_mean": float(np.mean(ad_counts)),
                "reranked_p95": float(np.percentile(ad_counts, 95)),
                "reranked_max": int(np.max(ad_counts)),
                "batch_ms": float(ad_ms),
            },
        }
        out["prefixes"][f"{int(round(frac * 100))}pct"] = pf
        print(
            f"  Q4 pfx={frac:.1f} N={len(ev_texts)} | fix4={fixed['top4']['fp32_agreement']}/160 "
            f"| adaptive={ad_agree}/160 gold={ad_hits}/160 (rerank mean={np.mean(ad_counts):.2f} p95={np.percentile(ad_counts,95):.1f} max={np.max(ad_counts)})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q5: Age-conditioned temporal predictor (6d785b9)
# ---------------------------------------------------------------------------
def _run_age_temporal(seed: int, streams: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    names = ("hot_150", "hot_750", "rare_150", "rare_750")
    out_all: List[List[List[List[float]]]] = []
    for _ in range(streams):
        phases = rng.integers(0, 1000, 4)
        periods = (150, 750, 150, 750)
        pending: Dict[int, List[Tuple[int, int, float, float, Any]]] = {}
        last: Dict[int, Tuple[int, float]] = {}
        state: Dict[Any, Tuple[float, int]] = {}
        losses: List[List[List[float]]] = [[] for _ in range(4)]
        for t in range(1200):
            for f, issued, y, old, key in pending.pop(t, []):
                if key is not None:
                    r, n = state.get(key, (0.0, 8))
                    state[key] = (r + (2.0 * old - 1.0) * (2.0 * y - 1.0), n + 1)
                if f not in last or last[f][0] < issued:
                    last[f] = (issued, y)
            f = int(rng.choice(4, p=[0.4, 0.4, 0.1, 0.1]))
            y = float(((t + phases[f]) // periods[f]) % 2 == 0)
            obs = y if rng.random() > 0.10 else (1.0 - y)
            old = 0.5
            key = None
            decay = pred = 0.5
            if f in last:
                ts, old = last[f]
                age = t - ts
                key = (f, age // 50)
                r, n = state.get(key, (0.0, 8))
                pred += (old - 0.5) * r / n
                decay += (old - 0.5) * math.exp(-age / 250.0)
            if t >= 100:
                losses[f].append([(decay - y) ** 2, (pred - y) ** 2])
            if rng.random() < 0.25:
                pending.setdefault(t + int(rng.choice([20, 80, 180])), []).append((f, t, obs, old, key))
        out_all.append(losses)

    res: Dict[str, Any] = {}
    for f, nm in enumerate(names):
        vals = np.array([np.mean(row[f], axis=0) for row in out_all], dtype=np.float64)
        pooled = np.mean(np.vstack([row[f] for row in out_all]), axis=0)
        se95 = 1.96 * float(vals[:, 1].std(ddof=1)) / math.sqrt(streams)
        res[nm] = {
            "pooled_decay": float(pooled[0]),
            "pooled_age": float(pooled[1]),
            "age_stream_mean": float(vals[:, 1].mean()),
            "age_stream_95_hw": float(se95),
            "neutral": 0.25,
        }
        print(
            f"  Q5 seed={seed} {nm:8s} | pooled decay={pooled[0]:.5f} age={pooled[1]:.5f} "
            f"| stream age={vals[:,1].mean():.5f} ± {se95:.5f}",
            flush=True,
        )
    return res


def run_q5_age_conditioned_temporal() -> Dict[str, Any]:
    return {
        "orig_40_streams_116599": _run_age_temporal(116599, 40),
        "fresh_100_streams_117500": _run_age_temporal(117500, 100),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round117_review_6d785b9",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_concurrent_journal_recovery": run_q1_concurrent_journal_recovery(),
        "Q2_reserve_before_evaluate": run_q2_reserve_before_evaluate(),
        "Q3_characterize_deferral": run_q3_characterize_deferral(),
        "Q4_adaptive_int4_shortlist": run_q4_adaptive_int4_shortlist(),
        "Q5_age_conditioned_temporal": run_q5_age_conditioned_temporal(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
