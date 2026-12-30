#!/usr/bin/env python3
"""
research_round230_part3_cross_corpus.py — Round 230 Part 3 (#13B & #12)
referencing frozen `round230_worker.py` (`6dd6404fe796...`):
  - #13B Heterogeneous cross-corpus transfer across 6 DISTINCT BEIR domains
         (`fiqa`, `scifact`, `nfcorpus`, `arguana`, `trec-covid`, `scidocs`),
         2,000 docs/domain encoded with local MiniLM `all-MiniLM-L6-v2`:
           * 30 ordered heterogeneous pairs (A -> B, A != B)
           * Leave-one-source-domain-out (LODO) CV predicting M(A -> B) from
             within-domain nn_cos_mean(A) vs constant training-mean baseline.
  - #12 Actual physical serialized NPZ byte compression ratio at k=80 on
        2,000 x 384 real MiniLM docs (vectors + int32 assignments + 8B provenance).

Writes runs_v3/research_round230_part3_cross_corpus/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round230_part3_cross_corpus"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
REAL_NPZ = BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz"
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
DOMAINS = ("fiqa", "scifact", "nfcorpus", "arguana", "trec-covid", "scidocs")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_domain_texts(name: str, cap: int = 2000) -> List[str]:
    rng = np.random.default_rng(23013 + hash(name) % 1000)
    texts: List[str] = []
    seen = 0
    with (BEIR_DIR / name / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            seen += 1
            if len(texts) < cap:
                texts.append(txt)
            else:
                j = int(rng.integers(0, seen))
                if j < cap:
                    texts[j] = txt
    return texts


def _item12_physical_npz() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    X = np.ascontiguousarray(npz["D"][:2000], dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n, d = X.shape
    k = 80
    rng = np.random.default_rng(23012)
    cents = X[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(15):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                cents[c] = m / nm if nm > 1e-12 else cents[c]
    labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
    prov = np.arange(n, dtype=np.int64)

    buf_raw = io.BytesIO()
    np.savez(buf_raw, X=X)
    raw_npz_bytes = buf_raw.tell()

    buf_comp = io.BytesIO()
    np.savez_compressed(buf_comp, C=cents.astype(np.float32), A=labels, P=prov)
    comp_npz_bytes = buf_comp.tell()

    buf_raw_c = io.BytesIO()
    np.savez_compressed(buf_raw_c, X=X)
    raw_comp_bytes = buf_raw_c.tell()

    return {
        "n_docs": n,
        "k": k,
        "raw_uncompressed_bytes": raw_npz_bytes,
        "raw_compressed_bytes": raw_comp_bytes,
        "consolidated_compressed_bytes": comp_npz_bytes,
        "physical_ratio_vs_raw_uncompressed": round(raw_npz_bytes / float(comp_npz_bytes), 2),
        "physical_ratio_vs_raw_compressed": round(raw_comp_bytes / float(comp_npz_bytes), 2),
        "ok": True,
    }


def _item13b_cross_corpus() -> Dict[str, Any]:
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    embs: Dict[str, np.ndarray] = {}
    nn_within: Dict[str, float] = {}
    for dom in DOMAINS:
        txts = _load_domain_texts(dom, cap=2000)
        E = model.encode(txts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        embs[dom] = E
        S_in = E @ E.T
        np.fill_diagonal(S_in, -2.0)
        nn_within[dom] = float(np.mean(np.max(S_in, axis=1)))

    pairs: List[Dict[str, Any]] = []
    for a in DOMAINS:
        for b in DOMAINS:
            if a == b:
                continue
            M_ab = float(np.mean(np.max(embs[a] @ embs[b].T, axis=1)))
            pairs.append({"src": a, "dst": b, "nn_src": nn_within[a], "nn_dst": nn_within[b], "M_ab": M_ab})

    # Leave-one-source-domain-out (LODO) CV using BOTH nn_src and nn_dst
    errs_base, errs_pred, ys, yhats, ybars = [], [], [], [], []
    for hold in DOMAINS:
        tr = [p for p in pairs if p["src"] != hold]
        te = [p for p in pairs if p["src"] == hold]
        y_tr = np.array([p["M_ab"] for p in tr], dtype=np.float64)
        y_te = np.array([p["M_ab"] for p in te], dtype=np.float64)
        y_bar = float(np.mean(y_tr))
        X_tr = np.array([[1.0, p["nn_src"], p["nn_dst"]] for p in tr], dtype=np.float64)
        X_te = np.array([[1.0, p["nn_src"], p["nn_dst"]] for p in te], dtype=np.float64)
        w = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
        yh = X_te @ w
        errs_base.extend(np.abs(y_te - y_bar).tolist())
        errs_pred.extend(np.abs(y_te - yh).tolist())
        ys.extend(y_te.tolist()); yhats.extend(yh.tolist()); ybars.extend([y_bar] * len(y_te))

    ys_a, yh_a, yb_a = np.array(ys), np.array(yhats), np.array(ybars)
    mae_base = float(np.mean(errs_base))
    mae_pred = float(np.mean(errs_pred))
    ss_base = float(np.sum((ys_a - yb_a) ** 2))
    r2_lodo = (1.0 - float(np.sum((ys_a - yh_a) ** 2)) / ss_base) if ss_base > 0 else 0.0
    return {
        "domains": list(DOMAINS),
        "n_ordered_pairs": len(pairs),
        "within_domain_nn_cos": {k: round(v, 5) for k, v in nn_within.items()},
        "lodo_mae_baseline": round(mae_base, 6),
        "lodo_mae_nn_src_dst": round(mae_pred, 6),
        "lodo_mae_reduction_pct": round((mae_base - mae_pred) / mae_base * 100.0, 2),
        "lodo_oos_r2": round(r2_lodo, 5),
        "beats_baseline": bool(mae_pred < mae_base),
        "ok": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12 = _item12_physical_npz()
    r13b = _item13b_cross_corpus()
    all_ok = r12["ok"] and r13b["ok"]
    payload: Dict[str, Any] = {
        "round": "230_part3_cross_corpus",
        "commit": _git_head(),
        "review_commit": "b23edc5",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round230_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_physical_npz": r12,
        "item13b_cross_corpus": r13b,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R230p3 ok={all_ok} elapsed={payload['elapsed_s']}s "
        f"#12_phys_raw={r12['physical_ratio_vs_raw_uncompressed']}x "
        f"#13B_lodo_r2={r13b['lodo_oos_r2']} mae_red={r13b['lodo_mae_reduction_pct']}%"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
