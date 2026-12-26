#!/usr/bin/env python3
"""
research_round40.py — Real human-labelled AI2 SciFact (SUPPORT/CONTRADICT) benchmark
with neural relation extraction (Qwen/Qwen2.5-1.5B-Instruct -> scientific_verifier.py)
and direct comparison against bare SV, rule-based relation_extractor.py, pretrained
cross-encoder/nli-MiniLM2-L6-H768, and hybrid (Qwen+SV -> NLI fallback).

All external data and Hugging Face model caches live under ~/.cache/exetasis_data.
Writes structured JSON to runs_v3/research_round40/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DATA_ROOT = Path.home() / ".cache" / "exetasis_data"
HF_CACHE = DATA_ROOT / "hf_cache"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE / "hub"))

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness as v2
import relation_extractor as re_ext
import scientific_verifier as sv

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round40"
SCIFACT_TAR_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_DIR = DATA_ROOT / "scifact_full" / "data"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ensure_scifact_full() -> Path:
    if (SCIFACT_DIR / "claims_dev.jsonl").is_file() and (SCIFACT_DIR / "corpus.jsonl").is_file():
        return SCIFACT_DIR
    (DATA_ROOT / "scifact_full").mkdir(parents=True, exist_ok=True)
    tar_path = DATA_ROOT / "scifact_full" / "data.tar.gz"
    print(f"Downloading original AI2 SciFact to {tar_path}...", flush=True)
    urllib.request.urlretrieve(SCIFACT_TAR_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(DATA_ROOT / "scifact_full")
    return SCIFACT_DIR


def _load_dev_polarity_pairs(sdir: Path) -> List[Dict[str, Any]]:
    corpus: Dict[str, List[str]] = {}
    with open(sdir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[str(row["doc_id"])] = row["abstract"]

    pairs: List[Dict[str, Any]] = []
    seen = set()
    with open(sdir / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cid = row["id"]
            claim = row["claim"].strip()
            ev_map = row.get("evidence", {})
            for doc_id, ev_list in ev_map.items():
                key = (cid, str(doc_id))
                if key in seen or str(doc_id) not in corpus:
                    continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1:
                    continue
                label = "supported" if "SUPPORT" in labels else "contradicted"
                sent_idxs = sorted({i for e in ev_list for i in e.get("sentences", []) if 0 <= i < len(corpus[str(doc_id)])})
                if not sent_idxs:
                    continue
                ev_text = " ".join(corpus[str(doc_id)][i].strip() for i in sent_idxs)
                seen.add(key)
                pairs.append({
                    "claim_id": cid,
                    "doc_id": str(doc_id),
                    "gold": label,
                    "claim": claim,
                    "evidence": ev_text,
                })
    return pairs


def _build_qwen_prompt(evidence: str, claim: str) -> str:
    return (
        "Convert the scientific EVIDENCE and CLAIM into TWO short canonical English sentences "
        "using the EXACT SAME subject noun phrase and object noun phrase when they refer to the same concept.\n"
        "You MUST use ONLY ONE of these exact relation phrases:\n"
        "improves | degrades | increases | decreases | inhibits | does not inhibit | correlates with | causes | precedes\n"
        "Output ONLY JSON with keys \"evidence\" and \"claim\", no explanation.\n\n"
        f"EVIDENCE: {evidence}\n"
        f"CLAIM: {claim}\n"
        "JSON:"
    )


def _parse_qwen_json(text: str) -> Tuple[Optional[str], Optional[str]]:
    # Extract first {...} block
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(0))
        ev = obj.get("evidence")
        cl = obj.get("claim")
        if isinstance(ev, str) and isinstance(cl, str) and ev.strip() and cl.strip():
            return ev.strip(), cl.strip()
    except Exception:
        pass
    return None, None


def _score_binary(preds: List[str], golds: List[str]) -> Dict[str, Any]:
    tp = fp = fn = tn = abst = 0
    for p, g in zip(preds, golds):
        if p not in ("supported", "contradicted"):
            abst += 1
            continue
        if g == "supported" and p == "supported":
            tp += 1
        elif g == "supported" and p == "contradicted":
            fn += 1
        elif g == "contradicted" and p == "supported":
            fp += 1
        else:
            tn += 1
    decided = tp + fp + fn + tn
    n = len(golds)
    acc_all = (tp + tn) / max(n, 1)
    acc_dec = (tp + tn) / max(decided, 1)
    prec_s = tp / max(tp + fp, 1)
    rec_s = tp / max(tp + fn, 1)
    f1_s = 2 * prec_s * rec_s / max(prec_s + rec_s, 1e-12)
    prec_c = tn / max(tn + fn, 1)
    rec_c = tn / max(tn + fp, 1)
    f1_c = 2 * prec_c * rec_c / max(prec_c + rec_c, 1e-12)
    return {
        "n": n,
        "decided": decided,
        "coverage": float(decided / max(n, 1)),
        "abstained": abst,
        "accuracy_over_all": float(acc_all),
        "accuracy_when_decided": float(acc_dec),
        "macro_f1_when_decided": float(0.5 * (f1_s + f1_c)),
        "support_f1_decided": float(f1_s),
        "contradict_f1_decided": float(f1_c),
        "confusion": {"tp_sup": tp, "fn_sup_pred_con": fn, "fp_con_pred_sup": fp, "tn_con": tn},
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    sdir = _ensure_scifact_full()
    pairs = _load_dev_polarity_pairs(sdir)
    n_sup = sum(1 for p in pairs if p["gold"] == "supported")
    n_con = sum(1 for p in pairs if p["gold"] == "contradicted")
    print(f"Loaded AI2 SciFact dev polarity pairs: n={len(pairs)} (SUPPORT={n_sup}, CONTRADICT={n_con})", flush=True)

    golds = [p["gold"] for p in pairs]

    # 1. Bare SV
    preds_bare = [sv.verify(p["evidence"], p["claim"])[0] for p in pairs]

    # 2. Rule-based relation_extractor.py -> SV
    preds_rule = []
    for p in pairs:
        ec, cc, _ = re_ext.extract_pair(p["evidence"], p["claim"])
        if ec and cc:
            preds_rule.append(sv.verify(ec, cc)[0])
        else:
            preds_rule.append("insufficient")

    # 3. Pretrained Cross-Encoder NLI baseline
    nli_name = "cross-encoder/nli-MiniLM2-L6-H768"
    print(f"Scoring pretrained NLI baseline: {nli_name}...", flush=True)
    nli = CrossEncoder(nli_name, device="cuda")
    id2lab = {0: "contradicted", 1: "supported", 2: "neutral"}
    nli_logits = nli.predict([(p["evidence"], p["claim"]) for p in pairs], batch_size=32, show_progress_bar=False)
    preds_nli = [id2lab[int(np.argmax(lg))] for lg in nli_logits]
    # Also force binary NLI (contradiction vs entailment) for fair polarity comparison
    preds_nli_bin = ["contradicted" if lg[0] > lg[1] else "supported" for lg in nli_logits]
    del nli; torch.cuda.empty_cache()

    # 4. Neural relation extractor: Qwen/Qwen2.5-1.5B-Instruct -> scientific_verifier.py
    qwen_name = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading neural extractor: {qwen_name} (cache: {HF_CACHE})...", flush=True)
    tok = AutoTokenizer.from_pretrained(qwen_name, cache_dir=str(HF_CACHE / "hub"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        qwen_name,
        cache_dir=str(HF_CACHE / "hub"),
        dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()

    preds_qwen_sv = []
    qwen_parsed = 0
    qwen_samples = []
    bs = 8
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        prompts = []
        for p in chunk:
            msgs = [{"role": "user", "content": _build_qwen_prompt(p["evidence"], p["claim"])}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen_only = gen[:, enc["input_ids"].shape[1]:]
        outs = tok.batch_decode(gen_only, skip_special_tokens=True)
        for p, out_txt in zip(chunk, outs):
            ec, cc = _parse_qwen_json(out_txt)
            if ec and cc:
                lbl, expl = sv.verify(ec, cc)
                if expl != "unparsed_or_invalid_statement":
                    qwen_parsed += 1
            else:
                lbl, expl = "insufficient", "qwen_json_parse_failed"
            preds_qwen_sv.append(lbl)
            if len(qwen_samples) < 8:
                qwen_samples.append({
                    "gold": p["gold"],
                    "claim": p["claim"],
                    "qwen_evidence": ec,
                    "qwen_claim": cc,
                    "sv_label": lbl,
                    "sv_reason": expl,
                })
        print(f"  Qwen extracted {min(i + bs, len(pairs))}/{len(pairs)} (sv_parsed={qwen_parsed})", flush=True)

    # 5. Hybrid: Qwen+SV when decided (supported/contradicted), else binary NLI fallback
    preds_hybrid = [
        p_q if p_q in ("supported", "contradicted") else p_n
        for p_q, p_n in zip(preds_qwen_sv, preds_nli_bin)
    ]

    metrics = {
        "bare_sv": _score_binary(preds_bare, golds),
        "rule_extractor_sv": _score_binary(preds_rule, golds),
        "qwen15b_sv": _score_binary(preds_qwen_sv, golds),
        "nli_3way": _score_binary(preds_nli, golds),
        "nli_binary": _score_binary(preds_nli_bin, golds),
        "hybrid_qwen_sv_then_nli": _score_binary(preds_hybrid, golds),
    }

    print("\n=== Round 40 Results (Real Human-Labelled AI2 SciFact Dev) ===", flush=True)
    for k, m in metrics.items():
        print(
            f"  {k:24s} | cov={m['coverage']:.3f} ({m['decided']:3d}/{m['n']}) "
            f"| acc_all={m['accuracy_over_all']:.3f} | acc_dec={m['accuracy_when_decided']:.3f} "
            f"| macroF1_dec={m['macro_f1_when_decided']:.3f}",
            flush=True,
        )

    payload = {
        "protocol": "research_round40_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "dataset": "AI2 SciFact release/latest claims_dev.jsonl",
        "data_root": str(DATA_ROOT),
        "extractor_model": qwen_name,
        "nli_model": nli_name,
        "n_pairs": len(pairs),
        "n_support": n_sup,
        "n_contradict": n_con,
        "qwen_sv_parsed_count": qwen_parsed,
        "qwen_sv_parse_rate": float(qwen_parsed / max(len(pairs), 1)),
        "metrics": metrics,
        "qwen_samples": qwen_samples,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
