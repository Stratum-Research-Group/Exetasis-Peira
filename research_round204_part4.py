#!/usr/bin/env python3
"""
research_round204_part4.py — Round 204 remaining items (#4, #8, #11, #13, #14)
against review commit ccfb892, reusing the FROZEN round204_worker.py.

Items covered:
  - #4  Strict request-ID and per-transition availability accounting + 4 negative controls.
  - #8  Integrated Linux SIGKILL hard-crash recovery at 5 publication boundaries
        using `cross_process_lock_deadline_v204` and `write_sidecar_v204`.
  - #11 Selective precision fallback behaviour across clear-gap, near-tie, and
        exact-tie regimes vs full FP64 ground truth.
  - #13 Prospective utility decision registration (`prereg_round204.json`,
        SHA-256 anchored BEFORE reading any dataset result JSON).
  - #14 Paired reduced-vs-full Quora corpus uncertainty analysis from committed
        Round 191/192 artifacts (explicitly documenting aggregate vs per-query availability).

Writes runs_v3/research_round204_part4/{prereg_round204.json,results.json,MANIFEST.sha256}.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round204_worker import (
    cross_process_lock_deadline_v204,
    rerank_selective_fp64_v203,
    write_sidecar_v204,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round204_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_accounting(
    scheduled: List[Dict[str, Any]],
    outcomes: List[Dict[str, Any]],
    min_transition_avail: float = 0.90,
) -> Dict[str, Any]:
    """Strict request-ID and per-transition availability reconciliation."""
    sched_ids = [r["req_id"] for r in scheduled]
    out_ids = [o["req_id"] for o in outcomes]
    if len(sched_ids) != len(set(sched_ids)):
        return {"ok": False, "reason": "duplicate_scheduled_id"}
    if len(out_ids) != len(set(out_ids)):
        return {"ok": False, "reason": "duplicate_outcome_id"}
    if set(out_ids) != set(sched_ids):
        return {"ok": False, "reason": "id_set_mismatch"}

    by_phase: Dict[str, Dict[str, int]] = {}
    sched_map = {r["req_id"]: r for r in scheduled}
    for o in outcomes:
        req = sched_map[o["req_id"]]
        ph = str(req["phase"])
        st = str(o.get("status", ""))
        if st not in ("served", "refused"):
            return {"ok": False, "reason": f"invalid_status:{st}"}
        by_phase.setdefault(ph, {"scheduled": 0, "served": 0, "refused": 0})
        by_phase[ph]["scheduled"] += 1
        by_phase[ph][st] += 1

    for ph, c in by_phase.items():
        if c["served"] < 0 or c["refused"] < 0:
            return {"ok": False, "reason": "negative_count"}
        if c["served"] + c["refused"] != c["scheduled"]:
            return {"ok": False, "reason": "count_mismatch"}
        avail = c["served"] / c["scheduled"] if c["scheduled"] > 0 else 0.0
        if ph.startswith("stable") and avail < 1.0:
            return {"ok": False, "reason": f"stable_below_100pct:{ph}:{avail:.4f}"}
        if ph.startswith("transition") and avail < min_transition_avail:
            return {"ok": False, "reason": f"transition_below_floor:{ph}:{avail:.4f}"}

    return {"ok": True, "by_phase": by_phase, "total": len(outcomes)}


def _item4_accounting() -> Dict[str, Any]:
    scheduled = (
        [{"req_id": i, "phase": "stable_gen1"} for i in range(0, 100)]
        + [{"req_id": i, "phase": "transition_1_to_2"} for i in range(100, 150)]
        + [{"req_id": i, "phase": "stable_gen2"} for i in range(150, 250)]
    )
    clean_outcomes = [
        {"req_id": r["req_id"], "status": "refused" if (r["phase"] == "transition_1_to_2" and r["req_id"] in (105, 112)) else "served"}
        for r in scheduled
    ]
    clean = _validate_accounting(scheduled, clean_outcomes)

    # Negative controls
    neg_missing = _validate_accounting(scheduled, clean_outcomes[:-1])
    neg_dup = _validate_accounting(scheduled, clean_outcomes[:-1] + [clean_outcomes[0]])
    neg_bad_status = _validate_accounting(scheduled, [{"req_id": 0, "status": "unknown"}] + clean_outcomes[1:])
    offline_trans = [
        {"req_id": r["req_id"], "status": "refused" if r["phase"] == "transition_1_to_2" else "served"}
        for r in scheduled
    ]
    neg_offline_trans = _validate_accounting(scheduled, offline_trans)

    ok = (
        clean["ok"] is True
        and neg_missing["ok"] is False
        and neg_dup["ok"] is False
        and neg_bad_status["ok"] is False
        and neg_offline_trans["ok"] is False
    )
    return {
        "clean": clean,
        "neg_missing_rejected": not neg_missing["ok"],
        "neg_dup_rejected": not neg_dup["ok"],
        "neg_bad_status_rejected": not neg_bad_status["ok"],
        "neg_offline_transition_rejected": not neg_offline_trans["ok"],
        "ok": bool(ok),
    }


def _crash_child_v204(ck_str: str, stage: str) -> None:
    ck = Path(ck_str)
    lock_p = Path(ck_str + ".meta.lock")
    meta_p = Path(ck_str + ".meta.json")
    payload = {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")

    if stage == "before_lock_acquire":
        os.kill(os.getpid(), signal.SIGKILL)

    with cross_process_lock_deadline_v204(lock_p, timeout_s=2.0):
        if stage == "after_lock_before_tmp_write":
            os.kill(os.getpid(), signal.SIGKILL)

        fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(ck.parent))
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if stage == "after_tmp_write_before_replace":
            os.kill(os.getpid(), signal.SIGKILL)

        os.replace(tmp_name, meta_p)
        if stage == "after_replace_before_unlock":
            os.kill(os.getpid(), signal.SIGKILL)

    if stage == "after_unlock_before_return":
        os.kill(os.getpid(), signal.SIGKILL)


def _item8_sigkill_recovery() -> Dict[str, Any]:
    stages = (
        "before_lock_acquire",
        "after_lock_before_tmp_write",
        "after_tmp_write_before_replace",
        "after_replace_before_unlock",
        "after_unlock_before_return",
    )
    ctx = mp.get_context("fork")
    boundaries: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        for st in stages:
            d = Path(td) / st
            d.mkdir(parents=True, exist_ok=True)
            ck = d / "idx.npz"
            ck.write_bytes(b"stub")
            meta_p = Path(str(ck) + ".meta.json")
            # Confirm allow_create=False refuses missing meta
            r_miss = write_sidecar_v204(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=False)
            assert not r_miss["ok"] and r_miss["reason"] == "missing_ckpt_meta" and not meta_p.exists()
            r0 = write_sidecar_v204(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=True)
            assert r0["ok"] and r0.get("initialized") is True

            p = ctx.Process(target=_crash_child_v204, args=(str(ck), st))
            p.start()
            p.join(timeout=10.0)
            exitcode = p.exitcode
            post_crash = json.loads(meta_p.read_text(encoding="utf-8"))
            crash_ver = int(post_crash["ckpt_version"])

            rec = write_sidecar_v204(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}, allow_create=False)
            dup = write_sidecar_v204(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}, allow_create=False)
            final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])

            ok = (
                exitcode == -signal.SIGKILL
                and crash_ver in (1, 2)
                and rec["ok"] is True
                and dup.get("idempotent_noop") is True
                and final_ver == 2
            )
            boundaries[st] = {
                "exitcode": exitcode,
                "post_crash_version": crash_ver,
                "final_version": final_ver,
                "dup_idempotent": bool(dup.get("idempotent_noop")),
                "ok": bool(ok),
            }
    all_b = all(v["ok"] for v in boundaries.values())
    return {
        "boundaries": boundaries,
        "recovered_count": f"{sum(1 for v in boundaries.values() if v['ok'])}/{len(stages)}",
        "ok": bool(all_b),
    }


def _full_fp64_topk(D32: np.ndarray, q32: np.ndarray, k: int = 10) -> List[int]:
    scores = D32.astype(np.float64) @ q32.astype(np.float64)
    idx = sorted(range(scores.shape[0]), key=lambda i: (-float(scores[i]), i))
    return idx[:k]


def _item11_fallback_behaviour() -> Dict[str, Any]:
    d = 64
    q = np.zeros(d, dtype=np.float32)
    q[0] = 1.0

    # 1. Clear-gap fast path
    D_clear = np.zeros((200, d), dtype=np.float32)
    for i in range(200):
        D_clear[i, 0] = np.float32(1.0 - 0.004 * i)
    ids_c, mode_c = rerank_selective_fp64_v203(D_clear, q, k=10, tau=1e-5)
    ref_c = _full_fp64_topk(D_clear, q, k=10)

    # 2. Near-tie boundary trigger around rank 10
    D_near = np.zeros((200, d), dtype=np.float32)
    for i in range(9):
        D_near[i, 0] = np.float32(1.0 - 0.01 * i)
    D_near[9, 0] = np.float32(0.5)
    D_near[10, 0] = np.float32(0.5) + np.float32(1e-7)
    ids_n, mode_n = rerank_selective_fp64_v203(D_near, q, k=10, tau=1e-5)
    ref_n = _full_fp64_topk(D_near, q, k=10)

    # 3. Exact tie deterministic tie-break
    D_tie = np.zeros((50, d), dtype=np.float32)
    D_tie[:, 0] = np.float32(0.75)
    ids_t, mode_t = rerank_selective_fp64_v203(D_tie, q, k=10, tau=1e-5)
    ref_t = _full_fp64_topk(D_tie, q, k=10)

    ok = (ids_c == ref_c) and (ids_n == ref_n) and (ids_t == ref_t)
    return {
        "clear_gap": {"mode": mode_c, "match_fp64": ids_c == ref_c, "top10": ids_c},
        "near_tie": {"mode": mode_n, "match_fp64": ids_n == ref_n, "top10": ids_n},
        "exact_tie": {"mode": mode_t, "match_fp64": ids_t == ref_t, "top10": ids_t},
        "ok": bool(ok),
    }


def _item13_prereg_utility() -> Dict[str, Any]:
    # Freeze preregistration FIRST and hash BEFORE reading any result JSON
    prereg = {
        "policy": "p9_merged",
        "baseline": "active_only_10_0",
        "w_adopt_vd_over_va": 0.10,
        "min_delta_u": 0.0,
        "max_active_loss_ub95": 0.05,
        "strict_1pct_ub95": 0.01,
        "min_dormant_hit10": 0.20,
        "archive_frac": 0.35,
    }
    prereg_p = OUT_DIR / "prereg_round204.json"
    prereg_p.write_text(json.dumps(prereg, indent=2) + "\n")
    prereg_sha = _sha256_file(prereg_p)

    sources = {
        "quora_50k_0_2000": (REPO_ROOT / "runs_v3" / "research_round191_part2" / "results.json", lambda d: d["item5_quora_beir"]["policies"]),
        "quora_523k_0_2000": (REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json", lambda d: d["item6_full_quora"]["policies"]),
        "quora_523k_2000_4000": (REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json", lambda d: d["policies"]),
        "scidocs_25k": (REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json", lambda d: d["policies"]),
    }

    rows: Dict[str, Any] = {}
    for name, (path, getter) in sources.items():
        pols = getter(json.loads(path.read_text()))
        ao = pols["active_only_10_0"]
        p9 = pols["p9_merged"]
        u_ao = float(ao["mean_active_hit10"]) + prereg["w_adopt_vd_over_va"] * float(ao["mean_dormant_hit10"])
        u_p9 = float(p9["mean_active_hit10"]) + prereg["w_adopt_vd_over_va"] * float(p9["mean_dormant_hit10"])
        du = u_p9 - u_ao
        ub = float(p9["max_ub95"])
        dor = float(p9["mean_dormant_hit10"])
        rows[name] = {
            "source_sha256": _sha256_file(path),
            "delta_u": round(du, 5),
            "dormant_hit10": round(dor, 5),
            "max_ub95": round(ub, 5),
            "pass_5pct": bool(du > 0 and ub <= 0.05 and dor >= 0.20),
            "pass_1pct": bool(du > 0 and ub <= 0.01 and dor >= 0.20),
        }

    p3_path = REPO_ROOT / "runs_v3" / "research_round201_phase3" / "results.json"
    p3_d = json.loads(p3_path.read_text())["item13_quora_holdout"]
    rows["quora_50k_4000_6000_holdout"] = {
        "source_sha256": _sha256_file(p3_path),
        "delta_u": p3_d["delta_u"],
        "dormant_hit10": p3_d["p9_dormant_hit10"],
        "max_ub95": p3_d["max_ub95"],
        "pass_5pct": bool(p3_d["delta_u"] > 0 and p3_d["max_ub95"] <= 0.05 and p3_d["p9_dormant_hit10"] >= 0.20),
        "pass_1pct": bool(p3_d["delta_u"] > 0 and p3_d["max_ub95"] <= 0.01 and p3_d["p9_dormant_hit10"] >= 0.20),
    }
    return {
        "prereg_sha256": prereg_sha,
        "datasets": rows,
        "pass_5pct_count": f"{sum(1 for v in rows.values() if v['pass_5pct'])}/{len(rows)}",
        "pass_1pct_count": f"{sum(1 for v in rows.values() if v['pass_1pct'])}/{len(rows)}",
        "ok": all(v["pass_5pct"] for v in rows.values()),
    }


def _wilson_halfwidth(p: float, n: int, z: float = 1.959963984540054) -> float:
    denom = 1.0 + (z * z) / n
    return (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))


def _item14_corpus_uncertainty() -> Dict[str, Any]:
    r191_p = REPO_ROOT / "runs_v3" / "research_round191_part2" / "results.json"
    r192_p = REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json"
    p_red = json.loads(r191_p.read_text())["item5_quora_beir"]["policies"]
    p_full = json.loads(r192_p.read_text())["item6_full_quora"]["policies"]
    n_q = 2000

    deltas: Dict[str, Any] = {}
    for pol in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
        a = p_red[pol]
        b = p_full[pol]
        dor_r = float(a["mean_dormant_hit10"])
        dor_f = float(b["mean_dormant_hit10"])
        ub_r = float(a["max_ub95"])
        ub_f = float(b["max_ub95"])
        hw_r = _wilson_halfwidth(min(max(dor_r, 0.0), 1.0), n_q)
        hw_f = _wilson_halfwidth(min(max(dor_f, 0.0), 1.0), n_q)
        ndcg_r = float(a.get("mean_ndcg10", 0.0))
        ndcg_f = float(b.get("mean_ndcg10", 0.0))
        deltas[pol] = {
            "reduced_50k_dormant_hit10": round(dor_r, 5),
            "full_523k_dormant_hit10": round(dor_f, 5),
            "delta_dormant_hit10": round(dor_f - dor_r, 5),
            "approx_unpaired_se_dor": round(math.sqrt((hw_r / 1.96) ** 2 + (hw_f / 1.96) ** 2), 5),
            "reduced_50k_max_ub95": round(ub_r, 5),
            "full_523k_max_ub95": round(ub_f, 5),
            "delta_max_ub95": round(ub_f - ub_r, 5),
            "reduced_50k_ndcg10": round(ndcg_r, 5),
            "full_523k_ndcg10": round(ndcg_f, 5),
            "delta_ndcg10": round(ndcg_f - ndcg_r, 5),
        }
    return {
        "n_queries": n_q,
        "granularity_note": "Committed Round 191/192 artifacts store aggregate policy metrics; unpaired Wilson SEs are reported rather than inventing unavailable per-query vectors.",
        "source_r191_sha256": _sha256_file(r191_p),
        "source_r192_sha256": _sha256_file(r192_p),
        "policies": deltas,
        "ok": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    it4 = _item4_accounting()
    it8 = _item8_sigkill_recovery()
    it11 = _item11_fallback_behaviour()
    it13 = _item13_prereg_utility()
    it14 = _item14_corpus_uncertainty()
    all_ok = all(x["ok"] for x in (it4, it8, it11, it13, it14))

    payload = {
        "round": "204_part4",
        "commit": _git_head(),
        "review_commit": "ccfb892",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round204_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item4_strict_accounting": it4,
        "item8_linux_sigkill_5_boundaries": it8,
        "item11_selective_fallback": it11,
        "item13_prereg_utility": it13,
        "item14_corpus_uncertainty": it14,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    prereg_p = OUT_DIR / "prereg_round204.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(
        f"{_sha256_file(res_p)}  results.json\n{_sha256_file(prereg_p)}  prereg_round204.json\n"
    )
    print(
        f"R204p4 ok={all_ok} #4={it4['ok']} #8={it8['recovered_count']} "
        f"#11={it11['ok']} #13={it13['pass_5pct_count']}/{it13['pass_1pct_count']} "
        f"#14={it14['ok']} worker={payload['worker_sha256'][:12]}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
