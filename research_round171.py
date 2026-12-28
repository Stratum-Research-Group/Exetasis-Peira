#!/usr/bin/env python3
"""
research_round171.py — Round 171 addressing the three integrity findings from
review commit ac13426:
  - #1a: Truncated journal with DEFAULT arguments refused (mandatory terminal
         binding `require_terminal_binding=True`).
  - #1b: Invalid second revision (`sql vid != next_rev` or illegal transition
         `1 -> 99`) rejected BEFORE enqueueing even the first row (destination
         stays `(0, 0)`!).
  - #2: Malformed eligibility masks (`NaN`, `-1`, `2`, float, 2D, wrong length)
        rejected BEFORE Boolean coercion with zero returned IDs!

Exits non-zero if ANY check fails.
Writes runs_v3/research_round171/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round171_worker import (
    export_journal_to_outbox_v171,
    init_outbox_db_v169,
    rerank_eligible_only_v171,
    unified_staged_worker_v171,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round171"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except ValueError as exc:
        return True, str(exc)


def _ob_counts(ob_p: str) -> tuple[int, int]:
    c = sqlite3.connect(ob_p)
    try:
        return (
            int(c.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]),
            int(c.execute("SELECT COUNT(*) FROM mixed_events").fetchone()[0]),
        )
    finally:
        c.close()


def test_export_integrity() -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "e171", "e171-store", origin=0.0, n_facts=4)
        unified_staged_worker_v171(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        unified_staged_worker_v171(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)
        c = sqlite3.connect(a[2])
        try:
            term_eh = str(json.loads(c.execute("SELECT record_json FROM publications ORDER BY rowid DESC LIMIT 1").fetchone()[0])["event_hash"])
        finally:
            c.close()

        # 1) Default arguments (unbound) -> REFUSED with (0, 0) dest writes
        ob_def = str(root / "ob_def.sqlite")
        init_outbox_db_v169(ob_def, n_facts=4, dim=4)
        ok_def, m_def = _expect_reject(lambda: export_journal_to_outbox_v171(a[2], ob_def, expected_dim=4))
        z_def = (_ob_counts(ob_def) == (0, 0))
        cases["default_unbound_refused"] = {"ok": bool(ok_def and z_def), "reason": m_def[:100]}
        all_ok &= bool(ok_def and z_def)

        # 2) Invalid second revision (SQL vid=99 != next_rev=2) -> REFUSED with (0, 0) dest writes!
        src_vid = str(root / "src_vid.sqlite")
        shutil.copy2(a[2], src_vid)
        c = sqlite3.connect(src_vid)
        try:
            with c:
                c.execute("UPDATE publications SET vid=99 WHERE version=2")
        finally:
            c.close()
        ob_vid = str(root / "ob_vid.sqlite")
        init_outbox_db_v169(ob_vid, n_facts=4, dim=4)
        ok_vid, m_vid = _expect_reject(
            lambda: export_journal_to_outbox_v171(
                src_vid, ob_vid, expected_dim=4,
                expected_terminal_ver=2, expected_terminal_eh=term_eh, expected_session_id="S",
            )
        )
        z_vid = (_ob_counts(ob_vid) == (0, 0))
        cases["invalid_second_vid_zero_dest_mutation"] = {"ok": bool(ok_vid and z_vid), "reason": m_vid[:100]}
        all_ok &= bool(ok_vid and z_vid)

        # 3) Intact bound export -> PASSES
        ob_ok = str(root / "ob_ok.sqlite")
        init_outbox_db_v169(ob_ok, n_facts=4, dim=4)
        res = export_journal_to_outbox_v171(
            a[2], ob_ok, expected_dim=4,
            expected_terminal_ver=2, expected_terminal_eh=term_eh, expected_session_id="S",
        )
        ok_i = (res == {"enqueued": 2, "skipped_existing": 0, "drained": 2})
        cases["intact_bound_export"] = {"ok": ok_i}
        all_ok &= ok_i

    return {"all_ok": bool(all_ok), "cases": cases}


def test_malformed_masks() -> Dict[str, Any]:
    rng = np.random.default_rng(171200)
    N, d = 16, 4
    X = rng.standard_normal((N, d)).astype(np.float32)
    qv = rng.standard_normal(d).astype(np.float32)
    approx = (X @ qv).astype(np.float64)
    radii = np.full(N, 0.05, dtype=np.float32)
    cases: Dict[str, Any] = {}
    all_ok = True

    bad_masks = {
        "nan_mask": np.array([float("nan")] + [1.0] * (N - 1), dtype=np.float64),
        "neg_one_mask": np.array([-1] + [1] * (N - 1), dtype=np.int64),
        "value_two_mask": np.array([2] + [1] * (N - 1), dtype=np.int64),
        "float_mask": np.ones(N, dtype=np.float32),
        "2d_mask": np.ones((1, N), dtype=bool),
        "wrong_len_mask": np.ones(N - 1, dtype=bool),
    }
    for name, mask in bad_masks.items():
        ok_r, msg = _expect_reject(lambda m=mask: rerank_eligible_only_v171(approx, radii, X, m, qv, k=10))
        cases[name] = {"ok": ok_r, "reason": msg[:100]}
        all_ok &= ok_r

    # Valid binary int mask passes cleanly
    valid_int = np.array([0, 1] * (N // 2), dtype=np.int64)
    got = rerank_eligible_only_v171(approx, radii, X, valid_int, qv, k=5)
    ok_v = (got.size == 5) and bool(np.all(valid_int[got] == 1))
    cases["valid_binary_int_mask"] = {"ok": ok_v}
    all_ok &= ok_v

    return {"all_ok": bool(all_ok), "cases": cases}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_export_integrity()
    it2 = test_malformed_masks()
    all_ok = bool(it1["all_ok"] and it2["all_ok"])

    payload = {
        "round": 171,
        "commit": _git_head(),
        "review_commit": "ac13426",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round171_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "export_integrity": it1,
        "malformed_masks": it2,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R171 export_integrity all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"R171 malformed_masks all_ok={it2['all_ok']} cases={len(it2['cases'])}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
