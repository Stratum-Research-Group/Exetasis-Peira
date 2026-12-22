#!/usr/bin/env python3
"""
exetasis_cli.py — Stage 3 thin CLI instrument for Exetasis-Peira.

Given any generator matrix (via --builtin or --matrix .npy/.npz/.csv) and
either a single --dt or a --dt-sweep / --dt-logspace, runs the Stage 2 probe
battery, prints the invariant header + gate/boundary table, and optionally
writes JSON output or appends strict schema-v1 rows to an invariant-keyed
ledger CSV (never modifies runs_v3/ledger.csv).

Pure numpy by default; uses the sm_120 float64 CUDA kernel automatically when
torch + CUDA + build/libfused_cayley_solve_d.so are available (unless --no-cuda).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import generator_probe as gp
from build_invariant_ledger import SCHEMA_FIELDS, SRC_LEDGER


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return ""


def _load_matrix(path_str: str) -> np.ndarray:
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Matrix file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(p)
    if suf == ".npz":
        z = np.load(p)
        if "omega" in z.files:
            return z["omega"]
        return z[z.files[0]]
    if suf in (".csv", ".txt"):
        return np.loadtxt(p, delimiter="," if suf == ".csv" else None)
    raise ValueError(f"Unsupported matrix format '{suf}'; use .npy, .npz, .csv, or .txt")


def _parse_dt_list(args: argparse.Namespace) -> List[float]:
    if args.dt_sweep:
        return [float(x.strip()) for x in args.dt_sweep.split(",") if x.strip()]
    if args.dt_logspace:
        lo_s, hi_s, n_s = [x.strip() for x in args.dt_logspace.split(",")]
        return [float(x) for x in np.logspace(np.log10(float(lo_s)), np.log10(float(hi_s)), int(n_s))]
    return [float(args.dt)]


def _append_ledger(csv_path: Path, rows: List[Dict[str, str]], commit: str) -> None:
    if csv_path.resolve() == SRC_LEDGER.resolve():
        raise ValueError(f"Refusing to modify historical v3 notebook: {SRC_LEDGER}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.is_file() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA_FIELDS)
        if not exists:
            w.writeheader()
        for r in rows:
            out = dict(r)
            out["commit"] = commit
            w.writerow(out)


def _print_table(results: List[Dict[str, Any]]) -> None:
    r0 = results[0]
    inv0 = r0["invariants"]
    print(f"generator_id   : {r0['generator_id']}")
    print(f"dim / complex  : {inv0['dim']} / {inv0['is_complex']}")
    print(f"symmetry_class : {inv0['symmetry_class']}")
    print(f"spectrum_class : {inv0['spectrum_class']}")
    print(f"cond_omega     : {inv0['cond_omega']:.3e} | cond_eigvecs={inv0['cond_eigvecs']:.3e} | defective={inv0['is_defective']}")
    print(f"key(first dt)  : {r0['invariant_key_sha256'][:16]}... (basis-dependent)")
    print()
    gate_names = ["G_def", "G_sym", "G_orth", "G_symp", "G_pole_guard", "G_cond_guard", "G_neg_flipped_dt", "G_cuda_parity"]
    header = f"{'dt':>10} {'cond_lhs':>10} {'d(-1)':>9} | " + " ".join(f"{g[:7]:>7}" for g in gate_names)
    print(header)
    print("-" * len(header))
    for r in results:
        inv = r["invariants"]
        cells = []
        for g in gate_names:
            oc = r["gates"][g]["outcome"]
            short = {"NOT_APPLICABLE": "N/A", "SKIPPED": "SKIP"}.get(oc, oc)
            cells.append(f"{short:>7}")
        print(f"{r['dt']:>10.4g} {inv['cond_lhs']:>10.3e} {inv['min_dist_to_minus_one']:>9.4f} | " + " ".join(cells))


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exetasis-Peira arbitrary-generator Cayley instrument.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--builtin", choices=sorted(gp.BUILTIN_GENERATORS.keys()), help="Built-in generator name.")
    src.add_argument("--matrix", help="Path to square matrix (.npy, .npz, .csv, .txt).")
    parser.add_argument("--generator-id", default=None, help="Human-readable label (default: builtin name or file stem).")
    parser.add_argument("--dim", type=int, default=12, help="Dimension for --builtin generators (default: 12).")
    dt_grp = parser.add_mutually_exclusive_group()
    dt_grp.add_argument("--dt", type=float, default=0.01, help="Single step size (default: 0.01).")
    dt_grp.add_argument("--dt-sweep", help="Comma-separated dt values, e.g. 1e-3,1e-2,1e-1.")
    dt_grp.add_argument("--dt-logspace", help="Log-spaced dt sweep: lo,hi,count (e.g. 1e-3,1.0,6).")
    parser.add_argument("--steps", type=int, default=100, help="Nominal step count recorded in ledger rows.")
    parser.add_argument("--cond-warn", type=float, default=1e12, help="cond_lhs usability warning threshold (default: 1e12).")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA parity check (CPU numpy only).")
    parser.add_argument("--json-out", help="Write full structured JSON report to this path.")
    parser.add_argument("--append-ledger", help="Append schema-v1 rows to this CSV (refuses runs_v3/ledger.csv).")
    args = parser.parse_args(argv)

    if args.builtin:
        omega = gp.BUILTIN_GENERATORS[args.builtin](args.dim)
        gen_id = args.generator_id or args.builtin
    else:
        omega = _load_matrix(args.matrix)
        gen_id = args.generator_id or Path(args.matrix).stem

    dts = _parse_dt_list(args)
    results = [
        gp.probe_generator(
            omega, dt=d, generator_id=gen_id, steps_N=args.steps,
            use_cuda=(not args.no_cuda), cond_warn_threshold=args.cond_warn,
        )
        for d in dts
    ]

    _print_table(results)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generator_id": gen_id,
            "commit": _git_head(),
            "n_points": len(results),
            "points": [{k: v for k, v in r.items() if k != "ledger_rows"} for r in results],
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {out_p}")

    if args.append_ledger:
        all_rows = [row for r in results for row in r["ledger_rows"]]
        _append_ledger(Path(args.append_ledger), all_rows, commit=_git_head())
        print(f"Appended {len(all_rows)} schema-v1 rows to: {args.append_ledger}")

    # Non-zero exit only if any applicable main gate actually FAILED
    has_fail = any(
        g["outcome"] == "FAIL"
        for r in results
        for g in r["gates"].values()
    )
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
