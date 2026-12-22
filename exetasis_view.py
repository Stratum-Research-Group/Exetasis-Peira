#!/usr/bin/env python3
"""
exetasis_view.py — Static 3D / 4D / 6D point-cloud SVG viewers for Exetasis-Peira.

Pure numpy + hand-written SVG (zero matplotlib dependency). Reuses:
  - make_figures._svg_header and make_figures.FIG_DIR
  - exetasis_cli.load_matrix
  - build_invariant_ledger.REPO_ROOT

Decisions (v2 spec):
  1. Per-axis scaling (--scale auto|log|linear, default auto):
     log10 iff every value in an axis is strictly positive, else linear.
     --scale log refuses any axis containing <= 0 by name.
  2. Exit 0 when a non-positional channel is constant (caption names it);
     exit 1 only when < 3 varying axes remain, a requested positional axis
     is missing or constant, or k < 3.
  3. Uses CSS classes .title-lg (44px bold) and .subtitle-lg (22px) from
     make_figures._svg_header rather than presentation-attribute overrides.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np

from build_invariant_ledger import REPO_ROOT
from exetasis_cli import load_matrix
from make_figures import FIG_DIR, _svg_header

# Declared perceptual figures carried over from the reference images; not measured here.
CHANNEL_LEVELS: Dict[str, int] = {"colour": 8, "size": 4, "opacity": 3}

VIEW_SUBTITLES: Dict[str, str] = {
    "3d": "three axes, nothing else",
    "4d": "the fourth dimension on colour",
    "6d": "fifth on size, sixth on opacity",
}

CANVAS_W = 1080
CANVAS_H = 1080
PLOT_X = 180
PLOT_Y = 150
PLOT_SIZE = 720
SCALE_PX = 90.0
AZIMUTH_DEG = 30.0
ELEVATION_DEG = 20.0


@dataclass
class Cloud:
    source: str
    values: np.ndarray  # shape (k, N), float64
    labels: List[str]
    categories: List[str]
    axis_names: List[str]
    source_path: str
    source_sha256: str
    n_read: int
    n_dropped: int
    drop_reason: str = ""
    extra_constants: Optional[List[str]] = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return ""


def _parse_float(raw: Any, axis: str) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "":
        return None
    try:
        v = float(s)
    except ValueError as exc:
        raise ValueError(f"Non-numeric value '{s}' in axis '{axis}'") from exc
    if not math.isfinite(v):
        return None
    return v


def _load_boundary() -> Cloud:
    csv_path = REPO_ROOT / "runs" / "A5" / "boundary_map.csv"
    cells_dir = REPO_ROOT / "runs" / "A5" / "cells"
    csv_bytes = csv_path.read_bytes()
    hasher = hashlib.sha256()
    hasher.update(csv_bytes)

    axes = [
        "kappa", "gap", "cond_K",
        "med_clutch_err", "med_verlet_err", "min_dist_to_minus_one",
    ]
    rows_raw = list(csv.DictReader(csv_bytes.decode("utf-8").splitlines()))
    vals: List[List[float]] = []
    labels: List[str] = []
    cats: List[str] = []
    dropped = 0

    rows_sorted = sorted(rows_raw, key=lambda r: (int(r["ik"]), int(r["ig"])))
    for r in rows_sorted:
        ik, ig = int(r["ik"]), int(r["ig"])
        cell_path = cells_dir / f"cell_{ik:02d}_{ig:02d}.json"
        cell_bytes = cell_path.read_bytes()
        hasher.update(cell_bytes)
        cell = json.loads(cell_bytes.decode("utf-8"))
        c_errs = [float(x["clutch_energy_max_rel"]) for x in cell["runs"] if x.get("clutch_energy_max_rel") is not None]
        v_errs = [float(x["verlet_energy_max_rel"]) for x in cell["runs"] if x.get("verlet_energy_max_rel") is not None]
        if not c_errs or not v_errs:
            dropped += 1
            continue
        parsed = [
            _parse_float(r.get("kappa"), "kappa"),
            _parse_float(r.get("gap"), "gap"),
            _parse_float(r.get("cond_K"), "cond_K"),
            float(np.median(c_errs)),
            float(np.median(v_errs)),
            _parse_float(r.get("min_dist_to_minus_one"), "min_dist_to_minus_one"),
        ]
        if any(p is None for p in parsed):
            dropped += 1
            continue
        vals.append([float(p) for p in parsed])
        labels.append(f"cell_{ik:02d}_{ig:02d}")
        cats.append(str(r.get("status", "")))

    return Cloud(
        source="boundary",
        values=np.array(vals, dtype=np.float64),
        labels=labels,
        categories=cats,
        axis_names=axes,
        source_path="runs/A5/boundary_map.csv + runs/A5/cells/cell_00_00..09_09.json (concatenated in ik,ig order)",
        source_sha256=hasher.hexdigest(),
        n_read=len(rows_sorted),
        n_dropped=dropped,
        drop_reason="missing/non-finite axis or cell run" if dropped else "",
    )


def _load_csv_source(source: str, rel_path: str, axes: List[str], cat_col: Optional[str] = None,
                     extra_constants: Optional[List[str]] = None) -> Cloud:
    p = REPO_ROOT / rel_path
    data = p.read_bytes()
    rows_raw = list(csv.DictReader(data.decode("utf-8").splitlines()))
    vals: List[List[float]] = []
    labels: List[str] = []
    cats: List[str] = []
    dropped = 0
    for i, r in enumerate(rows_raw):
        missing = False
        row_vals: List[float] = []
        for ax in axes:
            if ax not in r:
                raise ValueError(f"Requested axis '{ax}' missing from {rel_path}")
            pv = _parse_float(r.get(ax), ax)
            if pv is None:
                missing = True
                break
            row_vals.append(pv)
        if missing:
            dropped += 1
            continue
        vals.append(row_vals)
        labels.append(f"row_{i}")
        cats.append(str(r.get(cat_col, "")) if cat_col else "point")
    return Cloud(
        source=source,
        values=np.array(vals, dtype=np.float64) if vals else np.empty((0, len(axes)), dtype=np.float64),
        labels=labels,
        categories=cats,
        axis_names=list(axes),
        source_path=rel_path,
        source_sha256=_sha256_bytes(data),
        n_read=len(rows_raw),
        n_dropped=dropped,
        drop_reason="missing/non-finite axis" if dropped else "",
        extra_constants=extra_constants,
    )


def _load_pole() -> Cloud:
    axes = ["kappa", "gap", "dt_sqrt_kappa", "dt", "min_dist_to_minus_one", "cond_I_minus_dt2_Omega_K"]
    return _load_csv_source("pole", "runs_v3/A5_pole_sweep/pole_sweep.csv", axes)


def _load_nbody() -> Cloud:
    axes = ["n", "lam", "median_clutch_energy_max_rel", "median_verlet_energy_max_rel"]
    constants = ["dt", "steps_N", "physical_T", "n_pass", "n_degrade", "n_fail", "pos_ctrl_pass", "neg_ctrl_fail", "status"]
    return _load_csv_source("nbody", "runs_v3/A6_nbody/nbody_map.csv", axes, cat_col="status", extra_constants=constants)


def _load_report(report_path: str) -> Cloud:
    p = Path(report_path)
    data = p.read_bytes()
    rep = json.loads(data.decode("utf-8"))
    pts = rep.get("points", [])
    axes = ["dt", "cond_omega", "cond_lhs", "cond_eigvecs", "min_dist_to_minus_one", "spectral_radius_C"]
    order = {"FAIL": 4, "WARN": 3, "INCONCLUSIVE": 3, "SKIPPED": 2, "SKIP": 2, "NOT_APPLICABLE": 1, "PASS": 0}
    vals: List[List[float]] = []
    labels: List[str] = []
    cats: List[str] = []
    dropped = 0
    for i, pt in enumerate(pts):
        inv = pt.get("invariants", {})
        parsed = [
            _parse_float(pt.get("dt"), "dt"),
            _parse_float(inv.get("cond_omega"), "cond_omega"),
            _parse_float(inv.get("cond_lhs"), "cond_lhs"),
            _parse_float(inv.get("cond_eigvecs"), "cond_eigvecs"),
            _parse_float(inv.get("min_dist_to_minus_one"), "min_dist_to_minus_one"),
            _parse_float(inv.get("spectral_radius_C"), "spectral_radius_C"),
        ]
        if any(x is None for x in parsed):
            dropped += 1
            continue
        gates = pt.get("gates", {})
        worst = max((g.get("outcome", "PASS") for g in gates.values()), key=lambda o: order.get(o, 0), default="PASS")
        vals.append([float(x) for x in parsed])
        labels.append(f"pt_{i}")
        cats.append(worst)
    return Cloud(
        source="report",
        values=np.array(vals, dtype=np.float64) if vals else np.empty((0, len(axes)), dtype=np.float64),
        labels=labels,
        categories=cats,
        axis_names=axes,
        source_path=str(p),
        source_sha256=_sha256_bytes(data),
        n_read=len(pts),
        n_dropped=dropped,
        drop_reason="missing/non-finite invariant" if dropped else "",
    )


def _load_matrix_cloud(matrix_path: str, axes_arg: Optional[str]) -> Cloud:
    p = Path(matrix_path)
    data = p.read_bytes()
    if p.suffix.lower() == ".csv":
        # Check header for non-numeric columns / missing values cleanly
        text = data.decode("utf-8").splitlines()
        if not text:
            raise ValueError(f"Empty CSV: {p}")
        first = [c.strip() for c in text[0].split(",")]
        has_header = False
        try:
            [float(c) for c in first if c != ""]
        except ValueError:
            has_header = True
        if has_header:
            reader = list(csv.DictReader(text))
            axes = [x.strip() for x in axes_arg.split(",")] if axes_arg else list(reader[0].keys())
            for ax in axes:
                if ax not in reader[0]:
                    raise ValueError(f"Requested axis '{ax}' missing from {p}")
            vals: List[List[float]] = []
            labels: List[str] = []
            dropped = 0
            for i, r in enumerate(reader):
                row_v: List[float] = []
                miss = False
                for ax in axes:
                    pv = _parse_float(r.get(ax), ax)
                    if pv is None:
                        miss = True
                        break
                    row_v.append(pv)
                if miss:
                    dropped += 1
                    continue
                vals.append(row_v)
                labels.append(f"row_{i}")
            return Cloud(
                source="matrix",
                values=np.array(vals, dtype=np.float64) if vals else np.empty((0, len(axes)), dtype=np.float64),
                labels=labels,
                categories=["point"] * len(vals),
                axis_names=axes,
                source_path=str(p),
                source_sha256=_sha256_bytes(data),
                n_read=len(reader),
                n_dropped=dropped,
                drop_reason="missing/non-finite axis" if dropped else "",
            )

    mat = np.asarray(load_matrix(str(p)), dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D point cloud matrix, got shape {mat.shape}")
    N = mat.shape[1]
    axes = [x.strip() for x in axes_arg.split(",")] if axes_arg else [f"col{i}" for i in range(N)]
    if len(axes) != N:
        raise ValueError(f"Axis count ({len(axes)}) does not match matrix columns ({N})")
    mask = np.all(np.isfinite(mat), axis=1)
    kept = mat[mask]
    dropped = int(mat.shape[0] - kept.shape[0])
    return Cloud(
        source="matrix",
        values=kept,
        labels=[f"row_{i}" for i in range(kept.shape[0])],
        categories=["point"] * kept.shape[0],
        axis_names=axes,
        source_path=str(p),
        source_sha256=_sha256_bytes(data),
        n_read=int(mat.shape[0]),
        n_dropped=dropped,
        drop_reason="non-finite value" if dropped else "",
    )


def _load_demo(seed: int = 0) -> Cloud:
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-1.0, 1.0, (5, 6))
    label = rng.integers(0, 5, 850)
    X = centres[label] + rng.normal(0.0, 0.2, (850, 6))
    payload = X.tobytes()
    return Cloud(
        source="demo",
        values=X.astype(np.float64),
        labels=[f"pt_{i}" for i in range(X.shape[0])],
        categories=[f"c{int(c)}" for c in label],
        axis_names=[f"x{i}" for i in range(6)],
        source_path=f"demo(seed={seed},k=850,N=6,clusters=5)",
        source_sha256=_sha256_bytes(payload),
        n_read=850,
        n_dropped=0,
    )


def _rank_u(z: np.ndarray) -> np.ndarray:
    """Rank-based channel position u in [0, 1] with ties averaged."""
    k = z.size
    if k <= 1:
        return np.zeros_like(z)
    order = np.argsort(z, kind="mergesort")
    ranks = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and z[order[j + 1]] == z[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j)
        for m in range(i, j + 1):
            ranks[order[m]] = avg_rank
        i = j + 1
    return ranks / float(k - 1)


def _srgb_colour(u: float) -> str:
    """Piecewise linear in sRGB: 0 -> #dc2626, 0.5 -> #f1f5f9, 1 -> #2563eb."""
    u = max(0.0, min(1.0, float(u)))
    c0 = (0xDC, 0x26, 0x26)
    c1 = (0xF1, 0xF5, 0xF9)
    c2 = (0x25, 0x63, 0xEB)
    if u <= 0.5:
        t = u / 0.5
        a, b = c0, c1
    else:
        t = (u - 0.5) / 0.5
        a, b = c1, c2
    rgb = tuple(int(round(a[i] + t * (b[i] - a[i]))) for i in range(3))
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _prepare_axes(cloud: Cloud, scale_mode: str) -> Tuple[np.ndarray, List[str], Dict[str, float], Dict[str, str]]:
    """Transform and standardise axes per spec decision 1."""
    k, N = cloud.values.shape
    if k < 3:
        raise ValueError(f"Point cloud requires at least k >= 3 rows, got k={k}")
    Z_cols: List[np.ndarray] = []
    axes_used: List[str] = []
    axes_constant: Dict[str, float] = {}
    axis_scales: Dict[str, str] = {}

    for j, name in enumerate(cloud.axis_names):
        col = cloud.values[:, j]
        # Detect constant axes on raw values first so log10 rounding (e.g. 5.55e-17) cannot fake variance
        if float(np.std(col, ddof=0)) == 0.0 or bool(np.all(col == col[0])):
            axes_constant[name] = float(col[0])
            axis_scales[name] = "constant"
            continue
        if scale_mode == "log":
            if np.any(col <= 0.0):
                raise ValueError(f"Axis '{name}' contains zero or negative values; cannot apply --scale log")
            tcol = np.log10(col)
            axis_scales[name] = "log10"
        elif scale_mode == "linear":
            tcol = col.copy()
            axis_scales[name] = "linear"
        else:  # auto: log10 iff strictly positive, else linear
            if np.all(col > 0.0):
                tcol = np.log10(col)
                axis_scales[name] = "log10"
            else:
                tcol = col.copy()
                axis_scales[name] = "linear"

        sd = float(np.std(tcol, ddof=0))
        if sd == 0.0:
            axes_constant[name] = float(col[0])
            continue
        mu = float(np.mean(tcol))
        Z_cols.append((tcol - mu) / sd)
        axes_used.append(name)

    if len(axes_used) < 3:
        raise ValueError(f"Fewer than 3 varying axes remain ({len(axes_used)}): {axes_used}")
    return np.column_stack(Z_cols), axes_used, axes_constant, axis_scales


def _pairwise_retained(Z_true: np.ndarray, shown_indices: List[int]) -> Dict[str, Any]:
    """Pearson r and mean distance ratio over all k(k-1)/2 pairs in standardised Z space."""
    k = Z_true.shape[0]
    iu = np.triu_indices(k, k=1)
    d_true = np.sqrt(np.sum((Z_true[iu[0]] - Z_true[iu[1]]) ** 2, axis=1))
    Z_sh = Z_true[:, shown_indices]
    d_shown = np.sqrt(np.sum((Z_sh[iu[0]] - Z_sh[iu[1]]) ** 2, axis=1))
    mean_t = float(np.mean(d_true))
    mean_s = float(np.mean(d_shown))
    ratio = mean_s / mean_t if mean_t > 0 else 1.0
    if np.std(d_true) == 0.0 or np.std(d_shown) == 0.0:
        r = 1.0
    else:
        r = float(np.corrcoef(d_true, d_shown)[0, 1])
    return {"r": r, "ratio": ratio, "pairs": int(d_true.size)}


def render_view(
    cloud: Cloud,
    view: str,
    scale_mode: str = "auto",
    command: str = "",
    commit: str = "",
    script_sha256: str = "",
) -> Tuple[str, Dict[str, Any], str]:
    """Render one SVG view and its sidecar JSON dictionary."""
    if view not in VIEW_SUBTITLES:
        raise ValueError(f"Unknown view '{view}'; expected 3d, 4d, or 6d")

    Z, axes_used, axes_constant, axis_scales = _prepare_axes(cloud, scale_mode)
    k = Z.shape[0]

    # Map channels to surviving axes (never substitute a constant axis)
    pos_idx = [0, 1, 2]
    pos_names = [axes_used[i] for i in pos_idx]
    shown_idx = list(pos_idx)

    col_idx: Optional[int] = None
    size_idx: Optional[int] = None
    opac_idx: Optional[int] = None
    empty_sixth_note = ""

    if view in ("4d", "6d") and len(axes_used) >= 4:
        col_idx = 3
        shown_idx.append(3)
    if view == "6d":
        if len(axes_used) >= 5:
            size_idx = 4
            shown_idx.append(4)
        if len(axes_used) >= 6:
            opac_idx = 5
            shown_idx.append(5)
        elif axes_constant:
            cname, cval = next(iter(axes_constant.items()))
            empty_sixth_note = f"sixth channel: constant at {cval:.6g} across {k} cells ({cname})"

    ret = _pairwise_retained(Z, shown_idx)

    # Orthographic projection: rotate z by az=30, then x by el=20
    az = math.radians(AZIMUTH_DEG)
    el = math.radians(ELEVATION_DEG)
    P = Z[:, pos_idx]
    x1 = P[:, 0] * math.cos(az) - P[:, 1] * math.sin(az)
    y1 = P[:, 0] * math.sin(az) + P[:, 1] * math.cos(az)
    z1 = P[:, 2]
    # Rotate around x by elevation
    Y_depth = y1 * math.cos(el) - z1 * math.sin(el)
    Z_vert = y1 * math.sin(el) + z1 * math.cos(el)
    X_scr = PLOT_X + PLOT_SIZE * 0.5 + x1 * SCALE_PX
    Y_scr = PLOT_Y + PLOT_SIZE * 0.5 - Z_vert * SCALE_PX

    u_col = _rank_u(Z[:, col_idx]) if col_idx is not None else None
    u_size = _rank_u(Z[:, size_idx]) if size_idx is not None else None
    u_opac = _rank_u(Z[:, opac_idx]) if opac_idx is not None else None

    # Paint far-to-near by depth
    draw_order = np.argsort(Y_depth, kind="mergesort")

    used_scale_set = {axis_scales[n] for n in axes_used}
    scale_label = next(iter(used_scale_set)) if len(used_scale_set) == 1 else "mixed"

    title_str = f"{view.upper()} view"
    subtitle_str = VIEW_SUBTITLES[view]
    dist_line = f"distance kept: r = {ret['r']:.3f}, mean distance {ret['ratio']:.2f} x the true one"
    if view == "6d":
        res_clause = (
            f"channel resolution (declared): colour ~{CHANNEL_LEVELS['colour']} levels, "
            f"size {CHANNEL_LEVELS['size']}, opacity {CHANNEL_LEVELS['opacity']}"
        )
    else:
        res_clause = ""

    col_name = axes_used[col_idx] if col_idx is not None else "-"
    size_name = axes_used[size_idx] if size_idx is not None else "-"
    opac_name = axes_used[opac_idx] if opac_idx is not None else "-"
    channel_key = (
        f"position: {', '.join(pos_names)}   "
        f"colour: {col_name}   size: {size_name}   opacity: {opac_name}"
    )

    # Build SVG using make_figures._svg_header (Decision 3: .title-lg / .subtitle-lg)
    lines = _svg_header(CANVAS_W, CANVAS_H, f"{cloud.source} {title_str}")
    lines.append(f'<text x="{PLOT_X}" y="54" class="title-lg">{escape(title_str)}</text>')
    lines.append(f'<text x="{PLOT_X}" y="96" class="subtitle-lg">{escape(subtitle_str)}</text>')
    lines.append(
        f'<rect x="{PLOT_X}" y="{PLOT_Y}" width="{PLOT_SIZE}" height="{PLOT_SIZE}" '
        f'fill="#fafafa" stroke="#e5e7eb" stroke-width="1"/>'
    )
    lines.append('<g id="points">')
    for idx in draw_order:
        cx = f"{X_scr[idx]:.6g}"
        cy = f"{Y_scr[idx]:.6g}"
        fill = _srgb_colour(float(u_col[idx])) if u_col is not None else "#2563eb"
        if view == "6d":
            rad = 2.5 + 3.5 * float(u_size[idx]) if u_size is not None else 4.0
            op = 0.15 + 0.80 * float(u_opac[idx]) if u_opac is not None else 0.9
        else:
            rad = 4.0
            op = 0.9
        lines.append(
            f'  <circle cx="{cx}" cy="{cy}" r="{rad:.6g}" fill="{fill}" fill-opacity="{op:.6g}"/>'
        )
    lines.append("</g>")

    # Caption block from y = 930
    cy_text = 930
    cap_1 = f"source: {cloud.source} (k={k}, scale: {scale_label})"
    lines.append(f'<text x="{PLOT_X}" y="{cy_text}" class="label">{escape(cap_1)}</text>')
    cy_text += 26
    lines.append(f'<text x="{PLOT_X}" y="{cy_text}" class="label">{escape(dist_line)}</text>')
    if res_clause:
        cy_text += 24
        lines.append(f'<text x="{PLOT_X}" y="{cy_text}" class="tick">{escape(res_clause)}</text>')
    if empty_sixth_note:
        cy_text += 24
        lines.append(f'<text x="{PLOT_X}" y="{cy_text}" class="tick">{escape(empty_sixth_note)}</text>')
    cy_text += 24
    lines.append(f'<text x="{PLOT_X}" y="{cy_text}" class="tick">{escape(channel_key)}</text>')
    lines.append("</svg>")
    svg_text = "\n".join(lines) + "\n"
    svg_sha = _sha256_bytes(svg_text.encode("utf-8"))

    settings_obj = {
        "source": cloud.source,
        "view": view,
        "scale_mode": scale_mode,
        "axis_scales": axis_scales,
        "azimuth_deg": AZIMUTH_DEG,
        "elevation_deg": ELEVATION_DEG,
        "scale_px": SCALE_PX,
    }
    settings_sha = _sha256_bytes(json.dumps(settings_obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    # Exact sidecar key order per spec §7.2
    sidecar: Dict[str, Any] = {
        "source": cloud.source,
        "source_path": cloud.source_path,
        "source_sha256": cloud.source_sha256,
        "view": view,
        "axes_declared": cloud.axis_names,
        "axes_used": axes_used,
        "axes_constant": axes_constant,
        "n_read": cloud.n_read,
        "n_dropped": cloud.n_dropped,
        "encoding": {
            "position": pos_names,
            "colour": None if col_idx is None else axes_used[col_idx],
            "size": None if size_idx is None else axes_used[size_idx],
            "opacity": None if opac_idx is None else axes_used[opac_idx],
        },
        "channel_levels": CHANNEL_LEVELS,
        "retained_distance": ret,
        "script_sha256": script_sha256,
        "commit": commit,
        "command": command,
        "settings_sha256": settings_sha,
        "svg_sha256": svg_sha,
    }
    caption_summary = f"{cloud.source:8s} {view}: r = {ret['r']:.3f}, mean distance {ret['ratio']:.2f} x the true one"
    if empty_sixth_note:
        caption_summary += f"   ({empty_sixth_note})"
    return svg_text, sidecar, caption_summary


def _subset_and_check_axes(cloud: Cloud, axes_arg: Optional[str]) -> Cloud:
    """If --axes is supplied for a built-in source, reorder/subset and exit 1 on missing/constant positional."""
    if not axes_arg:
        return cloud
    req = [x.strip() for x in axes_arg.split(",") if x.strip()]
    idx = []
    for name in req:
        if name not in cloud.axis_names:
            raise ValueError(f"Requested axis '{name}' missing from source '{cloud.source}'")
        idx.append(cloud.axis_names.index(name))
    sub_vals = cloud.values[:, idx]
    # Check if any of the first 3 (positional) requested axes is constant
    for j in range(min(3, len(req))):
        col = sub_vals[:, j]
        if col.size > 0 and (float(np.std(col, ddof=0)) == 0.0 or bool(np.all(col == col[0]))):
            raise ValueError(f"Requested positional axis '{req[j]}' is constant (value={float(col[0]):.6g})")
    return Cloud(
        source=cloud.source,
        values=sub_vals,
        labels=cloud.labels,
        categories=cloud.categories,
        axis_names=req,
        source_path=cloud.source_path,
        source_sha256=cloud.source_sha256,
        n_read=cloud.n_read,
        n_dropped=cloud.n_dropped,
        drop_reason=cloud.drop_reason,
        extra_constants=cloud.extra_constants,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Exetasis-Peira static 3D/4D/6D SVG point-cloud viewer.")
    parser.add_argument("--source", choices=["boundary", "pole", "nbody", "demo"], default="boundary")
    parser.add_argument("--report", help="Path to exetasis_cli.py --json-out report JSON.")
    parser.add_argument("--matrix", help="Path to k x N matrix (.npy/.npz/.csv/.txt).")
    parser.add_argument("--axes", help="Comma-separated axis names for --matrix.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --source demo (default: 0).")
    parser.add_argument("--scale", choices=["auto", "log", "linear"], default="auto", help="Per-axis scaling mode.")
    vgrp = parser.add_mutually_exclusive_group()
    vgrp.add_argument("--view", choices=["3d", "4d", "6d"], help="Single view to render.")
    vgrp.add_argument("--views", help="Comma-separated views, e.g. 3d,4d,6d.")
    parser.add_argument("--out-dir", default=str(FIG_DIR), help="Output directory (default: figures/).")
    parser.add_argument("--no-write", action="store_true", help="Print captions and sidecar JSON without writing files.")
    args = parser.parse_args(argv)

    views = [v.strip() for v in args.views.split(",")] if args.views else ([args.view] if args.view else ["3d"])
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    cmd_str = " ".join(["exetasis_view.py", *raw_argv])
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())
    commit = _git_head()

    try:
        if args.report:
            cloud = _load_report(args.report)
        elif args.matrix:
            cloud = _load_matrix_cloud(args.matrix, args.axes)
        elif args.source == "boundary":
            cloud = _subset_and_check_axes(_load_boundary(), args.axes)
        elif args.source == "pole":
            cloud = _subset_and_check_axes(_load_pole(), args.axes)
        elif args.source == "nbody":
            cloud = _subset_and_check_axes(_load_nbody(), args.axes)
        else:
            cloud = _subset_and_check_axes(_load_demo(args.seed), args.axes)

        if cloud.n_dropped > 0:
            print(f"{cloud.n_read} read, {cloud.values.shape[0]} complete, {cloud.n_dropped} dropped ({cloud.drop_reason})")

        out_dir = Path(args.out_dir)
        for view in views:
            svg_text, sidecar, cap = render_view(
                cloud, view, scale_mode=args.scale,
                command=cmd_str, commit=commit, script_sha256=script_sha,
            )
            print(cap)
            if args.no_write:
                print(json.dumps(sidecar, indent=2))
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                svg_p = out_dir / f"view_{cloud.source}_{view}.svg"
                json_p = out_dir / f"view_{cloud.source}_{view}.json"
                svg_p.write_text(svg_text, encoding="utf-8")
                json_p.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
