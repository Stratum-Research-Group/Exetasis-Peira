#!/usr/bin/env python3
"""
make_figures.py — Zero-dependency SVG figure generator from runs_v3/ CSVs.

Generates crisp vector SVGs into figures/:
  - fig1_deconfound.svg    (Pass fraction vs dt*sqrt(kappa) at cond_K=1e3 vs 1e4)
  - fig2_t_exponent.svg    (med_E vs T log-log with 95% CI, alpha=0.0132 vs 1/sqrt(T))
  - fig3_c_generalize.svg  (C = med_E / (dt*sqrt(kappa))^2 vs lambda and vs n)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"


def _svg_header(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<title>{title}</title>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #1f2937; }',
        '  .title { font-size: 15px; font-weight: 600; }',
        '  .title-lg { font-size: 44px; font-weight: 700; }',
        '  .subtitle-lg { font-size: 22px; fill: #4b5563; }',
        '  .label { font-size: 12px; }',
        '  .tick  { font-size: 11px; fill: #4b5563; }',
        '  .grid  { stroke: #e5e7eb; stroke-width: 1; }',
        '  .axis  { stroke: #374151; stroke-width: 1.2; fill: none; }',
        '  .legend { font-size: 11px; }',
        '</style>',
    ]


def make_fig1() -> None:
    src = ROOT / "runs_v3" / "A5_deconfound" / "deconfound.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    s3 = [(float(r["dt_sqrt_kappa"]), int(r["n_pass"]) / 10.0) for r in rows if float(r["kappa"]) == 1e3]
    s4 = [(float(r["dt_sqrt_kappa"]), int(r["n_pass"]) / 10.0) for r in rows if float(r["kappa"]) == 1e4]

    W, H = 680, 400
    ml, mr, mt, mb = 70, 30, 50, 60
    pw, ph = W - ml - mr, H - mt - mb

    def mapx(v: float) -> float:
        return ml + (math.log10(v) - math.log10(0.1)) / (math.log10(10.0) - math.log10(0.1)) * pw

    def mapy(v: float) -> float:
        return mt + (1.0 - v) * ph

    out = _svg_header(W, H, "Pass fraction vs dt*sqrt(kappa) at fixed kappa=1e3 and 1e4")
    out.append(f'<text x="{W/2}" y="26" text-anchor="middle" class="title">Deconfounding: Pass Fraction vs dt·√κ (T = 10, seeds 0–9)</text>')
    for yv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = mapy(yv)
        out.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" class="grid"/>')
        out.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    for xv in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        xx = mapx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" class="grid"/>')
        out.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xv:g}</text>')

    # Reference vertical lines at 0.52 and 2.0
    for xv, col, lbl in [(0.52, "#059669", "P/D ≈ 0.52"), (2.0, "#dc2626", "Verlet 2.0")]:
        xx = mapx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="{col}" stroke-width="1.2" stroke-dasharray="4,4"/>')
        out.append(f'<text x="{xx+4:.1f}" y="{mt+14}" class="tick" style="fill:{col}">{lbl}</text>')

    for pts, col, name, dy in [(s3, "#2563eb", "κ = 1e3 (cond_K = 1e3)", 0), (s4, "#ea580c", "κ = 1e4 (cond_K = 1e4)", 18)]:
        d = " ".join(f"{'M' if i==0 else 'L'} {mapx(x):.1f} {mapy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for x, y in pts:
            out.append(f'<circle cx="{mapx(x):.1f}" cy="{mapy(y):.1f}" r="3.5" fill="{col}"/>')
        lx, ly = ml + pw - 190, mt + 36 + dy
        out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{col}" stroke-width="2.2"/>')
        out.append(f'<text x="{lx+26}" y="{ly+4}" class="legend">{name}</text>')

    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" class="axis"/>')
    out.append(f'<text x="{ml+pw/2}" y="{H-18}" text-anchor="middle" class="label">dt·√κ (log scale)</text>')
    out.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2})" class="label">Pass fraction (g = 0.05)</text>')
    out.append('</svg>')
    (FIG_DIR / "fig1_deconfound.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def make_fig2() -> None:
    src = ROOT / "runs_v3" / "A5_t_exponent" / "t_exponent.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    pts = [(float(r["actual_T"]), float(r["med_E"]), float(r["med_E_ci95_lo"]), float(r["med_E_ci95_hi"])) for r in rows]

    W, H = 680, 400
    ml, mr, mt, mb = 78, 30, 50, 60
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 0.8, 125.0
    ymin, ymax = 0.015, 0.20

    def mapx(v: float) -> float:
        return ml + (math.log10(v) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) * pw

    def mapy(v: float) -> float:
        return mt + (1.0 - (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin))) * ph

    out = _svg_header(W, H, "med_E vs physical time T (dt*sqrt(kappa)=0.52)")
    out.append(f'<text x="{W/2}" y="26" text-anchor="middle" class="title">Physical-Time Invariance: med_E(T) at dt·√κ = 0.52 (100 disjoint seeds/T)</text>')
    for yv in [0.02, 0.03, 0.05, 0.1, 0.15]:
        yy = mapy(yv)
        out.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" class="grid"/>')
        out.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:g}</text>')
    for xv in [1, 3.16, 10, 31.6, 100]:
        xx = mapx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" class="grid"/>')
        out.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{xv:g}</text>')

    # 5% gate line
    yy_g = mapy(0.05)
    out.append(f'<line x1="{ml}" y1="{yy_g:.1f}" x2="{ml+pw}" y2="{yy_g:.1f}" stroke="#059669" stroke-width="1.2" stroke-dasharray="4,4"/>')
    out.append(f'<text x="{ml+6}" y="{yy_g-5:.1f}" class="tick" style="fill:#059669">gate g = 0.05</text>')

    # WLS fit line: alpha=0.0132, intercept=-3.0569
    alpha, icpt = 0.013225209101126489, -3.056879225723285
    fx1, fx2 = 1.0, 100.0
    fy1, fy2 = math.exp(alpha * math.log(fx1) + icpt), math.exp(alpha * math.log(fx2) + icpt)
    out.append(f'<line x1="{mapx(fx1):.1f}" y1="{mapy(fy1):.1f}" x2="{mapx(fx2):.1f}" y2="{mapy(fy2):.1f}" stroke="#2563eb" stroke-width="2"/>')

    # Reference alpha=0.5 (sqrt(T) growth) anchored at T=1 med_E
    r0 = pts[0][1]
    rx_end = 16.0
    ry_end = r0 * math.sqrt(rx_end / 1.0)
    out.append(f'<line x1="{mapx(1.0):.1f}" y1="{mapy(r0):.1f}" x2="{mapx(rx_end):.1f}" y2="{mapy(ry_end):.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>')
    out.append(f'<text x="{mapx(rx_end)+4:.1f}" y="{mapy(ry_end)+4:.1f}" class="tick" style="fill:#dc2626">T^0.5 ref</text>')

    for T, med, lo, hi in pts:
        xx = mapx(T)
        out.append(f'<line x1="{xx:.1f}" y1="{mapy(lo):.1f}" x2="{xx:.1f}" y2="{mapy(hi):.1f}" stroke="#1f2937" stroke-width="1.5"/>')
        out.append(f'<line x1="{xx-5:.1f}" y1="{mapy(lo):.1f}" x2="{xx+5:.1f}" y2="{mapy(lo):.1f}" stroke="#1f2937" stroke-width="1.5"/>')
        out.append(f'<line x1="{xx-5:.1f}" y1="{mapy(hi):.1f}" x2="{xx+5:.1f}" y2="{mapy(hi):.1f}" stroke="#1f2937" stroke-width="1.5"/>')
        out.append(f'<circle cx="{xx:.1f}" cy="{mapy(med):.1f}" r="4.5" fill="#2563eb"/>')

    out.append(f'<text x="{ml+pw-250}" y="{mt+24}" class="legend" style="fill:#2563eb">WLS fit: α = 0.0132 ± 0.0156 (rescaled)</text>')
    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" class="axis"/>')
    out.append(f'<text x="{ml+pw/2}" y="{H-18}" text-anchor="middle" class="label">Physical integration time T (log scale)</text>')
    out.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2})" class="label">med_E (max rel energy err, log scale)</text>')
    out.append('</svg>')
    (FIG_DIR / "fig2_t_exponent.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def make_fig3() -> None:
    src = ROOT / "runs_v3" / "A5_c_generalize" / "c_generalize.csv"
    if not src.is_file():
        return
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    lam_rows = [r for r in rows if r["sweep"] == "lambda_sweep"]
    n_rows = [r for r in rows if r["sweep"] == "n_sweep" and int(r["n"]) != 2]

    W, H = 760, 340
    out = _svg_header(W, H, "Generalization of C = med_E / (dt*sqrt(kappa))^2 across lambda and n")
    out.append(f'<text x="{W/2}" y="26" text-anchor="middle" class="title">Coefficient C = med_E / (dt·√κ)² Across λ and n (dt·√κ = 0.25, T = 10, 30 seeds)</text>')

    def _panel(panel_rows, x_key: str, x_lbl: str, x0: int, pw: int) -> None:
        mt, ph = 52, 228
        cs = [float(r["C"]) for r in panel_rows] + [float(r["C_ci95_lo"]) for r in panel_rows] + [float(r["C_ci95_hi"]) for r in panel_rows]
        ymin = 0.0
        ymax = max(0.30, max(cs) * 1.15)
        npts = len(panel_rows)

        def mapx(i: int) -> float:
            return x0 + (i + 0.5) / npts * pw

        def mapy(v: float) -> float:
            return mt + (1.0 - (v - ymin) / (ymax - ymin)) * ph

        steps = 4
        for k in range(steps + 1):
            yv = ymin + (ymax - ymin) * k / steps
            yy = mapy(yv)
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" class="grid"/>')
            out.append(f'<text x="{x0-6}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
        for i, r in enumerate(panel_rows):
            xx = mapx(i)
            c, lo, hi = float(r["C"]), float(r["C_ci95_lo"]), float(r["C_ci95_hi"])
            out.append(f'<line x1="{xx:.1f}" y1="{mapy(lo):.1f}" x2="{xx:.1f}" y2="{mapy(hi):.1f}" stroke="#1f2937" stroke-width="1.5"/>')
            out.append(f'<circle cx="{xx:.1f}" cy="{mapy(c):.1f}" r="4.5" fill="#2563eb"/>')
            out.append(f'<text x="{xx:.1f}" y="{mt+ph+18}" text-anchor="middle" class="tick">{float(r[x_key]):g}</text>')
        out.append(f'<rect x="{x0}" y="{mt}" width="{pw}" height="{ph}" class="axis"/>')
        out.append(f'<text x="{x0+pw/2}" y="{H-18}" text-anchor="middle" class="label">{x_lbl}</text>')

    _panel(lam_rows, "lam", "Quartic coupling λ (fixed n = 6)", 62, 300)
    _panel(n_rows, "n", "Oscillator count n (fixed λ = 1.0; n = 2 excluded, κ ≪ 1000)", 430, 300)
    out.append(f'<text x="18" y="166" text-anchor="middle" transform="rotate(-90 18 166)" class="label">C = med_E / (dt·√κ)²</text>')
    out.append('</svg>')
    (FIG_DIR / "fig3_c_generalize.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated figures:", sorted(p.name for p in FIG_DIR.glob("*.svg")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
