#!/usr/bin/env python3
"""
Generate 7 distinct, precision Exetasis Peira logos matching the exact dimensions,
typography, layout, and studio line-art aesthetic of dioptra_logo.jpg (1376x768).

Project: Exetasis Peira — Structure-preservation validation harness, arbitrary-generator
Cayley instrument, and static 3D/4D/6D point-cloud viewers for the Symplectic Cayley Clutch.
Greek: ἐξέτασις (exetasis: close examination / scrutiny) + πεῖρα (peira: trial / empirical test).

Concepts:
  01 - Cayley Mobius Map Cay(S) = (I - S/2)^-1 (I + S/2) & -1 Pole Guard
  02 - Symplectic Cayley Clutch (Engaged Dual-Rotor Phase-Space Coupling)
  03 - Nested Dimensional Clutch Tower (64 -> 24 -> 8 -> 4 Subspace Cascade)
  04 - Stationary P / D / F Usability Regime & Stormer-Verlet Limit Caliper
  05 - Palindromic Time-Reversal & Symplectic Area Invariance (omega(x,y) = const)
  06 - Defective Jordan-Block Rational Resolvent (Eigenbasis-Free Stability)
  07 - 6D -> 3D Isometric Point-Cloud Projection & Pairwise Distance Reticle
"""

import math
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Exact reference dimensions from /home/akarta/Projects/dioptra/assets/dioptra_logo.jpg
WIDTH = 1376
HEIGHT = 768
SCALE = 4  # 4x supersampling for ultra-crisp anti-aliased line art and typography
W_S = WIDTH * SCALE
H_S = HEIGHT * SCALE

# Studio paper off-white palette matching dioptra_logo.jpg
BG_FILL_RGBA = (232, 232, 230, 255)
INK = (0, 0, 0, 255)

# Exact 1x layout anchors matched to dioptra_logo.jpg:
# - Vertical divider at x=632, y=185..582
# - Single-line bold title 'Exetasis Peira' (sz=96, x=688..1304, 72px right margin)
# - Three-line subtitle 'Stratum' / 'Research' / 'Group' at y=336, 411, 486 (exact match to Dioptra)
DIVIDER_X = 632
DIVIDER_TOP = 185
DIVIDER_BOT = 582
DIVIDER_WIDTH = 9

TEXT_X = 688
TITLE_Y = 204
SUB_X = 690
SUB_Y1 = 336
SUB_Y2 = 411
SUB_Y3 = 486

EMBLEM_CX = 380
EMBLEM_CY = 384

ADWAITA_FONT = "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf"
FALLBACK_BOLD = "/usr/share/fonts/gsfonts/NimbusSans-Bold.otf"
FALLBACK_REG = "/usr/share/fonts/gsfonts/NimbusSans-Regular.otf"


def load_fonts(scale: int):
    """Load geometric grotesque fonts matching dioptra_logo.jpg."""
    if os.path.exists(ADWAITA_FONT):
        font_title = ImageFont.truetype(ADWAITA_FONT, int(96 * scale))
        font_title.set_variation_by_axes([32, 740])  # Bold geometric display weight
        font_sub = ImageFont.truetype(ADWAITA_FONT, int(84 * scale))
        font_sub.set_variation_by_axes([32, 520])    # Medium subtitle weight
    else:
        font_title = ImageFont.truetype(FALLBACK_BOLD, int(96 * scale))
        font_sub = ImageFont.truetype(FALLBACK_REG, int(84 * scale))
    return font_title, font_sub


def create_studio_background(w: int, h: int, seed: int = 108) -> Image.Image:
    """Generate subtle studio paper off-white background matching dioptra_logo.jpg."""
    rng = np.random.default_rng(seed)
    y_grad = np.linspace(232.2, 230.8, h)[:, None]
    x_grad = np.linspace(231.8, 231.0, w)[None, :]
    base_luma = (y_grad + x_grad) / 2.0

    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = base_luma
    bg[:, :, 1] = base_luma
    bg[:, :, 2] = base_luma - 1.0

    noise = rng.normal(0.0, 1.15, size=(h, w, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(bg)


def render_base_template(draw: ImageDraw.ImageDraw, scale: int = SCALE) -> None:
    """Render the vertical divider bar and right-hand typography stack."""
    div_x = DIVIDER_X * scale
    div_w = DIVIDER_WIDTH * scale
    y0 = DIVIDER_TOP * scale
    y1 = DIVIDER_BOT * scale
    draw.rectangle([div_x - div_w // 2, y0, div_x + div_w // 2, y1], fill=INK)

    font_title, font_sub = load_fonts(scale)

    # Project Name: Exetasis Peira
    draw.text((int(TEXT_X * scale), int(TITLE_Y * scale)), "Exetasis Peira", font=font_title, fill=INK)

    # Research Group Subtitle: Stratum Research Group
    draw.text((int(SUB_X * scale), int(SUB_Y1 * scale)), "Stratum", font=font_sub, fill=INK)
    draw.text((int(SUB_X * scale), int(SUB_Y2 * scale)), "Research", font=font_sub, fill=INK)
    draw.text((int(SUB_X * scale), int(SUB_Y3 * scale)), "Group", font=font_sub, fill=INK)


# ---------------------------------------------------------------------------
# GEOMETRY HELPERS (4x supersampled vector primitives)
# ---------------------------------------------------------------------------

def draw_thick_line(draw: ImageDraw.ImageDraw, p0, p1, width: float) -> None:
    w = max(1, int(round(width)))
    draw.line([p0, p1], fill=INK, width=w)
    r = w / 2.0
    for px, py in (p0, p1):
        draw.ellipse([px - r, py - r, px + r, py + r], fill=INK)


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, width: float, dash_len: float, gap_len: float) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        q0 = (p0[0] + ux * pos, p0[1] + uy * pos)
        q1 = (p0[0] + ux * end, p0[1] + uy * end)
        draw_thick_line(draw, q0, q1, width)
        pos += dash_len + gap_len


def draw_chevron(draw: ImageDraw.ImageDraw, pos, angle_rad: float, size: float, width: float) -> None:
    tip_x = pos[0] + math.cos(angle_rad) * (size * 0.55)
    tip_y = pos[1] + math.sin(angle_rad) * (size * 0.55)
    spread = math.radians(32)
    for sign in (-1, 1):
        back_ang = angle_rad + math.pi + sign * spread
        bx = tip_x + math.cos(back_ang) * size
        by = tip_y + math.sin(back_ang) * size
        draw_thick_line(draw, (bx, by), (tip_x, tip_y), width)


def draw_node(draw: ImageDraw.ImageDraw, pt, radius: float, filled: bool = True, stroke: float = 0.0) -> None:
    x, y = pt
    if filled:
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=INK)
    else:
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill=BG_FILL_RGBA, outline=INK, width=max(1, int(round(stroke))))


def draw_polyline(draw: ImageDraw.ImageDraw, pts, width: float) -> None:
    for i in range(len(pts) - 1):
        draw_thick_line(draw, pts[i], pts[i + 1], width)


# ---------------------------------------------------------------------------
# 7 EMBLEM CONCEPTS FOR EXETASIS PEIRA
# ---------------------------------------------------------------------------

def draw_concept_01_cayley_mobius_pole(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 01: Cayley Conformal Map Cay(S) = (I - S/2)^-1 (I + S/2) & -1 Pole Guard.
    Imaginary skew-eigenvalue axis mapped bijectively onto the unitary/orthogonal
    unit circle |z| = 1 via stereographic Cayley projection from the guarded -1 pole
    (G_pole_guard: d(-1) >= 1e-3).
    """
    r = 144 * s
    ccx = cx + 16 * s  # shift circle slightly right to balance tangent imaginary axis

    # Clip conformal Apollonian / Mobius circles inside the unit disk
    mob_layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    mdraw = ImageDraw.Draw(mob_layer)

    # Real & imaginary axes inside unit disk
    draw_thick_line(mdraw, (ccx - r, cy), (ccx + r, cy), 5.5 * s)
    draw_dashed_line(mdraw, (ccx, cy - r), (ccx, cy + r), 4.8 * s, 11 * s, 10 * s)

    # Cayley coaxial circles passing through z = -1 and z = +1 (constant Re(S) / Im(S) contours)
    for offset_y in (75 * s, 165 * s):
        R_arc = math.hypot(r, offset_y)
        for sign in (-1, 1):
            yc = cy + sign * offset_y
            mdraw.ellipse([ccx - R_arc, yc - R_arc, ccx + R_arc, yc + R_arc],
                          outline=INK, width=int(5.2 * s))

    mask = Image.new("L", overlay.size, 0)
    ImageDraw.Draw(mask).ellipse([ccx - r + 2 * s, cy - r + 2 * s, ccx + r - 2 * s, cy + r - 2 * s], fill=255)
    overlay.paste(mob_layer, (0, 0), mask)

    draw = ImageDraw.Draw(overlay)

    # Vertical skew-generator tangent axis Re(S) = 0 on the left of the unit circle (or at x = ccx - r - 34)
    x_im = ccx - r - 34 * s
    draw_thick_line(draw, (x_im, cy - 156 * s), (x_im, cy + 156 * s), 7.5 * s)

    # Outer symplectic/orthogonal unit norm circle |Cay(S)| = 1
    draw.ellipse([ccx - r, cy - r, ccx + r, cy + r], outline=INK, width=int(10.0 * s))

    # Stereographic Cayley projection rays from pole z = -1 (ccx - r, cy) through imaginary axis onto unit circle
    pole = (ccx - r, cy)
    ident = (ccx + r, cy)
    for deg in (-52, 52):
        rad = math.radians(deg)
        pt_circ = (ccx + r * math.cos(rad), cy + r * math.sin(rad))
        draw_thick_line(draw, pole, pt_circ, 7.0 * s)
        draw_node(draw, pt_circ, 10.5 * s, filled=True)

    # Source generator eigenvalues on the imaginary axis
    for sy in (-112 * s, 0, 112 * s):
        draw_node(draw, (x_im, cy + sy), 9.0 * s, filled=True)
    draw_dashed_line(draw, (x_im, cy - 112 * s), pole, 4.8 * s, 10 * s, 9 * s)
    draw_dashed_line(draw, (x_im, cy + 112 * s), pole, 4.8 * s, 10 * s, 9 * s)

    # Identity z = +1 node (dt -> 0)
    draw_node(draw, ident, 11.5 * s, filled=True)

    # Guarded -1 pole exclusion annulus (G_pole_guard: d(-1) >= 1e-3)
    draw_node(draw, pole, 21 * s, filled=False, stroke=7.5 * s)
    # Crisp X / crosshair exclusion mark inside -1 pole guard
    d_x = 7.5 * s
    draw_thick_line(draw, (pole[0] - d_x, pole[1] - d_x), (pole[0] + d_x, pole[1] + d_x), 5.0 * s)
    draw_thick_line(draw, (pole[0] - d_x, pole[1] + d_x), (pole[0] + d_x, pole[1] - d_x), 5.0 * s)


def draw_concept_02_symplectic_clutch(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 02: The Symplectic Cayley Clutch.
    Precision mechanical/geometric frictionless phase-space clutch: outer stator ring
    and inner rotor ring coupled across 6 engaged symplectic dog-clutch teeth, locking
    canonical (q, p) norm and symplectic 2-form without dissipation.
    """
    draw = ImageDraw.Draw(overlay)
    r_outer = 158 * s
    r_gap_out = 118 * s
    r_gap_in = 84 * s
    r_hub = 38 * s

    # Outer stator housing ring & inner clutch rotor ring
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=INK, width=int(10.5 * s))
    draw.ellipse([cx - r_gap_out, cy - r_gap_out, cx + r_gap_out, cy + r_gap_out], outline=INK, width=int(6.5 * s))
    draw.ellipse([cx - r_gap_in, cy - r_gap_in, cx + r_gap_in, cy + r_gap_in], outline=INK, width=int(7.5 * s))

    # 6 engaged radial clutch splines / coupling jaws bridging stator and rotor
    for k in range(6):
        ang_c = math.radians(k * 60.0 - 90.0)
        half_span = math.radians(11.0)
        for sign in (-1, 1):
            a = ang_c + sign * half_span
            p0 = (cx + r_gap_in * math.cos(a), cy + r_gap_in * math.sin(a))
            p1 = (cx + r_gap_out * math.cos(a), cy + r_gap_out * math.sin(a))
            draw_thick_line(draw, p0, p1, 7.0 * s)
        # Engagement lock pin in the middle of each clutch spline
        rm = (r_gap_in + r_gap_out) / 2.0
        pm = (cx + rm * math.cos(ang_c), cy + rm * math.sin(ang_c))
        draw_node(draw, pm, 7.5 * s, filled=(k % 2 == 0), stroke=4.8 * s)

    # 3 heavy Y-drive spokes from inner rotor to central drive shaft
    for k in range(3):
        ang = math.radians(k * 120.0 - 30.0)
        p0 = (cx + r_hub * math.cos(ang), cy + r_hub * math.sin(ang))
        p1 = (cx + r_gap_in * math.cos(ang), cy + r_gap_in * math.sin(ang))
        draw_thick_line(draw, p0, p1, 9.5 * s)

    # Counter-balanced rotational phase arrows on outer flange (palindromic / reversible torque)
    for start_d, tip_d, dir_sgn in [(202, 248, 1), (22, 68, 1)]:
        r_arc = (r_gap_out + r_outer) / 2.0
        draw.arc([cx - r_arc, cy - r_arc, cx + r_arc, cy + r_arc],
                 start=start_d, end=tip_d, fill=INK, width=int(5.5 * s))
        ta = math.radians(tip_d)
        draw_chevron(draw, (cx + r_arc * math.cos(ta), cy + r_arc * math.sin(ta)),
                     ta + dir_sgn * math.pi / 2, 13 * s, 5.5 * s)

    # Central symplectic shaft bullseye
    draw_node(draw, (cx, cy), r_hub, filled=False, stroke=8.5 * s)
    draw_node(draw, (cx, cy), 13 * s, filled=True)


def draw_concept_03_dimensional_clutch_tower(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 03: NestedDimensionalClutchTower (64 -> 24 -> 8 -> 4).
    Four nested concentric polygonal/square symplectic phase frames descending in
    dimension (64 -> 24 -> 8 -> 4) with norm-preserving orthogonal coupling struts
    (max_norm_drift = 1.776e-15).
    """
    draw = ImageDraw.Draw(overlay)

    # 4 nested rotated squares / octagons representing the 64 -> 24 -> 8 -> 4 dimension chain
    radii = [156 * s, 114 * s, 76 * s, 40 * s]
    rotations = [0.0, 45.0, 0.0, 45.0]
    widths = [9.5 * s, 7.5 * s, 7.0 * s, 6.5 * s]

    rings = []
    for r, rot in zip(radii, rotations):
        pts = []
        for i in range(4):
            ang = math.radians(45.0 + rot + i * 90.0)
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        rings.append(pts)

    # Coupling struts linking vertices of level l to midpoints/vertices of level l+1
    for lvl in range(3):
        outer_r = rings[lvl]
        inner_r = rings[lvl + 1]
        for i in range(4):
            draw_thick_line(draw, inner_r[i], outer_r[i], 5.0 * s)
            draw_thick_line(draw, inner_r[i], outer_r[(i + 1) % 4], 5.0 * s)

    # Draw the 4 dimensional shells
    for pts, w in zip(rings, widths):
        for i in range(4):
            draw_thick_line(draw, pts[i], pts[(i + 1) % 4], w)

    # Vertex nodes marking dimensional projections
    for pt in rings[0]:
        draw_node(draw, pt, 10.5 * s, filled=True)
    for pt in rings[1]:
        draw_node(draw, pt, 9.0 * s, filled=False, stroke=5.5 * s)
    for pt in rings[2]:
        draw_node(draw, pt, 7.5 * s, filled=True)

    # Core D=4 symplectic invariant nucleus
    draw_node(draw, (cx, cy), 12 * s, filled=True)


def draw_concept_04_stationary_regime_caliper(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 04: Stationary P / D / F Usability Boundary & Stormer-Verlet Limit Caliper.
    Metrological phase-regime instrument showing the time-invariant P/D usability
    contour at dt*sqrt(kappa) = 0.52 (secular exponent alpha = 0.0132 ~= 0 across two
    decades of T, ruling out sqrt(T) drift at 23.4 sigma) and the Stormer-Verlet D/F
    stability wall at dt*sqrt(kappa) = 2.0.
    """
    draw = ImageDraw.Draw(overlay)
    half = 148 * s
    left, right = cx - half, cx + half
    top, bot = cy - half, cy + half

    # Outer precision verification instrument frame
    draw.rounded_rectangle([left, top, right, bot], radius=int(18 * s), outline=INK, width=int(9.5 * s))

    # Log-T horizontal axis ticks along bottom (T in [1, 100])
    x_fracs = [0.16, 0.35, 0.54, 0.73, 0.88]
    for xf in x_fracs:
        tx = left + (right - left) * xf
        draw_thick_line(draw, (tx, bot - 15 * s), (tx, bot), 5.5 * s)

    # Upper Stormer-Verlet D -> F stability limit at dt*sqrt(kappa) = 2.0
    y_df = top + 64 * s
    draw_thick_line(draw, (left + 14 * s, y_df), (right - 14 * s, y_df), 6.5 * s)

    # Rejected sqrt(T) diffusive hypothesis curve (alpha = 0.5 sloped dashed reference)
    draw_dashed_line(draw, (left + 28 * s, cy + 54 * s), (right - 24 * s, top + 78 * s), 4.8 * s, 11 * s, 10 * s)

    # Stationary 50/50 P/D usability contour (alpha = 0.0132 ~= 0, flat across 2 decades of T!)
    y_pd = cy + 36 * s
    draw_thick_line(draw, (left, y_pd), (right - 14 * s, y_pd), 9.5 * s)

    # 5 measured 500-seed T-exponent checkpoints (C = 0.1801 +/- 0.0089) with tight bootstrap error bars
    jitters = [-3 * s, 4 * s, -1 * s, -4 * s, 3 * s]
    for xf, jit in zip(x_fracs, jitters):
        px = left + (right - left) * xf
        py = y_pd + jit
        err = 18 * s
        draw_thick_line(draw, (px, py - err), (px, py + err), 5.2 * s)
        draw_thick_line(draw, (px - 7 * s, py - err), (px + 7 * s, py - err), 4.8 * s)
        draw_thick_line(draw, (px - 7 * s, py + err), (px + 7 * s, py + err), 4.8 * s)
        draw_node(draw, (px, py), 9.5 * s, filled=True)

    # Left axis anchor bullseye at dt*sqrt(kappa) = 0.52
    draw_node(draw, (left, y_pd), 15.5 * s, filled=False, stroke=7.0 * s)
    draw_node(draw, (left, y_pd), 6.0 * s, filled=True)

    # Upper D->F bisection marker node on left wall
    draw_node(draw, (left, y_df), 10.5 * s, filled=False, stroke=6.0 * s)


def draw_concept_05_palindromic_symplectic_form(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 05: Palindromic Time-Reversal & Symplectic Area Invariance.
    An initial phase-space parallelogram cell mapped forward (+dt) and palindromically
    reversed (-dt) along a Hamiltonian flow annulus, preserving exact oriented symplectic
    2-form area omega = dq ^ dp (Gate G3 / G_symp / G_neg_flipped_dt).
    """
    draw = ImageDraw.Draw(overlay)
    r_flow = 128 * s

    # Outer & inner Hamiltonian energy level contours (dashed invariant tori)
    draw.arc([cx - 154 * s, cy - 154 * s, cx + 154 * s, cy + 154 * s],
             start=205, end=335, fill=INK, width=int(6.0 * s))
    draw.arc([cx - 154 * s, cy - 154 * s, cx + 154 * s, cy + 154 * s],
             start=25, end=155, fill=INK, width=int(6.0 * s))
    draw.arc([cx - 88 * s, cy - 88 * s, cx + 88 * s, cy + 88 * s],
             start=205, end=335, fill=INK, width=int(5.0 * s))
    draw.arc([cx - 88 * s, cy - 88 * s, cx + 88 * s, cy + 88 * s],
             start=25, end=155, fill=INK, width=int(5.0 * s))

    # Forward (+dt) and backward (-dt) palindromic flow arrows
    for deg, tang_sgn in [(270, 1), (90, 1)]:
        rad = math.radians(deg)
        draw_chevron(draw, (cx + 154 * s * math.cos(rad), cy + 154 * s * math.sin(rad)),
                     rad + tang_sgn * math.pi / 2, 18 * s, 6.8 * s)
    for deg in (270, 90):
        rad = math.radians(deg)
        draw_chevron(draw, (cx + 88 * s * math.cos(rad), cy + 88 * s * math.sin(rad)),
                     rad - math.pi / 2, 15 * s, 5.8 * s)

    # Left upright phase-space cell A_0 (square/rhombus of area omega_0)
    lx = cx - 122 * s
    cell_l = [
        (lx, cy - 42 * s),
        (lx + 36 * s, cy),
        (lx, cy + 42 * s),
        (lx - 36 * s, cy),
    ]
    # Right sheared symplectic image cell A_1 = Cay(dt*Omega)(A_0) of identical area!
    rx = cx + 122 * s
    cell_r = [
        (rx + 24 * s, cy - 54 * s),
        (rx + 46 * s, cy + 12 * s),
        (rx - 24 * s, cy + 54 * s),
        (rx - 46 * s, cy - 12 * s),
    ]

    for cell in (cell_l, cell_r):
        draw.polygon(cell, fill=BG_FILL_RGBA)
        for i in range(4):
            draw_thick_line(draw, cell[i], cell[(i + 1) % 4], 8.5 * s)
        for i, pt in enumerate(cell):
            draw_node(draw, pt, 8.5 * s, filled=(i % 2 == 0), stroke=5.2 * s)

    # Central symplectic origin & palindromic symmetry axis
    draw_dashed_line(draw, (cx, cy - 58 * s), (cx, cy + 58 * s), 4.8 * s, 10 * s, 9 * s)
    draw_node(draw, (cx, cy), 17 * s, filled=False, stroke=7.0 * s)
    draw_node(draw, (cx, cy), 6.5 * s, filled=True)


def draw_concept_06_defective_jordan_resolvent(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 06: Eigenbasis-Free Defective Jordan-Block Stability.
    A 4x4 nilpotent/defective Jordan superdiagonal staircase (cond(eigvecs) ~ 3.24e+33,
    where diagonalization catastrophically fails) cleanly enclosed and inverted by the
    smooth rational Cayley resolvent ring (I - dt/2 * Omega)^-1 (residual 1.11e-16).
    """
    draw = ImageDraw.Draw(overlay)
    r_ring = 156 * s

    # Outer smooth rational resolvent ring (eigenbasis-free contour / matrix inverse)
    draw.ellipse([cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring], outline=INK, width=int(10.0 * s))

    # Interior 4x4 Jordan block matrix grid: 4 diagonal nodes + 3 superdiagonal coupling links
    span = 156 * s
    x0 = cx - span / 2.0
    y0 = cy - span / 2.0
    step = span / 3.0

    # Faint dashed matrix alignment grid
    for i in range(4):
        gx = x0 + i * step
        gy = y0 + i * step
        draw_dashed_line(draw, (x0, gy), (x0 + span, gy), 3.8 * s, 8 * s, 9 * s)
        draw_dashed_line(draw, (gx, y0), (gx, y0 + span), 3.8 * s, 8 * s, 9 * s)

    # Main diagonal trace line
    diag_pts = [(x0 + i * step, y0 + i * step) for i in range(4)]
    draw_thick_line(draw, diag_pts[0], diag_pts[-1], 6.5 * s)

    # Superdiagonal defective Jordan chain: (i, i) -> (i, i+1) -> (i+1, i+1) staircase!
    super_pts = [(x0 + (i + 1) * step, y0 + i * step) for i in range(3)]
    for i in range(3):
        # Horizontal off-diagonal 1-entry coupling
        draw_thick_line(draw, diag_pts[i], super_pts[i], 9.5 * s)
        # Vertical drop onto next diagonal state
        draw_thick_line(draw, super_pts[i], diag_pts[i + 1], 9.5 * s)

    # Diagonal eigenvalue nodes (hollow rings = repeated defective eigenvalue lambda)
    for pt in diag_pts:
        draw_node(draw, pt, 13.0 * s, filled=False, stroke=6.8 * s)
        draw_node(draw, pt, 4.8 * s, filled=True)

    # Superdiagonal 1-coupling nodes (solid black)
    for pt in super_pts:
        draw_node(draw, pt, 10.5 * s, filled=True)


def draw_concept_07_6d_viewer_optical_prism(overlay: Image.Image, cx: float, cy: float, s: int) -> None:
    """
    Concept 07: 6D Point-Cloud Isometric Projection & Scrutiny Lens (Exetasis).
    Direct sibling homage to Dioptra's optical cone: a 6-axis hyper-coordinate star
    projecting faithfully onto an isometric 3D/4D/6D viewer plane with retained
    pairwise distance chords (r = 1.000 in 6D view).
    """
    draw = ImageDraw.Draw(overlay)

    # Left 6-axis hyper-coordinate star hub (representing 6D parameter/invariant space)
    hub = (cx - 122 * s, cy)
    r_star = 58 * s
    star_tips = []
    for k in range(6):
        ang = math.radians(k * 60.0 - 90.0)
        tip = (hub[0] + r_star * math.cos(ang), hub[1] + r_star * math.sin(ang))
        star_tips.append(tip)
        draw_thick_line(draw, hub, tip, 6.5 * s)
        draw_node(draw, tip, 7.5 * s, filled=True)
    draw_node(draw, hub, 14 * s, filled=False, stroke=6.8 * s)
    draw_node(draw, hub, 5.5 * s, filled=True)

    # Right isometric viewer projection plane (tilted parallelogram / hexagon viewport)
    vx = cx + 96 * s
    vw = 54 * s
    vh = 136 * s
    plane = [
        (vx - vw, cy - vh + 24 * s),
        (vx + vw, cy - vh - 24 * s),
        (vx + vw, cy + vh - 24 * s),
        (vx - vw, cy + vh + 24 * s),
    ]

    # Projection rays fanning from left 6D star to right viewer plane (Dioptra optical lineage!)
    ray_targets = [
        (vx + 6 * s,  cy - 86 * s),
        (vx - 22 * s, cy - 18 * s),
        (vx + 24 * s, cy + 22 * s),
        (vx - 8 * s,  cy + 88 * s),
    ]
    ray_sources = [star_tips[0], star_tips[1], star_tips[2], star_tips[3]]
    for rs, rt in zip(ray_sources, ray_targets):
        draw_dashed_line(draw, rs, rt, 4.8 * s, 12 * s, 10 * s)

    # Draw outer projection cone rails solid (top and bottom optical envelope, just like Dioptra)
    draw_thick_line(draw, star_tips[0], plane[1], 7.5 * s)
    draw_thick_line(draw, star_tips[3], plane[3], 7.5 * s)

    # Knock out & outline the isometric viewer plane
    draw.polygon(plane, fill=BG_FILL_RGBA)
    for i in range(4):
        draw_thick_line(draw, plane[i], plane[(i + 1) % 4], 8.5 * s)

    # Retained pairwise distance graph inside the viewer plane (r = 1.000 metric preservation)
    draw_polyline(draw, [ray_targets[0], ray_targets[1], ray_targets[2], ray_targets[3]], 6.5 * s)
    draw_thick_line(draw, ray_targets[0], ray_targets[2], 5.0 * s)
    draw_thick_line(draw, ray_targets[1], ray_targets[3], 5.0 * s)

    # Multi-channel encoded point-cloud glyphs (size + ring/fill encoding 4th/5th/6th dimensions)
    draw_node(draw, ray_targets[0], 11.5 * s, filled=False, stroke=6.0 * s)
    draw_node(draw, ray_targets[1], 9.5 * s, filled=True)
    draw_node(draw, ray_targets[2], 13.0 * s, filled=False, stroke=6.5 * s)
    draw_node(draw, ray_targets[2], 4.8 * s, filled=True)
    draw_node(draw, ray_targets[3], 9.5 * s, filled=True)


CONCEPTS = [
    {
        "id": "ep_logo_01_cayley_mobius_pole",
        "title": "Cayley Conformal Map & -1 Pole Exclusion Guard",
        "desc": "Stereographic Cayley transform Cay(S) = (I - S/2)^-1 (I + S/2) mapping the skew axis onto |z|=1 with guarded -1 pole",
        "draw_fn": draw_concept_01_cayley_mobius_pole,
    },
    {
        "id": "ep_logo_02_symplectic_clutch",
        "title": "The Symplectic Cayley Clutch (Engaged Phase-Space Rotor)",
        "desc": "Six-spline mechanical/geometric symplectic dog-clutch locking stator and rotor phase norms without dissipation",
        "draw_fn": draw_concept_02_symplectic_clutch,
    },
    {
        "id": "ep_logo_03_dimensional_clutch_tower",
        "title": "Nested Dimensional Clutch Tower (64 -> 24 -> 8 -> 4)",
        "desc": "Four nested concentric phase-space shells coupled across the 64 -> 24 -> 8 -> 4 subspace cascade",
        "draw_fn": draw_concept_03_dimensional_clutch_tower,
    },
    {
        "id": "ep_logo_04_stationary_regime_caliper",
        "title": "Stationary P/D/F Usability Horizon & Stormer-Verlet Limit",
        "desc": "Time-invariant dt*sqrt(kappa)=0.52 contour (alpha ~= 0 vs rejected sqrt(T) drift) below the dt*sqrt(kappa)=2.0 wall",
        "draw_fn": draw_concept_04_stationary_regime_caliper,
    },
    {
        "id": "ep_logo_05_palindromic_symplectic_form",
        "title": "Palindromic Time-Reversal & Symplectic Area Invariance",
        "desc": "Hamiltonian flow annulus carrying an upright phase cell into an equal-area sheared cell under +dt / -dt reversibility",
        "draw_fn": draw_concept_05_palindromic_symplectic_form,
    },
    {
        "id": "ep_logo_06_defective_jordan_resolvent",
        "title": "Eigenbasis-Free Defective Jordan-Block Resolvent",
        "desc": "4x4 superdiagonal defective Jordan staircase cleanly inverted inside a smooth rational Cayley resolvent ring",
        "draw_fn": draw_concept_06_defective_jordan_resolvent,
    },
    {
        "id": "ep_logo_07_6d_viewer_optical_prism",
        "title": "6D -> 3D Point-Cloud Scrutiny Cone (Dioptra Optical Lineage)",
        "desc": "Six-axis invariant star projecting onto an isometric point-cloud viewport with preserved pairwise distances",
        "draw_fn": draw_concept_07_6d_viewer_optical_prism,
    },
]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "assets" / "logos"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Building 7 Exetasis Peira logos at {WIDTH}x{HEIGHT} ({SCALE}x supersampled to {W_S}x{H_S})...")
    base_bg = create_studio_background(WIDTH, HEIGHT, seed=108)

    for idx, concept in enumerate(CONCEPTS, start=1):
        print(f"[{idx}/7] Rendering {concept['id']}: {concept['title']}...")
        overlay = Image.new("RGBA", (W_S, H_S), (0, 0, 0, 0))

        # 1. Render Left Emblem
        concept["draw_fn"](overlay, EMBLEM_CX * SCALE, EMBLEM_CY * SCALE, SCALE)

        # 2. Render Vertical Divider + Right Typography
        draw_overlay = ImageDraw.Draw(overlay)
        render_base_template(draw_overlay, scale=SCALE)

        # 3. Downsample with Lanczos anti-aliasing
        overlay_1x = overlay.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

        # 4. Composite onto warm studio paper background
        composite = base_bg.copy()
        composite.paste(overlay_1x, (0, 0), overlay_1x)

        jpg_path = out_dir / f"{concept['id']}.jpg"
        png_path = out_dir / f"{concept['id']}.png"
        composite.save(jpg_path, quality=98, subsampling=0)
        composite.save(png_path)
        print(f"      -> Saved {jpg_path} & {png_path}")

        # Concept 07 (6D -> 3D Point-Cloud Scrutiny Cone) is the canonical project logo
        if concept["id"] == "ep_logo_07_6d_viewer_optical_prism":
            main_jpg = repo_root / "assets" / "exetasis_peira_logo.jpg"
            main_png = repo_root / "assets" / "exetasis_peira_logo.png"
            composite.save(main_jpg, quality=98, subsampling=0)
            composite.save(main_png)
            print(f"      -> Promoted primary logo to {main_jpg} & {main_png}")

    print("[+] All 7 Exetasis Peira logos rendered successfully.")


if __name__ == "__main__":
    main()
