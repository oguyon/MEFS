#!/usr/bin/env python3
"""Build visual-rich HWO26-style slide deck report for monochromatic 4QPM + MEFS.

Generates 7 high-DPI scientific figures tailored for 16:9 presentation slides and
assembles a 9-slide PowerPoint deck matching the visual design language of
MEFS_HWO26 (Part 1), ready for upload to Google Drive as native Google Slides.
"""

from __future__ import annotations

import json
import math
from math import comb
from pathlib import Path
import sys
import time

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import mefs_4qpm_sim as sim  # noqa: E402

# -----------------------------------------------------------------------------
# HWO26 Visual Design System (matching MEFS_HWO26 Part 1)
# -----------------------------------------------------------------------------
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x25, 0x63, 0xEB)
CRIMSON = RGBColor(0xC8, 0x3E, 0x2B)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MID = RGBColor(0x47, 0x55, 0x69)
SLATE_MUTED = RGBColor(0x94, 0xA3, 0xB8)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
BG_SLATE = RGBColor(0xF8, 0xFA, 0xFC)
BG_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
BORDER_BLUE = RGBColor(0x93, 0xC5, 0xFD)
BG_RED = RGBColor(0xFE, 0xF2, 0xF2)
BORDER_RED = RGBColor(0xFC, 0xA5, 0xA5)
BG_TEAL = RGBColor(0xF0, 0xFD, 0xFA)
BORDER_TEAL = RGBColor(0x5E, 0xEA, 0xD4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_NAVY = "#1B365D"
HEX_BLUE = "#2563EB"
HEX_CRIMSON = "#C83E2B"
HEX_TEAL = "#0F766E"
HEX_AMBER = "#D97706"
HEX_PURPLE = "#7C3AED"
HEX_SLATE = "#334155"
HEX_GRID = "#CBD5E1"

FONT_MAIN = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FOOTER_LEFT = (
    "MEFS + 4QPM Monochromatic Simulation (λ = 1.65 μm)  |  HWO26 (Paris, Nov 2026)"
)
TOTAL_SLIDES = 9

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.labelcolor": "#1E293B",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


# -----------------------------------------------------------------------------
# Simulation Data Preparation for Rich Slide Figures
# -----------------------------------------------------------------------------
def compute_slide_data(res_path: Path) -> dict:
    """Compute exact 2D fields, eigenmodes, cuts, and Lyot sweep for slide visuals."""
    with open(res_path, encoding="utf-8") as fp:
        res = json.load(fp)

    m_table = sim.build_fqpm_monomial_table(44)
    u_p, v_p, w_p = sim.disk_quadrature(36, 96, radius=1.0)
    sqrt_wp = np.sqrt(w_p)

    xp = sim.PLANET_SEP_LD / math.sqrt(2.0)
    yp = sim.PLANET_SEP_LD / math.sqrt(2.0)
    r_ap = sim.APERTURE_DIAM_LD / 2.0
    dx_ap, dy_ap, w_ap_unit = sim.disk_quadrature(24, 64, radius=r_ap)
    x_ap, y_ap = xp + dx_ap, yp + dy_ap
    sqrt_dA_ap = np.sqrt((math.pi * r_ap ** 2) * w_ap_unit)
    f_ap = sim.build_fourier_op(x_ap, y_ap, sqrt_dA_ap, u_p, v_p, sqrt_wp)

    f_p_lyot = sim.fqpm_lyot_field_exact(xp, yp, u_p, v_p, m_table, 44)
    e_p = f_ap @ (sqrt_wp * f_p_lyot)

    xs_s, ys_s, w_s = sim.disk_quadrature(8, 24, radius=sim.R_STAR_LD)
    star_monos = [
        (a, deg - a) for deg in range(1, 11) for a in range(deg + 1)
    ]
    b_ap = np.zeros((len(x_ap), len(star_monos)), dtype=np.complex128)
    b_lyot = np.zeros((len(u_p), len(star_monos)), dtype=np.complex128)
    for k, (a, b) in enumerate(star_monos):
        fl = sim.eval_poly2d_pts(m_table[(a, b)], u_p, v_p)
        b_lyot[:, k] = fl
        b_ap[:, k] = f_ap @ (sqrt_wp * fl)

    w_star_mat = np.zeros((len(star_monos), len(xs_s)), dtype=np.complex128)
    for k, (a, b) in enumerate(star_monos):
        deg = a + b
        pref = ((1j * math.pi) ** deg) / math.factorial(deg) * comb(deg, a)
        w_star_mat[k, :] = np.sqrt(w_s) * pref * (xs_s ** a) * (ys_s ** b)

    s_mat = b_ap @ w_star_mat
    u_star, s_sing, vh_star = np.linalg.svd(s_mat, full_matrices=False)
    evals_star = s_sing ** 2
    p_overlaps = np.abs(u_star.conj().T @ e_p) ** 2

    w_opt, lam_opt, eta_p_opt, eta_s_opt = sim.solve_optimal_mode(
        e_p, u_star, evals_star, sim.TARGET_CONTRAST, mode="ratio"
    )
    w_naive = e_p / np.linalg.norm(e_p)

    # Exact adjoint pupil sensitivity fields for w_opt and w_naive
    g_pup_opt, _, _ = sim.build_adjoint_pupil_field(
        w_opt, f_ap, u_p, v_p, sqrt_wp, m_table, deg_fit=28
    )
    g_pup_naive, _, _ = sim.build_adjoint_pupil_field(
        w_naive, f_ap, u_p, v_p, sqrt_wp, m_table, deg_fit=28
    )

    # Helper to evaluate any pupil field on arbitrary focal plane points
    def eval_fp_pts(f_lyot_pts: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        wf = (math.sqrt(math.pi) / 2.0) * w_p * f_lyot_pts
        out = np.empty(len(xs), dtype=np.complex128)
        for i0 in range(0, len(xs), 2048):
            phase = -1j * math.pi * (
                xs[i0 : i0 + 2048, None] * u_p[None, :]
                + ys[i0 : i0 + 2048, None] * v_p[None, :]
            )
            out[i0 : i0 + 2048] = np.exp(phase) @ wf
        return out

    # Focal-plane grids for Stage 1 & Sky coupling ([-3.4, 3.4] l/D)
    n_vis = 241
    c_vis = np.linspace(-3.4, 3.4, n_vis)
    gx, gy = np.meshgrid(c_vis, c_vis)
    xs_v, ys_v = gx.ravel(), gy.ravel()

    im_planet_fp = (np.abs(eval_fp_pts(f_p_lyot, xs_v, ys_v)) ** 2).reshape(n_vis, n_vis)

    # Star leakage 2D map
    s_lyot_mat = (sqrt_wp[:, None] * b_lyot) @ w_star_mat
    u_sl_l, s_sl_l, _ = np.linalg.svd(s_lyot_mat, full_matrices=False)
    im_star_fp = np.zeros((n_vis, n_vis), dtype=np.float64)
    for k in range(6):
        if s_sl_l[k] < 1.0e-12:
            break
        fk = u_sl_l[:, k] / sqrt_wp
        im_star_fp += (s_sl_l[k] ** 2) * (
            np.abs(eval_fp_pts(fk, xs_v, ys_v)) ** 2
        ).reshape(n_vis, n_vis)

    # 1D diagonal cut along 45 deg for Slide 3 (planet, resolved star, coffee FITS)
    diag_r = np.linspace(-3.0, 3.5, 451)
    dx_d = diag_r / math.sqrt(2.0)
    p_cut = np.abs(eval_fp_pts(f_p_lyot, dx_d, dx_d)) ** 2
    s_cut = np.zeros_like(diag_r)
    for k in range(6):
        if s_sl_l[k] < 1.0e-12:
            break
        fk = u_sl_l[:, k] / sqrt_wp
        s_cut += (s_sl_l[k] ** 2) * (np.abs(eval_fp_pts(fk, dx_d, dx_d)) ** 2)

    # Also evaluate exact 4QPM vs coffee FITS radial cut for sep = 1.0 l/D (fig01/4QPM_s1)
    pix_ld = 400.0 / 4096.0
    im_coffee_s1 = fits.getdata(sim.COFFEE_DATA_DIR / "fig01/4QPM_s1.fits").astype(
        np.float64
    )[::-1, ::-1]
    # Diagonal pixels of 129x129 coffee array (in intensity per (l/D)^2!)
    c_cof_idx = np.arange(129) - 64
    cof_r = c_cof_idx * pix_ld * math.sqrt(2.0)
    cof_s1_diag = np.array(
        [im_coffee_s1[i, i] for i in range(129)]
    ) / (pix_ld ** 2)
    f_s1_lyot = sim.fqpm_lyot_field_exact(
        1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), u_p, v_p, m_table, 44
    )
    ours_s1_diag = np.abs(
        eval_fp_pts(f_s1_lyot, c_cof_idx * pix_ld, c_cof_idx * pix_ld)
    ) ** 2

    # 2D Aperture maps for u_0, u_1, u_2, u_3 and w_opt
    n_ap_vis = 181
    ca_vis = np.linspace(-r_ap, r_ap, n_ap_vis)
    ax_g, ay_g = np.meshgrid(xp + ca_vis, yp + ca_vis)
    in_ap = ((ax_g - xp) ** 2 + (ay_g - yp) ** 2) <= (r_ap ** 2)
    ax_in, ay_in = ax_g[in_ap], ay_g[in_ap]

    u_modes_2d = []
    for k in range(4):
        f_uk = (b_lyot @ (w_star_mat @ vh_star[k, :].conj())) / s_sing[k]
        vals = eval_fp_pts(f_uk, ax_in, ay_in)
        # Align real sign cleanly
        peak_idx = int(np.argmax(np.abs(vals)))
        phase0 = np.angle(vals[peak_idx])
        vals_r = np.real(vals * np.exp(-1j * phase0))
        arr = np.full((n_ap_vis, n_ap_vis), np.nan, dtype=np.float64)
        arr[in_ap] = vals_r / np.max(np.abs(vals_r))
        u_modes_2d.append(arr)

    # Exact w_opt on aperture grid
    inv1_opt = 1.0 / (1.0 + lam_opt * evals_star)
    p_proj_opt = u_star.conj().T @ e_p
    norm_v = math.sqrt(
        float(np.sum(np.abs(e_p - u_star @ p_proj_opt) ** 2))
        + float(np.sum(p_overlaps * (inv1_opt ** 2)))
    )
    mask_pos = s_sing > 1.0e-13 * s_sing[0]
    sub_c = np.zeros_like(p_proj_opt)
    sub_c[mask_pos] = (
        p_proj_opt[mask_pos]
        * (lam_opt * evals_star[mask_pos] / (1.0 + lam_opt * evals_star[mask_pos]))
        / s_sing[mask_pos]
    )
    f_w_lyot = (f_p_lyot - (b_lyot @ (w_star_mat @ (vh_star.conj().T @ sub_c)))) / norm_v
    w_vals = eval_fp_pts(f_w_lyot, ax_in, ay_in)
    c_mid_vals = eval_fp_pts(f_w_lyot, np.array([xp]), np.array([yp]))[0]
    sign_p = 1.0 if np.real(c_mid_vals) >= 0.0 else -1.0
    w_signed_2d = np.full((n_ap_vis, n_ap_vis), np.nan, dtype=np.float64)
    w_real = sign_p * np.real(w_vals)
    w_signed_2d[in_ap] = w_real / np.max(np.abs(w_real))

    # 2D sky coupling map T_w(x, y) & 1D diagonal cut comparing naive vs optimal
    t_sky_vis = sim.eval_sky_coupling_pts(
        xs_v, ys_v, u_p, v_p, w_p, g_pup_opt
    ).reshape(n_vis, n_vis)

    r_diag_sky = np.concatenate(
        [
            np.linspace(-2.5, -0.04, 120),
            np.linspace(-0.04, 0.04, 161),
            np.linspace(0.04, 3.5, 220),
        ]
    )
    r_diag_sky = np.unique(r_diag_sky)
    xy_d = r_diag_sky / math.sqrt(2.0)
    t_diag_opt = sim.eval_sky_coupling_pts(xy_d, xy_d, u_p, v_p, w_p, g_pup_opt)
    t_diag_naive = sim.eval_sky_coupling_pts(xy_d, xy_d, u_p, v_p, w_p, g_pup_naive)

    # Lyot stop sensitivity sweep (100%, 98%, 95%, 90%)
    lyot_sweep = []
    for lf in [1.00, 0.98, 0.95, 0.90]:
        ul, vl, wl_u = sim.disk_quadrature(32, 96, radius=lf)
        wl = (lf ** 2) * wl_u
        sq_wl = np.sqrt(wl)
        f_ap_l = sim.build_fourier_op(x_ap, y_ap, sqrt_dA_ap, ul, vl, sq_wl)
        fp_l = sim.fqpm_lyot_field_exact(xp, yp, ul, vl, m_table, 44)
        ep_l = f_ap_l @ (sq_wl * fp_l)
        b_l = np.zeros((len(x_ap), len(star_monos)), dtype=np.complex128)
        for k, (a, b) in enumerate(star_monos):
            b_l[:, k] = f_ap_l @ (sq_wl * sim.eval_poly2d_pts(m_table[(a, b)], ul, vl))
        sl = b_l @ w_star_mat
        ul_s, s_l, _ = np.linalg.svd(sl, full_matrices=False)
        _, _, ep_v, es_v = sim.solve_optimal_mode(
            ep_l, ul_s, s_l ** 2, sim.TARGET_CONTRAST, mode="ratio"
        )
        lyot_sweep.append(
            {
                "lyot_pct": lf * 100.0,
                "t_4qpm": float(np.sum(wl * np.abs(fp_l) ** 2)),
                "t_ap": float(np.sum(np.abs(ep_l) ** 2)),
                "eta_p_1e9": ep_v,
            }
        )

    # Coupled exozodi 2D contribution map & cumulative zodi/exozodi radial integrals
    cos45 = 1.0 / math.sqrt(2.0)
    xd_v = gx * cos45 + gy * cos45
    yd_v = -gx * cos45 + gy * cos45
    cos60 = math.cos(math.radians(60.0))
    r_disk_v = np.hypot(xd_v, yd_v / cos60)
    ez_m = (r_disk_v >= 0.02 * sim.PLANET_SEP_LD) & (r_disk_v <= 5.0 * sim.PLANET_SEP_LD)
    sb_ez_2d = np.where(
        ez_m,
        ((np.maximum(r_disk_v, 1.0e-6) / sim.PLANET_SEP_LD) ** sim.EXOZODI_ALPHA) / cos60,
        0.0,
    )
    ez_coupled_2d = t_sky_vis * sb_ez_2d

    # Exact cumulative zodi integral vs sky radius R centered on planet
    r_z_edges = np.linspace(0.0, 5.5, 45)
    r_z_mids = 0.5 * (r_z_edges[:-1] + r_z_edges[1:])
    dr_z = r_z_edges[1:] - r_z_edges[:-1]
    phis_z = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    dphi_z = 2.0 * math.pi / 96
    rr_z, pp_z = np.meshgrid(r_z_mids, phis_z, indexing="ij")
    xz = xp + rr_z * np.cos(pp_z)
    yz = yp + rr_z * np.sin(pp_z)
    tz_rings = sim.eval_sky_coupling_pts(
        xz.ravel(), yz.ravel(), u_p, v_p, w_p, g_pup_opt
    ).reshape(rr_z.shape)
    zodi_ring_int = np.sum(tz_rings * rr_z * dr_z[:, None] * dphi_z, axis=1)
    zodi_cum = np.concatenate([[0.0], np.cumsum(zodi_ring_int)])

    _, r_ez_rings, ring_ez_60 = sim.integrate_exozodi_exact(
        u_p, v_p, w_p, g_pup_opt, incl_deg=60.0, disk_pa_deg=45.0
    )
    _, _, ring_ez_0 = sim.integrate_exozodi_exact(
        u_p, v_p, w_p, g_pup_opt, incl_deg=0.0, disk_pa_deg=45.0
    )

    return {
        "res": res,
        "xp": xp,
        "yp": yp,
        "r_ap": r_ap,
        "c_vis": c_vis,
        "ca_vis": ca_vis,
        "im_planet_fp": im_planet_fp,
        "im_star_fp": im_star_fp,
        "diag_r": diag_r,
        "p_cut": p_cut,
        "s_cut": s_cut,
        "cof_r": cof_r,
        "cof_s1_diag": cof_s1_diag,
        "ours_s1_diag": ours_s1_diag,
        "u_modes_2d": u_modes_2d,
        "evals_star": evals_star,
        "p_overlaps": p_overlaps,
        "w_signed_2d": w_signed_2d,
        "t_sky_vis": t_sky_vis,
        "r_diag_sky": r_diag_sky,
        "t_diag_opt": t_diag_opt,
        "t_diag_naive": t_diag_naive,
        "lyot_sweep": lyot_sweep,
        "ez_coupled_2d": ez_coupled_2d,
        "r_z_edges": r_z_edges,
        "zodi_cum": zodi_cum,
        "r_ez_rings": r_ez_rings,
        "ring_ez_60": ring_ez_60,
        "ring_ez_0": ring_ez_0,
    }


# -----------------------------------------------------------------------------
# Bespoke High-DPI Slide Figure Generators (7 Figures)
# -----------------------------------------------------------------------------
def make_slide2_architecture(out_path: Path) -> None:
    """Clean optical architecture diagram of Stage 1 (4QPM) + Stage 2 (MEFS)."""
    fig, ax = plt.subplots(figsize=(12.2, 3.15), dpi=260)
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 3.15)
    ax.axis("off")

    boxes = [
        (
            0.15, 0.55, 2.05, 2.10, "#EFF6FF", HEX_BLUE,
            "1. Astronomical Scene",
            "λ = 1.65 μm (H-band)\n"
            "• Star: r★ = 0.01 λ/D\n"
            "• Earth twin: 1.5 λ/D\n"
            "  (45° quad. diagonal)\n"
            "• Zodi + Exozodi (60°)",
        ),
        (
            2.60, 0.55, 2.25, 2.10, "#F8FAFC", HEX_NAVY,
            "2. Stage 1: 4QPM",
            "Ideal 4QPM + Lyot Stop\n"
            "• Exact null at (0, 0)\n"
            "• Planet thru: 84.1%\n"
            "• Star leak: 5.0×10⁻⁵\n"
            "  (dominated by r★²)",
        ),
        (
            5.25, 0.55, 2.15, 2.10, "#F0FDFA", HEX_TEAL,
            "3. 3 λ/D Field Stop",
            "Centered on Planet\n"
            "• Diam = 3 λ/D (R=1.5)\n"
            "• Tangent to star (0,0)\n"
            "• Planet in ap: 76.2%\n"
            "• Star in ap: 1.65×10⁻⁵",
        ),
        (
            7.80, 0.55, 2.25, 2.10, "#FEF2F2", HEX_CRIMSON,
            "4. Stage 2: MEFS",
            "Photonic Lantern + PNC\n"
            "• 6–19 Slepian modes\n"
            "• Nulls star mode u₀\n"
            "• Contrast: 10⁹ raw\n"
            "• Planet η_p: 67.1%",
        ),
        (
            10.45, 0.55, 1.60, 2.10, "#1B365D", HEX_NAVY,
            "5. Outputs",
            "Science SMF:\n"
            "• 1 pix / λ bin\n"
            "• 67.1% planet\n\n"
            "Bright WFS/C:\n"
            "• Star mode u₀",
        ),
    ]

    for idx, (x, y, w, h, fc, ec, title, body) in enumerate(boxes):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(patch)
        is_dark = idx == 4
        t_col = "white" if is_dark else ec
        b_col = "#E2E8F0" if is_dark else "#1E293B"
        ax.text(
            x + w / 2.0, y + h - 0.25, title,
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=t_col,
        )
        # Subtle header divider
        ax.plot(
            [x + 0.12, x + w - 0.12], [y + h - 0.46, y + h - 0.46],
            color=ec if not is_dark else "#60A5FA", lw=1.0, alpha=0.6,
        )
        ax.text(
            x + 0.14, y + h - 0.62, body,
            ha="left", va="top", fontsize=8.8, color=b_col, linespacing=1.35,
        )

    # Connecting arrows with stage labels
    arrow_xs = [(2.25, 2.55), (4.90, 5.20), (7.45, 7.75), (10.10, 10.40)]
    for x0, x1 in arrow_xs:
        arr = FancyArrowPatch(
            (x0, 1.60), (x1, 1.60),
            arrowstyle="-|>,head_length=6,head_width=4",
            color=HEX_NAVY, lw=2.0,
        )
        ax.add_patch(arr)

    # Top bracket annotations
    ax.text(
        3.72, 2.92, "STAGE 1: CORONAGRAPH (~10⁴–10⁵ raw star suppression)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#E2E8F0", "ec": "none"},
    )
    ax.text(
        8.92, 2.92, "STAGE 2: PHOTONIC MODAL NULLING (+10³–10⁴ → 10⁹ raw contrast)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=HEX_CRIMSON,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FEE2E2", "ec": "none"},
    )

    # Bottom contrast progression strip
    ax.text(
        6.10, 0.18,
        "Effective Contrast Progression:   On-Sky 1:1   →   4QPM + 3 λ/D Ap. (5.9×10⁵ matched)   "
        "→   MEFS Optimal Projection (1.0×10⁹ at 67.1% η_p)",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=HEX_NAVY,
    )

    fig.tight_layout(pad=0.1)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_slide3_stage1(data: dict, out_path: Path) -> None:
    """3-panel Stage-1 4QPM focal plane + coffee cross-validation cut."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85), dpi=250)
    c_vis = data["c_vis"]
    ext = [c_vis[0], c_vis[-1], c_vis[0], c_vis[-1]]
    xp, yp, r_ap = data["xp"], data["yp"], data["r_ap"]

    def decor(ax: plt.Axes) -> None:
        ax.axhline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
        ax.axvline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
        ax.plot(0.0, 0.0, "*", color="#FACC15", ms=9.5, mec="black", mew=0.6)
        ax.plot(xp, yp, "+", color="#38BDF8", ms=9.5, mew=1.8)
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="#38BDF8", lw=1.6))

    # Panel A: Planet PSF
    ax = axes[0]
    p_norm = np.maximum(data["im_planet_fp"] / np.max(data["im_planet_fp"]), 1.0e-5)
    im0 = ax.imshow(
        p_norm, origin="lower", extent=ext, cmap="inferno",
        norm=LogNorm(vmin=1.0e-4, vmax=1.0),
    )
    decor(ax)
    ax.text(
        -3.15, 2.85, "Total: 84.1% | In 3 λ/D ap: 76.2%",
        color="white", fontsize=8.3, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#0F172A", "alpha": 0.85, "ec": "#38BDF8"},
    )
    ax.set_title(
        "Post-4QPM Planet PSF (1.5 λ/D diag.)",
        fontsize=10.8, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("X [λ/D]")
    ax.set_ylabel("Y [λ/D]")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Rel. intensity")

    # Panel B: Resolved star leakage
    ax = axes[1]
    im1 = ax.imshow(
        np.maximum(data["im_star_fp"], 1.0e-11), origin="lower", extent=ext, cmap="magma",
        norm=LogNorm(vmin=1.0e-8, vmax=np.max(data["im_star_fp"])),
    )
    decor(ax)
    ax.text(
        -3.15, 2.85, "Total: 5.0×10⁻⁵ | In ap: 1.65×10⁻⁵",
        color="white", fontsize=8.3, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#0F172A", "alpha": 0.85, "ec": "#F59E0B"},
    )
    ax.set_title(
        "Resolved Star Leak (r★ = 0.01 λ/D)",
        fontsize=10.8, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("X [λ/D]")
    ax.set_ylabel("Y [λ/D]")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="I / F★ per (λ/D)²")

    # Panel C: 1D diagonal profile + coffee validation
    ax = axes[2]
    ax.semilogy(
        data["diag_r"], np.maximum(data["p_cut"], 1.0e-12),
        "-", color=HEX_NAVY, lw=2.2, label="Planet PSF (1.5 λ/D, exact 4QPM)",
    )
    ax.semilogy(
        data["diag_r"], np.maximum(data["s_cut"], 1.0e-12),
        "-", color=HEX_CRIMSON, lw=2.0, label="Resolved star (r★ = 0.01 λ/D)",
    )
    # Overlay coffee FITS 1 l/D PSF validation dots!
    sel = (data["cof_r"] >= -2.8) & (data["cof_r"] <= 3.3)
    ax.semilogy(
        data["cof_r"][sel][::2], np.maximum(data["cof_s1_diag"][sel][::2], 1.0e-12),
        "o", color=HEX_BLUE, ms=3.5, alpha=0.85, label="coffee 4096² FITS (1 λ/D)",
    )
    ax.semilogy(
        data["cof_r"][sel], np.maximum(data["ours_s1_diag"][sel], 1.0e-12),
        "--", color="#60A5FA", lw=1.3, label="Exact 4QPM (1 λ/D, r=0.999995)",
    )
    ax.axvspan(0.0, 3.0, color="#38BDF8", alpha=0.10, label="3 λ/D entrance ap.")
    ax.axvline(1.5, color=HEX_NAVY, ls=":", lw=1.0, alpha=0.6)
    ax.set_xlim(-2.5, 3.4)
    ax.set_ylim(1.0e-8, 1.5)
    ax.grid(True, which="both", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Diagonal Cut & coffee Cross-Check",
        fontsize=10.8, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("Diagonal Coordinate [λ/D]")
    ax.set_ylabel("Intensity per (λ/D)²")
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_slide4_eigenmodes(data: dict, out_path: Path) -> None:
    """2-row showcase: 4 signed stellar eigenmodes in 3 l/D aperture + eigenvalue spectrum."""
    fig = plt.figure(figsize=(12.3, 4.30), dpi=250)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.46)
    gs_top = gs_outer[0].subgridspec(1, 4, wspace=0.22)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[2.75, 1.0], wspace=0.38)

    xp, yp, r_ap = data["xp"], data["yp"], data["r_ap"]
    ca = data["ca_vis"]
    ext_ap = [xp + ca[0], xp + ca[-1], yp + ca[0], yp + ca[-1]]
    evals = data["evals_star"]
    p_ov = data["p_overlaps"]

    titles = [
        "Mode u₀ (1st ord., Sym.)",
        "Mode u₁ (1st ord., Antisym.)",
        "Mode u₂ (2nd ord., Sym.)",
        "Mode u₃ (2nd ord., Sym.)",
    ]
    badge_cols = [HEX_CRIMSON, "#64748B", HEX_AMBER, HEX_BLUE]

    for k in range(4):
        ax = fig.add_subplot(gs_top[0, k])
        ax.imshow(
            data["u_modes_2d"][k], origin="lower", extent=ext_ap,
            cmap="RdBu_r", vmin=-1.0, vmax=1.0,
        )
        ax.plot(xp, yp, "+", color="black", ms=8.5, mew=1.6)
        ax.plot(0.0, 0.0, "*", color="#FACC15", ms=8.0, mec="black", mew=0.5)
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec=HEX_NAVY, lw=1.3))
        ax.set_title(titles[k], fontsize=9.4, fontweight="bold", color=HEX_NAVY)
        ax.set_xlabel("X [λ/D]", fontsize=8.3)
        if k == 0:
            ax.set_ylabel("Y [λ/D]", fontsize=8.3)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=7.8)
        ov_str = "0.0% (decoupled!)" if p_ov[k] < 1e-6 else f"{p_ov[k]*100:.1f}% planet"
        ax.text(
            0.5, 0.05, f"σ={evals[k]:.2e} | {ov_str}",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="white",
            bbox={
                "boxstyle": "round,pad=0.18", "fc": "#0F172A",
                "alpha": 0.86, "ec": badge_cols[k],
            },
        )

    # Bottom left: eigenvalue staircase + planet overlap bars
    ax = fig.add_subplot(gs_bot[0, 0])
    k_idx = np.arange(10)
    ax.semilogy(
        k_idx, evals[:10], "o-", color=HEX_NAVY, lw=2.2, ms=6.0,
        label="Stellar coherence eigenvalue σ_k",
    )
    ax.set_xticks(k_idx)
    ax.set_xlabel("Stellar Leakage Eigenmode Index k", fontsize=9.0)
    ax.set_ylabel("Eigenvalue σ_k", color=HEX_NAVY, fontsize=9.0)
    ax.tick_params(axis="y", labelcolor=HEX_NAVY, labelsize=8.2)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.set_ylim(1.0e-22, 2.0e-4)
    ax.grid(True, which="both", ls=":", color=HEX_GRID, alpha=0.7)

    ax.text(
        0.5, 3.0e-5, "Order 1 (~10⁻⁵)", ha="center",
        fontsize=8.0, fontweight="bold", color=HEX_CRIMSON,
    )
    ax.text(
        2.5, 1.8e-9, "Order 2 (~10⁻¹⁰)", ha="center",
        fontsize=8.0, fontweight="bold", color=HEX_AMBER,
    )
    ax.text(
        5.5, 2.5e-14, "Order 3 (~10⁻¹⁵)", ha="center",
        fontsize=8.0, fontweight="bold", color=HEX_TEAL,
    )

    ax2 = ax.twinx()
    ax2.bar(
        k_idx, p_ov[:10] * 100.0, width=0.46, color=HEX_CRIMSON, alpha=0.35,
        edgecolor=HEX_CRIMSON, lw=0.8, label="Planet overlap |u_k† e_p|² [%]",
    )
    ax2.set_ylabel("Planet Overlap [%]", color=HEX_CRIMSON, fontsize=9.0)
    ax2.tick_params(axis="y", labelcolor=HEX_CRIMSON, labelsize=8.2)
    ax2.set_ylim(0.0, 44.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, framealpha=0.92)
    ax.set_title(
        "Eigenvalue Staircase (Δσ ≈ 10⁻⁵ per Order) vs. Planet Energy Overlap",
        fontsize=10.0, fontweight="bold", color=HEX_NAVY,
    )

    # Bottom right: Planet energy budget breakdown
    ax_b = fig.add_subplot(gs_bot[0, 1])
    labels = ["Nulled\n(u₀)", "u₂ + u₃\n(kept @ 10⁹)", "Higher\n(kept)"]
    ap_tot = data["res"]["stage1_4qpm"]["planet_in_3ld_aperture"]
    vals_p = [
        p_ov[0] * 100.0,
        (p_ov[2] + p_ov[3]) * 100.0,
        (ap_tot - p_ov[0] - p_ov[2] - p_ov[3]) * 100.0,
    ]
    colors_p = [HEX_CRIMSON, HEX_BLUE, HEX_TEAL]
    bars = ax_b.bar(
        labels, vals_p, color=colors_p, alpha=0.85, edgecolor="#1E293B", lw=0.8,
    )
    for b, v in zip(bars, vals_p):
        ax_b.text(
            b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=HEX_NAVY,
        )
    ax_b.set_ylim(0.0, 50.0)
    ax_b.set_ylabel("Planet Flux [%]", fontsize=8.8)
    ax_b.tick_params(labelsize=8.0)
    ax_b.grid(axis="y", ls=":", color=HEX_GRID, alpha=0.7)
    ax_b.set_title("76.2% Ap. Energy Split", fontsize=9.8, fontweight="bold", color=HEX_NAVY)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_slide5_optimal_mode(data: dict, out_path: Path) -> None:
    """3-panel: signed optimal MEFS mode, exact 2D sky coupling map, 1D diagonal null cut."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.95), dpi=250)
    xp, yp, r_ap = data["xp"], data["yp"], data["r_ap"]
    ca = data["ca_vis"]
    c_vis = data["c_vis"]
    ext_ap = [xp + ca[0], xp + ca[-1], yp + ca[0], yp + ca[-1]]
    ext_sky = [c_vis[0], c_vis[-1], c_vis[0], c_vis[-1]]

    # Panel A: Signed w_opt(x, y)
    ax = axes[0]
    im0 = ax.imshow(
        data["w_signed_2d"], origin="lower", extent=ext_ap,
        cmap="RdBu_r", vmin=-1.0, vmax=1.0,
    )
    ax.contour(
        xp + ca, yp + ca, data["w_signed_2d"], levels=[0.0],
        colors="#0F172A", linewidths=1.0, linestyles="--",
    )
    ax.plot(xp, yp, "+", color="black", ms=9.5, mew=1.7)
    ax.plot(0.0, 0.0, "*", color="#FACC15", ms=9.0, mec="black", mew=0.6)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec=HEX_NAVY, lw=1.5))
    ax.annotate(
        "π-flipped lobe\nnulls star u₀",
        xy=(0.25, 0.20), xytext=(0.45, -0.25),
        fontsize=8.0, fontweight="bold", color=HEX_NAVY,
        arrowprops={"arrowstyle": "->", "color": HEX_NAVY, "lw": 1.1},
    )
    ax.set_title("Optimal MEFS Mode w_opt(x, y)", fontsize=10.6, fontweight="bold", color=HEX_NAVY)
    ax.set_xlabel("X [λ/D]")
    ax.set_ylabel("Y [λ/D]")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Norm. signed field")

    # Panel B: 2D Sky coupling map T_w(x, y)
    ax = axes[1]
    im1 = ax.imshow(
        np.maximum(data["t_sky_vis"], 1.0e-10), origin="lower", extent=ext_sky,
        cmap="plasma", norm=LogNorm(vmin=1.0e-6, vmax=1.0),
    )
    ax.axhline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
    ax.axvline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
    ax.plot(0.0, 0.0, "*", color="#FACC15", ms=9.5, mec="black", mew=0.6)
    ax.plot(xp, yp, "+", color="#38BDF8", ms=9.5, mew=1.8)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="#38BDF8", lw=1.4))
    ax.add_patch(
        Ellipse(
            (0.0, 0.0),
            width=2.0 * sim.PLANET_SEP_LD,
            height=2.0 * sim.PLANET_SEP_LD * math.cos(math.radians(60.0)),
            angle=45.0, fill=False, ec="#4ADE80", lw=1.6, ls=":",
            label="1 AU HZ (i=60°)",
        )
    )
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.80)
    ax.set_title(
        "Sky Coupling Map T_w(x, y) = |w† e|²",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("Sky X [λ/D]")
    ax.set_ylabel("Sky Y [λ/D]")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="Coupling efficiency")

    # Panel C: 1D Diagonal cut comparing Naive vs Optimal MEFS
    ax = axes[2]
    ax.semilogy(
        data["r_diag_sky"], np.maximum(data["t_diag_naive"], 1.0e-13),
        "--", color=HEX_CRIMSON, lw=1.9, label="Naive matched filter (C = 5.9×10⁵)",
    )
    ax.semilogy(
        data["r_diag_sky"], np.maximum(data["t_diag_opt"], 1.0e-13),
        "-", color=HEX_NAVY, lw=2.3, label="Optimal MEFS (C = 10⁹, η_p = 67.1%)",
    )
    ax.axvspan(-0.01, 0.01, color="#FACC15", alpha=0.45, label="Star disk (±0.01 λ/D)")
    ax.axvline(1.5, color=HEX_BLUE, ls=":", lw=1.2)
    ax.plot(1.5, 0.6705, "o", color=HEX_BLUE, ms=6.5)
    ax.annotate(
        "Planet: 67.1%", xy=(1.5, 0.6705), xytext=(0.45, 0.06),
        fontsize=8.3, fontweight="bold", color=HEX_BLUE,
        arrowprops={"arrowstyle": "->", "color": HEX_BLUE, "lw": 1.1},
    )
    ax.annotate(
        "Star null\n~6.7×10⁻¹⁰", xy=(0.0, 6.7e-10), xytext=(-2.05, 8.0e-9),
        fontsize=8.1, fontweight="bold", color=HEX_NAVY,
        arrowprops={"arrowstyle": "->", "color": HEX_NAVY, "lw": 1.1},
    )
    ax.set_xlim(-2.2, 3.3)
    ax.set_ylim(1.0e-11, 2.0)
    ax.grid(True, which="both", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Diagonal Coupling Profile (45°)",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("Diagonal Sky Position [λ/D]")
    ax.set_ylabel("Coupling Efficiency T_w")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_slide6_pareto_hardware(data: dict, out_path: Path) -> None:
    """3-panel: Pareto frontier, Photonic Lantern mode count K, Lyot stop sensitivity."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.95), dpi=250)
    res = data["res"]
    pareto = res["pareto_sweep"]
    lantern = res["stage2_mefs"]["lantern_mode_sweep"]
    lyot = data["lyot_sweep"]

    cs = np.array([r["contrast"] for r in pareto])
    eps = np.array([r["eta_p"] * 100.0 for r in pareto])

    # Panel A: Throughput vs Contrast Pareto
    ax = axes[0]
    ax.semilogx(cs, eps, "-", color=HEX_NAVY, lw=2.6, label="Optimal MEFS (3 λ/D ap.)")
    ax.axvspan(1e8, 5e9, color="#DBEAFE", alpha=0.5, label="Mode-0 plateau")
    ax.axvline(1.0e9, color=HEX_CRIMSON, ls="--", lw=1.4)
    ax.plot(1.0e9, 67.05, "o", color=HEX_CRIMSON, ms=8, zorder=5)
    ax.plot(4.64e9, 66.54, "^", color=HEX_TEAL, ms=8, zorder=5)
    ax.annotate(
        "Target 10⁹:\nη_p = 67.1%", xy=(1.0e9, 67.05), xytext=(2.5e6, 55.0),
        fontsize=8.4, fontweight="bold", color=HEX_CRIMSON,
        arrowprops={"arrowstyle": "->", "color": HEX_CRIMSON, "lw": 1.2},
    )
    ax.annotate(
        "Sweet spot 4.6×10⁹:\nη_p = 66.5%", xy=(4.64e9, 66.54), xytext=(6.0e9, 73.5),
        fontsize=8.0, fontweight="bold", color=HEX_TEAL,
        arrowprops={"arrowstyle": "->", "color": HEX_TEAL, "lw": 1.2},
    )
    ax.annotate(
        "Mode-2 cliff\n(> 5×10⁹)", xy=(1.5e10, 50.6), xytext=(4.5e10, 44.0),
        fontsize=8.0, color=HEX_SLATE,
        arrowprops={"arrowstyle": "->", "color": HEX_SLATE, "lw": 1.0},
    )
    ax.set_xlabel("Raw Contrast η_p / η★")
    ax.set_ylabel("Planet Throughput η_p [%]")
    ax.set_ylim(22.0, 82.0)
    ax.grid(True, which="both", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Throughput vs. Raw Contrast Pareto",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel B: Photonic lantern Slepian mode count K
    ax = axes[1]
    ks = [x["k_modes"] for x in lantern]
    etap_k = [x["eta_p"] * 100.0 for x in lantern]
    ax.plot(ks, etap_k, "o-", color=HEX_BLUE, lw=2.3, ms=7.0, label="Top K Slepian modes (C=10⁹)")
    ax.axhline(67.05, color=HEX_NAVY, ls="--", lw=1.3, label="Continuum limit (67.05%)")
    label_pos = {
        3: (4.3, 55.6),
        6: (6.3, 62.5),
        10: (10.0, 68.4),
        19: (18.4, 64.2),
    }
    for k_pt, ep_pt in zip(ks, etap_k):
        if k_pt in label_pos:
            lx, ly = label_pos[k_pt]
            ax.text(
                lx, ly, f"{ep_pt:.1f}%",
                ha="center", fontsize=8.2, fontweight="bold", color=HEX_NAVY,
            )
    ax.set_xlabel("Number of Photonic Lantern Modes K")
    ax.set_ylabel("Planet Throughput η_p at C = 10⁹ [%]")
    ax.set_xlim(2, 20.5)
    ax.set_ylim(50.0, 72.0)
    ax.set_xticks([3, 6, 10, 12, 15, 19])
    ax.grid(True, ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Photonic Lantern Mode Count",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: Lyot stop diameter sensitivity
    ax = axes[2]
    l_pcts = [x["lyot_pct"] for x in lyot]
    t4q = [x["t_4qpm"] * 100.0 for x in lyot]
    tap = [x["t_ap"] * 100.0 for x in lyot]
    e1e9 = [x["eta_p_1e9"] * 100.0 for x in lyot]
    x_pos = np.arange(len(l_pcts))
    w_bar = 0.26
    ax.bar(x_pos - w_bar, t4q, width=w_bar, color="#94A3B8", label="Post-4QPM total")
    ax.bar(x_pos, tap, width=w_bar, color=HEX_BLUE, label="In 3 λ/D aperture")
    bars_opt = ax.bar(x_pos + w_bar, e1e9, width=w_bar, color=HEX_NAVY, label="MEFS η_p (10⁹)")
    for b, v in zip(bars_opt, e1e9):
        ax.text(
            b.get_x() + b.get_width() / 2.0 + 0.05, v + 1.5, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=HEX_NAVY,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{p:.0f}%" for p in l_pcts])
    ax.set_xlabel("Lyot Stop Diameter (% of Pupil)")
    ax.set_ylabel("Planet Throughput [%]")
    ax.set_ylim(0.0, 96.0)
    ax.grid(axis="y", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title("Lyot Stop Diameter Sensitivity", fontsize=10.6, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_slide7_zodi_exozodi(data: dict, out_path: Path) -> None:
    """3-panel: 2D coupled exozodi origin map, cumulative zodi/exozodi, geometry bar."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85), dpi=250)
    c_vis = data["c_vis"]
    ext = [c_vis[0], c_vis[-1], c_vis[0], c_vis[-1]]
    xp, yp, r_ap = data["xp"], data["yp"], data["r_ap"]

    # Panel A: 2D Coupled Exozodi Contribution Map
    ax = axes[0]
    ez2d = data["ez_coupled_2d"]
    ez_max = float(np.max(ez2d))
    im0 = ax.imshow(
        np.maximum(ez2d / ez_max, 1.0e-5), origin="lower", extent=ext,
        cmap="YlOrRd", norm=LogNorm(vmin=1.0e-3, vmax=1.0),
    )
    ax.plot(0.0, 0.0, "*", color="#FACC15", ms=9.5, mec="black", mew=0.6)
    ax.plot(xp, yp, "+", color=HEX_NAVY, ms=9.5, mew=1.8)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec=HEX_BLUE, lw=1.4, ls="--"))
    ax.add_patch(
        Ellipse(
            (0.0, 0.0),
            width=2.0 * sim.PLANET_SEP_LD,
            height=2.0 * sim.PLANET_SEP_LD * math.cos(math.radians(60.0)),
            angle=45.0, fill=False, ec=HEX_NAVY, lw=1.2, ls=":",
        )
    )
    ax.text(
        -3.15, 2.85, "Inner dust (<0.5 λ/D) nulled!\nLeak from 0.7–2.3 λ/D",
        color="white", fontsize=8.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#0F172A", "alpha": 0.85, "ec": "#FB923C"},
    )
    ax.set_title(
        "Coupled Exozodi Origin (i = 60°)",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.set_xlabel("Sky X [λ/D]")
    ax.set_ylabel("Sky Y [λ/D]")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Rel. coupled flux density")

    # Panel B: Cumulative Zodi Solid Angle & Exozodi Radial Buildup
    ax = axes[1]
    opt = data["res"]["stage2_mefs"]["optimal_1e9_ratio"]
    ax.plot(
        data["r_z_edges"], data["zodi_cum"], "-", color=HEX_TEAL, lw=2.3,
        label=f"Uniform Zodi Ω_zodi(R) → {opt['omega_zodi_ld2']:.3f}",
    )
    ax.axhline(
        opt["omega_zodi_ld2"], color=HEX_TEAL, ls="--", lw=1.1,
        label="Exact Parseval Ω_zodi = 1.095 (λ/D)²",
    )
    # Overlay normalized cumulative exozodi (scaled onto right axis)
    ax2 = ax.twinx()
    cum60 = np.cumsum(data["ring_ez_60"]) / np.sum(data["ring_ez_60"])
    cum0 = np.cumsum(data["ring_ez_0"]) / np.sum(data["ring_ez_0"])
    ax2.plot(
        data["r_ez_rings"], cum60 * 100.0, "-", color=HEX_AMBER, lw=2.2,
        label="Cum. Exozodi (i=60°)",
    )
    ax2.plot(
        data["r_ez_rings"], cum0 * 100.0, ":", color=HEX_CRIMSON, lw=1.8,
        label="Cum. Exozodi (face-on)",
    )
    ax.axvline(1.5, color=HEX_BLUE, ls=":", lw=1.1)
    ax.set_xlim(0.0, 4.5)
    ax.set_ylim(0.0, 1.35)
    ax2.set_ylim(0.0, 115.0)
    ax.set_xlabel("Radius R [λ/D] (Zodi from planet / Exozodi from star)", fontsize=8.4)
    ax.set_ylabel("Cum. Zodi Area Ω_zodi [(λ/D)²]", color=HEX_TEAL, fontsize=9.0)
    ax2.set_ylabel("Cum. Exozodi [%]", color=HEX_AMBER, fontsize=9.0)
    ax.tick_params(axis="y", labelcolor=HEX_TEAL)
    ax2.tick_params(axis="y", labelcolor=HEX_AMBER)
    ax.grid(True, ls=":", color=HEX_GRID, alpha=0.7)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.2, framealpha=0.92)
    ax.set_title(
        "Cumulative Zodi & Exozodi Buildup",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )

    # Panel C: Geometry-only effective solid angles Ω / η_p
    ax = axes[2]
    cats = [
        "Part-1 Floor\n(4/π Airy)",
        "4QPM+MEFS\nLocal Zodi",
        "1z Exozodi\n(Face-on 0°)",
        "1z Exozodi\n(i=60° Maj.)",
        "1z Exozodi\n(i=60° Min.)",
    ]
    vals = [
        4.0 / math.pi,
        opt["omega_zodi_over_eta_p"],
        opt["omega_ez_1z_face_over_eta_p"],
        opt["omega_ez_1z_inc60_over_eta_p"],
        opt["omega_ez_1z_perp_ld2eq"] / opt["eta_p"],
    ]
    cols = ["#94A3B8", HEX_TEAL, HEX_BLUE, HEX_AMBER, HEX_PURPLE]
    bars = ax.barh(cats, vals, color=cols, alpha=0.88, edgecolor="#1E293B", lw=0.7)
    ax.axvline(4.0 / math.pi, color=HEX_NAVY, ls="--", lw=1.1)
    for b, v in zip(bars, vals):
        ax.text(
            v + 0.06, b.get_y() + b.get_height() / 2.0, f"{v:.2f}",
            va="center", ha="left", fontsize=8.8, fontweight="bold", color=HEX_NAVY,
        )
    ax.set_xlim(0.0, 2.95)
    ax.invert_yaxis()
    ax.set_xlabel("Effective Area per Unit Planet Flux  Ω / η_p  [(λ/D)²-eq]", fontsize=8.4)
    ax.grid(axis="x", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Model-Independent Ω / η_p (C=10⁹)",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY,
    )
    ax.text(
        0.97, 0.06, "1.65 μm hot dust\nthermal: only 0.25%",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.8, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#EFF6FF", "ec": HEX_BLUE},
    )

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_slide8_budget_snr(data: dict, out_path: Path) -> None:
    """2-panel: Stacked B/P background breakdown bars + Relative SNR vs Contrast."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.05), dpi=250)
    res = data["res"]
    pareto = res["pareto_sweep"]
    phot_c = res["photometry"]["coffee_solar_color"]
    phot_h = res["photometry"]["hband_1p65um_adjusted"]
    bc = res["background_budget_at_1e9"]["coffee_solar_color"]
    bh = res["background_budget_at_1e9"]["hband_1p65um_adjusted"]

    # Find Pareto row closest to 4.64e9 sweet spot
    cs = np.array([r["contrast"] for r in pareto])
    idx_sw = int(np.argmin(np.abs(cs - 4.64e9)))
    sw = pareto[idx_sw]
    sw_star_c = (phot_c["star_over_planet"] * sw["eta_star"]) / sw["eta_p"]
    sw_zodi_c = (phot_c["zodi_per_ld2_over_fp"] * sw["omega_zodi"]) / sw["eta_p"]
    sw_ez1_c = (phot_c["ez1_face_per_ld2_over_fp"] * sw["omega_ez60"]) / sw["eta_p"]

    # Panel A: Stacked Horizontal Bar Chart of B/P
    ax = axes[0]
    labels = [
        "coffee 1z (4.6×10⁹ opt)",
        "coffee 1z (10⁹ target)",
        "coffee 3z (10⁹ target)",
        "1.65 μm 1z (10⁹ target)",
        "1.65 μm 3z (10⁹ target)",
    ]
    star_v = np.array([
        sw_star_c, bc["star_over_planet"], bc["star_over_planet"],
        bh["star_over_planet"], bh["star_over_planet"],
    ])
    zodi_v = np.array([
        sw_zodi_c, bc["zodi_over_planet"], bc["zodi_over_planet"],
        bh["zodi_over_planet"], bh["zodi_over_planet"],
    ])
    ez_v = np.array([
        sw_ez1_c, bc["exozodi_1z_inc60_over_planet"], bc["exozodi_3z_inc60_over_planet"],
        bh["exozodi_1z_inc60_over_planet"], bh["exozodi_3z_inc60_over_planet"],
    ])

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, star_v, color=HEX_CRIMSON, label="Starlight leak")
    ax.barh(y_pos, zodi_v, left=star_v, color=HEX_TEAL, label="Local Zodi (median)")
    ax.barh(y_pos, ez_v, left=star_v + zodi_v, color=HEX_AMBER, label="Exozodi (i=60°)")
    totals = star_v + zodi_v + ez_v
    for yp_i, tot in zip(y_pos, totals):
        ax.text(
            tot + 0.6, yp_i, f"{tot:.1f}× P",
            va="center", ha="left", fontsize=8.6, fontweight="bold", color=HEX_NAVY,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 48.0)
    ax.set_xlabel("Coupled Background / Coupled Planet Flux  (B / P)", fontsize=8.8)
    ax.grid(axis="x", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Coupled Background Breakdown (Planet = 1×)",
        fontsize=10.4, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel B: Relative Photon-Noise SNR vs Raw Contrast
    ax = axes[1]
    ep_arr = np.array([r["eta_p"] for r in pareto])
    es_arr = np.array([r["eta_star"] for r in pareto])
    oz_arr = np.array([r["omega_zodi"] for r in pareto])
    oe_arr = np.array([r["omega_ez60"] for r in pareto])

    sc = (phot_c["star_over_planet"] * es_arr) / ep_arr
    zc = (phot_c["zodi_per_ld2_over_fp"] * oz_arr) / ep_arr
    ec = (phot_c["ez1_face_per_ld2_over_fp"] * oe_arr) / ep_arr
    sh = (phot_h["star_over_planet"] * es_arr) / ep_arr
    zh = (phot_h["zodi_per_ld2_over_fp"] * oz_arr) / ep_arr
    eh = (phot_h["ez1_face_per_ld2_over_fp"] * oe_arr) / ep_arr

    snr_c1 = np.sqrt(ep_arr / (1.0 + sc + zc + ec))
    snr_c3 = np.sqrt(ep_arr / (1.0 + sc + zc + 3.0 * ec))
    snr_h1 = np.sqrt(ep_arr / (1.0 + sh + zh + eh))
    snr_h3 = np.sqrt(ep_arr / (1.0 + sh + zh + 3.0 * eh))
    norm_s = float(np.max(snr_c1))

    ax.semilogx(cs, snr_c1 / norm_s, "-", color=HEX_NAVY, lw=2.3, label="coffee 1 zodi")
    ax.semilogx(cs, snr_c3 / norm_s, "--", color=HEX_BLUE, lw=1.8, label="coffee 3 zodi")
    ax.semilogx(cs, snr_h1 / norm_s, "-", color=HEX_PURPLE, lw=2.1, label="1.65 μm H-band 1z")
    ax.semilogx(cs, snr_h3 / norm_s, "--", color=HEX_CRIMSON, lw=1.7, label="1.65 μm H-band 3z")
    ax.axvline(1.0e9, color=HEX_CRIMSON, ls=":", lw=1.4, label="10⁹ target")
    ax.axvline(4.64e9, color=HEX_TEAL, ls="-.", lw=1.3, label="4.6×10⁹ sweet spot")
    ax.annotate(
        "+20% SNR\n(1.44× faster!)",
        xy=(4.64e9, 1.0), xytext=(5.0e10, 0.85),
        fontsize=8.2, fontweight="bold", color=HEX_TEAL,
        arrowprops={"arrowstyle": "->", "color": HEX_TEAL, "lw": 1.2},
    )
    ax.set_xlabel("Raw Contrast η_p / η★", fontsize=8.8)
    ax.set_ylabel("Relative Photon-Noise SNR", fontsize=8.8)
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, which="both", ls=":", color=HEX_GRID, alpha=0.7)
    ax.set_title(
        "Spectroscopic SNR Peaks at Mode-0 Knee (~4.6×10⁹)",
        fontsize=10.4, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="lower right", fontsize=7.5, ncol=2, framealpha=0.92)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# PowerPoint Slide Helpers (Exact MEFS_HWO26 Visual Style)
# -----------------------------------------------------------------------------
def _set_bg(slide, color: RGBColor = WHITE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    return shp


def _add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 14.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def _add_bullets(
    tf,
    items: list[tuple],
    font_size: float = 12.5,
    space_after: float = 5.0,
    line_spacing: float = 1.15,
    default_lead_col: RGBColor | None = None,
) -> None:
    """Populate a text frame with bold-lead bullet paragraphs."""
    for idx, item in enumerate(items):
        if len(item) == 3:
            lead, body, lead_col = item
        else:
            lead, body = item
            lead_col = default_lead_col
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = lead_col if lead_col is not None else BLUE
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_col if lead_col is not None else SLATE_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE_DARK


def _add_header_footer(slide, title: str, slide_num: int, notes: str) -> None:
    """Apply exact MEFS_HWO26 header bar, title, dual accent line, and footer."""
    _set_bg(slide, WHITE)
    # Top navy strip
    _add_rect(slide, 0.0, 0.0, 13.333, 0.09, NAVY)
    # Title
    _add_textbox(
        slide, 0.50, 0.16, 12.3, 0.52,
        text=title, font_size=24.0, bold=True, color=NAVY,
    )
    # Dual-tone underline (electric blue + light slate hairline)
    _add_rect(slide, 0.50, 0.72, 2.20, 0.032, BLUE)
    _add_rect(slide, 2.70, 0.73, 10.13, 0.014, BORDER_GRAY)
    # Footer hairline + labels
    _add_rect(slide, 0.50, 7.05, 12.33, 0.012, BORDER_GRAY)
    _add_textbox(
        slide, 0.50, 7.10, 10.5, 0.30,
        text=FOOTER_LEFT, font_size=9.5, color=SLATE_MUTED,
    )
    _add_textbox(
        slide, 11.80, 7.10, 1.03, 0.30,
        text=f"{slide_num} / {TOTAL_SLIDES}", font_size=9.5, bold=True,
        color=NAVY, align=PP_ALIGN.RIGHT,
    )
    slide.notes_slide.notes_text_frame.text = notes


def _add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    fill_col: RGBColor,
    border_col: RGBColor,
    accent_col: RGBColor,
    accent_side: str = "top",
    title_size: float = 13.5,
):
    """Create a polished rounded card with colored accent strip and header."""
    _add_rect(slide, x, y, w, h, fill_col, border_col, line_pt=1.0, rounded=True)
    if accent_side == "top":
        _add_rect(slide, x + 0.02, y, w - 0.04, 0.06, accent_col)
        tx, ty, tw = x + 0.14, y + 0.12, w - 0.28
    else:
        _add_rect(slide, x, y + 0.03, 0.07, h - 0.06, accent_col)
        tx, ty, tw = x + 0.18, y + 0.10, w - 0.28
    _add_textbox(
        slide, tx, ty, tw, 0.32,
        text=title, font_size=title_size, bold=True, color=accent_col,
    )
    body_tb = _add_textbox(slide, tx, ty + 0.32, tw, h - 0.44)
    return body_tb.text_frame


def _style_table_cell(
    cell,
    text: str,
    font_size: float = 10.5,
    bold: bool = False,
    color: RGBColor = SLATE_DARK,
    fill_color: RGBColor | None = None,
    align: PP_ALIGN = PP_ALIGN.CENTER,
) -> None:
    if fill_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


# -----------------------------------------------------------------------------
# Build Complete 9-Slide Presentation
# -----------------------------------------------------------------------------
def build_presentation(data: dict, fig_dir: Path, out_pptx: Path) -> None:
    """Assemble the 9-slide MEFS + 4QPM report deck."""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]
    res = data["res"]
    opt = res["stage2_mefs"]["optimal_1e9_ratio"]
    bc = res["background_budget_at_1e9"]["coffee_solar_color"]
    bh = res["background_budget_at_1e9"]["hband_1p65um_adjusted"]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Matching MEFS_HWO26 Part 1 Cover)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, WHITE)
    _add_rect(s1, 0.0, 0.0, 0.28, 7.5, NAVY)
    _add_rect(s1, 0.28, 0.0, 0.06, 7.5, BLUE)

    _add_textbox(
        s1, 0.90, 0.72, 11.5, 0.35,
        text="HABITABLE WORLDS OBSERVATORY (HWO26)   •   PARIS, NOVEMBER 2026",
        font_size=12.5, bold=True, color=BLUE,
    )
    _add_textbox(
        s1, 0.90, 1.18, 11.6, 1.35,
        text=(
            "Enabling Habitable Exoplanet NIR Spectroscopy with\n"
            "the Matched Electric Field Spectrograph (MEFS)"
        ),
        font_size=33.0, bold=True, color=NAVY,
    )
    _add_rect(s1, 0.90, 2.75, 3.20, 0.055, BLUE)
    _add_textbox(
        s1, 0.90, 2.98, 11.6, 0.65,
        text="Part 2: Monochromatic 4QPM + MEFS Simulation with Partially Resolved Star, "
             "Zodi & Exozodi at λ = 1.65 μm",
        font_size=18.5, italic=True, color=SLATE_MID,
    )
    _add_textbox(
        s1, 0.90, 3.82, 11.6, 0.40,
        text="Olivier Guyon  (NAOJ / Subaru Telescope, University of Arizona, Astrobiology Center)",
        font_size=14.0, bold=True, color=SLATE_DARK,
    )

    # 4 Visual Benchmark Preview Pills across bottom half of title slide
    pills = [
        ("0.01 λ/D", "Resolved Star Radius\n& Planet at 1.5 λ/D", NAVY, BG_SLATE, BORDER_GRAY),
        ("67.1%", "Planet Throughput\nat 10⁹ Raw Contrast", BLUE, BG_BLUE, BORDER_BLUE),
        ("1.28×", "Single-Mode Zodi Floor\n(Ω/η_p = 1.63 vs 4/π)", TEAL, BG_TEAL, BORDER_TEAL),
        (
            "6.8× – 13.2×", "Zodi + 1z Exozodi / Planet\n(1.65 μm H-band)",
            CRIMSON, BG_RED, BORDER_RED,
        ),
    ]
    for i, (big, sub, col, fc, bc_col) in enumerate(pills):
        px = 0.90 + i * 2.96
        _add_rect(s1, px, 4.55, 2.74, 1.75, fc, bc_col, line_pt=1.2, rounded=True)
        _add_rect(s1, px + 0.02, 4.55, 2.70, 0.07, col)
        _add_textbox(
            s1, px + 0.10, 4.74, 2.54, 0.68,
            text=big, font_size=28.0, bold=True, color=col, align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            s1, px + 0.10, 5.48, 2.54, 0.70,
            text=sub, font_size=11.5, color=SLATE_MID, align=PP_ALIGN.CENTER,
        )

    _add_rect(s1, 0.90, 6.65, 11.6, 0.015, BORDER_GRAY)
    _add_textbox(
        s1, 0.90, 6.76, 11.6, 0.35,
        text="Exact analytical 4QPM Hilbert model validated against coffee (r = 0.999995)  •  "
             "Earth-Sun twin photometry at 1.65 μm",
        font_size=11.0, italic=True, color=SLATE_MUTED,
    )
    s1.notes_slide.notes_text_frame.text = (
        "Part 2 extends MEFS_HWO26 Part 1 from an ideal clear aperture to a physical Stage-1 "
        "4QPM coronagraph paired with Stage-2 MEFS photonic modal projection at 1.65 um."
    )

    # =========================================================================
    # SLIDE 2: TWO-STAGE ARCHITECTURE & SIMULATION METHODOLOGY
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s2,
        "Two-Stage 4QPM + MEFS Architecture & Exact Simulation Model",
        2,
        "Overview of the two-stage optical chain: Stage 1 (4QPM) removes the on-axis star and "
        "limits the field of view; Stage 2 (MEFS inside 3 l/D) projects out resolved-star "
        "leakage modes to achieve 10^9 raw contrast while maximizing planet throughput.",
    )
    s2.shapes.add_picture(
        str(fig_dir / "slide2_architecture.png"), Inches(0.50), Inches(0.86), width=Inches(12.33)
    )

    c1 = _add_card(
        s2, 0.50, 4.22, 3.92, 2.66,
        "1. Exact Analytical 4QPM Engine", BG_SLATE, BORDER_GRAY, NAVY,
    )
    _add_bullets(
        c1,
        [
            ("Zero FFT aliasing:", "2D Hilbert polynomial map H_u H_v on unit disk (deg ≤ 44)."),
            ("Exact on-axis null:", "M(0,0) = 0 identically (Rouan+ 2000), no 10⁻⁴ edge floor."),
            ("Validated vs. coffee:", "Pixel correlation 0.99998–0.999995 against 4096² FITS."),
            ("Polar quadrature:", "36×96 pupil & 24×64 aperture nodes (Airy EE err 1.8×10⁻¹⁵)."),
        ],
        font_size=11.2, space_after=4.0,
    )

    c2 = _add_card(
        s2, 4.70, 4.22, 3.92, 2.66,
        "2. Convex Modal Projection", BG_BLUE, BORDER_BLUE, BLUE,
    )
    _add_bullets(
        c2,
        [
            ("Unit-norm photonic port:", "Maximize η_p = |w† e_p|² subject to ||w||₂ = 1."),
            ("Exact global optimum:", "w(λ) = (I + λ C★)⁻¹ e_p / ||·||₂ via thin SVD of S."),
            ("Raw contrast target:", "η_p / η★ = 10⁹ (also checked 1/η★ = 10⁹; Δη_p = 0.1%)."),
            ("Self-adjoint sky map:", "Back-propagating w gives exact T_w(x,y) (err < 10⁻¹¹)."),
        ],
        font_size=11.2, space_after=4.0,
    )

    c3 = _add_card(
        s2, 8.90, 4.22, 3.92, 2.66,
        "3. Earth-Sun Scene (1.65 μm)", BG_RED, BORDER_RED, CRIMSON,
    )
    _add_bullets(
        c3,
        [
            ("Geometry:", "r★ = 0.01 λ/D; Earth twin at 1.5 λ/D (45° diagonal, quad.)."),
            ("Scale invariance:", "Fixing 1 AU = 1.5 λ/D makes B/P independent of D and d."),
            ("coffee baseline:", "A_g = 0.33 (C_p = 1.92×10⁻¹⁰), μ_z = 22.95, μ_ez1 = 22.53."),
            ("H-band 1.65 μm:", "A_g = 0.22 (C_p = 1.28×10⁻¹⁰) + 1.30× NIR dust reddening."),
        ],
        font_size=11.2, space_after=4.0,
    )

    # =========================================================================
    # SLIDE 3: STAGE 1 (4QPM) POST-CORONAGRAPH FOCAL PLANE
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s3,
        "Stage 1 (4QPM): High Planet Transmission but Severe Resolved-Star Leak",
        3,
        "Stage 1 4QPM transmits 84.1% of the planet at 1.5 l/D diagonal (76.2% inside the 3 l/D "
        "aperture), but leaks 5.0e-5 of the r_star = 0.01 l/D star (1.65e-5 inside the aperture), "
        "giving zero 10^9-contrast throughput without Stage-2 modal nulling.",
    )
    s3.shapes.add_picture(
        str(fig_dir / "slide3_stage1_4qpm.png"), Inches(0.46), Inches(0.86), width=Inches(12.40)
    )

    # Bottom 2-column summary strip
    c3l = _add_card(
        s3, 0.50, 4.92, 6.00, 1.96,
        "Why Classical 4QPM Fails Alone at r★ = 0.01 λ/D",
        BG_RED, BORDER_RED, CRIMSON, accent_side="left", title_size=13.0,
    )
    _add_bullets(
        c3l,
        [
            ("2nd-order θ² leak:", "Total star leakage is exact T★ = ⟨ρ²⟩ = ½ r★² = 5.00×10⁻⁵."),
            ("Overlap with 3 λ/D aperture:", "33% of leaked starlight (1.65×10⁻⁵) enters the "
             "planet aperture, peaking at ~0.6 λ/D."),
            ("Zero classical throughput:", "Matches coffee (4QPM_peak_rs0p01.txt = 0% at 10¹⁰); "
             "naive matched filter stalls at 5.9×10⁵ contrast."),
        ],
        font_size=11.5, space_after=4.0,
    )

    c3r = _add_card(
        s3, 6.80, 4.92, 6.02, 1.96,
        "Why 4QPM Is an Ideal Stage 1 for MEFS",
        BG_BLUE, BORDER_BLUE, BLUE, accent_side="left", title_size=13.0,
    )
    _add_bullets(
        c3r,
        [
            ("Outstanding IWA & throughput:", "84.1% total planet flux at 1.5 λ/D (76.2% inside "
             "the 3 λ/D aperture; no central mask obscuration)."),
            ("Exact coffee agreement:", "Analytical Hilbert 4QPM matches coffee 4096² FITS "
             "PSFs to r = 0.999995 (1 λ/D) and r = 0.999981 (0.01 λ/D)."),
            ("Low-rank coherent leak:", "Star leakage inside 3 λ/D is spatially coherent and "
             "concentrated in just 1–2 dominant modes."),
        ],
        font_size=11.5, space_after=4.0,
    )

    # =========================================================================
    # SLIDE 4: LOW-RANK STELLAR COHERENCE EIGENMODES
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s4,
        "Resolved-Star Leakage Is Low-Rank: Only 1 Mode Blocks 10⁹ Contrast",
        4,
        "Eigendecomposition of the stellar mutual coherence matrix C_star inside the 3 l/D "
        "aperture reveals a steep ~10^-5 drop per Taylor order. Mode u_1 is antisymmetric and "
        "completely orthogonal to the planet; nulling only Mode u_0 jumps contrast past 10^9.",
    )
    s4.shapes.add_picture(
        str(fig_dir / "slide4_star_eigenmodes.png"), Inches(0.55), Inches(0.84), height=Inches(4.62)
    )

    # Bottom callout bar
    _add_rect(s4, 0.50, 5.56, 12.33, 1.32, BG_BLUE, BORDER_BLUE, line_pt=1.2, rounded=True)
    _add_rect(s4, 0.50, 5.59, 0.08, 1.26, BLUE)
    tb4 = _add_textbox(s4, 0.72, 5.66, 11.95, 1.15)
    _add_bullets(
        tb4.text_frame,
        [
            ("Exact 4QPM symmetry gift:", "1st-order tilts produce only 2 modes (u₀, u₁); "
             "antisymmetric u₁ has ZERO overlap with the 45° planet (6×10⁻³¹)."),
            ("2nd-order astigmatism null:", "4QPM also nulls (u² − v²), leaving only 2 modes "
             "(u₂, u₃) at σ ≈ 1–3×10⁻¹⁰ (40.6% planet overlap — untouched at 10⁹!)."),
            ("Minimal throughput cost:", "Suppressing u₀ costs only 9.5% planet flux "
             "(76.2% → 67.1%) while improving raw contrast by 1,686× (5.9×10⁵ → 10⁹)."),
        ],
        font_size=11.6, space_after=4.0,
    )

    # =========================================================================
    # SLIDE 5: OPTIMAL MEFS MODE & EXACT SKY COUPLING MAP
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s5,
        "Optimal MEFS Projection Mode w_opt & Exact Sky Coupling Map T_w(x, y)",
        5,
        "Since the post-4QPM field on the 45-deg diagonal is purely real (max |Im| = 4e-17), "
        "w_opt is a clean signed real field with a negative starward sidelobe that carves a deep "
        "10^-9 null across the 0.01 l/D stellar disk while retaining 67.1% peak planet coupling.",
    )
    s5.shapes.add_picture(
        str(fig_dir / "slide5_optimal_mode_and_sky.png"),
        Inches(0.46), Inches(0.86), width=Inches(12.40),
    )

    # Bottom before/after comparison cards
    c5l = _add_card(
        s5, 0.50, 5.02, 5.95, 1.86,
        "Naive Planet Matched Filter (λ = 0)", BG_RED, BORDER_RED, CRIMSON,
        accent_side="left", title_size=13.0,
    )
    _add_bullets(
        c5l,
        [
            ("Planet throughput:", "η_p = 76.23% (all planet light entering 3 λ/D aperture)."),
            ("Star leakage:", "η★ = 1.285×10⁻⁶  →  Raw contrast only 5.93×10⁵ (star-dominated!)."),
            ("Background coupling:", "Ω_zodi = 1.115 (λ/D)²; 1z exozodi Ω_ez(60°) = 2.247."),
        ],
        font_size=11.5, space_after=4.0,
    )

    c5r = _add_card(
        s5, 6.82, 5.02, 6.00, 1.86,
        "Optimal MEFS Mode w_opt (10⁹ Raw Contrast)", BG_TEAL, BORDER_TEAL, TEAL,
        accent_side="left", title_size=13.0,
    )
    _add_bullets(
        c5r,
        [
            (
                "Planet throughput:",
                "η_p = 67.05% (88.0% of aperture light; 92.0% Lyot pupil fill).",
            ),
            (
                "Star null:",
                "η★ = 6.705×10⁻¹⁰  →  Exact 1.00×10⁹ raw contrast (0.1% diff vs 1/η★=10⁹).",
            ),
            (
                "Bonus exozodi suppression:",
                "Starward null cuts 1z exozodi coupling by 28% (2.25 → 1.62)!",
            ),
        ],
        font_size=11.5, space_after=4.0,
    )

    # =========================================================================
    # SLIDE 6: PARETO FRONTIER & PHOTONIC HARDWARE REQUIREMENTS
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s6,
        "Throughput–Contrast Pareto Frontier & Photonic Hardware Requirements",
        6,
        "The Pareto curve exhibits a broad flat plateau from 10^8 to 4.6x10^9 raw contrast "
        "(68% to 66.5% throughput) before the Mode-2 cliff. Only 6-19 Slepian photonic "
        "lantern modes are required to match the continuum 3 l/D aperture performance.",
    )
    s6.shapes.add_picture(
        str(fig_dir / "slide6_pareto_hardware.png"), Inches(0.46), Inches(0.86), width=Inches(12.40)
    )

    c6_1 = _add_card(
        s6, 0.50, 5.02, 3.92, 1.86,
        "Plateau & Mode-2 Cliff", BG_SLATE, BORDER_GRAY, NAVY, title_size=12.8,
    )
    _add_bullets(
        c6_1,
        [
            ("10⁹ target:", "η_p = 67.05%, η★ = 6.71×10⁻¹⁰."),
            ("4.6×10⁹ knee:", "Full u₀ null gives η_p = 66.54% (only −0.5%!) & 4.6× less star."),
            ("10¹⁰ contrast:", "Requires attenuating u₂ → η_p = 56.6% (still viable!)."),
        ],
        font_size=11.2, space_after=3.5,
    )

    c6_2 = _add_card(
        s6, 4.70, 5.02, 3.92, 1.86,
        "Low Photonic Mode Count", BG_BLUE, BORDER_BLUE, BLUE, title_size=12.8,
    )
    _add_bullets(
        c6_2,
        [
            ("3-mode lantern:", "Already hits 10⁹ contrast at 56.1% throughput."),
            ("6-mode lantern:", "Reaches 65.3% throughput (97.6% of w_opt energy)."),
            ("19-mode lantern:", "67.05% — indistinguishable from continuum (99.996%)."),
        ],
        font_size=11.2, space_after=3.5,
    )

    c6_3 = _add_card(
        s6, 8.90, 5.02, 3.92, 1.86,
        "Practical Stage-2 Specs", BG_TEAL, BORDER_TEAL, TEAL, title_size=12.8,
    )
    _add_bullets(
        c6_3,
        [
            ("Modest chip contrast:", "Stage 2 only needs ~1.7×10³ nulling on top of 4QPM."),
            ("Lyot stop margin:", "95% Lyot stop retains 57.4% η_p at 10⁹ contrast."),
            ("Single science port:", "Bright port captures rejected u₀ for closed-loop WFS/C."),
        ],
        font_size=11.2, space_after=3.5,
    )

    # =========================================================================
    # SLIDE 7: ZODI & EXOZODI COUPLING PHYSICS AT 1.65 UM
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s7,
        "Zodiacal & Exozodiacal Coupling: Staying Near the 4/π Single-Mode Floor",
        7,
        "Exact Parseval and log-polar Gauss-Legendre integrations show MEFS achieves an effective "
        "zodi solid angle of 1.634 (l/D)^2 per unit planet flux (only 1.28x the Part-1 absolute "
        "floor 4/pi). Inner hot exozodi dust (<0.5 l/D) is suppressed so 1.65 um thermal "
        "is only 0.25% of scattered exozodi.",
    )
    s7.shapes.add_picture(
        str(fig_dir / "slide7_zodi_exozodi_maps.png"),
        Inches(0.46), Inches(0.86), width=Inches(12.40),
    )

    c7l = _add_card(
        s7, 0.50, 4.92, 6.20, 1.96,
        "Exact Photometric Scaling at 1.5 λ/D (Distance & D Cancel!)",
        BG_SLATE, BORDER_GRAY, NAVY, accent_side="left", title_size=12.8,
    )
    _add_bullets(
        c7l,
        [
            ("Exact cancellation:", "With 1 AU = 1.5 λ/D, sky area (λ/D)² = (1 / 1.5 d_pc)² "
             "cancels F_p ∝ 1/d_pc² identically → B/P is independent of D and distance d!"),
            ("HWO physical examples at 1.65 μm:", "D = 6 m (λ/D = 56.7 mas) ↔ d = 11.8 pc;  "
             "D = 8 m (λ/D = 42.5 mas) ↔ d = 15.7 pc."),
            ("Why 1.65 μm is background-rich:", "Compared to 0.55 μm (4.5 λ/D), the 1/ρ_p² "
             "scaling boosts zodi & exozodi per (λ/D)² by 9×."),
        ],
        font_size=11.1, space_after=3.5,
    )

    c7r = _add_card(
        s7, 6.96, 4.92, 5.86, 1.96,
        "1.65 μm Dust Physics & Model Parameters (from coffee)",
        BG_BLUE, BORDER_BLUE, BLUE, accent_side="left", title_size=12.8,
    )
    _add_bullets(
        c7r,
        [
            ("coffee / Guyon+ (2006) solar-color:", "R⊕ = 6400 km, A_g = 0.33 (C_p = 1.92×10⁻¹⁰), "
             "median zodi μ_V = 22.95 (|β|≈30°), 1z exozodi μ_ez1 = 22.53, r⁻²·³⁴ (0.02–5 HZ)."),
            ("H-band 1.65 μm color adjustment:", "Continuum Earth A_g = 0.22 (C_p = 1.28×10⁻¹⁰) "
             "and Leinert+ (1998) NIR dust reddening 1.30× → 1.95× higher dust/planet ratio."),
            (
                "Thermal check (T ≤ 1500 K):",
                "4QPM+MEFS inner null keeps hot-dust thermal at 0.25%.",
            ),
        ],
        font_size=11.1, space_after=3.5,
    )

    # =========================================================================
    # SLIDE 8: COMPLETE BACKGROUND BUDGET & SPECTROSCOPIC SNR
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s8,
        "Quantitative Background Budget (10⁹ Contrast) & Spectroscopic SNR",
        8,
        "Full coupled background-to-planet ratios at 10^9 raw contrast. Even at 1 zodi (i=60 deg), "
        "zodi + exozodi (6.8x to 13.2x planet) exceed the 10^9 starlight leak (5.2x to 7.8x). "
        "Operating at the Mode-0 knee (~4.6e9) cuts starlight 4.6x for +20% SNR (1.44x faster).",
    )

    # Compact crisp quantitative table on top half
    tbl_rows = [
        ["Coupled Component (Relative to Coupled Planet = 1×)",
         "Model-Indep.\nΩ / η_p [(λ/D)²]",
         "coffee Baseline\n(A_g=0.33, solar)",
         "H-Band 1.65 μm\n(A_g=0.22, 1.3× red)",
         "Notes / Range"],
        ["Local Zodiacal Light (median |β| ≈ 30°)",
         f"{opt['omega_zodi_over_eta_p']:.3f} (1.28× 4/π)",
         f"{bc['zodi_over_planet']:.2f}×",
         f"{bh['zodi_over_planet']:.2f}×",
         "Pole 1.57×  |  Ecliptic 4.10× (coffee)"],
        ["Exozodi — 1 zodi (i = 60°, planet at max elong.)",
         f"{opt['omega_ez_1z_inc60_over_eta_p']:.3f}",
         f"{bc['exozodi_1z_inc60_over_planet']:.2f}×",
         f"{bh['exozodi_1z_inc60_over_planet']:.2f}×",
         "Face-on i=0°: 2.91× (coffee) / 5.68× (H)"],
        ["Exozodi — 3 zodi (i = 60°, HWO/HOSTS median)",
         f"{3.0 * opt['omega_ez_1z_inc60_over_eta_p']:.3f}",
         f"{bc['exozodi_3z_inc60_over_planet']:.2f}×",
         f"{bh['exozodi_3z_inc60_over_planet']:.2f}×",
         "10 zodi: 46.5× (coffee) / 90.8× (H)"],
        ["Zodi + Exozodi Subtotal (1 zodi  /  3 zodi)",
         "—",
         f"{bc['zodi_plus_1z_ez60_over_planet']:.2f}× / "
         f"{bc['zodi_plus_3z_ez60_over_planet']:.2f}×",
         f"{bh['zodi_plus_1z_ez60_over_planet']:.2f}× / "
         f"{bh['zodi_plus_3z_ez60_over_planet']:.2f}×",
         "Dominates over 10⁹ star leak!"],
        ["Residual Starlight Leak (at 10⁹ raw contrast)",
         "η★/η_p = 10⁻⁹",
         f"{bc['star_over_planet']:.2f}×",
         f"{bh['star_over_planet']:.2f}×",
         "At 4.6×10⁹ knee: drops to 1.12× / 1.68×"],
        ["TOTAL Coupled Background (1 zodi  /  3 zodi)",
         "—",
         f"{bc['total_bg_1z_inc60_over_planet']:.2f}× / "
         f"{bc['total_bg_3z_inc60_over_planet']:.2f}×",
         f"{bh['total_bg_1z_inc60_over_planet']:.2f}× / "
         f"{bh['total_bg_3z_inc60_over_planet']:.2f}×",
         "1.44× faster exposure at 4.6×10⁹ knee"],
    ]

    t_shape = s8.shapes.add_table(
        len(tbl_rows), 5, Inches(0.50), Inches(0.84), Inches(12.33), Inches(2.90)
    )
    table = t_shape.table
    col_widths = [Inches(4.05), Inches(1.68), Inches(1.88), Inches(1.92), Inches(2.80)]
    for ci, cw in enumerate(col_widths):
        table.columns[ci].width = cw

    for ri, row in enumerate(tbl_rows):
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            if ri == 0:
                _style_table_cell(
                    cell, val, font_size=9.8, bold=True, color=WHITE, fill_color=NAVY,
                    align=PP_ALIGN.LEFT if ci in (0, 4) else PP_ALIGN.CENTER,
                )
            elif ri in (4, 6):
                fc = BG_BLUE if ri == 6 else BG_TEAL
                col = NAVY if ri == 6 else TEAL
                _style_table_cell(
                    cell, val, font_size=9.8, bold=True, color=col, fill_color=fc,
                    align=PP_ALIGN.LEFT if ci in (0, 4) else PP_ALIGN.CENTER,
                )
            else:
                fc = WHITE if ri % 2 == 1 else BG_SLATE
                col = CRIMSON if (ri == 5 and ci in (2, 3)) else SLATE_DARK
                _style_table_cell(
                    cell, val, font_size=9.6, bold=(ci in (0, 2, 3)), color=col, fill_color=fc,
                    align=PP_ALIGN.LEFT if ci in (0, 4) else PP_ALIGN.CENTER,
                )

    # Bottom 2-panel stacked bar + SNR curve
    s8.shapes.add_picture(
        str(fig_dir / "slide8_budget_and_snr.png"), Inches(0.50), Inches(3.86), width=Inches(12.33)
    )

    # =========================================================================
    # SLIDE 9: KEY TAKEAWAYS & ROADMAP FOR HWO26
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_header_footer(
        s9,
        "Key Conclusions & Next Steps for HWO Coronagraphic MEFS",
        9,
        "Summary of the 4 main quantitative findings and concrete next modeling steps toward "
        "broadband HWO performance and full target-survey yield evaluation.",
    )

    kpis = [
        (
            "67.1%", "Planet Throughput @ 10⁹",
            "vs. 0% for 4QPM alone;\nonly 6–19 lantern modes", NAVY, BG_SLATE, BORDER_GRAY,
        ),
        (
            "1.28×", "Single-Mode Zodi Limit",
            "Ω_zodi / η_p = 1.63 (λ/D)²\nvs. exact 4/π = 1.273 floor", TEAL, BG_TEAL, BORDER_TEAL,
        ),
        (
            "6.8×–13.2×", "Zodi + 1z Exozodi / P",
            "Exceeds 10⁹ star leak;\n16×–31× at 3 zodi (i=60°)", CRIMSON, BG_RED, BORDER_RED,
        ),
        (
            "1.44×", "Faster at Mode-0 Knee",
            "C ≈ 4.6×10⁹ gives η_p = 66.5%\n& 4.6× less starlight", BLUE, BG_BLUE, BORDER_BLUE,
        ),
    ]
    for i, (big, hdr, sub, col, fc, bc_col) in enumerate(kpis):
        kx = 0.50 + i * 3.13
        _add_rect(s9, kx, 0.94, 2.94, 1.98, fc, bc_col, line_pt=1.3, rounded=True)
        _add_rect(s9, kx + 0.02, 0.94, 2.90, 0.08, col)
        _add_textbox(
            s9, kx + 0.10, 1.10, 2.74, 0.62,
            text=big, font_size=30.0, bold=True, color=col, align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            s9, kx + 0.10, 1.75, 2.74, 0.32,
            text=hdr, font_size=12.0, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            s9, kx + 0.10, 2.10, 2.74, 0.72,
            text=sub, font_size=10.5, color=SLATE_MID, align=PP_ALIGN.CENTER,
        )

    c9l = _add_card(
        s9, 0.50, 3.18, 6.02, 3.68,
        "Core Scientific Findings (Monochromatic 1.65 μm)",
        BG_SLATE, BORDER_GRAY, NAVY, accent_side="left", title_size=14.0,
    )
    _add_bullets(
        c9l,
        [
            ("4QPM + MEFS synergy:", "A simple 2nd-order 4QPM (84% throughput at 1.5 λ/D) becomes "
             "insensitive to r★ = 0.01 λ/D stars once MEFS nulls one symmetric leakage mode u₀."),
            ("Near-optimal background floor:", "MEFS retains 67.1% throughput with only a 1.28× "
             "zodi penalty over the Part-1 floor 4/π — vastly beating classical apertures/IFS."),
            ("Astrophysical dust dominates at 1.5 λ/D:", "Zodi + exozodi (6.8×–13.2× at 1 zodi; "
             "16×–31× at 3 zodi) already exceed 10⁹ starlight leakage. Hot dust thermal is <0.3%."),
            ("Natural operating point (~4.6×10⁹):", "Fully nulling u₀ cuts starlight 4.6× to "
             "1.1×–1.7× planet for just −0.5% throughput, boosting photon-noise SNR by +20%."),
        ],
        font_size=12.0, space_after=7.0,
    )

    c9r = _add_card(
        s9, 6.80, 3.18, 6.03, 3.68,
        "Next Modeling Steps Toward HWO End-to-End Yield",
        BG_BLUE, BORDER_BLUE, BLUE, accent_side="left", title_size=14.0,
    )
    _add_bullets(
        c9r,
        [
            ("1. Broadband chromaticity:", "Add 4QPM phase-shift dispersion & λ/D scaling across "
             "15–20% H-band (plus achromatic vortex / PIAAC Stage-1 trade study)."),
            ("2. Joint SNR-optimal modal projection:", "Optimize w directly against total "
             "covariance C_tot = F★ C★ + C_zodi + C_exozodi (not raw star contrast alone)."),
            ("3. WFE, jitter & WFS/C bright ports:", "Inject realistic HWO low-order/mid-order "
             "speckles and verify real-time self-calibration via rejected star modes."),
            ("4. Full HWO survey yield comparison:", "Plug coronagraphic MEFS into the coffee "
             "Hipparcos FGK catalog to quantify NIR spectroscopy exposure-time gains vs. IFS."),
        ],
        font_size=12.0, space_after=7.0,
    )

    prs.save(str(out_pptx))
    print(f"Saved presentation to {out_pptx}")


def main() -> None:
    t0 = time.time()
    out_dir = SCRIPT_DIR / "mefs_4qpm_output"
    fig_dir = out_dir / "slide_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "mefs_4qpm_results.json"
    out_pptx = out_dir / "MEFS_4QPM_1p65um_Report.pptx"

    print("1. Computing exact 2D fields, eigenmodes, and Lyot sweep for slides...")
    data = compute_slide_data(res_path)

    print("2. Rendering bespoke high-DPI figures (250-260 DPI)...")
    make_slide2_architecture(fig_dir / "slide2_architecture.png")
    make_slide3_stage1(data, fig_dir / "slide3_stage1_4qpm.png")
    make_slide4_eigenmodes(data, fig_dir / "slide4_star_eigenmodes.png")
    make_slide5_optimal_mode(data, fig_dir / "slide5_optimal_mode_and_sky.png")
    make_slide6_pareto_hardware(data, fig_dir / "slide6_pareto_hardware.png")
    make_slide7_zodi_exozodi(data, fig_dir / "slide7_zodi_exozodi_maps.png")
    make_slide8_budget_snr(data, fig_dir / "slide8_budget_and_snr.png")

    print("3. Assembling 9-slide PowerPoint deck (MEFS_HWO26 style)...")
    build_presentation(data, fig_dir, out_pptx)
    print(f"Completed in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
