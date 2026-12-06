#!/usr/bin/env python3
"""Render HD broadband wavelength-sweep video & slide GIF for 107 Piscium (4QPM).

Produces a 100-frame (20 sub-bands x 5 Gauss-Legendre nodes, 1.00-1.80 um)
1920x1080 animation for Ideal Achromatic pi-Step 4QPM + Dual 32x32 DM + MEFS.
Holds the orthogonal x=0 and y=0 4QPM seams and 45-deg planet position fixed
in physical l_1.65/D (and F/50 um) coordinates while finite-star speckles,
the 1.0 l/D scalebar, and the 3.0 l_sub/D MEFS aperture expand with lambda.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter, LogFormatterMathtext
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from optics_4qpm_core import (
    CORE_STREHL_RADIUS_LD,
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    MEFS_APERTURE_RADIUS_LD,
    N_DM_ACT,
    PLANET_PA_4QPM_DEG,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
    solve_polychromatic_mefs_max_snr,
)

# Paths & Target Specification
SIM_DIR = Path(__file__).resolve().parent
OUT_DIR = SIM_DIR / "output"
STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE3_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"
STAGE3_JSON = OUT_DIR / "stage3_4qpm_dm_summary.json"
SURVEY_JSON = OUT_DIR / "survey_4qpm_3way_r500.json"

VIDEO_DIR = OUT_DIR / "videos"
FIG_DIR = OUT_DIR / "figures"
PANEL_DIR = FIG_DIR / "panels"
TMP_FRAME_DIR = VIDEO_DIR / "_frames_4qpm_107_Piscium"

OUT_MP4 = VIDEO_DIR / "01_4qpm_wavelength_sweep_107_Piscium.mp4"
OUT_GIF = FIG_DIR / "anim_4qpm_wavelength_sweep_107_Piscium.gif"

TARGET_TIC = 113710966
DM_BIN_INDEX = 3  # rho = 1.6 l_1.65/D bin
DARK_FLOOR = 1.0e-4
DARK_KEY = "1e-4"
F_NUM = 50.0  # F/50 plate scale: 1 l/D = 50 * lam_um [um]
UM_PER_REF_LD = F_NUM * LAM_REF_UM  # 82.5 um per l_1.65/D
MAS_PER_REF_LD = 56.720  # 1.65 um / 6.0 m in mas

# Fixed Physical Focal-Plane Extents [l_1.65/D] (square 6.0 x 6.0)
FOV_MIN, FOV_MAX = -2.2, 3.8
N_FOV = 201
MODE_HALF_BOX = 1.8
N_MODE_GRID = 241
N_DH_CORE = 44

# Shared Presentation Palette
HEX_NAVY = "#0F2942"
HEX_NAVY_PILL = "#163B5E"
HEX_TEAL = "#0D9488"
HEX_CYAN = "#2DD4BF"
HEX_CYAN_LIGHT = "#38BDF8"
HEX_BLUE = "#2563EB"
HEX_CRIMSON = "#DC2626"
HEX_AMBER = "#D97706"
HEX_GOLD = "#FDE047"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_LIGHT = "#CBD5E1"
HEX_BG_CARD = "#F8FAFC"
HEX_BG_ROW_ALT = "#EEF2F7"
HEX_WHITE = "#FFFFFF"

# Keyframe indices: center GL node (j=2) of sub-bands b=0, 10, 19
KEYFRAME_MAP: dict[int, Path] = {
    2: PANEL_DIR / "wf_frame_1p01um.png",
    52: PANEL_DIR / "wf_frame_1p36um.png",
    97: PANEL_DIR / "wf_frame_1p77um.png",
}

_SB_STATE: dict[str, Any] = {}
_FR_STATE: dict[str, Any] = {}


def _configure_matplotlib() -> None:
    """Apply crisp publication-grade rcParams."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.95,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "axes.labelcolor": "#1E293B",
            "figure.facecolor": HEX_WHITE,
            "axes.facecolor": HEX_WHITE,
        }
    )


def _fmt_sci(val: float, digits: int = 2) -> str:
    """Format positive float cleanly as mantissa e+exp."""
    if val <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(val)))
    mant = val / (10.0 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f}e{exp:+d}"


def _fmt_rej(val: float) -> str:
    """Format large star-rejection ratio as X.XX x 10^N."""
    if val <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(val)))
    mant = val / (10.0 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return f"{mant:.2f} × 10$^{{{exp}}}$"


def _fmt_hr(val: float, compact: bool = False) -> str:
    """Format exposure time in hours."""
    unit = "h" if compact else " h"
    if val < 10.0:
        return f"{val:.2f}{unit}"
    if val < 100.0:
        return f"{val:.1f}{unit}"
    return f"{val:.0f}{unit}"


def _ref_to_f50_um(val: np.ndarray | float) -> np.ndarray | float:
    """Convert physical focal-plane l_1.65/D coordinate to F/50 um."""
    return val * UM_PER_REF_LD


def _f50_um_to_ref(val: np.ndarray | float) -> np.ndarray | float:
    """Convert F/50 focal-plane um coordinate to physical l_1.65/D."""
    return val / UM_PER_REF_LD


def _init_subband_worker(
    r_lyot: float,
    z1_m: float,
    z2_m: float,
    a1_um: np.ndarray,
    a2_um: np.ndarray,
    cat_target: dict[str, Any],
) -> None:
    """Initialize 4QPM propagator and MEFS engine once per sub-band worker."""
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    _SB_STATE["mefs"] = BroadbandMefs4qpmEngine(prop)
    _SB_STATE["z1_m"] = float(z1_m)
    _SB_STATE["z2_m"] = float(z2_m)
    _SB_STATE["a1_um"] = a1_um
    _SB_STATE["a2_um"] = a2_um
    _SB_STATE["target"] = cat_target


def _solve_one_subband(sb: dict[str, Any]) -> dict[str, Any]:
    """Solve exact polychromatic 4QPM MEFS mode w_b and project |w_2D|."""
    mefs: BroadbandMefs4qpmEngine = _SB_STATE["mefs"]
    target: dict[str, Any] = _SB_STATE["target"]
    rho_p = float(target["rho_p_ld"])
    r_star = float(target["r_star_ld"])
    lam_c = float(sb["lam_c"])

    scene = mefs.build_subband_scene(
        sb,
        rho_p,
        r_star,
        _SB_STATE["a1_um"],
        _SB_STATE["a2_um"],
        _SB_STATE["z1_m"],
        _SB_STATE["z2_m"],
    )
    rates_gl = broadband_target_rates(target, sb["lam_gl"], r_spec=500.0)
    sol = solve_polychromatic_mefs_max_snr(scene, rates_gl, DARK_FLOOR)
    w_opt = sol["w"]

    # Project continuous focal-plane mode onto fixed physical [-1.8, +1.8] box
    scale_sub = lam_c / LAM_REF_UM
    r_phys_sub = MEFS_APERTURE_RADIUS_LD * scale_sub
    c_mode = np.linspace(-MODE_HALF_BOX, MODE_HALF_BOX, N_MODE_GRID)
    dxg, dyg = np.meshgrid(c_mode, c_mode, indexing="ij")
    in_ap = (dxg ** 2 + dyg ** 2) <= (r_phys_sub ** 2)

    w_pts = (mefs.Q_K @ w_opt) / mefs.sqrt_dA_ap
    p_src = np.column_stack([mefs.dx_ap, mefs.dy_ap])
    p_dst = np.column_stack([dxg[in_ap] / scale_sub, dyg[in_ap] / scale_sub])
    w_re = griddata(p_src, w_pts.real, p_dst, method="cubic")
    w_im = griddata(p_src, w_pts.imag, p_dst, method="cubic")
    bad = ~np.isfinite(w_re) | ~np.isfinite(w_im)
    if np.any(bad):
        w_re[bad] = griddata(p_src, w_pts.real, p_dst[bad], method="nearest")
        w_im[bad] = griddata(p_src, w_pts.imag, p_dst[bad], method="nearest")

    w_mag = np.full(in_ap.shape, np.nan, dtype=np.float64)
    w_mag[in_ap] = np.hypot(w_re, w_im)
    pk = float(np.nanmax(w_mag))
    if pk > 0.0:
        w_mag /= pk

    return {
        "b": int(sb["idx"]),
        "lam_c": lam_c,
        "lam_lo": float(sb["lam_lo"]),
        "lam_hi": float(sb["lam_hi"]),
        "r_phys_sub": float(r_phys_sub),
        "eta_p": float(sol["eta_p"]),
        "eta_star": float(sol["eta_star"]),
        "raw_contrast": float(sol["raw_contrast"]),
        "t_snr10_hr": float(sol["t_10"]) / 3600.0,
        "w_mag_norm": w_mag.astype(np.float32),
    }


def _init_frame_worker(payload: dict[str, Any]) -> None:
    """Initialize 2D Dual-DM 4QPM propagator and shared grids per worker."""
    _configure_matplotlib()
    prop = DualDm4qpmPropagator(
        r_lyot=float(payload["r_lyot"]), n_grid=256, n_pup=96
    )
    _FR_STATE["prop"] = prop
    _FR_STATE["payload"] = payload
    _FR_STATE["a_zero"] = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    coords = np.linspace(FOV_MIN, FOV_MAX, N_FOV)
    _FR_STATE["cx"] = coords
    _FR_STATE["cy"] = coords
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    _FR_STATE["gx"] = gx
    _FR_STATE["gy"] = gy

    # Precompute fine dark-hole & Core Strehl local grid (matches optics_4qpm_core)
    dh_r = MEFS_APERTURE_RADIUS_LD + 0.05
    dx_dh = 2.0 * dh_r / N_DH_CORE
    xdh0 = (np.arange(N_DH_CORE, dtype=np.float64) - 0.5 * (N_DH_CORE - 1)) * dx_dh
    xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
    _FR_STATE["xdh0"] = xdh0
    _FR_STATE["core_mask"] = (xxd ** 2 + yyd ** 2) <= (CORE_STREHL_RADIUS_LD ** 2)
    _FR_STATE["dA_dh"] = dx_dh ** 2
    _FR_STATE["e_pup_tot"] = float(np.sum(prop.p_ent ** 2)) * (prop.dx_pup ** 2)


def _draw_planet_ticks(
    ax: Any,
    x0: float,
    y0: float,
    r_in: float,
    r_out: float,
    color: str = HEX_GOLD,
    lw: float = 1.5,
) -> None:
    """Draw 4 open crosshair ticks so the planet PSF peak stays unobstructed."""
    ax.plot([x0 - r_out, x0 - r_in], [y0, y0], color=color, lw=lw, zorder=6)
    ax.plot([x0 + r_in, x0 + r_out], [y0, y0], color=color, lw=lw, zorder=6)
    ax.plot([x0, x0], [y0 - r_out, y0 - r_in], color=color, lw=lw, zorder=6)
    ax.plot([x0, x0], [y0 + r_in, y0 + r_out], color=color, lw=lw, zorder=6)


def _draw_dynamic_scalebar(ax: Any, lam_um: float) -> None:
    """Draw live growing 1.0 l/D scalebar in fixed focal-plane coordinates."""
    bar_len_ref = lam_um / LAM_REF_UM
    bar_um_f50 = F_NUM * lam_um
    x0 = FOV_MIN + 0.22
    x1 = x0 + bar_len_ref
    y0 = FOV_MIN + 0.38
    cap = 0.11

    ax.plot([x0, x1], [y0, y0], color=HEX_WHITE, lw=2.6, zorder=8)
    ax.plot([x0, x0], [y0 - cap, y0 + cap], color=HEX_WHITE, lw=2.0, zorder=8)
    ax.plot([x1, x1], [y0 - cap, y0 + cap], color=HEX_WHITE, lw=2.0, zorder=8)
    ax.text(
        x0,
        y0 + 0.21,
        f"1.0 λ/D = {bar_um_f50:.1f} μm (F/50)",
        color=HEX_WHITE,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=9,
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#0F172A",
            "ec": "#64748B",
            "alpha": 0.84,
            "lw": 0.7,
        },
    )


def _add_f50_top_axis(
    ax: Any,
    ticks_um: list[int],
    label: str,
) -> Any:
    """Attach secondary top x-axis in F/50 focal-plane micrometers."""
    sec_x = ax.secondary_xaxis("top", functions=(_ref_to_f50_um, _f50_um_to_ref))
    sec_x.set_xticks(ticks_um)
    sec_x.set_xlabel(label, fontsize=8.0, color=HEX_SLATE_MID, labelpad=3.5)
    sec_x.tick_params(labelsize=7.7, colors=HEX_SLATE_MID, pad=2.0)
    return sec_x


def _render_one_frame(task: tuple[int, int, int, float]) -> dict[str, Any]:
    """Propagate Pre/Post-DM 4QPM PSFs at exact lam_um and render 1080p frame."""
    frame_idx, b_idx, _gl_idx, lam_um = task
    prop: DualDm4qpmPropagator = _FR_STATE["prop"]
    pl: dict[str, Any] = _FR_STATE["payload"]
    cx: np.ndarray = _FR_STATE["cx"]
    cy: np.ndarray = _FR_STATE["cy"]
    gx: np.ndarray = _FR_STATE["gx"]
    gy: np.ndarray = _FR_STATE["gy"]
    xdh0: np.ndarray = _FR_STATE["xdh0"]
    core_mask: np.ndarray = _FR_STATE["core_mask"]
    dA_dh: float = _FR_STATE["dA_dh"]
    e_pup_tot: float = _FR_STATE["e_pup_tot"]

    rho_p = float(pl["rho_p"])
    r_star = float(pl["r_star"])
    xp_ref = float(pl["xp_ref"])
    yp_ref = float(pl["yp_ref"])
    z1_m = float(pl["z1_m"])
    z2_m = float(pl["z2_m"])
    a1_um: np.ndarray = pl["a1_um"]
    a2_um: np.ndarray = pl["a2_um"]
    a_zero: np.ndarray = _FR_STATE["a_zero"]
    sb_info: dict[str, Any] = pl["subband_data"][b_idx]

    sc = LAM_REF_UM / lam_um
    rho_loc = rho_p * sc
    r_star_loc = r_star * sc
    xp_loc = xp_ref * sc
    yp_loc = yp_ref * sc
    r_phys_sub = float(sb_info["r_phys_sub"])

    x_loc = cx * sc
    y_loc = cy * sc

    # Propagate resolved stellar disk (3x8 GL quadrature, exact to <1e-15)
    xs_s, ys_s, ws_s = disk_quadrature(3, 8, radius=r_star_loc)
    ph_s = 1j * math.pi * (
        xs_s[:, None, None] * prop.uu[None, :, :]
        + ys_s[:, None, None] * prop.vv[None, :, :]
    )
    e_s_b = prop.p_ent[None, :, :] * np.exp(ph_s)
    el_pre, _ = prop.propagate_to_lyot_batch(e_s_b, lam_um, a_zero, a_zero, 0.0, 0.0)
    el_post, _ = prop.propagate_to_lyot_batch(e_s_b, lam_um, a1_um, a2_um, z1_m, z2_m)
    ef_pre = prop.propagate_to_focal_grid(el_pre, x_loc, y_loc)
    ef_post = prop.propagate_to_focal_grid(el_post, x_loc, y_loc)
    im_star_pre = (
        np.sum(ws_s[:, None, None] * (np.abs(ef_pre) ** 2), axis=0) / prop.i_peak_lyot
    )
    im_star_post = (
        np.sum(ws_s[:, None, None] * (np.abs(ef_post) ** 2), axis=0) / prop.i_peak_lyot
    )

    # Propagate 1e-5 companion planet along 45 deg diagonal (Pre-DM & Post-DM)
    ein_p = prop.p_ent * np.exp(1j * math.pi * (xp_loc * prop.uu + yp_loc * prop.vv))
    elp_pre, _ = prop.propagate_to_lyot(ein_p, lam_um, a_zero, a_zero, 0.0, 0.0)
    elp_post, _ = prop.propagate_to_lyot(ein_p, lam_um, a1_um, a2_um, z1_m, z2_m)
    im_pl_pre = (
        np.abs(prop.propagate_to_focal_grid(elp_pre, x_loc, y_loc)) ** 2
    ) / prop.i_peak_lyot
    im_pl_post = (
        np.abs(prop.propagate_to_focal_grid(elp_post, x_loc, y_loc)) ** 2
    ) / prop.i_peak_lyot

    # Exact Core Strehl (r <= 0.7 l/D) Pre-DM vs Post-DM
    ec_pre = prop.propagate_to_focal_grid(elp_pre, xp_loc + xdh0, yp_loc + xdh0)
    ec_post = prop.propagate_to_focal_grid(elp_post, xp_loc + xdh0, yp_loc + xdh0)
    core_pre = float(np.sum((np.abs(ec_pre) ** 2)[core_mask])) * dA_dh / e_pup_tot
    core_post = float(np.sum((np.abs(ec_post) ** 2)[core_mask])) * dA_dh / e_pup_tot
    core_boost_pct = (core_post / max(core_pre, 1.0e-30) - 1.0) * 100.0

    im_tot_pre = np.maximum(im_star_pre + 1.0e-5 * im_pl_pre, 1.0e-10)
    im_tot_post = np.maximum(im_star_post + 1.0e-5 * im_pl_post, 1.0e-10)

    # Mean stellar contrast inside the active 3.0 l_sub/D MEFS aperture
    dh_mask = ((gx - xp_ref) ** 2 + (gy - yp_ref) ** 2) <= (r_phys_sub ** 2)
    c_dh_pre = float(np.mean(im_star_pre[dh_mask]))
    c_dh_post = float(np.mean(im_star_post[dh_mask]))

    # Live chromatic DM phase amplitude 4*pi*RMS/lam [rad]
    dm1_rms_nm = float(pl["dm1_rms_nm"])
    dm2_rms_nm = float(pl["dm2_rms_nm"])
    phi1_rad = 4.0 * math.pi * (dm1_rms_nm * 1.0e-3) / lam_um
    phi2_rad = 4.0 * math.pi * (dm2_rms_nm * 1.0e-3) / lam_um

    # Live interpolated exposure-curve tracking points (4QPM, CIRC, VVC)
    lams_c = pl["lams_c"]
    t_4qpm_arr = pl["t_4qpm_20"]
    t_circ_arr = pl["t_circ_20"]
    t_vvc_arr = pl["t_vvc_20"]
    t_4qpm_live = float(np.exp(np.interp(lam_um, lams_c, np.log(t_4qpm_arr))))
    t_circ_live = float(np.exp(np.interp(lam_um, lams_c, np.log(t_circ_arr))))
    t_vvc_live = float(np.exp(np.interp(lam_um, lams_c, np.log(t_vvc_arr))))
    t_4qpm_sb = float(t_4qpm_arr[b_idx])
    t_circ_sb = float(t_circ_arr[b_idx])
    t_vvc_sb = float(t_vvc_arr[b_idx])
    spd_vvc_live = t_vvc_live / max(t_4qpm_live, 1.0e-12)
    spd_vvc_sb = t_vvc_sb / max(t_4qpm_sb, 1.0e-12)

    # ------------------------------------------------------------------
    # Build Exact 1920x1080 Figure (16.0 x 9.0 in @ 120 DPI)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor=HEX_WHITE)

    # 0. Header Banner (y = 0.912 .. 1.000)
    fig.patches.append(
        Rectangle(
            (0.0, 0.916),
            1.0,
            0.084,
            transform=fig.transFigure,
            fc=HEX_NAVY,
            ec="none",
            zorder=1,
        )
    )
    fig.patches.append(
        Rectangle(
            (0.0, 0.911),
            1.0,
            0.005,
            transform=fig.transFigure,
            fc=HEX_TEAL,
            ec="none",
            zorder=2,
        )
    )
    fig.text(
        0.016,
        0.971,
        "107 Piscium (Tier A, d = 7.64 pc, H = 3.39, "
        "$\\mathbf{T}_{\\mathbf{eff}}$ = 5204 K) — Broadband 4QPM+DM/MEFS Sweep",
        color=HEX_WHITE,
        fontsize=11.9,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=3,
    )
    fig.text(
        0.016,
        0.935,
        "Ideal Achromatic π-Step 4QPM ($R_{\\mathrm{Lyot}}$ = 1.00, 45° Planet)  •  "
        "Dual 32×32 DMs (z = ±6 m, ρ = 1.6 bin)  •  "
        "20-Sub-Band MEFS (R = 500, d = 10⁻⁴ e⁻/pix/s)",
        color="#CBD5E1",
        fontsize=8.25,
        va="center",
        ha="left",
        zorder=3,
    )
    fig.patches.append(
        FancyBboxPatch(
            (0.648, 0.927),
            0.337,
            0.060,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            transform=fig.transFigure,
            fc=HEX_NAVY_PILL,
            ec=HEX_CYAN_LIGHT,
            lw=1.4,
            zorder=2,
        )
    )
    fig.text(
        0.8165,
        0.957,
        f"λ = {lam_um:.3f} μm   |   Sub-Band #{b_idx + 1:02d}/20   |   "
        f"ρ(λ) = {rho_loc:.2f} λ/D",
        color=HEX_GOLD,
        fontsize=11.2,
        fontweight="bold",
        va="center",
        ha="center",
        zorder=4,
    )

    # ------------------------------------------------------------------
    # Top Row: 3 Square Focal-Plane Panels (h = 0.405, w = 0.2278)
    # ------------------------------------------------------------------
    top_y, top_h, top_w = 0.415, 0.405, 0.2278
    title_y = 0.892
    fov_ext = [FOV_MIN, FOV_MAX, FOV_MIN, FOV_MAX]
    psf_norm = LogNorm(vmin=1.0e-9, vmax=1.0e-4)

    # Panel 1: Pre-DM (Flat Ideal 4QPM)
    ax1 = fig.add_axes([0.048, top_y, top_w, top_h])
    ax1.imshow(
        im_tot_pre.T,
        origin="lower",
        extent=fov_ext,
        cmap="inferno",
        norm=psf_norm,
        aspect="equal",
        interpolation="bilinear",
    )
    ax1.axhline(0.0, color=HEX_WHITE, ls="--", lw=1.15, alpha=0.88, zorder=5)
    ax1.axvline(0.0, color=HEX_WHITE, ls="--", lw=1.15, alpha=0.88, zorder=5)
    ax1.add_patch(
        Circle(
            (xp_ref, yp_ref),
            r_phys_sub,
            fill=False,
            ec=HEX_CYAN,
            ls="--",
            lw=1.85,
            zorder=5,
        )
    )
    ax1.plot(0.0, 0.0, "+", color=HEX_WHITE, ms=7.2, mew=1.6, zorder=6)
    _draw_planet_ticks(ax1, xp_ref, yp_ref, 0.16, 0.34, color=HEX_GOLD, lw=1.55)
    _draw_dynamic_scalebar(ax1, lam_um)
    _add_f50_top_axis(ax1, [-150, 0, 150, 300], "F/50 Focal Plane x [μm]")

    # Clean planet callout pointing to 45-deg planet without obstructing PSF
    ax1.annotate(
        "10⁻⁵ Planet (45°)",
        xy=(xp_ref + 0.28, yp_ref - 0.26),
        xytext=(2.32, -1.35),
        color=HEX_GOLD,
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=9,
        bbox={
            "boxstyle": "round,pad=0.18",
            "fc": "#0F172A",
            "ec": "#EAB308",
            "alpha": 0.84,
            "lw": 0.7,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": HEX_GOLD,
            "lw": 1.15,
            "shrinkA": 2,
            "shrinkB": 3,
        },
    )

    leg_handles = [
        Line2D([0], [0], color=HEX_WHITE, ls="--", lw=1.2, label="4QPM Seams"),
        Line2D(
            [0], [0], color=HEX_CYAN, ls="--", lw=1.8, label="MEFS 3λ$_{\\mathrm{sub}}$/D"
        ),
    ]
    leg1 = ax1.legend(
        handles=leg_handles,
        loc="upper left",
        ncol=1,
        fontsize=7.2,
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#475569",
        framealpha=0.84,
        handlelength=1.7,
        handletextpad=0.45,
        borderpad=0.30,
        labelspacing=0.22,
    )
    for txt in leg1.get_texts():
        txt.set_color("#F1F5F9")
        txt.set_fontweight("bold")
    leg1.set_zorder(8)

    ax1.text(
        FOV_MAX - 0.14,
        FOV_MAX - 0.15,
        f"DH Mean: {_fmt_sci(c_dh_pre)}\nCore Strehl: {core_pre * 100.0:.1f}%",
        color="#FDE68A",
        fontsize=7.7,
        fontweight="bold",
        ha="right",
        va="top",
        zorder=8,
        bbox={
            "boxstyle": "round,pad=0.22",
            "fc": "#0F172A",
            "ec": "#64748B",
            "alpha": 0.85,
            "lw": 0.7,
        },
    )
    fig.text(
        0.048 + 0.5 * top_w,
        title_y,
        "Pre-DM PSF (Flat Ideal 4QPM + 10⁻⁵ Planet)",
        fontsize=9.6,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
    )
    ax1.set_xlabel("Focal Plane x [λ₁.₆₅/D]  (1 = 82.5 μm)", fontsize=8.4)
    ax1.set_ylabel("Focal Plane y [λ₁.₆₅/D]", fontsize=9.0)
    ax1.set_xticks([-2, -1, 0, 1, 2, 3])
    ax1.set_yticks([-2, -1, 0, 1, 2, 3])
    ax1.tick_params(labelsize=8.2)

    # Panel 2: Post-DM (Dual 32x32 DM 4QPM)
    ax2 = fig.add_axes([0.304, top_y, top_w, top_h])
    im_post_obj = ax2.imshow(
        im_tot_post.T,
        origin="lower",
        extent=fov_ext,
        cmap="inferno",
        norm=psf_norm,
        aspect="equal",
        interpolation="bilinear",
    )
    ax2.axhline(0.0, color=HEX_WHITE, ls="--", lw=1.15, alpha=0.88, zorder=5)
    ax2.axvline(0.0, color=HEX_WHITE, ls="--", lw=1.15, alpha=0.88, zorder=5)
    ax2.add_patch(
        Circle(
            (xp_ref, yp_ref),
            r_phys_sub,
            fill=False,
            ec=HEX_CYAN,
            ls="--",
            lw=1.85,
            zorder=5,
        )
    )
    ax2.plot(0.0, 0.0, "+", color=HEX_WHITE, ms=7.2, mew=1.6, zorder=6)
    _draw_planet_ticks(ax2, xp_ref, yp_ref, 0.16, 0.34, color=HEX_GOLD, lw=1.55)
    _draw_dynamic_scalebar(ax2, lam_um)
    _add_f50_top_axis(ax2, [-150, 0, 150, 300], "F/50 Focal Plane x [μm]")

    ax2.text(
        FOV_MAX - 0.14,
        FOV_MAX - 0.15,
        f"DH Mean: {_fmt_sci(c_dh_post)}\n"
        f"Core Strehl: {core_post * 100.0:.1f}% ({core_boost_pct:+.1f}%)",
        color="#4ADE80",
        fontsize=7.7,
        fontweight="bold",
        ha="right",
        va="top",
        zorder=8,
        bbox={
            "boxstyle": "round,pad=0.22",
            "fc": "#0F172A",
            "ec": "#2DD4BF",
            "alpha": 0.86,
            "lw": 0.8,
        },
    )
    fig.text(
        0.304 + 0.5 * top_w,
        title_y,
        "Post-DM PSF (Dual DM 4QPM + 10⁻⁵ Planet)",
        fontsize=9.6,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
    )
    ax2.set_xlabel("Focal Plane x [λ₁.₆₅/D]  (Planet Fixed at +1.098, +1.098)", fontsize=8.0)
    ax2.set_xticks([-2, -1, 0, 1, 2, 3])
    ax2.set_yticks([-2, -1, 0, 1, 2, 3])
    ax2.set_yticklabels([])
    ax2.tick_params(labelsize=8.2)

    # ONE shared log-contrast colorbar on right of Panel 2
    cax_psf = fig.add_axes([0.542, top_y, 0.013, top_h])
    cb_psf = fig.colorbar(im_post_obj, cax=cax_psf)
    cb_psf.set_label("Relative Intensity (Star Peak = 1)", fontsize=8.6, labelpad=4)
    cb_psf.ax.tick_params(labelsize=8.0)

    # Panel 3: MEFS Selected Photonic Mode |w_2D| on fixed physical coordinates
    ax3 = fig.add_axes([0.696, top_y, top_w, top_h])
    mode_cmap = plt.get_cmap("magma").copy()
    mode_cmap.set_bad("#1E293B")
    w_mag = sb_info["w_mag_norm"]
    im_mode = ax3.imshow(
        w_mag.T,
        origin="lower",
        extent=[-MODE_HALF_BOX, MODE_HALF_BOX, -MODE_HALF_BOX, MODE_HALF_BOX],
        cmap=mode_cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
        interpolation="bilinear",
    )
    # Fixed orthogonal 4QPM seams & star relative to 45-deg planet
    ax3.axvline(-xp_ref, color="#CBD5E1", ls=":", lw=1.2, alpha=0.88, zorder=4)
    ax3.axhline(-yp_ref, color="#CBD5E1", ls=":", lw=1.2, alpha=0.88, zorder=4)
    ax3.add_patch(
        Circle((0.0, 0.0), r_phys_sub, fill=False, ec=HEX_CYAN, ls="--", lw=2.0, zorder=5)
    )
    ax3.plot(-xp_ref, -yp_ref, "+", color=HEX_WHITE, ms=8.5, mew=2.0, zorder=7)
    ax3.text(
        -xp_ref,
        -yp_ref - 0.16,
        "Star",
        color=HEX_WHITE,
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=8,
        bbox={
            "boxstyle": "round,pad=0.12",
            "fc": "#0F172A",
            "ec": "#64748B",
            "alpha": 0.80,
            "lw": 0.6,
        },
    )
    _draw_planet_ticks(ax3, 0.0, 0.0, 0.11, 0.23, color=HEX_GOLD, lw=1.45)
    _add_f50_top_axis(ax3, [-100, 0, 100], "F/50 Δx from Planet [μm]")

    ax3.text(
        MODE_HALF_BOX - 0.08,
        MODE_HALF_BOX - 0.08,
        f"Rej: {_fmt_rej(sb_info['raw_contrast'])}",
        color=HEX_CYAN_LIGHT,
        fontsize=7.9,
        fontweight="bold",
        ha="right",
        va="top",
        zorder=8,
        bbox={
            "boxstyle": "round,pad=0.18",
            "fc": "#0F172A",
            "ec": "#64748B",
            "alpha": 0.86,
            "lw": 0.7,
        },
    )
    ax3.text(
        MODE_HALF_BOX - 0.08,
        -MODE_HALF_BOX + 0.08,
        f"$\\eta_p$ = {sb_info['eta_p'] * 100.0:.1f}%",
        color=HEX_GOLD,
        fontsize=8.3,
        fontweight="bold",
        ha="right",
        va="bottom",
        zorder=8,
        bbox={
            "boxstyle": "round,pad=0.18",
            "fc": "#0F172A",
            "ec": "#64748B",
            "alpha": 0.86,
            "lw": 0.7,
        },
    )
    ax3.set_xlim(-MODE_HALF_BOX, MODE_HALF_BOX)
    ax3.set_ylim(-MODE_HALF_BOX, MODE_HALF_BOX)
    fig.text(
        0.696 + 0.5 * top_w,
        title_y,
        f"MEFS Mode |w₂D| ($r_{{\\mathrm{{ap}}}}$ = {r_phys_sub:.2f} λ₁.₆₅/D)",
        fontsize=9.6,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
    )
    ax3.set_xlabel("Δx from Planet [λ₁.₆₅/D]", fontsize=8.6)
    ax3.set_ylabel("Δy from Planet [λ₁.₆₅/D]", fontsize=8.8)
    ax3.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax3.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax3.tick_params(labelsize=8.0)

    cax_mode = fig.add_axes([0.934, top_y, 0.013, top_h])
    cb_mode = fig.colorbar(im_mode, cax=cax_mode)
    cb_mode.set_label("Normalized |w₂D|", fontsize=8.6, labelpad=4)
    cb_mode.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_mode.ax.tick_params(labelsize=8.0)

    # ------------------------------------------------------------------
    # Bottom Row: DM1/DM2 | 3-Way Exposure Spectrum | Telemetry Card
    # ------------------------------------------------------------------
    a1_nm = a1_um * 1.0e3
    a2_nm = a2_um * 1.0e3
    dm_ext = [-16.0, 16.0, -16.0, 16.0]
    dm_lim = 40.0

    ax_dm1 = fig.add_axes([0.048, 0.062, 0.1406, 0.250])
    ax_dm1.imshow(
        a1_nm.T,
        origin="lower",
        extent=dm_ext,
        cmap="RdBu_r",
        vmin=-dm_lim,
        vmax=dm_lim,
        aspect="equal",
        interpolation="nearest",
    )
    ax_dm1.add_patch(Circle((0.0, 0.0), 16.0, fill=False, ec=HEX_NAVY, ls="--", lw=1.25))
    ax_dm1.set_title(
        f"DM1 (z₁ = -6 m)  RMS {dm1_rms_nm:.2f} nm\n"
        f"4π·RMS/λ = {phi1_rad:.3f} rad",
        fontsize=8.8,
        fontweight="bold",
        color=HEX_NAVY,
        pad=4.5,
    )
    ax_dm1.set_xlabel("DM1 x [mm]", fontsize=8.4)
    ax_dm1.set_ylabel("DM y [mm]", fontsize=8.6)
    ax_dm1.set_xticks([-15, 0, 15])
    ax_dm1.set_yticks([-15, 0, 15])
    ax_dm1.tick_params(labelsize=7.9)

    ax_dm2 = fig.add_axes([0.200, 0.062, 0.1406, 0.250])
    im_dm2 = ax_dm2.imshow(
        a2_nm.T,
        origin="lower",
        extent=dm_ext,
        cmap="RdBu_r",
        vmin=-dm_lim,
        vmax=dm_lim,
        aspect="equal",
        interpolation="nearest",
    )
    ax_dm2.add_patch(Circle((0.0, 0.0), 16.0, fill=False, ec=HEX_NAVY, ls="--", lw=1.25))
    ax_dm2.set_title(
        f"DM2 (z₂ = +6 m)  RMS {dm2_rms_nm:.2f} nm\n"
        f"4π·RMS/λ = {phi2_rad:.3f} rad",
        fontsize=8.8,
        fontweight="bold",
        color=HEX_NAVY,
        pad=4.5,
    )
    ax_dm2.set_xlabel("DM2 x [mm]", fontsize=8.4)
    ax_dm2.set_xticks([-15, 0, 15])
    ax_dm2.set_yticks([-15, 0, 15])
    ax_dm2.set_yticklabels([])
    ax_dm2.tick_params(labelsize=7.9)

    cax_dm = fig.add_axes([0.348, 0.062, 0.012, 0.250])
    cb_dm = fig.colorbar(im_dm2, cax=cax_dm)
    cb_dm.set_label("DM Surface [nm]", fontsize=8.3, labelpad=3)
    cb_dm.set_ticks([-40, -20, 0, 20, 40])
    cb_dm.ax.tick_params(labelsize=7.8)

    # Bottom-Center: Live 3-Way Broadband R=500 Exposure Spectrum
    ax_sp = fig.add_axes([0.432, 0.062, 0.284, 0.262])
    ax_sp.set_yscale("log")
    ax_sp.fill_between(
        lams_c, t_4qpm_arr, t_vvc_arr, color=HEX_TEAL, alpha=0.09, zorder=1
    )
    ax_sp.axvspan(
        sb_info["lam_lo"],
        sb_info["lam_hi"],
        color=HEX_GOLD,
        alpha=0.22,
        zorder=2,
    )
    vvc_ch = int(pl["vvc_best_charge"])
    ax_sp.plot(
        lams_c,
        t_vvc_arr,
        "s--",
        color=HEX_CRIMSON,
        lw=1.95,
        ms=3.8,
        label=f"Ideal VVC{vvc_ch}+IFS (avg {pl['t_vvc_avg']:.0f} h)",
        zorder=3,
    )
    ax_sp.plot(
        lams_c,
        t_circ_arr,
        "^:",
        color=HEX_BLUE,
        lw=1.85,
        ms=3.9,
        label=f"CIRC/MEFS (avg {pl['t_circ_avg']:.0f} h)",
        zorder=4,
    )
    ax_sp.plot(
        lams_c,
        t_4qpm_arr,
        "o-",
        color=HEX_TEAL,
        lw=2.25,
        ms=4.1,
        label=f"4QPM+DM/MEFS (avg {pl['t_4qpm_avg']:.0f} h)",
        zorder=5,
    )

    # Glowing vertical wavelength cursor + live tracking dots on all 3 curves
    ax_sp.axvline(lam_um, color="#F59E0B", lw=5.5, alpha=0.24, zorder=6)
    ax_sp.axvline(lam_um, color=HEX_AMBER, lw=1.65, alpha=0.95, zorder=7)
    for t_val, col, ms_h, ms_c in (
        (t_vvc_live, HEX_CRIMSON, 11.5, 6.4),
        (t_circ_live, HEX_BLUE, 10.5, 5.8),
        (t_4qpm_live, HEX_TEAL, 12.5, 6.8),
    ):
        ax_sp.plot(lam_um, t_val, "o", color=col, ms=ms_h, alpha=0.28, zorder=8)
        ax_sp.plot(
            lam_um, t_val, "o", color=col, mec=HEX_WHITE, mew=1.4, ms=ms_c, zorder=9
        )

    # Smart speedup badge between 4QPM+DM/MEFS and Ideal VVC+IFS
    y_mid = math.sqrt(t_4qpm_live * t_vvc_live)
    dx_lbl = 0.042 if lam_um < 1.54 else -0.048
    y_badge = y_mid if lam_um < 1.54 else (0.90 * y_mid)
    ha_lbl = "left" if lam_um < 1.54 else "right"
    ax_sp.text(
        lam_um + dx_lbl,
        y_badge,
        f"{spd_vvc_live:.2f}× vs VVC{vvc_ch}",
        color=HEX_NAVY,
        fontsize=8.0,
        fontweight="bold",
        ha=ha_lbl,
        va="center",
        zorder=10,
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#FEF3C7",
            "ec": HEX_AMBER,
            "lw": 0.9,
            "alpha": 0.95,
        },
    )

    ax_sp.set_xlim(0.99, 1.81)
    ax_sp.set_ylim(55.0, 2800.0)
    ax_sp.set_yticks([100.0, 300.0, 1000.0])
    ax_sp.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax_sp.yaxis.set_minor_formatter(LogFormatterMathtext(labelOnlyBase=True))
    ax_sp.grid(True, which="major", ls=":", color=HEX_SLATE_LIGHT, lw=0.85)
    ax_sp.grid(True, which="minor", ls=":", color="#E2E8F0", lw=0.55)
    ax_sp.set_title(
        "Broadband R = 500 Exposure Spectrum (d = 10⁻⁴ e⁻/pix/s)",
        fontsize=9.5,
        fontweight="bold",
        color=HEX_NAVY,
        pad=6.0,
    )
    ax_sp.set_xlabel("Wavelength λ [μm]", fontsize=8.6)
    ax_sp.set_ylabel("$t_{\\mathrm{SNR}=10}$ [hours]", fontsize=8.8)
    ax_sp.tick_params(labelsize=8.0)
    ax_sp.legend(
        loc="upper left",
        fontsize=7.3,
        framealpha=0.94,
        edgecolor=HEX_SLATE_LIGHT,
        borderpad=0.35,
        labelspacing=0.25,
    )

    # Bottom-Right: Live Quantitative Telemetry Card (9 clean rows)
    card_x, card_y, card_w, card_h = 0.734, 0.042, 0.254, 0.318
    fig.patches.append(
        FancyBboxPatch(
            (card_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.003,rounding_size=0.009",
            transform=fig.transFigure,
            fc=HEX_BG_CARD,
            ec="#94A3B8",
            lw=1.1,
            zorder=2,
        )
    )
    fig.patches.append(
        FancyBboxPatch(
            (card_x, card_y + card_h - 0.034),
            card_w,
            0.034,
            boxstyle="round,pad=0.003,rounding_size=0.007",
            transform=fig.transFigure,
            fc=HEX_NAVY,
            ec="none",
            zorder=3,
        )
    )
    fig.text(
        card_x + 0.5 * card_w,
        card_y + card_h - 0.017,
        "LIVE CHANNEL TELEMETRY",
        color=HEX_WHITE,
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    rows: list[tuple[str, str, str]] = [
        (
            "Wavelength λ",
            f"{lam_um:.3f} μm  (Band {b_idx + 1:02d}/20)",
            HEX_NAVY,
        ),
        (
            "Planet Sep. ρ(λ)",
            f"{rho_loc:.2f} λ/D  ({rho_p * MAS_PER_REF_LD:.1f} mas, 45°)",
            HEX_NAVY,
        ),
        (
            "Star Radius R★(λ)",
            f"{r_star_loc:.4f} λ/D  ({r_star * MAS_PER_REF_LD:.2f} mas)",
            HEX_SLATE_DARK,
        ),
        (
            "DH Pre → Post",
            f"{_fmt_sci(c_dh_pre, 2)} → {_fmt_sci(c_dh_post, 2)}",
            HEX_TEAL,
        ),
        (
            "Core Strehl",
            f"{core_pre * 100.0:.1f}% → {core_post * 100.0:.1f}% ({core_boost_pct:+.1f}%)",
            HEX_TEAL,
        ),
        (
            "MEFS Coupling ηₚ",
            f"{sb_info['eta_p'] * 100.0:.1f}%  ($r_{{\\mathrm{{ap}}}}$ = {r_phys_sub:.2f})",
            HEX_TEAL,
        ),
        (
            "Star Rejection ηₚ/ηₛ",
            _fmt_rej(sb_info["raw_contrast"]),
            HEX_BLUE,
        ),
        (
            f"t₁₀ (4Q / CI / V{vvc_ch})",
            f"{_fmt_hr(t_4qpm_sb, True)} / {_fmt_hr(t_circ_sb, True)} / "
            f"{_fmt_hr(t_vvc_sb, True)}",
            HEX_CRIMSON,
        ),
        (
            "DM1 / DM2 RMS",
            f"{dm1_rms_nm:.2f} / {dm2_rms_nm:.2f} nm (z = ±6 m)",
            HEX_SLATE_DARK,
        ),
    ]

    row_top = card_y + card_h - 0.040
    row_step = (card_h - 0.046) / len(rows)
    for r_idx, (lbl, val, vcol) in enumerate(rows):
        yc = row_top - (r_idx + 0.5) * row_step
        if r_idx % 2 == 1:
            fig.patches.append(
                Rectangle(
                    (card_x + 0.004, yc - 0.48 * row_step),
                    card_w - 0.008,
                    0.96 * row_step,
                    transform=fig.transFigure,
                    fc=HEX_BG_ROW_ALT,
                    ec="none",
                    zorder=3,
                )
            )
        fig.text(
            card_x + 0.008,
            yc,
            lbl,
            color=HEX_SLATE_MID,
            fontsize=8.15,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=4,
        )
        fig.text(
            card_x + card_w - 0.008,
            yc,
            val,
            color=vcol,
            fontsize=8.2,
            fontweight="bold",
            ha="right",
            va="center",
            zorder=4,
        )

    out_png = TMP_FRAME_DIR / f"frame_{frame_idx:03d}.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    if frame_idx in KEYFRAME_MAP:
        shutil.copy2(out_png, KEYFRAME_MAP[frame_idx])

    return {
        "frame_idx": frame_idx,
        "b": b_idx,
        "lam_um": lam_um,
        "rho_loc": rho_loc,
        "r_star_loc": r_star_loc,
        "r_phys_sub": r_phys_sub,
        "c_dh_pre": c_dh_pre,
        "c_dh_post": c_dh_post,
        "core_pre": core_pre,
        "core_post": core_post,
        "core_boost_pct": core_boost_pct,
        "eta_p": float(sb_info["eta_p"]),
        "raw_contrast": float(sb_info["raw_contrast"]),
        "t_4qpm_sb": t_4qpm_sb,
        "t_circ_sb": t_circ_sb,
        "t_vvc_sb": t_vvc_sb,
        "spd_vvc_sb": spd_vvc_sb,
        "phi1_rad": phi1_rad,
        "phi2_rad": phi2_rad,
    }


def _encode_outputs(ffmpeg_exe: str) -> None:
    """Encode 1920x1080 MP4 (10 fps) and 768x432 palette-optimized GIF (<8 MB)."""
    frame_pat = str(TMP_FRAME_DIR / "frame_%03d.png")

    # 1. Standalone HD MP4 (1920x1080, 10 fps, 100 frames = 10.0 s)
    cmd_mp4 = [
        ffmpeg_exe,
        "-y",
        "-framerate",
        "10",
        "-i",
        frame_pat,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(OUT_MP4),
    ]
    subprocess.run(cmd_mp4, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # 2. 2-pass palette-optimized looping GIF (768x432, 10 fps, strictly < 8 MB)
    palette_png = TMP_FRAME_DIR / "palette.png"
    vf_scale = "scale=768:432:flags=lanczos"
    gif_configs = (
        ("max_colors=224:stats_mode=diff", "dither=bayer:bayer_scale=3:diff_mode=rectangle"),
        ("max_colors=176:stats_mode=diff", "dither=bayer:bayer_scale=3:diff_mode=rectangle"),
        ("max_colors=128:stats_mode=diff", "dither=bayer:bayer_scale=4:diff_mode=rectangle"),
        ("max_colors=96:stats_mode=diff", "dither=bayer:bayer_scale=5:diff_mode=rectangle"),
    )
    for pal_opts, use_opts in gif_configs:
        cmd_p1 = [
            ffmpeg_exe,
            "-y",
            "-framerate",
            "10",
            "-i",
            frame_pat,
            "-vf",
            f"{vf_scale},palettegen={pal_opts}",
            str(palette_png),
        ]
        subprocess.run(cmd_p1, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        cmd_p2 = [
            ffmpeg_exe,
            "-y",
            "-framerate",
            "10",
            "-i",
            frame_pat,
            "-i",
            str(palette_png),
            "-lavfi",
            f"[0:v]{vf_scale}[x];[x][1:v]paletteuse={use_opts}",
            "-r",
            "10",
            "-loop",
            "0",
            str(OUT_GIF),
        ]
        subprocess.run(cmd_p2, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        size_mb = OUT_GIF.stat().st_size / (1024.0 * 1024.0)
        print(f"  GIF pass ({pal_opts}) -> {size_mb:.2f} MB")
        if size_mb < 7.8:
            break
    if OUT_GIF.stat().st_size >= 8 * 1024 * 1024:
        raise RuntimeError("Encoded GIF exceeds 8 MB limit")


def main() -> None:
    """Solve 20 4QPM MEFS sub-bands, render 100 HD frames, and encode."""
    t_start = time.perf_counter()
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_FRAME_DIR.exists():
        shutil.rmtree(TMP_FRAME_DIR)
    TMP_FRAME_DIR.mkdir(parents=True, exist_ok=True)

    # Load all 4QPM simulation inputs
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    r_lyot = float(s1["selected_design"]["r_lyot"])

    d3 = np.load(STAGE3_NPZ)
    z1_m = float(d3["z1_m"])
    z2_m = float(d3["z2_m"])
    a1_um = np.asarray(d3["a1_all_um"][DM_BIN_INDEX], dtype=np.float64)
    a2_um = np.asarray(d3["a2_all_um"][DM_BIN_INDEX], dtype=np.float64)

    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    sep_meta = s3["separations"][DM_BIN_INDEX]
    dm1_rms_nm = float(sep_meta["dm1_rms_nm"])
    dm2_rms_nm = float(sep_meta["dm2_rms_nm"])

    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        surv = json.load(fp)
    surv_tgt = next(t for t in surv["targets"] if int(t["tic_id_num"]) == TARGET_TIC)

    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    cat_tgt = next(t for t in cat_targets if int(t["tic_id_num"]) == TARGET_TIC)

    subbands = build_subbands()
    rho_p = float(surv_tgt["rho_p_ld"])
    r_star = float(surv_tgt["r_star_ld"])
    pa_rad = math.radians(PLANET_PA_4QPM_DEG)
    xp_ref = rho_p * math.cos(pa_rad)
    yp_ref = rho_p * math.sin(pa_rad)
    print(
        f"Target: {surv_tgt['hostname']} (TIC {TARGET_TIC}, "
        f"rho_p = {rho_p:.4f} l_1.65/D, R_star = {r_star:.5f}, "
        f"45-deg pos = ({xp_ref:.4f}, {yp_ref:.4f}), "
        f"DM bin {sep_meta['rho_ref_ld']:.1f})"
    )

    # Stage 1: Solve all 20 polychromatic 4QPM MEFS sub-bands in parallel
    t1 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=20,
        initializer=_init_subband_worker,
        initargs=(r_lyot, z1_m, z2_m, a1_um, a2_um, cat_tgt),
    ) as pool:
        sb_results = list(pool.map(_solve_one_subband, subbands))
    sb_results.sort(key=lambda x: x["b"])
    print(f"Solved 20 4QPM MEFS sub-bands in {time.perf_counter() - t1:.2f} s")

    # Cross-check solved sub-band metrics against survey_4qpm_3way_r500.json
    fqpm_sbs = surv_tgt["fqpm_dm_mefs"][DARK_KEY]["snr_optimal"]["subbands"]
    circ_sbs = surv_tgt["cpm_mefs"][DARK_KEY]["snr_optimal"]["subbands"]
    vvc_sbs = surv_tgt["vvc_ifs"][DARK_KEY]["best"]["subbands"]
    max_ep_diff = max(
        abs(sb_results[b]["eta_p"] - float(fqpm_sbs[b]["eta_p"])) for b in range(20)
    )
    max_t_diff = max(
        abs(sb_results[b]["t_snr10_hr"] - float(fqpm_sbs[b]["t_snr10_hr"]))
        for b in range(20)
    )
    print(
        f"Survey cross-check: max |d eta_p| = {max_ep_diff:.2e}, "
        f"max |d t_10| = {max_t_diff:.2e} h"
    )
    if max_ep_diff > 1.0e-5 or max_t_diff > 1.0e-2:
        raise AssertionError("Sub-band 4QPM MEFS solve diverged from survey JSON")

    # Build sorted 100-frame schedule (20 sub-bands x 5 GL nodes)
    raw_frames: list[tuple[int, int, float]] = []
    for sb in subbands:
        b = int(sb["idx"])
        for j, lam_j in enumerate(sb["lam_gl"]):
            raw_frames.append((b, j, float(lam_j)))
    raw_frames.sort(key=lambda item: item[2])
    tasks = [(idx, b, j, lam_val) for idx, (b, j, lam_val) in enumerate(raw_frames)]

    payload = {
        "r_lyot": r_lyot,
        "z1_m": z1_m,
        "z2_m": z2_m,
        "a1_um": a1_um,
        "a2_um": a2_um,
        "dm1_rms_nm": dm1_rms_nm,
        "dm2_rms_nm": dm2_rms_nm,
        "rho_p": rho_p,
        "r_star": r_star,
        "xp_ref": xp_ref,
        "yp_ref": yp_ref,
        "subband_data": sb_results,
        "lams_c": np.array([float(sb["lam_c"]) for sb in subbands], dtype=np.float64),
        "t_4qpm_20": np.array(
            [float(x["t_snr10_hr"]) for x in fqpm_sbs], dtype=np.float64
        ),
        "t_circ_20": np.array(
            [float(x["t_snr10_hr"]) for x in circ_sbs], dtype=np.float64
        ),
        "t_vvc_20": np.array(
            [float(x["t_snr10_hr"]) for x in vvc_sbs], dtype=np.float64
        ),
        "t_4qpm_avg": float(
            surv_tgt["fqpm_dm_mefs"][DARK_KEY]["snr_optimal"]["t_band_mean_hr"]
        ),
        "t_circ_avg": float(
            surv_tgt["cpm_mefs"][DARK_KEY]["snr_optimal"]["t_band_mean_hr"]
        ),
        "t_vvc_avg": float(surv_tgt["vvc_ifs"][DARK_KEY]["best"]["t_band_mean_hr"]),
        "vvc_best_charge": int(surv_tgt["vvc_ifs"][DARK_KEY]["best_charge"]),
    }

    # Stage 2: Render all 100 HD frames across 50 parallel workers
    t2 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=50,
        initializer=_init_frame_worker,
        initargs=(payload,),
    ) as pool:
        frame_metrics = list(pool.map(_render_one_frame, tasks))
    print(f"Rendered 100 HD frames in {time.perf_counter() - t2:.2f} s")

    # Stage 3: Encode MP4 and slide-ready GIF via ffmpeg
    t3 = time.perf_counter()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    _encode_outputs(ffmpeg_exe)
    print(f"Encoded MP4 & GIF in {time.perf_counter() - t3:.2f} s")

    # Clean up temporary frames
    shutil.rmtree(TMP_FRAME_DIR)

    # Print summary metrics for keyframes & output sizes
    by_idx = {m["frame_idx"]: m for m in frame_metrics}
    print("\nKeyframe Summary:")
    for kf_idx, kf_path in sorted(KEYFRAME_MAP.items()):
        m = by_idx[kf_idx]
        sz_kb = kf_path.stat().st_size / 1024.0
        print(
            f"  [{kf_path.name}] ({sz_kb:.1f} KB) | lam={m['lam_um']:.4f} um "
            f"(b={m['b'] + 1:02d}/20) | rho={m['rho_loc']:.3f} l/D | "
            f"R*={m['r_star_loc']:.5f} l/D | r_ap={m['r_phys_sub']:.3f} l_ref/D | "
            f"DH Pre={m['c_dh_pre']:.2e} -> Post={m['c_dh_post']:.2e} | "
            f"Core={m['core_pre'] * 100:.1f}%->{m['core_post'] * 100:.1f}% "
            f"({m['core_boost_pct']:+.2f}%) | eta_p={m['eta_p'] * 100:.1f}% | "
            f"rej={m['raw_contrast']:.2e} | t10={m['t_4qpm_sb']:.1f}h / "
            f"{m['t_circ_sb']:.1f}h / {m['t_vvc_sb']:.1f}h "
            f"({m['spd_vvc_sb']:.2f}x vs VVC)"
        )

    mp4_mb = OUT_MP4.stat().st_size / (1024.0 * 1024.0)
    gif_mb = OUT_GIF.stat().st_size / (1024.0 * 1024.0)
    print("\nOutputs:")
    print(f"  MP4: {OUT_MP4} ({mp4_mb:.2f} MB)")
    print(f"  GIF: {OUT_GIF} ({gif_mb:.2f} MB)")
    print(f"Total runtime: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
