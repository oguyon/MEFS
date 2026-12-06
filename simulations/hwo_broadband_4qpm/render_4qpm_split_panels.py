#!/usr/bin/env python3
"""Render split Part-I PNGs, tight shared-scale galleries, & 490 Part-II JPEGs.

Visual generator for the Ideal Achromatic pi-step 4QPM + Dual 32x32 DM +
20-Sub-Band MEFS study on the 98 HWO Tiers A+B targets.

Design guarantees:
- All lines strictly <= 100 characters.
- Every multi-plot slide receives separate individual PNG files (31 Part-I PNGs).
- Stage-1 radial plots (contrast and throughput) start strictly at 0.0 lam/D.
- Stage-4 2D throughput heatmap is ~square for its own dedicated slide.
- Tight shared-scale galleries (DM shapes, 2D coronagraph, noisy IFS) eliminate
  repeated axis ticks and colorbars.
- Part-II renders 490 compact crisp JPEGs (98 stars x 5 panels, quality=88) in
  parallel via ProcessPoolExecutor.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
THREEWAY_DIR = SCRIPT_DIR.parent / "hwo_broadband_3way"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optics_4qpm_core import LAM_REF_UM, N_DM_ACT  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
THREEWAY_OUT = THREEWAY_DIR / "output"
PANELS_DIR = OUT_DIR / "figures" / "panels"
STARS_SPLIT_DIR = OUT_DIR / "figures" / "stars_split"

STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE1_2D_NPZ = OUT_DIR / "stage1_4qpm_2d_thru.npz"
STAGE2_JSON = OUT_DIR / "stage2_4qpm_conjugation.json"
STAGE3_JSON = OUT_DIR / "stage3_4qpm_dm_summary.json"
STAGE3_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"
SURVEY_JSON = OUT_DIR / "survey_4qpm_3way_r500.json"
VERIFY_JSON = OUT_DIR / "physics_verification_4qpm.json"
ALL98_4QPM_NPZ = OUT_DIR / "all98_4qpm_maps.npz"
SHOW_4QPM_NPZ = OUT_DIR / "showcase_4qpm_maps.npz"

THREEWAY_SURVEY_JSON = THREEWAY_OUT / "survey_3way_r500.json"
THREEWAY_ALL98_NPZ = THREEWAY_OUT / "all98_maps.npz"
THREEWAY_SHOW_NPZ = THREEWAY_OUT / "showcase_deep_maps.npz"

# Editorial HWO26 palette (4QPM+DM/MEFS = hero bold teal)
HEX_NAVY = "#0F2942"
HEX_TEAL = "#0D9488"
HEX_BLUE = "#2563EB"
HEX_CRIMSON = "#DC2626"
HEX_AMBER = "#D97706"
HEX_PURPLE = "#7C3AED"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_MUTED = "#64748B"
HEX_BORDER_GRAY = "#CBD5E1"
HEX_BG_TEAL = "#F0FDFA"
HEX_BORDER_TEAL = "#5EEAD4"
HEX_BG_BLUE = "#EFF6FF"
HEX_BORDER_BLUE = "#93C5FD"
HEX_BG_AMBER = "#FFFBEB"
HEX_BG_RED = "#FEF2F2"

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

_P2_STATE: dict[str, Any] = {}


def fmt_hr(val: float) -> str:
    """Compact human-readable exposure time formatting."""
    if val < 0.1:
        return f"{val * 3600.0:.0f}s"
    if val < 10.0:
        return f"{val:.2f}h"
    if val < 1000.0:
        return f"{val:.1f}h"
    if val < 1.0e5:
        return f"{val / 1000.0:.1f}kh"
    return f"{val:.1e}h"


def _save_png(fig: Any, path: Path, dpi: int = 200) -> None:
    """Save crisp PNG tightly and close."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def _save_jpg(fig: Any, path: Path, dpi: int = 110, quality: int = 88) -> None:
    """Save compact high-quality JPEG tightly and close."""
    fig.savefig(
        path, dpi=dpi, bbox_inches="tight", pad_inches=0.03,
        facecolor="white",
        pil_kwargs={"quality": quality, "optimize": True, "progressive": True},
    )
    plt.close(fig)


def _add_circle(
    ax: Any, x: float, y: float, r: float, color: str, ls: str = "--", lw: float = 1.25
) -> None:
    """Overlay circular aperture or contour marker."""
    ax.add_patch(Circle((x, y), r, fill=False, ec=color, ls=ls, lw=lw))


def _add_4qpm_seams(ax: Any, cx: np.ndarray, cy: np.ndarray, alpha: float = 0.55) -> None:
    """Draw orthogonal x=0, y=0 4QPM phase-step seams when inside FOV."""
    if float(cx[0]) <= 0.0 <= float(cx[-1]):
        ax.axvline(0.0, color="white", ls=":", lw=0.9, alpha=alpha)
    if float(cy[0]) <= 0.0 <= float(cy[-1]):
        ax.axhline(0.0, color="white", ls=":", lw=0.9, alpha=alpha)


def plot_map_ij(
    ax: Any,
    arr: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cmap: Any = "inferno",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Any:
    """Plot 2D indexing='ij' array via .T with origin='lower' and locked limits."""
    ext = [float(cx[0]), float(cx[-1]), float(cy[0]), float(cy[-1])]
    kw: dict[str, Any] = {
        "origin": "lower",
        "extent": ext,
        "cmap": cmap,
        "aspect": "equal",
        "interpolation": "nearest",
    }
    if norm is not None:
        kw["norm"] = norm
    else:
        kw["vmin"] = vmin
        kw["vmax"] = vmax
    im = ax.imshow(arr.T, **kw)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    return im


def ifs_axis_coords(shift_x: float) -> tuple[np.ndarray, np.ndarray]:
    """Return lenslet-center 1D coordinates [lam_c/D] for 45x45 IFS FOV."""
    pitch = 15.0 / 45.0
    cx = -7.5 + (np.arange(45) + 0.5) * pitch + float(shift_x)
    cy = -7.5 + (np.arange(45) + 0.5) * pitch
    return cx, cy


def simulate_noisy_ifs_frame(
    p_u: np.ndarray,
    s_u: np.ndarray,
    z_u: np.ndarray,
    ez_u: np.ndarray,
    rates: np.ndarray,
    dark: float,
    t_exp_s: float,
    seed: int,
) -> dict[str, Any]:
    """Simulate exact Poisson photon + dark-current + dark-shot IFS realization."""
    fs, fp_r, iz, ie = [float(x) for x in rates]
    p_l = fp_r * p_u
    b_l = fs * s_u + iz * z_u + ie * ez_u
    d_l = 4.0 * float(dark)
    denom = p_l + b_l + d_l
    w_l = np.where(denom > 0.0, p_l / np.maximum(denom, 1.0e-300), 0.0)

    rng = np.random.default_rng(seed)
    n_astro = rng.poisson(np.maximum((p_l + b_l) * t_exp_s, 0.0)).astype(np.float64)
    if d_l > 0.0 and t_exp_s > 0.0:
        n_dark = rng.poisson(d_l * t_exp_s, size=p_u.shape).astype(np.float64)
    else:
        n_dark = np.zeros_like(p_u, dtype=np.float64)
    n_raw = n_astro + n_dark
    resid = n_raw - (b_l + d_l) * t_exp_s

    sig_tot = math.sqrt(max(float(np.sum((w_l ** 2) * denom * t_exp_s)), 1.0e-300))
    snr_real = float(np.sum(w_l * resid)) / sig_tot
    wp = w_l * p_l
    wp2 = float(np.sum(wp ** 2))
    n_eff_pix = 4.0 * ((float(np.sum(wp)) ** 2) / wp2) if wp2 > 0.0 else 0.0

    return {
        "p_cnt": p_l * t_exp_s,
        "bg_cnt": b_l * t_exp_s,
        "n_raw": n_raw,
        "resid": resid,
        "snr_real": snr_real,
        "n_eff_pix": n_eff_pix,
    }


# -----------------------------------------------------------------------------
# Stage 1 (fig01): 3 separate PNGs, ALL radial plots starting strictly at 0 l/D
# -----------------------------------------------------------------------------
def render_fig01_panels(s1: dict[str, Any], t2d_npz: Any) -> None:
    """Render Stage-1 Lyot optimization + 2D inset, radial contrast, throughput."""
    scan = s1["lyot_scan"]
    sel = s1["selected_design"]
    r_vals = np.array([r["r_lyot"] for r in scan], dtype=np.float64)
    g_vals = np.array([r["gmean_t_bandavg_hr"] for r in scan], dtype=np.float64)
    r_opt = float(sel["r_lyot"])
    g_opt = float(sel["gmean_t_bandavg_hr"])

    # (a) Lyot stop optimization + crisp 2D 4QPM transmission inset
    fig, ax = plt.subplots(figsize=(5.6, 4.7), dpi=200)
    ax.plot(r_vals, g_vals, "o-", color=HEX_TEAL, lw=2.3, ms=6.0,
            label="20-band MEFS (3-star gmean)")
    ax.plot(r_opt, g_opt, "*", color=HEX_CRIMSON, ms=15, mec=HEX_NAVY, mew=0.8,
            zorder=5, label=f"Optimum R_L* = {r_opt:.2f}")
    ax.annotate(
        f"R_L* = 1.00: {g_opt:.2f} h (K=90)\n{g_vals[0]/g_opt:.2f}× faster vs. R_L=0.80",
        xy=(r_opt - 0.004, g_opt + 1.0), xytext=(0.802, 118.0),
        fontsize=7.6, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.26", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
        arrowprops={"arrowstyle": "->", "color": HEX_NAVY, "lw": 1.2},
    )
    ax.set_xlim(0.79, 1.015)
    ax.set_ylim(72.0, 305.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Lyot Stop Radius R_L / R_pupil", fontsize=9.4)
    ax.set_ylabel("3-Star Geometric-Mean t_SNR=10 [hr]", fontsize=9.4)
    ax.set_title(
        "(a) Lyot Stop Optimization & 2D 4QPM Map",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY, pad=10,
    )
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.96)

    # Upper-right inset: 2D focal-plane 4QPM transmission map
    ax_in = ax.inset_axes([0.46, 0.43, 0.49, 0.51])
    xy_ld = t2d_npz["xy_ld"].astype(np.float64)
    t2d = t2d_npz["t_tot_2d"].astype(np.float64)
    im_in = plot_map_ij(ax_in, t2d, xy_ld, xy_ld, cmap="viridis", vmin=0.0, vmax=1.0)
    ax_in.axvline(0.0, color="white", ls="--", lw=1.0, alpha=0.9)
    ax_in.axhline(0.0, color="white", ls="--", lw=1.0, alpha=0.9)
    ax_in.plot([0.0, 2.9], [0.0, 2.9], color="#FDE047", ls="--", lw=1.35)
    ax_in.text(
        1.75, 2.38, "45°", color="#FDE047", fontsize=7.4, fontweight="bold",
        ha="center", va="center",
    )
    ax_in.set_xticks([-2, 0, 2])
    ax_in.set_yticks([-2, 0, 2])
    ax_in.tick_params(labelsize=6.6, pad=1.5)
    ax_in.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.0, labelpad=1.5)
    ax_in.set_ylabel("y [λ₁.₆₅/D]", fontsize=7.0, labelpad=1.0)
    ax_in.set_title("2D 4QPM Thru (1.65 μm)", fontsize=7.6, fontweight="bold",
                    color=HEX_NAVY, pad=3)
    cax_in = ax.inset_axes([0.945, 0.43, 0.028, 0.51])
    cb_in = fig.colorbar(im_in, cax=cax_in)
    cb_in.ax.tick_params(labelsize=6.2, pad=1)
    cb_in.set_ticks([0.0, 0.5, 1.0])
    _save_png(fig, PANELS_DIR / "fig01_a_lyot_and_2d_thru.png")

    # (b) Radial finite-star contrast from 0.0 to 4.5 lam_local/D
    rc = s1["radial_contrast_0_to_4p5"]
    s_loc = np.array(rc["s_local_ld"], dtype=np.float64)
    r2_ratio = float(rc["rstar_sq_scaling_ratio_1p5ld"])
    c_null = float(sel["on_axis_null_contrast"])

    fig, ax = plt.subplots(figsize=(5.5, 4.7), dpi=200)
    rs_specs = (
        ("0.005", HEX_BLUE, "R_* = 0.005 λ/D"),
        ("0.010", HEX_TEAL, "R_* = 0.010 λ/D"),
        ("0.020", HEX_AMBER, "R_* = 0.020 λ/D"),
        ("0.030", HEX_PURPLE, "R_* = 0.030 λ/D"),
        ("0.050", HEX_CRIMSON, "R_* = 0.050 λ/D"),
    )
    for rk, cl, lbl in rs_specs:
        arr = np.maximum(np.array(rc["c_lyot_by_rstar"][rk], dtype=np.float64), 1.0e-12)
        ax.semilogy(s_loc, arr, color=cl, lw=1.9, label=lbl)
    ax.axvline(1.5, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.text(
        0.97, 0.96,
        f"Exact R_*² Leakage Law:\nC(0.02)/[4·C(0.01)] = {r2_ratio:.3f}\n"
        f"R_* = 0 Rouan Null: {c_null:.1e}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=7.6, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
    )
    ax.set_xlim(0.0, 4.5)
    ax.set_ylim(2.0e-9, 1.5e-3)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Angular Separation s [λ_local / D] (45° Diagonal)", fontsize=9.2)
    ax.set_ylabel("Finite-Star Raw Contrast C(ρ) [Lyot Norm]", fontsize=9.2)
    ax.text(
        0.5, 1.03, "1 λ_local/D = 34.7 mas (1.0 μm) to 61.9 mas (1.8 μm) on 6 m",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.5, color=HEX_SLATE_MID,
    )
    ax.set_title(
        "(b) Finite-Star Radial Contrast & R_*² Law [0, 4.5]",
        fontsize=10.1, fontweight="bold", color=HEX_NAVY, pad=24,
    )
    ax.legend(loc="lower left", ncol=2, fontsize=7.2, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig01_b_contrast.png")

    # (c) Broadband planet throughput from 0.0 to 4.5 lam_1.65/D + azimuths
    pt = s1["planet_throughput_0_to_4p5"]
    rho = np.array(pt["rho_ref_ld"], dtype=np.float64)
    p45 = pt["by_azimuth_deg"]["45.0"]
    iwa50 = float(sel["iwa50_ap_45deg_1p65_ld"])
    asymp_ap = float(sel["asymp_t_ap_45deg_1p65"]) * 100.0

    fig, ax = plt.subplots(figsize=(5.5, 4.7), dpi=200)
    for lk, cl, lbl, lw in (
        ("1.000", HEX_BLUE, "45°, 1.00 μm", 1.85),
        ("1.362", HEX_TEAL, "45°, 1.36 μm", 1.95),
        ("1.650", HEX_NAVY, "45°, 1.65 μm", 2.25),
        ("1.800", HEX_CRIMSON, "45°, 1.80 μm", 1.85),
    ):
        ax.plot(rho, np.array(p45["t_ap_by_lam"][lk]) * 100.0, color=cl, lw=lw, label=lbl)

    for pa, cl, ls, lbl in (
        ("22.5", HEX_AMBER, "--", "22.5° (1.65 μm)"),
        ("10.0", HEX_PURPLE, "-.", "10° (1.65 μm)"),
        ("0.0", HEX_SLATE_MID, ":", "0° seam (1.65 μm)"),
    ):
        arr = np.array(pt["by_azimuth_deg"][pa]["t_ap_by_lam"]["1.650"]) * 100.0
        ax.plot(rho, arr, color=cl, ls=ls, lw=1.75, label=lbl)

    ax.axhline(0.5 * asymp_ap, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.axvline(iwa50, color=HEX_TEAL, ls="--", lw=1.3, alpha=0.9)
    ax.annotate(
        f"IWA₅₀ = {iwa50:.3f} λ₁.₆₅/D\n(50% of {asymp_ap:.1f}% asymp.)",
        xy=(iwa50, 0.5 * asymp_ap), xytext=(1.15, 87.0),
        fontsize=7.7, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
        arrowprops={"arrowstyle": "->", "color": HEX_NAVY, "lw": 1.15,
                    "connectionstyle": "arc3,rad=0.14"},
    )
    ax.set_xlim(0.0, 4.5)
    ax.set_ylim(0.0, 104.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("3 λ_sub/D MEFS Aperture Throughput [%]", fontsize=9.2)
    ax_top = ax.twiny()
    ax_top.set_xlim(0.0, 4.5 * 56.72)
    ax_top.set_xlabel("Sky Separation [mas] (D = 6.0 m, 1.65 μm)", fontsize=7.9, labelpad=4)
    ax_top.tick_params(labelsize=7.7)
    ax.set_title(
        "(c) Broadband & Azimuthal Throughput [0, 4.5]",
        fontsize=10.1, fontweight="bold", color=HEX_NAVY, pad=26,
    )
    ax.legend(loc="lower right", ncol=2, fontsize=6.9, framealpha=0.96, columnspacing=0.8)
    _save_png(fig, PANELS_DIR / "fig01_c_throughput.png")


# -----------------------------------------------------------------------------
# Stage 2 (fig02): Conjugation map & real 3-star MEFS bars
# -----------------------------------------------------------------------------
def render_fig02_panels(s2: dict[str, Any]) -> None:
    """Render Stage-2 (z1, dz) conjugation search map and 3-star MEFS bars."""
    coarse = s2["coarse_scan_224"]
    fine = s2["fine_scan_256"]
    opt = s2["optimal_conjugation"]

    # (a) (z1, dz) conjugation landscape
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    z1_c = np.array([r["z1_m"] for r in coarse], dtype=np.float64)
    dz_c = np.array([r["dz_m"] for r in coarse], dtype=np.float64)
    p_c = np.array([r["proxy_bandavg"] for r in coarse], dtype=np.float64) * 1.0e5

    z1_f = np.array([r["z1_m"] for r in fine], dtype=np.float64)
    dz_f = np.array([r["dz_m"] for r in fine], dtype=np.float64)
    p_f = np.array([r["proxy_bandavg"] for r in fine], dtype=np.float64) * 1.0e5

    vmin = float(min(np.min(p_f), np.min(p_c)))
    vmax = float(max(np.max(p_f), np.max(p_c)))
    ax.scatter(
        z1_c, dz_c, c=p_c, cmap="viridis_r", vmin=vmin, vmax=vmax,
        marker="s", s=52, alpha=0.72, edgecolors=HEX_SLATE_MID, linewidths=0.5,
        label="Coarse scan (224)",
    )
    sc = ax.scatter(
        z1_f, dz_f, c=p_f, cmap="viridis_r", vmin=vmin, vmax=vmax,
        marker="o", s=125, edgecolors=HEX_NAVY, linewidths=0.85, zorder=4,
        label="Fine scan (256)",
    )
    z_sym = np.linspace(-6.0, 0.0, 50)
    ax.plot(z_sym, -2.0 * z_sym, ":", color=HEX_SLATE_MID, lw=1.2, label="Symmetric z₂ = −z₁")
    ax.plot(
        opt["z1_m"], opt["dz_m"], "o", ms=15, mfc="none", mec=HEX_CRIMSON, mew=2.4, zorder=6,
    )
    ax.annotate(
        f"z₁* = {opt['z1_m']:+.0f} m, z₂* = {opt['z2_m']:+.0f} m\n"
        f"(Δz = {opt['dz_m']:.0f} m, F = {opt['fresnel_1p65_dz']:.1f})",
        xy=(opt["z1_m"], opt["dz_m"]), xytext=(-2.6, 11.1),
        fontsize=7.8, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.26", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
        arrowprops={"arrowstyle": "->", "color": HEX_CRIMSON, "lw": 1.3},
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.025)
    cb.set_label("Band-Avg Surrogate J (×10⁻⁵)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.6)
    ax.axvline(0.0, color=HEX_SLATE_MUTED, ls="--", lw=0.9, alpha=0.7)
    ax.set_xlim(-6.7, 3.1)
    ax.set_ylim(-0.3, 13.4)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("DM1 Conjugation z₁ [m] (32 mm beam)", fontsize=9.3)
    ax.set_ylabel("Inter-DM Separation Δz = z₂ − z₁ [m]", fontsize=9.3)
    ax.set_title("(a) Dual-DM Conjugation Landscape", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.78),
        fontsize=7.3, framealpha=0.96,
    )
    _save_png(fig, PANELS_DIR / "fig02_a_conj_map.png")

    # (b) Real 3-star 20-band MEFS geometric-mean t_10 bars
    g_flat = float(s2["flat_dm_baseline"]["gmean_t_bandavg_hr"])
    g_one = float(s2["real_one_sided"]["gmean_t_bandavg_hr"])
    g_sing = float(s2["real_single_dm"]["gmean_t_bandavg_hr"])
    g_sym = float(opt["gmean_t_bandavg_hr"])

    labels = (
        "Flat 4QPM\n(no DM)",
        "One-Sided\n(0, +6 m)",
        "Single Pupil\n(0, 0 m)",
        "Symmetric Dual\n(−6, +6 m)",
    )
    vals = [g_flat, g_one, g_sing, g_sym]
    cols = [HEX_SLATE_MID, HEX_AMBER, HEX_BLUE, HEX_TEAL]

    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=200)
    xp = np.arange(4)
    bars = ax.bar(xp, vals, width=0.54, color=cols, edgecolor=HEX_NAVY, linewidth=0.8)
    for bar, v in zip(bars, vals):
        pct = (v / g_flat - 1.0) * 100.0
        ax.text(
            bar.get_x() + 0.5 * bar.get_width(), v + 0.06, f"{v:.2f} h",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=HEX_NAVY,
        )
        tag = "baseline" if abs(pct) < 1e-4 else f"{pct:+.2f}%"
        ax.text(
            bar.get_x() + 0.5 * bar.get_width(), v - 0.14, tag,
            ha="center", va="top", fontsize=7.7, fontweight="bold", color="white",
        )
    ax.axhline(g_flat, color=HEX_SLATE_MUTED, ls="--", lw=1.0, alpha=0.8)
    ax.text(
        0.97, 0.06,
        f"3-Star MEFS Benchmark:\nLalande 21185, 61 UMa, 107 Psc\n"
        f"Core Strehl: +{100*(opt['rel_core_vs_flat']-1):.2f}% | "
        f"MEMS 9.6mm: ±0.54 m",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.2, color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.24", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE},
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(82.4, 84.95)
    ax.grid(True, axis="y", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_ylabel("Real 20-Band MEFS 3-Star gmean t₁₀ [hr]", fontsize=9.1)
    ax.set_title("(b) Real 3-Star MEFS Conjugation Gain (Zoomed)", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    _save_png(fig, PANELS_DIR / "fig02_b_conj_bars.png")


# -----------------------------------------------------------------------------
# Stage 3 (fig03, fig04) & Tight 2x8 DM Galleries (fig05, fig06)
# -----------------------------------------------------------------------------
def render_fig03_panels(s3: dict[str, Any]) -> None:
    """Render Stage-3 contrast & core Strehl boost, plus speedup & DM stroke."""
    seps = s3["separations"]
    rhos = np.array([r["rho_ref_ld"] for r in seps], dtype=np.float64)
    c_flat = np.array([r["flat_mean_contrast_100"] for r in seps], dtype=np.float64)
    c_dm = np.array([r["dm_mean_contrast_100"] for r in seps], dtype=np.float64)
    core_pct = np.array([r["rel_core_vs_flat"] * 100.0 for r in seps], dtype=np.float64)
    thru_pct = np.array([r["rel_thru_vs_flat"] * 100.0 for r in seps], dtype=np.float64)
    spds = np.array([r["t_avg_speedup_vs_flat"] for r in seps], dtype=np.float64)
    rms1 = np.array([r["dm1_rms_nm"] for r in seps], dtype=np.float64)
    rms2 = np.array([r["dm2_rms_nm"] for r in seps], dtype=np.float64)

    # (a) 100-GL finite-star contrast & Dual-DM planet Core Strehl boost
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.semilogy(rhos, c_flat, "s--", color=HEX_SLATE_MID, lw=1.7, ms=4.3,
                label="Flat 4QPM Contrast")
    ax.semilogy(rhos, c_dm, "o-", color=HEX_TEAL, lw=2.1, ms=4.8,
                label="4QPM+DM Contrast")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(1.2e-7, 1.4e-5)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("100-λ Mean Finite-Star DH Contrast", fontsize=9.1, color=HEX_TEAL)
    ax.tick_params(axis="y", colors=HEX_TEAL, labelsize=8.3)

    ax2 = ax.twinx()
    ax2.plot(rhos, core_pct, "D-", color=HEX_BLUE, lw=2.1, ms=4.5,
             label="Core Strehl / Flat [%]")
    ax2.plot(rhos, thru_pct, "^-.", color=HEX_AMBER, lw=1.7, ms=4.0,
             label="3 λ/D Ap / Flat [%]")
    ax2.axhline(100.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    i_pk = int(np.argmax(core_pct))
    ax2.annotate(
        f"Peak Core: {core_pct[i_pk]:.2f}%\n@ {rhos[i_pk]:.1f} λ/D",
        xy=(rhos[i_pk], core_pct[i_pk]), xytext=(2.85, 102.95),
        fontsize=7.6, fontweight="bold", color=HEX_BLUE,
        bbox={"boxstyle": "round,pad=0.22", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE},
        arrowprops={"arrowstyle": "->", "color": HEX_BLUE, "lw": 1.1},
    )
    ax2.set_ylim(99.5, 103.7)
    ax2.set_ylabel("Relative Planet Throughput vs. Flat [%]", fontsize=9.0, color=HEX_BLUE)
    ax2.tick_params(axis="y", colors=HEX_BLUE, labelsize=8.3)
    ax.set_title("(a) Finite-Star Contrast & Core Strehl Boost", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.1, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig03_a_contrast_core.png")

    # (b) Real 20-band MEFS speedup & DM1/DM2 RMS stroke
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.plot(rhos, spds, "o-", color=HEX_TEAL, lw=2.3, ms=5.2,
            label="20-Band MEFS Speedup (t_flat / t_DM)")
    ax.fill_between(rhos, 1.0, spds, color=HEX_TEAL, alpha=0.14)
    ax.axhline(1.0, color=HEX_SLATE_MUTED, ls="--", lw=1.0)
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.996, 1.031)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("MEFS Speedup vs. Flat 4QPM [×]", fontsize=9.2, color=HEX_TEAL)
    ax.tick_params(axis="y", colors=HEX_TEAL, labelsize=8.3)

    ax2 = ax.twinx()
    ax2.plot(rhos, rms1, "s-", color=HEX_BLUE, lw=1.9, ms=4.5, label="DM1 RMS [nm]")
    ax2.plot(rhos, rms2, "^--", color=HEX_AMBER, lw=1.8, ms=4.5, label="DM2 RMS [nm]")
    ax2.set_ylim(0.0, 21.5)
    ax2.set_ylabel("DM Surface RMS Stroke [nm]", fontsize=9.1, color=HEX_BLUE)
    ax2.tick_params(axis="y", colors=HEX_BLUE, labelsize=8.3)
    ax.set_title("(b) MEFS Speedup & Micro-Stroke Budget", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig03_b_speedup_stroke.png")


def render_fig04_panels(s3: dict[str, Any]) -> None:
    """Render actuation regime trade-off (t_10 and Core Strehl) as 2 PNGs."""
    rows = s3["tradeoff_all"]
    reg_order = (
        "flat_dm", "nano_stroke", "micro_stroke", "ultra_gentle",
        "gentle", "moderate", "balanced", "deep_dh",
    )
    reg_lbls = (
        "Flat", "Nano", "Micro", "Ultra-\ngentle",
        "Gentle", "Mod.", "Bal.", "Deep\nDH",
    )
    rhos_sel = (1.0, 1.4, 2.2, 3.0)
    cols = (HEX_CRIMSON, HEX_AMBER, HEX_TEAL, HEX_BLUE)
    xp = np.arange(len(reg_order))

    curves = []
    for rt, cl in zip(rhos_sel, cols):
        by_reg = {r["regime"]: r for r in rows if abs(r["rho_ref_ld"] - rt) < 0.05}
        t_flat = float(by_reg["flat_dm"]["t_bandavg_hr"])
        c_flat = float(by_reg["flat_dm"]["mean_eta_p_core_20"])
        a_flat = float(by_reg["flat_dm"]["mean_eta_p_ap_20"])
        t_rel = np.array([by_reg[rg]["t_bandavg_hr"] / t_flat for rg in reg_order])
        core_rel = np.array([by_reg[rg]["mean_eta_p_core_20"] / c_flat * 100.0
                             for rg in reg_order])
        ap_rel = np.array([by_reg[rg]["mean_eta_p_ap_20"] / a_flat * 100.0
                           for rg in reg_order])
        rms_arr = np.array([by_reg[rg]["dm1_rms_nm"] for rg in reg_order])
        curves.append((rt, cl, t_rel, core_rel, ap_rel, rms_arr))

    # (a) Relative band-avg t_10 vs actuation regime
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.axhspan(1.0, 1.18, color=HEX_BG_RED, alpha=0.65, zorder=0)
    ax.axhline(1.0, color=HEX_SLATE_MID, ls="--", lw=1.1, label="Flat-4QPM baseline (1.00)")
    for rt, cl, t_rel, _, _, rms_arr in curves:
        i_min = int(np.argmin(t_rel))
        ax.plot(
            xp, t_rel, "o-", color=cl, lw=2.0, ms=4.8,
            label=f"ρ={rt:.1f} λ/D (opt {rms_arr[i_min]:.1f} nm)",
        )
        ax.plot(xp[i_min], t_rel[i_min], "*", color=cl, ms=13, mec="black", mew=0.6, zorder=5)
    ax.text(
        0.04, 0.94, "Over-actuation breaks exact Rouan null → slower t₁₀",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.6, fontweight="bold", color=HEX_CRIMSON,
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(reg_lbls, fontsize=8.0)
    ax.set_ylim(0.968, 1.165)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Dual-DM Actuation Regularization Regime", fontsize=9.2)
    ax.set_ylabel("Band-Avg t₁₀ / Flat-4QPM t₁₀ (lower = faster)", fontsize=9.0)
    ax.set_title("(a) Actuation Sweet Spot vs. Null Breaking", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.3, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig04_a_tradeoff_t10.png")

    # (b) Planet Core Strehl & Aperture throughput vs actuation regime
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.axhline(100.0, color=HEX_SLATE_MID, ls="--", lw=1.1)
    for rt, cl, t_rel, core_rel, ap_rel, _ in curves:
        i_min = int(np.argmin(t_rel))
        ax.plot(xp, core_rel, "o-", color=cl, lw=2.0, ms=4.8, label=f"Core ρ={rt:.1f} λ/D")
        ax.plot(xp, ap_rel, "s--", color=cl, lw=1.35, ms=3.5, alpha=0.8)
        ax.plot(xp[i_min], core_rel[i_min], "*", color=cl, ms=13, mec="black", mew=0.6, zorder=5)
    ax.plot([], [], "k--", lw=1.35, label="3 λ/D Aperture (dashed)")
    ax.set_xticks(xp)
    ax.set_xticklabels(reg_lbls, fontsize=8.0)
    ax.set_ylim(98.5, 103.5)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Dual-DM Actuation Regularization Regime", fontsize=9.2)
    ax.set_ylabel("Relative Planet Throughput vs. Flat 4QPM [%]", fontsize=9.0)
    ax.set_title("(b) Core Strehl Boost & Deep-DH Roll-Off", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, framealpha=0.96, columnspacing=0.8)
    _save_png(fig, PANELS_DIR / "fig04_b_tradeoff_core.png")


def render_dm_gallery_2x8(
    s3: dict[str, Any],
    d3: Any,
    idx_slice: slice,
    out_path: Path,
    title_text: str,
    vmax_nm: float = 50.0,
) -> None:
    """Render tight shared-scale 2x8 DM1/DM2 surface gallery with 1 colorbar."""
    seps = s3["separations"][idx_slice]
    a1_nm = d3["a1_all_um"][idx_slice] * 1.0e3
    a2_nm = d3["a2_all_um"][idx_slice] * 1.0e3
    act_mm = np.linspace(-15.5, 15.5, N_DM_ACT)

    fig, axes = plt.subplots(
        2, 8, figsize=(15.2, 4.35), dpi=200,
        gridspec_kw={"wspace": 0.06, "hspace": 0.16},
    )
    im_ref = None
    for col in range(8):
        meta = seps[col]
        rho = float(meta["rho_ref_ld"])
        for row, (arr, rms_k) in enumerate(((a1_nm[col], "dm1_rms_nm"),
                                            (a2_nm[col], "dm2_rms_nm"))):
            ax = axes[row, col]
            im_ref = plot_map_ij(ax, arr, act_mm, act_mm, cmap="RdBu_r",
                                 vmin=-vmax_nm, vmax=vmax_nm)
            _add_circle(ax, 0.0, 0.0, 16.0, HEX_NAVY, ls="--", lw=1.0)
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([-10, 0, 10])
            if row == 0:
                ax.set_title(f"ρ={rho:.1f} λ/D\n({meta['t_avg_speedup_vs_flat']:.3f}×)",
                             fontsize=8.0, fontweight="bold", color=HEX_NAVY, pad=4)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("x [mm]", fontsize=7.4, labelpad=2)
            if col == 0:
                lbl_r = "DM1 (−6 m)\ny [mm]" if row == 0 else "DM2 (+6 m)\ny [mm]"
                ax.set_ylabel(lbl_r, fontsize=8.0, fontweight="bold", color=HEX_NAVY)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=6.7)
            ax.text(
                0.96, 0.05, f"{meta[rms_k]:.1f} nm",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5, fontweight="bold", color=HEX_NAVY,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.82},
            )

    fig.subplots_adjust(left=0.055, right=0.92, top=0.84, bottom=0.12)
    cax = fig.add_axes([0.932, 0.14, 0.014, 0.69])
    cb = fig.colorbar(im_ref, cax=cax, extend="both")
    cb.set_label("DM Surface Height [nm]", fontsize=8.5, color=HEX_NAVY)
    cb.ax.tick_params(labelsize=7.4)
    fig.suptitle(title_text, fontsize=10.6, fontweight="bold", color=HEX_NAVY, y=0.975)
    _save_png(fig, out_path, dpi=200)


# -----------------------------------------------------------------------------
# Stage 4 (fig07): ~SQUARE throughput map, 4QPM vs CIRC poly/mono, lantern modes
# -----------------------------------------------------------------------------
def render_fig07_panels(surv4: dict[str, Any], surv3: dict[str, Any]) -> None:
    """Render Stage-4 square throughput map, 4QPM vs CIRC decoherence, lantern."""
    grid4 = surv4["stage4"]["grid"]
    grid3 = surv3["stage4"]["grid"]
    rhos = np.array([g["rho_ref_ld"] for g in grid4], dtype=np.float64)
    lams = np.array([sb["lam_c_um"] for sb in grid4[0]["subbands"]], dtype=np.float64)
    eta_mat = np.array([[sb["eta_p_opt"] for sb in g["subbands"]] for g in grid4]) * 100.0

    # (a) Dedicated ~SQUARE 2D heatmap of 4QPM+DM/MEFS throughput
    fig, ax = plt.subplots(figsize=(6.4, 6.2), dpi=220)
    dx = 0.5 * (rhos[1] - rhos[0])
    dy_edges = np.empty(len(lams) + 1)
    dy_edges[1:-1] = 0.5 * (lams[:-1] + lams[1:])
    dy_edges[0] = lams[0] - 0.5 * (lams[1] - lams[0])
    dy_edges[-1] = lams[-1] + 0.5 * (lams[-1] - lams[-2])
    rx_edges = np.concatenate([[rhos[0] - dx], rhos + dx])
    im = ax.pcolormesh(
        rx_edges, dy_edges, eta_mat.T, cmap="viridis", vmin=20.0, vmax=76.0, shading="flat"
    )
    cs = ax.contour(
        rhos, lams, eta_mat.T, levels=[30, 40, 50, 60, 70],
        colors="white", linewidths=1.0, alpha=0.9,
    )
    ax.clabel(cs, fmt="%d%%", fontsize=8.2, inline=True, inline_spacing=3)
    ax.set_box_aspect(1.0)
    ax.set_xlim(rx_edges[0], rx_edges[-1])
    ax.set_ylim(dy_edges[0], dy_edges[-1])
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=10.0)
    ax.set_ylabel("Sub-Band Center Wavelength λ [μm]", fontsize=10.0)
    ax.set_title(
        "4QPM+DM/MEFS Chip Planet Throughput η_p(ρ, λ) [%]",
        fontsize=10.5, fontweight="bold", color=HEX_NAVY, pad=10,
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("SNR-Optimal Chip Throughput η_p [%]", fontsize=9.3)
    cb.ax.tick_params(labelsize=8.4)
    ax.tick_params(labelsize=8.8)
    _save_png(fig, PANELS_DIR / "fig07_a_throughput_map_sq.png", dpi=220)

    # (b) Polychromatic / Monochromatic decoherence: 4QPM+DM vs CIRC
    def _qstats(grid: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        med = np.array([np.median([sb[key] for sb in g["subbands"]]) for g in grid])
        q25 = np.array([np.quantile([sb[key] for sb in g["subbands"]], 0.25) for g in grid])
        q75 = np.array([np.quantile([sb[key] for sb in g["subbands"]], 0.75) for g in grid])
        return med, q25, q75

    pm4, pm4_lo, pm4_hi = _qstats(grid4, "poly_mono_ratio")
    pm3, pm3_lo, pm3_hi = _qstats(grid3, "poly_mono_ratio")

    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.fill_between(rhos, pm4_lo, pm4_hi, color=HEX_TEAL, alpha=0.16)
    ax.plot(rhos, pm4, "o-", color=HEX_TEAL, lw=2.3, ms=5.0,
            label=f"4QPM+DM/MEFS ({pm4[0]:.2f}× → {pm4[-1]:.2f}×)")
    ax.fill_between(rhos, pm3_lo, pm3_hi, color=HEX_BLUE, alpha=0.14)
    ax.plot(rhos, pm3, "s--", color=HEX_BLUE, lw=2.0, ms=4.6,
            label=f"CIRC/MEFS ({pm3[0]:.2f}× → {pm3[-1]:.2f}×)")
    ax.axhline(1.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1, label="Monochromatic limit (1.0)")
    ax.axvline(3.0, color=HEX_AMBER, ls="-.", lw=1.2, alpha=0.85)
    ax.text(
        1.95, 1.52, "Inner < 3 λ/D:\n4QPM seam decoherence\n→ CIRC leads",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=HEX_BLUE,
        bbox={"boxstyle": "round,pad=0.24", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE},
    )
    ax.text(
        3.52, 1.32, "Outer > 3 λ/D:\nAchromatic 4QPM\nleads",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=HEX_TEAL,
        bbox={"boxstyle": "round,pad=0.24", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
    )
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.96, 1.88)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("2.94% Sub-Band Ratio t_poly / t_mono", fontsize=9.2)
    ax.set_title("(b) Sub-Band Decoherence: 4QPM+DM vs. CIRC", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig07_b_poly_mono.png")

    # (c) Finite-mode photonic lantern sensitivity (K=19, 37, 90)
    k19, k19_lo, k19_hi = _qstats(grid4, "k19_ratio")
    k19_max = np.array([np.max([sb["k19_ratio"] for sb in g["subbands"]]) for g in grid4])
    k37, _, _ = _qstats(grid4, "k37_ratio")

    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=200)
    ax.errorbar(
        rhos, k19, yerr=[k19 - k19_lo, k19_hi - k19], fmt="^-",
        color=HEX_AMBER, lw=2.0, ms=5.2, capsize=3,
        label=f"19-mode PL med/IQR (med {np.median(k19):.4f}×)",
    )
    ax.plot(rhos, k19_max, ":", color=HEX_AMBER, lw=1.4,
            label=f"19-mode worst sub-band (max {np.max(k19_max):.3f}×)")
    ax.plot(rhos, k37, "D-", color=HEX_BLUE, lw=2.0, ms=4.5,
            label=f"37-mode PL (med {np.median(k37):.5f}×)")
    ax.axhline(1.0, color=HEX_NAVY, ls="--", lw=1.2, label="Full Slepian basis (K=90)")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.996, 1.088)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("Exposure Penalty t₁₀(K_PL) / t₁₀(90)", fontsize=9.2)
    ax.set_title("(c) Finite-Mode Photonic Lantern Sensitivity", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig07_c_lantern_modes.png")


# -----------------------------------------------------------------------------
# Science & 98-Star Survey Figures (fig08 .. fig12)
# -----------------------------------------------------------------------------
def render_fig08_panels(surv: dict[str, Any]) -> None:
    """Render 98-star median 20-sub-band spectrum & dark-current scaling curve."""
    targets = surv["targets"]
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]], dtype=np.float64)

    # (a) 98-star median 20-sub-band t_10(lam) spectrum
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    for dk, ls, lw, sfx in (("1e-4", "-", 2.1, "d=1e-4"), ("1e-3", ":", 1.85, "d=1e-3")):
        for nm, cl, key, subk in (
            ("4QPM+DM/MEFS", HEX_TEAL, "fqpm_dm_mefs", "snr_optimal"),
            ("CIRC/MEFS", HEX_BLUE, "cpm_mefs", "snr_optimal"),
            ("Best VVC+IFS", HEX_CRIMSON, "vvc_ifs", "best"),
        ):
            mat = np.array([
                [sb["t_snr10_hr"] for sb in t[key][dk][subk]["subbands"]]
                for t in targets
            ])
            med_lam = np.median(mat, axis=0)
            ax.semilogy(lams, med_lam, color=cl, ls=ls, lw=lw, label=f"{nm} ({sfx})")
    ax.axvline(1.362, color=HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.axvline(1.650, color=HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(250.0, 4.5e4)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength λ [μm]", fontsize=9.3)
    ax.set_ylabel("98-Star Median R=500 Sub-Band t₁₀ [hr]", fontsize=9.1)
    ax.set_title("(a) 98-Star Median 20-Sub-Band Spectrum", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper left", ncol=2, fontsize=6.9, framealpha=0.96, columnspacing=0.7)
    _save_png(fig, PANELS_DIR / "fig08_a_spectra.png")

    # (b) 98-star median t_10 vs dark current (0 .. 1e-3)
    agg = surv["aggregate"]["AB"]
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    xp = np.arange(4)

    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    series = (
        ("4QPM+DM/MEFS", "fqpm_dm_band_avg", "o-", HEX_TEAL, 2.4, 5.5),
        ("CIRC/MEFS", "cpm_band_avg", "s--", HEX_BLUE, 2.0, 4.8),
        ("Best VVC+IFS", "best_vvc_band_avg", "^-", HEX_CRIMSON, 2.2, 5.2),
        ("VVC4+IFS", "vvc4_band_avg", "v:", HEX_AMBER, 1.7, 4.4),
        ("VVC6+IFS", "vvc6_band_avg", "D:", HEX_PURPLE, 1.7, 4.2),
    )
    for lbl, key, fmt, cl, lw, ms in series:
        vals = [agg[dk][key]["median"] for dk in dkeys]
        ax.semilogy(xp, vals, fmt, color=cl, lw=lw, ms=ms, label=lbl)
        if key == "fqpm_dm_band_avg":
            ax.text(3.08, vals[-1] * 1.12, f"+{(vals[-1]/vals[0]-1)*100:.1f}%",
                    fontsize=8.0, fontweight="bold", color=cl, va="bottom")
        elif key == "best_vvc_band_avg":
            ax.text(3.08, vals[-1] * 0.98, f"{vals[-1]/vals[0]:.1f}×",
                    fontsize=8.0, fontweight="bold", color=cl, va="center")
        elif key == "vvc6_band_avg":
            ax.text(3.08, vals[-1] * 0.98, f"{vals[-1]/vals[0]:.1f}×",
                    fontsize=8.0, fontweight="bold", color=cl, va="center")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=9.0)
    ax.set_xlim(-0.22, 3.62)
    ax.set_ylim(550.0, 1.6e5)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=9.3)
    ax.set_ylabel("98-Star Median Band-Avg t_SNR=10 [hr]", fontsize=9.1)
    ax.set_title("(b) Dark-Current Resilience (98-Star Median)", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig08_b_dark_curve.png")


def render_fig09_6star_gallery(surv: dict[str, Any]) -> None:
    """Render tight shared-axis 2x3 6-star R=500 exposure spectra gallery."""
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]], dtype=np.float64)
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    six = (166646191, 311063391, 101641846, 259237827, 38511251, 471011144)

    fig, axes = plt.subplots(
        2, 3, figsize=(13.8, 6.9), dpi=195, sharex=True,
        gridspec_kw={"wspace": 0.22, "hspace": 0.32},
    )
    handles_leg, labels_leg = [], []
    for idx, tic in enumerate(six):
        ax = axes[idx // 3, idx % 3]
        t = by_tic[tic]
        for dk, ls, lw, sfx in (("1e-4", "-", 2.0, "d=1e-4"), ("1e-3", ":", 1.75, "d=1e-3")):
            tq = [x["t_snr10_hr"] for x in t["fqpm_dm_mefs"][dk]["snr_optimal"]["subbands"]]
            tc = [x["t_snr10_hr"] for x in t["cpm_mefs"][dk]["snr_optimal"]["subbands"]]
            tv = [x["t_snr10_hr"] for x in t["vvc_ifs"][dk]["best"]["subbands"]]
            ax.semilogy(lams, tq, color=HEX_TEAL, ls=ls, lw=lw + 0.15,
                        label=f"4QPM+DM ({sfx})" if idx == 0 else None)
            ax.semilogy(lams, tc, color=HEX_BLUE, ls=ls, lw=lw - 0.1,
                        label=f"CIRC ({sfx})" if idx == 0 else None)
            ax.semilogy(lams, tv, color=HEX_CRIMSON, ls=ls, lw=lw,
                        label=f"VVC+IFS ({sfx})" if idx == 0 else None)
        if idx == 0:
            handles_leg, labels_leg = ax.get_legend_handles_labels()
        q4 = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        ax.set_title(
            f"{t['hostname']} (Tier {t['target_group']}, {t['rho_p_ld']:.2f} λ/D)\n"
            f"Avg(1e-4): {fmt_hr(q4)} / {fmt_hr(c4)} / {fmt_hr(v4)}",
            fontsize=8.6, fontweight="bold", color=HEX_NAVY, pad=4,
        )
        ax.set_xlim(1.0, 1.8)
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.tick_params(labelsize=7.8)
        if idx // 3 == 1:
            ax.set_xlabel("Sub-Band Wavelength λ [μm]", fontsize=8.8)
        if idx % 3 == 0:
            ax.set_ylabel("R=500 Sub-Band t₁₀ [hr]", fontsize=8.8)

    fig.legend(
        handles_leg, labels_leg, loc="upper center", ncol=6,
        bbox_to_anchor=(0.5, 0.995), fontsize=8.0, framealpha=0.96, columnspacing=1.0,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.06, right=0.985)
    _save_png(fig, PANELS_DIR / "fig09_6star_gallery.png", dpi=195)


def render_fig10_panels(surv: dict[str, Any]) -> None:
    """Render 98-star t_10 vs separation scatter plots at d=1e-4 & d=1e-3."""
    targets = surv["targets"]
    specs = (
        ("1e-4", "(a) d = 1e-4 e⁻/pix/s", "fig10_a_scatter_d1e4.png"),
        ("1e-3", "(b) d = 1e-3 e⁻/pix/s", "fig10_b_scatter_d1e3.png"),
    )
    for col, (dk, ttl, fname) in enumerate(specs):
        fig, ax = plt.subplots(figsize=(6.8, 4.9), dpi=200)
        for arch_nm, tag, mk, cl, fn in (
            ("Best VVC+IFS", "VVC", "^", HEX_CRIMSON,
             lambda t, d: t["vvc_ifs"][d]["best"]["t_band_mean_hr"]),
            ("CIRC/MEFS", "CIRC", "s", HEX_BLUE,
             lambda t, d: t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
            ("4QPM+DM/MEFS", "4QPM+DM", "o", HEX_TEAL,
             lambda t, d: t["fqpm_dm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
        ):
            for grp, fill in (("A", True), ("B", False)):
                sub = [t for t in targets if t["target_group"] == grp]
                rx = [t["rho_p_ld"] for t in sub]
                ty = [fn(t, dk) for t in sub]
                ax.loglog(
                    rx, ty, mk, color=cl, ms=5.3 if fill else 5.5,
                    mfc=cl if fill else "white", mew=1.15, alpha=0.88,
                    label=f"{arch_nm} [Tier A]" if fill else None,
                )
            vals = np.array([fn(t, dk) for t in targets])
            med = float(np.median(vals))
            ax.axhline(med, color=cl, ls="--", lw=1.25, alpha=0.84)
            is_c = tag == "CIRC"
            y_lbl = med * (0.74 if is_c else 1.24)
            va_lbl = "top" if is_c else "bottom"
            ax.text(
                18.5, y_lbl, f"{tag} med {fmt_hr(med)}", ha="right", va=va_lbl,
                fontsize=7.6, fontweight="bold", color=cl,
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
            )
        ax.set_xlim(0.85, 20.5)
        ax.set_ylim(0.25, 4.0e6)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("EEI Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.4)
        ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=9.4)
        ax.set_title(f"{ttl} — Filled=Tier A (47), Open=Tier B (51)", fontsize=10.2,
                     fontweight="bold", color=HEX_NAVY, pad=8)
        if col == 0:
            ax.legend(loc="upper right", fontsize=7.8, framealpha=0.96)
        _save_png(fig, PANELS_DIR / fname)


def render_fig11_panels(surv: dict[str, Any]) -> None:
    """Render yield curves, speedup distributions, & median noise budgets."""
    targets = surv["targets"]

    # (a) Cumulative yield curves
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=200)
    t_grid = np.geomspace(0.4, 30000.0, 360)
    curves = (
        ("4QPM+DM/MEFS (d=1e-4)", HEX_TEAL, "-", 2.3,
         lambda t: t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("CIRC/MEFS (d=1e-4)", HEX_BLUE, "-", 1.9,
         lambda t: t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS (d=1e-4)", HEX_CRIMSON, "-", 2.0,
         lambda t: t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]),
        ("4QPM+DM/MEFS (d=1e-3)", HEX_TEAL, ":", 2.1,
         lambda t: t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("CIRC/MEFS (d=1e-3)", HEX_BLUE, ":", 1.8,
         lambda t: t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS (d=1e-3)", HEX_CRIMSON, ":", 1.9,
         lambda t: t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]),
    )
    for lbl, cl, ls, lw, fn in curves:
        arr = np.array([fn(t) for t in targets])
        yc = np.array([np.sum(arr <= cap) for cap in t_grid], dtype=np.float64)
        ax.semilogx(t_grid, yc, color=cl, ls=ls, lw=lw, label=lbl)
    ax.axvline(100.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.axvline(1000.0, color=HEX_SLATE_MUTED, ls="--", lw=1.0)
    ax.text(105.0, 4.0, "100 h", fontsize=7.6, color=HEX_SLATE_MID)
    ax.text(1080.0, 4.0, "1000 h", fontsize=7.6, color=HEX_SLATE_MID)
    ax.set_xlim(0.45, 30000.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Band-Avg Exposure Cap t_SNR=10 [hr] (R=500)", fontsize=9.1)
    ax.set_ylabel("Completed Tiers A+B Targets (of 98)", fontsize=9.1)
    ax.set_title("(a) Cumulative Science Yield (Tiers A+B)", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper left", fontsize=6.9, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig11_a_yield.png")

    # (b) Per-target speedup empirical CDFs (4QPM/VVC and 4QPM/CIRC)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=200)
    ys = (np.arange(len(targets)) + 0.5) / len(targets) * 100.0
    for dk, ls, sfx in (("1e-4", "-", "d=1e-4"), ("1e-3", "--", "d=1e-3")):
        sp_v = np.sort([
            t["vvc_ifs"][dk]["best"]["t_band_mean_hr"]
            / t["fqpm_dm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            for t in targets
        ])
        sp_c = np.sort([
            t["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            / t["fqpm_dm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            for t in targets
        ])
        ax.semilogx(sp_v, ys, color=HEX_TEAL, ls=ls, lw=2.2,
                    label=f"VVC / 4QPM+DM ({sfx}, med {np.median(sp_v):.2f}×)")
        ax.semilogx(sp_c, ys, color=HEX_BLUE, ls=ls, lw=1.9,
                    label=f"CIRC / 4QPM+DM ({sfx}, med {np.median(sp_c):.3f}×)")
    ax.axvline(1.0, color=HEX_CRIMSON, ls=":", lw=1.2, label="Parity (1.0×)")
    ax.axhline(50.0, color=HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.set_xlim(0.72, 48.0)
    ax.set_ylim(0.0, 100.0)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Per-Target Exposure Speedup Factor (>1 favors 4QPM+DM)", fontsize=8.8)
    ax.set_ylabel("Cumulative Percentage of 98 Stars [%]", fontsize=9.1)
    ax.set_title("(b) Speedup CDF vs. VVC+IFS & CIRC/MEFS", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="lower right", fontsize=6.9, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig11_b_speedup.png")

    # (c) Normalized 98-star median noise-variance budgets (d=1e-4 & d=1e-3)
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=200)
    bx = np.array([0.0, 0.78, 1.95, 2.73, 3.90, 4.68])
    x_lbls = (
        "4QPM\n1e-4", "4QPM\n1e-3",
        "CIRC\n1e-4", "CIRC\n1e-3",
        "VVC\n1e-4", "VVC\n1e-3",
    )
    cols_spec = (
        ("fqpm_dm_mefs", "snr_optimal", "1e-4"),
        ("fqpm_dm_mefs", "snr_optimal", "1e-3"),
        ("cpm_mefs", "snr_optimal", "1e-4"),
        ("cpm_mefs", "snr_optimal", "1e-3"),
        ("vvc_ifs", "best", "1e-4"),
        ("vvc_ifs", "best", "1e-3"),
    )
    fkeys = ("planet", "star", "zodi", "ez", "dark")
    comp_meta = (
        ("Planet shot", HEX_BLUE),
        ("Star leak", HEX_CRIMSON),
        ("Local zodi", HEX_TEAL),
        ("Exozodi (3z)", HEX_AMBER),
        ("Detector dark", HEX_PURPLE),
    )
    mat = np.zeros((len(fkeys), len(cols_spec)), dtype=np.float64)
    for j, (akey, subk, dk) in enumerate(cols_spec):
        raw = np.array([
            float(np.median([t[akey][dk][subk][f"mean_frac_{fk}"] for t in targets]))
            for fk in fkeys
        ])
        mat[:, j] = raw / max(float(np.sum(raw)), 1.0e-12) * 100.0

    bot = np.zeros(len(cols_spec), dtype=np.float64)
    for i, (lbl, cl) in enumerate(comp_meta):
        ax.bar(bx, mat[i], bottom=bot, width=0.64, color=cl, label=lbl,
               edgecolor="white", linewidth=0.5)
        bot += mat[i]
    for j in (0, 1, 4, 5):
        dv = mat[4, j]
        if dv > 4.0:
            ax.text(bx[j], 100.0 - 0.5 * dv, f"{dv:.0f}%", ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color="white")
        else:
            ax.text(bx[j], 101.2, f"{dv:.1f}%", ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold", color=HEX_PURPLE)
    ax.set_xticks(bx)
    ax.set_xticklabels(x_lbls, fontsize=8.0)
    ax.set_ylim(0.0, 122.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Normalized 98-Star Median Variance [%]", fontsize=9.0)
    ax.set_title("(c) Median Noise-Variance Budgets (d=1e-4, 1e-3)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, framealpha=0.96, columnspacing=0.6)
    _save_png(fig, PANELS_DIR / "fig11_c_budget.png")


def render_fig12_panels(surv: dict[str, Any]) -> None:
    """Render Tier A (47) vs Tier B (51) box plots and yield bars."""
    targets = surv["targets"]
    tier_a = [t for t in targets if t["target_group"] == "A"]
    tier_b = [t for t in targets if t["target_group"] == "B"]

    # (a) Tier A vs Tier B log box plots at d=1e-4 & d=1e-3
    fig, ax = plt.subplots(figsize=(6.6, 4.7), dpi=200)
    positions = [0.0, 0.72, 1.55, 2.27, 3.10, 3.82, 5.15, 5.87, 6.70, 7.42, 8.25, 8.97]
    datasets = []
    box_cols = []
    is_hi = []
    for grp in (tier_a, tier_b):
        for key, subk, cl in (
            ("fqpm_dm_mefs", "snr_optimal", HEX_TEAL),
            ("cpm_mefs", "snr_optimal", HEX_BLUE),
            ("vvc_ifs", "best", HEX_CRIMSON),
        ):
            for dk, hi in (("1e-4", False), ("1e-3", True)):
                datasets.append([t[key][dk][subk]["t_band_mean_hr"] for t in grp])
                box_cols.append(cl)
                is_hi.append(hi)

    bp = ax.boxplot(
        datasets, positions=positions, widths=0.56, patch_artist=True,
        showfliers=False, whis=(10, 90),
        medianprops={"color": HEX_NAVY, "linewidth": 1.6},
        whiskerprops={"color": HEX_SLATE_MID, "linewidth": 1.0},
        capprops={"color": HEX_SLATE_MID, "linewidth": 1.0},
    )
    for patch, cl, hi in zip(bp["boxes"], box_cols, is_hi):
        patch.set_facecolor(cl)
        patch.set_alpha(0.35 if hi else 0.78)
        patch.set_edgecolor(HEX_NAVY)
        patch.set_linewidth(0.8)
        if hi:
            patch.set_hatch("///")

    ax.axvline(4.48, color=HEX_SLATE_MUTED, ls="--", lw=1.1)
    ax.set_yscale("log")
    ax.set_ylim(3.0, 6.0e5)
    ax.set_xlim(-0.6, 9.6)
    ax.set_xticks([0.36, 1.91, 3.46, 5.51, 7.06, 8.61])
    ax.set_xticklabels(
        ["4QPM+DM", "CIRC", "Best VVC", "4QPM+DM", "CIRC", "Best VVC"], fontsize=8.0
    )
    ax.text(1.91, 2.8e5, "Tier A (47 Targets)", ha="center", va="top",
            fontsize=8.8, fontweight="bold", color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.2", "fc": HEX_BG_TEAL, "ec": HEX_TEAL})
    ax.text(7.06, 2.8e5, "Tier B (51 Targets)", ha="center", va="top",
            fontsize=8.8, fontweight="bold", color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.2", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE})
    from matplotlib.patches import Patch
    leg_p = [
        Patch(facecolor=HEX_SLATE_MID, alpha=0.78, edgecolor=HEX_NAVY, label="d = 1e-4 (solid)"),
        Patch(facecolor=HEX_SLATE_MID, alpha=0.35, edgecolor=HEX_NAVY, hatch="///",
              label="d = 1e-3 (hatched)"),
    ]
    ax.legend(handles=leg_p, loc="lower right", fontsize=7.6, framealpha=0.96)
    ax.grid(True, which="both", axis="y", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (10–90% Whiskers)", fontsize=9.1)
    ax.set_title("(a) Tier A vs. Tier B Exposure Distributions", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    _save_png(fig, PANELS_DIR / "fig12_a_tier_box.png")

    # (b) Tier A vs Tier B yield bars at 100 h and 1000 h caps
    fig, ax = plt.subplots(figsize=(6.6, 4.7), dpi=200)
    agg = surv["aggregate"]
    groups = (
        ("Tier A\n≤100 h", "A", "100"),
        ("Tier A\n≤1000 h", "A", "1000"),
        ("Tier B\n≤100 h", "B", "100"),
        ("Tier B\n≤1000 h", "B", "1000"),
    )
    xg = np.arange(len(groups))
    w = 0.13
    arch_bars = (
        ("4QPM+DM (1e-4)", "fqpm_dm_band_avg", "1e-4", HEX_TEAL, 0.90, "", -2.5 * w),
        ("4QPM+DM (1e-3)", "fqpm_dm_band_avg", "1e-3", HEX_TEAL, 0.42, "///", -1.5 * w),
        ("CIRC (1e-4)", "cpm_band_avg", "1e-4", HEX_BLUE, 0.90, "", -0.5 * w),
        ("CIRC (1e-3)", "cpm_band_avg", "1e-3", HEX_BLUE, 0.42, "///", 0.5 * w),
        ("Best VVC (1e-4)", "best_vvc_band_avg", "1e-4", HEX_CRIMSON, 0.90, "", 1.5 * w),
        ("Best VVC (1e-3)", "best_vvc_band_avg", "1e-3", HEX_CRIMSON, 0.42, "///", 2.5 * w),
    )
    for lbl, akey, dk, cl, alpha, ht, dx in arch_bars:
        ys = [int(agg[grp][dk]["yield_counts"][akey][cap]) for _, grp, cap in groups]
        bs = ax.bar(xg + dx, ys, width=w * 0.94, color=cl, alpha=alpha,
                    edgecolor=HEX_NAVY, linewidth=0.6, hatch=ht, label=lbl)
        for b, yv in zip(bs, ys):
            ax.text(b.get_x() + 0.5 * b.get_width(), yv + 0.45, str(yv),
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=HEX_NAVY)
    ax.axvline(1.5, color=HEX_SLATE_MUTED, ls="--", lw=1.0)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax.set_ylim(0.0, 38.5)
    ax.grid(True, axis="y", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_ylabel("Completed Targets (Tier A / 47, Tier B / 51)", fontsize=9.1)
    ax.set_title("(b) Tier A & Tier B Science Yields (100 h & 1000 h)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.96, columnspacing=0.7)
    _save_png(fig, PANELS_DIR / "fig12_b_tier_yield.png")


# -----------------------------------------------------------------------------
# Tight Shared-Scale Multi-Band 2D Galleries (fig13, fig14, fig15)
# -----------------------------------------------------------------------------
def render_showcase_star_gallery(
    surv: dict[str, Any],
    sh4: Any,
    sh3: Any,
    tic: int,
    out_path: Path,
) -> None:
    """Render tight 3-band x 6-column 2D optical gallery for one showcase star."""
    t = next(x for x in surv["targets"] if int(x["tic_id_num"]) == tic)
    rho = float(t["rho_p_ld"])
    xp_r = rho / math.sqrt(2.0)
    bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
    bands = (0, 10, 17)

    # Pre-compute shared VVC intensity scale across all 3 bands for this star
    v_maps = []
    v_coords = []
    lam_vals = []
    for bi in bands:
        px3 = f"tic_{tic}_b{bi}"
        lam_c = float(sh3[f"{px3}_lam_c"])
        lam_vals.append(lam_c)
        vx, vy = ifs_axis_coords(float(sh3[f"{px3}_vvc{bch}_shift_x"]))
        fs, fp_r, iz, ie = sh3[f"{px3}_rates"].astype(np.float64)
        vm = (
            fp_r * sh3[f"{px3}_vvc{bch}_P"] + fs * sh3[f"{px3}_vvc{bch}_S"]
            + iz * sh3[f"{px3}_vvc{bch}_Z"] + ie * sh3[f"{px3}_vvc{bch}_EZ"]
        )
        v_maps.append(np.maximum(vm, 1.0e-8))
        v_coords.append((vx, vy))
    v_lo = max(min(float(np.percentile(m, 2.0)) for m in v_maps), 1.0e-6)
    v_hi = max(max(float(np.max(m)) for m in v_maps), v_lo * 10.0)

    cmap_w = matplotlib.colormaps["magma"].copy()
    cmap_w.set_bad("#F1F5F9")

    fig, axes = plt.subplots(
        3, 6, figsize=(15.4, 8.2), dpi=190,
        gridspec_kw={"wspace": 0.09, "hspace": 0.11},
    )
    col_hdrs = (
        "4QPM Flat Star",
        "4QPM+DM Star",
        "45° Planet PSF",
        "MEFS |w_2D|",
        "Sky Coupling T_sky",
        f"VVC{bch}+IFS (P+B)",
    )
    norm_star = LogNorm(1.0e-8, 3.0e-4)
    norm_pl = LogNorm(1.0e-4, 1.0)
    norm_w = Normalize(0.0, 1.0)
    norm_ts = LogNorm(1.0e-5, 1.0)
    norm_v = LogNorm(v_lo, v_hi)

    ims_col: list[Any] = [None] * 6
    for row, bi in enumerate(bands):
        lam_c = lam_vals[row]
        sc = LAM_REF_UM / lam_c
        r_ap = 1.5 / sc
        px4 = f"tic_{tic}_b{bi}_4qpm"
        cx = sh4[f"{px4}_cx_ref"]
        cy = sh4[f"{px4}_cy_ref"]
        im_sf = np.maximum(sh4[f"{px4}_im_star_flat"], 1.0e-9)
        im_sd = np.maximum(sh4[f"{px4}_im_star_dm"], 1.0e-9)
        im_pl = np.maximum(sh4[f"{px4}_im_planet_dm"], 1.0e-6)
        w2d = np.abs(sh4[f"{px4}_w_2d"])
        w2d = w2d / max(float(np.nanmax(w2d)), 1.0e-12)
        ca = sh4[f"{px4}_ca_vis"]
        ts = np.maximum(sh4[f"{px4}_t_sky"], 1.0e-6)
        vx, vy = v_coords[row]

        row_items = (
            (im_sf, cx, cy, "inferno", norm_star),
            (im_sd, cx, cy, "inferno", norm_star),
            (im_pl, cx, cy, "magma", norm_pl),
            (w2d, ca, ca, cmap_w, norm_w),
            (ts, cx, cy, "viridis", norm_ts),
            (v_maps[row], vx, vy, "magma", norm_v),
        )
        for col, (arr, xg, yg, cm, nm) in enumerate(row_items):
            ax = axes[row, col]
            ims_col[col] = plot_map_ij(ax, arr, xg, yg, cmap=cm, norm=nm)
            if col in (0, 1, 2, 4):
                _add_4qpm_seams(ax, xg, yg, alpha=0.65)
                _add_circle(ax, xp_r, xp_r, r_ap, "#2DD4BF", ls="--", lw=1.15)
                ax.plot(xp_r, xp_r, "+", color="white", ms=5.5, mew=1.1)
            elif col == 3:
                _add_circle(ax, 0.0, 0.0, 1.5, "#2DD4BF", ls="--", lw=1.15)
            else:
                ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#34D399", ms=7.5, mew=1.3)

            if row == 0:
                ax.set_title(col_hdrs[col], fontsize=8.8, fontweight="bold",
                             color=HEX_NAVY, pad=5)
            if col == 0:
                ax.set_ylabel(f"λ = {lam_c:.3f} μm\ny [λ₁.₆₅/D]", fontsize=8.2,
                              fontweight="bold", color=HEX_NAVY)
            elif col in (3, 5):
                ax.tick_params(axis="y", labelsize=6.5)
            else:
                ax.set_yticklabels([])
            if row == 2:
                xl = ("dx [λ_sub/D]" if col == 3
                      else ("x [λ_c/D]" if col == 5 else "x [λ₁.₆₅/D]"))
                ax.set_xlabel(xl, fontsize=7.8, labelpad=2)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=6.8)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.14)
    # Bottom shared horizontal colorbars aligned strictly to columns
    cbar_specs = (
        (0, 1, "Finite-Star Contrast [Lyot]", ims_col[1]),
        (2, 2, "Planet PSF", ims_col[2]),
        (3, 3, "Norm |w_2D|", ims_col[3]),
        (4, 4, "Coupling T_sky", ims_col[4]),
        (5, 5, "IFS [e⁻/s/lens]", ims_col[5]),
    )
    for c0, c1, lbl, im_obj in cbar_specs:
        p0 = axes[2, c0].get_position()
        p1 = axes[2, c1].get_position()
        cax = fig.add_axes([p0.x0, 0.055, p1.x1 - p0.x0, 0.018])
        cb = fig.colorbar(im_obj, cax=cax, orientation="horizontal")
        if c0 == 5:
            cb.ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=3))
            cb.ax.xaxis.set_minor_formatter(NullFormatter())
            cb.ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=()))
        elif c0 in (0, 2, 4):
            cb.ax.xaxis.set_minor_formatter(NullFormatter())
        cb.set_label(lbl, fontsize=7.6, color=HEX_NAVY, labelpad=2)
        cb.ax.tick_params(labelsize=6.6, pad=1)

    q4 = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
    v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
    fig.suptitle(
        f"{t['hostname']} (Tier {t['target_group']}, ρ = {rho:.2f} λ₁.₆₅/D) — "
        f"4QPM+DM Avg = {fmt_hr(q4)} vs. VVC{bch}+IFS = {fmt_hr(v4)} (d=1e-4)",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY, y=0.965,
    )
    _save_png(fig, out_path, dpi=190)


# -----------------------------------------------------------------------------
# Noisy IFS Gallery (fig16) & VVC vs 4QPM SNR / Pixel Penalty (fig17)
# -----------------------------------------------------------------------------
def render_fig16_noisy_ifs_gallery(surv: dict[str, Any], sh3: Any) -> None:
    """Render tight 4-star noisy VVC+IFS residual gallery at 1.362 um."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    tics = (166646191, 101641846, 259237827, 38511251)
    b_idx = 10

    fig, axes = plt.subplots(
        4, 4, figsize=(13.6, 9.8), dpi=185,
        gridspec_kw={"wspace": 0.16, "hspace": 0.22},
    )
    for row, tic in enumerate(tics):
        t = by_tic[tic]
        px = f"tic_{tic}_b{b_idx}"
        lam_c = float(sh3[f"{px}_lam_c"])
        sc = LAM_REF_UM / lam_c
        bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        rates = sh3[f"{px}_rates"].astype(np.float64)
        p_u = sh3[f"{px}_vvc{bch}_P"].astype(np.float64)
        s_u = sh3[f"{px}_vvc{bch}_S"].astype(np.float64)
        z_u = sh3[f"{px}_vvc{bch}_Z"].astype(np.float64)
        ez_u = sh3[f"{px}_vvc{bch}_EZ"].astype(np.float64)
        vx, vy = ifs_axis_coords(float(sh3[f"{px}_vvc{bch}_shift_x"]))

        t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][b_idx]["t_snr10_hr"])
        t_exp_s = 3600.0 * t_exp_hr
        sim4 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1e-4, t_exp_s, 300 + row)
        sim3 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1e-3, t_exp_s, 400 + row)
        vm = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

        panels = (
            (sim4["p_cnt"] + sim4["bg_cnt"], "inferno", None, 0.0,
             float(np.max(sim4["p_cnt"] + sim4["bg_cnt"])),
             f"Noiseless P+Bg (T={fmt_hr(t_exp_hr)})", True),
            (sim4["n_raw"], "viridis", None, 0.0, float(np.max(sim4["n_raw"])),
             f"Raw d=1e-4 ({sim4['n_eff_pix']:.0f} pix)", True),
            (sim4["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm, vm), None, None,
             f"Bg-Sub d=1e-4 | SNR={sim4['snr_real']:.1f}", False),
            (sim3["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm, vm), None, None,
             f"Bg-Sub d=1e-3 | SNR={sim3['snr_real']:.1f}", True),
        )
        for col, (arr, cm, nm, v0, v1, ttl, has_cb) in enumerate(panels):
            ax = axes[row, col]
            im = plot_map_ij(ax, arr, vx, vy, cmap=cm, norm=nm, vmin=v0, vmax=v1)
            ax.plot(t["rho_p_ld"] * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
            ax.set_title(ttl, fontsize=8.0, fontweight="bold", color=HEX_NAVY, pad=3)
            ax.tick_params(labelsize=6.6)
            if col == 0:
                ax.set_ylabel(f"{t['hostname']} VVC{bch}\ny [λ_c/D]", fontsize=7.9,
                              fontweight="bold", color=HEX_NAVY)
            else:
                ax.set_yticklabels([])
            if row == 3:
                ax.set_xlabel("x [λ_c/D]", fontsize=7.8)
            else:
                ax.set_xticklabels([])
            if has_cb:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
                cb.ax.tick_params(labelsize=6.3)

    fig.suptitle(
        "Noisy VVC+IFS Poisson + Dark-Shot Realizations @ 1.362 μm (Shared Residual Scale)",
        fontsize=10.6, fontweight="bold", color=HEX_NAVY, y=0.992,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.94, bottom=0.06)
    _save_png(fig, PANELS_DIR / "fig16_noisy_ifs_gallery.png", dpi=185)


def render_fig17_vvc_vs_4qpm_snr(surv: dict[str, Any]) -> None:
    """Render 98-star SNR collapse & n_eff_pixels dark-current penalty."""
    targets = surv["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets], dtype=np.float64)
    snr_q = np.array([
        10.0 * math.sqrt(
            t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
            / t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        )
        for t in targets
    ])
    snr_v = np.array([
        10.0 * math.sqrt(
            t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
            / t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
        )
        for t in targets
    ])
    neff = np.array([
        float(np.mean([sb["n_eff_pixels"] for sb in t["vvc_ifs"]["1e-4"]["best"]["subbands"]]))
        for t in targets
    ])

    fig, ax = plt.subplots(figsize=(7.0, 4.9), dpi=200)
    ax.axhline(10.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1, label="Target SNR = 10 at d=1e-4")
    ax.semilogx(
        rhos, snr_q, "o", color=HEX_TEAL, ms=5.8, mec=HEX_NAVY, mew=0.5, alpha=0.9,
        label=f"4QPM+DM/MEFS (1 SMF pix): med SNR = {np.median(snr_q):.2f}",
    )
    sc = ax.scatter(
        rhos, snr_v, c=neff, cmap="plasma_r", marker="^", s=46,
        edgecolors=HEX_NAVY, linewidths=0.45, zorder=4,
        label=f"Best VVC+IFS ({np.min(neff):.0f}–{np.max(neff):.0f} pix): "
              f"med SNR = {np.median(snr_v):.2f}",
    )
    ax.axhline(float(np.median(snr_q)), color=HEX_TEAL, ls="--", lw=1.2, alpha=0.85)
    ax.axhline(float(np.median(snr_v)), color=HEX_CRIMSON, ls="--", lw=1.2, alpha=0.85)
    ax.text(
        0.03, 0.69,
        f"Dark-Noise Pixel Penalty (d: 1e-4 → 1e-3):\n"
        f"4QPM+DM/MEFS (1 pix): −{(1 - np.median(snr_q)/10)*100:.1f}% SNR\n"
        f"Best VVC+IFS (med {np.median(neff):.1f} pix): "
        f"−{(1 - np.median(snr_v)/10)*100:.1f}% SNR",
        transform=ax.transAxes, ha="left", va="center",
        fontsize=7.8, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": HEX_BG_AMBER, "ec": HEX_AMBER},
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.025)
    cb.set_label("VVC+IFS Effective Detector Pixels n_eff", fontsize=8.8)
    cb.ax.tick_params(labelsize=7.8)
    ax.set_xlim(0.85, 20.5)
    ax.set_ylim(3.4, 10.65)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.4)
    ax.set_ylabel("Realized SNR at d=1e-3 (Fixed T_exp from d=1e-4)", fontsize=9.1)
    ax.set_title("Detector-Pixel Dark-Current SNR Penalty: VVC+IFS vs. 4QPM+DM/MEFS",
                 fontsize=10.1, fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig17_vvc_vs_4qpm_snr.png")


# -----------------------------------------------------------------------------
# Physics Verification (fig18): 7-suite bar chart & 2000-draw MC histogram
# -----------------------------------------------------------------------------
def render_fig18_panels(vdata: dict[str, Any], all98_3way: Any) -> None:
    """Render 7-suite QA bar chart & N=2000 Poisson MC histogram separately."""
    suites = vdata["suites"]
    s1 = suites["dual_dm_4qpm_gradients_fd"]
    s2 = suites["stage1_4qpm_vs_analytic"]
    s3 = suites["dm_reciprocity_parseval"]
    s4 = suites["baseline_1p65_regression"]
    s5 = suites["subband_5pt_gl_quadrature"]
    s6 = suites["noisy_ifs_monte_carlo"]
    s7 = suites["survey_4qpm_3way_invariants"]

    checks = (
        ("S1: 4QPM Self-Adjoint", s1["self_adjoint_rel_err"], 1.0e-13),
        ("S1: Rouan On-Axis Null", s1["on_axis_null_max_amp"], 1.0e-14),
        ("S1: Dual-DM Adjoint FD", s1["dm_bandavg_fd_rel_err"], 1.0e-8),
        ("S2: 20-Band vs Analytic", s2["max_20band_rel_diff"], 3.0e-2),
        ("S2: |R_*² Ratio − 1|", abs(s2["rstar_sq_scaling_ratio"] - 1.0), 2.0e-2),
        ("S3: Slepian Reciprocity", s3["slepian_reciprocity_rel_err"], 1.0e-12),
        ("S3: Parseval Zodi", s3["parseval_zodi_rel_err"], 1.0e-12),
        ("S4: 1.65 μm Regression", s4["max_4qpm_2d_vs_analytic_rel_diff"], 3.0e-2),
        ("S5: 5-pt vs 9-pt GL", s5["max_5pt_vs_9pt_gl_rel_diff"], 1.0e-6),
        ("S5: Sep-Chip 1pt vs 5pt", s5["max_sep_chip_1pt_vs_5pt_rel_diff"], 1.0e-2),
        ("S6: IFS MC Mean (1e-4)", s6["1e-4"]["rel_mean_err"], 3.0e-2),
        ("S7: Survey Var Sum", max(s7["max_var_frac_sum_err"], 1.0e-16), 1.0e-9),
    )

    # (a) 7-suite QA bar chart
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=200)
    yp = np.arange(len(checks))
    vals = [max(float(c[1]), 1.0e-16) for c in checks]
    tols = [float(c[2]) for c in checks]
    ax.barh(yp, vals, color=HEX_TEAL, alpha=0.86, height=0.60, label="Measured Error")
    ax.scatter(tols, yp, color=HEX_CRIMSON, marker="|", s=210, lw=2.6, zorder=5,
               label="Acceptance Tolerance")
    ax.set_xscale("log")
    ax.set_xlim(1.0e-16, 2.0e-1)
    ax.set_yticks(yp)
    ax.set_yticklabels([c[0] for c in checks], fontsize=8.1)
    ax.invert_yaxis()
    ax.grid(True, which="both", axis="x", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    status_str = "ALL 7 / 7 SUITES PASS" if vdata.get("all_passed") else "CHECK FAILED"
    ax.text(
        0.97, 0.06, status_str, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.2, fontweight="bold", color=HEX_TEAL,
        bbox={"boxstyle": "round,pad=0.25", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
    )
    ax.set_xlabel("Relative Error vs. Acceptance Tolerance", fontsize=9.3)
    ax.set_title("(a) 7-Suite 4QPM+DM Physics Verification Scorecard", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig18_a_qa_suites.png")

    # (b) N=2000-draw Poisson + dark-shot Monte Carlo histogram (61 UMa)
    pf = "tic_101641846_vvc"
    p_u = all98_3way[f"{pf}_P"].astype(np.float64)
    s_u = all98_3way[f"{pf}_S"].astype(np.float64)
    z_u = all98_3way[f"{pf}_Z"].astype(np.float64)
    ez_u = all98_3way[f"{pf}_EZ"].astype(np.float64)
    fs, fp_r, iz, ie = all98_3way[f"{pf}_rates"].astype(np.float64)

    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=200)
    rng = np.random.default_rng(2026)
    n_draws = 2000
    for dk, dval, cl in (
        ("0", 0.0, HEX_BLUE),
        ("1e-4", 1.0e-4, HEX_TEAL),
        ("1e-3", 1.0e-3, HEX_CRIMSON),
    ):
        p_l = fp_r * p_u
        b_l = fs * s_u + iz * z_u + ie * ez_u
        dl = 4.0 * dval
        denom = p_l + b_l + dl
        wl = np.where(denom > 0.0, p_l / np.maximum(denom, 1.0e-300), 0.0)
        snr1 = float(np.sum(wl * p_l))
        t_exp = 100.0 / snr1
        na = rng.poisson(((p_l + b_l) * t_exp)[None, :, :], size=(n_draws,) + p_u.shape)
        nd = rng.poisson(dl * t_exp, size=(n_draws,) + p_u.shape) if dl > 0.0 else 0
        res = na + nd - ((b_l + dl) * t_exp)[None, :, :]
        sig = math.sqrt(float(np.sum((wl ** 2) * denom * t_exp)))
        snrs = np.sum(wl[None, :, :] * res, axis=(1, 2)) / sig
        ax.hist(snrs, bins=34, density=True, histtype="step", lw=2.0, color=cl,
                label=f"d={dk}: μ={np.mean(snrs):.2f}, σ={np.std(snrs, ddof=1):.2f}")
    xg = np.linspace(6.0, 14.0, 220)
    ax.plot(xg, np.exp(-0.5 * (xg - 10.0) ** 2) / math.sqrt(2.0 * math.pi),
            "k--", lw=1.6, label="Exact Theory N(10, 1)")
    ax.set_xlim(6.0, 14.0)
    ax.set_xlabel("Realized Matched-Filter SNR (at T = t_SNR=10)", fontsize=9.3)
    ax.set_ylabel("Probability Density", fontsize=9.3)
    ax.set_title("(b) N=2000 Poisson + Dark-Shot Monte Carlo (61 UMa)", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY, pad=8)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.96)
    _save_png(fig, PANELS_DIR / "fig18_b_qa_mc.png")


# -----------------------------------------------------------------------------
# Part-II Per-Star Split Renderer (98 x 5 = 490 compact crisp JPEGs)
# -----------------------------------------------------------------------------
def _init_p2_worker(lams_c: np.ndarray) -> None:
    """Open shared 4QPM & 3-way NPZ files once per worker process."""
    _P2_STATE["a4"] = np.load(ALL98_4QPM_NPZ)
    _P2_STATE["a3"] = np.load(THREEWAY_ALL98_NPZ)
    _P2_STATE["lams"] = lams_c


def _render_one_star_split(task: tuple[int, dict[str, Any]]) -> str:
    """Render 3 Slide-A JPEGs + 2 tight Slide-B rows for one target."""
    rank, t = task
    tic = int(t["tic_id_num"])
    a4 = _P2_STATE["a4"]
    a3 = _P2_STATE["a3"]
    lams = _P2_STATE["lams"]

    # ---- (a1) 20-sub-band t_SNR=10(lam) spectrum ----
    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=110)
    for nm, cl, arr4, arr3 in (
        ("4QPM+DM/MEFS", HEX_TEAL,
         [x["t_snr10_hr"] for x in t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("CIRC/MEFS", HEX_BLUE,
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("Best VVC+IFS", HEX_CRIMSON,
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-4"]["best"]["subbands"]],
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-3"]["best"]["subbands"]]),
    ):
        ax.semilogy(lams, arr4, color=cl, ls="-", lw=2.0, label=f"{nm} 1e-4")
        ax.semilogy(lams, arr3, color=cl, ls=":", lw=1.7, label=f"{nm} 1e-3")
        ax.axhline(float(np.mean(arr4)), color=cl, ls="--", lw=0.85, alpha=0.55)
    ax.axvline(1.362, color=HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.set_xlim(1.0, 1.8)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [μm]", fontsize=8.8)
    ax.set_ylabel("R=500 Sub-Band t_SNR=10 [hr]", fontsize=8.8)
    ax.set_title("(a) Broadband R=500 Exposure Spectrum", fontsize=9.6,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="best", ncol=2, fontsize=6.4, framealpha=0.95)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a1.jpg")

    # ---- (a2) t_SNR=10 vs dark current (0 .. 1e-3) ----
    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=110)
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    ax.semilogy(xp, [t["fqpm_dm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "o-", color=HEX_TEAL, lw=2.2, ms=5.2, label="4QPM+DM/MEFS")
    ax.semilogy(xp, [t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "s--", color=HEX_BLUE, lw=1.9, ms=4.5, label="CIRC/MEFS")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC4"]["t_band_mean_hr"] for d in dkeys],
                "^:", color=HEX_AMBER, lw=1.6, ms=4.3, label="VVC4+IFS")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC6"]["t_band_mean_hr"] for d in dkeys],
                "D-", color=HEX_CRIMSON, lw=1.9, ms=4.5, label="VVC6+IFS")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.6)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=8.8)
    ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=8.8)
    ax.set_title("(b) Dark-Current Sensitivity", fontsize=9.6,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.95)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a2.jpg")

    # ---- (a3) Noise-variance budget stacked bars (4QPM+DM vs Best VVC+IFS) ----
    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=110)
    b4 = int(t["vvc_ifs"]["1e-4"]["best_charge"])
    b3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
    cats = (
        "4QPM+DM\n(1e-4)",
        "4QPM+DM\n(1e-3)",
        f"VVC{b4}+IFS\n(1e-4)",
        f"VVC{b3}+IFS\n(1e-3)",
    )
    bx = np.arange(4)
    bot = np.zeros(4)
    for lbl, cl, fk in (
        ("Planet", HEX_BLUE, "mean_frac_planet"),
        ("Star", HEX_CRIMSON, "mean_frac_star"),
        ("Zodi", HEX_TEAL, "mean_frac_zodi"),
        ("Exozodi", HEX_AMBER, "mean_frac_ez"),
        ("Dark", HEX_PURPLE, "mean_frac_dark"),
    ):
        vals = np.array([
            t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"][fk],
            t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"][fk],
            t["vvc_ifs"]["1e-4"]["best"][fk],
            t["vvc_ifs"]["1e-3"]["best"][fk],
        ]) * 100.0
        ax.bar(bx, vals, bottom=bot, width=0.56, color=cl, label=lbl,
               edgecolor="white", lw=0.45)
        bot += vals
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.1)
    ax.set_ylim(0.0, 120.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Mean Band Variance Share [%]", fontsize=8.8)
    ax.set_title("(c) Noise Budget: 4QPM+DM vs. VVC+IFS", fontsize=9.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.6, framealpha=0.95, columnspacing=0.6)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a3.jpg")

    # ---- (b_top) Tight 3-panel 4QPM+DM/MEFS optics row @ 1.362 um ----
    p98 = f"tic_{tic}"
    rho = float(t["rho_p_ld"])
    xp_r = rho / math.sqrt(2.0)
    lam_c = float(lams[10])
    sc = LAM_REF_UM / lam_c
    r_ap = 1.5 / sc

    qx, qy = a4[f"{p98}_4qpm_cx"], a4[f"{p98}_4qpm_cy"]
    q_star = np.maximum(a4[f"{p98}_4qpm_star"].astype(np.float64), 1.0e-9)
    q_plan = np.maximum(a4[f"{p98}_4qpm_planet"].astype(np.float64), 1.0e-6)
    q_tsky = np.maximum(a4[f"{p98}_4qpm_tsky"].astype(np.float64), 1.0e-6)
    s_hi = max(float(np.max(q_star)) * 1.2, 1.0e-5)
    s_lo = max(s_hi * 1.0e-4, 1.0e-9)

    fig, axes = plt.subplots(
        1, 3, figsize=(11.6, 3.0), dpi=110,
        gridspec_kw={"wspace": 0.20},
    )
    top_specs = (
        (q_star, "inferno", LogNorm(s_lo, s_hi), "(1) 4QPM+DM Finite-Star PSF (1.36 μm)"),
        (q_plan, "magma", LogNorm(1.0e-4, 1.0), "(2) 45° Planet PSF (1.36 μm)"),
        (q_tsky, "viridis", LogNorm(1.0e-5, 1.0), "(3) MEFS Sky Coupling T_sky"),
    )
    for col, (arr, cm, nm, ttl) in enumerate(top_specs):
        ax = axes[col]
        im = plot_map_ij(ax, arr, qx, qy, cmap=cm, norm=nm)
        _add_4qpm_seams(ax, qx, qy, alpha=0.65)
        _add_circle(ax, xp_r, xp_r, r_ap, "#2DD4BF", ls="--", lw=1.2)
        ax.plot(xp_r, xp_r, "+", color="white", ms=6.0, mew=1.15)
        ax.set_title(ttl, fontsize=8.6, fontweight="bold", color=HEX_TEAL, pad=4)
        ax.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.8)
        if col == 0:
            ax.set_ylabel("y [λ₁.₆₅/D]", fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=6.9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
        cb.ax.tick_params(labelsize=6.5)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_b_top.jpg")

    # ---- (b_bot) Tight 2-panel benchmark row: CIRC/MEFS + Noisy VVC+IFS ----
    cx_c, cy_c = a3[f"{p98}_cpm_cx"], a3[f"{p98}_cpm_cy"]
    c_star = a3[f"{p98}_cpm_star"].astype(np.float64)
    c_plan = a3[f"{p98}_cpm_planet"].astype(np.float64)
    c_tsky = a3[f"{p98}_cpm_tsky"].astype(np.float64)

    vch = int(a3[f"{p98}_vvc_charge"])
    vx, vy = ifs_axis_coords(float(a3[f"{p98}_vvc_shift_x"]))
    vp = a3[f"{p98}_vvc_P"].astype(np.float64)
    vs = a3[f"{p98}_vvc_S"].astype(np.float64)
    vz = a3[f"{p98}_vvc_Z"].astype(np.float64)
    vez = a3[f"{p98}_vvc_EZ"].astype(np.float64)
    rates = a3[f"{p98}_vvc_rates"].astype(np.float64)
    t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"])
    sim4 = simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1e-4, 3600.0 * t_exp_hr, 1000 + rank)
    vm = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 3.1), dpi=110,
        gridspec_kw={"wspace": 0.28},
    )
    ax = axes[0]
    im_c = plot_map_ij(
        ax, np.maximum(c_star + 1.0e-4 * c_plan, 1.0e-8), cx_c, cy_c,
        cmap="inferno", norm=LogNorm(1.0e-7, 1.0e-2),
    )
    ax.contour(cx_c, cy_c, c_tsky.T, levels=[0.05, 0.25], colors="#38BDF8", linewidths=0.95)
    _add_circle(ax, rho, 0.0, r_ap, HEX_BLUE, ls="--", lw=1.2)
    ax.set_title("(4) Benchmark: CIRC/MEFS PSF + T_sky (1.36 μm)", fontsize=8.6,
                 fontweight="bold", color=HEX_BLUE, pad=4)
    ax.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.9)
    ax.set_ylabel("y [λ₁.₆₅/D]", fontsize=8.0)
    ax.tick_params(labelsize=6.9)
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.025)
    cb_c.ax.tick_params(labelsize=6.5)

    ax = axes[1]
    im_r = plot_map_ij(
        ax, sim4["resid"], vx, vy, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -vm, vm),
    )
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8.5, mew=1.35)
    ax.set_title(
        f"(5) VVC{vch}+IFS Noisy d=1e-4 | SNR={sim4['snr_real']:.1f} "
        f"({sim4['n_eff_pix']:.0f} pix)",
        fontsize=8.5, fontweight="bold", color=HEX_CRIMSON, pad=4,
    )
    ax.set_xlabel("x [λ_c/D]", fontsize=7.9)
    ax.set_ylabel("y [λ_c/D]", fontsize=8.0)
    ax.tick_params(labelsize=6.9)
    cb_r = fig.colorbar(im_r, ax=ax, fraction=0.046, pad=0.025)
    cb_r.ax.tick_params(labelsize=6.5)

    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_b_bot.jpg")
    return str(t["hostname"])


def main() -> None:
    """Render all 31 Part-I PNGs and 490 Part-II per-star split JPEGs."""
    t0 = time.perf_counter()
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    STARS_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = json.loads(STAGE1_JSON.read_text(encoding="utf-8"))
    t2d = np.load(STAGE1_2D_NPZ)
    s2 = json.loads(STAGE2_JSON.read_text(encoding="utf-8"))
    s3 = json.loads(STAGE3_JSON.read_text(encoding="utf-8"))
    d3 = np.load(STAGE3_NPZ)
    surv4 = json.loads(SURVEY_JSON.read_text(encoding="utf-8"))
    surv3 = json.loads(THREEWAY_SURVEY_JSON.read_text(encoding="utf-8"))
    sh4 = np.load(SHOW_4QPM_NPZ)
    sh3 = np.load(THREEWAY_SHOW_NPZ)
    all98_3 = np.load(THREEWAY_ALL98_NPZ)

    print("1. Rendering 31 Part-I individual split PNGs & tight galleries...")
    render_fig01_panels(s1, t2d)
    render_fig02_panels(s2)
    render_fig03_panels(s3)
    render_fig04_panels(s3)
    render_dm_gallery_2x8(
        s3, d3, slice(0, 8), PANELS_DIR / "fig05_dm_gallery_inner.png",
        "Dual 32×32 DM Optimal Surfaces — Inner Separations (1.0–2.4 λ₁.₆₅/D)",
    )
    render_dm_gallery_2x8(
        s3, d3, slice(8, 16), PANELS_DIR / "fig06_dm_gallery_outer.png",
        "Dual 32×32 DM Optimal Surfaces — Outer Separations (2.6–4.0 λ₁.₆₅/D)",
    )
    render_fig07_panels(surv4, surv3)
    render_fig08_panels(surv4)
    render_fig09_6star_gallery(surv4)
    render_fig10_panels(surv4)
    render_fig11_panels(surv4)
    render_fig12_panels(surv4)
    render_showcase_star_gallery(
        surv4, sh4, sh3, 101641846, PANELS_DIR / "fig13_61uma_2d_gallery.png"
    )
    render_showcase_star_gallery(
        surv4, sh4, sh3, 259237827, PANELS_DIR / "fig14_alsafi_2d_gallery.png"
    )
    render_showcase_star_gallery(
        surv4, sh4, sh3, 38511251, PANELS_DIR / "fig15_rana_2d_gallery.png"
    )
    render_fig16_noisy_ifs_gallery(surv4, sh3)
    render_fig17_vvc_vs_4qpm_snr(surv4)

    # Read freshly updated verification JSON right before plotting fig18
    ver = json.loads(VERIFY_JSON.read_text(encoding="utf-8"))
    render_fig18_panels(ver, all98_3)
    t_p1 = time.perf_counter() - t0
    print(f"   Part-I complete ({t_p1:.1f} s).")

    print("2. Rendering 490 Part-II split per-star JPEGs in parallel...")
    lams_c = np.array([sb["lam_c"] for sb in surv4["subbands"]], dtype=np.float64)
    tasks = [(idx + 1, tgt) for idx, tgt in enumerate(surv4["targets"])]
    n_workers = min(64, os.cpu_count() or 16)
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_p2_worker, initargs=(lams_c,)
    ) as pool:
        done = list(pool.map(_render_one_star_split, tasks))

    p1_files = sorted(PANELS_DIR.glob("fig[01][0-9]_*.png"))
    p2_files = sorted(STARS_SPLIT_DIR.glob("star_*.jpg"))
    p1_mb = sum(f.stat().st_size for f in p1_files) / (1024.0 ** 2)
    p2_mb = sum(f.stat().st_size for f in p2_files) / (1024.0 ** 2)
    print(
        f"Done in {time.perf_counter() - t0:.1f} s: "
        f"{len(p1_files)} Part-I PNGs ({p1_mb:.2f} MB), "
        f"{len(p2_files)} Part-II JPEGs ({p2_mb:.2f} MB) for {len(done)} stars."
    )


if __name__ == "__main__":
    main()
