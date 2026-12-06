#!/usr/bin/env python3
"""Render all Part-I figures and 196 Part-II per-star dossier JPEGs in parallel.

Strict design constraints:
- All comparison and yield plots use R=500 full-band average t_SNR=10 ONLY
  (no R~1.7 broadband stack curves anywhere).
- All 2D indexing='ij' maps (CIRC/MEFS, 4QPM/MEFS, VVC+IFS) are transposed (.T)
  with origin='lower' for accurate (x, y) orientation.
- Part-II per-star figures (98 x 2 = 196) save as 150 DPI JPEGs (quality 86)
  so the unified 218-slide PPTX stays comfortably under Google Slides' 100 MB cap.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1

from optics_core import (
    LAM_REF_UM,
    N_DM_ACT,
    R_LYOT_DEFAULT,
    DualDmCpmPropagator,
    build_subbands,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
FIG_DIR = OUT_DIR / "figures"
STARS_FIG_DIR = FIG_DIR / "stars"
STAGE1_JSON = OUT_DIR / "stage1_fpm_bandavg.json"
STAGE2_JSON = OUT_DIR / "stage2_conjugation_bandavg.json"
STAGE3_JSON = OUT_DIR / "stage3_dm_summary.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
SURVEY_JSON = OUT_DIR / "survey_3way_r500.json"
VERIFY_JSON = OUT_DIR / "physics_verification_3way.json"
ALL98_NPZ = OUT_DIR / "all98_maps.npz"
SHOW_NPZ = OUT_DIR / "showcase_deep_maps.npz"

# Palette constants shared with build_combined_200slide_deck.py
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
HEX_BG_SLATE = "#F8FAFC"
HEX_BG_BLUE = "#EFF6FF"
HEX_BORDER_BLUE = "#93C5FD"
HEX_BG_TEAL = "#F0FDFA"
HEX_BORDER_TEAL = "#5EEAD4"
HEX_BG_AMBER = "#FFFBEB"
HEX_BORDER_AMBER = "#FCD34D"
HEX_BG_RED = "#FEF2F2"
HEX_BORDER_RED = "#FCA5A5"
HEX_BG_PURPLE = "#F5F3FF"
HEX_BORDER_PURPLE = "#C4B5FD"
HEX_WHITE = "#FFFFFF"

SHOWCASE_8 = (
    166646191, 311063391, 213041474, 101641846,
    259237827, 38511251, 471011144, 471011145,
)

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
    """Compact human-readable exposure formatting."""
    if val < 0.1:
        return f"{val * 3600.0:.0f}s"
    if val < 10.0:
        return f"{val:.2f}h"
    if val < 1000.0:
        return f"{val:.1f}h"
    if val < 1.0e5:
        return f"{val / 1000.0:.1f}kh"
    return f"{val:.1e}h"


def _add_circle(ax: Any, x: float, y: float, r: float, color: str, ls: str = "--") -> None:
    """Overlay circular aperture or star marker."""
    ax.add_patch(Circle((x, y), r, fill=False, ec=color, ls=ls, lw=1.25))


def plot_map_ij(
    ax: Any,
    arr: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cmap: str = "inferno",
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Any:
    """Plot 2D indexing='ij' array via .T with origin='lower'."""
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
    return ax.imshow(arr.T, **kw)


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
    snr_true = math.sqrt(max(float(np.sum(w_l * p_l)) * t_exp_s, 0.0))
    wp = w_l * p_l
    wp2 = float(np.sum(wp ** 2))
    n_eff_pix = 4.0 * ((float(np.sum(wp)) ** 2) / wp2) if wp2 > 0.0 else 0.0

    return {
        "p_cnt": p_l * t_exp_s,
        "bg_cnt": b_l * t_exp_s,
        "n_raw": n_raw,
        "resid": resid,
        "snr_real": snr_real,
        "snr_true": snr_true,
        "n_eff_pix": n_eff_pix,
        "dark_per_lens": d_l * t_exp_s,
    }


def ifs_axis_coords(shift_x: float) -> tuple[np.ndarray, np.ndarray]:
    """Return lenslet-center 1D coordinates [lam_c/D] for 45x45 IFS FOV."""
    pitch = 15.0 / 45.0
    cx = -7.5 + (np.arange(45) + 0.5) * pitch + float(shift_x)
    cy = -7.5 + (np.arange(45) + 0.5) * pitch
    return cx, cy


# -----------------------------------------------------------------------------
# Part-I Overview Figures (fig01 .. fig18)
# -----------------------------------------------------------------------------
def make_fig01_stage1(s1: dict[str, Any], out_path: Path) -> None:
    """Fig 01: Stage-1 4-ring SiO2 CIRC FPM profile, LP bound, and throughput."""
    sel = s1["selected_design"]
    xv = s1["xval_2d_20_subbands"]
    lams = np.array(xv["lams_c_um"])
    s_grid = np.array(xv["s_local_grid"])
    rho_scan = np.array(xv["rho_scan_ref_ld"])
    c_prof = np.array(xv["c_prof_2d"])
    t_prof = np.array(xv["thru_tot_2d"])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=190)

    # Panel (a): 4-Ring SiO2 step profile + on-axis Airy core + F/50 scale
    ax = axes[0]
    radii = np.asarray(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.asarray(sel["heights_um"], dtype=np.float64)
    r_edges = np.concatenate([[0.0], radii])
    r_step = np.concatenate([r_edges, [1.48]])
    h_step = np.concatenate([heights, [0.0, 0.0]])
    z_cols = (HEX_AMBER, HEX_TEAL, HEX_CRIMSON, HEX_BLUE)

    for k in range(len(heights)):
        r0, r1, hk = r_edges[k], r_edges[k + 1], heights[k]
        ax.fill_between(
            [r0, r1], [0.0, 0.0], [hk, hk],
            color=z_cols[k], alpha=0.22,
        )
        ym = hk + (0.26 if hk > 0 else -0.32)
        ax.text(
            0.5 * (r0 + r1), ym, f"Z{k + 1}\n{hk:+.2f}",
            ha="center", va="bottom" if hk > 0 else "top",
            fontsize=7.3, fontweight="bold", color=z_cols[k],
        )

    ax.step(
        r_step, h_step, where="post", color=HEX_NAVY, lw=2.0,
        label=f"4-ring SiO₂ (r_N={sel['r_outer_ld']:.3f})",
    )
    ax.axhline(0.0, color=HEX_SLATE_MUTED, lw=0.9)
    ax.axvline(1.22, color=HEX_BLUE, ls=":", lw=1.2)
    ax.text(
        1.20, 2.55, "1st Airy Null\n(1.22 λ/D)",
        ha="right", va="top", fontsize=7.2, color=HEX_BLUE,
    )
    ax.set_xlim(0.0, 1.45)
    ax.set_ylim(-3.25, 3.65)
    ax.set_xlabel("Mask Radius r [λ₁.₆₅ / D]", fontsize=9.2)
    ax.set_ylabel("SiO₂ Step Height h(r) [μm]", fontsize=9.2)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)

    # Overlay on-axis 1.65 um Airy PSF intensity on right axis
    ax_airy = ax.twinx()
    r_dense = np.linspace(1e-4, 1.45, 400)
    airy = (2.0 * j1(math.pi * r_dense) / (math.pi * r_dense)) ** 2
    ax_airy.plot(
        r_dense, airy, color=HEX_BLUE, ls="-.", lw=1.35, alpha=0.82,
        label="Airy PSF (1.65 μm)",
    )
    ax_airy.fill_between(r_dense, 0.0, airy, color=HEX_BLUE, alpha=0.05)
    ax_airy.set_ylim(0.0, 1.18)
    ax_airy.set_ylabel("Norm. Airy Intensity", fontsize=8.4, color=HEX_BLUE)
    ax_airy.tick_params(axis="y", colors=HEX_BLUE, labelsize=8.0)

    # Physical scale at F/50 (1 lambda_1.65/D = 82.5 um) on top x-axis
    ax_top = ax.twiny()
    ax_top.set_xlim(0.0, 1.45 * 82.5)
    ax_top.set_xlabel("Radius at F/50 [μm] (1 λ₁.₆₅/D = 82.5 μm)", fontsize=7.9, labelpad=4)
    ax_top.tick_params(labelsize=7.7)
    ax.set_title(
        "(a) 4-Ring SiO₂ Etch Profile & Airy Core",
        fontsize=10.0, fontweight="bold", color=HEX_NAVY, pad=28,
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_airy.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.2, framealpha=0.97)

    # Panel (b): Broadband PSF contrast [1, 4] vs LP passive bound
    ax = axes[1]
    lp_worst = float(s1["lp_passive_bound"]["worst_peak_lyot_norm"])
    m_14 = (s_grid >= 1.0) & (s_grid <= 4.0)
    for b_idx, cl in (
        (0, HEX_BLUE), (10, HEX_TEAL), (17, HEX_AMBER), (19, HEX_CRIMSON)
    ):
        ax.semilogy(
            s_grid[m_14], np.maximum(c_prof[b_idx, m_14], 1e-8),
            color=cl, lw=1.7, label=f"{lams[b_idx]:.2f} μm",
        )
    ax.semilogy(
        s_grid[m_14], np.max(c_prof[:, m_14], axis=0),
        "k--", lw=2.0, label="20-band env.",
    )
    ax.axhline(
        lp_worst, color=HEX_PURPLE, ls="-.", lw=1.5,
        label=f"LP bound ({lp_worst:.2e})",
    )
    ax.set_xlim(1.0, 4.0)
    ax.set_ylim(1.0e-6, 2.0e-2)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Angular Separation s [λ_local / D]", fontsize=9.2)
    ax.set_ylabel("Raw PSF Contrast [Lyot norm]", fontsize=9.2)
    ax.text(
        0.5, 1.035, "1 λ_local/D = 34.7 mas (1.0 μm) to 61.9 mas (1.8 μm) on 6 m",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.7, color=HEX_SLATE_MID,
    )
    ax.set_title(
        "(b) Stage-1 Broadband Raw Contrast [1, 4]",
        fontsize=10.0, fontweight="bold", color=HEX_NAVY, pad=28,
    )
    ax.legend(loc="lower right", ncol=2, fontsize=7.3, framealpha=0.95)

    # Panel (c): Stage-1 broadband planet throughput
    ax = axes[2]
    iwa50 = float(sel["iwa50_med_ref_ld"])
    for b_idx, cl in (
        (0, HEX_BLUE), (10, HEX_TEAL), (17, HEX_AMBER), (19, HEX_CRIMSON)
    ):
        ax.plot(
            rho_scan, t_prof[b_idx] * 100.0, color=cl, lw=1.9,
            label=f"{lams[b_idx]:.2f} μm",
        )
    ax.axhline(50.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1)
    ax.axvline(iwa50, color=HEX_NAVY, ls="--", lw=1.2, alpha=0.85)
    ax.text(
        iwa50 + 0.08, 18.0, f"IWA₅₀ = {iwa50:.3f} λ₁.₆₅/D",
        fontsize=8.0, fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE},
    )
    ax.text(
        0.97, 0.44,
        f"Band-avg T_core:\n1.0 λ/D: {sel['t_core_1p0']*100:.1f}%\n"
        f"1.5 λ/D: {sel['t_core_1p5']*100:.1f}%\n"
        f"2.0 λ/D: {sel['t_core_2p0']*100:.1f}%",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.6, color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.26", "fc": HEX_BG_TEAL, "ec": HEX_TEAL},
    )
    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation [λ₁.₆₅ / D]", fontsize=9.2)
    ax.set_ylabel("Stage-1 Total Planet Throughput [%]", fontsize=9.2)
    ax_top_c = ax.twiny()
    ax_top_c.set_xlim(0.2 * 56.72, 4.0 * 56.72)
    ax_top_c.set_xlabel("Sky Separation [mas] (D = 6.0 m, 1.65 μm)", fontsize=7.9, labelpad=4)
    ax_top_c.tick_params(labelsize=7.7)
    ax.set_title(
        "(c) Stage-1 Broadband Planet Throughput",
        fontsize=10.0, fontweight="bold", color=HEX_NAVY, pad=28,
    )
    ax.legend(loc="lower right", ncol=2, fontsize=7.4, framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig02_stage2(s2: dict[str, Any], out_path: Path) -> None:
    """Fig 02: Stage-2 Dual-DM conjugation search & real 2-star bandavg t_10."""
    fine = s2["fine_scan_256"]
    opt = s2["optimal_conjugation"]
    flat = s2["flat_dm_baseline"]
    m_opt = opt["fine_metrics"]
    sing = s2["single_dm_256"]
    one = min(
        [r for r in fine if abs(r["z1_m"]) < 1e-6 and r["z2_m"] > 0.5],
        key=lambda r: r["proxy_bandavg"],
    )
    lams = np.linspace(1.015, 1.773, len(m_opt["mean_c_per_lam"]))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=190)

    # Panel (a): Fine (z1, dz) conjugation landscape
    ax = axes[0]
    z1v = np.array([r["z1_m"] for r in fine])
    dzv = np.array([r["dz_m"] for r in fine])
    pvals = np.array([r["proxy_bandavg"] for r in fine])
    sc = ax.scatter(z1v, dzv, c=np.log10(np.maximum(pvals, 1e-12)), cmap="viridis_r",
                    s=105, edgecolors=HEX_NAVY, linewidths=0.7)
    ax.plot(opt["z1_m"], opt["dz_m"], "o", ms=14, mfc="none", mec=HEX_CRIMSON, mew=2.4,
            label=f"Winner ({opt['z1_m']:+.1f}, {opt['z2_m']:+.1f})m")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("log10(Band-Avg Surrogate J)", fontsize=8.3)
    ax.axvline(0.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.set_xlabel("DM1 Conjugation z1 [m] (32 mm beam)", fontsize=9.2)
    ax.set_ylabel("Inter-DM Separation dz = z2 - z1 [m]", fontsize=9.2)
    ax.set_title("(a) Fine Dual-DM Conjugation Search", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.94)

    # Panel (b): Broadband DH contrast across wavelength by conjugation
    ax = axes[1]
    for arr, col, ls, lbl in (
        (flat["mean_c_per_lam"], HEX_SLATE_MID, "--", "Flat DMs"),
        (sing["mean_c_per_lam"], HEX_AMBER, "-.", "Single Pupil DM (0,0)"),
        (one["mean_c_per_lam"], HEX_BLUE, ":", f"One-sided (0,{one['z2_m']:+.0f}m)"),
        (m_opt["mean_c_per_lam"], HEX_TEAL, "-",
         f"Optimal ({opt['z1_m']:+.0f},{opt['z2_m']:+.0f}m)"),
    ):
        ax.semilogy(lams, arr, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlim(1.0, 1.8)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength lambda [um]", fontsize=9.2)
    ax.set_ylabel("Mean DH Contrast (3 l_sub/D @ 2 l_1.65/D)", fontsize=9.0)
    ax.set_title("(b) Broadband Contrast vs. Conjugation", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # Panel (c): Real 2-star band-average t_10 comparison + throughput preservation
    ax = axes[2]
    ax.plot(lams, np.array(flat["eta_p_ap_per_lam"]) * 100.0, color=HEX_SLATE_MID, ls="--",
            lw=2.0, label="Flat DM Thru [%]")
    ax.plot(lams, np.array(m_opt["eta_p_ap_per_lam"]) * 100.0, color=HEX_TEAL, lw=2.2,
            label="Opt Dual-DM Ap Thru [%]")
    ax.plot(lams, np.array(m_opt["eta_p_core_per_lam"]) * 100.0, color=HEX_BLUE, ls="-.",
            lw=1.9, label="Opt Dual-DM Core (<=0.7) [%]")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(20.0, 92.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength lambda [um]", fontsize=9.2)
    ax.set_ylabel("Planet Throughput [%]", fontsize=9.2)
    ax.set_title("(c) Aperture & Core Strehl Preservation", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig03_stage3_summary(s3: dict[str, Any], out_path: Path) -> None:
    """Fig 03: Stage-3 contrast, aperture+core throughput, and DM RMS vs rho."""
    seps = s3["separations"]
    rhos = np.array([r["rho_ref_ld"] for r in seps])
    c_flat = np.array([r["flat_mean_contrast_100"] for r in seps])
    c_dm = np.array([r["dm_mean_contrast_100"] for r in seps])
    t_flat = np.array([r["flat_mean_eta_p_ap_100"] for r in seps]) * 100.0
    t_dm = np.array([r["dm_mean_eta_p_ap_100"] for r in seps]) * 100.0
    tc_flat = np.array([r["flat_mean_eta_p_core_100"] for r in seps]) * 100.0
    tc_dm = np.array([r["dm_mean_eta_p_core_100"] for r in seps]) * 100.0
    rms1 = np.array([r["dm1_rms_nm"] for r in seps])
    rms2 = np.array([r["dm2_rms_nm"] for r in seps])
    pv1 = np.array([r["dm1_pv_nm"] for r in seps])
    pv2 = np.array([r["dm2_pv_nm"] for r in seps])
    spds = np.array([r["t_avg_speedup_vs_flat"] for r in seps])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=190)

    # Panel (a): 100-wavelength DH contrast + bandavg speedup callouts
    ax = axes[0]
    ax.semilogy(rhos, c_flat, "s--", color=HEX_SLATE_MID, lw=1.8, ms=4.5, label="Flat DMs")
    ax.semilogy(rhos, c_dm, "o-", color=HEX_TEAL, lw=2.2, ms=5.0, label="Dual-DM (Band-Avg Opt)")
    for ir in (0, 2, 5, 10, 15):
        ax.annotate(
            f"{spds[ir]:.2f}x t10\n({c_flat[ir]/c_dm[ir]:.0f}x C)",
            (rhos[ir], c_dm[ir]), textcoords="offset points", xytext=(0, -18),
            ha="center", fontsize=6.7, color=HEX_NAVY, fontweight="bold",
        )
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("100-lam Mean DH Contrast (3 l_sub/D)", fontsize=9.0)
    ax.set_title("(a) Broadband Dark-Hole Contrast Gain", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    # Panel (b): Planet aperture & core Strehl throughput vs separation
    ax = axes[1]
    ax.plot(rhos, t_flat, "s--", color=HEX_SLATE_MID, lw=1.7, ms=4.2, label="Flat DM (3 l/D Ap)")
    ax.plot(rhos, t_dm, "o-", color=HEX_TEAL, lw=2.2, ms=4.8, label="Dual-DM (3 l/D Ap)")
    ax.plot(rhos, tc_flat, "^:", color=HEX_AMBER, lw=1.5, ms=4.0, label="Flat DM Core (<=0.7)")
    ax.plot(rhos, tc_dm, "D-", color=HEX_BLUE, lw=2.0, ms=4.2, label="Dual-DM Core (<=0.7)")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(20.0, 92.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("100-lam Mean Planet Throughput [%]", fontsize=9.2)
    ax.set_title("(b) Throughput & Core Strehl Preservation", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.94)

    # Panel (c): DM RMS & PV actuation as a function of angular separation
    ax = axes[2]
    ax.plot(rhos, rms1, "o-", color=HEX_BLUE, lw=2.2, ms=4.8, label="DM1 RMS [nm]")
    ax.plot(rhos, rms2, "s--", color=HEX_TEAL, lw=2.0, ms=4.5, label="DM2 RMS [nm]")
    ax_pv = ax.twinx()
    ax_pv.plot(rhos, pv1, "^:", color=HEX_CRIMSON, lw=1.5, ms=4.0, label="DM1 PV [nm]")
    ax_pv.plot(rhos, pv2, "v:", color=HEX_AMBER, lw=1.5, ms=4.0, label="DM2 PV [nm]")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.0, max(float(np.max(rms1)), float(np.max(rms2))) * 1.25 + 10.0)
    ax_pv.set_ylim(0.0, max(float(np.max(pv1)), float(np.max(pv2))) * 1.25 + 50.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("DM Surface RMS Actuation [nm]", fontsize=9.2, color=HEX_BLUE)
    ax_pv.set_ylabel("DM Surface PV Stroke [nm]", fontsize=8.8, color=HEX_CRIMSON)
    ax.set_title("(c) DM RMS & PV Actuation vs. Separation", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    lns1, lb1 = ax.get_legend_handles_labels()
    lns2, lb2 = ax_pv.get_legend_handles_labels()
    ax.legend(lns1 + lns2, lb1 + lb2, loc="upper right", ncol=2, fontsize=6.9, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig04_dm_tradeoff(s3: dict[str, Any], out_path: Path) -> None:
    """Fig 04: DM actuation vs throughput & bandavg t_10 trade-off across 4 seps."""
    rows = s3["tradeoff_all"]
    target_rhos = (1.0, 1.4, 2.0, 3.0)
    cols = (HEX_CRIMSON, HEX_AMBER, HEX_TEAL, HEX_BLUE)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=190)

    for rho_t, cl in zip(target_rhos, cols):
        sub = sorted(
            [r for r in rows if abs(r["rho_ref_ld"] - rho_t) < 0.05],
            key=lambda r: r["dm1_rms_nm"],
        )
        rms = np.array([r["dm1_rms_nm"] for r in sub])
        t_rel = np.array([r["t_bandavg_hr"] / sub[0]["t_bandavg_hr"] for r in sub])
        thru = np.array([r["mean_eta_p_ap_20"] for r in sub]) * 100.0
        core = np.array([r["mean_eta_p_core_20"] for r in sub]) * 100.0
        c_dh = np.array([r["mean_c_20"] for r in sub])

        axes[0].plot(rms, t_rel, "o-", color=cl, lw=2.0, ms=5.0, label=f"rho={rho_t:.1f} l/D")
        i_min = int(np.argmin(t_rel))
        axes[0].plot(rms[i_min], t_rel[i_min], "*", color=cl, ms=12, mec="black", mew=0.6)

        axes[1].plot(rms, thru, "o-", color=cl, lw=2.0, ms=4.5, label=f"Ap rho={rho_t:.1f}")
        axes[1].plot(rms, core, "s--", color=cl, lw=1.3, ms=3.5, alpha=0.8)

        axes[2].semilogy(rms, c_dh, "o-", color=cl, lw=2.0, ms=4.5, label=f"rho={rho_t:.1f} l/D")

    axes[0].axhline(1.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1, label="Flat-DM baseline (1.0)")
    axes[0].set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.2)
    axes[0].set_ylabel("Band-Avg t_10 / Flat-DM t_10 (lower = faster)", fontsize=8.9)
    axes[0].set_title("(a) Actuation Sweet Spot vs. Over-Actuation", fontsize=10.0,
                      fontweight="bold", color=HEX_NAVY)
    axes[0].grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    axes[0].legend(loc="best", fontsize=7.6, framealpha=0.94)

    axes[1].set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.2)
    axes[1].set_ylabel("Planet Throughput: Ap (solid), Core (dash) [%]", fontsize=8.9)
    axes[1].set_title("(b) Excess DM Stroke Erodes Planet Core Flux", fontsize=10.0,
                      fontweight="bold", color=HEX_NAVY)
    axes[1].grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    axes[1].legend(loc="lower left", ncol=2, fontsize=7.0, framealpha=0.94)

    axes[2].set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.2)
    axes[2].set_ylabel("20-Band Mean Dark-Hole Contrast", fontsize=9.2)
    axes[2].set_title("(c) Contrast Depth vs. DM Stroke Budget", fontsize=10.0,
                      fontweight="bold", color=HEX_NAVY)
    axes[2].grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    axes[2].legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig05_06_dm_galleries(
    s1: dict[str, Any],
    s3: dict[str, Any],
    d3: Any,
    rho_indices: tuple[int, int, int, int],
    out_path: Path,
    title_prefix: str,
) -> None:
    """Fig 05 & 06: 4-separation x 3-panel DM1/DM2 shapes + 1.362um DH PSF."""
    sel = s1["selected_design"]
    radii = np.array(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.array(sel["heights_um"], dtype=np.float64)
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])
    prop = DualDmCpmPropagator(radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96)
    lam_c = float(build_subbands()[10]["lam_c"])  # 1.362 um center
    sc = LAM_REF_UM / lam_c
    act_mm = np.linspace(-15.5, 15.5, N_DM_ACT)
    e_star0 = prop.p_ent.astype(np.complex128)

    fig, axes = plt.subplots(3, 4, figsize=(15.2, 8.8), dpi=180)
    seps_s3 = s3["separations"]
    rhos_dm = d3["rhos_ref_ld"]

    for col, ir in enumerate(rho_indices):
        rho_r = float(rhos_dm[ir])
        meta = seps_s3[ir]
        a1_nm = d3["a1_all_um"][ir] * 1.0e3
        a2_nm = d3["a2_all_um"][ir] * 1.0e3
        vmax = max(20.0, float(max(np.max(np.abs(a1_nm)), np.max(np.abs(a2_nm)))))

        # Row 0: DM1 shape
        ax = axes[0, col]
        im1 = plot_map_ij(ax, a1_nm, act_mm, act_mm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        _add_circle(ax, 0.0, 0.0, 16.0, HEX_NAVY, ls="--")
        ax.set_title(
            f"rho={rho_r:.1f} l/D ({meta['regime']})\nDM1 RMS={meta['dm1_rms_nm']:.1f}nm",
            fontsize=8.6, fontweight="bold", color=HEX_NAVY,
        )
        if col == 0:
            ax.set_ylabel("DM1 y [mm]", fontsize=8.5)
        ax.tick_params(labelsize=7.2)
        fig.colorbar(im1, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.8)

        # Row 1: DM2 shape
        ax = axes[1, col]
        im2 = plot_map_ij(ax, a2_nm, act_mm, act_mm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        _add_circle(ax, 0.0, 0.0, 16.0, HEX_NAVY, ls="--")
        ax.set_title(
            f"DM2 RMS={meta['dm2_rms_nm']:.1f}nm (PV={meta['dm2_pv_nm']:.0f}nm)",
            fontsize=8.2, color=HEX_SLATE_DARK,
        )
        if col == 0:
            ax.set_ylabel("DM2 y [mm]", fontsize=8.5)
        ax.tick_params(labelsize=7.2)
        fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.8)

        # Row 2: 2D Dual-DM focal-plane dark hole at 1.362 um
        ax = axes[2, col]
        cx = np.linspace(-0.8, 5.2, 121)
        cy = np.linspace(-2.8, 2.8, 121)
        el, _ = prop.propagate_to_lyot(
            e_star0, lam_c, d3["a1_all_um"][ir], d3["a2_all_um"][ir], z1_m, z2_m
        )
        ef = prop.propagate_to_focal_grid(el, cx * sc, cy * sc)
        c_2d = (np.abs(ef) ** 2) / prop.i_peak_lyot
        im3 = plot_map_ij(ax, np.maximum(c_2d, 1e-9), cx, cy, cmap="inferno",
                          norm=LogNorm(vmin=1e-7, vmax=1e-2))
        _add_circle(ax, rho_r, 0.0, 1.5 / sc, HEX_TEAL, ls="--")
        ax.plot(0.0, 0.0, "+", color="white", ms=6, mew=1.2)
        ax.set_xlim(-0.8, 5.2)
        ax.set_ylim(-2.8, 2.8)
        ax.set_title(
            f"1.36um DH (t_avg {meta['t_avg_speedup_vs_flat']:.2f}x, "
            f"T={100*meta['rel_thru_vs_flat']:.0f}%)",
            fontsize=8.0, color=HEX_NAVY,
        )
        ax.set_xlabel("x [lambda_1.65 / D]", fontsize=8.2)
        if col == 0:
            ax.set_ylabel("y [lambda_1.65 / D]", fontsize=8.5)
        ax.tick_params(labelsize=7.2)
        fig.colorbar(im3, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.8)

    fig.suptitle(title_prefix, fontsize=11.0, fontweight="bold", color=HEX_NAVY, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97], h_pad=0.9, w_pad=0.9)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig07_stage4_chip(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 07: Stage-4 20-band chip heatmap, Fixed-1e9, Decoherence, K_PL."""
    grid = surv["stage4"]["grid"]
    rhos = np.array([g["rho_ref_ld"] for g in grid])
    lams = np.array([sb["lam_c_um"] for sb in grid[0]["subbands"]])
    eta_mat = np.array([[sb["eta_p_opt"] for sb in g["subbands"]] for g in grid]) * 100.0
    pm_med = np.array([np.median([sb["poly_mono_ratio"] for sb in g["subbands"]]) for g in grid])
    pm_q25 = np.array([np.quantile([sb["poly_mono_ratio"] for sb in g["subbands"]], 0.25)
                       for g in grid])
    pm_q75 = np.array([np.quantile([sb["poly_mono_ratio"] for sb in g["subbands"]], 0.75)
                       for g in grid])
    fl_dm = np.array([g["flat_dm_speedup_s3"] for g in grid])
    k19_med = np.array([np.median([sb["k19_ratio"] for sb in g["subbands"]]) for g in grid])
    k19_q25 = np.array([np.quantile([sb["k19_ratio"] for sb in g["subbands"]], 0.25) for g in grid])
    k19_q75 = np.array([np.quantile([sb["k19_ratio"] for sb in g["subbands"]], 0.75) for g in grid])
    k37_med = np.array([np.median([sb["k37_ratio"] for sb in g["subbands"]]) for g in grid])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=180)

    # (a) 20-subband x 16-sep heatmap
    ax = axes[0, 0]
    im = plot_map_ij(ax, eta_mat, rhos, lams, cmap="viridis", vmin=5.0, vmax=85.0)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.0)
    ax.set_ylabel("Sub-Band Center Wavelength [um]", fontsize=9.0)
    ax.set_title("(a) SNR-Opt Photonic Chip Throughput eta_p [%]", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    fig.colorbar(im, ax=ax, pad=0.02).set_label("eta_p [%]", fontsize=8.2)

    # (b) SNR-opt vs Fixed-1e9 at 4 separations
    ax = axes[0, 1]
    for ir, cl in ((0, HEX_CRIMSON), (2, HEX_AMBER), (5, HEX_TEAL), (10, HEX_BLUE)):
        sbs = grid[ir]["subbands"]
        ax.plot(lams, [sb["eta_p_opt"] * 100.0 for sb in sbs], "o-", color=cl, lw=1.8, ms=3.5,
                label=f"SNR-opt {rhos[ir]:.1f} l/D")
        ax.plot(lams, [sb["eta_p_fix9"] * 100.0 for sb in sbs], "--", color=cl, lw=1.3)
    ax.plot([], [], "k--", lw=1.2, label="Fixed C=1e9 (dashed)")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(0.0, 96.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [um]", fontsize=9.0)
    ax.set_ylabel("Chip Planet Throughput [%]", fontsize=9.0)
    ax.set_title("(b) SNR-Opt vs. Fixed-1e9 Contrast (d=1e-4)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.8, framealpha=0.94)

    # (c) Poly/Mono decoherence & Dual-DM band-avg speedup
    ax = axes[1, 0]
    ax.errorbar(rhos, pm_med, yerr=[pm_med - pm_q25, pm_q75 - pm_med], fmt="o--",
                color=HEX_CRIMSON, lw=1.8, ms=4.5, capsize=3,
                label=f"Poly/Mono penalty (med {np.median(pm_med):.3f}x)")
    ax.plot(rhos, fl_dm, "s-", color=HEX_TEAL, lw=2.1, ms=5.0,
            label=f"Flat/Dual-DM t_bandavg boost (med {np.median(fl_dm):.2f}x)")
    ax.axhline(1.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1)
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.0)
    ax.set_ylabel("Exposure Time Ratio", fontsize=9.0)
    ax.set_title("(c) Sub-Band Coherence & Dual-DM Speedup", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.94)

    # (d) K_PL = 19, 37, 88 sensitivity
    ax = axes[1, 1]
    ax.errorbar(rhos, k19_med, yerr=[k19_med - k19_q25, k19_q75 - k19_med], fmt="^-",
                color=HEX_AMBER, lw=2.0, ms=5.0, capsize=3,
                label=f"19-mode PL / Full (med {np.median(k19_med):.3f}x)")
    ax.plot(rhos, k37_med, "D-", color=HEX_BLUE, lw=2.0, ms=4.5,
            label=f"37-mode PL / Full (med {np.median(k37_med):.4f}x)")
    ax.axhline(1.0, color=HEX_NAVY, ls="--", lw=1.1, label="Full Slepian basis (K=88)")
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.0)
    ax.set_ylabel("Exposure Penalty t_10(K_PL) / t_10(88)", fontsize=9.0)
    ax.set_title("(d) Finite-Mode Photonic Lantern Sensitivity", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.94)

    fig.tight_layout(h_pad=1.2, w_pad=1.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig08_3way_optics_vs_lam(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 08: 3-way throughput, starlight rejection & n_eff_pixels vs lambda."""
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]])
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    pick = ((166646191, "Lalande 21185 (0.98)"), (101641846, "61 UMa (1.44)"),
            (38511251, "Rana (3.33)"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=190)
    for col, (tic, ttl) in enumerate(pick):
        t = by_tic[tic]
        ax = axes[col]
        sc_c = t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]
        sc_q = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]
        sc_v = t["vvc_ifs"]["1e-4"]["best"]["subbands"]
        ax.plot(lams, [x["eta_p"] * 100.0 for x in sc_c], "o-", color=HEX_TEAL, lw=2.0, ms=3.5,
                label="CIRC/MEFS eta_p")
        ax.plot(lams, [x["eta_p"] * 100.0 for x in sc_q], "s--", color=HEX_BLUE, lw=1.8, ms=3.3,
                label="4QPM/MEFS eta_p")
        ax.plot(lams, [x["eta_p_fov"] * 100.0 for x in sc_v], "^:", color=HEX_CRIMSON, lw=1.9,
                ms=3.5, label=f"Best VVC{t['vvc_ifs']['1e-4']['best_charge']} eta_p")
        ax.set_xlim(1.0, 1.8)
        ax.set_ylim(0.0, 102.0)
        ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("Sub-Band Wavelength [um]", fontsize=9.1)
        if col == 0:
            ax.set_ylabel("Planet Coupling Throughput [%]", fontsize=9.1)
        ax.set_title(ttl, fontsize=10.0, fontweight="bold", color=HEX_NAVY)

        ax2 = ax.twinx()
        ax2.plot(lams, [x["n_eff_pixels"] for x in sc_v], color=HEX_PURPLE, ls="-.", lw=1.5,
                 label="VVC n_eff_pix")
        ax2.axhline(1.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0, label="MEFS (1 pix)")
        ax2.set_ylim(0.0, max(70.0, max(x["n_eff_pixels"] for x in sc_v) * 1.15))
        if col == 2:
            ax2.set_ylabel("Effective Detector Pixels (SMF=1 vs IFS)", fontsize=8.6,
                           color=HEX_PURPLE)
        if col == 0:
            l1, b1 = ax.get_legend_handles_labels()
            l2, b2 = ax2.get_legend_handles_labels()
            ax.legend(l1 + l2, b1 + b2, loc="lower left", fontsize=6.9, framealpha=0.94)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig09_3way_spectra_6stars(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 09: 6-star R=500 t_10(lambda) spectra across 3 options at d=1e-4 & d=1e-3."""
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]])
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    six = (166646191, 213041474, 101641846, 259237827, 38511251, 471011144)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8), dpi=185)
    for idx, tic in enumerate(six):
        ax = axes[idx // 3, idx % 3]
        t = by_tic[tic]
        for dk, ls, alpha in (("1e-4", "-", 0.95), ("1e-3", ":", 0.85)):
            tc = [x["t_snr10_hr"] for x in t["cpm_mefs"][dk]["snr_optimal"]["subbands"]]
            tq = [x["t_snr10_hr"] for x in t["fqpm_mefs"][dk]["snr_optimal"]["subbands"]]
            tv = [x["t_snr10_hr"] for x in t["vvc_ifs"][dk]["best"]["subbands"]]
            sfx = " (d=1e-4)" if dk == "1e-4" else " (d=1e-3)"
            ax.semilogy(lams, tc, color=HEX_TEAL, ls=ls, lw=2.0, alpha=alpha,
                        label="CIRC/MEFS" + sfx if idx == 0 else None)
            ax.semilogy(lams, tq, color=HEX_BLUE, ls=ls, lw=1.8, alpha=alpha,
                        label="4QPM/MEFS" + sfx if idx == 0 else None)
            ax.semilogy(lams, tv, color=HEX_CRIMSON, ls=ls, lw=1.9, alpha=alpha,
                        label="Best VVC+IFS" + sfx if idx == 0 else None)
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        ax.set_title(
            f"{t['hostname']} ({t['target_group']}, {t['rho_p_ld']:.2f} l/D)\n"
            f"Avg(d=1e-4): {fmt_hr(c4)} / {fmt_hr(q4)} / {fmt_hr(v4)}",
            fontsize=8.6, fontweight="bold", color=HEX_NAVY,
        )
        ax.set_xlim(1.0, 1.8)
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        if idx // 3 == 1:
            ax.set_xlabel("Wavelength [um]", fontsize=8.8)
        if idx % 3 == 0:
            ax.set_ylabel("R=500 Sub-Band t_10 [hr]", fontsize=8.8)
        if idx == 0:
            ax.legend(loc="best", ncol=2, fontsize=6.4, framealpha=0.94)

    fig.tight_layout(h_pad=1.0, w_pad=1.1)
    fig.savefig(out_path, dpi=185, bbox_inches="tight")
    plt.close(fig)


def make_fig10_98stars_scatter(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 10: All 98 Tiers A+B band-average t_10 vs separation (d=1e-4 & d=1e-3)."""
    targets = surv["targets"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.1), dpi=190)

    for col, (dk, ttl) in enumerate((("1e-4", "(a) d = 1e-4 e-/pix/s"),
                                     ("1e-3", "(b) d = 1e-3 e-/pix/s"))):
        ax = axes[col]
        for arch_nm, mk, cl, fn in (
            ("Best VVC+IFS Band-Avg", "^", HEX_CRIMSON,
             lambda t, d: t["vvc_ifs"][d]["best"]["t_band_mean_hr"]),
            ("4QPM/MEFS Band-Avg", "s", HEX_BLUE,
             lambda t, d: t["fqpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
            ("CIRC/MEFS Band-Avg", "o", HEX_TEAL,
             lambda t, d: t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
        ):
            for grp, fill in (("A", True), ("B", False)):
                sub = [t for t in targets if t["target_group"] == grp]
                rx = [t["rho_p_ld"] for t in sub]
                ty = [fn(t, dk) for t in sub]
                ax.loglog(
                    rx, ty, mk, color=cl, ms=5.0 if fill else 5.2,
                    mfc=cl if fill else "white", mew=1.1, alpha=0.88,
                    label=f"{arch_nm} [Tier A]" if fill else None,
                )
            vals = np.array([fn(t, dk) for t in targets])
            med = float(np.median(vals))
            ax.axhline(med, color=cl, ls="--", lw=1.2, alpha=0.8)
            is_q = arch_nm.startswith("4QPM")
            y_lbl = med * (0.76 if is_q else 1.22)
            va_lbl = "top" if is_q else "bottom"
            tag = "4QPM" if is_q else ("CIRC" if arch_nm.startswith("CIRC") else "VVC")
            ax.text(14.5, y_lbl, f"{tag} med {fmt_hr(med)}", ha="right", va=va_lbl,
                    fontsize=7.2, fontweight="bold", color=cl,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.84))

        ax.set_xlim(0.85, 20.5)
        ax.set_ylim(0.25, 4.0e6)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("EEI Planet Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
        ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=9.2)
        ax.set_title(f"{ttl} — Filled=Tier A, Open=Tier B", fontsize=10.0,
                     fontweight="bold", color=HEX_NAVY)
        if col == 0:
            ax.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig11_yield_budget(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 11: R=500 full-band average yield (NO R=1.7 stack!), speedups & noise."""
    targets = surv["targets"]
    agg_ab = surv["aggregate"]["AB"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=190)

    # Panel (a): Cumulative completed targets under strict R=500 full-band average ONLY
    ax = axes[0]
    t_grid = np.geomspace(0.4, 30000.0, 360)
    curves = (
        ("CIRC/MEFS Band-Avg (d=1e-4)", HEX_TEAL, "-",
         lambda t: t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("4QPM/MEFS Band-Avg (d=1e-4)", HEX_BLUE, "-",
         lambda t: t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS Band-Avg (d=1e-4)", HEX_CRIMSON, "-",
         lambda t: t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]),
        ("CIRC/MEFS Band-Avg (d=1e-3)", HEX_TEAL, ":",
         lambda t: t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("4QPM/MEFS Band-Avg (d=1e-3)", HEX_BLUE, ":",
         lambda t: t["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS Band-Avg (d=1e-3)", HEX_CRIMSON, ":",
         lambda t: t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]),
    )
    for lbl, cl, ls, fn in curves:
        arr = np.array([fn(t) for t in targets])
        yc = np.array([np.sum(arr <= cap) for cap in t_grid], dtype=np.float64)
        ax.semilogx(t_grid, yc, color=cl, ls=ls, lw=2.1, label=lbl)
    ax.axvline(100.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.axvline(1000.0, color=HEX_SLATE_MUTED, ls="--", lw=0.9)
    ax.set_xlim(0.5, 30000.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Band-Avg Exposure Cap t_SNR=10 [hr] (R=500)", fontsize=9.1)
    ax.set_ylabel("Completed Tiers A+B Targets (of 98)", fontsize=9.1)
    ax.set_title("(a) Tiers A+B Yield Curves (Strict R=500 Avg)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.94)

    # Panel (b): Dark-current resilience speedup curves
    ax = axes[1]
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    for key, fmt, cl, lbl in (
        ("cpm_vs_best_vvc", "o-", HEX_TEAL, "CIRC Band-Avg vs Best VVC"),
        ("fqpm_vs_best_vvc", "s-", HEX_BLUE, "4QPM Band-Avg vs Best VVC"),
        ("fqpm_vs_cpm", "D--", HEX_AMBER, "CIRC / 4QPM Avg Ratio"),
    ):
        vals = [agg_ab[dk]["speedups"][key]["median"] for dk in dkeys]
        ax.semilogy(xp, vals, fmt, color=cl, lw=2.1, ms=5.0, label=lbl)
        ymul = 1.10 if key == "fqpm_vs_best_vvc" else (0.86 if key == "cpm_vs_best_vvc" else 1.0)
        va_s = ("bottom" if key == "fqpm_vs_best_vvc"
                else ("top" if key == "cpm_vs_best_vvc" else "center"))
        ax.text(xp[-1] + 0.08, vals[-1] * ymul, f"{vals[-1]:.2f}x", fontsize=7.8,
                fontweight="bold", color=cl, va=va_s)
    ax.axhline(1.0, color=HEX_SLATE_MID, ls=":", lw=1.0)
    ax.set_xlim(-0.25, 3.65)
    ax.set_ylim(0.7, 100.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=9.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e-/pix/s]", fontsize=9.1)
    ax.set_ylabel("98-Star Median Ratio", fontsize=9.1)
    ax.set_title("(b) Dark-Current Resilience (R=500 Avg)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

    # Panel (c): Mean 98-star noise variance share comparison at d=1e-3
    ax = axes[2]
    cats = ("CIRC/MEFS\n(1 pix)", "4QPM/MEFS\n(1 pix)", "Best VVC+IFS\n(~50-90 pix)")
    comps = (
        ("Planet shot", HEX_BLUE, "frac_planet"),
        ("Star leak", HEX_CRIMSON, "frac_star"),
        ("Local zodi", HEX_TEAL, "frac_zodi"),
        ("Exozodi (3z)", HEX_AMBER, "frac_ez"),
        ("Detector dark", HEX_PURPLE, "frac_dark"),
    )
    bot = np.zeros(3, dtype=np.float64)
    bx = np.arange(3)
    for lbl, cl, fk in comps:
        v_cpm = float(np.mean([t["cpm_mefs"]["1e-3"]["snr_optimal"][f"mean_{fk}"]
                               for t in targets])) * 100.0
        v_4q = float(np.mean([t["fqpm_mefs"]["1e-3"]["snr_optimal"][f"mean_{fk}"]
                              for t in targets])) * 100.0
        v_vv = float(np.mean([t["vvc_ifs"]["1e-3"]["best"][f"mean_{fk}"]
                              for t in targets])) * 100.0
        arr = np.array([v_cpm, v_4q, v_vv])
        ax.bar(bx, arr, bottom=bot, width=0.52, color=cl, label=lbl,
               edgecolor="white", linewidth=0.5)
        bot += arr
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Mean Tiers A+B Variance Share [%]", fontsize=9.1)
    ax.set_title("(c) 3-Way Noise Budget (R=500, d=1e-3)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.7, framealpha=0.95, columnspacing=0.6)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig12_tier_breakdown(surv: dict[str, Any], out_path: Path) -> None:
    """Fig 12: Tier A vs Tier B scaling, speedup CDFs, & VVC4/VVC6 crossover."""
    agg_a = surv["aggregate"]["A"]
    agg_b = surv["aggregate"]["B"]
    targets = surv["targets"]
    dkeys = ("0", "1e-5", "1e-4", "1e-3")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=190)

    # Panel (a): Tier A & Tier B medians across d
    ax = axes[0]
    xp = np.arange(4)
    for grp_agg, ls, lbl_g in ((agg_a, "-", "Tier A (47)"), (agg_b, "--", "Tier B (51)")):
        for arch_k, cl, mk, nm in (
            ("cpm_band_avg", HEX_TEAL, "o", "CIRC"),
            ("fqpm_band_avg", HEX_BLUE, "s", "4QPM"),
            ("best_vvc_band_avg", HEX_CRIMSON, "^", "Best VVC"),
        ):
            vals = [grp_agg[dk][arch_k]["median"] for dk in dkeys]
            ax.semilogy(xp, vals, color=cl, ls=ls, marker=mk, lw=1.9, ms=4.5,
                        label=f"{nm} {lbl_g}")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.8)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Dark Current d [e-/pix/s]", fontsize=9.1)
    ax.set_ylabel("Median Band-Avg t_10 [hr] (R=500)", fontsize=9.1)
    ax.set_title("(a) Tier A vs. Tier B Median Exposure Time", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", ncol=2, fontsize=6.7, framealpha=0.94)

    # Panel (b): Empirical CDF of per-star speedup VVC / CIRC and CIRC / 4QPM
    ax = axes[1]
    ys = (np.arange(len(targets)) + 0.5) / len(targets) * 100.0
    for dk, ls, lbl in (("1e-4", "-", "d=1e-4"), ("1e-3", "--", "d=1e-3")):
        sp_cv = np.sort([
            t["vvc_ifs"][dk]["best"]["t_band_mean_hr"]
            / t["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            for t in targets
        ])
        sp_qv = np.sort([
            t["vvc_ifs"][dk]["best"]["t_band_mean_hr"]
            / t["fqpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            for t in targets
        ])
        ax.semilogx(sp_cv, ys, color=HEX_TEAL, ls=ls, lw=2.0, label=f"VVC / CIRC ({lbl})")
        ax.semilogx(sp_qv, ys, color=HEX_BLUE, ls=ls, lw=1.8, label=f"VVC / 4QPM ({lbl})")
    ax.axvline(1.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.set_xlim(0.7, 150.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Per-Target Exposure Speedup Factor", fontsize=9.1)
    ax.set_ylabel("Cumulative Percentage of 98 Stars [%]", fontsize=9.1)
    ax.set_title("(b) Speedup Distribution Over Best VVC+IFS", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.3, framealpha=0.94)

    # Panel (c): CIRC/4QPM ratio vs separation
    ax = axes[2]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    rat_1e4 = np.array([
        t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        / t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        for t in targets
    ])
    rat_1e3 = np.array([
        t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        / t["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        for t in targets
    ])
    ax.loglog(rhos, rat_1e4, "o", color=HEX_TEAL, ms=5.0, alpha=0.85, label="d=1e-4")
    ax.loglog(rhos, rat_1e3, "s", color=HEX_BLUE, ms=4.2, alpha=0.75, label="d=1e-3")
    ax.axhline(1.0, color=HEX_CRIMSON, ls="--", lw=1.2, label="Equal time (1.0)")
    ax.set_xlim(0.85, 20.5)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation rho_p [lambda_1.65 / D]", fontsize=9.1)
    ax.set_ylabel("CIRC Band-Avg t_10 / Ideal 4QPM Band-Avg t_10", fontsize=8.8)
    ax.set_title("(c) Real Dispersive CIRC vs. Ideal Achromatic 4QPM", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_fig13_cpm_gallery(surv: dict[str, Any], sh_npz: Any, out_path: Path) -> None:
    """Fig 13: CIRC/MEFS 2D optical & photonic maps (Lalande 21185, 61 UMa, Rana)."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    tics = (166646191, 101641846, 38511251)
    b_idx = 10
    lam_c = float(sh_npz[f"tic_{tics[0]}_b{b_idx}_lam_c"])
    sc = LAM_REF_UM / lam_c
    r_ap_ref = 1.5 / sc

    fig, axes = plt.subplots(3, 4, figsize=(15.2, 8.7), dpi=180)
    for row, tic in enumerate(tics):
        t = by_tic[tic]
        px = f"tic_{tic}_b{b_idx}_cpm"
        cx = sh_npz[f"{px}_cx_ref"]
        cy = sh_npz[f"{px}_cy_ref"]
        im_flat = sh_npz[f"{px}_im_star_flat"]
        im_dm = sh_npz[f"{px}_im_star_dm"] + sh_npz[f"{px}_im_planet_dm"] * 1.0e-5
        w2d = np.abs(sh_npz[f"{px}_w_2d"])
        ca = sh_npz[f"{px}_ca_vis"]
        tsky = sh_npz[f"{px}_t_sky"]
        rho = float(t["rho_p_ld"])

        for col, (arr, xg, yg, cmap, norm, ttl) in enumerate((
            (np.maximum(im_flat, 1e-8), cx, cy, "inferno", LogNorm(1e-7, 1e-2),
             f"{t['hostname']}: Flat-DM Star"),
            (np.maximum(im_dm, 1e-8), cx, cy, "inferno", LogNorm(1e-7, 1e-2),
             "Dual-DM Star + 1e-5 Planet"),
            (w2d, ca, ca, "magma", None, "Chip Mode |w_2D(dx,dy)|"),
            (np.maximum(tsky, 1e-6), cx, cy, "viridis", LogNorm(1e-5, 1.0),
             "Sky Coupling T_w(x,y)"),
        )):
            ax = axes[row, col]
            if norm is not None:
                im = plot_map_ij(ax, arr, xg, yg, cmap=cmap, norm=norm)
            else:
                im = plot_map_ij(ax, arr, xg, yg, cmap=cmap, vmin=0.0,
                                 vmax=float(np.nanmax(arr)))
            if col != 2:
                _add_circle(ax, rho, 0.0, r_ap_ref, HEX_TEAL, ls="--")
                ax.plot(0.0, 0.0, "+", color="white", ms=6, mew=1.1)
            else:
                _add_circle(ax, 0.0, 0.0, 1.5, HEX_TEAL, ls="--")
            ax.set_title(ttl if row == 0 or col == 0 else "", fontsize=8.8,
                         fontweight="bold", color=HEX_NAVY)
            if row == 2:
                ax.set_xlabel("x [l_1.65/D]" if col != 2 else "dx [l_sub/D]", fontsize=8.3)
            if col == 0:
                ax.set_ylabel("y [l_1.65/D]", fontsize=8.3)
            ax.tick_params(labelsize=7.0)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    fig.suptitle("CIRC/MEFS 2D Showcase Maps @ 1.362 um (Stage-1 Flat vs Dual-DM, Chip & T_sky)",
                 fontsize=10.8, fontweight="bold", color=HEX_NAVY, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97], h_pad=0.8, w_pad=0.9)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig14_3way_2d(surv: dict[str, Any], sh_npz: Any, out_path: Path) -> None:
    """Fig 14: Side-by-side 3-way 2D optical maps for 4 showcase stars."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    tics = (101641846, 259237827, 213041474, 471011144)
    b_idx = 10
    lam_c = float(sh_npz[f"tic_{tics[0]}_b{b_idx}_lam_c"])
    sc = LAM_REF_UM / lam_c
    r_ap_ref = 1.5 / sc

    fig, axes = plt.subplots(4, 3, figsize=(13.6, 10.6), dpi=175)
    for row, tic in enumerate(tics):
        t = by_tic[tic]
        rho = float(t["rho_p_ld"])
        px = f"tic_{tic}_b{b_idx}"

        # Col 0: CIRC/MEFS
        ax = axes[row, 0]
        cx = sh_npz[f"{px}_cpm_cx_ref"]
        cy = sh_npz[f"{px}_cpm_cy_ref"]
        im_c = sh_npz[f"{px}_cpm_im_star_dm"] + sh_npz[f"{px}_cpm_im_planet_dm"] * 1e-4
        plot_map_ij(ax, np.maximum(im_c, 1e-8), cx, cy, cmap="inferno",
                    norm=LogNorm(1e-7, 1e-2))
        ax.contour(cx, cy, sh_npz[f"{px}_cpm_t_sky"].T, levels=[0.05, 0.25], colors="#38BDF8",
                   linewidths=0.9, linestyles="-")
        _add_circle(ax, rho, 0.0, r_ap_ref, HEX_TEAL, ls="--")
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        ax.set_title(f"{t['hostname']} ({rho:.2f} l/D): CIRC avg={fmt_hr(c4)}",
                     fontsize=8.4, fontweight="bold", color=HEX_TEAL)
        ax.set_ylabel("y [l_1.65/D]", fontsize=8.0)
        ax.tick_params(labelsize=6.8)

        # Col 1: 4QPM/MEFS
        ax = axes[row, 1]
        qx = sh_npz[f"{px}_4qpm_cx_ref"]
        qy = sh_npz[f"{px}_4qpm_cy_ref"]
        im_q = sh_npz[f"{px}_4qpm_im_star"] + sh_npz[f"{px}_4qpm_im_planet"] * 1e-4
        plot_map_ij(ax, np.maximum(im_q, 1e-8), qx, qy, cmap="inferno",
                    norm=LogNorm(1e-7, 1e-2))
        ax.contour(qx, qy, sh_npz[f"{px}_4qpm_t_sky"].T, levels=[0.05, 0.25], colors="#93C5FD",
                   linewidths=0.9, linestyles="-")
        xp_r = rho / math.sqrt(2.0)
        _add_circle(ax, xp_r, xp_r, r_ap_ref, HEX_BLUE, ls="--")
        q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        ax.set_title(f"4QPM/MEFS avg={fmt_hr(q4)}", fontsize=8.4,
                     fontweight="bold", color=HEX_BLUE)
        ax.tick_params(labelsize=6.8)

        # Col 2: Best VVC+IFS noiseless total intensity
        ax = axes[row, 2]
        bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        shx = float(sh_npz[f"{px}_vvc{bch}_shift_x"])
        vx, vy = ifs_axis_coords(shx)
        fs, fp_r, iz, ie = sh_npz[f"{px}_rates"]
        v_map = (fp_r * sh_npz[f"{px}_vvc{bch}_P"] + fs * sh_npz[f"{px}_vvc{bch}_S"]
                 + iz * sh_npz[f"{px}_vvc{bch}_Z"] + ie * sh_npz[f"{px}_vvc{bch}_EZ"])
        plot_map_ij(ax, np.maximum(v_map, 1e-8), vx, vy, cmap="magma",
                    norm=LogNorm(max(np.min(v_map), 1e-6), max(np.max(v_map), 1e-4)))
        ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#34D399", ms=9, mew=1.4)
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        ax.set_title(f"Best VVC{bch}+IFS avg={fmt_hr(v4)}", fontsize=8.4,
                     fontweight="bold", color=HEX_CRIMSON)
        ax.tick_params(labelsize=6.8)

    fig.suptitle("Direct 3-Way 2D Optical & Photonic/IFS Comparison @ 1.362 um (d=1e-4)",
                 fontsize=10.8, fontweight="bold", color=HEX_NAVY, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97], h_pad=0.75, w_pad=0.9)
    fig.savefig(out_path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def make_fig15_noisy_ifs_61uma(sh_npz: Any, surv: dict[str, Any], out_path: Path) -> None:
    """Fig 15: Simulated noisy VVC+IFS deep dive on 61 UMa at 1.362 & 1.672 um."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    t61 = by_tic[101641846]
    bch = int(t61["vvc_ifs"]["1e-4"]["best_charge"])
    fig, axes = plt.subplots(2, 5, figsize=(16.0, 6.2), dpi=185)

    for row, b_idx in enumerate((10, 17)):
        px = f"tic_101641846_b{b_idx}"
        lam_c = float(sh_npz[f"{px}_lam_c"])
        sc = LAM_REF_UM / lam_c
        rates = sh_npz[f"{px}_rates"]
        p_u = sh_npz[f"{px}_vvc{bch}_P"].astype(np.float64)
        s_u = sh_npz[f"{px}_vvc{bch}_S"].astype(np.float64)
        z_u = sh_npz[f"{px}_vvc{bch}_Z"].astype(np.float64)
        ez_u = sh_npz[f"{px}_vvc{bch}_EZ"].astype(np.float64)
        vx, vy = ifs_axis_coords(float(sh_npz[f"{px}_vvc{bch}_shift_x"]))

        t_exp_hr = float(t61["vvc_ifs"]["1e-4"]["best"]["subbands"][b_idx]["t_snr10_hr"])
        t_exp_s = 3600.0 * t_exp_hr
        sim4 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1.0e-4, t_exp_s, 100 + row)
        sim3 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1.0e-3, t_exp_s, 200 + row)

        vm4 = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)
        panels = (
            (sim4["p_cnt"], "inferno", None, 0.0, float(np.max(sim4["p_cnt"])),
             f"{lam_c:.2f}um Noiseless P [e-]"),
            (sim4["bg_cnt"], "inferno", None, 0.0, float(np.max(sim4["bg_cnt"])),
             "Noiseless S+Z+EZ [e-]"),
            (sim4["n_raw"], "viridis", None, 0.0, float(np.max(sim4["n_raw"])),
             f"Raw Noisy Frame (d=1e-4, T={t_exp_hr:.0f}h)"),
            (sim4["resid"], "RdBu_r", TwoSlopeNorm(vcenter=0.0, vmin=-vm4, vmax=vm4), None, None,
             f"Bg-Sub d=1e-4 | SNR={sim4['snr_real']:.1f}"),
            (sim3["resid"], "RdBu_r", TwoSlopeNorm(vcenter=0.0, vmin=-vm4, vmax=vm4), None, None,
             f"Bg-Sub d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}"),
        )
        for col, (arr, cm, nm, v0, v1, ttl) in enumerate(panels):
            ax = axes[row, col]
            im = plot_map_ij(ax, arr, vx, vy, cmap=cm, norm=nm, vmin=v0, vmax=v1)
            ax.plot(t61["rho_p_ld"] * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.4)
            ax.set_title(ttl, fontsize=8.0, fontweight="bold", color=HEX_NAVY)
            ax.tick_params(labelsize=6.6)
            if row == 1:
                ax.set_xlabel("x [l_c/D]", fontsize=7.6)
            if col == 0:
                ax.set_ylabel("y [l_c/D]", fontsize=7.6)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.4)

    fig.suptitle(f"61 UMa (1.44 l/D) Simulated VVC{bch}+IFS Noisy Frames (Photon + Dark + Shot)",
                 fontsize=10.8, fontweight="bold", color=HEX_NAVY, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], h_pad=0.9, w_pad=0.8)
    fig.savefig(out_path, dpi=185, bbox_inches="tight")
    plt.close(fig)


def make_fig16_17_noisy_ifs_batch(
    sh_npz: Any, surv: dict[str, Any], tics: tuple[int, ...], out_path: Path, suptitle: str
) -> None:
    """Fig 16 & 17: Simulated noisy VVC+IFS galleries across multiple showcase stars."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    b_idx = 10
    n_rows = len(tics)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.0, 2.75 * n_rows), dpi=180)

    for row, tic in enumerate(tics):
        t = by_tic[tic]
        px = f"tic_{tic}_b{b_idx}"
        lam_c = float(sh_npz[f"{px}_lam_c"])
        sc = LAM_REF_UM / lam_c
        bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        rates = sh_npz[f"{px}_rates"]
        p_u = sh_npz[f"{px}_vvc{bch}_P"].astype(np.float64)
        s_u = sh_npz[f"{px}_vvc{bch}_S"].astype(np.float64)
        z_u = sh_npz[f"{px}_vvc{bch}_Z"].astype(np.float64)
        ez_u = sh_npz[f"{px}_vvc{bch}_EZ"].astype(np.float64)
        vx, vy = ifs_axis_coords(float(sh_npz[f"{px}_vvc{bch}_shift_x"]))

        t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][b_idx]["t_snr10_hr"])
        t_exp_s = 3600.0 * t_exp_hr
        sim4 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1.0e-4, t_exp_s, 300 + tic % 97)
        sim3 = simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1.0e-3, t_exp_s, 400 + tic % 97)
        vm4 = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

        panels = (
            (sim4["p_cnt"] + sim4["bg_cnt"], "inferno", None, 0.0,
             float(np.max(sim4["p_cnt"] + sim4["bg_cnt"])),
             f"{t['hostname']} VVC{bch}: P+B (T={fmt_hr(t_exp_hr)})"),
            (sim4["n_raw"], "viridis", None, 0.0, float(np.max(sim4["n_raw"])),
             f"Raw Noisy Frame (d=1e-4, {sim4['n_eff_pix']:.0f} pix)"),
            (sim4["resid"], "RdBu_r", TwoSlopeNorm(vcenter=0.0, vmin=-vm4, vmax=vm4), None, None,
             f"Bg-Sub d=1e-4 | SNR={sim4['snr_real']:.1f}"),
            (sim3["resid"], "RdBu_r", TwoSlopeNorm(vcenter=0.0, vmin=-vm4, vmax=vm4), None, None,
             f"Bg-Sub d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}"),
        )
        for col, (arr, cm, nm, v0, v1, ttl) in enumerate(panels):
            ax = axes[row, col]
            im = plot_map_ij(ax, arr, vx, vy, cmap=cm, norm=nm, vmin=v0, vmax=v1)
            ax.plot(t["rho_p_ld"] * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
            ax.set_title(ttl, fontsize=7.8, fontweight="bold", color=HEX_NAVY)
            ax.tick_params(labelsize=6.5)
            if row == n_rows - 1:
                ax.set_xlabel("x [l_c/D]", fontsize=7.6)
            if col == 0:
                ax.set_ylabel("y [l_c/D]", fontsize=7.6)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.2)

    fig.suptitle(suptitle, fontsize=10.8, fontweight="bold", color=HEX_NAVY, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97], h_pad=0.8, w_pad=0.8)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig18_verification(
    vdata: dict[str, Any], all98: Any, out_path: Path
) -> None:
    """Fig 18: N=2000 Poisson IFS Monte Carlo + 7-suite verification scorecard."""
    pf = "tic_101641846_vvc"
    p_u = all98[f"{pf}_P"].astype(np.float64)
    s_u = all98[f"{pf}_S"].astype(np.float64)
    z_u = all98[f"{pf}_Z"].astype(np.float64)
    ez_u = all98[f"{pf}_EZ"].astype(np.float64)
    rates = all98[f"{pf}_rates"].astype(np.float64)
    fs, fp_r, iz, ie = rates

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), dpi=185)
    ax = axes[0]
    rng = np.random.default_rng(999)
    for dk, dval, cl in (
        ("0", 0.0, HEX_BLUE), ("1e-4", 1.0e-4, HEX_TEAL), ("1e-3", 1.0e-3, HEX_CRIMSON)
    ):
        p_l = fp_r * p_u
        b_l = fs * s_u + iz * z_u + ie * ez_u
        dl = 4.0 * dval
        denom = p_l + b_l + dl
        wl = np.where(denom > 0.0, p_l / np.maximum(denom, 1e-300), 0.0)
        snr1 = float(np.sum(wl * p_l))
        t_exp = 100.0 / snr1
        na = rng.poisson(((p_l + b_l) * t_exp)[None, :, :], size=(1500,) + p_u.shape)
        nd = rng.poisson(dl * t_exp, size=(1500,) + p_u.shape) if dl > 0 else 0
        res = na + nd - ((b_l + dl) * t_exp)[None, :, :]
        sig = math.sqrt(float(np.sum((wl ** 2) * denom * t_exp)))
        snrs = np.sum(wl[None, :, :] * res, axis=(1, 2)) / sig
        ax.hist(snrs, bins=32, density=True, histtype="step", lw=1.9, color=cl,
                label=f"d={dk}: mu={np.mean(snrs):.2f}, sig={np.std(snrs):.2f}")
    xg = np.linspace(6.0, 14.0, 200)
    ax.plot(xg, np.exp(-0.5 * (xg - 10.0) ** 2) / math.sqrt(2.0 * math.pi),
            "k--", lw=1.5, label="Theory N(10, 1)")
    ax.set_xlabel("Realized Matched-Filter SNR (T = t_SNR=10)", fontsize=9.2)
    ax.set_ylabel("Probability Density", fontsize=9.2)
    ax.set_title("(a) Poisson + Dark-Shot IFS Monte Carlo (61 UMa)", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    # Panel (b): Relative margin below tolerance across numerical suites
    ax = axes[1]
    suites = vdata["suites"]
    s_rec = suites["dm_reciprocity_parseval"]["slepian_reciprocity_rel_err"]
    s_zod = suites["dm_reciprocity_parseval"]["parseval_zodi_rel_err"]
    s_1v5 = suites["achromatic_subband_quadrature"]["max_vvc6_1pt_vs_5pt_rel_diff"]
    s_bid = max(suites["survey_3way_invariants"]["max_bandavg_identity_err"], 1e-15)
    checks = (
        ("Stage1 BandAvg FD", suites["new_gradients_fd"]["stage1_bandavg_fd_rel_err"], 1e-7),
        ("DM BandAvg FD", suites["new_gradients_fd"]["dm_bandavg_fd_rel_err"], 1e-8),
        ("Slepian Reciprocity", s_rec, 1e-12),
        ("Parseval Zodi", s_zod, 1e-3),
        ("4QPM 1.65um Regr.", suites["baseline_1p65_regression"]["max_4qpm_rel_diff"], 1e-4),
        ("VVC6 1.65um Regr.", suites["baseline_1p65_regression"]["max_vvc6_rel_diff"], 1e-4),
        ("1pt vs 5pt GL", s_1v5, 1e-2),
        ("BandAvg Id Err", s_bid, 1e-12),
    )
    yp = np.arange(len(checks))
    vals = [max(v[1], 1e-16) for v in checks]
    tols = [v[2] for v in checks]
    ax.barh(yp, vals, color=HEX_TEAL, alpha=0.85, height=0.55, label="Measured Error")
    ax.scatter(tols, yp, color=HEX_CRIMSON, marker="|", s=220, lw=2.5, zorder=5, label="Tolerance")
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 1e-1)
    ax.set_yticks(yp)
    ax.set_yticklabels([c[0] for c in checks], fontsize=8.4)
    ax.invert_yaxis()
    ax.grid(True, which="both", axis="x", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Relative Error vs. Acceptance Tolerance", fontsize=9.2)
    ax.set_title("(b) Physics, Gradient & Regression Accuracy", fontsize=10.0,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=185, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Part-II Per-Star Parallel Dossier Renderer (98 x 2 = 196 JPEGs)
# -----------------------------------------------------------------------------
def _init_p2_worker(lams_c: np.ndarray) -> None:
    """Open shared NPZ file per Part-II figure worker."""
    _P2_STATE["all98"] = np.load(ALL98_NPZ)
    _P2_STATE["lams"] = lams_c


def _render_one_star_pair(task: tuple[int, dict[str, Any]]) -> str:
    """Render star_NNN_a.jpg (spectra/dark/noise) & star_NNN_b.jpg (2D + noisy IFS)."""
    rank, t = task
    tic = int(t["tic_id_num"])
    all98 = _P2_STATE["all98"]
    lams = _P2_STATE["lams"]

    path_a = STARS_FIG_DIR / f"star_{rank:03d}_a.jpg"
    path_b = STARS_FIG_DIR / f"star_{rank:03d}_b.jpg"

    # ---- Figure A: Spectroscopy, Dark Scaling, and Noise Variance Breakdown ----
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=150)

    # Panel 0: t_10(lambda) across 1.0-1.8 um at d=1e-4 and d=1e-3
    ax = axes[0]
    for nm, cl, ls, arr4, arr3 in (
        ("CIRC/MEFS", HEX_TEAL, "-",
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("4QPM/MEFS", HEX_BLUE, "-",
         [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("Best VVC+IFS", HEX_CRIMSON, "-",
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-4"]["best"]["subbands"]],
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-3"]["best"]["subbands"]]),
    ):
        ax.semilogy(lams, arr4, color=cl, ls="-", lw=2.0, label=f"{nm} d=1e-4")
        ax.semilogy(lams, arr3, color=cl, ls=":", lw=1.7, label=f"{nm} d=1e-3")
        ax.axhline(float(np.mean(arr4)), color=cl, ls="--", lw=0.9, alpha=0.6)
    ax.axvline(1.362, color=HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.set_xlim(1.0, 1.8)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [um]", fontsize=8.8)
    ax.set_ylabel("R=500 Sub-Band t_SNR=10 [hr]", fontsize=8.8)
    ax.set_title("(a) Broadband R=500 Exposure Spectrum", fontsize=9.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="best", ncol=2, fontsize=6.4, framealpha=0.93)

    # Panel 1: Band-avg t_10 vs Dark Current (with VVC4 vs VVC6)
    ax = axes[1]
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    ax.semilogy(xp, [t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "o-", color=HEX_TEAL, lw=2.1, ms=5.0, label="CIRC/MEFS Avg")
    ax.semilogy(xp, [t["fqpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "s-", color=HEX_BLUE, lw=1.9, ms=4.5, label="4QPM/MEFS Avg")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC4"]["t_band_mean_hr"] for d in dkeys],
                "^:", color=HEX_AMBER, lw=1.6, ms=4.2, label="VVC4+IFS Avg")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC6"]["t_band_mean_hr"] for d in dkeys],
                "D-", color=HEX_CRIMSON, lw=1.9, ms=4.5, label="VVC6+IFS Avg")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.5)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e-/pix/s]", fontsize=8.8)
    ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=8.8)
    ax.set_title("(b) Band-Average Dark-Current Sensitivity", fontsize=9.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.93)

    # Panel 2: 3-Way mean variance budget at d=1e-3
    ax = axes[2]
    bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
    cats = ("CIRC\n(1 pix)", "4QPM\n(1 pix)", f"VVC{bch3}\nIFS")
    bx = np.arange(3)
    bot = np.zeros(3)
    for lbl, cl, fk in (
        ("Planet", HEX_BLUE, "mean_frac_planet"),
        ("Star", HEX_CRIMSON, "mean_frac_star"),
        ("Zodi", HEX_TEAL, "mean_frac_zodi"),
        ("Exozodi", HEX_AMBER, "mean_frac_ez"),
        ("Dark", HEX_PURPLE, "mean_frac_dark"),
    ):
        vals = np.array([
            t["cpm_mefs"]["1e-3"]["snr_optimal"][fk],
            t["fqpm_mefs"]["1e-3"]["snr_optimal"][fk],
            t["vvc_ifs"]["1e-3"]["best"][fk],
        ]) * 100.0
        ax.bar(bx, vals, bottom=bot, width=0.52, color=cl, label=lbl, edgecolor="white", lw=0.4)
        bot += vals
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Mean Variance Share @ d=1e-3 [%]", fontsize=8.8)
    ax.set_title("(c) 3-Way Variance Budget (d=1e-3)", fontsize=9.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.4, framealpha=0.94, columnspacing=0.6)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(path_a, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 86})
    plt.close(fig)

    # ---- Figure B: 2x3 Simulated 2D Optical + Noisy IFS Visual Dossier ----
    p98 = f"tic_{tic}"
    rho = float(t["rho_p_ld"])
    lam_c = float(lams[10])  # 1.362 um
    sc = LAM_REF_UM / lam_c
    r_ap = 1.5 / sc

    cx_c = all98[f"{p98}_cpm_cx"]
    cy_c = all98[f"{p98}_cpm_cy"]
    c_star = all98[f"{p98}_cpm_star"]
    c_plan = all98[f"{p98}_cpm_planet"]
    c_tsky = all98[f"{p98}_cpm_tsky"]

    cx_q = all98[f"{p98}_4qpm_cx"]
    cy_q = all98[f"{p98}_4qpm_cy"]
    q_star = all98[f"{p98}_4qpm_star"]
    q_plan = all98[f"{p98}_4qpm_planet"]
    q_tsky = all98[f"{p98}_4qpm_tsky"]

    vch = int(all98[f"{p98}_vvc_charge"])
    vx, vy = ifs_axis_coords(float(all98[f"{p98}_vvc_shift_x"]))
    vp = all98[f"{p98}_vvc_P"].astype(np.float64)
    vs = all98[f"{p98}_vvc_S"].astype(np.float64)
    vz = all98[f"{p98}_vvc_Z"].astype(np.float64)
    vez = all98[f"{p98}_vvc_EZ"].astype(np.float64)
    rates = all98[f"{p98}_vvc_rates"].astype(np.float64)

    t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"])
    t_exp_s = 3600.0 * t_exp_hr
    sim4 = simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1.0e-4, t_exp_s, 1000 + rank)
    sim3 = simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1.0e-3, t_exp_s, 2000 + rank)
    vm = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 6.2), dpi=150)

    # (0, 0) CIRC/MEFS Dual-DM PSF
    ax = axes[0, 0]
    im = plot_map_ij(ax, np.maximum(c_star + 1e-4 * c_plan, 1e-8), cx_c, cy_c,
                     cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    _add_circle(ax, rho, 0.0, r_ap, HEX_TEAL)
    ax.set_title("(1) CIRC/MEFS Dual-DM PSF (1.36um)", fontsize=8.8, fontweight="bold",
                 color=HEX_TEAL)
    ax.set_ylabel("y [l_1.65/D]", fontsize=8.0)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    # (0, 1) CIRC/MEFS Sky Coupling
    ax = axes[0, 1]
    im = plot_map_ij(ax, np.maximum(c_tsky, 1e-6), cx_c, cy_c,
                     cmap="viridis", norm=LogNorm(1e-5, 1.0))
    _add_circle(ax, rho, 0.0, r_ap, HEX_TEAL)
    ax.set_title("(2) CIRC/MEFS Sky Coupling T_w", fontsize=8.8, fontweight="bold",
                 color=HEX_TEAL)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    # (0, 2) 4QPM/MEFS PSF + T_sky contours
    ax = axes[0, 2]
    im = plot_map_ij(ax, np.maximum(q_star + 1e-4 * q_plan, 1e-8), cx_q, cy_q,
                     cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    ax.contour(cx_q, cy_q, q_tsky.T, levels=[0.05, 0.25], colors="#93C5FD", linewidths=0.9)
    xp_r = rho / math.sqrt(2.0)
    _add_circle(ax, xp_r, xp_r, r_ap, HEX_BLUE)
    ax.set_title("(3) Ideal 4QPM/MEFS PSF + T_w", fontsize=8.8, fontweight="bold",
                 color=HEX_BLUE)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    # (1, 0) VVC+IFS noiseless P+B counts
    ax = axes[1, 0]
    pb_cnt = np.maximum(sim4["p_cnt"] + sim4["bg_cnt"], 1e-3)
    im = plot_map_ij(ax, pb_cnt, vx, vy, cmap="magma",
                     norm=LogNorm(max(float(np.min(pb_cnt)), 1e-2), float(np.max(pb_cnt))))
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#34D399", ms=8, mew=1.3)
    ax.set_title(f"(4) VVC{vch}+IFS P+Bg (T={fmt_hr(t_exp_hr)})", fontsize=8.6,
                 fontweight="bold", color=HEX_CRIMSON)
    ax.set_xlabel("x [l_c/D]", fontsize=8.0)
    ax.set_ylabel("y [l_c/D]", fontsize=8.0)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    # (1, 1) VVC+IFS Noisy Bg-Subtracted @ d=1e-4
    ax = axes[1, 1]
    im = plot_map_ij(ax, sim4["resid"], vx, vy, cmap="RdBu_r",
                     norm=TwoSlopeNorm(vcenter=0.0, vmin=-vm, vmax=vm))
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
    ax.set_title(f"(5) Noisy IFS d=1e-4 | SNR={sim4['snr_real']:.1f}", fontsize=8.6,
                 fontweight="bold", color=HEX_NAVY)
    ax.set_xlabel("x [l_c/D]", fontsize=8.0)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    # (1, 2) VVC+IFS Noisy Bg-Subtracted @ d=1e-3 (same T_exp)
    ax = axes[1, 2]
    im = plot_map_ij(ax, sim3["resid"], vx, vy, cmap="RdBu_r",
                     norm=TwoSlopeNorm(vcenter=0.0, vmin=-vm, vmax=vm))
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
    ax.set_title(f"(6) Noisy IFS d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}",
                 fontsize=8.6, fontweight="bold", color=HEX_CRIMSON)
    ax.set_xlabel("x [l_c/D]", fontsize=8.0)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).ax.tick_params(labelsize=6.6)

    for ax_i in axes.ravel():
        ax_i.tick_params(labelsize=6.8)

    fig.tight_layout(h_pad=0.9, w_pad=0.9)
    fig.savefig(path_b, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 86})
    plt.close(fig)
    return t["hostname"]


def main() -> None:
    """Render all 18 Part-I figures and 196 Part-II per-star dossier JPEGs."""
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    STARS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE2_JSON.open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        surv = json.load(fp)
    with VERIFY_JSON.open("r", encoding="utf-8") as fp:
        ver = json.load(fp)
    d3 = np.load(STAGE3_NPZ)
    all98 = np.load(ALL98_NPZ)
    sh_npz = np.load(SHOW_NPZ)

    print("1. Rendering 18 Part-I overview, DM-gallery, & noisy-IFS figures...")
    make_fig01_stage1(s1, FIG_DIR / "fig01_stage1_fpm_bandavg.png")
    make_fig02_stage2(s2, FIG_DIR / "fig02_stage2_conjugation_bandavg.png")
    make_fig03_stage3_summary(s3, FIG_DIR / "fig03_stage3_16sep_rms_summary.png")
    make_fig04_dm_tradeoff(s3, FIG_DIR / "fig04_dm_actuation_tradeoff.png")
    make_fig05_06_dm_galleries(
        s1, s3, d3, (0, 1, 2, 3), FIG_DIR / "fig05_dm_gallery_inner.png",
        "Dual 32x32 DM Surface Shapes & Dark Holes: Inner Separations (1.0 - 1.6 l_1.65/D)",
    )
    make_fig05_06_dm_galleries(
        s1, s3, d3, (5, 7, 10, 15), FIG_DIR / "fig06_dm_gallery_outer.png",
        "Dual 32x32 DM Surface Shapes & Dark Holes: Mid/Outer Separations (2.0 - 4.0 l_1.65/D)",
    )
    make_fig07_stage4_chip(surv, FIG_DIR / "fig07_stage4_chip_lantern.png")
    make_fig08_3way_optics_vs_lam(surv, FIG_DIR / "fig08_3way_optics_vs_lam.png")
    make_fig09_3way_spectra_6stars(surv, FIG_DIR / "fig09_3way_spectra_6stars.png")
    make_fig10_98stars_scatter(surv, FIG_DIR / "fig10_98stars_bandavg_scatter.png")
    make_fig11_yield_budget(surv, FIG_DIR / "fig11_yield_speedup_budget.png")
    make_fig12_tier_breakdown(surv, FIG_DIR / "fig12_tier_breakdown_speedups.png")
    make_fig13_cpm_gallery(surv, sh_npz, FIG_DIR / "fig13_cpm_2d_gallery.png")
    make_fig14_3way_2d(surv, sh_npz, FIG_DIR / "fig14_3way_2d_comparison.png")
    make_fig15_noisy_ifs_61uma(sh_npz, surv, FIG_DIR / "fig15_noisy_ifs_61uma.png")
    make_fig16_17_noisy_ifs_batch(
        sh_npz, surv, (166646191, 259237827, 38511251),
        FIG_DIR / "fig16_noisy_ifs_inner_outer.png",
        "Simulated Noisy VVC+IFS Frames: Inner to Outer (Lalande 21185, Alsafi, Rana @ 1.36um)",
    )
    make_fig16_17_noisy_ifs_batch(
        sh_npz, surv, (311063391, 213041474, 471011144, 471011145),
        FIG_DIR / "fig17_noisy_ifs_wide_faint.png",
        "Simulated Noisy VVC+IFS Frames: Faint & Wide (V538 Aur, HD 32147, Toliman, Rigil K.)",
    )
    make_fig18_verification(ver, all98, FIG_DIR / "fig18_physics_mc_verification.png")

    lams_c = np.array([sb["lam_c"] for sb in surv["subbands"]], dtype=np.float64)
    tasks = [(rank, t) for rank, t in enumerate(surv["targets"], start=1)]
    print(f"2. Rendering 196 Part-II per-star dossier JPEGs across {len(tasks)} targets...")
    with ProcessPoolExecutor(
        max_workers=98, initializer=_init_p2_worker, initargs=(lams_c,)
    ) as ex:
        list(ex.map(_render_one_star_pair, tasks))

    print(f"Rendered all Part-I and Part-II figures cleanly in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
