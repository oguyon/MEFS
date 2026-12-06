#!/usr/bin/env python3
"""Render individual split Part-I plots, tight shared-scale galleries, & Part-II.

Key design guarantees:
- Every multi-plot slide receives separate individual image files.
- Stage-1 plots (profile, contrast, throughput) all start at 0 l/D on x-axis.
- Stage-4 2D throughput heatmap is rendered ~square for its own dedicated slide.
- Image galleries (DM shapes, 2D coronagraph, noisy IFS) pack panels tightly
  without repeating shared scales or colorbars.
- Part-II 98 star dossiers save 3 separate Slide-A plots + 2 tight Slide-B rows.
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
from matplotlib.ticker import FormatStrFormatter
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import optics_core as oc  # noqa: E402
import render_all_figures as rf  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
PANELS_DIR = OUT_DIR / "figures" / "panels"
STARS_SPLIT_DIR = OUT_DIR / "figures" / "stars_split"

_P2_STATE: dict[str, Any] = {}


def _save(fig: Any, path: Path, dpi: int = 200) -> None:
    """Save crisp PNG figure tightly and close."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Stage 1 (fig01): 3 separate PNGs, ALL starting strictly at 0 l/D on x-axis
# -----------------------------------------------------------------------------
def render_fig01_panels(s1: dict[str, Any]) -> None:
    """Render Stage-1 profile, contrast [0, 4], and throughput [0, 4] separately."""
    sel = s1["selected_design"]
    xv = s1["xval_2d_20_subbands"]
    lams = np.array(xv["lams_c_um"])
    s_grid = np.array(xv["s_local_grid"])
    rho_scan = np.array(xv["rho_scan_ref_ld"])
    c_prof = np.array(xv["c_prof_2d"])
    t_prof = np.array(xv["thru_tot_2d"])
    radii = np.asarray(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.asarray(sel["heights_um"], dtype=np.float64)

    # Exact throughput points at rho = 0.0, 0.05, 0.10, 0.15 l_1.65/D
    prop = oc.DualDmCpmPropagator(
        radii, heights, r_lyot=oc.R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    z_dm = np.zeros((oc.N_DM_ACT, oc.N_DM_ACT), dtype=np.float64)
    rho_pre = np.array([0.0, 0.05, 0.10, 0.15], dtype=np.float64)
    rho_full = np.concatenate([rho_pre, rho_scan])
    band_sel = ((0, rf.HEX_BLUE), (10, rf.HEX_TEAL), (17, rf.HEX_AMBER), (19, rf.HEX_CRIMSON))
    t_pre: dict[int, np.ndarray] = {}
    for bi, _ in band_sel:
        lam = float(lams[bi])
        sc = oc.LAM_REF_UM / lam
        vals = []
        for rv in rho_pre:
            e_in = prop.p_ent * np.exp(1j * math.pi * (rv * sc) * prop.uu)
            el, _ = prop.propagate_to_lyot(e_in, lam, z_dm, z_dm, 0.0, 0.0)
            vals.append(float(np.sum(np.abs(el) ** 2)) / prop.sum_p_ent2)
        t_pre[bi] = np.array(vals, dtype=np.float64)

    # Panel (a): 4-Ring SiO2 Etch Profile & Airy Core (starts at 0 l/D)
    fig, ax = plt.subplots(figsize=(5.3, 4.7), dpi=200)
    r_edges = np.concatenate([[0.0], radii])
    r_step = np.concatenate([r_edges, [1.48]])
    h_step = np.concatenate([heights, [0.0, 0.0]])
    z_cols = (rf.HEX_AMBER, rf.HEX_TEAL, rf.HEX_CRIMSON, rf.HEX_BLUE)
    for k in range(len(heights)):
        r0, r1, hk = r_edges[k], r_edges[k + 1], heights[k]
        ax.fill_between([r0, r1], [0.0, 0.0], [hk, hk], color=z_cols[k], alpha=0.22)
        ym = hk + (0.26 if hk > 0 else -0.32)
        ax.text(
            0.5 * (r0 + r1), ym, f"Z{k + 1}\n{hk:+.2f}",
            ha="center", va="bottom" if hk > 0 else "top",
            fontsize=7.6, fontweight="bold", color=z_cols[k],
        )
    ax.step(
        r_step, h_step, where="post", color=rf.HEX_NAVY, lw=2.1,
        label=f"4-ring SiO₂ (r_N={sel['r_outer_ld']:.3f})",
    )
    ax.axhline(0.0, color=rf.HEX_SLATE_MUTED, lw=0.9)
    ax.axvline(1.22, color=rf.HEX_BLUE, ls=":", lw=1.2)
    ax.text(
        1.20, 2.55, "1st Airy Null\n(1.22 λ/D)",
        ha="right", va="top", fontsize=7.5, color=rf.HEX_BLUE,
    )
    ax.set_xlim(0.0, 1.45)
    ax.set_ylim(-3.25, 3.65)
    ax.set_xlabel("Mask Radius r [λ₁.₆₅ / D]", fontsize=9.4)
    ax.set_ylabel("SiO₂ Step Height h(r) [μm]", fontsize=9.4)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)

    ax_airy = ax.twinx()
    r_dense = np.linspace(1e-4, 1.45, 400)
    airy = (2.0 * j1(math.pi * r_dense) / (math.pi * r_dense)) ** 2
    ax_airy.plot(
        r_dense, airy, color=rf.HEX_BLUE, ls="-.", lw=1.4, alpha=0.82,
        label="Airy PSF (1.65 μm)",
    )
    ax_airy.fill_between(r_dense, 0.0, airy, color=rf.HEX_BLUE, alpha=0.05)
    ax_airy.set_ylim(0.0, 1.18)
    ax_airy.set_ylabel("Norm. Airy Intensity", fontsize=8.6, color=rf.HEX_BLUE)
    ax_airy.tick_params(axis="y", colors=rf.HEX_BLUE, labelsize=8.2)

    ax_top = ax.twiny()
    ax_top.set_xlim(0.0, 1.45 * 82.5)
    ax_top.set_xlabel("Radius at F/50 [μm] (1 λ₁.₆₅/D = 82.5 μm)", fontsize=8.0, labelpad=4)
    ax_top.tick_params(labelsize=7.8)
    ax.set_title(
        "(a) 4-Ring SiO₂ Etch Profile & Airy Core",
        fontsize=10.2, fontweight="bold", color=rf.HEX_NAVY, pad=28,
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_airy.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.4, framealpha=0.97)
    _save(fig, PANELS_DIR / "fig01_a_profile.png")

    # Panel (b): Broadband Raw Contrast starting strictly at 0.0 l/D
    fig, ax = plt.subplots(figsize=(5.3, 4.7), dpi=200)
    lp_worst = float(s1["lp_passive_bound"]["worst_peak_lyot_norm"])
    m_04 = s_grid <= 4.001
    ax.axvspan(1.0, 4.0, color=rf.HEX_BG_TEAL, alpha=0.45, zorder=0)
    ax.axvline(1.0, color=rf.HEX_TEAL, ls=":", lw=1.1, alpha=0.8)
    for bi, cl in band_sel:
        ax.semilogy(
            s_grid[m_04], np.maximum(c_prof[bi, m_04], 1e-8),
            color=cl, lw=1.8, label=f"{lams[bi]:.2f} μm",
        )
    ax.semilogy(
        s_grid[m_04], np.max(c_prof[:, m_04], axis=0),
        "k--", lw=2.0, label="20-band env.",
    )
    ax.hlines(
        lp_worst, 1.0, 4.0, colors=rf.HEX_PURPLE, linestyles="-.", lw=1.6,
        label=f"LP [1,4] ({lp_worst:.2e})",
    )
    ax.text(
        0.50, 1.6e-6, "Core\n[0, 1]", ha="center", va="bottom",
        fontsize=7.6, color=rf.HEX_SLATE_MID, fontweight="bold",
    )
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(1.0e-6, 6.0e-2)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Angular Separation s [λ_local / D]", fontsize=9.4)
    ax.set_ylabel("Raw PSF Contrast [Lyot norm]", fontsize=9.4)
    ax.text(
        0.5, 1.035, "1 λ_local/D = 34.7 mas (1.0 μm) to 61.9 mas (1.8 μm) on 6 m",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.6, color=rf.HEX_SLATE_MID,
    )
    ax.set_title(
        "(b) Stage-1 Broadband Raw Contrast [0, 4]",
        fontsize=10.2, fontweight="bold", color=rf.HEX_NAVY, pad=28,
    )
    ax.legend(loc="lower right", ncol=2, fontsize=7.3, framealpha=0.96)
    _save(fig, PANELS_DIR / "fig01_b_contrast.png")

    # Panel (c): Broadband Planet Throughput starting strictly at 0.0 l/D
    fig, ax = plt.subplots(figsize=(5.3, 4.7), dpi=200)
    iwa50 = float(sel["iwa50_med_ref_ld"])
    for bi, cl in band_sel:
        t_full = np.concatenate([t_pre[bi], t_prof[bi]]) * 100.0
        ax.plot(rho_full, t_full, color=cl, lw=1.9, label=f"{lams[bi]:.2f} μm")
    ax.axhline(50.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.1)
    ax.axvline(iwa50, color=rf.HEX_NAVY, ls="--", lw=1.2, alpha=0.85)
    ax.text(
        iwa50 + 0.09, 19.0, f"IWA₅₀ = {iwa50:.3f} λ₁.₆₅/D",
        fontsize=8.0, fontweight="bold", color=rf.HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": rf.HEX_BG_BLUE, "ec": rf.HEX_BORDER_BLUE},
    )
    ax.text(
        0.97, 0.43,
        f"Band-avg T_core:\n1.0 λ/D: {sel['t_core_1p0']*100:.1f}%\n"
        f"1.5 λ/D: {sel['t_core_1p5']*100:.1f}%\n"
        f"2.0 λ/D: {sel['t_core_2p0']*100:.1f}%",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.7, color=rf.HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.26", "fc": rf.HEX_BG_TEAL, "ec": rf.HEX_TEAL},
    )
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation [λ₁.₆₅ / D]", fontsize=9.4)
    ax.set_ylabel("Stage-1 Total Planet Throughput [%]", fontsize=9.4)
    ax_top_c = ax.twiny()
    ax_top_c.set_xlim(0.0, 4.0 * 56.72)
    ax_top_c.set_xlabel("Sky Separation [mas] (D = 6.0 m, 1.65 μm)", fontsize=8.0, labelpad=4)
    ax_top_c.tick_params(labelsize=7.8)
    ax.set_title(
        "(c) Stage-1 Broadband Planet Throughput",
        fontsize=10.2, fontweight="bold", color=rf.HEX_NAVY, pad=28,
    )
    ax.legend(loc="lower right", ncol=2, fontsize=7.4, framealpha=0.96)
    _save(fig, PANELS_DIR / "fig01_c_throughput.png")


# -----------------------------------------------------------------------------
# Stage 2 (fig02), Stage 3 (fig03), Trade-off (fig04): separate PNGs
# -----------------------------------------------------------------------------
def render_fig02_panels(s2: dict[str, Any]) -> None:
    """Render Stage-2 conjugation search, contrast, and throughput separately."""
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

    # (a) Search
    fig, ax = plt.subplots(figsize=(5.3, 4.5), dpi=200)
    z1v = np.array([r["z1_m"] for r in fine])
    dzv = np.array([r["dz_m"] for r in fine])
    pvals = np.array([r["proxy_bandavg"] for r in fine])
    sc = ax.scatter(
        z1v, dzv, c=np.log10(np.maximum(pvals, 1e-12)), cmap="viridis_r",
        s=105, edgecolors=rf.HEX_NAVY, linewidths=0.7,
    )
    ax.plot(
        opt["z1_m"], opt["dz_m"], "o", ms=14, mfc="none", mec=rf.HEX_CRIMSON, mew=2.4,
        label=f"Winner ({opt['z1_m']:+.1f}, {opt['z2_m']:+.1f}) m",
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("log₁₀(Band-Avg Surrogate J)", fontsize=8.4)
    ax.axvline(0.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.set_xlabel("DM1 Conjugation z₁ [m] (32 mm beam)", fontsize=9.3)
    ax.set_ylabel("Inter-DM Separation Δz = z₂ − z₁ [m]", fontsize=9.3)
    ax.set_title("(a) Fine Dual-DM Conjugation Search", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig02_a_search.png")

    # (b) Contrast
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    for arr, col, ls, lbl in (
        (flat["mean_c_per_lam"], rf.HEX_SLATE_MID, "--", "Flat DMs"),
        (sing["mean_c_per_lam"], rf.HEX_AMBER, "-.", "Single Pupil DM (0, 0)"),
        (one["mean_c_per_lam"], rf.HEX_BLUE, ":", f"One-sided (0, {one['z2_m']:+.0f} m)"),
        (m_opt["mean_c_per_lam"], rf.HEX_TEAL, "-",
         f"Optimal ({opt['z1_m']:+.0f}, {opt['z2_m']:+.0f} m)"),
    ):
        ax.semilogy(lams, arr, color=col, ls=ls, lw=2.1, label=lbl)
    ax.set_xlim(1.0, 1.8)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength λ [μm]", fontsize=9.3)
    ax.set_ylabel("Mean DH Contrast (3 λ_sub/D @ 2 λ₁.₆₅/D)", fontsize=9.1)
    ax.set_title("(b) Broadband Contrast vs. Conjugation", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig02_b_contrast.png")

    # (c) Throughput preservation
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    ax.plot(lams, np.array(flat["eta_p_ap_per_lam"]) * 100.0, color=rf.HEX_SLATE_MID,
            ls="--", lw=2.0, label="Flat DM Thru [%]")
    ax.plot(lams, np.array(m_opt["eta_p_ap_per_lam"]) * 100.0, color=rf.HEX_TEAL,
            lw=2.2, label="Opt Dual-DM Ap Thru [%]")
    ax.plot(lams, np.array(m_opt["eta_p_core_per_lam"]) * 100.0, color=rf.HEX_BLUE,
            ls="-.", lw=2.0, label="Opt Dual-DM Core (≤0.7) [%]")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(20.0, 92.0)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength λ [μm]", fontsize=9.3)
    ax.set_ylabel("Planet Throughput [%]", fontsize=9.3)
    ax.set_title("(c) Aperture & Core Strehl Preservation", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig02_c_throughput.png")


def render_fig03_panels(s3: dict[str, Any]) -> None:
    """Render Stage-3 16-separation contrast, throughput, and DM stroke separately."""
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

    # (a) Contrast
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    ax.semilogy(rhos, c_flat, "s--", color=rf.HEX_SLATE_MID, lw=1.9, ms=4.5, label="Flat DMs")
    ax.semilogy(rhos, c_dm, "o-", color=rf.HEX_TEAL, lw=2.2, ms=5.0,
                label="Dual-DM (Band-Avg Opt)")
    for ir in (0, 2, 5, 10, 15):
        ax.annotate(
            f"{spds[ir]:.2f}× t₁₀\n({c_flat[ir]/c_dm[ir]:.0f}× C)",
            (rhos[ir], c_dm[ir]), textcoords="offset points", xytext=(0, -19),
            ha="center", fontsize=6.9, color=rf.HEX_NAVY, fontweight="bold",
        )
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("100-λ Mean DH Contrast (3 λ_sub/D)", fontsize=9.1)
    ax.set_title("(a) Broadband Dark-Hole Contrast Gain", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig03_a_contrast.png")

    # (b) Throughput
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    ax.plot(rhos, t_flat, "s--", color=rf.HEX_SLATE_MID, lw=1.8, ms=4.2,
            label="Flat DM (3 λ/D Ap)")
    ax.plot(rhos, t_dm, "o-", color=rf.HEX_TEAL, lw=2.2, ms=4.8,
            label="Dual-DM (3 λ/D Ap)")
    ax.plot(rhos, tc_flat, "^:", color=rf.HEX_AMBER, lw=1.6, ms=4.0,
            label="Flat DM Core (≤0.7)")
    ax.plot(rhos, tc_dm, "D-", color=rf.HEX_BLUE, lw=2.0, ms=4.2,
            label="Dual-DM Core (≤0.7)")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(20.0, 92.0)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("100-λ Mean Planet Throughput [%]", fontsize=9.3)
    ax.set_title("(b) Throughput & Core Strehl Preservation", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig03_b_throughput.png")

    # (c) RMS & PV
    fig, ax = plt.subplots(figsize=(5.3, 4.5), dpi=200)
    ax.plot(rhos, rms1, "o-", color=rf.HEX_BLUE, lw=2.2, ms=4.8, label="DM1 RMS [nm]")
    ax.plot(rhos, rms2, "s--", color=rf.HEX_TEAL, lw=2.0, ms=4.5, label="DM2 RMS [nm]")
    ax_pv = ax.twinx()
    ax_pv.plot(rhos, pv1, "^:", color=rf.HEX_CRIMSON, lw=1.6, ms=4.0, label="DM1 PV [nm]")
    ax_pv.plot(rhos, pv2, "v:", color=rf.HEX_AMBER, lw=1.6, ms=4.0, label="DM2 PV [nm]")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.0, max(float(np.max(rms1)), float(np.max(rms2))) * 1.28 + 10.0)
    ax_pv.set_ylim(0.0, max(float(np.max(pv1)), float(np.max(pv2))) * 1.28 + 50.0)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.3)
    ax.set_ylabel("DM Surface RMS Actuation [nm]", fontsize=9.2, color=rf.HEX_BLUE)
    ax_pv.set_ylabel("DM Surface PV Stroke [nm]", fontsize=8.9, color=rf.HEX_CRIMSON)
    ax.set_title("(c) DM RMS & PV Actuation vs. Separation", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    lns1, lb1 = ax.get_legend_handles_labels()
    lns2, lb2 = ax_pv.get_legend_handles_labels()
    ax.legend(lns1 + lns2, lb1 + lb2, loc="upper left", ncol=2, fontsize=7.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig03_c_rms.png")


def render_fig04_panels(s3: dict[str, Any]) -> None:
    """Render DM actuation vs throughput & contrast trade-off as 3 separate PNGs."""
    rows = s3["tradeoff_all"]
    target_rhos = (1.0, 1.4, 2.0, 3.0)
    cols = (rf.HEX_CRIMSON, rf.HEX_AMBER, rf.HEX_TEAL, rf.HEX_BLUE)

    data = []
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
        data.append((rho_t, cl, rms, t_rel, thru, core, c_dh))

    # (a) Sweet spot
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    for rho_t, cl, rms, t_rel, _, _, _ in data:
        ax.plot(rms, t_rel, "o-", color=cl, lw=2.0, ms=5.0, label=f"ρ = {rho_t:.1f} λ/D")
        i_min = int(np.argmin(t_rel))
        ax.plot(rms[i_min], t_rel[i_min], "*", color=cl, ms=13, mec="black", mew=0.6)
    ax.axhline(1.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.1, label="Flat-DM baseline (1.0)")
    ax.set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.3)
    ax.set_ylabel("Band-Avg t₁₀ / Flat-DM t₁₀ (lower = faster)", fontsize=9.0)
    ax.set_title("(a) Actuation Sweet Spot vs. Over-Actuation", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig04_a_sweetspot.png")

    # (b) Flux erosion
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    for rho_t, cl, rms, _, thru, core, _ in data:
        ax.plot(rms, thru, "o-", color=cl, lw=2.0, ms=4.5, label=f"Ap ρ={rho_t:.1f}")
        ax.plot(rms, core, "s--", color=cl, lw=1.35, ms=3.5, alpha=0.82)
    ax.set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.3)
    ax.set_ylabel("Planet Throughput: Ap (solid), Core (dash) [%]", fontsize=9.0)
    ax.set_title("(b) Excess DM Stroke Erodes Planet Core Flux", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="lower left", ncol=2, fontsize=7.3, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig04_b_flux.png")

    # (c) Contrast depth
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    for rho_t, cl, rms, _, _, _, c_dh in data:
        ax.semilogy(rms, c_dh, "o-", color=cl, lw=2.0, ms=4.5, label=f"ρ = {rho_t:.1f} λ/D")
    ax.set_xlabel("DM1 Surface RMS Actuation [nm]", fontsize=9.3)
    ax.set_ylabel("20-Band Mean Dark-Hole Contrast", fontsize=9.3)
    ax.set_title("(c) Contrast Depth vs. DM Stroke Budget", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig04_c_contrast.png")


# -----------------------------------------------------------------------------
# Tight Shared-Scale DM Galleries (fig05 & fig06): separate columns + 1 cbar strip
# -----------------------------------------------------------------------------
def render_dm_gallery_tight(
    s1: dict[str, Any],
    s3: dict[str, Any],
    d3: Any,
    rho_indices: tuple[int, int, int, int],
    prefix: str,
    shared_dm_vmax: float,
) -> None:
    """Render tight 4-column DM gallery with zero repeated shared scales."""
    sel = s1["selected_design"]
    radii = np.array(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.array(sel["heights_um"], dtype=np.float64)
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])
    prop = oc.DualDmCpmPropagator(
        radii, heights, r_lyot=oc.R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    lam_c = float(oc.build_subbands()[10]["lam_c"])
    sc = oc.LAM_REF_UM / lam_c
    act_mm = np.linspace(-15.5, 15.5, oc.N_DM_ACT)
    e_star0 = prop.p_ent.astype(np.complex128)
    seps_s3 = s3["separations"]
    rhos_dm = d3["rhos_ref_ld"]

    cx = np.linspace(-0.8, 5.2, 121)
    cy = np.linspace(-2.8, 2.8, 121)

    for col, ir in enumerate(rho_indices):
        rho_r = float(rhos_dm[ir])
        meta = seps_s3[ir]
        a1_nm = d3["a1_all_um"][ir] * 1.0e3
        a2_nm = d3["a2_all_um"][ir] * 1.0e3

        # Tight 3-row vertical strip for one separation (no repeated colorbars!)
        fig_w = 3.15 if col == 0 else 2.75
        fig, axes = plt.subplots(
            3, 1, figsize=(fig_w, 7.9), dpi=200,
            gridspec_kw={"hspace": 0.36},
        )

        # Row 0: DM1
        ax = axes[0]
        rf.plot_map_ij(
            ax, a1_nm, act_mm, act_mm, cmap="RdBu_r",
            vmin=-shared_dm_vmax, vmax=shared_dm_vmax,
        )
        rf._add_circle(ax, 0.0, 0.0, 16.0, rf.HEX_NAVY, ls="--")
        ax.set_title(
            f"ρ={rho_r:.1f} λ/D ({meta['regime']})\nDM1 RMS={meta['dm1_rms_nm']:.1f} nm",
            fontsize=8.6, fontweight="bold", color=rf.HEX_NAVY, pad=4,
        )
        ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("DM1 y [mm]", fontsize=8.4)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=7.2)

        # Row 1: DM2
        ax = axes[1]
        rf.plot_map_ij(
            ax, a2_nm, act_mm, act_mm, cmap="RdBu_r",
            vmin=-shared_dm_vmax, vmax=shared_dm_vmax,
        )
        rf._add_circle(ax, 0.0, 0.0, 16.0, rf.HEX_NAVY, ls="--")
        ax.set_title(
            f"DM2 RMS={meta['dm2_rms_nm']:.1f} nm (PV={meta['dm2_pv_nm']:.0f} nm)",
            fontsize=8.1, color=rf.HEX_SLATE_DARK, pad=3,
        )
        ax.set_xlabel("DM x [mm]", fontsize=7.8, labelpad=2)
        if col == 0:
            ax.set_ylabel("DM2 y [mm]", fontsize=8.4)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=7.2)

        # Row 2: 1.362 um DH PSF
        ax = axes[2]
        el, _ = prop.propagate_to_lyot(
            e_star0, lam_c, d3["a1_all_um"][ir], d3["a2_all_um"][ir], z1_m, z2_m
        )
        ef = prop.propagate_to_focal_grid(el, cx * sc, cy * sc)
        c_2d = (np.abs(ef) ** 2) / prop.i_peak_lyot
        rf.plot_map_ij(
            ax, np.maximum(c_2d, 1e-9), cx, cy, cmap="inferno",
            norm=LogNorm(vmin=1e-7, vmax=1e-2),
        )
        rf._add_circle(ax, rho_r, 0.0, 1.5 / sc, rf.HEX_TEAL, ls="--")
        ax.plot(0.0, 0.0, "+", color="white", ms=6, mew=1.2)
        ax.set_xlim(-0.8, 5.2)
        ax.set_ylim(-2.8, 2.8)
        ax.set_title(
            f"1.36 μm DH ({meta['t_avg_speedup_vs_flat']:.2f}×, "
            f"T={100*meta['rel_thru_vs_flat']:.0f}%)",
            fontsize=8.1, color=rf.HEX_NAVY, pad=3,
        )
        ax.set_xlabel("x [λ₁.₆₅ / D]", fontsize=8.0, labelpad=2)
        if col == 0:
            ax.set_ylabel("y [λ₁.₆₅ / D]", fontsize=8.4)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=7.2)

        _save(fig, PANELS_DIR / f"{prefix}_col{col}.png", dpi=200)

    # Single shared colorbar strip (top: DM surface [nm]; bottom: DH contrast)
    fig = plt.figure(figsize=(1.05, 7.6), dpi=200)
    cax1 = fig.add_axes([0.12, 0.43, 0.24, 0.48])
    sm1 = plt.cm.ScalarMappable(
        norm=Normalize(vmin=-shared_dm_vmax, vmax=shared_dm_vmax), cmap="RdBu_r"
    )
    cb1 = fig.colorbar(sm1, cax=cax1, extend="both")
    cb1.set_label("DM1 & DM2 Surface [nm]", fontsize=8.4, color=rf.HEX_NAVY)
    cb1.ax.tick_params(labelsize=7.4)

    cax2 = fig.add_axes([0.12, 0.06, 0.24, 0.28])
    sm2 = plt.cm.ScalarMappable(norm=LogNorm(vmin=1e-7, vmax=1e-2), cmap="inferno")
    cb2 = fig.colorbar(sm2, cax=cax2)
    cb2.set_label("Raw Contrast", fontsize=8.4, color=rf.HEX_NAVY)
    cb2.ax.tick_params(labelsize=7.4)
    _save(fig, PANELS_DIR / f"{prefix}_cbars.png", dpi=200)


# -----------------------------------------------------------------------------
# Stage 4 (fig07): Dedicated ~SQUARE 2D heatmap + 3 separate 1D curve PNGs
# -----------------------------------------------------------------------------
def render_fig07_panels(surv: dict[str, Any]) -> None:
    """Render Stage-4 square 2D throughput map + 3 separate curve panels."""
    grid = surv["stage4"]["grid"]
    rhos = np.array([g["rho_ref_ld"] for g in grid])
    lams = np.array([sb["lam_c_um"] for sb in grid[0]["subbands"]])
    eta_mat = np.array([[sb["eta_p_opt"] for sb in g["subbands"]] for g in grid]) * 100.0
    pm_med = np.array([np.median([sb["poly_mono_ratio"] for sb in g["subbands"]]) for g in grid])
    pm_q25 = np.array([
        np.quantile([sb["poly_mono_ratio"] for sb in g["subbands"]], 0.25) for g in grid
    ])
    pm_q75 = np.array([
        np.quantile([sb["poly_mono_ratio"] for sb in g["subbands"]], 0.75) for g in grid
    ])
    fl_dm = np.array([g["flat_dm_speedup_s3"] for g in grid])
    k19_med = np.array([np.median([sb["k19_ratio"] for sb in g["subbands"]]) for g in grid])
    k19_q25 = np.array([
        np.quantile([sb["k19_ratio"] for sb in g["subbands"]], 0.25) for g in grid
    ])
    k19_q75 = np.array([
        np.quantile([sb["k19_ratio"] for sb in g["subbands"]], 0.75) for g in grid
    ])
    k37_med = np.array([np.median([sb["k37_ratio"] for sb in g["subbands"]]) for g in grid])

    # Dedicated ~SQUARE 2D Throughput Color Map (aspect="auto" in square figure!)
    fig, ax = plt.subplots(figsize=(6.3, 5.8), dpi=220)
    dx = 0.5 * (rhos[1] - rhos[0])
    dy_edges = np.empty(len(lams) + 1)
    dy_edges[1:-1] = 0.5 * (lams[:-1] + lams[1:])
    dy_edges[0] = lams[0] - 0.5 * (lams[1] - lams[0])
    dy_edges[-1] = lams[-1] + 0.5 * (lams[-1] - lams[-2])
    rx_edges = np.concatenate([[rhos[0] - dx], rhos + dx])
    im = ax.pcolormesh(
        rx_edges, dy_edges, eta_mat.T, cmap="viridis", vmin=15.0, vmax=82.0, shading="flat"
    )
    cs = ax.contour(
        rhos, lams, eta_mat.T, levels=[30, 40, 50, 60, 70, 75],
        colors="white", linewidths=0.95, alpha=0.88,
    )
    ax.clabel(cs, fmt="%d%%", fontsize=8.0, inline=True, inline_spacing=3)
    ax.set_box_aspect(1.0)
    ax.set_xlim(rx_edges[0], rx_edges[-1])
    ax.set_ylim(dy_edges[0], dy_edges[-1])
    ax.set_xlabel("Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=10.0)
    ax.set_ylabel("Sub-Band Center Wavelength λ [μm]", fontsize=10.0)
    ax.set_title(
        "SNR-Optimal Photonic Chip Planet Throughput η_p(ρ, λ) [%]",
        fontsize=10.6, fontweight="bold", color=rf.HEX_NAVY, pad=10,
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Photonic Chip Throughput η_p [%]", fontsize=9.4)
    cb.ax.tick_params(labelsize=8.4)
    ax.tick_params(labelsize=8.8)
    _save(fig, PANELS_DIR / "fig07_a_throughput_map_sq.png", dpi=220)

    # (b) SNR-opt vs Fixed-1e9
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    for ir, cl in ((0, rf.HEX_CRIMSON), (2, rf.HEX_AMBER), (5, rf.HEX_TEAL), (10, rf.HEX_BLUE)):
        sbs = grid[ir]["subbands"]
        ax.plot(lams, [sb["eta_p_opt"] * 100.0 for sb in sbs], "o-", color=cl, lw=1.9, ms=3.5,
                label=f"SNR-opt {rhos[ir]:.1f} λ/D")
        ax.plot(lams, [sb["eta_p_fix9"] * 100.0 for sb in sbs], "--", color=cl, lw=1.35)
    ax.plot([], [], "k--", lw=1.3, label="Fixed C=10⁹ (dashed)")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(0.0, 96.0)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [μm]", fontsize=9.2)
    ax.set_ylabel("Chip Planet Throughput [%]", fontsize=9.2)
    ax.set_title("(a) SNR-Opt vs. Fixed-10⁹ Contrast (d=1e-4)", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig07_b_snr_vs_fixed.png")

    # (c) Coherence & Dual-DM speedup
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    ax.errorbar(
        rhos, pm_med, yerr=[pm_med - pm_q25, pm_q75 - pm_med], fmt="o--",
        color=rf.HEX_CRIMSON, lw=1.9, ms=4.5, capsize=3,
        label=f"Poly/Mono penalty (med {np.median(pm_med):.3f}×)",
    )
    ax.plot(
        rhos, fl_dm, "s-", color=rf.HEX_TEAL, lw=2.1, ms=5.0,
        label=f"Flat/Dual-DM t_avg boost (med {np.median(fl_dm):.2f}×)",
    )
    ax.axhline(1.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.1)
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.2)
    ax.set_ylabel("Exposure Time Ratio", fontsize=9.2)
    ax.set_title("(b) Sub-Band Coherence & Dual-DM Speedup", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig07_c_coherence_speedup.png")

    # (d) Lantern mode sensitivity
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    ax.errorbar(
        rhos, k19_med, yerr=[k19_med - k19_q25, k19_q75 - k19_med], fmt="^-",
        color=rf.HEX_AMBER, lw=2.0, ms=5.0, capsize=3,
        label=f"19-mode PL / Full (med {np.median(k19_med):.3f}×)",
    )
    ax.plot(
        rhos, k37_med, "D-", color=rf.HEX_BLUE, lw=2.0, ms=4.5,
        label=f"37-mode PL / Full (med {np.median(k37_med):.4f}×)",
    )
    ax.axhline(1.0, color=rf.HEX_NAVY, ls="--", lw=1.1, label="Full Slepian basis (K=88)")
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.2)
    ax.set_ylabel("Exposure Penalty t₁₀(K_PL) / t₁₀(88)", fontsize=9.2)
    ax.set_title("(c) Finite-Mode Photonic Lantern Sensitivity", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig07_d_lantern_modes.png")


# -----------------------------------------------------------------------------
# Survey 1D Plots (fig08, fig09, fig10, fig11, fig12, fig18): separate PNGs
# -----------------------------------------------------------------------------
def render_fig08_panels(surv: dict[str, Any]) -> None:
    """Render 3-way optics vs wavelength as 3 separate star PNGs."""
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]])
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    pick = (
        (166646191, "Lalande 21185 (0.98 λ/D)", "fig08_a_lalande.png"),
        (101641846, "61 Ursae Majoris (1.44 λ/D)", "fig08_b_61uma.png"),
        (38511251, "Rana (3.33 λ/D)", "fig08_c_rana.png"),
    )
    for col, (tic, ttl, fname) in enumerate(pick):
        t = by_tic[tic]
        fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
        sc_c = t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]
        sc_q = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]
        sc_v = t["vvc_ifs"]["1e-4"]["best"]["subbands"]
        ax.plot(lams, [x["eta_p"] * 100.0 for x in sc_c], "o-", color=rf.HEX_TEAL,
                lw=2.0, ms=3.5, label="CIRC/MEFS η_p")
        ax.plot(lams, [x["eta_p"] * 100.0 for x in sc_q], "s--", color=rf.HEX_BLUE,
                lw=1.8, ms=3.3, label="4QPM/MEFS η_p")
        ax.plot(lams, [x["eta_p_fov"] * 100.0 for x in sc_v], "^:", color=rf.HEX_CRIMSON,
                lw=1.9, ms=3.5, label=f"Best VVC{t['vvc_ifs']['1e-4']['best_charge']} η_p")
        ax.set_xlim(1.0, 1.8)
        ax.set_ylim(0.0, 102.0)
        ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("Sub-Band Wavelength [μm]", fontsize=9.2)
        ax.set_ylabel("Planet Coupling Throughput [%]", fontsize=9.2)
        ax.set_title(ttl, fontsize=10.2, fontweight="bold", color=rf.HEX_NAVY)

        ax2 = ax.twinx()
        ax2.plot(lams, [x["n_eff_pixels"] for x in sc_v], color=rf.HEX_PURPLE, ls="-.",
                 lw=1.6, label="VVC n_eff_pix")
        ax2.axhline(1.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.0, label="MEFS (1 pix)")
        ax2.set_ylim(0.0, max(70.0, max(x["n_eff_pixels"] for x in sc_v) * 1.15))
        ax2.set_ylabel("Effective Detector Pixels", fontsize=8.6, color=rf.HEX_PURPLE)
        ax2.tick_params(axis="y", colors=rf.HEX_PURPLE, labelsize=8.0)
        if col == 0:
            l1, b1 = ax.get_legend_handles_labels()
            l2, b2 = ax2.get_legend_handles_labels()
            ax.legend(l1 + l2, b1 + b2, loc="lower left", fontsize=7.0, framealpha=0.95)
        _save(fig, PANELS_DIR / fname)


def render_fig09_panels(surv: dict[str, Any]) -> None:
    """Render 6-star R=500 spectra as 6 separate crisp PNGs."""
    lams = np.array([sb["lam_c"] for sb in surv["subbands"]])
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    six = (
        (166646191, "fig09_0_lalande.png"),
        (213041474, "fig09_1_hd32147.png"),
        (101641846, "fig09_2_61uma.png"),
        (259237827, "fig09_3_alsafi.png"),
        (38511251, "fig09_4_rana.png"),
        (471011144, "fig09_5_toliman.png"),
    )
    for idx, (tic, fname) in enumerate(six):
        t = by_tic[tic]
        fig, ax = plt.subplots(figsize=(4.8, 3.3), dpi=190)
        for dk, ls, alpha in (("1e-4", "-", 0.95), ("1e-3", ":", 0.85)):
            tc = [x["t_snr10_hr"] for x in t["cpm_mefs"][dk]["snr_optimal"]["subbands"]]
            tq = [x["t_snr10_hr"] for x in t["fqpm_mefs"][dk]["snr_optimal"]["subbands"]]
            tv = [x["t_snr10_hr"] for x in t["vvc_ifs"][dk]["best"]["subbands"]]
            sfx = " (1e-4)" if dk == "1e-4" else " (1e-3)"
            ax.semilogy(lams, tc, color=rf.HEX_TEAL, ls=ls, lw=2.0, alpha=alpha,
                        label="CIRC" + sfx if idx == 0 else None)
            ax.semilogy(lams, tq, color=rf.HEX_BLUE, ls=ls, lw=1.8, alpha=alpha,
                        label="4QPM" + sfx if idx == 0 else None)
            ax.semilogy(lams, tv, color=rf.HEX_CRIMSON, ls=ls, lw=1.9, alpha=alpha,
                        label="VVC" + sfx if idx == 0 else None)
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        ax.set_title(
            f"{t['hostname']} ({t['target_group']}, {t['rho_p_ld']:.2f} λ/D)\n"
            f"Avg(1e-4): {rf.fmt_hr(c4)} / {rf.fmt_hr(q4)} / {rf.fmt_hr(v4)}",
            fontsize=8.8, fontweight="bold", color=rf.HEX_NAVY,
        )
        ax.set_xlim(1.0, 1.8)
        ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("Wavelength [μm]", fontsize=8.4)
        ax.set_ylabel("Sub-Band t₁₀ [hr]", fontsize=8.4)
        ax.tick_params(labelsize=7.8)
        if idx == 0:
            ax.legend(loc="best", ncol=2, fontsize=6.4, framealpha=0.94)
        _save(fig, PANELS_DIR / fname, dpi=190)


def render_fig10_panels(surv: dict[str, Any]) -> None:
    """Render 98-star scatter plots at d=1e-4 and d=1e-3 as 2 separate PNGs."""
    targets = surv["targets"]
    for col, (dk, ttl, fname) in enumerate((
        ("1e-4", "(a) d = 1e-4 e⁻/pix/s", "fig10_a_d1e4.png"),
        ("1e-3", "(b) d = 1e-3 e⁻/pix/s", "fig10_b_d1e3.png"),
    )):
        fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=200)
        for arch_nm, mk, cl, fn in (
            ("Best VVC+IFS Band-Avg", "^", rf.HEX_CRIMSON,
             lambda t, d: t["vvc_ifs"][d]["best"]["t_band_mean_hr"]),
            ("4QPM/MEFS Band-Avg", "s", rf.HEX_BLUE,
             lambda t, d: t["fqpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
            ("CIRC/MEFS Band-Avg", "o", rf.HEX_TEAL,
             lambda t, d: t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"]),
        ):
            for grp, fill in (("A", True), ("B", False)):
                sub = [t for t in targets if t["target_group"] == grp]
                rx = [t["rho_p_ld"] for t in sub]
                ty = [fn(t, dk) for t in sub]
                ax.loglog(
                    rx, ty, mk, color=cl, ms=5.2 if fill else 5.4,
                    mfc=cl if fill else "white", mew=1.1, alpha=0.88,
                    label=f"{arch_nm} [Tier A]" if fill else None,
                )
            vals = np.array([fn(t, dk) for t in targets])
            med = float(np.median(vals))
            ax.axhline(med, color=cl, ls="--", lw=1.2, alpha=0.82)
            is_q = arch_nm.startswith("4QPM")
            y_lbl = med * (0.75 if is_q else 1.24)
            va_lbl = "top" if is_q else "bottom"
            tag = "4QPM" if is_q else ("CIRC" if arch_nm.startswith("CIRC") else "VVC")
            ax.text(
                14.5, y_lbl, f"{tag} med {rf.fmt_hr(med)}", ha="right", va=va_lbl,
                fontsize=7.6, fontweight="bold", color=cl,
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.86},
            )
        ax.set_xlim(0.85, 20.5)
        ax.set_ylim(0.25, 4.0e6)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlabel("EEI Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.4)
        ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=9.4)
        ax.set_title(f"{ttl} — Filled=Tier A, Open=Tier B", fontsize=10.3,
                     fontweight="bold", color=rf.HEX_NAVY)
        if col == 0:
            ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)
        _save(fig, PANELS_DIR / fname)


def render_fig11_panels(surv: dict[str, Any]) -> None:
    """Render yield curve, dark-current resilience, and noise budget separately."""
    targets = surv["targets"]
    agg_ab = surv["aggregate"]["AB"]

    # (a) Yield curves
    fig, ax = plt.subplots(figsize=(5.1, 4.6), dpi=200)
    t_grid = np.geomspace(0.4, 30000.0, 360)
    curves = (
        ("CIRC/MEFS (d=1e-4)", rf.HEX_TEAL, "-",
         lambda t: t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("4QPM/MEFS (d=1e-4)", rf.HEX_BLUE, "-",
         lambda t: t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS (d=1e-4)", rf.HEX_CRIMSON, "-",
         lambda t: t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]),
        ("CIRC/MEFS (d=1e-3)", rf.HEX_TEAL, ":",
         lambda t: t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("4QPM/MEFS (d=1e-3)", rf.HEX_BLUE, ":",
         lambda t: t["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]),
        ("Best VVC+IFS (d=1e-3)", rf.HEX_CRIMSON, ":",
         lambda t: t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]),
    )
    for lbl, cl, ls, fn in curves:
        arr = np.array([fn(t) for t in targets])
        yc = np.array([np.sum(arr <= cap) for cap in t_grid], dtype=np.float64)
        ax.semilogx(t_grid, yc, color=cl, ls=ls, lw=2.1, label=lbl)
    ax.axvline(100.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.axvline(1000.0, color=rf.HEX_SLATE_MUTED, ls="--", lw=0.9)
    ax.set_xlim(0.5, 30000.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Band-Avg Exposure Cap t_SNR=10 [hr] (R=500)", fontsize=9.1)
    ax.set_ylabel("Completed Tiers A+B Targets (of 98)", fontsize=9.1)
    ax.set_title("(a) Tiers A+B Yield Curves (R=500 Avg)", fontsize=10.1,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig11_a_yield.png")

    # (b) Resilience
    fig, ax = plt.subplots(figsize=(5.1, 4.6), dpi=200)
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    for key, fmt, cl, lbl in (
        ("cpm_vs_best_vvc", "o-", rf.HEX_TEAL, "CIRC Band-Avg vs Best VVC"),
        ("fqpm_vs_best_vvc", "s-", rf.HEX_BLUE, "4QPM Band-Avg vs Best VVC"),
        ("fqpm_vs_cpm", "D--", rf.HEX_AMBER, "CIRC / 4QPM Avg Ratio"),
    ):
        vals = [agg_ab[dk]["speedups"][key]["median"] for dk in dkeys]
        ax.semilogy(xp, vals, fmt, color=cl, lw=2.1, ms=5.0, label=lbl)
        ymul = 1.12 if key == "fqpm_vs_best_vvc" else (0.85 if key == "cpm_vs_best_vvc" else 1.0)
        va_s = ("bottom" if key == "fqpm_vs_best_vvc"
                else ("top" if key == "cpm_vs_best_vvc" else "center"))
        ax.text(xp[-1] + 0.08, vals[-1] * ymul, f"{vals[-1]:.2f}×", fontsize=8.0,
                fontweight="bold", color=cl, va=va_s)
    ax.axhline(1.0, color=rf.HEX_SLATE_MID, ls=":", lw=1.0)
    ax.set_xlim(-0.25, 3.68)
    ax.set_ylim(0.7, 100.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=9.0)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=9.1)
    ax.set_ylabel("98-Star Median Ratio", fontsize=9.1)
    ax.set_title("(b) Dark-Current Resilience (R=500 Avg)", fontsize=10.1,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig11_b_resilience.png")

    # (c) Variance budget
    fig, ax = plt.subplots(figsize=(5.1, 4.6), dpi=200)
    cats = ("CIRC/MEFS\n(1 pix)", "4QPM/MEFS\n(1 pix)", "Best VVC+IFS\n(~50–90 pix)")
    comps = (
        ("Planet shot", rf.HEX_BLUE, "frac_planet"),
        ("Star leak", rf.HEX_CRIMSON, "frac_star"),
        ("Local zodi", rf.HEX_TEAL, "frac_zodi"),
        ("Exozodi (3z)", rf.HEX_AMBER, "frac_ez"),
        ("Detector dark", rf.HEX_PURPLE, "frac_dark"),
    )
    bot = np.zeros(3, dtype=np.float64)
    bx = np.arange(3)
    for lbl, cl, fk in comps:
        v_cpm = float(np.mean([
            t["cpm_mefs"]["1e-3"]["snr_optimal"][f"mean_{fk}"] for t in targets
        ])) * 100.0
        v_4q = float(np.mean([
            t["fqpm_mefs"]["1e-3"]["snr_optimal"][f"mean_{fk}"] for t in targets
        ])) * 100.0
        v_vv = float(np.mean([
            t["vvc_ifs"]["1e-3"]["best"][f"mean_{fk}"] for t in targets
        ])) * 100.0
        arr = np.array([v_cpm, v_4q, v_vv])
        ax.bar(bx, arr, bottom=bot, width=0.52, color=cl, label=lbl,
               edgecolor="white", linewidth=0.5)
        bot += arr
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Mean Tiers A+B Variance Share [%]", fontsize=9.1)
    ax.set_title("(c) 3-Way Noise Budget (R=500, d=1e-3)", fontsize=10.1,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, framealpha=0.95, columnspacing=0.6)
    _save(fig, PANELS_DIR / "fig11_c_budget.png")


def render_fig12_panels(surv: dict[str, Any]) -> None:
    """Render Tier A/B breakdown, speedup CDF, and CIRC/4QPM ratio separately."""
    agg_a = surv["aggregate"]["A"]
    agg_b = surv["aggregate"]["B"]
    targets = surv["targets"]
    dkeys = ("0", "1e-5", "1e-4", "1e-3")

    # (a) Tier A vs Tier B
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
    xp = np.arange(4)
    for grp_agg, ls, lbl_g in ((agg_a, "-", "Tier A (47)"), (agg_b, "--", "Tier B (51)")):
        for arch_k, cl, mk, nm in (
            ("cpm_band_avg", rf.HEX_TEAL, "o", "CIRC"),
            ("fqpm_band_avg", rf.HEX_BLUE, "s", "4QPM"),
            ("best_vvc_band_avg", rf.HEX_CRIMSON, "^", "Best VVC"),
        ):
            vals = [grp_agg[dk][arch_k]["median"] for dk in dkeys]
            ax.semilogy(xp, vals, color=cl, ls=ls, marker=mk, lw=1.9, ms=4.5,
                        label=f"{nm} {lbl_g}")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.8)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Dark Current d [e⁻/pix/s]", fontsize=9.1)
    ax.set_ylabel("Median Band-Avg t₁₀ [hr] (R=500)", fontsize=9.1)
    ax.set_title("(a) Tier A vs. Tier B Median Exposure Time", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper left", ncol=2, fontsize=6.8, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig12_a_tiers.png")

    # (b) Speedup CDF
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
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
        ax.semilogx(sp_cv, ys, color=rf.HEX_TEAL, ls=ls, lw=2.0, label=f"VVC / CIRC ({lbl})")
        ax.semilogx(sp_qv, ys, color=rf.HEX_BLUE, ls=ls, lw=1.8, label=f"VVC / 4QPM ({lbl})")
    ax.axvline(1.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.set_xlim(0.7, 150.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Per-Target Exposure Speedup Factor", fontsize=9.1)
    ax.set_ylabel("Cumulative Percentage of 98 Stars [%]", fontsize=9.1)
    ax.set_title("(b) Speedup Distribution Over Best VVC+IFS", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig12_b_cdf.png")

    # (c) CIRC / 4QPM ratio
    fig, ax = plt.subplots(figsize=(5.1, 4.5), dpi=200)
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
    ax.loglog(rhos, rat_1e4, "o", color=rf.HEX_TEAL, ms=5.0, alpha=0.85, label="d=1e-4")
    ax.loglog(rhos, rat_1e3, "s", color=rf.HEX_BLUE, ms=4.2, alpha=0.75, label="d=1e-3")
    ax.axhline(1.0, color=rf.HEX_CRIMSON, ls="--", lw=1.2, label="Equal time (1.0)")
    ax.set_xlim(0.85, 20.5)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ₁.₆₅ / D]", fontsize=9.1)
    ax.set_ylabel("CIRC Band-Avg t₁₀ / Ideal 4QPM t₁₀", fontsize=8.9)
    ax.set_title("(c) Physical SiO₂ CIRC vs. Ideal 4QPM", fontsize=10.0,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig12_c_ratio.png")


def render_fig18_panels(vdata: dict[str, Any], all98: Any) -> None:
    """Render Monte Carlo histogram and verification scorecard as 2 separate PNGs."""
    pf = "tic_101641846_vvc"
    p_u = all98[f"{pf}_P"].astype(np.float64)
    s_u = all98[f"{pf}_S"].astype(np.float64)
    z_u = all98[f"{pf}_Z"].astype(np.float64)
    ez_u = all98[f"{pf}_EZ"].astype(np.float64)
    fs, fp_r, iz, ie = all98[f"{pf}_rates"].astype(np.float64)

    # (a) MC histogram
    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=200)
    rng = np.random.default_rng(999)
    for dk, dval, cl in (
        ("0", 0.0, rf.HEX_BLUE), ("1e-4", 1.0e-4, rf.HEX_TEAL), ("1e-3", 1.0e-3, rf.HEX_CRIMSON)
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
                label=f"d={dk}: μ={np.mean(snrs):.2f}, σ={np.std(snrs):.2f}")
    xg = np.linspace(6.0, 14.0, 200)
    ax.plot(xg, np.exp(-0.5 * (xg - 10.0) ** 2) / math.sqrt(2.0 * math.pi),
            "k--", lw=1.5, label="Theory N(10, 1)")
    ax.set_xlabel("Realized Matched-Filter SNR (T = t_SNR=10)", fontsize=9.3)
    ax.set_ylabel("Probability Density", fontsize=9.3)
    ax.set_title("(a) Poisson + Dark-Shot IFS Monte Carlo (61 UMa)", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.grid(True, ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig18_a_mc.png")

    # (b) Scorecard
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=200)
    suites = vdata["suites"]
    checks = (
        ("Stage-1 BandAvg FD", suites["new_gradients_fd"]["stage1_bandavg_fd_rel_err"], 1e-7),
        ("DM BandAvg FD", suites["new_gradients_fd"]["dm_bandavg_fd_rel_err"], 1e-8),
        ("Slepian Reciprocity", suites["dm_reciprocity_parseval"]["slepian_reciprocity_rel_err"],
         1e-12),
        ("Parseval Zodi", suites["dm_reciprocity_parseval"]["parseval_zodi_rel_err"], 1e-3),
        ("4QPM 1.65 μm Bench.", suites["baseline_1p65_regression"]["max_4qpm_rel_diff"], 1e-4),
        ("VVC6 1.65 μm Bench.", suites["baseline_1p65_regression"]["max_vvc6_rel_diff"], 1e-4),
        ("1-pt vs 5-pt GL", suites["achromatic_subband_quadrature"]["max_vvc6_1pt_vs_5pt_rel_diff"],
         1e-2),
        ("BandAvg Identity", max(suites["survey_3way_invariants"]["max_bandavg_identity_err"],
                                 1e-15), 1e-12),
    )
    yp = np.arange(len(checks))
    ax.barh(yp, [max(v[1], 1e-16) for v in checks], color=rf.HEX_TEAL, alpha=0.86,
            height=0.55, label="Measured Error")
    ax.scatter([v[2] for v in checks], yp, color=rf.HEX_CRIMSON, marker="|", s=220, lw=2.6,
               zorder=5, label="Tolerance")
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 1e-1)
    ax.set_yticks(yp)
    ax.set_yticklabels([c[0] for c in checks], fontsize=8.6)
    ax.invert_yaxis()
    ax.grid(True, which="both", axis="x", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Relative Error vs. Acceptance Tolerance", fontsize=9.3)
    ax.set_title("(b) Physics, Gradient & Benchmark Accuracy", fontsize=10.2,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.95)
    _save(fig, PANELS_DIR / "fig18_b_accuracy.png")


# -----------------------------------------------------------------------------
# Tight Shared-Scale 2D Galleries (fig13, fig14, fig15, fig16, fig17)
# -----------------------------------------------------------------------------
def render_fig13_tight(surv: dict[str, Any], sh_npz: Any) -> None:
    """Render CIRC 2D gallery as 4 tight column PNGs with 1 shared cbar per scale."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    tics = (166646191, 101641846, 38511251)
    b_idx = 10
    lam_c = float(sh_npz[f"tic_{tics[0]}_b{b_idx}_lam_c"])
    sc = oc.LAM_REF_UM / lam_c
    r_ap_ref = 1.5 / sc

    col_specs = (
        ("fig13_col0_flat.png", "Flat-DM Star PSF", "inferno", LogNorm(1e-7, 1e-2), False, None),
        ("fig13_col1_dm.png", "Dual-DM + 10⁻⁵ Planet", "inferno", LogNorm(1e-7, 1e-2), True,
         "Raw Contrast [Lyot]"),
        ("fig13_col2_chip.png", "Chip Mode |w_2D| (norm)", "magma", Normalize(0.0, 1.0), True,
         "Norm. |w_2D|"),
        ("fig13_col3_tsky.png", "Sky Coupling T_w(x,y)", "viridis", LogNorm(1e-5, 1.0), True,
         "Coupling T_w"),
    )
    for col, (fname, hdr, cmap, norm, has_cb, cb_lbl) in enumerate(col_specs):
        fw = 3.25 if col == 0 else (3.35 if has_cb else 2.85)
        fig, axes = plt.subplots(3, 1, figsize=(fw, 7.6), dpi=195, gridspec_kw={"hspace": 0.14})
        im_ref = None
        for row, tic in enumerate(tics):
            t = by_tic[tic]
            px = f"tic_{tic}_b{b_idx}_cpm"
            cx = sh_npz[f"{px}_cx_ref"]
            cy = sh_npz[f"{px}_cy_ref"]
            rho = float(t["rho_p_ld"])
            ax = axes[row]
            if col == 0:
                arr = np.maximum(sh_npz[f"{px}_im_star_flat"], 1e-8)
                xg, yg = cx, cy
            elif col == 1:
                arr = np.maximum(
                    sh_npz[f"{px}_im_star_dm"] + sh_npz[f"{px}_im_planet_dm"] * 1e-5, 1e-8
                )
                xg, yg = cx, cy
            elif col == 2:
                w2d = np.abs(sh_npz[f"{px}_w_2d"])
                arr = w2d / max(float(np.nanmax(w2d)), 1e-12)
                xg = sh_npz[f"{px}_ca_vis"]
                yg = xg
            else:
                arr = np.maximum(sh_npz[f"{px}_t_sky"], 1e-6)
                xg, yg = cx, cy

            im_ref = rf.plot_map_ij(ax, arr, xg, yg, cmap=cmap, norm=norm)
            if col != 2:
                rf._add_circle(ax, rho, 0.0, r_ap_ref, rf.HEX_TEAL, ls="--")
                ax.plot(0.0, 0.0, "+", color="white", ms=6, mew=1.1)
            else:
                rf._add_circle(ax, 0.0, 0.0, 1.5, rf.HEX_TEAL, ls="--")
            if row == 0:
                ax.set_title(hdr, fontsize=9.2, fontweight="bold", color=rf.HEX_NAVY, pad=5)
            if col == 0:
                ax.set_ylabel(f"{t['hostname']}\ny [λ₁.₆₅/D]", fontsize=8.3, fontweight="bold",
                              color=rf.HEX_NAVY)
            elif col == 2:
                ax.set_ylabel("dy [λ_sub/D]", fontsize=7.6)
            else:
                ax.set_yticklabels([])
            if row == 2:
                ax.set_xlabel("x [λ₁.₆₅/D]" if col != 2 else "dx [λ_sub/D]", fontsize=8.2)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=7.1)

        if has_cb and im_ref is not None:
            fig.subplots_adjust(right=0.80)
            cax = fig.add_axes([0.83, 0.12, 0.05, 0.75])
            cb = fig.colorbar(im_ref, cax=cax)
            cb.set_label(cb_lbl, fontsize=8.2, color=rf.HEX_NAVY)
            cb.ax.tick_params(labelsize=7.1)
        _save(fig, PANELS_DIR / fname, dpi=195)


def render_fig14_tight(surv: dict[str, Any], sh_npz: Any) -> None:
    """Render 3-way 2D comparison as 3 tight column PNGs (zero wasted white gap)."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    tics = (101641846, 259237827, 213041474, 471011144)
    b_idx = 10
    lam_c = float(sh_npz[f"tic_{tics[0]}_b{b_idx}_lam_c"])
    sc = oc.LAM_REF_UM / lam_c
    r_ap_ref = 1.5 / sc

    col_meta = (
        ("fig14_col0_circ.png", "CIRC/MEFS Dual-DM", rf.HEX_TEAL),
        ("fig14_col1_4qpm.png", "Ideal 4QPM/MEFS (45°)", rf.HEX_BLUE),
        ("fig14_col2_vvc.png", "Best VVC+IFS (Noiseless)", rf.HEX_CRIMSON),
    )
    for col, (fname, hdr, hcol) in enumerate(col_meta):
        fw = 3.10 if col != 1 else 3.35
        fig, axes = plt.subplots(4, 1, figsize=(fw, 9.2), dpi=185, gridspec_kw={"hspace": 0.24})
        im_ref = None
        for row, tic in enumerate(tics):
            t = by_tic[tic]
            rho = float(t["rho_p_ld"])
            px = f"tic_{tic}_b{b_idx}"
            ax = axes[row]
            if col == 0:
                cx, cy = sh_npz[f"{px}_cpm_cx_ref"], sh_npz[f"{px}_cpm_cy_ref"]
                im_c = sh_npz[f"{px}_cpm_im_star_dm"] + sh_npz[f"{px}_cpm_im_planet_dm"] * 1e-4
                im_ref = rf.plot_map_ij(
                    ax, np.maximum(im_c, 1e-8), cx, cy, cmap="inferno",
                    norm=LogNorm(1e-7, 1e-2),
                )
                ax.contour(cx, cy, sh_npz[f"{px}_cpm_t_sky"].T, levels=[0.05, 0.25],
                           colors="#38BDF8", linewidths=0.9)
                rf._add_circle(ax, rho, 0.0, r_ap_ref, rf.HEX_TEAL, ls="--")
                c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
                ax.set_title(f"{t['hostname']} ({rho:.2f}): {rf.fmt_hr(c4)}",
                             fontsize=8.1, fontweight="bold", color=hcol, pad=3)
                ax.set_ylabel("y [λ₁.₆₅/D]", fontsize=7.6)
            elif col == 1:
                qx, qy = sh_npz[f"{px}_4qpm_cx_ref"], sh_npz[f"{px}_4qpm_cy_ref"]
                im_q = sh_npz[f"{px}_4qpm_im_star"] + sh_npz[f"{px}_4qpm_im_planet"] * 1e-4
                im_ref = rf.plot_map_ij(
                    ax, np.maximum(im_q, 1e-8), qx, qy, cmap="inferno",
                    norm=LogNorm(1e-7, 1e-2),
                )
                ax.contour(qx, qy, sh_npz[f"{px}_4qpm_t_sky"].T, levels=[0.05, 0.25],
                           colors="#93C5FD", linewidths=0.9)
                xp_r = rho / math.sqrt(2.0)
                rf._add_circle(ax, xp_r, xp_r, r_ap_ref, rf.HEX_BLUE, ls="--")
                q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
                ax.set_title(f"4QPM/MEFS avg={rf.fmt_hr(q4)}", fontsize=8.1,
                             fontweight="bold", color=hcol, pad=3)
            else:
                bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
                vx, vy = rf.ifs_axis_coords(float(sh_npz[f"{px}_vvc{bch}_shift_x"]))
                fs, fp_r, iz, ie = sh_npz[f"{px}_rates"]
                v_map = (
                    fp_r * sh_npz[f"{px}_vvc{bch}_P"] + fs * sh_npz[f"{px}_vvc{bch}_S"]
                    + iz * sh_npz[f"{px}_vvc{bch}_Z"] + ie * sh_npz[f"{px}_vvc{bch}_EZ"]
                )
                rf.plot_map_ij(
                    ax, np.maximum(v_map, 1e-8), vx, vy, cmap="magma",
                    norm=LogNorm(max(float(np.min(v_map)), 1e-6),
                                 max(float(np.max(v_map)), 1e-4)),
                )
                ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#34D399", ms=8.5, mew=1.4)
                v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
                ax.set_title(f"Best VVC{bch}+IFS avg={rf.fmt_hr(v4)}", fontsize=8.1,
                             fontweight="bold", color=hcol, pad=3)
            if row == 3:
                ax.set_xlabel("x [λ₁.₆₅/D]" if col < 2 else "x [λ_c/D]", fontsize=7.8)
            ax.tick_params(labelsize=6.8)
        if col == 1 and im_ref is not None:
            fig.subplots_adjust(right=0.80)
            cax = fig.add_axes([0.83, 0.14, 0.048, 0.72])
            cb = fig.colorbar(im_ref, cax=cax)
            cb.set_label("CIRC & 4QPM Contrast", fontsize=8.0, color=rf.HEX_NAVY)
            cb.ax.tick_params(labelsize=6.8)
        _save(fig, PANELS_DIR / fname, dpi=185)


def render_fig15_tight(sh_npz: Any, surv: dict[str, Any]) -> None:
    """Render 61 UMa noisy IFS as 2 tight row PNGs sharing 1 Bg-Sub cbar per row."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    t61 = by_tic[101641846]
    bch = int(t61["vvc_ifs"]["1e-4"]["best_charge"])

    for row, (b_idx, tag) in enumerate(((10, "1p36um"), (17, "1p67um"))):
        px = f"tic_101641846_b{b_idx}"
        lam_c = float(sh_npz[f"{px}_lam_c"])
        sc = oc.LAM_REF_UM / lam_c
        rates = sh_npz[f"{px}_rates"]
        p_u = sh_npz[f"{px}_vvc{bch}_P"].astype(np.float64)
        s_u = sh_npz[f"{px}_vvc{bch}_S"].astype(np.float64)
        z_u = sh_npz[f"{px}_vvc{bch}_Z"].astype(np.float64)
        ez_u = sh_npz[f"{px}_vvc{bch}_EZ"].astype(np.float64)
        vx, vy = rf.ifs_axis_coords(float(sh_npz[f"{px}_vvc{bch}_shift_x"]))

        t_exp_hr = float(t61["vvc_ifs"]["1e-4"]["best"]["subbands"][b_idx]["t_snr10_hr"])
        t_exp_s = 3600.0 * t_exp_hr
        sim4 = rf.simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1e-4, t_exp_s, 100 + row)
        sim3 = rf.simulate_noisy_ifs_frame(p_u, s_u, z_u, ez_u, rates, 1e-3, t_exp_s, 200 + row)
        vm4 = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

        fig, axes = plt.subplots(
            1, 5, figsize=(15.4, 3.05), dpi=190,
            gridspec_kw={"wspace": 0.24},
        )
        panels = (
            (sim4["p_cnt"], "inferno", None, 0.0, float(np.max(sim4["p_cnt"])),
             f"{lam_c:.2f} μm Noiseless P [e⁻]", True),
            (sim4["bg_cnt"], "inferno", None, 0.0, float(np.max(sim4["bg_cnt"])),
             "Noiseless S+Z+EZ [e⁻]", True),
            (sim4["n_raw"], "viridis", None, 0.0, float(np.max(sim4["n_raw"])),
             f"Raw Noisy (d=1e-4, T={t_exp_hr:.0f}h)", True),
            (sim4["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm4, vm4), None, None,
             f"Bg-Sub d=1e-4 | SNR={sim4['snr_real']:.1f}", False),
            (sim3["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm4, vm4), None, None,
             f"Bg-Sub d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}", True),
        )
        for col, (arr, cm, nm, v0, v1, ttl, show_cb) in enumerate(panels):
            ax = axes[col]
            im = rf.plot_map_ij(ax, arr, vx, vy, cmap=cm, norm=nm, vmin=v0, vmax=v1)
            ax.plot(t61["rho_p_ld"] * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.4)
            ax.set_title(ttl, fontsize=8.2, fontweight="bold", color=rf.HEX_NAVY, pad=4)
            ax.tick_params(labelsize=6.8)
            if col == 0:
                ax.set_ylabel("y [λ_c/D]", fontsize=8.0)
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel("x [λ_c/D]", fontsize=8.0)
            if show_cb:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
                cb.ax.tick_params(labelsize=6.6)
        _save(fig, PANELS_DIR / f"fig15_row{row}_{tag}.png", dpi=190)


def render_fig16_17_tight(
    sh_npz: Any, surv: dict[str, Any], tics: tuple[int, ...], prefix: str
) -> None:
    """Render noisy IFS gallery as separate tight per-star rows with shared Bg-Sub cbar."""
    by_tic = {int(t["tic_id_num"]): t for t in surv["targets"]}
    b_idx = 10
    n_rows = len(tics)
    for row, tic in enumerate(tics):
        t = by_tic[tic]
        px = f"tic_{tic}_b{b_idx}"
        lam_c = float(sh_npz[f"{px}_lam_c"])
        sc = oc.LAM_REF_UM / lam_c
        bch = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        rates = sh_npz[f"{px}_rates"]
        p_u = sh_npz[f"{px}_vvc{bch}_P"].astype(np.float64)
        s_u = sh_npz[f"{px}_vvc{bch}_S"].astype(np.float64)
        z_u = sh_npz[f"{px}_vvc{bch}_Z"].astype(np.float64)
        ez_u = sh_npz[f"{px}_vvc{bch}_EZ"].astype(np.float64)
        vx, vy = rf.ifs_axis_coords(float(sh_npz[f"{px}_vvc{bch}_shift_x"]))

        t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][b_idx]["t_snr10_hr"])
        t_exp_s = 3600.0 * t_exp_hr
        sim4 = rf.simulate_noisy_ifs_frame(
            p_u, s_u, z_u, ez_u, rates, 1e-4, t_exp_s, 300 + tic % 97
        )
        sim3 = rf.simulate_noisy_ifs_frame(
            p_u, s_u, z_u, ez_u, rates, 1e-3, t_exp_s, 400 + tic % 97
        )
        vm4 = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

        fig, axes = plt.subplots(
            1, 4, figsize=(13.6, 2.75), dpi=185, gridspec_kw={"wspace": 0.22}
        )
        panels = (
            (sim4["p_cnt"] + sim4["bg_cnt"], "inferno", None, 0.0,
             float(np.max(sim4["p_cnt"] + sim4["bg_cnt"])),
             f"{t['hostname']} VVC{bch}: P+B (T={rf.fmt_hr(t_exp_hr)})", True),
            (sim4["n_raw"], "viridis", None, 0.0, float(np.max(sim4["n_raw"])),
             f"Raw Noisy (d=1e-4, {sim4['n_eff_pix']:.0f} pix)", True),
            (sim4["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm4, vm4), None, None,
             f"Bg-Sub d=1e-4 | SNR={sim4['snr_real']:.1f}", False),
            (sim3["resid"], "RdBu_r", TwoSlopeNorm(0.0, -vm4, vm4), None, None,
             f"Bg-Sub d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}", True),
        )
        for col, (arr, cm, nm, v0, v1, ttl, show_cb) in enumerate(panels):
            ax = axes[col]
            im = rf.plot_map_ij(ax, arr, vx, vy, cmap=cm, norm=nm, vmin=v0, vmax=v1)
            ax.plot(t["rho_p_ld"] * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
            ax.set_title(ttl, fontsize=8.2, fontweight="bold", color=rf.HEX_NAVY, pad=3)
            ax.tick_params(labelsize=6.8)
            if col == 0:
                ax.set_ylabel("y [λ_c/D]", fontsize=7.8)
            else:
                ax.set_yticklabels([])
            if row == n_rows - 1:
                ax.set_xlabel("x [λ_c/D]", fontsize=7.8)
            if show_cb:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
                cb.ax.tick_params(labelsize=6.5)
        _save(fig, PANELS_DIR / f"{prefix}_row{row}.png", dpi=185)


# -----------------------------------------------------------------------------
# Part-II Per-Star Split Renderer (3 Slide-A JPEGs + 2 Tight Slide-B Row JPEGs)
# -----------------------------------------------------------------------------
def _init_p2_split_worker(lams_c: np.ndarray) -> None:
    """Open shared NPZ handle per worker."""
    _P2_STATE["all98"] = np.load(rf.ALL98_NPZ)
    _P2_STATE["lams"] = lams_c


def _save_jpg(fig: Any, path: Path, dpi: int = 145) -> None:
    """Save compact high-quality JPEG and close."""
    fig.savefig(
        path, dpi=dpi, bbox_inches="tight", pad_inches=0.03,
        facecolor="white", pil_kwargs={"quality": 85},
    )
    plt.close(fig)


def _render_one_star_split(task: tuple[int, dict[str, Any]]) -> str:
    """Render 3 separate Slide-A JPEGs + 2 tight shared-scale Slide-B rows."""
    rank, t = task
    tic = int(t["tic_id_num"])
    all98 = _P2_STATE["all98"]
    lams = _P2_STATE["lams"]

    # ---- Slide A: 3 separate individual JPEGs ----
    # (a1) Exposure spectrum
    fig, ax = plt.subplots(figsize=(5.0, 4.1), dpi=145)
    for nm, cl, arr4, arr3 in (
        ("CIRC/MEFS", rf.HEX_TEAL,
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("4QPM/MEFS", rf.HEX_BLUE,
         [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
         [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]]),
        ("Best VVC+IFS", rf.HEX_CRIMSON,
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-4"]["best"]["subbands"]],
         [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-3"]["best"]["subbands"]]),
    ):
        ax.semilogy(lams, arr4, color=cl, ls="-", lw=2.0, label=f"{nm} d=1e-4")
        ax.semilogy(lams, arr3, color=cl, ls=":", lw=1.7, label=f"{nm} d=1e-3")
        ax.axhline(float(np.mean(arr4)), color=cl, ls="--", lw=0.9, alpha=0.6)
    ax.axvline(1.362, color=rf.HEX_SLATE_MUTED, ls=":", lw=0.9)
    ax.set_xlim(1.0, 1.8)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [μm]", fontsize=8.8)
    ax.set_ylabel("R=500 Sub-Band t_SNR=10 [hr]", fontsize=8.8)
    ax.set_title("(a) Broadband R=500 Exposure Spectrum", fontsize=9.6,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="best", ncol=2, fontsize=6.5, framealpha=0.94)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a1.jpg")

    # (a2) Dark-current scaling
    fig, ax = plt.subplots(figsize=(5.0, 4.1), dpi=145)
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    ax.semilogy(xp, [t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "o-", color=rf.HEX_TEAL, lw=2.1, ms=5.0, label="CIRC/MEFS Avg")
    ax.semilogy(xp, [t["fqpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys],
                "s-", color=rf.HEX_BLUE, lw=1.9, ms=4.5, label="4QPM/MEFS Avg")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC4"]["t_band_mean_hr"] for d in dkeys],
                "^:", color=rf.HEX_AMBER, lw=1.6, ms=4.2, label="VVC4+IFS Avg")
    ax.semilogy(xp, [t["vvc_ifs"][d]["VVC6"]["t_band_mean_hr"] for d in dkeys],
                "D-", color=rf.HEX_CRIMSON, lw=1.9, ms=4.5, label="VVC6+IFS Avg")
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.6)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=8.8)
    ax.set_ylabel("Full-Band Avg t_SNR=10 [hr] (R=500)", fontsize=8.8)
    ax.set_title("(b) Band-Average Dark-Current Sensitivity", fontsize=9.6,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a2.jpg")

    # (a3) Variance budget
    fig, ax = plt.subplots(figsize=(5.0, 4.1), dpi=145)
    bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
    cats = ("CIRC\n(1 pix)", "4QPM\n(1 pix)", f"VVC{bch3}\nIFS")
    bx = np.arange(3)
    bot = np.zeros(3)
    for lbl, cl, fk in (
        ("Planet", rf.HEX_BLUE, "mean_frac_planet"),
        ("Star", rf.HEX_CRIMSON, "mean_frac_star"),
        ("Zodi", rf.HEX_TEAL, "mean_frac_zodi"),
        ("Exozodi", rf.HEX_AMBER, "mean_frac_ez"),
        ("Dark", rf.HEX_PURPLE, "mean_frac_dark"),
    ):
        vals = np.array([
            t["cpm_mefs"]["1e-3"]["snr_optimal"][fk],
            t["fqpm_mefs"]["1e-3"]["snr_optimal"][fk],
            t["vvc_ifs"]["1e-3"]["best"][fk],
        ]) * 100.0
        ax.bar(bx, vals, bottom=bot, width=0.52, color=cl, label=lbl,
               edgecolor="white", lw=0.4)
        bot += vals
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Mean Variance Share @ d=1e-3 [%]", fontsize=8.8)
    ax.set_title("(c) 3-Way Variance Budget (d=1e-3)", fontsize=9.6,
                 fontweight="bold", color=rf.HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.6, framealpha=0.94, columnspacing=0.6)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_a3.jpg")

    # ---- Slide B: 2 tight shared-scale row JPEGs ----
    p98 = f"tic_{tic}"
    rho = float(t["rho_p_ld"])
    lam_c = float(lams[10])
    sc = oc.LAM_REF_UM / lam_c
    r_ap = 1.5 / sc

    cx_c, cy_c = all98[f"{p98}_cpm_cx"], all98[f"{p98}_cpm_cy"]
    c_star, c_plan = all98[f"{p98}_cpm_star"], all98[f"{p98}_cpm_planet"]
    c_tsky = all98[f"{p98}_cpm_tsky"]
    cx_q, cy_q = all98[f"{p98}_4qpm_cx"], all98[f"{p98}_4qpm_cy"]
    q_star, q_plan = all98[f"{p98}_4qpm_star"], all98[f"{p98}_4qpm_planet"]
    q_tsky = all98[f"{p98}_4qpm_tsky"]

    # Top row: CIRC PSF + 4QPM PSF (sharing 1 contrast cbar!) + CIRC Sky Coupling
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.25), dpi=145, gridspec_kw={"wspace": 0.24})
    ax = axes[0]
    rf.plot_map_ij(ax, np.maximum(c_star + 1e-4 * c_plan, 1e-8), cx_c, cy_c,
                   cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    rf._add_circle(ax, rho, 0.0, r_ap, rf.HEX_TEAL)
    ax.set_title("(1) CIRC/MEFS Dual-DM PSF (1.36 μm)", fontsize=8.8, fontweight="bold",
                 color=rf.HEX_TEAL, pad=4)
    ax.set_ylabel("y [λ₁.₆₅/D]", fontsize=8.0)
    ax.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.8)

    ax = axes[1]
    im_q = rf.plot_map_ij(ax, np.maximum(q_star + 1e-4 * q_plan, 1e-8), cx_q, cy_q,
                          cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    ax.contour(cx_q, cy_q, q_tsky.T, levels=[0.05, 0.25], colors="#93C5FD", linewidths=0.9)
    xp_r = rho / math.sqrt(2.0)
    rf._add_circle(ax, xp_r, xp_r, r_ap, rf.HEX_BLUE)
    ax.set_title("(2) Ideal 4QPM/MEFS PSF + T_w", fontsize=8.8, fontweight="bold",
                 color=rf.HEX_BLUE, pad=4)
    ax.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.8)
    cb1 = fig.colorbar(im_q, ax=ax, fraction=0.046, pad=0.025)
    cb1.ax.tick_params(labelsize=6.6)

    ax = axes[2]
    im_t = rf.plot_map_ij(ax, np.maximum(c_tsky, 1e-6), cx_c, cy_c,
                          cmap="viridis", norm=LogNorm(1e-5, 1.0))
    rf._add_circle(ax, rho, 0.0, r_ap, rf.HEX_TEAL)
    ax.set_title("(3) CIRC/MEFS Sky Coupling T_w", fontsize=8.8, fontweight="bold",
                 color=rf.HEX_TEAL, pad=4)
    ax.set_xlabel("x [λ₁.₆₅/D]", fontsize=7.8)
    cb2 = fig.colorbar(im_t, ax=ax, fraction=0.046, pad=0.025)
    cb2.ax.tick_params(labelsize=6.6)
    for ax_i in axes:
        ax_i.tick_params(labelsize=6.9)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_b_top.jpg")

    # Bottom row: VVC P+Bg + Noisy d=1e-4 + Noisy d=1e-3 (sharing 1 symmetric cbar!)
    vch = int(all98[f"{p98}_vvc_charge"])
    vx, vy = rf.ifs_axis_coords(float(all98[f"{p98}_vvc_shift_x"]))
    vp = all98[f"{p98}_vvc_P"].astype(np.float64)
    vs = all98[f"{p98}_vvc_S"].astype(np.float64)
    vz = all98[f"{p98}_vvc_Z"].astype(np.float64)
    vez = all98[f"{p98}_vvc_EZ"].astype(np.float64)
    rates = all98[f"{p98}_vvc_rates"].astype(np.float64)

    t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"])
    t_exp_s = 3600.0 * t_exp_hr
    sim4 = rf.simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1e-4, t_exp_s, 1000 + rank)
    sim3 = rf.simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1e-3, t_exp_s, 2000 + rank)
    vm = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.25), dpi=145, gridspec_kw={"wspace": 0.24})
    ax = axes[0]
    pb_cnt = np.maximum(sim4["p_cnt"] + sim4["bg_cnt"], 1e-3)
    im_p = rf.plot_map_ij(
        ax, pb_cnt, vx, vy, cmap="magma",
        norm=LogNorm(max(float(np.min(pb_cnt)), 1e-2), float(np.max(pb_cnt))),
    )
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#34D399", ms=8, mew=1.3)
    ax.set_title(f"(4) VVC{vch}+IFS P+Bg (T={rf.fmt_hr(t_exp_hr)})", fontsize=8.6,
                 fontweight="bold", color=rf.HEX_CRIMSON, pad=4)
    ax.set_xlabel("x [λ_c/D]", fontsize=7.8)
    ax.set_ylabel("y [λ_c/D]", fontsize=8.0)
    fig.colorbar(im_p, ax=ax, fraction=0.046, pad=0.025).ax.tick_params(labelsize=6.6)

    ax = axes[1]
    rf.plot_map_ij(ax, sim4["resid"], vx, vy, cmap="RdBu_r",
                   norm=TwoSlopeNorm(0.0, -vm, vm))
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
    ax.set_title(f"(5) Noisy IFS d=1e-4 | SNR={sim4['snr_real']:.1f}", fontsize=8.6,
                 fontweight="bold", color=rf.HEX_NAVY, pad=4)
    ax.set_xlabel("x [λ_c/D]", fontsize=7.8)
    ax.set_yticklabels([])

    ax = axes[2]
    im_r = rf.plot_map_ij(ax, sim3["resid"], vx, vy, cmap="RdBu_r",
                          norm=TwoSlopeNorm(0.0, -vm, vm))
    ax.plot(rho * sc, 0.0, "o", mfc="none", mec="#10B981", ms=8, mew=1.3)
    ax.set_title(f"(6) Noisy IFS d=1e-3 (same T) | SNR={sim3['snr_real']:.1f}", fontsize=8.6,
                 fontweight="bold", color=rf.HEX_CRIMSON, pad=4)
    ax.set_xlabel("x [λ_c/D]", fontsize=7.8)
    ax.set_yticklabels([])
    fig.colorbar(im_r, ax=ax, fraction=0.046, pad=0.025).ax.tick_params(labelsize=6.6)

    for ax_i in axes:
        ax_i.tick_params(labelsize=6.9)
    _save_jpg(fig, STARS_SPLIT_DIR / f"star_{rank:03d}_b_bot.jpg")
    return t["hostname"]


def main() -> None:
    """Render all split Part-I panels, tight galleries, & split Part-II JPEGs."""
    t0 = time.perf_counter()
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    STARS_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    s1 = json.loads(rf.STAGE1_JSON.read_text(encoding="utf-8"))
    s2 = json.loads(rf.STAGE2_JSON.read_text(encoding="utf-8"))
    s3 = json.loads(rf.STAGE3_JSON.read_text(encoding="utf-8"))
    surv = json.loads(rf.SURVEY_JSON.read_text(encoding="utf-8"))
    ver = json.loads(rf.VERIFY_JSON.read_text(encoding="utf-8"))
    d3 = np.load(rf.STAGE3_NPZ)
    all98 = np.load(rf.ALL98_NPZ)
    sh_npz = np.load(rf.SHOW_NPZ)

    print("1. Rendering split Part-I individual panels & tight galleries...")
    render_fig01_panels(s1)
    render_fig02_panels(s2)
    render_fig03_panels(s3)
    render_fig04_panels(s3)
    render_dm_gallery_tight(s1, s3, d3, (0, 1, 2, 3), "fig05", shared_dm_vmax=56.0)
    render_dm_gallery_tight(s1, s3, d3, (5, 7, 10, 15), "fig06", shared_dm_vmax=160.0)
    render_fig07_panels(surv)
    render_fig08_panels(surv)
    render_fig09_panels(surv)
    render_fig10_panels(surv)
    render_fig11_panels(surv)
    render_fig12_panels(surv)
    render_fig13_tight(surv, sh_npz)
    render_fig14_tight(surv, sh_npz)
    render_fig15_tight(sh_npz, surv)
    render_fig16_17_tight(sh_npz, surv, (166646191, 259237827, 38511251), "fig16")
    render_fig16_17_tight(sh_npz, surv, (311063391, 213041474, 471011144, 471011145), "fig17")
    render_fig18_panels(ver, all98)
    print(f"   Part-I split panels done in {time.perf_counter() - t0:.2f} s.")

    t1 = time.perf_counter()
    lams_c = np.array([sb["lam_c"] for sb in surv["subbands"]], dtype=np.float64)
    tasks = [(rank, t) for rank, t in enumerate(surv["targets"], start=1)]
    print(f"2. Rendering 490 split Part-II star JPEGs across {len(tasks)} targets...")
    with ProcessPoolExecutor(
        max_workers=64, initializer=_init_p2_split_worker, initargs=(lams_c,)
    ) as ex:
        list(ex.map(_render_one_star_split, tasks))
    print(
        f"   Part-II split JPEGs done in {time.perf_counter() - t1:.2f} s "
        f"(total {time.perf_counter() - t0:.2f} s)."
    )


if __name__ == "__main__":
    main()
