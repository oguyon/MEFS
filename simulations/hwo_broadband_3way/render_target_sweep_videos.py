#!/usr/bin/env python3
"""Render 4 candidate HD 1920x1080 MP4 target-sweep videos & preview GIFs.

Each frame corresponds to 1 target from the 98 HWO Tiers A+B catalog ordered
strictly by ascending angular separation rho_p_ld (0.98 -> 16.32 lam_1.65/D):
- Candidate A: Scatter (d=1e-4 & d=1e-3) + Spectroscopy Dossier
- Candidate B: Scatter + Target Telemetry Card + 5 Tight 2D Optical/IFS Maps
- Candidate C: Scatter + Cumulative Yield + Variance Budget + Spectroscopy
- Candidate D: Complete All-in-One Mission Dashboard (Top 3 + Bottom 5)

Reads cached survey_3way_r500.json, stage3_dm_summary.json, and all98_maps.npz.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, NullFormatter
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optics_core import D_TEL_M, LAM_REF_UM  # noqa: E402
import render_all_figures as rf  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PANEL_DIR = FIG_DIR / "panels"
VIDEO_DIR = OUT_DIR / "videos"
SURVEY_JSON = OUT_DIR / "survey_3way_r500.json"
STAGE3_JSON = OUT_DIR / "stage3_dm_summary.json"
ALL98_NPZ = OUT_DIR / "all98_maps.npz"

MAS_PER_LD = (LAM_REF_UM * 1.0e-6 / D_TEL_M) * (180.0 / math.pi) * 3.6e6
FIG_W_IN = 16.0
FIG_H_IN = 9.0
FIG_DPI = 120  # Exact 1920 x 1080 px
MP4_FPS = 2.0
GIF_FPS = 3.5
GIF_W = 768
GIF_H = 432

HEX_AMBER_GLOW = "#F59E0B"
HEX_NAVY_BADGE = "#163A59"
HEX_TRACK = "#E2E8F0"
HEX_MINT = "#2DD4BF"

CANDIDATES: dict[str, dict[str, str]] = {
    "A": {
        "mp4": "04_target_sweep_candA_scatter_spectra.mp4",
        "gif": "anim_target_sweep_candA.gif",
        "label": "Candidate A — Scatter + Spectroscopy Dossier",
    },
    "B": {
        "mp4": "05_target_sweep_candB_scatter_2d_optics.mp4",
        "gif": "anim_target_sweep_candB.gif",
        "label": "Candidate B — Scatter + 2D Optical & Noisy IFS Gallery",
    },
    "C": {
        "mp4": "06_target_sweep_candC_scatter_yield_budget.mp4",
        "gif": "anim_target_sweep_candC.gif",
        "label": "Candidate C — Mission Yield, Error Budget & Spectroscopy",
    },
    "D": {
        "mp4": "07_target_sweep_candD_full_dashboard.mp4",
        "gif": "anim_target_sweep_candD.gif",
        "label": "Candidate D — Complete All-in-One Mission Dashboard",
    },
}

_WORKER_CTX: dict[str, Any] = {}


def _fmt_resid_tick(val: float, _pos: Any) -> str:
    """Compact symmetric residual colorbar tick formatter (<= 5 chars)."""
    av = abs(val)
    if av < 0.5:
        return "0"
    sgn = "-" if val < 0 else ""
    if av >= 1.0e6:
        return f"{sgn}{av / 1.0e6:.1f}M"
    if av >= 1.0e4:
        return f"{sgn}{av / 1.0e3:.0f}k"
    if av >= 1.0e3:
        return f"{sgn}{av / 1.0e3:.1f}k"
    if av >= 10.0:
        return f"{sgn}{av:.0f}"
    return f"{sgn}{av:.1f}"


def _fmt_log_hr(val: float, _pos: Any) -> str:
    """Compact log y-axis formatter avoiding wide minor scientific labels."""
    if val <= 0.0:
        return ""
    if val >= 1.0e3:
        exp = int(round(math.log10(val)))
        if abs(val - 10.0 ** exp) / val < 1.0e-3:
            return f"$10^{{{exp}}}$"
        return f"{val / 1.0e3:g}k"
    if val >= 1.0:
        return f"{val:g}"
    return f"{val:.1f}"


def _apply_clean_log_yticks(ax: Any, y_lo: float, y_hi: float) -> None:
    """Apply crisp readable log y-ticks with zero overlapping minor labels."""
    ax.yaxis.set_minor_formatter(NullFormatter())
    span = math.log10(max(y_hi, 1e-6) / max(y_lo, 1e-6))
    if span < 2.2:
        cands = (
            0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0,
            1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6,
        )
        ticks = [v for v in cands if y_lo * 1.02 <= v <= y_hi * 0.98]
        if len(ticks) >= 3:
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(_fmt_log_hr))
            return
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_log_hr))


def _build_shared_context() -> dict[str, Any]:
    """Load survey JSON & stage3 metadata and precompute catalog arrays."""
    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        surv = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)

    targets = sorted(
        surv["targets"],
        key=lambda t: (float(t["rho_p_ld"]), str(t["hostname"])),
    )
    lams = np.array([float(sb["lam_c"]) for sb in surv["subbands"]], dtype=np.float64)

    dm_rms_map: dict[float, tuple[float, float, str]] = {}
    for row in s3["separations"]:
        key = round(float(row["rho_ref_ld"]), 1)
        dm_rms_map[key] = (
            float(row["dm1_rms_nm"]),
            float(row["dm2_rms_nm"]),
            str(row["regime"]),
        )

    rhos = np.array([float(t["rho_p_ld"]) for t in targets], dtype=np.float64)
    is_tier_a = np.array([t["target_group"] == "A" for t in targets], dtype=bool)

    scatter_data: dict[str, dict[str, np.ndarray]] = {}
    for dk in ("1e-4", "1e-3"):
        scatter_data[dk] = {
            "circ": np.array(
                [t["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for t in targets],
                dtype=np.float64,
            ),
            "fqpm": np.array(
                [t["fqpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for t in targets],
                dtype=np.float64,
            ),
            "vvc": np.array(
                [t["vvc_ifs"][dk]["best"]["t_band_mean_hr"] for t in targets],
                dtype=np.float64,
            ),
        }

    t_grid = np.geomspace(0.4, 5.0e5, 420)
    yield_curves: dict[str, np.ndarray] = {}
    for dk in ("1e-4", "1e-3"):
        for arch in ("circ", "fqpm", "vvc"):
            arr = scatter_data[dk][arch]
            yc = np.sum(arr[None, :] <= t_grid[:, None], axis=1).astype(np.float64)
            yield_curves[f"{arch}_{dk}"] = yc

    fkeys = (
        "mean_frac_planet",
        "mean_frac_star",
        "mean_frac_zodi",
        "mean_frac_ez",
        "mean_frac_dark",
    )
    mean_budget_1e3: dict[str, np.ndarray] = {}
    for fk in fkeys:
        v_c = float(np.mean([t["cpm_mefs"]["1e-3"]["snr_optimal"][fk] for t in targets]))
        v_q = float(np.mean([t["fqpm_mefs"]["1e-3"]["snr_optimal"][fk] for t in targets]))
        v_v = float(np.mean([t["vvc_ifs"]["1e-3"]["best"][fk] for t in targets]))
        mean_budget_1e3[fk] = np.array([v_c, v_q, v_v], dtype=np.float64) * 100.0

    milestones: list[tuple[int, str]] = [(0, "0.98")]
    for thr, lbl in (
        (1.2, "1.2"),
        (1.5, "1.5"),
        (2.0, "2.0"),
        (3.0, "3.0"),
    ):
        pos = int(np.searchsorted(rhos, thr))
        if 0 < pos < len(targets) - 1:
            milestones.append((pos, lbl))
    milestones.append((len(targets) - 1, f"{rhos[-1]:.1f}"))

    return {
        "targets": targets,
        "lams": lams,
        "dm_rms_map": dm_rms_map,
        "rhos": rhos,
        "is_tier_a": is_tier_a,
        "scatter": scatter_data,
        "t_grid": t_grid,
        "yield_curves": yield_curves,
        "mean_budget_1e3": mean_budget_1e3,
        "milestones": milestones,
    }


def _init_worker(shared: dict[str, Any]) -> None:
    """Populate worker-local context and open read-only all98_maps.npz."""
    _WORKER_CTX.clear()
    _WORKER_CTX.update(shared)
    _WORKER_CTX["all98"] = np.load(ALL98_NPZ)


# -----------------------------------------------------------------------------
# Shared Executive Chrome: Header Banner, Separation Progress Bar, Footer
# -----------------------------------------------------------------------------
def _draw_chrome(
    fig: Any,
    idx: int,
    t: dict[str, Any],
    cand_key: str,
    milestones: list[tuple[int, str]],
) -> None:
    """Draw dark-navy top header banner, separation progress bar, and footer."""
    n_tot = 98
    rho = float(t["rho_p_ld"])
    mas = rho * MAS_PER_LD
    c4 = float(t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])
    v4 = float(t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"])
    spd = v4 / max(c4, 1.0e-12)

    # Full-width dark-navy header bar + teal accent trim
    fig.patches.append(
        Rectangle(
            (0.0, 0.924),
            1.0,
            0.076,
            transform=fig.transFigure,
            facecolor=rf.HEX_NAVY,
            edgecolor="none",
            zorder=1,
        )
    )
    fig.patches.append(
        Rectangle(
            (0.0, 0.921),
            1.0,
            0.0035,
            transform=fig.transFigure,
            facecolor=rf.HEX_TEAL,
            edgecolor="none",
            zorder=2,
        )
    )

    left_txt = (
        f"Target #{idx + 1:02d}/{n_tot} (by sep): {t['hostname']} "
        f"(Tier {t['target_group']})  |  "
        f"$\\rho$ = {rho:.2f} $\\lambda_{{1.65}}/D$ ({mas:.0f} mas)  |  "
        f"d = {t['sy_dist']:.1f} pc  |  H = {t['hmag']:.2f}"
    )
    fig.text(
        0.016,
        0.962,
        left_txt,
        color=rf.HEX_WHITE,
        fontsize=12.2,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=3,
    )

    right_txt = (
        f"CIRC = {rf.fmt_hr(c4)}  |  VVC = {rf.fmt_hr(v4)}  ({spd:.1f}x @ d=1e-4)"
    )
    fig.text(
        0.984,
        0.962,
        right_txt,
        color=HEX_MINT,
        fontsize=11.4,
        fontweight="bold",
        va="center",
        ha="right",
        zorder=3,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": HEX_NAVY_BADGE,
            "edgecolor": rf.HEX_TEAL,
            "linewidth": 1.1,
        },
    )

    # Sleek separation progress bar across y = 0.884 .. 0.916
    ax_p = fig.add_axes([0.016, 0.884, 0.968, 0.032])
    ax_p.set_xlim(-0.005, 1.005)
    ax_p.set_ylim(0.0, 1.0)
    ax_p.axis("off")

    frac = idx / float(n_tot - 1)
    bar_x0 = 0.125
    bar_w = 0.775

    ax_p.text(
        0.0,
        0.64,
        "Separation Sweep:",
        fontsize=8.3,
        fontweight="bold",
        color=rf.HEX_NAVY,
        va="center",
        ha="left",
    )

    # Background track (upper half of strip; milestone labels sit cleanly below)
    ax_p.add_patch(
        FancyBboxPatch(
            (bar_x0, 0.46),
            bar_w,
            0.36,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=HEX_TRACK,
            edgecolor=rf.HEX_BORDER_GRAY,
            linewidth=0.7,
            zorder=1,
        )
    )
    # Filled progress
    fill_w = max(0.004, bar_w * frac)
    ax_p.add_patch(
        FancyBboxPatch(
            (bar_x0, 0.46),
            fill_w,
            0.36,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=rf.HEX_TEAL,
            edgecolor="none",
            alpha=0.88,
            zorder=2,
        )
    )
    # Milestone ticks on track + clean labels beneath track (zero collisions)
    for m_idx, m_lbl in milestones:
        mx = bar_x0 + bar_w * (m_idx / float(n_tot - 1))
        ax_p.plot([mx, mx], [0.44, 0.84], color=rf.HEX_WHITE, lw=1.0, alpha=0.90, zorder=3)
        ha_m = "left" if m_idx == 0 else ("right" if m_idx == n_tot - 1 else "center")
        ax_p.text(
            mx,
            0.05,
            f"{m_lbl} $\\lambda/D$",
            fontsize=6.7,
            fontweight="bold",
            color=rf.HEX_SLATE_MID,
            va="bottom",
            ha=ha_m,
            zorder=4,
        )

    # Glowing amber cursor bead on progress bar
    cx_head = bar_x0 + bar_w * frac
    ax_p.scatter([cx_head], [0.64], s=135, color=HEX_AMBER_GLOW, alpha=0.36, zorder=5)
    ax_p.scatter(
        [cx_head],
        [0.64],
        s=46,
        color=rf.HEX_AMBER,
        edgecolors=rf.HEX_NAVY,
        linewidths=1.1,
        zorder=6,
    )

    ax_p.text(
        1.0,
        0.64,
        f"Rank {idx + 1:02d}/98 ({100.0 * (idx + 1) / n_tot:4.1f}%)",
        fontsize=8.2,
        fontweight="bold",
        color=rf.HEX_SLATE_DARK,
        va="center",
        ha="right",
    )

    # Bottom footer line
    fig.patches.append(
        Rectangle(
            (0.016, 0.025),
            0.968,
            0.0012,
            transform=fig.transFigure,
            facecolor=rf.HEX_BORDER_GRAY,
            edgecolor="none",
            zorder=1,
        )
    )
    fig.text(
        0.016,
        0.011,
        "HWO 1.0–1.8 $\\mu$m R=500 Broadband 3-Way Survey (6 m) — "
        "4-Ring SiO$_2$ CIRC/MEFS vs. Ideal 4QPM/MEFS vs. Ideal VVC+IFS",
        fontsize=7.9,
        color=rf.HEX_SLATE_MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        0.984,
        0.011,
        CANDIDATES[cand_key]["label"],
        fontsize=8.0,
        fontweight="bold",
        color=rf.HEX_NAVY,
        va="center",
        ha="right",
    )


# -----------------------------------------------------------------------------
# Reusable Panel Renderers
# -----------------------------------------------------------------------------
def _draw_scatter_panel(
    ax: Any,
    ctx: dict[str, Any],
    idx: int,
    dk: str,
    title: str,
    show_legend: bool = True,
    compact: bool = False,
) -> None:
    """Draw 98-star log-log scatter with bright animated target highlight."""
    rhos = ctx["rhos"]
    is_a = ctx["is_tier_a"]
    is_b = ~is_a
    sc = ctx["scatter"][dk]
    t = ctx["targets"][idx]
    rho_cur = float(rhos[idx])

    specs = (
        ("Best VVC+IFS", "^", rf.HEX_CRIMSON, sc["vvc"]),
        ("4QPM/MEFS", "s", rf.HEX_BLUE, sc["fqpm"]),
        ("CIRC/MEFS", "o", rf.HEX_TEAL, sc["circ"]),
    )

    ms_bg = 4.2 if compact else 4.9
    for arch_nm, mk, cl, vals in specs:
        ax.loglog(
            rhos[is_a],
            vals[is_a],
            mk,
            color=cl,
            ms=ms_bg,
            mfc=cl,
            mew=0.9,
            alpha=0.52,
            label=f"{arch_nm} [A]" if show_legend else None,
            zorder=2,
        )
        ax.loglog(
            rhos[is_b],
            vals[is_b],
            mk,
            color=cl,
            ms=ms_bg + 0.3,
            mfc="white",
            mew=0.95,
            alpha=0.58,
            zorder=2,
        )
        med = float(np.median(vals))
        ax.axhline(med, color=cl, ls="--", lw=1.05, alpha=0.55, zorder=1)
        is_q = arch_nm.startswith("4QPM")
        y_lbl = med * (0.70 if is_q else 1.28)
        va_lbl = "top" if is_q else "bottom"
        tag = "4QPM" if is_q else ("CIRC" if arch_nm.startswith("CIRC") else "VVC")
        ax.text(
            22.4,
            y_lbl,
            f"{tag} med {rf.fmt_hr(med)}",
            ha="right",
            va=va_lbl,
            fontsize=6.5 if compact else 7.2,
            fontweight="bold",
            color=cl,
            zorder=7,
            bbox={
                "boxstyle": "round,pad=0.12",
                "fc": "white",
                "ec": "none",
                "alpha": 0.93,
            },
        )

    # Glowing amber vertical cursor at current separation
    ax.axvline(rho_cur, color=HEX_AMBER_GLOW, lw=7.0, alpha=0.24, zorder=4)
    ax.axvline(rho_cur, color=rf.HEX_AMBER, lw=1.7, ls="-", alpha=0.95, zorder=5)

    y_c = float(sc["circ"][idx])
    y_q = float(sc["fqpm"][idx])
    y_v = float(sc["vvc"][idx])
    ax.plot(
        [rho_cur, rho_cur],
        [min(y_c, y_q, y_v), max(y_c, y_q, y_v)],
        color=rf.HEX_AMBER,
        lw=2.8,
        alpha=0.78,
        zorder=6,
    )

    # Ringed halo markers around current target's CIRC, 4QPM, VVC points
    for _, mk, cl, vals in specs:
        yv = float(vals[idx])
        ax.loglog(
            [rho_cur],
            [yv],
            "o",
            ms=14.0 if compact else 16.0,
            mfc="none",
            mec=HEX_AMBER_GLOW,
            mew=2.6,
            alpha=0.72,
            zorder=8,
        )
        ax.loglog(
            [rho_cur],
            [yv],
            mk,
            ms=8.0 if compact else 9.2,
            mfc=cl,
            mec=rf.HEX_NAVY,
            mew=1.6,
            zorder=9,
        )

    # Smart non-overlapping callout tag for current target
    spd = y_v / max(y_c, 1.0e-12)
    tag_txt = (
        f"#{idx + 1:02d} {t['hostname']} ({rho_cur:.2f} $\\lambda/D$)\n"
        f"CIRC {rf.fmt_hr(y_c)} | VVC {rf.fmt_hr(y_v)} ({spd:.1f}x)"
    )
    if rho_cur >= 4.5:
        xy_anc = (rho_cur, y_v)
        xy_box = (rho_cur * 0.52, max(y_v * 18.0, 45.0))
        ha_box = "right"
    elif rho_cur >= 2.2:
        xy_anc = (rho_cur, y_c)
        xy_box = (rho_cur * 1.25, max(min(y_c, y_q) * 0.08, 1.2))
        ha_box = "left"
    else:
        if y_v < 2.2e4:
            xy_anc = (rho_cur, y_v)
            xy_box = (rho_cur * 1.38, min(max(y_v * 4.0, 2.5e3), 8.0e5))
        else:
            xy_anc = (rho_cur, y_c)
            xy_box = (rho_cur * 1.40, max(min(y_c, y_q) * 0.06, 1.8))
        ha_box = "left"

    ax.annotate(
        tag_txt,
        xy=xy_anc,
        xytext=xy_box,
        ha=ha_box,
        va="center",
        fontsize=6.9 if compact else 7.7,
        fontweight="bold",
        color=rf.HEX_NAVY,
        zorder=11,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": rf.HEX_BG_AMBER,
            "edgecolor": rf.HEX_AMBER,
            "linewidth": 1.35,
            "alpha": 0.96,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": rf.HEX_AMBER,
            "lw": 1.45,
            "shrinkA": 2,
            "shrinkB": 6,
            "connectionstyle": "arc3,rad=0.10",
        },
    )

    ax.set_xlim(0.84, 23.8)
    ax.set_ylim(0.22, 4.5e6)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.72)
    ax.set_xlabel(
        "EEI Planet Separation $\\rho_p$ [$\\lambda_{1.65}/D$]",
        fontsize=8.3 if compact else 8.9,
    )
    ax.set_ylabel(
        "Full-Band Avg $t_{\\mathrm{SNR}=10}$ [hr]",
        fontsize=8.3 if compact else 8.9,
    )
    ax.set_title(
        title,
        fontsize=9.1 if compact else 9.9,
        fontweight="bold",
        color=rf.HEX_NAVY,
        pad=6,
    )
    ax.tick_params(labelsize=7.5 if compact else 8.1)
    if show_legend:
        ax.legend(
            loc="upper right",
            fontsize=6.5 if compact else 7.3,
            framealpha=0.95,
            borderpad=0.35,
            handletextpad=0.4,
        )


def _draw_spectrum_panel(
    ax: Any,
    t: dict[str, Any],
    lams: np.ndarray,
    title: str,
    compact: bool = False,
) -> None:
    """Draw current target R=500 sub-band exposure spectrum t_10(lambda)."""
    all_vals: list[float] = []
    series = (
        (
            "CIRC/MEFS",
            rf.HEX_TEAL,
            [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
            [x["t_snr10_hr"] for x in t["cpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]],
        ),
        (
            "4QPM/MEFS",
            rf.HEX_BLUE,
            [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-4"]["snr_optimal"]["subbands"]],
            [x["t_snr10_hr"] for x in t["fqpm_mefs"]["1e-3"]["snr_optimal"]["subbands"]],
        ),
        (
            "Best VVC+IFS",
            rf.HEX_CRIMSON,
            [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-4"]["best"]["subbands"]],
            [x["t_snr10_hr"] for x in t["vvc_ifs"]["1e-3"]["best"]["subbands"]],
        ),
    )

    for nm, cl, arr4, arr3 in series:
        all_vals.extend(arr4)
        all_vals.extend(arr3)
        lbl4 = nm.split("/")[0].replace("Best ", "") if compact else f"{nm} (1e-4)"
        lbl3 = None if compact else f"{nm} (1e-3)"
        ax.semilogy(lams, arr4, color=cl, ls="-", lw=2.0, label=lbl4)
        ax.semilogy(lams, arr3, color=cl, ls=":", lw=1.7, label=lbl3)
        ax.axhline(float(np.mean(arr4)), color=cl, ls="--", lw=0.85, alpha=0.55)

    if compact:
        ax.plot([], [], color=rf.HEX_SLATE_DARK, ls="-", lw=1.5, label="d=1e-4")
        ax.plot([], [], color=rf.HEX_SLATE_DARK, ls=":", lw=1.5, label="d=1e-3")

    ax.axvline(1.362, color=rf.HEX_SLATE_MUTED, ls=":", lw=0.95, alpha=0.8)
    vmin = max(min(all_vals), 0.1)
    vmax = max(all_vals)
    span_dec = max(math.log10(vmax / vmin), 0.8)
    y_lo = vmin * (10.0 ** (-0.16 * span_dec))
    y_hi = vmax * (10.0 ** (0.44 * span_dec))
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(y_lo, y_hi)
    _apply_clean_log_yticks(ax, y_lo, y_hi)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.72)
    ax.set_xlabel(
        "Wavelength $\\lambda$ [$\\mu$m]" if compact else "Sub-Band Center Wavelength [$\\mu$m]",
        fontsize=8.1 if compact else 8.7,
    )
    ax.set_ylabel(
        "R=500 $t_{\\mathrm{SNR}=10}$ [hr]",
        fontsize=8.1 if compact else 8.7,
    )
    ax.set_title(
        title,
        fontsize=8.8 if compact else 9.6,
        fontweight="bold",
        color=rf.HEX_NAVY,
        pad=5,
    )
    ax.tick_params(labelsize=7.3 if compact else 8.0)
    ax.legend(
        loc="upper center",
        ncol=3 if compact else 2,
        fontsize=5.9 if compact else 6.7,
        framealpha=0.94,
        columnspacing=0.65,
        handlelength=1.5,
    )


def _draw_dark_scaling_panel(
    ax: Any,
    t: dict[str, Any],
    title: str,
    show_speedup_box: bool = True,
) -> None:
    """Draw band-average exposure vs dark current d = 0 .. 1e-3."""
    xp = np.arange(4)
    dkeys = ("0", "1e-5", "1e-4", "1e-3")
    y_circ = [t["cpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys]
    y_4qpm = [t["fqpm_mefs"][d]["snr_optimal"]["t_band_mean_hr"] for d in dkeys]
    y_v4 = [t["vvc_ifs"][d]["VVC4"]["t_band_mean_hr"] for d in dkeys]
    y_v6 = [t["vvc_ifs"][d]["VVC6"]["t_band_mean_hr"] for d in dkeys]
    y_best_v = [t["vvc_ifs"][d]["best"]["t_band_mean_hr"] for d in dkeys]

    ax.semilogy(xp, y_circ, "o-", color=rf.HEX_TEAL, lw=2.2, ms=5.4, label="CIRC/MEFS Avg")
    ax.semilogy(xp, y_4qpm, "s-", color=rf.HEX_BLUE, lw=1.9, ms=4.8, label="4QPM/MEFS Avg")
    ax.semilogy(xp, y_v4, "^:", color=rf.HEX_AMBER, lw=1.7, ms=4.6, label="VVC4+IFS Avg")
    ax.semilogy(xp, y_v6, "D-", color=rf.HEX_CRIMSON, lw=1.9, ms=4.6, label="VVC6+IFS Avg")

    all_v = y_circ + y_4qpm + y_v4 + y_v6
    vmin = max(min(all_v), 0.1)
    vmax = max(all_v)
    span_dec = max(math.log10(vmax / vmin), 0.8)
    y_lo = vmin * (10.0 ** (-0.18 * span_dec))
    y_hi = vmax * (10.0 ** (0.46 * span_dec))
    ax.set_xlim(-0.22, 3.45 if show_speedup_box else 3.22)
    ax.set_ylim(y_lo, y_hi)
    _apply_clean_log_yticks(ax, y_lo, y_hi)
    ax.set_xticks(xp)
    ax.set_xticklabels(dkeys, fontsize=8.2)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.72)
    ax.set_xlabel("Detector Dark Current d [e$^-$/pix/s]", fontsize=8.7)
    ax.set_ylabel("Full-Band Avg $t_{\\mathrm{SNR}=10}$ [hr]", fontsize=8.7)
    ax.set_title(title, fontsize=9.6, fontweight="bold", color=rf.HEX_NAVY, pad=5)
    ax.tick_params(labelsize=8.0)
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=6.9,
        framealpha=0.94,
        columnspacing=0.7,
    )

    if show_speedup_box:
        sp0 = y_best_v[0] / max(y_circ[0], 1.0e-12)
        sp4 = y_best_v[2] / max(y_circ[2], 1.0e-12)
        sp3 = y_best_v[3] / max(y_circ[3], 1.0e-12)
        # Double-headed arrow at d=1e-3 showing speedup span
        ax.annotate(
            "",
            xy=(3.08, y_best_v[3]),
            xytext=(3.08, y_circ[3]),
            arrowprops={
                "arrowstyle": "<->",
                "color": rf.HEX_NAVY,
                "lw": 1.4,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )
        y_mid = math.sqrt(y_circ[3] * y_best_v[3])
        ax.text(
            3.14,
            y_mid,
            f"{sp3:.1f}x",
            fontsize=8.2,
            fontweight="bold",
            color=rf.HEX_NAVY,
            va="center",
            ha="left",
        )
        ax.text(
            0.97,
            0.05,
            f"CIRC vs Best VVC:  d=0: {sp0:.1f}x  |  "
            f"d=1e-4: {sp4:.1f}x  |  d=1e-3: {sp3:.1f}x",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=rf.HEX_NAVY,
            bbox={
                "boxstyle": "round,pad=0.25",
                "fc": rf.HEX_BG_TEAL,
                "ec": rf.HEX_TEAL,
                "lw": 1.0,
                "alpha": 0.95,
            },
        )


def _draw_budget_panel(
    ax: Any,
    t: dict[str, Any],
    mean_budget: dict[str, np.ndarray] | None,
    title: str,
    side_by_side_mean: bool = False,
    compact: bool = False,
) -> None:
    """Draw 3-way noise variance budget at d=1e-3 (with optional 98-star mean)."""
    bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
    comps = (
        ("Planet", rf.HEX_BLUE, "mean_frac_planet"),
        ("Star", rf.HEX_CRIMSON, "mean_frac_star"),
        ("Zodi", rf.HEX_TEAL, "mean_frac_zodi"),
        ("Exozodi", rf.HEX_AMBER, "mean_frac_ez"),
        ("Dark", rf.HEX_PURPLE, "mean_frac_dark"),
    )
    bx = np.arange(3, dtype=np.float64)

    if side_by_side_mean and mean_budget is not None:
        w = 0.34
        bot_cur = np.zeros(3, dtype=np.float64)
        bot_avg = np.zeros(3, dtype=np.float64)
        for lbl, cl, fk in comps:
            cur_v = (
                np.array(
                    [
                        t["cpm_mefs"]["1e-3"]["snr_optimal"][fk],
                        t["fqpm_mefs"]["1e-3"]["snr_optimal"][fk],
                        t["vvc_ifs"]["1e-3"]["best"][fk],
                    ],
                    dtype=np.float64,
                )
                * 100.0
            )
            avg_v = mean_budget[fk]
            ax.bar(
                bx - 0.19,
                cur_v,
                bottom=bot_cur,
                width=w,
                color=cl,
                label=lbl,
                edgecolor="white",
                lw=0.45,
            )
            ax.bar(
                bx + 0.19,
                avg_v,
                bottom=bot_avg,
                width=w,
                color=cl,
                alpha=0.42,
                edgecolor=rf.HEX_SLATE_DARK,
                lw=0.45,
                hatch="///",
            )
            for j in range(3):
                if cur_v[j] >= 16.0:
                    ax.text(
                        bx[j] - 0.19,
                        bot_cur[j] + 0.5 * cur_v[j],
                        f"{cur_v[j]:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        fontweight="bold",
                        color="white",
                    )
            bot_cur += cur_v
            bot_avg += avg_v

        for j in range(3):
            ax.text(
                bx[j] - 0.19,
                101.8,
                "Star",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color=rf.HEX_NAVY,
            )
            ax.text(
                bx[j] + 0.19,
                101.8,
                "Mean",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=rf.HEX_SLATE_MID,
            )
        cats = ("CIRC\n(1 pix)", "4QPM\n(1 pix)", f"VVC{bch3}\nIFS")
        ax.set_ylim(0.0, 129.0)
    else:
        bot = np.zeros(3, dtype=np.float64)
        for lbl, cl, fk in comps:
            cur_v = (
                np.array(
                    [
                        t["cpm_mefs"]["1e-3"]["snr_optimal"][fk],
                        t["fqpm_mefs"]["1e-3"]["snr_optimal"][fk],
                        t["vvc_ifs"]["1e-3"]["best"][fk],
                    ],
                    dtype=np.float64,
                )
                * 100.0
            )
            ax.bar(
                bx,
                cur_v,
                bottom=bot,
                width=0.52,
                color=cl,
                label=lbl,
                edgecolor="white",
                lw=0.5,
            )
            for j in range(3):
                if cur_v[j] >= 13.0:
                    ax.text(
                        bx[j],
                        bot[j] + 0.5 * cur_v[j],
                        f"{cur_v[j]:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7.1 if not compact else 6.7,
                        fontweight="bold",
                        color="white",
                    )
            bot += cur_v
        cats = ("CIRC\n(1 pix)", "4QPM\n(1 pix)", f"VVC{bch3}\nIFS")
        ax.set_ylim(0.0, 124.0)

    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=7.9 if compact else 8.4)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, axis="y", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.65)
    ax.set_ylabel(
        "Variance Share @ d=1e-3 [%]",
        fontsize=8.2 if compact else 8.7,
    )
    ax.set_title(
        title,
        fontsize=9.0 if compact else 9.6,
        fontweight="bold",
        color=rf.HEX_NAVY,
        pad=5,
    )
    ax.tick_params(labelsize=7.5 if compact else 8.0)
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=6.1 if compact else 6.6,
        framealpha=0.95,
        columnspacing=0.55,
        handletextpad=0.35,
    )


def _draw_yield_panel(
    ax: Any,
    ctx: dict[str, Any],
    idx: int,
    title: str,
) -> None:
    """Draw cumulative yield curves with live crosshairs & target markers."""
    t_grid = ctx["t_grid"]
    yc = ctx["yield_curves"]
    sc4 = ctx["scatter"]["1e-4"]

    curve_specs = (
        ("CIRC (d=1e-4)", rf.HEX_TEAL, "-", 2.1, yc["circ_1e-4"]),
        ("4QPM (d=1e-4)", rf.HEX_BLUE, "-", 1.85, yc["fqpm_1e-4"]),
        ("Best VVC (d=1e-4)", rf.HEX_CRIMSON, "-", 2.0, yc["vvc_1e-4"]),
        ("CIRC (d=1e-3)", rf.HEX_TEAL, ":", 1.65, yc["circ_1e-3"]),
        ("4QPM (d=1e-3)", rf.HEX_BLUE, ":", 1.45, yc["fqpm_1e-3"]),
        ("Best VVC (d=1e-3)", rf.HEX_CRIMSON, ":", 1.65, yc["vvc_1e-3"]),
    )
    for lbl, cl, ls, lw, y_arr in curve_specs:
        ax.semilogx(t_grid, y_arr, color=cl, ls=ls, lw=lw, label=lbl, zorder=3)

    ax.axvline(100.0, color=rf.HEX_SLATE_MUTED, ls=":", lw=0.95, alpha=0.7)
    ax.axvline(1000.0, color=rf.HEX_SLATE_MUTED, ls="--", lw=0.9, alpha=0.65)

    # Current star exact yield positions on CIRC & Best VVC (d=1e-4)
    c4 = float(sc4["circ"][idx])
    v4 = float(sc4["vvc"][idx])
    rank_c = int(np.sum(sc4["circ"] <= c4))
    rank_v = int(np.sum(sc4["vvc"] <= v4))

    for x_pt, y_pt, cl in ((c4, rank_c, rf.HEX_TEAL), (v4, rank_v, rf.HEX_CRIMSON)):
        ax.plot([x_pt, x_pt], [0.0, y_pt], color=cl, ls="--", lw=1.25, alpha=0.75, zorder=4)
        ax.plot([0.4, x_pt], [y_pt, y_pt], color=cl, ls="--", lw=1.25, alpha=0.75, zorder=4)
        ax.semilogx(
            [x_pt],
            [y_pt],
            "o",
            ms=14.0,
            mfc="none",
            mec=HEX_AMBER_GLOW,
            mew=2.5,
            alpha=0.80,
            zorder=7,
        )
        ax.semilogx(
            [x_pt],
            [y_pt],
            "o",
            ms=7.8,
            mfc=cl,
            mec=rf.HEX_NAVY,
            mew=1.4,
            zorder=8,
        )

    # Compact rank readout badge in lower right (clear of curves)
    badge = (
        f"Current Star (d=1e-4):\n"
        f"CIRC: #{rank_c:02d}/98 ({rf.fmt_hr(c4)})\n"
        f"VVC:  #{rank_v:02d}/98 ({rf.fmt_hr(v4)})"
    )
    ax.text(
        0.97,
        0.06,
        badge,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=rf.HEX_NAVY,
        zorder=9,
        bbox={
            "boxstyle": "round,pad=0.26",
            "fc": rf.HEX_BG_AMBER,
            "ec": rf.HEX_AMBER,
            "lw": 1.15,
            "alpha": 0.95,
        },
    )

    ax.set_xlim(0.4, 5.0e5)
    ax.set_ylim(0.0, 103.0)
    ax.grid(True, which="both", ls=":", color=rf.HEX_BORDER_GRAY, alpha=0.72)
    ax.set_xlabel("Band-Avg Exposure Cap $t_{\\mathrm{SNR}=10}$ [hr]", fontsize=8.3)
    ax.set_ylabel("Completed Targets (of 98)", fontsize=8.3)
    ax.set_title(title, fontsize=9.1, fontweight="bold", color=rf.HEX_NAVY, pad=6)
    ax.tick_params(labelsize=7.5)
    ax.legend(
        loc="upper left",
        fontsize=6.2,
        framealpha=0.94,
        handlelength=1.6,
        borderpad=0.3,
    )


def _draw_telemetry_card(
    ax: Any,
    t: dict[str, Any],
    idx: int,
    dm_rms_map: dict[float, tuple[float, float, str]],
) -> None:
    """Draw clean executive Target Telemetry & Speedup Card (Candidate B)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer card container
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.0),
            1.0,
            1.0,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=rf.HEX_BG_SLATE,
            edgecolor=rf.HEX_BORDER_GRAY,
            linewidth=1.2,
            zorder=1,
        )
    )
    # Navy card title header
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.875),
            1.0,
            0.125,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=rf.HEX_NAVY,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        Rectangle((0.0, 0.875), 1.0, 0.035, facecolor=rf.HEX_NAVY, edgecolor="none", zorder=2)
    )
    ax.text(
        0.04,
        0.938,
        f"Target Telemetry & 3-Way Speedup (#{idx + 1:02d}/98)",
        fontsize=9.4,
        fontweight="bold",
        color=rf.HEX_WHITE,
        va="center",
        ha="left",
        zorder=3,
    )

    rho = float(t["rho_p_ld"])
    mas = rho * MAS_PER_LD
    if t["dm_mode"] == "flat_wide" or t["dm_grid_rho_ld"] is None:
        dm_desc = "Flat wide (0.0 nm RMS)"
    else:
        g_rho = round(float(t["dm_grid_rho_ld"]), 1)
        rms1, rms2, _ = dm_rms_map[g_rho]
        dm_desc = f"Dual-DM @ {g_rho:.1f} $\\lambda/D$ ({rms1:.1f}/{rms2:.1f} nm)"

    meta_rows = (
        ("Star / Type", f"{t['hostname']}  (Tier {t['target_group']}, {t['st_spectype']})"),
        ("Catalog ID", f"{t['hd_name']}  |  {t['tic_id']}"),
        ("Separation", f"{rho:.2f} $\\lambda_{{1.65}}/D$  ({mas:.1f} mas)"),
        ("Dist / Mag", f"d = {t['sy_dist']:.2f} pc  |  H = {t['hmag']:.2f} mag"),
        ("Stellar", f"$T_{{\\mathrm{{eff}}}}$ = {t['st_teff']:.0f} K  |  "
         f"$R_*$ = {t['r_star_ld']:.4f} $\\lambda/D$"),
        ("DM State", dm_desc),
    )

    y_pos = 0.822
    for row_i, (k_lbl, v_txt) in enumerate(meta_rows):
        if row_i % 2 == 1:
            ax.add_patch(
                Rectangle(
                    (0.025, y_pos - 0.031),
                    0.950,
                    0.062,
                    facecolor=rf.HEX_WHITE,
                    edgecolor="none",
                    alpha=0.85,
                    zorder=2,
                )
            )
        ax.text(
            0.04,
            y_pos,
            k_lbl,
            fontsize=8.0,
            fontweight="bold",
            color=rf.HEX_SLATE_MID,
            va="center",
            ha="left",
            zorder=3,
        )
        ax.text(
            0.29,
            y_pos,
            v_txt,
            fontsize=8.1,
            fontweight="bold" if row_i in (0, 2) else "normal",
            color=rf.HEX_NAVY if row_i in (0, 2) else rf.HEX_SLATE_DARK,
            va="center",
            ha="left",
            zorder=3,
        )
        y_pos -= 0.064

    # Divider line before 3-way table
    ax.plot([0.03, 0.97], [0.450, 0.450], color=rf.HEX_BORDER_GRAY, lw=0.9, zorder=3)

    # Compact 3-way band-average t_10 table
    c4 = float(t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])
    q4 = float(t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])
    v4 = float(t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"])
    c3 = float(t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"])
    q3 = float(t["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"])
    v3 = float(t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"])
    bch4 = int(t["vvc_ifs"]["1e-4"]["best_charge"])
    bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
    v_lbl = f"VVC{bch4}+IFS" if bch4 == bch3 else f"VVC{bch4}/{bch3}+IFS"

    # Table header row
    ax.add_patch(
        Rectangle(
            (0.03, 0.375),
            0.94,
            0.062,
            facecolor="#E2E8F0",
            edgecolor="none",
            zorder=2,
        )
    )
    ax.text(0.05, 0.406, "Band-Avg $t_{10}$ (R=500)", fontsize=7.9, fontweight="bold",
            color=rf.HEX_NAVY, va="center", ha="left", zorder=3)
    ax.text(0.61, 0.406, "d = 1e-4", fontsize=7.9, fontweight="bold",
            color=rf.HEX_NAVY, va="center", ha="center", zorder=3)
    ax.text(0.84, 0.406, "d = 1e-3", fontsize=7.9, fontweight="bold",
            color=rf.HEX_NAVY, va="center", ha="center", zorder=3)

    t_rows = (
        ("CIRC/MEFS (4-ring)", rf.HEX_TEAL, rf.fmt_hr(c4), rf.fmt_hr(c3)),
        ("Ideal 4QPM/MEFS", rf.HEX_BLUE, rf.fmt_hr(q4), rf.fmt_hr(q3)),
        (f"Best {v_lbl}", rf.HEX_CRIMSON, rf.fmt_hr(v4), rf.fmt_hr(v3)),
    )
    ty = 0.335
    for idx_r, (nm, col, s4, s3) in enumerate(t_rows):
        if idx_r % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (0.03, ty - 0.028),
                    0.94,
                    0.058,
                    facecolor=rf.HEX_WHITE,
                    edgecolor="none",
                    zorder=2,
                )
            )
        ax.text(0.05, ty, nm, fontsize=8.2, fontweight="bold", color=col,
                va="center", ha="left", zorder=3)
        ax.text(0.61, ty, s4, fontsize=8.4, fontweight="bold", color=rf.HEX_NAVY,
                va="center", ha="center", zorder=3)
        ax.text(0.84, ty, s3, fontsize=8.4, fontweight="bold", color=rf.HEX_NAVY,
                va="center", ha="center", zorder=3)
        ty -= 0.062

    # Prominent bottom Speedup highlight pill
    ax.add_patch(
        FancyBboxPatch(
            (0.03, 0.030),
            0.94,
            0.130,
            boxstyle="round,pad=0.0,rounding_size=0.020",
            facecolor=rf.HEX_BG_TEAL,
            edgecolor=rf.HEX_TEAL,
            linewidth=1.35,
            zorder=2,
        )
    )
    ax.text(
        0.50,
        0.123,
        "CIRC/MEFS Speedup vs. Best VVC+IFS",
        fontsize=8.0,
        fontweight="bold",
        color=rf.HEX_TEAL,
        va="center",
        ha="center",
        zorder=3,
    )
    ax.text(
        0.50,
        0.064,
        f"{v4 / max(c4, 1e-12):.2f}x  (d=1e-4)    |    {v3 / max(c3, 1e-12):.2f}x  (d=1e-3)",
        fontsize=10.0,
        fontweight="bold",
        color=rf.HEX_NAVY,
        va="center",
        ha="center",
        zorder=3,
    )


def _attach_aligned_cbar(
    fig: Any,
    ax: Any,
    im: Any,
    label: str,
    pad: float = 0.004,
    width: float = 0.0075,
    fmt: Any = None,
    fontsize: float = 6.6,
) -> Any:
    """Attach a slim vertical colorbar matched exactly to ax's aspect box."""
    ax.apply_aspect()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + pad, pos.y0, width, pos.height])
    cb = fig.colorbar(im, cax=cax)
    if fmt is not None:
        cb.ax.yaxis.set_major_formatter(fmt)
    cb.ax.tick_params(labelsize=fontsize, length=2.5, pad=2)
    cb.set_label(label, fontsize=fontsize + 0.4, labelpad=2, color=rf.HEX_SLATE_DARK)
    return cb


def _load_2d_maps(all98: Any, t: dict[str, Any], lams: np.ndarray, idx: int) -> dict[str, Any]:
    """Extract 1.362 um 2D CIRC/4QPM maps and noisy VVC+IFS realizations."""
    tic = int(t["tic_id_num"])
    p98 = f"tic_{tic}"
    rho = float(t["rho_p_ld"])
    lam_c = float(lams[10])  # 1.362 um
    sc = LAM_REF_UM / lam_c
    r_ap = 1.5 / sc

    vch = int(all98[f"{p98}_vvc_charge"])
    vx, vy = rf.ifs_axis_coords(float(all98[f"{p98}_vvc_shift_x"]))
    vp = all98[f"{p98}_vvc_P"].astype(np.float64)
    vs = all98[f"{p98}_vvc_S"].astype(np.float64)
    vz = all98[f"{p98}_vvc_Z"].astype(np.float64)
    vez = all98[f"{p98}_vvc_EZ"].astype(np.float64)
    rates = all98[f"{p98}_vvc_rates"].astype(np.float64)

    t_exp_hr = float(t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"])
    t_exp_s = 3600.0 * t_exp_hr
    sim4 = rf.simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1.0e-4, t_exp_s, 1000 + idx)
    sim3 = rf.simulate_noisy_ifs_frame(vp, vs, vz, vez, rates, 1.0e-3, t_exp_s, 2000 + idx)
    vm = max(float(np.percentile(np.abs(sim4["resid"]), 99.5)), 1.0)

    return {
        "rho": rho,
        "sc": sc,
        "r_ap": r_ap,
        "cx_c": all98[f"{p98}_cpm_cx"],
        "cy_c": all98[f"{p98}_cpm_cy"],
        "c_star": all98[f"{p98}_cpm_star"],
        "c_plan": all98[f"{p98}_cpm_planet"],
        "c_tsky": all98[f"{p98}_cpm_tsky"],
        "cx_q": all98[f"{p98}_4qpm_cx"],
        "cy_q": all98[f"{p98}_4qpm_cy"],
        "q_star": all98[f"{p98}_4qpm_star"],
        "q_plan": all98[f"{p98}_4qpm_planet"],
        "q_tsky": all98[f"{p98}_4qpm_tsky"],
        "vch": vch,
        "vx": vx,
        "vy": vy,
        "t_exp_hr": t_exp_hr,
        "sim4": sim4,
        "sim3": sim3,
        "vm": vm,
    }


def _plot_star_cross(ax: Any, cx: np.ndarray, cy: np.ndarray) -> None:
    """Plot white '+' star marker at (0, 0) only when inside the ROI bounds."""
    if float(cx[0]) <= 0.0 <= float(cx[-1]) and float(cy[0]) <= 0.0 <= float(cy[-1]):
        ax.plot(0.0, 0.0, "+", color="white", ms=6.0, mew=1.2)


def _draw_circ_psf(ax: Any, m: dict[str, Any], title: str, show_y: bool = True) -> Any:
    """Plot CIRC/MEFS Dual-DM PSF at 1.362 um."""
    arr = np.maximum(m["c_star"] + 1.0e-4 * m["c_plan"], 1.0e-8)
    im = rf.plot_map_ij(ax, arr, m["cx_c"], m["cy_c"], cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    ax.add_patch(
        Circle((m["rho"], 0.0), m["r_ap"], fill=False, ec=rf.HEX_TEAL, ls="--", lw=1.3)
    )
    _plot_star_cross(ax, m["cx_c"], m["cy_c"])
    ax.set_xlim(float(m["cx_c"][0]), float(m["cx_c"][-1]))
    ax.set_ylim(float(m["cy_c"][0]), float(m["cy_c"][-1]))
    ax.set_title(title, fontsize=8.4, fontweight="bold", color=rf.HEX_TEAL, pad=4)
    ax.set_xlabel("x [$\\lambda_{1.65}/D$]", fontsize=7.6)
    if show_y:
        ax.set_ylabel("y [$\\lambda_{1.65}/D$]", fontsize=7.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=6.9)
    return im


def _draw_circ_tsky(ax: Any, m: dict[str, Any], title: str, show_y: bool = False) -> Any:
    """Plot CIRC/MEFS Sky Coupling T_w at 1.362 um."""
    arr = np.maximum(m["c_tsky"], 1.0e-6)
    im = rf.plot_map_ij(ax, arr, m["cx_c"], m["cy_c"], cmap="viridis", norm=LogNorm(1e-5, 1.0))
    ax.add_patch(
        Circle((m["rho"], 0.0), m["r_ap"], fill=False, ec=rf.HEX_TEAL, ls="--", lw=1.3)
    )
    _plot_star_cross(ax, m["cx_c"], m["cy_c"])
    ax.set_xlim(float(m["cx_c"][0]), float(m["cx_c"][-1]))
    ax.set_ylim(float(m["cy_c"][0]), float(m["cy_c"][-1]))
    ax.set_title(title, fontsize=8.4, fontweight="bold", color=rf.HEX_TEAL, pad=4)
    ax.set_xlabel("x [$\\lambda_{1.65}/D$]", fontsize=7.6)
    if show_y:
        ax.set_ylabel("y [$\\lambda_{1.65}/D$]", fontsize=7.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=6.9)
    return im


def _draw_4qpm_psf(ax: Any, m: dict[str, Any], title: str, show_y: bool = True) -> Any:
    """Plot Ideal 4QPM/MEFS PSF + T_w contours (shared PSF color scale)."""
    arr = np.maximum(m["q_star"] + 1.0e-4 * m["q_plan"], 1.0e-8)
    im = rf.plot_map_ij(ax, arr, m["cx_q"], m["cy_q"], cmap="inferno", norm=LogNorm(1e-7, 1e-2))
    ax.contour(
        m["cx_q"],
        m["cy_q"],
        m["q_tsky"].T,
        levels=[0.05, 0.25],
        colors="#93C5FD",
        linewidths=0.95,
    )
    xp_r = m["rho"] / math.sqrt(2.0)
    ax.add_patch(Circle((xp_r, xp_r), m["r_ap"], fill=False, ec=rf.HEX_BLUE, ls="--", lw=1.3))
    _plot_star_cross(ax, m["cx_q"], m["cy_q"])
    ax.set_xlim(float(m["cx_q"][0]), float(m["cx_q"][-1]))
    ax.set_ylim(float(m["cy_q"][0]), float(m["cy_q"][-1]))
    ax.set_title(title, fontsize=8.4, fontweight="bold", color=rf.HEX_BLUE, pad=4)
    ax.set_xlabel("x [$\\lambda_{1.65}/D$]", fontsize=7.6)
    if show_y:
        ax.set_ylabel("y [$\\lambda_{1.65}/D$]", fontsize=7.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=6.9)
    return im


def _draw_noisy_ifs(
    ax: Any,
    m: dict[str, Any],
    sim: dict[str, Any],
    title: str,
    title_col: str,
    show_y: bool = True,
) -> Any:
    """Plot background-subtracted simulated noisy VVC+IFS frame."""
    vm = m["vm"]
    im = rf.plot_map_ij(
        ax,
        sim["resid"],
        m["vx"],
        m["vy"],
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-vm, vmax=vm),
    )
    ax.plot(
        m["rho"] * m["sc"],
        0.0,
        "o",
        mfc="none",
        mec="#10B981",
        ms=8.5,
        mew=1.45,
    )
    ax.set_xlim(float(m["vx"][0]), float(m["vx"][-1]))
    ax.set_ylim(float(m["vy"][0]), float(m["vy"][-1]))
    ax.set_title(title, fontsize=8.2, fontweight="bold", color=title_col, pad=4)
    ax.set_xlabel("x [$\\lambda_c/D$]", fontsize=7.6)
    if show_y:
        ax.set_ylabel("y [$\\lambda_c/D$]", fontsize=7.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(labelsize=6.9)
    return im


# -----------------------------------------------------------------------------
# Candidate Frame Renderers (Exact 1920 x 1080)
# -----------------------------------------------------------------------------
def _render_cand_a(ctx: dict[str, Any], idx: int, out_path: Path) -> None:
    """Candidate A: 2-panel 98-star scatter + 3-panel spectroscopy dossier."""
    t = ctx["targets"][idx]
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=FIG_DPI, facecolor="white")
    _draw_chrome(fig, idx, t, "A", ctx["milestones"])

    # Top row: 2 scatter panels (d=1e-4 & d=1e-3)
    ax_s4 = fig.add_axes([0.056, 0.500, 0.422, 0.348])
    ax_s3 = fig.add_axes([0.548, 0.500, 0.426, 0.348])
    _draw_scatter_panel(
        ax_s4,
        ctx,
        idx,
        "1e-4",
        "All 98 Tiers A+B Targets: Band-Avg $t_{10}$ vs. Sep (d = 1e-4 e$^-$/pix/s)",
        show_legend=True,
        compact=False,
    )
    _draw_scatter_panel(
        ax_s3,
        ctx,
        idx,
        "1e-3",
        "All 98 Tiers A+B Targets: Band-Avg $t_{10}$ vs. Sep (d = 1e-3 e$^-$/pix/s)",
        show_legend=False,
        compact=False,
    )

    # Bottom row: 3 spectroscopic panels
    ax_sp = fig.add_axes([0.056, 0.088, 0.274, 0.312])
    ax_dk = fig.add_axes([0.392, 0.088, 0.274, 0.312])
    ax_bg = fig.add_axes([0.728, 0.088, 0.246, 0.312])

    _draw_spectrum_panel(
        ax_sp,
        t,
        ctx["lams"],
        f"(a) {t['hostname']}: R=500 Exposure Spectrum",
        compact=False,
    )
    _draw_dark_scaling_panel(
        ax_dk,
        t,
        "(b) Band-Avg Dark-Current Sensitivity",
        show_speedup_box=True,
    )
    _draw_budget_panel(
        ax_bg,
        t,
        None,
        "(c) 3-Way Noise Variance Budget (d=1e-3)",
        side_by_side_mean=False,
        compact=False,
    )

    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)


def _render_cand_b(ctx: dict[str, Any], idx: int, out_path: Path) -> None:
    """Candidate B: 98-star scatter + Telemetry card + 5 tight 2D maps."""
    t = ctx["targets"][idx]
    m = _load_2d_maps(ctx["all98"], t, ctx["lams"], idx)
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=FIG_DPI, facecolor="white")
    _draw_chrome(fig, idx, t, "B", ctx["milestones"])

    # Top row: 64% scatter (d=1e-4) + 31% Telemetry & Speedup Card
    ax_sc = fig.add_axes([0.054, 0.495, 0.605, 0.355])
    _draw_scatter_panel(
        ax_sc,
        ctx,
        idx,
        "1e-4",
        "All 98 Tiers A+B Targets: Full-Band Avg $t_{\\mathrm{SNR}=10}$ vs. Sep (d = 1e-4)",
        show_legend=True,
        compact=False,
    )
    ax_card = fig.add_axes([0.678, 0.495, 0.304, 0.355])
    _draw_telemetry_card(ax_card, t, idx, ctx["dm_rms_map"])

    # Bottom row: 5 tight 2D panels @ 1.362 um, ZERO repeated shared colorbars!
    # Panel 1 (CIRC PSF) & Panel 3 (4QPM PSF) share ONE PSF colorbar;
    # Panel 2 (CIRC T_w) has its own T_w colorbar;
    # Panel 4 & Panel 5 (Noisy VVC+IFS d=1e-4 & d=1e-3) share ONE colorbar on right.
    y0_2d = 0.092
    h_2d = 0.275
    ax1 = fig.add_axes([0.042, y0_2d, 0.154, h_2d])
    ax2 = fig.add_axes([0.246, y0_2d, 0.154, h_2d])
    ax3 = fig.add_axes([0.486, y0_2d, 0.136, h_2d])
    ax4 = fig.add_axes([0.666, y0_2d, 0.130, h_2d])
    ax5 = fig.add_axes([0.806, y0_2d, 0.130, h_2d])

    im1 = _draw_circ_psf(ax1, m, "(1) CIRC Dual-DM PSF (1.36$\\mu$m)", show_y=True)
    _attach_aligned_cbar(fig, ax1, im1, "PSF", pad=0.004, width=0.007)

    im2 = _draw_circ_tsky(ax2, m, "(2) CIRC Sky Coupling $T_w$", show_y=False)
    _attach_aligned_cbar(fig, ax2, im2, "$T_w$", pad=0.004, width=0.007)

    _draw_4qpm_psf(ax3, m, "(3) Ideal 4QPM PSF + $T_w$", show_y=True)

    _draw_noisy_ifs(
        ax4,
        m,
        m["sim4"],
        f"(4) VVC{m['vch']} d=1e-4 | SNR={m['sim4']['snr_real']:.1f}",
        rf.HEX_NAVY,
        show_y=True,
    )
    im5 = _draw_noisy_ifs(
        ax5,
        m,
        m["sim3"],
        f"(5) d=1e-3 (same T) | SNR={m['sim3']['snr_real']:.1f}",
        rf.HEX_CRIMSON,
        show_y=False,
    )
    _attach_aligned_cbar(
        fig,
        ax5,
        im5,
        "Bg-Sub [e$^-$]",
        pad=0.004,
        width=0.0075,
        fmt=FuncFormatter(_fmt_resid_tick),
    )

    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)


def _render_cand_c(ctx: dict[str, Any], idx: int, out_path: Path) -> None:
    """Candidate C: Scatter + Yield + Star-vs-Mean Budget + 2 wide spectra."""
    t = ctx["targets"][idx]
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=FIG_DPI, facecolor="white")
    _draw_chrome(fig, idx, t, "C", ctx["milestones"])

    # Top row: 3 survey-context panels with live target overlays
    ax_sc = fig.add_axes([0.052, 0.502, 0.298, 0.346])
    ax_yd = fig.add_axes([0.402, 0.502, 0.282, 0.346])
    ax_bg = fig.add_axes([0.736, 0.502, 0.244, 0.346])

    _draw_scatter_panel(
        ax_sc,
        ctx,
        idx,
        "1e-4",
        "98-Star Band-Avg $t_{10}$ (d = 1e-4)",
        show_legend=True,
        compact=True,
    )
    _draw_yield_panel(
        ax_yd,
        ctx,
        idx,
        "Tiers A+B Cumulative Yield (R=500 Avg)",
    )
    _draw_budget_panel(
        ax_bg,
        t,
        ctx["mean_budget_1e3"],
        "Noise Budget: Star vs. 98-Star Mean (d=1e-3)",
        side_by_side_mean=True,
        compact=True,
    )

    # Bottom row: 2 generous spectroscopy & dark-current scaling panels
    ax_sp = fig.add_axes([0.056, 0.088, 0.452, 0.314])
    ax_dk = fig.add_axes([0.568, 0.088, 0.412, 0.314])

    sp_ttl = f"{t['hostname']}: Broadband R=500 Spectrum $t_{{10}}(\\lambda)$ (1.0–1.8 $\\mu$m)"
    _draw_spectrum_panel(ax_sp, t, ctx["lams"], sp_ttl, compact=False)
    dk_ttl = f"{t['hostname']}: Dark-Current Scaling & Speedup (d = 0 to 1e-3 e$^-$/pix/s)"
    _draw_dark_scaling_panel(ax_dk, t, dk_ttl, show_speedup_box=True)

    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)


def _render_cand_d(ctx: dict[str, Any], idx: int, out_path: Path) -> None:
    """Candidate D: Complete All-in-One Mission Dashboard (Top 3 + Bottom 5)."""
    t = ctx["targets"][idx]
    m = _load_2d_maps(ctx["all98"], t, ctx["lams"], idx)
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=FIG_DPI, facecolor="white")
    _draw_chrome(fig, idx, t, "D", ctx["milestones"])

    # Top row: 3 mission-context panels
    ax_sc = fig.add_axes([0.050, 0.506, 0.302, 0.342])
    ax_yd = fig.add_axes([0.404, 0.506, 0.284, 0.342])
    ax_bg = fig.add_axes([0.740, 0.506, 0.240, 0.342])

    _draw_scatter_panel(
        ax_sc,
        ctx,
        idx,
        "1e-4",
        "98-Star Band-Avg $t_{10}$ (d = 1e-4)",
        show_legend=True,
        compact=True,
    )
    _draw_yield_panel(
        ax_yd,
        ctx,
        idx,
        "Cumulative Yield (Current Star Marked)",
    )
    _draw_budget_panel(
        ax_bg,
        t,
        None,
        "Current Star Noise Budget (d = 1e-3)",
        side_by_side_mean=False,
        compact=True,
    )

    # Bottom row: Spectrum + 4 crisp 2D maps (CIRC PSF, CIRC T_w, Noisy VVC x2)
    y0_b = 0.094
    h_b = 0.270
    ax_sp = fig.add_axes([0.056, 0.094, 0.200, 0.274])
    ax_c1 = fig.add_axes([0.300, y0_b, 0.136, h_b])
    ax_c2 = fig.add_axes([0.480, y0_b, 0.136, h_b])
    ax_v4 = fig.add_axes([0.700, y0_b, 0.118, h_b])
    ax_v3 = fig.add_axes([0.826, y0_b, 0.118, h_b])

    _draw_spectrum_panel(
        ax_sp,
        t,
        ctx["lams"],
        "R=500 Spectrum $t_{10}(\\lambda)$",
        compact=True,
    )

    im_c1 = _draw_circ_psf(ax_c1, m, "CIRC Dual-DM PSF", show_y=True)
    _attach_aligned_cbar(fig, ax_c1, im_c1, "PSF", pad=0.0035, width=0.0068, fontsize=6.3)

    im_c2 = _draw_circ_tsky(ax_c2, m, "CIRC Sky Coupling $T_w$", show_y=False)
    _attach_aligned_cbar(fig, ax_c2, im_c2, "$T_w$", pad=0.0035, width=0.0068, fontsize=6.3)

    _draw_noisy_ifs(
        ax_v4,
        m,
        m["sim4"],
        f"VVC{m['vch']} d=1e-4 | SNR={m['sim4']['snr_real']:.1f}",
        rf.HEX_NAVY,
        show_y=True,
    )
    im_v3 = _draw_noisy_ifs(
        ax_v3,
        m,
        m["sim3"],
        f"d=1e-3 (same T) | SNR={m['sim3']['snr_real']:.1f}",
        rf.HEX_CRIMSON,
        show_y=False,
    )
    _attach_aligned_cbar(
        fig,
        ax_v3,
        im_v3,
        "Bg-Sub [e$^-$]",
        pad=0.004,
        width=0.0068,
        fmt=FuncFormatter(_fmt_resid_tick),
        fontsize=6.3,
    )

    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)


_RENDERERS = {
    "A": _render_cand_a,
    "B": _render_cand_b,
    "C": _render_cand_c,
    "D": _render_cand_d,
}


def _render_frame_task(task: tuple[str, int, str]) -> int:
    """Worker entrypoint: render one (candidate, target_idx) PNG frame."""
    cand_key, idx, out_str = task
    _RENDERERS[cand_key](_WORKER_CTX, idx, Path(out_str))
    return idx


# -----------------------------------------------------------------------------
# FFmpeg MP4 & Adaptive 2-Pass Palette GIF Encoders
# -----------------------------------------------------------------------------
def _encode_mp4(ffmpeg: str, frame_dir: Path, out_mp4: Path) -> None:
    """Encode 98 HD 1920x1080 PNG frames into 2.0 fps H.264 MP4 (49.0 s)."""
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{MP4_FPS:.1f}",
        "-i",
        str(frame_dir / "frame_%03d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _encode_gif_2pass(
    ffmpeg: str,
    gif_dir: Path,
    out_gif: Path,
    max_colors: int,
    stats_mode: str,
    dither: str,
) -> float:
    """Run 2-pass ffmpeg palettegen/paletteuse GIF encode and return MB."""
    pal_path = gif_dir / "palette.png"
    vf_pal = (
        f"scale={GIF_W}:{GIF_H}:flags=lanczos,"
        f"palettegen=max_colors={max_colors}:stats_mode={stats_mode}"
    )
    cmd1 = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{GIF_FPS:.1f}",
        "-i",
        str(gif_dir / "gif_%03d.png"),
        "-vf",
        vf_pal,
        str(pal_path),
    ]
    subprocess.run(cmd1, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    lavfi = (
        f"scale={GIF_W}:{GIF_H}:flags=lanczos[x];"
        f"[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle"
    )
    cmd2 = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{GIF_FPS:.1f}",
        "-i",
        str(gif_dir / "gif_%03d.png"),
        "-i",
        str(pal_path),
        "-lavfi",
        lavfi,
        "-loop",
        "0",
        str(out_gif),
    ]
    subprocess.run(cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return out_gif.stat().st_size / (1024.0 * 1024.0)


def _build_preview_gif(ffmpeg: str, frame_dir: Path, out_gif: Path) -> tuple[float, int]:
    """Build 49-frame 768x432 3.5 fps GIF targeting 2.0-3.2 MB via 2-pass."""
    # 49 frames spanning 0..97 cleanly: every 2nd target + both wide stars #97 & #98
    gif_indices = list(range(0, 94, 2)) + [96, 97]
    assert len(gif_indices) == 49
    assert gif_indices[0] == 0 and gif_indices[-1] == 97

    gif_dir = frame_dir / "gif_subset"
    gif_dir.mkdir(parents=True, exist_ok=True)
    for k, src_idx in enumerate(gif_indices):
        src = frame_dir / f"frame_{src_idx:03d}.png"
        dst = gif_dir / f"gif_{k:03d}.png"
        os.symlink(src, dst)

    # Ordered quality profiles from richest -> most compact until <= 3.2 MB
    profiles = (
        (256, "full", "floyd_steinberg"),
        (256, "diff", "sierra2_4a"),
        (224, "diff", "bayer:bayer_scale=2"),
        (192, "diff", "bayer:bayer_scale=3"),
        (144, "diff", "bayer:bayer_scale=3"),
        (112, "diff", "bayer:bayer_scale=4"),
        (96, "diff", "bayer:bayer_scale=5"),
    )

    best_mb = 999.0
    for mc, smode, dith in profiles:
        mb = _encode_gif_2pass(ffmpeg, gif_dir, out_gif, mc, smode, dith)
        best_mb = mb
        if mb <= 3.15:
            break
    return best_mb, len(gif_indices)


def _render_candidate(
    cand_key: str,
    shared: dict[str, Any],
    ffmpeg: str,
    workers: int,
    verify_only: bool,
) -> dict[str, Any]:
    """Render frames, save verification snapshots, and encode MP4 + GIF."""
    t0 = time.perf_counter()
    spec = CANDIDATES[cand_key]
    n_tot = len(shared["targets"])

    if verify_only:
        sample_ids = (0, 49, 97)
        tasks = [
            (cand_key, idx, str(PANEL_DIR / f"verify_cand{cand_key}_f{idx + 1}.png"))
            for idx in sample_ids
        ]
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_init_worker,
            initargs=(shared,),
        ) as ex:
            list(ex.map(_render_frame_task, tasks))
        return {
            "cand": cand_key,
            "mode": "verify_only",
            "elapsed_s": time.perf_counter() - t0,
        }

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hwo_sweep_cand{cand_key}_"))
    try:
        tasks = [
            (cand_key, idx, str(tmp_dir / f"frame_{idx:03d}.png"))
            for idx in range(n_tot)
        ]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(shared,),
        ) as ex:
            list(ex.map(_render_frame_task, tasks))

        # Preserve verification frames (#01 inner, #50 mid, #98 wide)
        for snap_idx in (0, 49, 97):
            shutil.copy2(
                tmp_dir / f"frame_{snap_idx:03d}.png",
                PANEL_DIR / f"verify_cand{cand_key}_f{snap_idx + 1}.png",
            )

        out_mp4 = VIDEO_DIR / spec["mp4"]
        out_gif = FIG_DIR / spec["gif"]
        _encode_mp4(ffmpeg, tmp_dir, out_mp4)
        gif_mb, gif_frames = _build_preview_gif(ffmpeg, tmp_dir, out_gif)
        mp4_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "cand": cand_key,
        "mp4_path": str(out_mp4),
        "mp4_mb": mp4_mb,
        "mp4_frames": n_tot,
        "mp4_dur_s": n_tot / MP4_FPS,
        "gif_path": str(out_gif),
        "gif_mb": gif_mb,
        "gif_frames": gif_frames,
        "gif_dur_s": gif_frames / GIF_FPS,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    """CLI entrypoint for rendering candidate target-sweep videos & GIFs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        default="A,B,C,D",
        help="Comma-separated candidate keys to render (default: A,B,C,D)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Parallel worker count for frame rendering (default: 32)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Render only sample verification PNGs (f1, f50, f98) per candidate",
    )
    args = parser.parse_args()

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    shared = _build_shared_context()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    keys = [k.strip().upper() for k in args.candidates.split(",") if k.strip()]

    t_first = shared["targets"][0]
    t_last = shared["targets"][-1]
    print(
        f"Loaded {len(shared['targets'])} targets sorted by rho_p_ld: "
        f"#01 {t_first['hostname']} ({t_first['rho_p_ld']:.2f} l/D) -> "
        f"#98 {t_last['hostname']} ({t_last['rho_p_ld']:.2f} l/D)"
    )

    results = []
    for key in keys:
        info = _render_candidate(key, shared, ffmpeg, args.workers, args.verify_only)
        results.append(info)
        if args.verify_only:
            print(f"[Cand {key}] Verification PNGs rendered in {info['elapsed_s']:.1f}s")
        else:
            print(
                f"[Cand {key}] MP4: {info['mp4_mb']:.2f} MB "
                f"({info['mp4_frames']}f, {info['mp4_dur_s']:.1f}s) | "
                f"GIF: {info['gif_mb']:.2f} MB "
                f"({info['gif_frames']}f, {info['gif_dur_s']:.1f}s) "
                f"[{info['elapsed_s']:.1f}s]"
            )

    print(f"Done in {time.perf_counter() - t_start:.1f}s total.")


if __name__ == "__main__":
    main()
