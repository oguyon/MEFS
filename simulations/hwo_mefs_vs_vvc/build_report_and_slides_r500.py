#!/usr/bin/env python3
"""Build comparison tables, figures, report, and slides for R=500 Tiers A+B.

Reads validated outputs from output_r500_ab/ (and output/hwo_tier_a_comparison.json
for R=500 vs R=100 Tier A comparison) and produces:
- output_r500_ab/hwo_tier_ab_r500_comparison.csv
- output_r500_ab/hwo_tier_ab_r500_comparison.json
- output_r500_ab/figures/fig1..fig6.png (250 DPI)
- output_r500_ab/HWO_TierAB_R500_MEFS_vs_VVC_1p65um.pptx (10 slides, HWO26)
- output_r500_ab/HWO_TierAB_R500_MEFS_vs_VVC_1p65um.pdf (10-page 16:9 deck)
- output_r500_ab/slide_previews/slide_01..10.png (180 DPI)
- output_r500_ab/HWO_TierAB_R500_MEFS_vs_VVC_Report.md (<= 100 chars/line)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import textwrap
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
import matplotlib.image as mpimg
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import coronagraph_models as cm  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output_r500_ab"
FIG_DIR = OUT_DIR / "figures"
PREVIEW_DIR = OUT_DIR / "slide_previews"

CATALOG_JSON = OUT_DIR / "hwo_tier_ab_r500_catalog.json"
VERIF_JSON = OUT_DIR / "physics_verification_r500.json"
MEFS_JSON = OUT_DIR / "results_4qpm_mefs_r500.json"
VVC_JSON = OUT_DIR / "results_vvc_ifs_r500.json"
SHOWCASE_MEFS_NPZ = OUT_DIR / "showcase_mefs_r500_maps.npz"
SHOWCASE_VVC_NPZ = OUT_DIR / "showcase_vvc_r500_maps.npz"
R100_COMP_JSON = SCRIPT_DIR / "output" / "hwo_tier_a_comparison.json"

OUT_COMP_CSV = OUT_DIR / "hwo_tier_ab_r500_comparison.csv"
OUT_COMP_JSON = OUT_DIR / "hwo_tier_ab_r500_comparison.json"
OUT_REPORT_MD = OUT_DIR / "HWO_TierAB_R500_MEFS_vs_VVC_Report.md"
OUT_PPTX = OUT_DIR / "HWO_TierAB_R500_MEFS_vs_VVC_1p65um.pptx"
OUT_PDF = OUT_DIR / "HWO_TierAB_R500_MEFS_vs_VVC_1p65um.pdf"

DARK_KEYS: tuple[str, ...] = ("0", "1e-5", "1e-4", "1e-3")
DARK_TAG: dict[str, str] = {
    "0": "d0",
    "1e-5": "d1e5",
    "1e-4": "d1e4",
    "1e-3": "d1e3",
}
DARK_VALS: dict[str, float] = {
    "0": 0.0,
    "1e-5": 1.0e-5,
    "1e-4": 1.0e-4,
    "1e-3": 1.0e-3,
}
DARK_LABELS: dict[str, str] = {
    "0": "d = 0",
    "1e-5": "d = 10⁻⁵",
    "1e-4": "d = 10⁻⁴",
    "1e-3": "d = 10⁻³",
}
T_CAPS: tuple[int, ...] = (
    1, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 3000, 10000
)

SHOWCASE_TICS: tuple[int, ...] = (166646191, 101641846, 38511251, 471011145)
SHOWCASE_SHORT: dict[int, str] = {
    166646191: "Lalande 21185",
    101641846: "61 UMa",
    38511251: "Rana",
    471011145: "Rigil Kentaurus",
}
TOLIMAN_TIC = 471011144

# HWO26 Visual Palette
HEX_NAVY = "#1B365D"
HEX_BLUE = "#2563EB"
HEX_CRIMSON = "#C83E2B"
HEX_TEAL = "#0F766E"
HEX_AMBER = "#D97706"
HEX_PURPLE = "#7C3AED"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_MUTED = "#64748B"
HEX_BORDER_GRAY = "#CBD5E1"
HEX_BG_SLATE = "#F8FAFC"
HEX_BG_BLUE = "#EFF6FF"
HEX_BORDER_BLUE = "#93C5FD"
HEX_BG_RED = "#FEF2F2"
HEX_BORDER_RED = "#FCA5A5"
HEX_BG_TEAL = "#F0FDFA"
HEX_BORDER_TEAL = "#5EEAD4"
HEX_BG_AMBER = "#FFFBEB"
HEX_BORDER_AMBER = "#FCD34D"
HEX_WHITE = "#FFFFFF"

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500
TOTAL_SLIDES = 10
FONT_PPTX = "Calibri"
FONT_MPL = "DejaVu Sans"
FOOTER_LEFT = (
    "HWO Tiers A+B Trade Study (1.65 μm, R = 500, D = 6 m)  |  "
    "4QPM + MEFS vs. Vortex + IFS"
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_MPL, "Arial", "Helvetica"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.labelcolor": "#1E293B",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _assert_safe_unicode(text: str, context: str) -> None:
    """Reject U+209B and Phonetic Extension subscripts unsupported in Calibri."""
    for ch in text:
        cp = ord(ch)
        if cp == 0x209B or (0x2090 <= cp <= 0x209F) or (0x1D00 <= cp <= 0x1DBF):
            raise ValueError(
                f"Forbidden glyph {ch!r} (U+{cp:04X}) in {context}"
            )


def _hex_to_rgb(hex_col: str) -> RGBColor:
    """Convert '#RRGGBB' string to python-pptx RGBColor."""
    h = hex_col.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    """Return min, q25, median, q75, max, and total for a finite 1D array."""
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values encountered in _quantiles")
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "min": float(np.min(arr)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "max": float(np.max(arr)),
        "total": float(np.sum(arr)),
    }


def _speedup_quantiles(
    t_num: np.ndarray,
    t_den: np.ndarray,
) -> dict[str, float]:
    """Return ratio quantiles and total_time_ratio = sum(t_num)/sum(t_den)."""
    ratios = t_num / t_den
    if not np.all(np.isfinite(ratios)):
        raise ValueError("Non-finite ratios encountered in _speedup_quantiles")
    q25, med, q75 = np.quantile(ratios, [0.25, 0.50, 0.75])
    return {
        "min": float(np.min(ratios)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "max": float(np.max(ratios)),
        "total_time_ratio": float(np.sum(t_num) / np.sum(t_den)),
    }


_SUP_TRANS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _fmt_sci_unicode(val: float, digits: int = 2) -> str:
    """Format a float in compact Unicode scientific notation."""
    mant, exp_s = f"{val:.{digits}e}".split("e")
    return f"{mant}×10{str(int(exp_s)).translate(_SUP_TRANS)}"


def _fmt_hr_compact(val: float) -> str:
    """Format exposure hours compactly for dense slides and badges."""
    if val >= 100000.0:
        return f"{val / 1000.0:.0f}k"
    if val >= 10000.0:
        return f"{val / 1000.0:.1f}k"
    if val >= 1000.0:
        return f"{val:,.0f}"
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 10.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


# -----------------------------------------------------------------------------
# 1. Master Comparison Table, Stratified Stats & R=500 vs R=100 Builder
# -----------------------------------------------------------------------------
def _compute_tier_aggregates(
    subset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute full dark-current aggregate statistics for a target subset."""
    arch_keys = (
        ("4qpm_mefs_opt", "t_mefs_opt_hr"),
        ("4qpm_mefs_1e9", "t_mefs_1e9_hr"),
        ("4qpm_mefs_naive", "t_mefs_naive_hr"),
        ("vvc4_ifs", "t_vvc4_hr"),
        ("vvc6_ifs", "t_vvc6_hr"),
        ("best_vvc_ifs", "t_best_vvc_hr"),
        ("vvc4_ifs_rl096", "t_vvc4_rl096_hr"),
        ("vvc6_ifs_rl096", "t_vvc6_rl096_hr"),
        ("best_vvc_ifs_rl096", "t_best_vvc_rl096_hr"),
    )

    agg: dict[str, Any] = {}
    for dk in DARK_KEYS:
        t_arrays = {
            name: np.array(
                [t["dark_currents"][dk][field] for t in subset],
                dtype=np.float64,
            )
            for name, field in arch_keys
        }
        t_stats = {name: _quantiles(arr) for name, arr in t_arrays.items()}

        t_mefs = t_arrays["4qpm_mefs_opt"]
        speedups = {
            "vs_vvc4": _speedup_quantiles(t_arrays["vvc4_ifs"], t_mefs),
            "vs_vvc6": _speedup_quantiles(t_arrays["vvc6_ifs"], t_mefs),
            "vs_best_vvc": _speedup_quantiles(
                t_arrays["best_vvc_ifs"], t_mefs
            ),
        }

        n_v4 = sum(
            1
            for t in subset
            if t["dark_currents"][dk]["best_vvc_arch"] == "VVC4"
        )
        n_v6 = len(subset) - n_v4
        yield_counts = {
            name: {str(tc): int(np.sum(arr <= tc)) for tc in T_CAPS}
            for name, arr in t_arrays.items()
        }

        neff_stats = {
            fld: _quantiles(
                np.array(
                    [t["dark_currents"][dk][fld] for t in subset],
                    dtype=np.float64,
                )
            )
            for fld in (
                "vvc4_n_eff_lenslets",
                "vvc4_n_eff_pixels",
                "vvc6_n_eff_lenslets",
                "vvc6_n_eff_pixels",
            )
        }

        thru_stats = {
            fld: _quantiles(
                np.array(
                    [t["dark_currents"][dk][fld] for t in subset],
                    dtype=np.float64,
                )
            )
            for fld in (
                "mefs_opt_eta_p",
                "mefs_opt_eta_star",
                "mefs_opt_raw_contrast",
                "vvc4_eta_p_in_fov",
                "vvc6_eta_p_in_fov",
            )
        }

        var_medians: dict[str, dict[str, float]] = {}
        for prefix in ("mefs_opt", "vvc4", "vvc6"):
            var_medians[prefix] = {}
            for comp_k in ("planet", "star", "zodi", "ez3z", "dark"):
                vals = np.array(
                    [
                        t["dark_currents"][dk][f"{prefix}_frac_{comp_k}"]
                        for t in subset
                    ],
                    dtype=np.float64,
                )
                var_medians[prefix][comp_k] = float(np.median(vals))

        rl096_ratios = {
            "vvc4": _speedup_quantiles(
                t_arrays["vvc4_ifs_rl096"], t_arrays["vvc4_ifs"]
            ),
            "vvc6": _speedup_quantiles(
                t_arrays["vvc6_ifs_rl096"], t_arrays["vvc6_ifs"]
            ),
            "best_vvc": _speedup_quantiles(
                t_arrays["best_vvc_ifs_rl096"], t_arrays["best_vvc_ifs"]
            ),
        }
        strategy_ratios = {
            "fixed_1e9_over_opt": _speedup_quantiles(
                t_arrays["4qpm_mefs_1e9"], t_mefs
            ),
            "naive_over_opt": _speedup_quantiles(
                t_arrays["4qpm_mefs_naive"], t_mefs
            ),
        }

        agg[dk] = {
            "dark_eps_pix": DARK_VALS[dk],
            "n_targets": len(subset),
            "t_snr10_hr": t_stats,
            "speedups": speedups,
            "best_vvc_counts": {"VVC4": n_v4, "VVC6": n_v6},
            "yield_counts": yield_counts,
            "neff": neff_stats,
            "throughput": thru_stats,
            "variance_medians": var_medians,
            "lyot_0p96_ratio": rl096_ratios,
            "strategy_ratio": strategy_ratios,
        }
    return agg


def build_comparison_data() -> dict[str, Any]:
    """Merge catalog, MEFS, VVC, and R=100 data; write CSV and JSON."""
    with CATALOG_JSON.open("r", encoding="utf-8") as fp:
        cat_data = json.load(fp)
    with VERIF_JSON.open("r", encoding="utf-8") as fp:
        verif_data = json.load(fp)
    with MEFS_JSON.open("r", encoding="utf-8") as fp:
        mefs_data = json.load(fp)
    with VVC_JSON.open("r", encoding="utf-8") as fp:
        vvc_data = json.load(fp)
    with R100_COMP_JSON.open("r", encoding="utf-8") as fp:
        r100_data = json.load(fp)

    cat_targets = cat_data["targets"]
    mefs_by_tic = {int(k): v for k, v in mefs_data["targets"].items()}
    vvc_by_tic = {int(t["tic_id_num"]): t for t in vvc_data["targets"]}
    vvc96_by_tic = {
        int(t["tic_id_num"]): t
        for t in vvc_data["lyot_0p96_sensitivity"]["targets"]
    }
    r100_by_tic = {int(t["tic_id_num"]): t for t in r100_data["targets"]}

    if len(cat_targets) != 98:
        raise AssertionError(f"Expected 98 targets, got {len(cat_targets)}")
    if len({int(t["tic_id_num"]) for t in cat_targets}) != 98:
        raise AssertionError("Duplicate tic_id_num in catalog")
    if len({t["hd_name"] for t in cat_targets}) != 98:
        raise AssertionError("Duplicate hd_name in catalog")

    merged_targets: list[dict[str, Any]] = []
    for rank_sep, ct in enumerate(cat_targets, start=1):
        tic = int(ct["tic_id_num"])
        mt = mefs_by_tic[tic]
        vt = vvc_by_tic[tic]
        vt96 = vvc96_by_tic[tic]
        tier = str(ct["target_group"])
        if tier not in ("A", "B"):
            raise AssertionError(f"Invalid target_group {tier} for {tic}")
        if mt["hd_name"] != ct["hd_name"] or vt["hd_name"] != ct["hd_name"]:
            raise AssertionError(f"HD mismatch for TIC {tic}")

        r100_t = r100_by_tic.get(tic)
        if tier == "A" and r100_t is None:
            raise AssertionError(f"Tier A target {tic} missing in R=100")

        dc_out: dict[str, Any] = {}
        for dk in DARK_KEYS:
            mo = mt["dark_currents"][dk]["snr_optimal"]
            mf = mt["dark_currents"][dk]["fixed_1e9"]
            mn = mt["dark_currents"][dk]["naive"]
            v4 = vt["VVC4"][dk]
            v6 = vt["VVC6"][dk]
            v4_96 = vt96["VVC4"][dk]
            v6_96 = vt96["VVC6"][dk]

            t_mo = float(mo["t_snr10_hr"])
            t_mf = float(mf["t_snr10_hr"])
            t_mn = float(mn["t_snr10_hr"])
            t_v4 = float(v4["t_snr10_hr"])
            t_v6 = float(v6["t_snr10_hr"])
            t_bv = min(t_v4, t_v6)
            best_vvc = "VVC4" if t_v4 <= t_v6 else "VVC6"

            t_v4_96 = float(v4_96["t_snr10_hr"])
            t_v6_96 = float(v6_96["t_snr10_hr"])
            t_bv_96 = min(t_v4_96, t_v6_96)

            if r100_t is not None:
                r100_dc = r100_t["dark_currents"][dk]
                rat_m: float | None = t_mo / float(r100_dc["t_mefs_opt_hr"])
                rat_4: float | None = t_v4 / float(r100_dc["t_vvc4_hr"])
                rat_6: float | None = t_v6 / float(r100_dc["t_vvc6_hr"])
                rat_b: float | None = t_bv / float(r100_dc["t_best_vvc_hr"])
            else:
                rat_m = rat_4 = rat_6 = rat_b = None

            dc_out[dk] = {
                "dark_eps_pix": DARK_VALS[dk],
                "t_mefs_opt_hr": t_mo,
                "t_mefs_1e9_hr": t_mf,
                "t_mefs_naive_hr": t_mn,
                "t_vvc4_hr": t_v4,
                "t_vvc6_hr": t_v6,
                "t_best_vvc_hr": t_bv,
                "best_vvc_arch": best_vvc,
                "t_vvc4_rl096_hr": t_v4_96,
                "t_vvc6_rl096_hr": t_v6_96,
                "t_best_vvc_rl096_hr": t_bv_96,
                "rl096_ratio_vvc4": t_v4_96 / t_v4,
                "rl096_ratio_vvc6": t_v6_96 / t_v6,
                "speedup_vs_vvc4": t_v4 / t_mo,
                "speedup_vs_vvc6": t_v6 / t_mo,
                "speedup_vs_best_vvc": t_bv / t_mo,
                "r500_over_r100_mefs": rat_m,
                "r500_over_r100_vvc4": rat_4,
                "r500_over_r100_vvc6": rat_6,
                "r500_over_r100_best_vvc": rat_b,
                "mefs_opt_eta_p": float(mo["eta_p"]),
                "mefs_opt_eta_star": float(mo["eta_star"]),
                "mefs_opt_raw_contrast": float(mo["raw_contrast"]),
                "mefs_opt_omega_zodi": float(mo["omega_zodi"]),
                "mefs_opt_omega_ez_1z": float(mo["omega_ez_1z"]),
                "mefs_1e9_eta_p": float(mf["eta_p"]),
                "mefs_1e9_eta_star": float(mf["eta_star"]),
                "mefs_naive_eta_p": float(mn["eta_p"]),
                "mefs_naive_eta_star": float(mn["eta_star"]),
                "vvc4_eta_p_coro": float(v4["eta_p_coro"]),
                "vvc4_eta_p_in_fov": float(v4["eta_p_in_fov"]),
                "vvc4_star_leak_total": float(v4["star_leak_total"]),
                "vvc4_star_leak_in_fov": float(v4["star_leak_in_fov"]),
                "vvc6_eta_p_coro": float(v6["eta_p_coro"]),
                "vvc6_eta_p_in_fov": float(v6["eta_p_in_fov"]),
                "vvc6_star_leak_total": float(v6["star_leak_total"]),
                "vvc6_star_leak_in_fov": float(v6["star_leak_in_fov"]),
                "mefs_n_eff_lenslets": 1.0,
                "mefs_n_eff_pixels": 1.0,
                "vvc4_n_eff_lenslets": float(v4["n_eff_lenslets"]),
                "vvc4_n_eff_pixels": float(v4["n_eff_pixels"]),
                "vvc6_n_eff_lenslets": float(v6["n_eff_lenslets"]),
                "vvc6_n_eff_pixels": float(v6["n_eff_pixels"]),
                "mefs_opt_frac_planet": float(mo["frac_planet"]),
                "mefs_opt_frac_star": float(mo["frac_star"]),
                "mefs_opt_frac_zodi": float(mo["frac_zodi"]),
                "mefs_opt_frac_ez3z": float(mo["frac_ez3z"]),
                "mefs_opt_frac_dark": float(mo["frac_dark"]),
                "vvc4_frac_planet": float(v4["frac_planet"]),
                "vvc4_frac_star": float(v4["frac_star"]),
                "vvc4_frac_zodi": float(v4["frac_zodi"]),
                "vvc4_frac_ez3z": float(v4["frac_ez3z"]),
                "vvc4_frac_dark": float(v4["frac_dark"]),
                "vvc6_frac_planet": float(v6["frac_planet"]),
                "vvc6_frac_star": float(v6["frac_star"]),
                "vvc6_frac_zodi": float(v6["frac_zodi"]),
                "vvc6_frac_ez3z": float(v6["frac_ez3z"]),
                "vvc6_frac_dark": float(v6["frac_dark"]),
            }

        merged_targets.append(
            {
                "rank_angsep": rank_sep,
                "tic_id": ct["tic_id"],
                "tic_id_num": tic,
                "hip_name": ct["hip_name"],
                "hd_name": ct["hd_name"],
                "hr_name": ct["hr_name"],
                "gj_name": ct["gj_name"],
                "hostname": ct["hostname"],
                "target_group": tier,
                "st_spectype": ct["st_spectype"],
                "sy_dist": float(ct["sy_dist"]),
                "sy_vmag": float(ct["sy_vmag"]),
                "hmag": float(ct["hmag"]),
                "hmag_source": ct["hmag_source"],
                "st_teff": float(ct["st_teff"]),
                "st_eei_orbsep": float(ct["st_eei_orbsep"]),
                "st_eei_angsep": float(ct["st_eei_angsep"]),
                "rho_p_ld": float(ct["rho_p_ld"]),
                "r_star_ld": float(ct["r_star_ld"]),
                "c_planet": float(ct["c_planet"]),
                "abs_ecl_lat_deg": float(ct["abs_ecl_lat_deg"]),
                "mu_h_zodi": float(ct["mu_h_zodi"]),
                "f_star_eps": float(ct["f_star_eps"]),
                "f_planet_eps": float(ct["f_planet_eps"]),
                "i_zodi_ld2_eps": float(ct["i_zodi_ld2_eps"]),
                "i_ez3z_ld2_eps": float(ct["i_ez3z_ld2_eps"]),
                "engine": str(mt["stage1_4qpm"]["engine"]),
                "shift_x_ld": float(vt["shift_x_ld"]),
                "vvc_nmax": int(vt["Nmax"]),
                "stage1_4qpm": mt["stage1_4qpm"],
                "dark_currents": dc_out,
            }
        )

    targets_a = [t for t in merged_targets if t["target_group"] == "A"]
    targets_b = [t for t in merged_targets if t["target_group"] == "B"]
    agg_tiers = {
        "AB": _compute_tier_aggregates(merged_targets),
        "A": _compute_tier_aggregates(targets_a),
        "B": _compute_tier_aggregates(targets_b),
    }

    # R=500 vs R=100 comparison across the 47 Tier A targets
    r500_vs_r100: dict[str, Any] = {}
    for dk in DARK_KEYS:
        ratios_map: dict[str, dict[str, float]] = {}
        for arch_key, f500, f100 in (
            ("4qpm_mefs_opt", "t_mefs_opt_hr", "t_mefs_opt_hr"),
            ("vvc4_ifs", "t_vvc4_hr", "t_vvc4_hr"),
            ("vvc6_ifs", "t_vvc6_hr", "t_vvc6_hr"),
            ("best_vvc_ifs", "t_best_vvc_hr", "t_best_vvc_hr"),
        ):
            t500 = np.array(
                [t["dark_currents"][dk][f500] for t in targets_a],
                dtype=np.float64,
            )
            t100 = np.array(
                [
                    r100_by_tic[t["tic_id_num"]]["dark_currents"][dk][f100]
                    for t in targets_a
                ],
                dtype=np.float64,
            )
            ratios_map[arch_key] = _speedup_quantiles(t500, t100)

        sp_r100 = r100_data["aggregate_stats"][dk]["speedups"]
        sp_r500 = agg_tiers["A"][dk]["speedups"]
        r500_vs_r100[dk] = {
            "n_targets": len(targets_a),
            "t_r500_over_r100": ratios_map,
            "r100_tier_a_speedups": {
                "vs_best_vvc": sp_r100["vs_best_vvc"],
                "vs_vvc6": sp_r100["vs_vvc6"],
            },
            "r500_tier_a_speedups": {
                "vs_best_vvc": sp_r500["vs_best_vvc"],
                "vs_vvc6": sp_r500["vs_vvc6"],
            },
            "speedup_amplification": {
                "vs_best_vvc_med": (
                    sp_r500["vs_best_vvc"]["median"]
                    / sp_r100["vs_best_vvc"]["median"]
                ),
                "vs_vvc6_med": (
                    sp_r500["vs_vvc6"]["median"] / sp_r100["vs_vvc6"]["median"]
                ),
            },
        }

    comp_payload = {
        "metadata": {
            "n_targets": len(merged_targets),
            "n_targets_by_tier": {"A": len(targets_a), "B": len(targets_b)},
            "dark_current_keys": list(DARK_KEYS),
            "dark_current_vals": DARK_VALS,
            "t_caps_hr": list(T_CAPS),
            "catalog_constants": cat_data["constants"],
            "showcase_tics": list(SHOWCASE_TICS),
            "verification_passed": bool(verif_data["all_passed"]),
            "r100_comparison_n_targets": len(targets_a),
        },
        "physics_verification": verif_data,
        "aggregate_stats": agg_tiers,
        "r500_vs_r100_tier_a": r500_vs_r100,
        "targets": merged_targets,
    }

    OUT_COMP_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_COMP_JSON.open("w", encoding="utf-8") as fp:
        json.dump(comp_payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    base_cols = [
        "rank_angsep",
        "tic_id",
        "tic_id_num",
        "hip_name",
        "hd_name",
        "hr_name",
        "gj_name",
        "hostname",
        "target_group",
        "st_spectype",
        "sy_dist",
        "sy_vmag",
        "hmag",
        "hmag_source",
        "st_teff",
        "st_eei_orbsep",
        "st_eei_angsep",
        "rho_p_ld",
        "r_star_ld",
        "c_planet",
        "abs_ecl_lat_deg",
        "mu_h_zodi",
        "f_star_eps",
        "f_planet_eps",
        "i_zodi_ld2_eps",
        "i_ez3z_ld2_eps",
        "engine",
        "shift_x_ld",
        "vvc_nmax",
    ]
    stage1_cols = [
        "eta_p_4qpm_total",
        "eta_p_in_ap",
        "star_leak_4qpm_total",
        "star_leak_in_ap",
    ]
    per_dark_fields = [
        "t_mefs_opt_hr",
        "t_mefs_1e9_hr",
        "t_mefs_naive_hr",
        "t_vvc4_hr",
        "t_vvc6_hr",
        "t_best_vvc_hr",
        "best_vvc_arch",
        "t_vvc4_rl096_hr",
        "t_vvc6_rl096_hr",
        "t_best_vvc_rl096_hr",
        "rl096_ratio_vvc4",
        "rl096_ratio_vvc6",
        "speedup_vs_vvc4",
        "speedup_vs_vvc6",
        "speedup_vs_best_vvc",
        "r500_over_r100_mefs",
        "r500_over_r100_vvc4",
        "r500_over_r100_vvc6",
        "r500_over_r100_best_vvc",
        "mefs_opt_eta_p",
        "mefs_opt_eta_star",
        "mefs_opt_raw_contrast",
        "mefs_opt_omega_zodi",
        "mefs_opt_omega_ez_1z",
        "vvc4_eta_p_coro",
        "vvc4_eta_p_in_fov",
        "vvc6_eta_p_coro",
        "vvc6_eta_p_in_fov",
        "mefs_n_eff_pixels",
        "vvc4_n_eff_lenslets",
        "vvc4_n_eff_pixels",
        "vvc6_n_eff_lenslets",
        "vvc6_n_eff_pixels",
        "mefs_opt_frac_planet",
        "mefs_opt_frac_star",
        "mefs_opt_frac_zodi",
        "mefs_opt_frac_ez3z",
        "mefs_opt_frac_dark",
        "vvc4_frac_planet",
        "vvc4_frac_star",
        "vvc4_frac_zodi",
        "vvc4_frac_ez3z",
        "vvc4_frac_dark",
        "vvc6_frac_planet",
        "vvc6_frac_star",
        "vvc6_frac_zodi",
        "vvc6_frac_ez3z",
        "vvc6_frac_dark",
    ]
    csv_headers = base_cols + stage1_cols
    for dk in DARK_KEYS:
        tag = DARK_TAG[dk]
        for fld in per_dark_fields:
            csv_headers.append(f"{fld}_{tag}")

    with OUT_COMP_CSV.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_headers)
        writer.writeheader()
        for t in merged_targets:
            row: dict[str, Any] = {col: t[col] for col in base_cols}
            for sc in stage1_cols:
                row[sc] = t["stage1_4qpm"][sc]
            for dk in DARK_KEYS:
                tag = DARK_TAG[dk]
                dc = t["dark_currents"][dk]
                for fld in per_dark_fields:
                    val = dc[fld]
                    if val is None:
                        row[f"{fld}_{tag}"] = ""
                    elif isinstance(val, float) and not math.isfinite(val):
                        raise ValueError(
                            f"Non-finite CSV cell {t['hd_name']} {fld}_{tag}"
                        )
                    else:
                        row[f"{fld}_{tag}"] = val
            writer.writerow(row)

    return comp_payload


# -----------------------------------------------------------------------------
# 2. Analytical Curves & 6 Publication-Quality Figures (250 DPI)
# -----------------------------------------------------------------------------
def _eval_vvc_fov_shifted(
    src_eng: cm.VvcIfsEngine,
    rho: float,
    shift_x: float,
) -> float:
    """Fast shifted-ROI VVC planet throughput inside 15x15 l/D IFS FoV."""
    gx_s = src_eng.gx - src_eng.shift_x + shift_x
    gy_s = src_eng.gy - src_eng.shift_y
    q_s = np.hypot(gx_s, gy_s).ravel()
    psi_s = np.arctan2(gy_s, gx_s).ravel()
    vals = src_eng._eval_psf_from_splines(rho, q_s, psi_s).reshape(gx_s.shape)
    return float(src_eng._integrate_lenslets(vals).sum())


def _compute_analytical_curves(
    comp: dict[str, Any],
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Compute smooth throughput and star-leak curves up to 20 l/D."""
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    rho_grid = np.geomspace(0.70, 20.0, 92)
    rho_mefs = np.concatenate(
        [
            np.linspace(0.70, 4.20, 20),
            np.geomspace(4.50, 20.0, 11),
        ]
    )
    r_grid = np.geomspace(0.0045, 0.095, 44)

    fqpm = cm.FqpmSlepianEngine()
    fqpm_w = cm.FqpmWideEngine()
    eng4 = cm.VvcIfsEngine(charge=4, R_L=1.0, build_exozodi_bank=False)
    eng6 = cm.VvcIfsEngine(charge=6, R_L=1.0, build_exozodi_bank=False)
    eng4_w = cm.VvcIfsEngine(
        charge=4, R_L=1.0, Nmax=124, shift_x=20.0, build_exozodi_bank=False
    )
    eng6_w = cm.VvcIfsEngine(
        charge=6, R_L=1.0, Nmax=124, shift_x=20.0, build_exozodi_bank=False
    )

    targets = comp["targets"]
    r_star_med = float(np.median([t["r_star_ld"] for t in targets]))
    f_star_med = float(np.median([t["f_star_eps"] for t in targets]))
    f_p_med = float(np.median([t["f_planet_eps"] for t in targets]))
    iz_med = float(np.median([t["i_zodi_ld2_eps"] for t in targets]))
    iez_med = float(np.median([t["i_ez3z_ld2_eps"] for t in targets]))

    fqpm_tot = np.zeros_like(rho_grid)
    vvc4_coro = np.zeros_like(rho_grid)
    vvc4_fov = np.zeros_like(rho_grid)
    vvc6_coro = np.zeros_like(rho_grid)
    vvc6_fov = np.zeros_like(rho_grid)

    for idx, rho in enumerate(rho_grid):
        r_f = float(rho)
        xp = r_f / math.sqrt(2.0)
        if r_f <= 4.2:
            fl = fqpm.fqpm_lyot_field_exact(xp, xp)
            fqpm_tot[idx] = float(np.sum(fqpm.w_p * (np.abs(fl) ** 2)))
            vvc4_fov[idx] = float(eng4.planet_lenslets(r_f, 0.0).sum())
            vvc6_fov[idx] = float(eng6.planet_lenslets(r_f, 0.0).sum())
        else:
            fl = fqpm_w.fqpm_lyot_field_fft(xp, xp)
            fqpm_tot[idx] = float(np.sum(fqpm_w.w_pix * (np.abs(fl) ** 2)))
            sx = cm.VvcIfsEngine.recommended_shift_x(r_f)
            vvc4_fov[idx] = _eval_vvc_fov_shifted(eng4_w, r_f, sx)
            vvc6_fov[idx] = _eval_vvc_fov_shifted(eng6_w, r_f, sx)
        vvc4_coro[idx] = cm.vvc_throughput(4, r_f, R_L=1.0, Nmax=124)
        vvc6_coro[idx] = cm.vvc_throughput(6, r_f, R_L=1.0, Nmax=124)

    mefs_pts = np.zeros_like(rho_mefs)
    for idx, rho in enumerate(rho_mefs):
        r_f = float(rho)
        if r_f <= 4.2:
            sc = fqpm.build_scene_matrices(
                rho_p=r_f, r_star=r_star_med, ez_nr=32, ez_na=48
            )
        else:
            sc = fqpm_w.build_scene_matrices(
                rho_p=r_f, r_star=r_star_med
            )
        sol = cm.solve_mefs_max_snr(
            sc["e_p"],
            sc["C_star"],
            sc["C_zodi"],
            sc["C_ez"],
            f_star_med,
            f_p_med,
            iz_med,
            iez_med,
            0.0,
        )
        mefs_pts[idx] = float(sol["eta_p"])
    mefs_trend = np.interp(rho_grid, rho_mefs, mefs_pts)

    u_gl, w_gl = np.polynomial.legendre.leggauss(8)
    r_wts = 0.5 * w_gl
    fqpm_star = np.zeros_like(r_grid)
    vvc4_star = np.zeros_like(r_grid)
    vvc6_star = np.zeros_like(r_grid)
    for idx, r_st in enumerate(r_grid):
        xs_s, ys_s, w_s = cm.disk_quadrature(8, 24, radius=float(r_st))
        f_sl = fqpm.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=16)
        fqpm_star[idx] = float(
            np.sum((fqpm.w_p[:, None] * (np.abs(f_sl) ** 2)) * w_s[None, :])
        )
        r_nodes = float(r_st) * np.sqrt(0.5 * (u_gl + 1.0))
        vvc4_star[idx] = float(
            sum(
                float(wt) * cm.vvc_throughput(4, float(rn), R_L=1.0)
                for rn, wt in zip(r_nodes, r_wts)
            )
        )
        vvc6_star[idx] = float(
            sum(
                float(wt) * cm.vvc_throughput(6, float(rn), R_L=1.0)
                for rn, wt in zip(r_nodes, r_wts)
            )
        )

    out = {
        "rho_grid": rho_grid,
        "fqpm_tot": fqpm_tot,
        "mefs_trend": mefs_trend,
        "vvc4_coro": vvc4_coro,
        "vvc4_fov": vvc4_fov,
        "vvc6_coro": vvc6_coro,
        "vvc6_fov": vvc6_fov,
        "r_grid": r_grid,
        "fqpm_star": fqpm_star,
        "vvc4_star": vvc4_star,
        "vvc6_star": vvc6_star,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def make_fig1(
    comp: dict[str, Any],
    curves: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Fig 1: 98 A+B targets, throughput vs log rho_p, and star leakage."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    rstars = np.array([t["r_star_ld"] for t in targets])
    hmags = np.array([t["hmag"] for t in targets])
    tics = np.array([t["tic_id_num"] for t in targets])
    is_a = np.array([t["target_group"] == "A" for t in targets])

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=250)

    # Panel (a): 98 targets in log-log (rho_p, r_star) colored by Hmag
    ax = axes[0]
    norm = Normalize(vmin=float(hmags.min()), vmax=float(hmags.max()))
    sc = ax.scatter(
        rhos[is_a],
        rstars[is_a],
        c=hmags[is_a],
        cmap="viridis_r",
        norm=norm,
        marker="o",
        s=44,
        edgecolors="#0F172A",
        linewidths=0.65,
        zorder=3,
    )
    ax.scatter(
        rhos[~is_a],
        rstars[~is_a],
        c=hmags[~is_a],
        cmap="viridis_r",
        norm=norm,
        marker="D",
        s=38,
        edgecolors="#0F172A",
        linewidths=0.65,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("H [mag]", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.2)

    ann_cfg = {
        166646191: ("Lalande 21185\n(0.98 λ/D)", (1.42, 0.0255)),
        101641846: ("61 UMa\n(1.44 λ/D)", (2.05, 0.0049)),
        38511251: ("Rana\n(r★=0.020)", (3.65, 0.036)),
        471011144: ("Toliman (α Cen B)\n(9.39 λ/D)", (6.2, 0.026)),
        471011145: ("Rigil Kent.\n(α Cen A, 16.3 λ/D)", (9.6, 0.068)),
    }
    for tic, (lbl, xy_txt) in ann_cfg.items():
        idx = int(np.where(tics == tic)[0][0])
        is_sh = tic in SHOWCASE_TICS
        ec = HEX_CRIMSON if is_sh else HEX_AMBER
        ax.scatter(
            [rhos[idx]],
            [rstars[idx]],
            s=110,
            facecolors="none",
            edgecolors=ec,
            linewidths=1.8,
            zorder=4,
        )
        ax.annotate(
            lbl,
            xy=(rhos[idx], rstars[idx]),
            xytext=xy_txt,
            fontsize=7.3,
            fontweight="bold",
            color=HEX_NAVY,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "fc": "white",
                "ec": ec,
                "alpha": 0.93,
            },
            arrowprops={"arrowstyle": "->", "color": ec, "lw": 1.05},
            zorder=5,
        )

    tier_handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#94A3B8",
            markeredgecolor="#0F172A", markersize=6.5, label="Tier A (47)",
        ),
        Line2D(
            [0], [0], marker="D", color="none", markerfacecolor="#94A3B8",
            markeredgecolor="#0F172A", markersize=6.0, label="Tier B (51)",
        ),
    ]
    ax.legend(
        handles=tier_handles, loc="upper left", fontsize=7.6, framealpha=0.94
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.75, 22.0)
    ax.set_ylim(0.0040, 0.115)
    ax.set_xticks([1, 2, 3, 5, 10, 20])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.3)
    ax.set_ylabel("Stellar Angular Radius r★ [λ/D]", fontsize=9.3)
    ax.set_title(
        "(a) 98 HWO Tiers A+B Targets (1.65 μm, 6 m)",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )

    # Panel (b): Planet throughput vs log separation (0.7..20 l/D)
    ax = axes[1]
    rg = curves["rho_grid"]
    ax.plot(
        rg, curves["fqpm_tot"], "--", color=HEX_SLATE_MID, lw=1.6,
        label="4QPM Stage-1 total",
    )
    ax.plot(
        rg, curves["mefs_trend"], "-", color=HEX_NAVY, lw=2.2,
        label="4QPM + MEFS (d=0 trend)",
    )
    m_eta = np.array(
        [t["dark_currents"]["0"]["mefs_opt_eta_p"] for t in targets]
    )
    ax.scatter(
        rhos[is_a], m_eta[is_a], s=20, color=HEX_TEAL, marker="o",
        alpha=0.80, edgecolors="none", zorder=4, label="MEFS Tier A (47)",
    )
    ax.scatter(
        rhos[~is_a], m_eta[~is_a], s=18, color="#14B8A6", marker="D",
        alpha=0.80, edgecolors="none", zorder=4, label="MEFS Tier B (51)",
    )
    ax.plot(
        rg, curves["vvc4_coro"], "--", color=HEX_BLUE, lw=1.4,
        label="VVC4 η_coro (R_L=1)",
    )
    ax.plot(
        rg, curves["vvc4_fov"], "-", color=HEX_BLUE, lw=2.0,
        label="VVC4 IFS η_fov",
    )
    ax.plot(
        rg, curves["vvc6_coro"], "--", color=HEX_CRIMSON, lw=1.4,
        label="VVC6 η_coro (R_L=1)",
    )
    ax.plot(
        rg, curves["vvc6_fov"], "-", color=HEX_CRIMSON, lw=2.0,
        label="VVC6 IFS η_fov",
    )

    ax_h = ax.twinx()
    bins_log = np.geomspace(0.7, 20.0, 24)
    cnts, edges = np.histogram(rhos, bins=bins_log)
    ax_h.bar(
        edges[:-1], cnts, width=np.diff(edges), align="edge",
        color="#94A3B8", alpha=0.22, edgecolor="#64748B", linewidth=0.4,
    )
    ax_h.set_ylim(0.0, 105.0)
    ax_h.set_yticks([])

    med_rho = float(np.median(rhos))
    ax.axvline(med_rho, color=HEX_TEAL, ls=":", lw=1.2, alpha=0.85)
    ax.text(
        med_rho * 1.07, 0.94, f"Med ρ_p\n{med_rho:.2f} λ/D",
        fontsize=7.5, color=HEX_TEAL, fontweight="bold", va="top",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none",
              "alpha": 0.88},
    )
    ax.set_xscale("log")
    ax.set_xlim(0.70, 20.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([0.7, 1, 2, 3, 5, 10, 20])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation ρ_p [λ/D]", fontsize=9.3)
    ax.set_ylabel("Planet Throughput η_p", fontsize=9.3)
    ax.set_title(
        "(b) Planet Throughput vs. Separation",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="lower right", fontsize=6.9, framealpha=0.94, ncol=1)

    # Panel (c): Resolved-star leakage vs r_star (0.0045..0.095 l/D)
    ax = axes[2]
    rs_g = curves["r_grid"]
    s1_leak = np.array(
        [t["stage1_4qpm"]["star_leak_4qpm_total"] for t in targets]
    )
    m_leak = np.array(
        [t["dark_currents"]["0"]["mefs_opt_eta_star"] for t in targets]
    )
    v4_leak = np.array(
        [t["dark_currents"]["0"]["vvc4_star_leak_total"] for t in targets]
    )
    v6_leak = np.array(
        [t["dark_currents"]["0"]["vvc6_star_leak_total"] for t in targets]
    )

    ax.loglog(
        rs_g, curves["fqpm_star"], "-", color=HEX_SLATE_MID, lw=1.9,
        label="4QPM Stage-1 total (∝ r★²)",
    )
    ax.scatter(rstars, s1_leak, s=14, color=HEX_SLATE_MID, alpha=0.60)
    ax.scatter(
        rstars, m_leak, s=22, color=HEX_NAVY, marker="D", alpha=0.85,
        zorder=4, label="4QPM + MEFS (d=0, 98 stars)",
    )
    ax.loglog(
        rs_g, curves["vvc4_star"], "-", color=HEX_BLUE, lw=2.0,
        label="VVC4 total (∝ r★⁴)",
    )
    ax.scatter(rstars, v4_leak, s=14, color=HEX_BLUE, alpha=0.70)
    ax.loglog(
        rs_g, curves["vvc6_star"], "-", color=HEX_CRIMSON, lw=2.0,
        label="VVC6 total (∝ r★⁶)",
    )
    ax.scatter(rstars, v6_leak, s=14, color=HEX_CRIMSON, alpha=0.70)

    # Highlight Alpha Cen A/B crossover on VVC4 vs VVC6 & MEFS
    for tic, lbl_s, x_off in (
        (471011145, "α Cen A", (0.042, 4.0e-5)),
        (471011144, "α Cen B", (0.029, 3.0e-6)),
    ):
        k = int(np.where(tics == tic)[0][0])
        ax.annotate(
            lbl_s,
            xy=(rstars[k], v4_leak[k]),
            xytext=x_off,
            fontsize=7.2, fontweight="bold", color=HEX_BLUE,
            arrowprops={"arrowstyle": "->", "color": HEX_BLUE, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none",
                  "alpha": 0.85},
        )

    ax.text(
        0.024, 5.5e-4, "∝ r★²", fontsize=8.2, fontweight="bold",
        color=HEX_SLATE_MID,
    )
    ax.text(
        0.025, 1.5e-7, "∝ r★⁴", fontsize=8.2, fontweight="bold",
        color=HEX_BLUE,
    )
    ax.text(
        0.025, 3.5e-12, "∝ r★⁶", fontsize=8.2, fontweight="bold",
        color=HEX_CRIMSON,
    )

    ax.set_xlim(0.0045, 0.095)
    ax.set_ylim(2.0e-16, 1.2e-2)
    ax.set_xticks([0.005, 0.01, 0.02, 0.04, 0.08])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Stellar Angular Radius r★ [λ/D]", fontsize=9.3)
    ax.set_ylabel("Coupled / Total Stellar Leakage η★", fontsize=9.3)
    ax.set_title(
        "(c) Resolved-Star Leakage & α Cen Crossover",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(
        loc="center left", bbox_to_anchor=(0.015, 0.62),
        fontsize=6.9, framealpha=0.94,
    )

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig2(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 2: 4 showcase targets x 4 columns (MEFS mode, sky, VVC4, VVC6)."""
    zm = np.load(SHOWCASE_MEFS_NPZ, allow_pickle=True)
    zv = np.load(SHOWCASE_VVC_NPZ, allow_pickle=True)
    by_tic = {t["tic_id_num"]: t for t in comp["targets"]}

    ca_vis = zm["ca_vis"]
    vvc_zoom = 4.55

    fig = plt.figure(figsize=(15.0, 13.4), dpi=250)
    gs = fig.add_gridspec(
        5, 4, height_ratios=[1.0, 1.0, 1.0, 1.0, 0.075], hspace=0.24, wspace=0.21
    )

    col_titles = [
        "MEFS Mode Re(w_opt) [3 λ/D ap., d=0]",
        "MEFS Sky log10 T_w(x,y) + 1 AU HZ",
        "VVC4 IFS log10(P_ε) + w_l (d=10⁻³)",
        "VVC6 IFS log10(P_ε) + w_l (d=10⁻³)",
    ]

    mappables: list[Any] = [None] * 4
    for r_idx, tic in enumerate(SHOWCASE_TICS):
        t = by_tic[tic]
        d0 = t["dark_currents"]["0"]
        d3 = t["dark_currents"]["1e-3"]
        xp = float(zm[f"tic_{tic}_xp"])
        yp = float(zm[f"tic_{tic}_yp"])
        rho_p = float(zm[f"tic_{tic}_rho_p_ld"])
        r_ap = float(zm[f"tic_{tic}_ap_radius_ld"])

        # Col 1: MEFS signed mode Re(w_opt)
        ax = fig.add_subplot(gs[r_idx, 0])
        w_2d = zm[f"tic_{tic}_w_2d_d0"]
        mid = len(ca_vis) // 2
        sign_p = 1.0 if np.real(w_2d[mid, mid]) >= 0.0 else -1.0
        w_real = sign_p * np.real(w_2d)
        w_norm = w_real / np.nanmax(np.abs(w_real))
        ext_ap = [
            xp + float(ca_vis[0]),
            xp + float(ca_vis[-1]),
            yp + float(ca_vis[0]),
            yp + float(ca_vis[-1]),
        ]
        im0 = ax.imshow(
            w_norm, origin="lower", extent=ext_ap, cmap="RdBu_r",
            vmin=-1.0, vmax=1.0,
        )
        ax.contour(
            xp + ca_vis, yp + ca_vis, w_norm, levels=[0.0],
            colors="#0F172A", linewidths=0.9, linestyles="--",
        )
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec=HEX_NAVY, lw=1.3))
        ax.plot(xp, yp, "+", color="black", ms=8.5, mew=1.6)
        xlim0, xlim1 = xp - 1.62, xp + 1.62
        ylim0, ylim1 = yp - 1.62, yp + 1.62
        if xlim0 <= 0.0 <= xlim1 and ylim0 <= 0.0 <= ylim1:
            ax.plot(
                0.0, 0.0, "*", color="#FACC15", ms=9.0, mec="black", mew=0.6
            )
        else:
            ax.text(
                0.04, 0.05, "← ★ (0,0)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, fontweight="bold",
                color="#FACC15",
                bbox={"boxstyle": "round,pad=0.16", "fc": "#0F172A",
                      "alpha": 0.86, "ec": "#FACC15"},
            )
        ax.set_xlim(xlim0, xlim1)
        ax.set_ylim(ylim0, ylim1)
        tier_lbl = f"Tier {t['target_group']}"
        ax.set_ylabel(
            f"{SHOWCASE_SHORT[tic]} ({tier_lbl})\n"
            f"ρ={rho_p:.2f} λ/D, H={t['hmag']:.2f}\nY [λ/D]",
            fontsize=8.9, fontweight="bold", color=HEX_NAVY,
        )
        ax.text(
            0.04, 0.96,
            f"η_p={d0['mefs_opt_eta_p']*100:.1f}%\n"
            f"C={d0['mefs_opt_raw_contrast']:.1e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#0F172A",
                  "alpha": 0.84, "ec": "#60A5FA"},
        )
        if r_idx == 0:
            ax.set_title(
                col_titles[0], fontsize=9.6, fontweight="bold", color=HEX_NAVY
            )
        if r_idx == 3:
            ax.set_xlabel("X [λ/D]", fontsize=9.0)
        ax.tick_params(labelsize=7.8)
        mappables[0] = im0

        # Col 2: MEFS sky coupling map log10 T_w(x,y)
        ax = fig.add_subplot(gs[r_idx, 1])
        cx = zm[f"tic_{tic}_c_vis_x"]
        cy = zm[f"tic_{tic}_c_vis_y"]
        ext_sky = [float(cx[0]), float(cx[-1]), float(cy[0]), float(cy[-1])]
        log_tsky = np.log10(np.maximum(zm[f"tic_{tic}_t_sky_d0"], 1.0e-10))
        im1 = ax.imshow(
            log_tsky, origin="lower", extent=ext_sky, cmap="plasma",
            vmin=-6.0, vmax=0.0,
        )
        if cx[0] <= 0.0 <= cx[-1]:
            ax.axvline(0.0, color="white", ls="--", lw=0.7, alpha=0.55)
        if cy[0] <= 0.0 <= cy[-1]:
            ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.55)
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="#38BDF8", lw=1.2))
        ax.add_patch(
            Ellipse(
                (0.0, 0.0), width=2.0 * rho_p,
                height=2.0 * rho_p * math.cos(math.radians(60.0)),
                angle=45.0, fill=False, ec="#4ADE80", lw=1.4, ls=":",
            )
        )
        if cx[0] <= 0.0 <= cx[-1] and cy[0] <= 0.0 <= cy[-1]:
            ax.plot(
                0.0, 0.0, "*", color="#FACC15", ms=8.5, mec="black", mew=0.6
            )
        else:
            ax.text(
                0.04, 0.05, "← ★ (0,0)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, fontweight="bold",
                color="#FACC15",
                bbox={"boxstyle": "round,pad=0.16", "fc": "#0F172A",
                      "alpha": 0.86, "ec": "#FACC15"},
            )
        ax.plot(xp, yp, "+", color="#38BDF8", ms=8.5, mew=1.6)
        ax.set_xlim(float(cx[0]), float(cx[-1]))
        ax.set_ylim(float(cy[0]), float(cy[-1]))
        ax.text(
            0.04, 0.96, f"t_10(d=0)={_fmt_hr_compact(d0['t_mefs_opt_hr'])} h",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.7,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#0F172A",
                  "alpha": 0.84, "ec": "#4ADE80"},
        )
        if r_idx == 0:
            ax.set_title(
                col_titles[1], fontsize=9.6, fontweight="bold", color=HEX_NAVY
            )
        if r_idx == 3:
            ax.set_xlabel("Sky X [λ/D]", fontsize=9.0)
        ax.tick_params(labelsize=7.8)
        mappables[1] = im1

        # Col 3 & 4: VVC4 & VVC6 IFS log10(P_eps) + w_l contours (R=500, d=1e-3)
        lx = zv[f"vvc_tic_{tic}_lenslet_x_ld"]
        ly = zv[f"vvc_tic_{tic}_lenslet_y_ld"]
        pitch = float(lx[1] - lx[0])
        ext_vvc = [
            float(lx[0] - 0.5 * pitch),
            float(lx[-1] + 0.5 * pitch),
            float(ly[0] - 0.5 * pitch),
            float(ly[-1] + 0.5 * pitch),
        ]
        x_ctr = rho_p if rho_p > 4.2 else 0.0
        for c_off, charge in ((2, 4), (3, 6)):
            ax = fig.add_subplot(gs[r_idx, c_off])
            p_eps = zv[f"vvc{charge}_tic_{tic}_P_eps"].T
            w_d3 = zv[f"vvc{charge}_tic_{tic}_w_d1e3"].T
            log_p = np.log10(np.maximum(p_eps, 1.0e-10))
            im_v = ax.imshow(
                log_p, origin="lower", extent=ext_vvc, cmap="inferno",
                vmin=-7.5, vmax=-2.2,
            )
            w_max = float(np.max(w_d3))
            if w_max > 0.0:
                ax.contour(
                    lx, ly, w_d3,
                    levels=[0.25 * w_max, 0.55 * w_max, 0.85 * w_max],
                    colors=["#38BDF8", "#A5F3FC", "#FFFFFF"], linewidths=1.0,
                )
            vx0, vx1 = x_ctr - vvc_zoom, x_ctr + vvc_zoom
            vy0, vy1 = -vvc_zoom, vvc_zoom
            if vx0 <= 0.0 <= vx1 and vy0 <= 0.0 <= vy1:
                ax.plot(
                    0.0, 0.0, "*", color="#FACC15", ms=8.5, mec="black", mew=0.6
                )
            else:
                ax.text(
                    0.04, 0.05, "← ★ (0,0)", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=7.5, fontweight="bold",
                    color="#FACC15",
                    bbox={"boxstyle": "round,pad=0.16", "fc": "#0F172A",
                          "alpha": 0.86, "ec": "#FACC15"},
                )
            ax.plot(rho_p, 0.0, "+", color="#38BDF8", ms=8.5, mew=1.6)
            ax.set_xlim(vx0, vx1)
            ax.set_ylim(vy0, vy1)
            t_hr = d3[f"t_vvc{charge}_hr"]
            npix = d3[f"vvc{charge}_n_eff_pixels"]
            ax.text(
                0.04, 0.96,
                f"t_10={_fmt_hr_compact(t_hr)} h\nN_pix={npix:.0f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
                fontweight="bold", color="white",
                bbox={"boxstyle": "round,pad=0.18", "fc": "#0F172A",
                      "alpha": 0.84, "ec": "#38BDF8"},
            )
            if r_idx == 0:
                ax.set_title(
                    col_titles[c_off], fontsize=9.6, fontweight="bold",
                    color=HEX_NAVY,
                )
            if r_idx == 3:
                ax.set_xlabel("Sky X [λ/D]", fontsize=9.0)
            ax.tick_params(labelsize=7.8)
            mappables[c_off] = im_v

    cb_labels = [
        "Norm. Re(w_opt)",
        "log10 T_w(x, y)",
        "log10 P_ε [e⁻/s/lens]",
        "log10 P_ε [e⁻/s/lens]",
    ]
    for c_idx in range(4):
        cax = fig.add_subplot(gs[4, c_idx])
        cb = fig.colorbar(mappables[c_idx], cax=cax, orientation="horizontal")
        cb.set_label(cb_labels[c_idx], fontsize=8.8)
        cb.ax.tick_params(labelsize=8.0)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig3(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 3: 2x2 grid of t_SNR=10 vs log rho_p across all 98 targets."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    tics = np.array([t["tic_id_num"] for t in targets])
    is_a = np.array([t["target_group"] == "A" for t in targets])
    agg_ab = comp["aggregate_stats"]["AB"]

    fig, axes = plt.subplots(
        2, 2, figsize=(13.8, 9.3), dpi=250, sharex=True, sharey=True
    )
    panel_titles = [
        "(a) Dark Current d = 0 e⁻/pix/s",
        "(b) Dark Current d = 10⁻⁵ e⁻/pix/s",
        "(c) Dark Current d = 10⁻⁴ e⁻/pix/s",
        "(d) Dark Current d = 10⁻³ e⁻/pix/s",
    ]

    for idx, (ax, dk) in enumerate(zip(axes.ravel(), DARK_KEYS)):
        tm = np.array(
            [t["dark_currents"][dk]["t_mefs_opt_hr"] for t in targets]
        )
        tv4 = np.array([t["dark_currents"][dk]["t_vvc4_hr"] for t in targets])
        tv6 = np.array([t["dark_currents"][dk]["t_vvc6_hr"] for t in targets])

        # Tier A: filled markers; Tier B: open/white-center markers
        for y_arr, mk, col, lbl in (
            (tv6, "^", HEX_CRIMSON, "VVC6 + IFS"),
            (tv4, "s", HEX_BLUE, "VVC4 + IFS"),
            (tm, "o", HEX_NAVY, "4QPM + MEFS (SNR-opt)"),
        ):
            ax.loglog(
                rhos[is_a], y_arr[is_a], mk, color=col, ms=5.0, alpha=0.88,
                label=f"{lbl} (Tier A)" if idx == 0 else None,
            )
            ax.loglog(
                rhos[~is_a], y_arr[~is_a], mk, mfc="white", mec=col,
                mew=1.15, ms=4.8, alpha=0.90,
                label=f"{lbl} (Tier B)" if idx == 0 else None,
            )

        med_m = float(np.median(tm))
        med_4 = float(np.median(tv4))
        med_6 = float(np.median(tv6))
        ax.axhline(med_m, color=HEX_NAVY, ls="--", lw=1.2, alpha=0.85)
        ax.axhline(med_4, color=HEX_BLUE, ls="--", lw=1.1, alpha=0.80)
        ax.axhline(med_6, color=HEX_CRIMSON, ls="--", lw=1.1, alpha=0.80)
        for cap in (10.0, 100.0, 1000.0):
            ax.axhline(cap, color="#94A3B8", ls=":", lw=0.75, alpha=0.60)

        ax.text(
            18.5, med_m * 0.68, f"Med MEFS: {_fmt_hr_compact(med_m)} h",
            ha="right", va="top", fontsize=7.9, fontweight="bold",
            color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none",
                  "alpha": 0.88},
        )
        ax.text(
            18.5, med_4 * 1.15, f"Med VVC4: {_fmt_hr_compact(med_4)} h",
            ha="right", va="bottom", fontsize=7.9, fontweight="bold",
            color=HEX_BLUE,
            bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none",
                  "alpha": 0.88},
        )
        ax.text(
            18.5, med_6 * 1.18, f"Med VVC6: {_fmt_hr_compact(med_6)} h",
            ha="right", va="bottom", fontsize=7.9, fontweight="bold",
            color=HEX_CRIMSON,
            bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none",
                  "alpha": 0.88},
        )

        if idx in (0, 3):
            ann_pts = (
                (166646191, "Lalande 21185", (1.28, 1.4)),
                (101641846, "61 UMa", (2.35, 38.0)),
                (38511251, "Rana", (4.5, 160.0)),
                (471011145, "Rigil Kent.", (11.5, 3.8)),
            )
            for tic, sname, xy_txt in ann_pts:
                k = int(np.where(tics == tic)[0][0])
                ax.annotate(
                    sname, xy=(rhos[k], tm[k]), xytext=xy_txt,
                    fontsize=7.3, fontweight="bold", color=HEX_TEAL,
                    ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white",
                          "ec": HEX_TEAL, "alpha": 0.90, "lw": 0.7},
                    arrowprops={"arrowstyle": "->", "color": HEX_TEAL,
                                "lw": 0.9},
                    zorder=6,
                )

        sp_med = agg_ab[dk]["speedups"]["vs_best_vvc"]["median"]
        ax.text(
            0.03, 0.96, f"Med Speedup (A+B): {sp_med:.2f}×",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
            fontweight="bold", color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.22", "fc": HEX_BG_BLUE,
                  "ec": HEX_BORDER_BLUE},
        )
        ax.set_title(
            panel_titles[idx], fontsize=10.5, fontweight="bold", color=HEX_NAVY
        )
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlim(0.85, 20.0)
        ax.set_ylim(0.30, 4.0e7)
        ax.set_xticks([1, 2, 3, 5, 10, 20])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        if idx >= 2:
            ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.6)
        if idx % 2 == 0:
            ax.set_ylabel("Exposure Time t_SNR=10 [hr]", fontsize=9.6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.988),
        ncol=3, fontsize=9.3, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.932), w_pad=1.2, h_pad=1.1)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig4(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 4: Cumulative A+B yield (0..98) and R=500 vs R=100 speedup + N_eff."""
    targets = comp["targets"]
    agg_ab = comp["aggregate_stats"]["AB"]
    agg_a = comp["aggregate_stats"]["A"]
    r5v1 = comp["r500_vs_r100_tier_a"]

    fig = plt.figure(figsize=(15.2, 5.25), dpi=250)
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.25)

    # Panel (a): Cumulative A+B yield curve (0..98)
    ax = fig.add_subplot(gs_outer[0, 0])
    t_grid = np.geomspace(0.5, 30000.0, 450)

    def cdf_vals(key: str, dk: str) -> np.ndarray:
        arr = np.array([t["dark_currents"][dk][key] for t in targets])
        return np.array([np.sum(arr <= tc) for tc in t_grid], dtype=np.float64)

    y_m0 = cdf_vals("t_mefs_opt_hr", "0")
    y_m3 = cdf_vals("t_mefs_opt_hr", "1e-3")
    ax.fill_between(t_grid, y_m3, y_m0, color=HEX_NAVY, alpha=0.14)
    ax.semilogx(
        t_grid, y_m0, "-", color=HEX_NAVY, lw=2.4,
        label="4QPM + MEFS (d=0)",
    )
    ax.semilogx(
        t_grid, y_m3, "--", color=HEX_NAVY, lw=1.9,
        label="4QPM + MEFS (d=10⁻³)",
    )

    for dk, ls, lw in (("0", "-", 2.0), ("1e-4", "-.", 1.6), ("1e-3", "--", 1.8)):
        lbl_dk = "0" if dk == "0" else ("10⁻⁴" if dk == "1e-4" else "10⁻³")
        ax.semilogx(
            t_grid, cdf_vals("t_vvc4_hr", dk), ls, color=HEX_BLUE, lw=lw,
            label=f"VVC4 + IFS (d={lbl_dk})",
        )
    for dk, ls, lw in (("0", "-", 2.0), ("1e-3", "--", 1.8)):
        lbl_dk = "0" if dk == "0" else "10⁻³"
        ax.semilogx(
            t_grid, cdf_vals("t_vvc6_hr", dk), ls, color=HEX_CRIMSON, lw=lw,
            label=f"VVC6 + IFS (d={lbl_dk})",
        )
    ax.semilogx(
        t_grid, cdf_vals("t_best_vvc_hr", "0"), ":", color=HEX_TEAL, lw=2.1,
        label="Best VVC (d=0, min VVC4/6)",
    )
    ax.semilogx(
        t_grid, cdf_vals("t_best_vvc_hr", "1e-3"), ":", color=HEX_AMBER,
        lw=2.0, label="Best VVC (d=10⁻³)",
    )

    yc0 = agg_ab["0"]["yield_counts"]
    yc3 = agg_ab["1e-3"]["yield_counts"]
    m0_5k = int(np.sum(np.array(
        [t["dark_currents"]["0"]["t_mefs_opt_hr"] for t in targets]
    ) <= 5000.0))
    b3_5k = int(np.sum(np.array(
        [t["dark_currents"]["1e-3"]["t_best_vvc_hr"] for t in targets]
    ) <= 5000.0))
    b0_5k = int(np.sum(np.array(
        [t["dark_currents"]["0"]["t_best_vvc_hr"] for t in targets]
    ) <= 5000.0))
    box_kw = {"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#CBD5E1",
              "alpha": 0.92, "lw": 0.6}
    for tc, y_box, txt in (
        (
            100.0, 96.0,
            f"100h:\nMEFS {yc0['4qpm_mefs_opt']['100']}\n"
            f"Best {yc3['best_vvc_ifs']['100']}–{yc0['best_vvc_ifs']['100']}",
        ),
        (
            500.0, 96.0,
            f"500h:\nMEFS {yc3['4qpm_mefs_opt']['500']}–"
            f"{yc0['4qpm_mefs_opt']['500']}\n"
            f"Best {yc3['best_vvc_ifs']['500']}–{yc0['best_vvc_ifs']['500']}",
        ),
        (
            1000.0, 74.0,
            f"1000h:\nMEFS {yc3['4qpm_mefs_opt']['1000']}–"
            f"{yc0['4qpm_mefs_opt']['1000']}\n"
            f"Best {yc3['best_vvc_ifs']['1000']}–{yc0['best_vvc_ifs']['1000']}",
        ),
        (
            5000.0, 14.5,
            f"5000h:\nMEFS {m0_5k}\nBest {b3_5k}–{b0_5k}",
        ),
    ):
        ax.axvline(tc, color="#64748B", ls=":", lw=1.05, alpha=0.85)
        ax.text(
            tc * 1.08, y_box, txt, fontsize=7.0, fontweight="bold",
            color=HEX_NAVY, va="top", bbox=box_kw,
        )

    ax.set_xlim(0.5, 30000.0)
    ax.set_ylim(0.0, 114.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Per-Target Exposure Time Cap t_SNR=10 ≤ T_cap [hr]",
                  fontsize=9.3)
    ax.set_ylabel("Cumulative Tiers A+B Targets (of 98)", fontsize=9.3)
    ax.set_title(
        "(a) Cumulative Tiers A+B Yield vs. Exposure Cap (R = 500)",
        fontsize=10.3, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(
        loc="upper left", fontsize=6.7, framealpha=0.95, ncol=1,
        handlelength=1.6, borderpad=0.32, labelspacing=0.24,
    )

    # Panel (b): Top = Speedup (R=500 A+B, R=500 A, R=100 A); Bottom = N_eff,pix
    gs_r = gs_outer[0, 1].subgridspec(
        2, 1, height_ratios=[1.22, 1.0], hspace=0.22
    )
    ax_s = fig.add_subplot(gs_r[0, 0])
    ax_n = fig.add_subplot(gs_r[1, 0], sharex=ax_s)

    x_pos = np.arange(len(DARK_KEYS))
    x_lbls = ["0", "10⁻⁵", "10⁻⁴", "10⁻³"]

    # R=500 A+B with IQR errorbars
    for key, col, mk, lbl in (
        ("vs_best_vvc", HEX_BLUE, "s", "R=500 A+B: vs Best VVC"),
        ("vs_vvc6", HEX_CRIMSON, "^", "R=500 A+B: vs VVC6"),
    ):
        meds = [agg_ab[dk]["speedups"][key]["median"] for dk in DARK_KEYS]
        q25s = [agg_ab[dk]["speedups"][key]["q25"] for dk in DARK_KEYS]
        q75s = [agg_ab[dk]["speedups"][key]["q75"] for dk in DARK_KEYS]
        yerr = [np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)]
        ax_s.errorbar(
            x_pos, meds, yerr=yerr, fmt=f"{mk}-", color=col, lw=2.1, ms=5.8,
            capsize=3.8, label=lbl, zorder=4,
        )
        for xi, mv, q75, q25 in zip(x_pos, meds, q75s, q25s):
            if key == "vs_vvc6":
                y_t = q75 * 1.18 if xi < 3 else mv * 1.28
                va_t = "bottom"
                x_t = xi - 0.06 if xi == 3 else xi
                ha_t = "center"
            else:
                if xi == 3:
                    x_t, y_t = 3.08, mv
                    ha_t, va_t = "left", "center"
                else:
                    x_t, y_t = xi + 0.05, q25 * 0.78
                    ha_t, va_t = "center", "top"
            ax_s.text(
                x_t, y_t, f"{mv:.1f}×", ha=ha_t, va=va_t,
                fontsize=7.3, fontweight="bold", color=col,
                bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none",
                      "alpha": 0.90},
                zorder=6,
            )

    # R=500 Tier A & R=100 Tier A median comparison lines
    m_a500_b = [agg_a[dk]["speedups"]["vs_best_vvc"]["median"] for dk in DARK_KEYS]
    m_a500_6 = [agg_a[dk]["speedups"]["vs_vvc6"]["median"] for dk in DARK_KEYS]
    m_a100_b = [
        r5v1[dk]["r100_tier_a_speedups"]["vs_best_vvc"]["median"]
        for dk in DARK_KEYS
    ]
    m_a100_6 = [
        r5v1[dk]["r100_tier_a_speedups"]["vs_vvc6"]["median"]
        for dk in DARK_KEYS
    ]
    ax_s.plot(
        x_pos, m_a500_b, "o--", color=HEX_TEAL, lw=1.6, ms=4.8,
        label="R=500 Tier A: vs Best VVC", zorder=3,
    )
    ax_s.plot(
        x_pos, m_a500_6, "v--", color=HEX_AMBER, lw=1.5, ms=4.8,
        label="R=500 Tier A: vs VVC6", zorder=3,
    )
    ax_s.plot(
        x_pos, m_a100_b, "D:", color=HEX_SLATE_MID, lw=1.6, ms=4.4,
        label="R=100 Tier A: vs Best VVC", zorder=3,
    )
    ax_s.plot(
        x_pos, m_a100_6, "x:", color=HEX_PURPLE, lw=1.6, ms=5.0,
        label="R=100 Tier A: vs VVC6", zorder=3,
    )
    ax_s.text(
        2.92, m_a100_b[-1] * 0.72, f"R=100: {m_a100_b[-1]:.1f}×",
        ha="right", va="top", fontsize=7.2, fontweight="bold",
        color=HEX_SLATE_MID,
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none",
              "alpha": 0.90},
    )

    ax_s.set_yscale("log")
    ax_s.set_xlim(-0.36, 3.56)
    ax_s.set_ylim(1.4, 900.0)
    ax_s.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax_s.set_ylabel("MEFS Speedup (Med + IQR)", fontsize=9.0)
    ax_s.set_title(
        "(b) Speedup (R=500 vs R=100) & Effective Pixel Count",
        fontsize=10.3, fontweight="bold", color=HEX_NAVY,
    )
    ax_s.legend(
        loc="upper left", fontsize=6.4, framealpha=0.94, ncol=2,
        columnspacing=0.7, handlelength=1.4,
    )
    plt.setp(ax_s.get_xticklabels(), visible=False)

    # Bottom subpanel: N_eff,pix (A+B)
    ax_n.plot(
        x_pos, [1.0] * 4, "o-", color=HEX_NAVY, lw=2.2, ms=5.8,
        label="4QPM + MEFS (1 pix / λ bin)",
    )
    for key, col, mk, lbl in (
        ("vvc4_n_eff_pixels", HEX_BLUE, "s", "VVC4 + IFS (A+B, 4 pix/lens)"),
        ("vvc6_n_eff_pixels", HEX_CRIMSON, "^", "VVC6 + IFS (A+B, 4 pix/lens)"),
    ):
        meds = [agg_ab[dk]["neff"][key]["median"] for dk in DARK_KEYS]
        q25s = [agg_ab[dk]["neff"][key]["q25"] for dk in DARK_KEYS]
        q75s = [agg_ab[dk]["neff"][key]["q75"] for dk in DARK_KEYS]
        yerr = [np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)]
        ax_n.errorbar(
            x_pos, meds, yerr=yerr, fmt=f"{mk}-", color=col, lw=1.9, ms=5.4,
            capsize=3.8, label=lbl,
        )
    ax_n.set_yscale("log")
    ax_n.set_ylim(0.55, 320.0)
    ax_n.set_xticks(x_pos)
    ax_n.set_xticklabels(x_lbls, fontsize=9.1)
    ax_n.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=9.3)
    ax_n.set_ylabel("N_eff,pix (Med + IQR)", fontsize=9.0)
    ax_n.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax_n.legend(loc="center left", fontsize=7.2, framealpha=0.94)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig5(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 5: 3x2 stacked noise variance budgets sorted by rho_p (98 stars)."""
    targets_sorted = sorted(comp["targets"], key=lambda t: t["rho_p_ld"])
    n_t = len(targets_sorted)
    x_idx = np.arange(n_t)
    rhos_s = np.array([t["rho_p_ld"] for t in targets_sorted])
    agg_ab = comp["aggregate_stats"]["AB"]

    fig, axes = plt.subplots(
        3, 2, figsize=(14.4, 10.2), dpi=250, sharex=True, sharey=True
    )
    rows = (
        ("mefs_opt", "4QPM + MEFS (SNR-opt)"),
        ("vvc4", "VVC4 + IFS"),
        ("vvc6", "VVC6 + IFS"),
    )
    cols = (("0", "d = 0 e⁻/pix/s"), ("1e-3", "d = 10⁻³ e⁻/pix/s"))
    comps = (
        ("planet", "Planet shot", HEX_BLUE),
        ("star", "Star leak", HEX_CRIMSON),
        ("zodi", "Local zodi", HEX_TEAL),
        ("ez3z", "Exozodi (3z)", HEX_AMBER),
        ("dark", "Dark current", HEX_PURPLE),
    )

    tick_pos = [0, 24, 48, 72, 97]
    tick_lbl = [f"#{p + 1}\n{rhos_s[p]:.2f} λ/D" for p in tick_pos]

    for r_i, (arch, arch_lbl) in enumerate(rows):
        for c_i, (dk, dk_lbl) in enumerate(cols):
            ax = axes[r_i, c_i]
            bottom = np.zeros(n_t, dtype=np.float64)
            for comp_k, comp_lbl, col_hex in comps:
                vals = np.array(
                    [
                        t["dark_currents"][dk][f"{arch}_frac_{comp_k}"]
                        for t in targets_sorted
                    ],
                    dtype=np.float64,
                )
                ax.bar(
                    x_idx, vals, bottom=bottom, width=1.0, color=col_hex,
                    edgecolor="none",
                    label=comp_lbl if (r_i == 0 and c_i == 0) else None,
                )
                bottom += vals

            med_d = agg_ab[dk]["variance_medians"][arch]["dark"] * 100.0
            med_ez = agg_ab[dk]["variance_medians"][arch]["ez3z"] * 100.0
            ax.text(
                0.985, 0.94,
                f"Med (A+B): 3z={med_ez:.1f}%, Dark={med_d:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
                fontweight="bold", color=HEX_SLATE_DARK,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white",
                      "alpha": 0.90, "ec": HEX_BORDER_GRAY},
            )
            ax.set_xlim(-0.5, n_t - 0.5)
            ax.set_ylim(0.0, 1.0)
            if r_i == 0:
                ax.set_title(
                    dk_lbl, fontsize=11.0, fontweight="bold", color=HEX_NAVY
                )
            if c_i == 0:
                ax.set_ylabel(
                    f"{arch_lbl}\nVariance Share", fontsize=9.5,
                    fontweight="bold", color=HEX_NAVY,
                )
            if r_i == 2:
                ax.set_xticks(tick_pos)
                ax.set_xticklabels(tick_lbl, fontsize=8.3)
                ax.set_xlabel(
                    "98 Tiers A+B Targets Sorted by Separation ρ_p",
                    fontsize=9.4,
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=5, fontsize=9.8, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945), w_pad=1.0, h_pad=0.9)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig6(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 6: R=500 vs R=100 scaling (Tier A), MEFS strategies, Lyot R_L=0.96."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    tics = np.array([t["tic_id_num"] for t in targets])
    agg_ab = comp["aggregate_stats"]["AB"]
    r5v1 = comp["r500_vs_r100_tier_a"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=250)

    # Panel (a): R=500 / R=100 t_SNR=10 ratio across 47 Tier A stars
    ax = axes[0]
    x_pos = np.arange(len(DARK_KEYS))
    x_lbls = ["0", "10⁻⁵", "10⁻⁴", "10⁻³"]
    ax.axhline(
        5.0, color=HEX_TEAL, ls="--", lw=1.4,
        label="5.0× photon-only scaling",
    )
    for ak, col, mk, lbl in (
        ("4qpm_mefs_opt", HEX_NAVY, "o", "4QPM + MEFS (SNR-opt)"),
        ("vvc4_ifs", HEX_BLUE, "s", "VVC4 + IFS"),
        ("vvc6_ifs", HEX_CRIMSON, "^", "VVC6 + IFS"),
    ):
        meds = [
            r5v1[dk]["t_r500_over_r100"][ak]["median"] for dk in DARK_KEYS
        ]
        q25s = [r5v1[dk]["t_r500_over_r100"][ak]["q25"] for dk in DARK_KEYS]
        q75s = [r5v1[dk]["t_r500_over_r100"][ak]["q75"] for dk in DARK_KEYS]
        yerr = [np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)]
        ax.errorbar(
            x_pos, meds, yerr=yerr, fmt=f"{mk}-", color=col, lw=2.0, ms=5.8,
            capsize=3.8, label=lbl, zorder=4,
        )
        for xi, mv, q75, q25 in zip(x_pos, meds, q75s, q25s):
            if xi in (2, 3):
                if ak == "4qpm_mefs_opt":
                    x_t, yt, ha_t, va_t = xi, mv - 0.55, "center", "top"
                elif ak == "vvc4_ifs":
                    if xi == 2:
                        x_t, yt, ha_t, va_t = xi - 0.14, mv + 0.15, "right", "bottom"
                    else:
                        x_t, yt, ha_t, va_t = xi, q25 - 0.45, "center", "top"
                else:
                    x_t, yt, ha_t, va_t = xi, q75 + 0.55, "center", "bottom"
                lbl_v = f"{mv:.2f}×" if ak == "4qpm_mefs_opt" else f"{mv:.1f}×"
                ax.text(
                    x_t, yt, lbl_v, ha=ha_t, va=va_t, fontsize=7.5,
                    fontweight="bold", color=col,
                    bbox={"boxstyle": "round,pad=0.09", "fc": "white",
                          "ec": "none", "alpha": 0.90},
                    zorder=5,
                )

    ax.axhline(25.0, color=HEX_SLATE_MUTED, ls=":", lw=1.1)
    ax.text(
        3.28, 25.3, "25× pure-dark asymptote", fontsize=7.3,
        color=HEX_SLATE_MUTED, ha="right", va="bottom", fontweight="bold",
    )
    ax.set_xlim(-0.32, 3.35)
    ax.set_ylim(3.2, 27.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbls, fontsize=9.1)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=9.2)
    ax.set_ylabel("Exposure Ratio t_R500 / t_R100 (Med + IQR)", fontsize=9.2)
    ax.set_title(
        "(a) R=500 / R=100 Scaling (47 Tier A Stars)",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=7.2,
              framealpha=0.94)

    # Panel (b): MEFS mode strategy comparison across all 98 targets
    ax = axes[1]
    for dk, mk, col_f, col_n, lbl_dk in (
        ("0", "o", HEX_AMBER, HEX_CRIMSON, "d=0"),
        ("1e-3", "x", HEX_PURPLE, "#991B1B", "d=10⁻³"),
    ):
        t_opt = np.array(
            [t["dark_currents"][dk]["t_mefs_opt_hr"] for t in targets]
        )
        t_fix = np.array(
            [t["dark_currents"][dk]["t_mefs_1e9_hr"] for t in targets]
        )
        t_nai = np.array(
            [t["dark_currents"][dk]["t_mefs_naive_hr"] for t in targets]
        )
        ax.loglog(
            rhos, t_nai / t_opt, mk, color=col_n, ms=4.5, alpha=0.80,
            label=f"Naive / opt ({lbl_dk})",
        )
        ax.loglog(
            rhos, t_fix / t_opt, mk, color=col_f, ms=4.5, alpha=0.88,
            label=f"Fixed 10⁹ / opt ({lbl_dk})",
        )

    ax.axhline(
        1.0, color=HEX_NAVY, ls="-", lw=1.6, label="SNR-opt baseline (1.0×)"
    )
    k_rk = int(np.where(tics == 471011145)[0][0])
    fix_rk = (
        targets[k_rk]["dark_currents"]["0"]["t_mefs_1e9_hr"]
        / targets[k_rk]["dark_currents"]["0"]["t_mefs_opt_hr"]
    )
    ax.annotate(
        f"Rigil Kent.\n({fix_rk:.2f}×)",
        xy=(rhos[k_rk], fix_rk), xytext=(9.2, 24.0),
        fontsize=7.3, fontweight="bold", color=HEX_AMBER, ha="center",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": HEX_AMBER,
              "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": HEX_AMBER, "lw": 0.9},
    )
    med_fx = agg_ab["0"]["strategy_ratio"]["fixed_1e9_over_opt"]["median"]
    med_na = agg_ab["0"]["strategy_ratio"]["naive_over_opt"]["median"]
    ax.text(
        0.96, 0.14,
        f"Med Fixed-10⁹: {med_fx:.2f}×\nMed Naive: {med_na:.0f}×",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
        fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.20", "fc": "white",
              "ec": HEX_BORDER_GRAY, "alpha": 0.94},
    )
    ax.set_xlim(0.85, 20.0)
    ax.set_ylim(0.65, 6.5e4)
    ax.set_xticks([1, 2, 3, 5, 10, 20])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.2)
    ax.set_ylabel("Exposure Ratio t_strategy / t_SNR-opt", fontsize=9.2)
    ax.set_title(
        "(b) MEFS Mode Strategy Penalty (98 Stars)",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(
        loc="upper center", ncol=2, fontsize=6.6, framealpha=0.94,
        columnspacing=0.7, handlelength=1.4,
    )

    # Panel (c): Vortex Lyot-stop R_L=0.96 vs R_L=1.00 across all 98 targets
    ax = axes[2]
    for arch, dk, col, mk, lbl in (
        ("vvc4", "0", HEX_BLUE, "o", "VVC4 R_L=0.96/1.00 (d=0)"),
        ("vvc4", "1e-3", HEX_TEAL, "s", "VVC4 R_L=0.96/1.00 (d=10⁻³)"),
        ("vvc6", "0", HEX_CRIMSON, "^", "VVC6 R_L=0.96/1.00 (d=0)"),
        ("vvc6", "1e-3", HEX_AMBER, "D", "VVC6 R_L=0.96/1.00 (d=10⁻³)"),
    ):
        t_100 = np.array(
            [t["dark_currents"][dk][f"t_{arch}_hr"] for t in targets]
        )
        t_096 = np.array(
            [t["dark_currents"][dk][f"t_{arch}_rl096_hr"] for t in targets]
        )
        ax.semilogx(
            rhos, t_096 / t_100, mk, color=col, ms=4.3, alpha=0.84, label=lbl
        )

    ax.axhline(1.0, color=HEX_SLATE_MID, ls="--", lw=1.2)
    k_tol = int(np.where(tics == TOLIMAN_TIC)[0][0])
    tol_r = (
        targets[k_tol]["dark_currents"]["0"]["t_vvc4_rl096_hr"]
        / targets[k_tol]["dark_currents"]["0"]["t_vvc4_hr"]
    )
    ax.annotate(
        f"Toliman VVC4 (d=0): {tol_r:.3f}×\n(r★⁴ leak drop > η_p loss)",
        xy=(rhos[k_tol], tol_r), xytext=(6.2, 0.90),
        fontsize=7.0, fontweight="bold", color=HEX_BLUE, ha="center",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": HEX_BLUE,
              "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": HEX_BLUE, "lw": 0.9},
    )

    r4_med = agg_ab["1e-3"]["lyot_0p96_ratio"]["vvc4"]["median"]
    r6_med = agg_ab["1e-3"]["lyot_0p96_ratio"]["vvc6"]["median"]
    ax.text(
        0.96, 0.72,
        f"d=10⁻³ med penalty:\nVVC4: +{100*(r4_med-1):.1f}%\n"
        f"VVC6: +{100*(r6_med-1):.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.20", "fc": "white",
              "ec": HEX_BORDER_GRAY, "alpha": 0.93},
    )
    ax.set_xlim(0.85, 20.0)
    ax.set_ylim(0.84, 1.72)
    ax.set_xticks([1, 2, 3, 5, 10, 20])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.2)
    ax.set_ylabel("Exposure Ratio t(R_L=0.96) / t(R_L=1.00)", fontsize=9.2)
    ax.set_title(
        "(c) Vortex Lyot-Stop Undersize (98 Stars)",
        fontsize=10.2, fontweight="bold", color=HEX_NAVY,
    )
    ax.legend(loc="upper right", fontsize=6.7, framealpha=0.94)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Unified DualSlide Renderer (PPTX + Matching 16:9 PDF & Slide Previews)
# -----------------------------------------------------------------------------
_FONT_PATHS = {
    (False, False): findfont(
        FontProperties(family=[FONT_MPL], weight="normal", style="normal")
    ),
    (True, False): findfont(
        FontProperties(family=[FONT_MPL], weight="bold", style="normal")
    ),
    (False, True): findfont(
        FontProperties(family=[FONT_MPL], weight="normal", style="italic")
    ),
    (True, True): findfont(
        FontProperties(family=[FONT_MPL], weight="bold", style="italic")
    ),
}


def _measure_text_in(
    text: str,
    font_size: float,
    bold: bool = False,
    italic: bool = False,
) -> float:
    """Return true horizontal advance width in inches via FT2Font."""
    if not text:
        return 0.0
    ft = FT2Font(_FONT_PATHS[(bold, italic)])
    ft.set_size(font_size, 72.0)
    ft.set_text(text, 0.0)
    return float(ft.get_width_height()[0] / 64.0 / 72.0)


def _wrap_text(
    text: str,
    font_size: float,
    max_width_in: float,
    bold: bool = False,
    italic: bool = False,
) -> list[str]:
    """Wrap text into lines fitting within max_width_in inches."""
    out_lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            out_lines.append("")
            continue
        words = para.split(" ")
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            if _measure_text_in(cand, font_size, bold, italic) <= max_width_in:
                cur = cand
            else:
                out_lines.append(cur)
                cur = w
        out_lines.append(cur)
    return out_lines


class DualSlide:
    """Simultaneously draws one 16:9 slide onto python-pptx and matplotlib."""

    def __init__(self, pptx_slide: Any) -> None:
        self.pslide = pptx_slide
        self.fig = plt.figure(figsize=(SLIDE_W_IN, SLIDE_H_IN), dpi=180)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, SLIDE_W_IN)
        self.ax.set_ylim(SLIDE_H_IN, 0.0)
        self.ax.axis("off")

    def set_bg(self, hex_col: str = HEX_WHITE) -> None:
        fill = self.pslide.background.fill
        fill.solid()
        fill.fore_color.rgb = _hex_to_rgb(hex_col)
        self.fig.patch.set_facecolor(hex_col)
        self.ax.set_facecolor(hex_col)

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_hex: str,
        line_hex: str | None = None,
        line_pt: float = 1.0,
        rounded: bool = False,
    ) -> None:
        shp_t = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shp = self.pslide.shapes.add_shape(
            shp_t, Inches(x), Inches(y), Inches(w), Inches(h)
        )
        if rounded and len(shp.adjustments) > 0:
            shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = _hex_to_rgb(fill_hex)
        if line_hex is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = _hex_to_rgb(line_hex)
            shp.line.width = Pt(line_pt)

        ec = line_hex if line_hex is not None else "none"
        lw = line_pt if line_hex is not None else 0.0
        if rounded:
            patch = FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=fill_hex, edgecolor=ec, linewidth=lw,
            )
        else:
            patch = Rectangle(
                (x, y), w, h, facecolor=fill_hex, edgecolor=ec, linewidth=lw
            )
        self.ax.add_patch(patch)

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str = "",
        font_size: float = 14.0,
        bold: bool = False,
        italic: bool = False,
        color_hex: str = HEX_SLATE_DARK,
        align: str = "left",
        valign: str = "top",
    ) -> None:
        _assert_safe_unicode(text, "slide textbox")
        al_map = {
            "left": PP_ALIGN.LEFT,
            "center": PP_ALIGN.CENTER,
            "right": PP_ALIGN.RIGHT,
        }
        va_map = {
            "top": MSO_ANCHOR.TOP,
            "middle": MSO_ANCHOR.MIDDLE,
            "bottom": MSO_ANCHOR.BOTTOM,
        }
        tb = self.pslide.shapes.add_textbox(
            Inches(x), Inches(y), Inches(w), Inches(h)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = va_map[valign]
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        if text:
            for p_idx, para_txt in enumerate(text.split("\n")):
                p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
                p.alignment = al_map[align]
                r = p.add_run()
                r.text = para_txt
                r.font.name = FONT_PPTX
                r.font.size = Pt(font_size)
                r.font.bold = bold
                r.font.italic = italic
                r.font.color.rgb = _hex_to_rgb(color_hex)

        if not text:
            return
        max_w = max(w - 0.10, 0.2)
        lines = _wrap_text(text, font_size, max_w, bold=bold, italic=italic)
        line_h = (font_size / 72.0) * 1.24
        tot_h = len(lines) * line_h
        if valign == "middle":
            y0 = y + max(0.03, (h - tot_h) * 0.5)
        elif valign == "bottom":
            y0 = y + max(0.03, h - tot_h - 0.03)
        else:
            y0 = y + 0.03
        x_pos = (
            x + 0.05
            if align == "left"
            else (x + w - 0.05 if align == "right" else x + 0.5 * w)
        )
        for i, ln in enumerate(lines):
            self.ax.text(
                x_pos, y0 + i * line_h, ln,
                fontsize=font_size,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal",
                color=color_hex, ha=align, va="top",
            )

    def add_bullets(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        items: list[tuple[str, str] | tuple[str, str, str]],
        font_size: float = 11.2,
        space_after_pt: float = 4.5,
        line_spacing: float = 1.16,
        default_lead_hex: str = HEX_BLUE,
    ) -> None:
        tb = self.pslide.shapes.add_textbox(
            Inches(x), Inches(y), Inches(w), Inches(h)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)

        for idx, item in enumerate(items):
            lead, body = item[0], item[1]
            _assert_safe_unicode(lead + body, "slide bullet")
            lead_hex = item[2] if len(item) == 3 else default_lead_hex
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after_pt)
            p.line_spacing = line_spacing
            r0 = p.add_run()
            r0.text = "•  "
            r0.font.name = FONT_PPTX
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = _hex_to_rgb(lead_hex)
            if lead:
                r1 = p.add_run()
                r1.text = lead + " "
                r1.font.name = FONT_PPTX
                r1.font.size = Pt(font_size)
                r1.font.bold = True
                r1.font.color.rgb = _hex_to_rgb(lead_hex)
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_PPTX
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = _hex_to_rgb(HEX_SLATE_DARK)

        cur_y = y + 0.02
        line_h = (font_size / 72.0) * (1.20 * line_spacing)
        pad_after = space_after_pt / 72.0
        x_left = x + 0.04
        bullet_adv = _measure_text_in("• ", font_size, bold=True) + 0.03
        x_text = x_left + bullet_adv
        max_w = max(w - 0.18 - bullet_adv, 0.4)

        for item in items:
            lead, body = item[0], item[1]
            lead_hex = item[2] if len(item) == 3 else default_lead_hex
            self.ax.text(
                x_left, cur_y, "•", fontsize=font_size,
                fontweight="bold", color=lead_hex, ha="left", va="top",
            )
            lead_str = (lead + " ") if lead else ""
            lead_adv = (
                _measure_text_in(lead_str, font_size, bold=True) + 0.025
                if lead_str
                else 0.0
            )
            if lead_str and lead_adv < max_w * 0.85:
                self.ax.text(
                    x_text, cur_y, lead_str.rstrip(), fontsize=font_size,
                    fontweight="bold", color=lead_hex, ha="left", va="top",
                )
                rem_w = max_w - lead_adv
                words = body.split(" ")
                first_ln: list[str] = []
                rest_idx = 0
                for wi, word in enumerate(words):
                    cand = " ".join(first_ln + [word])
                    if _measure_text_in(cand, font_size, bold=False) <= rem_w:
                        first_ln.append(word)
                        rest_idx = wi + 1
                    else:
                        break
                if first_ln:
                    self.ax.text(
                        x_text + lead_adv, cur_y, " ".join(first_ln),
                        fontsize=font_size, color=HEX_SLATE_DARK,
                        ha="left", va="top",
                    )
                cur_y += line_h
                rem_txt = " ".join(words[rest_idx:])
                if rem_txt:
                    for ln in _wrap_text(rem_txt, font_size, max_w, bold=False):
                        self.ax.text(
                            x_text, cur_y, ln, fontsize=font_size,
                            color=HEX_SLATE_DARK, ha="left", va="top",
                        )
                        cur_y += line_h
            else:
                if lead_str:
                    for ln in _wrap_text(
                        lead_str.strip(), font_size, max_w, bold=True
                    ):
                        self.ax.text(
                            x_text, cur_y, ln, fontsize=font_size,
                            fontweight="bold", color=lead_hex,
                            ha="left", va="top",
                        )
                        cur_y += line_h
                for ln in _wrap_text(body, font_size, max_w, bold=False):
                    self.ax.text(
                        x_text, cur_y, ln, fontsize=font_size,
                        color=HEX_SLATE_DARK, ha="left", va="top",
                    )
                    cur_y += line_h
            cur_y += pad_after

    def add_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        fill_hex: str,
        border_hex: str,
        accent_hex: str,
        accent_side: str = "top",
        title_size: float = 12.6,
    ) -> tuple[float, float, float, float]:
        self.add_rect(
            x, y, w, h, fill_hex, border_hex, line_pt=1.0, rounded=True
        )
        if accent_side == "top":
            self.add_rect(x + 0.02, y, w - 0.04, 0.055, accent_hex)
            tx, ty, tw = x + 0.12, y + 0.10, w - 0.24
        else:
            self.add_rect(x, y + 0.03, 0.065, h - 0.06, accent_hex)
            tx, ty, tw = x + 0.15, y + 0.08, w - 0.24
        t_lines = _wrap_text(
            title, title_size, max(tw - 0.10, 0.2), bold=True
        )
        title_h = max(0.30, len(t_lines) * (title_size / 72.0) * 1.24 + 0.06)
        self.add_textbox(
            tx, ty, tw, title_h, text=title, font_size=title_size,
            bold=True, color_hex=accent_hex,
        )
        return tx, ty + title_h, tw, max(0.2, h - (ty - y + title_h) - 0.04)

    def add_picture(
        self,
        img_path: Path,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
    ) -> tuple[float, float]:
        arr = mpimg.imread(str(img_path))
        img_h_px, img_w_px = arr.shape[0], arr.shape[1]
        aspect = img_w_px / img_h_px
        if w is not None and h is None:
            h = w / aspect
        elif h is not None and w is None:
            w = h * aspect
        elif w is None and h is None:
            raise ValueError("Provide w or h in add_picture")
        self.pslide.shapes.add_picture(
            str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h)
        )
        self.ax.imshow(
            arr, extent=[x, x + w, y + h, y], aspect="auto", zorder=3
        )
        return float(w), float(h)

    def add_table(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rows: list[list[str]],
        col_widths: list[float],
        font_size: float = 9.0,
        header_fill: str = HEX_NAVY,
        left_cols: tuple[int, ...] = (0,),
        highlight_rows: dict[int, tuple[str, str]] | None = None,
        header_pad_mult: float = 1.0,
    ) -> None:
        n_rows = len(rows)
        n_cols = len(rows[0])
        t_shape = self.pslide.shapes.add_table(
            n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h)
        )
        table = t_shape.table
        for ci, cw in enumerate(col_widths):
            table.columns[ci].width = Inches(cw)

        # Optionally allocate extra height to the header row for clean padding
        unit_h = h / (n_rows - 1 + header_pad_mult)
        row_heights = [unit_h * header_pad_mult] + [unit_h] * (n_rows - 1)
        cur_y = y
        for ri, row in enumerate(rows):
            row_h = row_heights[ri]
            table.rows[ri].height = Inches(row_h)
            for ci, val in enumerate(row):
                _assert_safe_unicode(val, f"table cell ({ri},{ci})")
                cell = table.cell(ri, ci)
                if ri == 0:
                    fc, tc, bld = header_fill, HEX_WHITE, True
                elif highlight_rows and ri in highlight_rows:
                    fc, tc = highlight_rows[ri]
                    bld = True
                else:
                    fc = HEX_WHITE if ri % 2 == 1 else HEX_BG_SLATE
                    tc = HEX_SLATE_DARK
                    bld = ci in left_cols

                al = PP_ALIGN.LEFT if ci in left_cols else PP_ALIGN.CENTER
                cell.fill.solid()
                cell.fill.fore_color.rgb = _hex_to_rgb(fc)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = Inches(0.05)
                cell.margin_right = Inches(0.05)
                cell.margin_top = Inches(0.03 if ri == 0 else 0.02)
                cell.margin_bottom = Inches(0.03 if ri == 0 else 0.02)
                tf = cell.text_frame
                tf.word_wrap = True
                for p_i, p_txt in enumerate(val.split("\n")):
                    p = tf.paragraphs[0] if p_i == 0 else tf.add_paragraph()
                    p.alignment = al
                    r = p.add_run()
                    r.text = p_txt
                    r.font.name = FONT_PPTX
                    r.font.size = Pt(font_size)
                    r.font.bold = bld
                    r.font.color.rgb = _hex_to_rgb(tc)

                cx = x + sum(col_widths[:ci])
                cw = col_widths[ci]
                self.ax.add_patch(
                    Rectangle(
                        (cx, cur_y), cw, row_h, facecolor=fc,
                        edgecolor=HEX_BORDER_GRAY, linewidth=0.55, zorder=2,
                    )
                )
                lines = val.split("\n")
                lh = (font_size / 72.0) * 1.16
                y_start = cur_y + 0.5 * (row_h - (len(lines) - 1) * lh)
                ha_s = "left" if ci in left_cols else "center"
                tx_pos = cx + 0.05 if ci in left_cols else cx + 0.5 * cw
                for li, ln in enumerate(lines):
                    self.ax.text(
                        tx_pos, y_start + li * lh, ln, fontsize=font_size,
                        fontweight="bold" if bld else "normal",
                        color=tc, ha=ha_s, va="center_baseline", zorder=4,
                    )
            cur_y += row_h

    def add_header_footer(self, title: str, slide_num: int, notes: str) -> None:
        self.set_bg(HEX_WHITE)
        self.add_rect(0.0, 0.0, SLIDE_W_IN, 0.09, HEX_NAVY)
        title_sz = 21.5
        while (
            title_sz > 15.5
            and _measure_text_in(title, title_sz, bold=True) > 12.1
        ):
            title_sz -= 0.5
        self.add_textbox(
            0.50, 0.14, 12.33, 0.48, text=title, font_size=title_sz,
            bold=True, color_hex=HEX_NAVY,
        )
        self.add_rect(0.50, 0.68, 2.20, 0.032, HEX_BLUE)
        self.add_rect(2.70, 0.69, 10.13, 0.014, HEX_BORDER_GRAY)
        self.add_rect(0.50, 7.06, 12.33, 0.012, HEX_BORDER_GRAY)
        self.add_textbox(
            0.50, 7.11, 10.8, 0.28, text=FOOTER_LEFT, font_size=9.2,
            color_hex=HEX_SLATE_MUTED,
        )
        self.add_textbox(
            11.80, 7.11, 1.03, 0.28, text=f"{slide_num} / {TOTAL_SLIDES}",
            font_size=9.2, bold=True, color_hex=HEX_NAVY, align="right",
        )
        self.pslide.notes_slide.notes_text_frame.text = notes

    def save_preview_and_pdf(self, pdf: PdfPages, preview_path: Path) -> None:
        self.fig.savefig(preview_path, dpi=180)
        pdf.savefig(self.fig, dpi=180)
        plt.close(self.fig)


def build_presentation(comp: dict[str, Any]) -> None:
    """Build 10-slide PPTX, matching 10-page PDF, and 10 preview PNGs."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank = prs.slide_layouts[6]

    agg = comp["aggregate_stats"]
    ab0, ab4, ab3 = agg["AB"]["0"], agg["AB"]["1e-4"], agg["AB"]["1e-3"]
    aa0, aa3 = agg["A"]["0"], agg["A"]["1e-3"]
    bb0, bb3 = agg["B"]["0"], agg["B"]["1e-3"]
    r5v1 = comp["r500_vs_r100_tier_a"]
    pv = comp["physics_verification"]
    targets = comp["targets"]
    by_tic = {t["tic_id_num"]: t for t in targets}

    cp_arr = np.array([t["c_planet"] for t in targets], dtype=np.float64)
    cp_min_s = _fmt_sci_unicode(float(np.min(cp_arr)))
    cp_max_s = _fmt_sci_unicode(float(np.max(cp_arr)))
    cp_med_s = _fmt_sci_unicode(float(np.median(cp_arr)))

    neff_all = [
        t["dark_currents"][dk][f"{arch}_n_eff_pixels"]
        for t in targets
        for dk in DARK_KEYS
        for arch in ("vvc4", "vvc6")
    ]
    neff_min_i = int(round(min(neff_all)))
    neff_max_i = int(round(max(neff_all)))

    with PdfPages(OUT_PDF) as pdf:
        # -----------------------------------------------------------------
        # SLIDE 1: TITLE SLIDE
        # -----------------------------------------------------------------
        s1 = DualSlide(prs.slides.add_slide(blank))
        s1.set_bg(HEX_WHITE)
        s1.add_rect(0.0, 0.0, 0.28, SLIDE_H_IN, HEX_NAVY)
        s1.add_rect(0.28, 0.0, 0.06, SLIDE_H_IN, HEX_BLUE)

        s1.add_textbox(
            0.90, 0.68, 11.5, 0.35,
            "HABITABLE WORLDS OBSERVATORY (HWO)   •   EXEP TIERS A + B @ R = 500",
            font_size=12.0, bold=True, color_hex=HEX_BLUE,
        )
        s1.add_textbox(
            0.90, 1.15, 11.8, 1.35,
            "4QPM + MEFS vs. Vortex + IFS at R = 500\n"
            "Across HWO Tiers A + B (98 Stars, 1.65 μm)",
            font_size=30.0, bold=True, color_hex=HEX_NAVY,
        )
        s1.add_rect(0.90, 2.74, 3.20, 0.055, HEX_BLUE)
        s1.add_textbox(
            0.90, 2.98, 11.6, 0.68,
            "Exact Analytical Coronagraphic & Modal Survey Across 47 Tier A + "
            "51 Tier B Stars\n"
            "(D = 6.0 m, R = 500, Δλ = 0.0033 μm, η_sys = 0.25, "
            "3-Zodi Exozodi, d = 0 to 10⁻³ e⁻/pix/s)",
            font_size=15.8, italic=True, color_hex=HEX_SLATE_MID,
        )

        sp0 = ab0["speedups"]["vs_best_vvc"]["median"]
        sp3 = ab3["speedups"]["vs_best_vvc"]["median"]
        sp3_max = ab3["speedups"]["vs_best_vvc"]["max"]
        m0_med = ab0["t_snr10_hr"]["4qpm_mefs_opt"]["median"]
        m3_med = ab3["t_snr10_hr"]["4qpm_mefs_opt"]["median"]
        bv0_med = ab0["t_snr10_hr"]["best_vvc_ifs"]["median"]
        bv3_med = ab3["t_snr10_hr"]["best_vvc_ifs"]["median"]
        y100_m = ab3["yield_counts"]["4qpm_mefs_opt"]["100"]
        y100_b0 = ab0["yield_counts"]["best_vvc_ifs"]["100"]
        y100_b3 = ab3["yield_counts"]["best_vvc_ifs"]["100"]
        n4_med = ab0["neff"]["vvc4_n_eff_pixels"]["median"]
        n6_med = ab0["neff"]["vvc6_n_eff_pixels"]["median"]

        pills = [
            (
                f"{sp0:.2f}× – {sp3:.2f}×", "Median Speedup vs Best VVC",
                f"Up to {sp3_max:.1f}× vs Best VVC (d=10⁻³);\n"
                f"{ab0['speedups']['vs_vvc6']['median']:.1f}×–"
                f"{ab3['speedups']['vs_vvc6']['median']:.1f}× vs VVC6+IFS",
                HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE,
            ),
            (
                f"{_fmt_hr_compact(m0_med)} → {_fmt_hr_compact(m3_med)} hr",
                "MEFS A+B Median t_10",
                f"+{100*(m3_med/m0_med - 1):.1f}% to d=10⁻³;\n"
                f"Best VVC jumps {_fmt_hr_compact(bv0_med)} → "
                f"{_fmt_hr_compact(bv3_med)} hr",
                HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL,
            ),
            (
                f"{y100_m} vs. {y100_b3}–{y100_b0}",
                "A+B Yield @ ≤ 100 hr",
                f"3.0× more targets at d=10⁻³\n"
                f"({ab3['yield_counts']['4qpm_mefs_opt']['500']} vs "
                f"{ab3['yield_counts']['best_vvc_ifs']['500']} at ≤ 500 hr)",
                HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY,
            ),
            (
                f"1 vs. {n4_med:.0f}–{n6_med:.0f} pix",
                "Detector Pixel Footprint",
                f"MEFS dark share {100*ab3['variance_medians']['mefs_opt']['dark']:.1f}% vs "
                f"{100*ab3['variance_medians']['vvc4']['dark']:.0f}–"
                f"{100*ab3['variance_medians']['vvc6']['dark']:.0f}% in IFS",
                HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED,
            ),
        ]
        for i, (big, hdr, sub, col, fc, bc) in enumerate(pills):
            px = 0.88 + i * 2.98
            s1.add_rect(px, 4.38, 2.80, 1.95, fc, bc, line_pt=1.2, rounded=True)
            s1.add_rect(px + 0.02, 4.38, 2.76, 0.065, col)
            s1.add_textbox(
                px + 0.06, 4.54, 2.68, 0.46, big, font_size=17.5,
                bold=True, color_hex=col, align="center",
            )
            s1.add_textbox(
                px + 0.06, 5.08, 2.68, 0.30, hdr, font_size=10.3,
                bold=True, color_hex=HEX_SLATE_DARK, align="center",
            )
            s1.add_textbox(
                px + 0.06, 5.44, 2.68, 0.78, sub, font_size=9.5,
                color_hex=HEX_SLATE_MID, align="center",
            )

        s1.add_rect(0.90, 6.66, 11.7, 0.015, HEX_BORDER_GRAY)
        s1.add_textbox(
            0.90, 6.76, 11.7, 0.34,
            "All 5 wide/sub-λ/D R=500 physics checks passed  •  "
            "Direct R=500 vs R=100 comparison on 47 Tier A stars",
            font_size=10.5, italic=True, color_hex=HEX_SLATE_MUTED,
        )
        s1.pslide.notes_slide.notes_text_frame.text = (
            "Title slide for 98-star HWO Tiers A+B R=500 trade study."
        )
        s1.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_01.png")

        # -----------------------------------------------------------------
        # SLIDE 2: R=500 CATALOG, EXTREMES & WIDE-SEP ENGINE VALIDATION
        # -----------------------------------------------------------------
        s2 = DualSlide(prs.slides.add_slide(blank))
        s2.add_header_footer(
            "R = 500 Tiers A+B Catalog, Extremes & Wide-Sep Engine Validation",
            2,
            "98-star catalog spanning 0.98-16.32 l/D and wide-sep validation.",
        )

        bx, by, bw, bh = s2.add_card(
            0.50, 0.86, 6.02, 2.38,
            "1. 98-Star ExEP Tiers A + B Catalog (1.65 μm, R = 500)",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("Sample:", "47 Tier A + 51 Tier B stars (88/98 TICv8 2MASS Hmag, "
             "10/98 Mamajek V−H fallback; H = −1.48 to 4.63, d = 1.33–21.8 pc)."),
            ("Extreme scales:", "ρ_p = 0.978–16.32 λ/D (med 1.48; Tier A 1.63, "
             "Tier B 1.36); r★ = 0.0050–0.0758 λ/D (med 0.0073)."),
            ("5× finer Δλ:", "R = 500 (Δλ = 0.0033 μm) cuts photon rates 5× vs "
             "R = 100 while dark current d ∈ {0..10⁻³} e⁻/pix/s stays fixed."),
        ], font_size=10.1, space_after_pt=3.6, default_lead_hex=HEX_NAVY)

        bx, by, bw, bh = s2.add_card(
            6.80, 0.86, 6.03, 2.38,
            "2. Sub-λ/D & α Cen Extremes (C_p = "
            f"{cp_min_s}–{cp_max_s})",
            HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("Sub-λ/D targets:", "Lalande 21185 (0.978 λ/D, 2.55 pc) and "
             "V538 Aurigae (0.993 λ/D) push inside 1 λ/D."),
            ("α Cen A & B:", "Rigil Kentaurus (16.32 λ/D, r★=0.0758) and "
             "Toliman (9.39 λ/D, r★=0.0529) probe large resolved disks."),
            ("Dynamic Best VVC:", "VVC6 beats VVC4 on α Cen A & B across all d; "
             "VVC4 wins on the other 96 targets."),
        ], font_size=10.1, space_after_pt=3.6, default_lead_hex=HEX_AMBER)

        bx, by, bw, bh = s2.add_card(
            0.50, 3.40, 6.02, 2.40,
            "3. Wide-Sep 4QPM + MEFS & Sub-λ/D Validation",
            HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
        )
        w_ach = pv["fqpm_wide_vs_exact_achird"]["max_rel_err"]
        w_adj = pv["fqpm_wide_adjoint_coupling"]
        s2.add_bullets(bx, by, bw, bh, [
            ("Engine dispatch:", "FqpmSlepianEngine (deg≤76) for ρ_p ≤ 4.2 λ/D "
             "(96 stars); FqpmWideEngine (4096² FFT + Richardson) for α Cen A/B."),
            ("Achird cross-check:", f"Wide vs exact Chebyshev max rel err "
             f"{w_ach:.2e} across R=100/500 and all 4 dark currents."),
            ("α Cen & Lalande:", f"Adjoint disc err ≤ {w_adj['max_disc_rel_err']:.1e}, "
             f"EZ cov err ≤ {w_adj['max_ez_cov_rel_err']:.1e}, KKT ≤ "
             f"{w_adj['max_kkt_rel_err']:.1e}."),
        ], font_size=10.1, space_after_pt=3.6, default_lead_hex=HEX_TEAL)

        bx, by, bw, bh = s2.add_card(
            6.80, 3.40, 6.03, 2.40,
            "4. Wide-ROI Vortex + IFS (Nmax = 124) Validation",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
        )
        vw = pv["vvc_wide_r500"]
        lal_v = pv["lalande_21185_sub_ld"]["vvc_max_snr_rel_err"]
        s2.add_bullets(bx, by, bw, bh, [
            ("Shifted IFS ROI:", "Nmax = 124, nr_lyot = 96, lenslet-pitch "
             "shift_x = 9.33 & 16.33 λ/D for Toliman & Rigil Kentaurus."),
            ("Star & zodi checks:", f"0.0758 λ/D star conv err ≤ "
             f"{vw['star_0p0758_conv_max_rel_err']:.1e}; R_L=0.96 zodi vs FFT "
             f"≤ {vw['zodi_rl0p96_fft_max_rel_err']:.1e}."),
            ("Scene accuracy:", f"Hybrid EZ SNR err ≤ "
             f"{vw['max_ez_hybrid_vs_exact_snr_rel_err']:.2e}; "
             f"Lalande 21185 SNR err ≤ {lal_v:.2e}."),
        ], font_size=10.1, space_after_pt=3.6, default_lead_hex=HEX_BLUE)

        ach_err0 = pv["fqpm_wide_vs_exact_achird"]["R500"]["d_0e+00"][
            "rel_errs"
        ]["t_10"]
        lal_kkt = pv["lalande_21185_sub_ld"]["mefs_max_kkt_rel_err"]
        ver_rows = [
            ["Verification Suite (physics_verification_r500.json)", "Scope",
             "Key Accuracy Bound", "Status"],
            ["API & Wide vs Exact (Achird, 3.94 λ/D)", "R=100/500, 4 darks",
             f"t_10 err ≤ {ach_err0:.2e} (max {w_ach:.2e})", "PASS"],
            ["FqpmWideEngine Adjoint & EZ (Toliman, Rigil Kent.)",
             "9.39 & 16.32 λ/D",
             f"disc ≤ {w_adj['max_disc_rel_err']:.1e}, "
             f"EZ ≤ {w_adj['max_ez_cov_rel_err']:.1e}", "PASS"],
            ["Sub-λ/D Lalande 21185 (0.978 λ/D) & VVC Nmax=124",
             "MEFS + VVC4/VVC6",
             f"MEFS KKT ≤ {lal_kkt:.1e}; "
             f"VVC SNR ≤ {vw['max_ez_hybrid_vs_exact_snr_rel_err']:.2e}",
             "PASS"],
        ]
        s2.add_table(
            0.50, 5.96, 12.33, 0.98, ver_rows,
            [4.55, 2.15, 4.53, 1.10], font_size=8.2, left_cols=(0,),
            highlight_rows={1: (HEX_BG_TEAL, HEX_TEAL),
                            2: (HEX_BG_TEAL, HEX_TEAL),
                            3: (HEX_BG_TEAL, HEX_TEAL)},
        )
        s2.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_02.png")

        # -----------------------------------------------------------------
        # SLIDE 3: OPTICAL REGIMES & THROUGHPUT / STAR-LEAKAGE (FIG 1)
        # -----------------------------------------------------------------
        s3 = DualSlide(prs.slides.add_slide(blank))
        s3.add_header_footer(
            "Optical Regimes, Throughput & α Cen Star-Leakage Crossover", 3,
            "Figure 1 across 98 targets showing VVC4 vs VVC6 crossover on Alpha Cen A/B.",
        )
        _, h_f1 = s3.add_picture(
            FIG_DIR / "fig1_hwo_ab_targets_and_coronagraphs.png",
            0.46, 0.84, w=12.40,
        )
        card_y = 0.84 + h_f1 + 0.14
        card_h = 6.95 - card_y

        m_ep_med = 100.0 * ab0["throughput"]["mefs_opt_eta_p"]["median"]
        v4_ep_med = 100.0 * ab0["throughput"]["vvc4_eta_p_in_fov"]["median"]
        v6_ep_med = 100.0 * ab0["throughput"]["vvc6_eta_p_in_fov"]["median"]
        m_es_med = ab0["throughput"]["mefs_opt_eta_star"]["median"]
        tlal = by_tic[166646191]["dark_currents"]["0"]
        trk = by_tic[471011145]["dark_currents"]["0"]

        for cx, title, fc, bc, ac, bullets in (
            (
                0.50, "1. Tighter Tier B Inner Separations",
                HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
                [
                    ("Sample shift:", "Adding 51 Tier B stars shifts median ρ_p "
                     "from 1.63 to 1.48 λ/D (Tier B med 1.36 λ/D)."),
                    ("Wide tail:", "α Cen B (9.39 λ/D) & α Cen A (16.32 λ/D) "
                     "extend dynamic range over 16× in ρ_p and 15× in r★."),
                ],
            ),
            (
                4.70, "2. Sub-λ/D & Core Throughput Edge",
                HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
                [
                    ("98-star medians:", f"MEFS η_p = {m_ep_med:.1f}% vs "
                     f"{v4_ep_med:.1f}% (VVC4) & {v6_ep_med:.1f}% (VVC6)."),
                    ("Lalande 21185 (0.98 λ/D):", f"MEFS retains "
                     f"{100*tlal['mefs_opt_eta_p']:.1f}% vs "
                     f"{100*tlal['vvc4_eta_p_in_fov']:.1f}% (VVC4) and only "
                     f"{100*tlal['vvc6_eta_p_in_fov']:.1f}% (VVC6)!"),
                ],
            ),
            (
                8.90, "3. α Cen Star-Leakage Crossover",
                HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
                [
                    ("VVC4 ∝ r★⁴ hits α Cen:", f"On Rigil Kentaurus (r★=0.0758), "
                     f"VVC4 leak climbs to {trk['vvc4_star_leak_total']:.2e} "
                     f"({100*trk['vvc4_frac_star']:.1f}% of total variance at d=0)."),
                    ("VVC6 & MEFS:", f"VVC6 (∝ r★⁶) drops leak to "
                     f"{trk['vvc6_star_leak_total']:.2e} and beats VVC4; "
                     f"MEFS nulls to {trk['mefs_opt_eta_star']:.2e} "
                     f"(med {m_es_med:.2e})."),
                ],
            ),
        ):
            bx, by, bw, bh = s3.add_card(cx, card_y, 3.92, card_h, title, fc, bc, ac)
            s3.add_bullets(
                bx, by, bw, bh, bullets, font_size=9.4, space_after_pt=3.0,
                default_lead_hex=ac,
            )
        s3.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_03.png")

        # -----------------------------------------------------------------
        # SLIDE 4: SHOWCASE 2D COMPARISON (FIG 2 + TABLE)
        # -----------------------------------------------------------------
        s4 = DualSlide(prs.slides.add_slide(blank))
        s4.add_header_footer(
            "Showcase 2D Modal & IFS Comparison Across Extremes (R = 500)", 4,
            "2D MEFS modes, sky coupling, and VVC4/VVC6 IFS PSFs for 4 showcase stars.",
        )
        w_f2, _ = s4.add_picture(
            FIG_DIR / "fig2_showcase_2d_comparison_r500.png",
            0.42, 0.82, h=6.12,
        )
        rx = 0.42 + w_f2 + 0.18
        rw = 12.88 - rx

        sh_rows = [
            ["Target\n(ρ_p, r★)", "MEFS\n(0 / 1e-3)", "VVC4\n(0 / 1e-3)",
             "VVC6\n(0 / 1e-3)", "Spd vs\nBest VVC"],
        ]
        for tic in SHOWCASE_TICS:
            t = by_tic[tic]
            td0, td3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
            sh_rows.append([
                f"{SHOWCASE_SHORT[tic]}\n({t['rho_p_ld']:.2f}, "
                f"{t['r_star_ld']:.4f})",
                f"{_fmt_hr_compact(td0['t_mefs_opt_hr'])} /\n"
                f"{_fmt_hr_compact(td3['t_mefs_opt_hr'])} h",
                f"{_fmt_hr_compact(td0['t_vvc4_hr'])} /\n"
                f"{_fmt_hr_compact(td3['t_vvc4_hr'])} h",
                f"{_fmt_hr_compact(td0['t_vvc6_hr'])} /\n"
                f"{_fmt_hr_compact(td3['t_vvc6_hr'])} h",
                f"{td0['speedup_vs_best_vvc']:.2f}× /\n"
                f"{td3['speedup_vs_best_vvc']:.2f}×",
            ])
        s4.add_table(
            rx, 0.86, rw, 3.05, sh_rows,
            [rw * 0.27, rw * 0.18, rw * 0.18, rw * 0.19, rw * 0.18],
            font_size=8.1, left_cols=(0,),
        )

        rk0_d = by_tic[471011145]["dark_currents"]["0"]
        rk3_d = by_tic[471011145]["dark_currents"]["1e-3"]
        bx, by, bw, bh = s4.add_card(
            rx, 4.08, rw, 2.84, "Physical Takeaways Across the 4 Extremes",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, accent_side="left",
        )
        s4.add_bullets(bx, by, bw, bh, [
            ("Lalande 21185 (0.98 λ/D, sub-λ/D):", "MEFS carves a starward null "
             "inside 3 λ/D (6.4→6.6 hr) and beats VVC4 by 3.25× (d=0) to "
             "17.89× (d=10⁻³), and VVC6 by 36× to 627×."),
            ("61 UMa (1.44 λ/D, Tier A median):", "MEFS stays near 591→619 hr "
             "while VVC4 leaps 2,131→14,044 hr (22.7× slower at d=10⁻³)."),
            ("Rana (3.33 λ/D, max Tier A r★):", "Largest Tier A star (0.020); "
             "MEFS adapts to C=9.3×10¹⁰ and leads by 2.42×–6.08×."),
            ("Rigil Kentaurus (16.32 λ/D, α Cen A):",
             f"VVC6 beats VVC4 ({rk0_d['t_vvc6_hr']:.2f} vs "
             f"{rk0_d['t_vvc4_hr']:.2f} hr at d=0), yet 1-pix MEFS still wins "
             f"at {rk0_d['t_mefs_opt_hr']:.2f}–{rk3_d['t_mefs_opt_hr']:.2f} hr "
             f"({rk0_d['speedup_vs_best_vvc']:.2f}×–"
             f"{rk3_d['speedup_vs_best_vvc']:.2f}× vs VVC6)!"),
        ], font_size=9.2, space_after_pt=3.4, default_lead_hex=HEX_NAVY)
        s4.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_04.png")

        # -----------------------------------------------------------------
        # SLIDE 5: EXPOSURE TIMES ACROSS ALL 98 TARGETS (FIG 3 + TABLE)
        # -----------------------------------------------------------------
        s5 = DualSlide(prs.slides.add_slide(blank))
        s5.add_header_footer(
            "Exposure Times Across All 98 Targets & 4 Dark Currents (R = 500)",
            5,
            "Figure 3 with Tier A, Tier B, and Combined A+B quantile summary.",
        )
        w_f3, _ = s5.add_picture(
            FIG_DIR / "fig3_exposure_times_r500_by_target.png",
            0.42, 0.84, h=5.98,
        )
        rx = 0.42 + w_f3 + 0.14
        rw = 12.88 - rx

        # 13 rows in 4.35 in => row_h = 0.335 in (>= 0.21 in!)
        q_rows = [["Dark / Tier", "MEFS", "VVC4", "VVC6", "BestVVC", "Spd"]]
        hl_q: dict[int, tuple[str, str]] = {}
        r_idx = 1
        for dk in DARK_KEYS:
            d_lbl = "0" if dk == "0" else dk
            for tier_k in ("AB", "A", "B"):
                st_dk = agg[tier_k][dk]
                ts = st_dk["t_snr10_hr"]
                spd_m = st_dk["speedups"]["vs_best_vvc"]["median"]
                q_rows.append([
                    f"{d_lbl} ({tier_k})",
                    _fmt_hr_compact(ts["4qpm_mefs_opt"]["median"]),
                    _fmt_hr_compact(ts["vvc4_ifs"]["median"]),
                    _fmt_hr_compact(ts["vvc6_ifs"]["median"]),
                    _fmt_hr_compact(ts["best_vvc_ifs"]["median"]),
                    f"{spd_m:.2f}×",
                ])
                if tier_k == "AB":
                    hl_q[r_idx] = (HEX_BG_TEAL, HEX_TEAL)
                r_idx += 1

        s5.add_table(
            rx, 0.86, rw, 4.18, q_rows,
            [rw * 0.24, rw * 0.14, rw * 0.15, rw * 0.16, rw * 0.16, rw * 0.15],
            font_size=7.9, left_cols=(0,), highlight_rows=hl_q,
        )

        m0_tot = ab0["t_snr10_hr"]["4qpm_mefs_opt"]["total"] / 1e3
        m3_tot = ab3["t_snr10_hr"]["4qpm_mefs_opt"]["total"] / 1e3
        bv0_tot = ab0["t_snr10_hr"]["best_vvc_ifs"]["total"] / 1e3
        bv3_tot = ab3["t_snr10_hr"]["best_vvc_ifs"]["total"] / 1e3
        bx, by, bw, bh = s5.add_card(
            rx, 5.16, rw, 1.74, "Survey Scaling (A+B, 98 Stars)",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, accent_side="left",
            title_size=11.0,
        )
        s5.add_bullets(bx, by, bw, bh, [
            ("MEFS stability:", f"Median t_10 rises +7.1% (1.47k→1.58k hr); "
             f"total grows +6.7% ({m0_tot:.0f}k→{m3_tot:.0f}k hr)."),
            ("IFS explosion:", f"Best VVC median jumps 6.5× (4.67k→30.4k hr); "
             f"total rises {bv0_tot/1e3:.2f}M→{bv3_tot/1e3:.2f}M hr "
             f"({bv3_tot/m3_tot:.1f}× higher!)."),
        ], font_size=9.1, space_after_pt=2.8, default_lead_hex=HEX_BLUE)
        s5.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_05.png")

        # -----------------------------------------------------------------
        # SLIDE 6: CUMULATIVE YIELD & R=500 SPEEDUP AMPLIFICATION (FIG 4)
        # -----------------------------------------------------------------
        s6 = DualSlide(prs.slides.add_slide(blank))
        s6.add_header_footer(
            "Cumulative Yield & Why R = 500 Amplifies MEFS's Speedup", 6,
            "Figure 4 and Tiers A+B yield table up to 10,000 hr.",
        )
        f4_path = FIG_DIR / "fig4_cumulative_yield_and_speedup_r500.png"
        arr_f4 = mpimg.imread(str(f4_path))
        asp_f4 = arr_f4.shape[1] / arr_f4.shape[0]
        w_f4 = min(12.40, 4.35 * asp_f4)
        x_f4 = 0.5 * (SLIDE_W_IN - w_f4)
        _, h_f4 = s6.add_picture(f4_path, x_f4, 0.80, w=w_f4)
        ty = 0.80 + h_f4 + 0.12
        th = 6.96 - ty

        caps_show = ("10", "50", "100", "300", "500", "1000", "3000", "10000")
        y_rows = [[
            "Architecture (Dark)", "≤10h", "≤50h", "≤100h", "≤300h",
            "≤500h", "≤1kh", "≤3kh", "≤10kh", "Med Spd (A+B)",
        ]]
        y_specs = (
            ("4QPM + MEFS (d=0)", "0", "4qpm_mefs_opt", "1.00× (ref)"),
            ("4QPM + MEFS (d=10⁻³)", "1e-3", "4qpm_mefs_opt", "1.00× (ref)"),
            ("Best VVC + IFS (d=0)", "0", "best_vvc_ifs",
             f"{ab0['speedups']['vs_best_vvc']['median']:.2f}× slower"),
            ("Best VVC + IFS (d=10⁻⁴)", "1e-4", "best_vvc_ifs",
             f"{ab4['speedups']['vs_best_vvc']['median']:.2f}× slower"),
            ("Best VVC + IFS (d=10⁻³)", "1e-3", "best_vvc_ifs",
             f"{ab3['speedups']['vs_best_vvc']['median']:.2f}× slower"),
            ("VVC6 + IFS (d=0 / 10⁻³)", "0", "vvc6_ifs",
             f"{ab0['speedups']['vs_vvc6']['median']:.1f}–"
             f"{ab3['speedups']['vs_vvc6']['median']:.1f}× slower"),
        )
        for lbl, dk, ak, spd in y_specs:
            yc = agg["AB"][dk]["yield_counts"][ak]
            if lbl.startswith("VVC6"):
                yc3 = agg["AB"]["1e-3"]["yield_counts"]["vvc6_ifs"]
                vals = [f"{yc[c]}/{yc3[c]}" for c in caps_show]
            else:
                vals = [str(yc[c]) for c in caps_show]
            y_rows.append([lbl] + vals + [spd])

        s6.add_table(
            0.50, ty, 12.33, th, y_rows,
            [2.60, 0.80, 0.80, 0.86, 0.86, 0.86, 0.86, 0.86, 0.90, 2.93],
            font_size=8.2, left_cols=(0,),
            highlight_rows={1: (HEX_BG_TEAL, HEX_TEAL),
                            2: (HEX_BG_TEAL, HEX_TEAL)},
            header_pad_mult=1.28,
        )
        s6.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_06.png")

        # -----------------------------------------------------------------
        # SLIDE 7: NOISE VARIANCE BUDGETS ACROSS 98 STARS (FIG 5)
        # -----------------------------------------------------------------
        s7 = DualSlide(prs.slides.add_slide(blank))
        s7.add_header_footer(
            "Noise Variance Budgets Across All 98 Stars at R = 500", 7,
            "Figure 5 variance breakdown across 98 stars sorted by separation.",
        )
        w_f5, _ = s7.add_picture(
            FIG_DIR / "fig5_noise_budget_regimes_r500.png",
            0.44, 0.82, h=6.12,
        )
        rx = 0.44 + w_f5 + 0.18
        rw = 12.88 - rx

        vm0, vm3 = ab0["variance_medians"], ab3["variance_medians"]
        tol0 = by_tic[TOLIMAN_TIC]["dark_currents"]["0"]
        for cy, ch, title, fc, bc, ac, blts in (
            (
                0.86, 1.94, "1. MEFS Remains Dust-Limited at R=500",
                HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
                [
                    ("d=0 median (A+B):",
                     f"Exozodi {100*vm0['mefs_opt']['ez3z']:.1f}%, "
                     f"Zodi {100*vm0['mefs_opt']['zodi']:.1f}%, "
                     f"Planet {100*vm0['mefs_opt']['planet']:.1f}%, "
                     f"Star {100*vm0['mefs_opt']['star']:.1f}%."),
                    ("d=10⁻³ median:",
                     f"Dark noise is only {100*vm3['mefs_opt']['dark']:.1f}% "
                     f"({100*aa3['variance_medians']['mefs_opt']['dark']:.1f}% "
                     f"Tier A, "
                     f"{100*bb3['variance_medians']['mefs_opt']['dark']:.1f}% "
                     "Tier B) on 1 pixel / λ bin."),
                ],
            ),
            (
                2.94, 2.02, "2. IFS Hits an R=500 Dark-Current Wall",
                HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON,
                [
                    ("Pixel multiplier:", f"VVC4 spreads flux over {n4_med:.0f} pix "
                     f"(VVC6: {n6_med:.0f} pix) at 4 pix/lenslet."),
                    ("d=10⁻³ median dark:", f"Surges to {100*vm3['vvc4']['dark']:.1f}% "
                     f"in VVC4 and {100*vm3['vvc6']['dark']:.1f}% in VVC6!"),
                    ("5× spectral dilution:", "At R=500, photon rates drop 5× "
                     "while 4×d per lenslet stays fixed."),
                ],
            ),
            (
                5.10, 1.82, "3. Starlight Control Across 0.98–16.3 λ/D",
                HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
                [
                    ("MEFS adaptive null:",
                     f"Reaches C_raw = {_fmt_sci_unicode(rk0_d['mefs_opt_raw_contrast'])} "
                     "on Rigil Kentaurus, holding Rigil K. star variance at "
                     f"{100*rk0_d['mefs_opt_frac_star']:.2f}%."),
                    ("VVC4 vs VVC6:",
                     f"VVC4 star variance jumps to {100*rk0_d['vvc4_frac_star']:.1f}% "
                     f"on α Cen A and {100*tol0['vvc4_frac_star']:.1f}% on "
                     "α Cen B, triggering VVC6 win."),
                ],
            ),
        ):
            bx, by, bw, bh = s7.add_card(
                rx, cy, rw, ch, title, fc, bc, ac,
                accent_side="left", title_size=11.4,
            )
            s7.add_bullets(
                bx, by, bw, bh, blts, font_size=9.3, space_after_pt=3.0,
                default_lead_hex=ac,
            )
        s7.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_07.png")

        # -----------------------------------------------------------------
        # SLIDE 8: R=500 vs R=100 SCALING & SENSITIVITY (FIG 6)
        # -----------------------------------------------------------------
        s8 = DualSlide(prs.slides.add_slide(blank))
        s8.add_header_footer(
            "R = 500 vs. R = 100 Scaling, Solvers & Lyot-Stop Sensitivity", 8,
            "Figure 6 showing Tier A R500/R100 ratios, MEFS strategies, and R_L=0.96.",
        )
        _, h_f6 = s8.add_picture(
            FIG_DIR / "fig6_r500_vs_r100_and_sensitivity.png",
            0.46, 0.84, w=12.40,
        )
        cy = 0.84 + h_f6 + 0.14
        ch = 6.95 - cy

        rm_3 = r5v1["1e-3"]["t_r500_over_r100"]["4qpm_mefs_opt"]
        r4_3 = r5v1["1e-3"]["t_r500_over_r100"]["vvc4_ifs"]
        r6_3 = r5v1["1e-3"]["t_r500_over_r100"]["vvc6_ifs"]
        fx0 = ab0["strategy_ratio"]["fixed_1e9_over_opt"]
        na0 = ab0["strategy_ratio"]["naive_over_opt"]
        l4_0_p = 100.0 * (ab0["lyot_0p96_ratio"]["vvc4"]["median"] - 1.0)
        l4_3_p = 100.0 * (ab3["lyot_0p96_ratio"]["vvc4"]["median"] - 1.0)
        l6_0_p = 100.0 * (ab0["lyot_0p96_ratio"]["vvc6"]["median"] - 1.0)
        l6_3_p = 100.0 * (ab3["lyot_0p96_ratio"]["vvc6"]["median"] - 1.0)
        rk_fx0 = rk0_d["t_mefs_1e9_hr"] / rk0_d["t_mefs_opt_hr"]
        tol_rl0 = tol0["t_vvc4_rl096_hr"] / tol0["t_vvc4_hr"]
        tol_v4_s = tol0["t_vvc4_rl096_hr"] / tol0["t_mefs_opt_hr"]
        tol_v6_s = tol0["speedup_vs_best_vvc"]

        for cx, title, fc, bc, ac, blts in (
            (
                0.50, "1. R=500 vs R=100 (47 Tier A)",
                HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
                [
                    ("d=0 baseline:", "Exact 5.00× across all 3 architectures "
                     "(photon-only 5× narrower Δλ)."),
                    ("d=10⁻³ scaling:", f"MEFS hugs 5.0× at {rm_3['median']:.2f}× "
                     f"(max {rm_3['max']:.2f}×), while VVC4 jumps to "
                     f"{r4_3['median']:.2f}× (max {r4_3['max']:.1f}×) and VVC6 "
                     f"to {r6_3['median']:.2f}× (max {r6_3['max']:.1f}×)!"),
                ],
            ),
            (
                4.70, "2. MEFS Solver Check (98 Stars)",
                HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER,
                [
                    ("Naive matched filter:", f"Fails by {na0['median']:.0f}× "
                     f"median (up to {na0['max']:.0f}×) due to Stage-1 leak."),
                    ("Fixed 10⁹ contrast:", f"{fx0['min']:.2f}–{fx0['max']:.2f}× "
                     f"slower (med {fx0['median']:.2f}×); loses {rk_fx0:.2f}× on "
                     "Rigil Kentaurus where opt adapts to "
                     f"C={_fmt_sci_unicode(rk0_d['mefs_opt_raw_contrast'])}."),
                ],
            ),
            (
                8.90, "3. Vortex R_L = 0.96 (98 Stars)",
                HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON,
                [
                    ("Median penalty:", f"VVC4 +{l4_0_p:.1f}% (d=0) to "
                     f"+{l4_3_p:.1f}% (d=10⁻³); VVC6 +{l6_0_p:.1f}% to "
                     f"+{l6_3_p:.1f}%."),
                    ("α Cen B quirk:", "On Toliman (d=0), VVC4 R_L=0.96 cuts "
                     f"r★⁴ leak slightly faster than η_p ({tol_rl0:.3f}×), yet "
                     f"MEFS leads VVC4 by {tol_v4_s:.2f}× "
                     f"(Best VVC6 by {tol_v6_s:.2f}×)."),
                ],
            ),
        ):
            bx, by, bw, bh = s8.add_card(cx, cy, 3.92, ch, title, fc, bc, ac)
            s8.add_bullets(
                bx, by, bw, bh, blts, font_size=9.3, space_after_pt=3.0,
                default_lead_hex=ac,
            )
        s8.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_08.png")

        # -----------------------------------------------------------------
        # SLIDE 9: TOP-15 FASTEST TARGETS & ALPHA CEN CROSSOVER TABLE
        # -----------------------------------------------------------------
        s9 = DualSlide(prs.slides.add_slide(blank))
        s9.add_header_footer(
            "Top-15 Fastest Tiers A+B Targets (R = 500) & α Cen VVC6 Crossover",
            9,
            "Top 15 stars sorted by MEFS d=0 t_10 plus Alpha Cen crossover table.",
        )
        sorted_m = sorted(
            targets, key=lambda x: x["dark_currents"]["0"]["t_mefs_opt_hr"]
        )
        t15_rows = [[
            "#", "Target", "Tier", "H", "ρ_p",
            "MEFS (0 / 1e-3)", "VVC4 (0 / 1e-3)", "VVC6 (0 / 1e-3)",
            "Spd vs Best",
        ]]
        for idx_r, t in enumerate(sorted_m[:15], start=1):
            d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
            t15_rows.append([
                str(idx_r),
                t["hostname"],
                t["target_group"],
                f"{t['hmag']:.2f}",
                f"{t['rho_p_ld']:.2f}",
                f"{d0['t_mefs_opt_hr']:.2f} / {d3['t_mefs_opt_hr']:.2f}",
                f"{_fmt_hr_compact(d0['t_vvc4_hr'])} / "
                f"{_fmt_hr_compact(d3['t_vvc4_hr'])}",
                f"{_fmt_hr_compact(d0['t_vvc6_hr'])} / "
                f"{_fmt_hr_compact(d3['t_vvc6_hr'])}",
                f"{d0['speedup_vs_best_vvc']:.2f}× / "
                f"{d3['speedup_vs_best_vvc']:.2f}×",
            ])

        s9.add_table(
            0.44, 0.84, 8.95, 6.10, t15_rows,
            [0.32, 1.56, 0.44, 0.54, 0.56, 1.32, 1.36, 1.44, 1.41],
            font_size=7.9, left_cols=(1,),
        )

        # Right-side Alpha Cen crossover table + Speedup outliers card
        bx, by, bw, bh = s9.add_card(
            9.54, 0.84, 3.34, 3.04, "α Cen A & B: VVC6 > VVC4 Crossover",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, title_size=10.8,
        )
        ac_rows = [
            ["Star (r★)", "d", "VVC4", "VVC6", "MEFS"],
        ]
        for tic_ac, nm_ac in ((471011144, "Toliman\n(0.053)"),
                              (471011145, "Rigil K.\n(0.076)")):
            tac = by_tic[tic_ac]
            for dk_ac in ("0", "1e-3"):
                dc_ac = tac["dark_currents"][dk_ac]
                ac_rows.append([
                    nm_ac if dk_ac == "0" else "  (d=1e-3)",
                    "0" if dk_ac == "0" else "1e-3",
                    f"{dc_ac['t_vvc4_hr']:.2f}",
                    f"{dc_ac['t_vvc6_hr']:.2f}",
                    f"{dc_ac['t_mefs_opt_hr']:.2f}",
                ])
        s9.add_table(
            bx, by + 0.02, bw, 1.85, ac_rows,
            [bw * 0.30, bw * 0.16, bw * 0.18, bw * 0.18, bw * 0.18],
            font_size=7.5, left_cols=(0,),
            highlight_rows={1: (HEX_BG_TEAL, HEX_TEAL),
                            3: (HEX_BG_TEAL, HEX_TEAL)},
        )
        ac_spds = [
            by_tic[tc_ac]["dark_currents"][dk_ac]["speedup_vs_best_vvc"]
            for tc_ac in (TOLIMAN_TIC, 471011145)
            for dk_ac in ("0", "1e-3")
        ]
        s9.add_textbox(
            bx, by + 1.92, bw, 0.52,
            "VVC6 cuts α Cen star leak ~1000× vs VVC4, winning 2/98 targets "
            f"(yet MEFS remains {min(ac_spds):.2f}×–{max(ac_spds):.2f}× faster).",
            font_size=8.6, color_hex=HEX_SLATE_DARK,
        )

        top_sp = sorted(
            targets,
            key=lambda x: x["dark_currents"]["1e-3"]["speedup_vs_best_vvc"],
            reverse=True,
        )[:3]
        bx, by, bw, bh = s9.add_card(
            9.54, 4.02, 3.34, 2.92, "Extreme R=500 Regimes (d=10⁻³)",
            HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, title_size=10.8,
        )
        s9.add_bullets(bx, by, bw, bh, [
            (f"{top_sp[0]['hostname']} (Tier B):",
             f"{top_sp[0]['dark_currents']['1e-3']['speedup_vs_best_vvc']:.2f}× "
             f"vs VVC4 ({top_sp[0]['dark_currents']['1e-3']['speedup_vs_vvc6']:.0f}× "
             f"vs VVC6) at ρ = {top_sp[0]['rho_p_ld']:.2f} λ/D."),
            (f"{top_sp[1]['hostname']} & {top_sp[2]['hostname']}:",
             f"{top_sp[1]['dark_currents']['1e-3']['speedup_vs_best_vvc']:.2f}× "
             f"and {top_sp[2]['dark_currents']['1e-3']['speedup_vs_best_vvc']:.2f}× "
             "vs Best VVC."),
            ("Sub-10 hr (5 targets):",
             f"Toliman ({tol0['t_mefs_opt_hr']:.2f}h), "
             f"Rigil Kent. ({rk0_d['t_mefs_opt_hr']:.2f}h), "
             "Lalande 21185 (6.35h), 61 Cyg B/A (7.15/8.86h) vs 2 for Best VVC."),
        ], font_size=8.9, space_after_pt=3.4, default_lead_hex=HEX_TEAL)
        s9.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_09.png")

        # -----------------------------------------------------------------
        # SLIDE 10: EXECUTIVE CONCLUSIONS & HWO IMPLICATIONS
        # -----------------------------------------------------------------
        s10 = DualSlide(prs.slides.add_slide(blank))
        s10.add_header_footer(
            "Executive Conclusions & HWO High-Resolution NIR Implications",
            10,
            "Strategic conclusions for HWO R=500 spectroscopy across 98 stars.",
        )

        tot_m3 = ab3["t_snr10_hr"]["4qpm_mefs_opt"]["total"]
        tot_b3 = ab3["t_snr10_hr"]["best_vvc_ifs"]["total"]
        amp_b = r5v1["1e-3"]["speedup_amplification"]["vs_best_vvc_med"]
        kpis = [
            (
                f"{sp0:.2f}× – {sp3:.2f}×", "A+B Median Speedup",
                f"Tier A: {aa0['speedups']['vs_best_vvc']['median']:.2f}→"
                f"{aa3['speedups']['vs_best_vvc']['median']:.2f}× | "
                f"Tier B: {bb0['speedups']['vs_best_vvc']['median']:.2f}→"
                f"{bb3['speedups']['vs_best_vvc']['median']:.2f}×",
                HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE,
            ),
            (
                f"{y100_m} vs. {y100_b3}–{y100_b0}", "A+B Yield @ ≤ 100 hr",
                f"3.0× more stars at d=10⁻³\n"
                f"({ab3['yield_counts']['4qpm_mefs_opt']['1000']} vs "
                f"{ab3['yield_counts']['best_vvc_ifs']['1000']} at ≤ 1000 hr)",
                HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL,
            ),
            (
                f"{100*vm3['mefs_opt']['dark']:.1f}% vs "
                f"{100*vm3['vvc4']['dark']:.0f}–{100*vm3['vvc6']['dark']:.0f}%",
                "Dark Noise Share (d=10⁻³)",
                "MEFS t_500/t_100 = 5.18× (5× limit)\n"
                "vs 13.7× (VVC4) & 17.8× (VVC6)",
                HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED,
            ),
            (
                f"{tot_m3/1e3:.0f}k vs {tot_b3/1e6:.2f}M hr",
                "98-Star Total Time (d=10⁻³)",
                f"{tot_b3/tot_m3:.2f}× total survey savings vs Best VVC\n"
                f"({amp_b:.2f}× R=500 speedup amplification)",
                HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY,
            ),
        ]
        for i, (big, hdr, sub, col, fc, bc) in enumerate(kpis):
            px = 0.50 + i * 3.13
            s10.add_rect(px, 0.92, 2.94, 1.98, fc, bc, line_pt=1.2, rounded=True)
            s10.add_rect(px + 0.02, 0.92, 2.90, 0.075, col)
            s10.add_textbox(
                px + 0.06, 1.10, 2.82, 0.46, big, font_size=17.5,
                bold=True, color_hex=col, align="center",
            )
            s10.add_textbox(
                px + 0.06, 1.66, 2.82, 0.30, hdr, font_size=10.6,
                bold=True, color_hex=HEX_SLATE_DARK, align="center",
            )
            s10.add_textbox(
                px + 0.06, 2.02, 2.82, 0.78, sub, font_size=9.3,
                color_hex=HEX_SLATE_MID, align="center",
            )

        c_raw_0 = [t["dark_currents"]["0"]["mefs_opt_raw_contrast"] for t in targets]
        c_min_s = _fmt_sci_unicode(min(c_raw_0), 1)
        c_max_s = _fmt_sci_unicode(max(c_raw_0), 1)
        bx, by, bw, bh = s10.add_card(
            0.50, 3.14, 6.02, 3.74, "Key R = 500 Tiers A+B Conclusions",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, accent_side="left",
            title_size=13.0,
        )
        s10.add_bullets(bx, by, bw, bh, [
            ("5× resolution leverages MEFS 2.8×:", "Moving R=100→500 on Tier A "
             f"multiplies MEFS speedup vs Best VVC from 6.01× to "
             f"{aa3['speedups']['vs_best_vvc']['median']:.2f}× at d=10⁻³ "
             f"({ab3['speedups']['vs_best_vvc']['median']:.2f}× Tiers A+B; "
             f"{bb3['speedups']['vs_best_vvc']['median']:.2f}× Tier B)."),
            ("Sub-λ/D & Tier B accessibility:", "1-pix SMF readout holds dark "
             f"variance at {100*vm3['mefs_opt']['dark']:.1f}% while VVC4/VVC6 "
             f"hit {100*vm3['vvc4']['dark']:.0f}–{100*vm3['vvc6']['dark']:.0f}%, "
             "keeping Lalande 21185 at 6.6 hr at R=500."),
            ("Dynamic VVC4/VVC6 crossover:", "VVC6 beats VVC4 on α Cen A/B "
             "(r★ = 0.053–0.076 λ/D), while VVC4 wins on 96/98 stars; MEFS "
             "beats the best Vortex on all 98 targets."),
            ("Adaptive contrast is critical:", "Joint optimization adapts C_raw "
             f"across 4 orders ({c_min_s} to {c_max_s}), "
             f"beating fixed-10⁹ up to {fx0['max']:.2f}×."),
        ], font_size=10.3, space_after_pt=5.4, default_lead_hex=HEX_NAVY)

        bx, by, bw, bh = s10.add_card(
            6.80, 3.14, 6.03, 3.74, "Architecture & Roadmap Implications",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, accent_side="left",
            title_size=13.0,
        )
        s10.add_bullets(bx, by, bw, bh, [
            ("SMF spectrographs for R ≥ 500:", "At R = 500–3000 (O₂, H₂O, CH₄ "
             "bands), detector dark current dominates IFS; photonic-lantern / "
             "MEFS SMF coupling avoids the ~100-pixel dark-current tax."),
            ("1. Broadband chromaticity:", "Extend 4QPM phase & modal matching "
             "across 15–20% H-band passbands and simultaneous R=500 bins."),
            ("2. WFE, jitter & self-calibration:", "Inject HWO WFE/pointing "
             "jitter and verify starlight sensing using rejected 4QPM ports."),
            ("3. Segmented pupil & Tier C:", "Generalize both engines to HWO "
             "hex-segmented apertures and full 164-star multi-band survey."),
        ], font_size=10.3, space_after_pt=5.4, default_lead_hex=HEX_BLUE)
        s10.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_10.png")

    prs.save(str(OUT_PPTX))


# -----------------------------------------------------------------------------
# 4. Comprehensive Markdown Report (<= 100 chars per line)
# -----------------------------------------------------------------------------
def build_markdown_report(comp: dict[str, Any]) -> None:
    """Write comprehensive R=500 Tiers A+B report with all lines <= 100 chars."""
    agg = comp["aggregate_stats"]
    r5v1 = comp["r500_vs_r100_tier_a"]
    pv = comp["physics_verification"]
    c = comp["metadata"]["catalog_constants"]
    targets = comp["targets"]
    by_tic = {t["tic_id_num"]: t for t in targets}

    rhos = np.array([t["rho_p_ld"] for t in targets])
    rstars = np.array([t["r_star_ld"] for t in targets])
    hmags = np.array([t["hmag"] for t in targets])
    dists = np.array([t["sy_dist"] for t in targets])

    lines: list[str] = []

    def add(txt: str = "") -> None:
        lines.append(txt)

    def add_para(txt: str) -> None:
        wrapped = textwrap.fill(
            txt, width=100, break_long_words=False, break_on_hyphens=False
        )
        lines.extend(wrapped.splitlines())

    def add_bullet(txt: str) -> None:
        wrapped = textwrap.fill(
            txt, width=100, initial_indent="- ", subsequent_indent="  ",
            break_long_words=False, break_on_hyphens=False,
        )
        lines.extend(wrapped.splitlines())

    ab0, ab4, ab3 = agg["AB"]["0"], agg["AB"]["1e-4"], agg["AB"]["1e-3"]
    aa0, aa3 = agg["A"]["0"], agg["A"]["1e-3"]
    bb0, bb3 = agg["B"]["0"], agg["B"]["1e-3"]

    neff_all = [
        t["dark_currents"][dk][f"{arch}_n_eff_pixels"]
        for t in targets
        for dk in DARK_KEYS
        for arch in ("vvc4", "vvc6")
    ]
    neff_min_i = int(round(min(neff_all)))
    neff_max_i = int(round(max(neff_all)))

    add("# HWO Tiers A+B R=500 Trade Study: 4QPM+MEFS vs. VVC4/VVC6+IFS (1.65 um)")
    add("")
    add("## 1. Executive Summary")
    add("")
    add_para(
        f"Across all 98 NASA ExEP Tiers A+B stars (47 Tier A + 51 Tier B) at "
        f"`lambda = {c['lambda_um']:.2f} um`, spectral resolution "
        f"`R = {c['spectral_resolution_r']:.0f}` (`dlam = {c['dlam_um']:.4f} um`), "
        f"and `D = {c['d_tel_m']:.1f} m`, `4QPM+MEFS` achieves a median exposure-time "
        f"speedup of **{ab0['speedups']['vs_best_vvc']['median']:.2f}x** (at `d = 0`) "
        f"to **{ab3['speedups']['vs_best_vvc']['median']:.2f}x** (at `d = 1e-3 e-/pix/s`, "
        f"up to **{ab3['speedups']['vs_best_vvc']['max']:.2f}x**) over the per-target "
        f"best Vortex+IFS (`VVC4` on 96 targets, `VVC6` on Rigil Kentaurus and Toliman), "
        f"and **{ab0['speedups']['vs_vvc6']['median']:.2f}x** to "
        f"**{ab3['speedups']['vs_vvc6']['median']:.2f}x** over `VVC6+IFS`."
    )
    add("")
    rm3_med = r5v1["1e-3"]["t_r500_over_r100"]["4qpm_mefs_opt"]["median"]
    r43_med = r5v1["1e-3"]["t_r500_over_r100"]["vvc4_ifs"]["median"]
    r63_med = r5v1["1e-3"]["t_r500_over_r100"]["vvc6_ifs"]["median"]
    r63_max = r5v1["1e-3"]["t_r500_over_r100"]["vvc6_ifs"]["max"]
    sp_r100_3 = r5v1["1e-3"]["r100_tier_a_speedups"]["vs_best_vvc"]["median"]
    add_para(
        "Increasing spectral resolution 5x from `R = 100` to `R = 500` reduces planet and "
        "sky photon rates per channel 5x while keeping detector dark current fixed, acting "
        "as a 5x dark-current lever against multi-pixel IFS. Across the 47 Tier A stars at "
        f"`d = 1e-3`, `t_R500 / t_R100` stays at **{rm3_med:.2f}x** "
        f"for 1-pixel `4QPM+MEFS` (hugging the `5.0x` photon-only baseline) versus "
        f"**{r43_med:.2f}x** for `VVC4+IFS` and **{r63_med:.2f}x** for "
        f"`VVC6+IFS` (up to `{r63_max:.2f}x`), amplifying Tier A median speedup from "
        f"`{sp_r100_3:.2f}x` (`R=100`) to "
        f"**{aa3['speedups']['vs_best_vvc']['median']:.2f}x** (`R=500`)."
    )
    add("")
    add("Headline 98-target survey metrics:")
    add("")
    ab5_sp = agg["AB"]["1e-5"]["speedups"]["vs_best_vvc"]["median"]
    add_bullet(
        f"**Combined A+B (98 stars) Speedup**: `{ab0['speedups']['vs_best_vvc']['median']:.2f}x` "
        f"(`d=0`), `{ab5_sp:.2f}x` (`1e-5`), "
        f"`{ab4['speedups']['vs_best_vvc']['median']:.2f}x` (`1e-4`), "
        f"`{ab3['speedups']['vs_best_vvc']['median']:.2f}x` (`1e-3`) vs. Best VVC."
    )
    aa3_sp = aa3["speedups"]["vs_best_vvc"]
    bb3_sp = bb3["speedups"]["vs_best_vvc"]
    add_bullet(
        f"**Tier A (47) vs Tier B (51) at `d=1e-3`**: Tier A median speedup "
        f"`{aa3_sp['median']:.2f}x` (range `{aa3_sp['min']:.2f}-{aa3_sp['max']:.2f}x`); "
        f"Tier B median speedup `{bb3_sp['median']:.2f}x` "
        f"(range `{bb3_sp['min']:.2f}-{bb3_sp['max']:.2f}x`)."
    )
    add_bullet(
        f"**Survey Yield (`<= 100 hr` / `<= 500 hr` / `<= 1000 hr`, A+B)**: `4QPM+MEFS` reaches "
        f"**{ab3['yield_counts']['4qpm_mefs_opt']['100']} / "
        f"{ab3['yield_counts']['4qpm_mefs_opt']['500']} / "
        f"{ab3['yield_counts']['4qpm_mefs_opt']['1000']}** stars at `d=1e-3` vs. "
        f"**{ab0['yield_counts']['best_vvc_ifs']['100']} / "
        f"{ab0['yield_counts']['best_vvc_ifs']['500']} / "
        f"{ab0['yield_counts']['best_vvc_ifs']['1000']}** (`d=0`) dropping to "
        f"**{ab3['yield_counts']['best_vvc_ifs']['100']} / "
        f"{ab3['yield_counts']['best_vvc_ifs']['500']} / "
        f"{ab3['yield_counts']['best_vvc_ifs']['1000']}** (`d=1e-3`) for Best VVC."
    )
    dm3_pct = 100.0 * ab3["variance_medians"]["mefs_opt"]["dark"]
    d43_pct = 100.0 * ab3["variance_medians"]["vvc4"]["dark"]
    d63_pct = 100.0 * ab3["variance_medians"]["vvc6"]["dark"]
    add_bullet(
        f"**Detector Footprint**: `4QPM+MEFS` uses `1` pixel per bin (`{dm3_pct:.1f}%` "
        f"median dark variance at `d=1e-3`), whereas Vortex+IFS spans `~{neff_min_i}-{neff_max_i}` "
        f"pixels (`{d43_pct:.1f}%` VVC4, `{d63_pct:.1f}%` VVC6 dark variance)."
    )
    add("")

    add("## 2. Methodology, 98-Star Catalog & Optical Engines")
    add("")
    add_bullet(
        f"**Catalog & Photometry**: All 98 `target_group in ('A','B')` stars from NASA ExEP "
        f"`di_stars_exep` (`D = {c['d_tel_m']:.1f} m`, `lambda = {c['lambda_um']:.2f} um`, "
        f"`R = {c['spectral_resolution_r']:.0f}`, `eta_sys = {c['eta_sys']:.2f}`). "
        "88/98 use MAST TICv8 2MASS `Hmag` (44 Tier A, 44 Tier B); 10/98 use Mamajek `(V-H)(Teff)`."
    )
    add_bullet(
        f"**Sample Ranges (98 stars)**: `d = {dists.min():.2f}-{dists.max():.2f} pc` "
        f"(med `{np.median(dists):.2f}`); `H = {hmags.min():.2f}-{hmags.max():.2f}` "
        f"(med `{np.median(hmags):.2f}`); `rho_p = {rhos.min():.3f}-{rhos.max():.3f} l/D` "
        f"(med `{np.median(rhos):.3f}`); `r_star = {rstars.min():.5f}-{rstars.max():.5f} l/D` "
        f"(med `{np.median(rstars):.5f}`)."
    )
    add_bullet(
        "**4QPM + MEFS**: `FqpmSlepianEngine` (Chebyshev `max_deg=76`) for `rho_p <= 4.2 l/D` "
        "(96 stars) and `FqpmWideEngine` (antialiased `4096^2` FFT + Richardson) for "
        "`Rigil Kentaurus` (`16.32 l/D`) and `Toliman` (`9.39 l/D`), coupled to `K = 90` "
        "Slepian modes in a `3 l/D` aperture (`1` pixel/bin)."
    )
    add_bullet(
        "**VVC4 / VVC6 + IFS**: Exact Zernike-Hankel Vortex (`R_L=1.00` baseline, `R_L=0.96` "
        "check) feeding a `45x45` lenslet IFS (`1/3 l/D` pitch, `4x4` GL sub-quadrature, "
        "`4` pix/lenslet), using shifted wide-ROI (`Nmax=124`, `nr_lyot=96`, "
        "`shift_x = 16.33, 9.33 l/D`) on Alpha Cen A/B."
    )
    add("")

    add("## 3. Physics & Numerical Verification Summary")
    add("")
    add_para(
        "All 5 wide-separation, sub-lambda/D, and R=500 verification suites in "
        "`physics_verification_r500.json` passed (`all_passed=true`):"
    )
    add("")
    add("| Verification Suite | Scope | Key Metric | Status |")
    add("| --- | --- | --- | --- |")
    add(
        f"| `api_backwards_compat` | `FqpmSlepianEngine` API | Backwards compat | "
        f"{'PASS' if pv['api_backwards_compat']['passed'] else 'FAIL'} |"
    )
    add(
        f"| `fqpm_wide_vs_exact_achird` | `3.94 l/D`, R=100/500 | Max rel err "
        f"`{pv['fqpm_wide_vs_exact_achird']['max_rel_err']:.2e}` | PASS |"
    )
    wa = pv["fqpm_wide_adjoint_coupling"]
    add(
        f"| `fqpm_wide_adjoint` | Toliman & Rigil K. | "
        f"Disc `{wa['max_disc_rel_err']:.1e}`, EZ `{wa['max_ez_cov_rel_err']:.1e}`, "
        f"KKT `{wa['max_kkt_rel_err']:.1e}` | PASS |"
    )
    la = pv["lalande_21185_sub_ld"]
    add(
        f"| `lalande_21185_sub_ld` | `0.978 l/D`, MEFS+VVC | "
        f"KKT `{la['mefs_max_kkt_rel_err']:.1e}`, "
        f"VVC SNR `{la['vvc_max_snr_rel_err']:.2e}` | PASS |"
    )
    vw = pv["vvc_wide_r500"]
    add(
        f"| `vvc_wide_r500` | `Nmax=124`, `R_L=0.96` | "
        f"Star `{vw['star_0p0758_conv_max_rel_err']:.1e}`, "
        f"Zodi `{vw['zodi_rl0p96_fft_max_rel_err']:.1e}`, "
        f"EZ `{vw['max_ez_hybrid_vs_exact_snr_rel_err']:.1e}` | PASS |"
    )
    add("")

    add("## 4. Aggregate Exposure Times, Speedups & Survey Yield")
    add("")
    for tier_k, tier_title in (
        ("AB", "4.1 Combined Tiers A+B (All 98 Stars)"),
        ("A", "4.2 Tier A (47 Stars)"),
        ("B", "4.3 Tier B (51 Stars)"),
    ):
        add(f"### {tier_title}")
        add("")
        add("| Dark | Architecture | Min | Q25 | Median | Q75 | Max | Total [hr] |")
        add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for dk in DARK_KEYS:
            d_s = "0" if dk == "0" else dk
            for ak, anm in (
                ("4qpm_mefs_opt", "4QPM+MEFS (opt)"),
                ("4qpm_mefs_1e9", "4QPM+MEFS (1e9)"),
                ("vvc4_ifs", "VVC4+IFS (R_L=1)"),
                ("vvc6_ifs", "VVC6+IFS (R_L=1)"),
                ("best_vvc_ifs", "Best VVC+IFS"),
            ):
                q = agg[tier_k][dk]["t_snr10_hr"][ak]
                add(
                    f"| `{d_s}` | {anm} | {q['min']:.2f} | {q['q25']:.1f} | "
                    f"{q['median']:.1f} | {q['q75']:.1f} | {q['max']:,.0f} | "
                    f"{q['total']:,.1f} |"
                )
        add("")
        add(f"**Speedups (`{tier_k}`)**:")
        add("")
        add("| Dark | Comparison | Min | Q25 | Median | Q75 | Max | Total Ratio |")
        add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for dk in DARK_KEYS:
            d_s = "0" if dk == "0" else dk
            for sk, snm in (
                ("vs_best_vvc", "Best VVC / MEFS"),
                ("vs_vvc4", "VVC4 / MEFS"),
                ("vs_vvc6", "VVC6 / MEFS"),
            ):
                sq = agg[tier_k][dk]["speedups"][sk]
                add(
                    f"| `{d_s}` | {snm} | {sq['min']:.2f}x | {sq['q25']:.2f}x | "
                    f"{sq['median']:.2f}x | {sq['q75']:.2f}x | {sq['max']:.2f}x | "
                    f"{sq['total_time_ratio']:.2f}x |"
                )
        add("")

    add("### 4.4 Cumulative Survey Yield Across All 12 Exposure Caps")
    add("")
    for tier_k, n_tot in (("AB", 98), ("A", 47), ("B", 51)):
        add(f"Yield out of {n_tot} stars (`{tier_k}`):")
        add("")
        add(
            "| Dark | Arch | 1h | 5h | 10h | 20h | 50h | 100h | "
            "200h | 300h | 500h | 1kh | 3kh | 10kh |"
        )
        add(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for dk in DARK_KEYS:
            d_s = "0" if dk == "0" else dk
            for ak, anm in (
                ("4qpm_mefs_opt", "MEFS"),
                ("best_vvc_ifs", "BestVVC"),
                ("vvc4_ifs", "VVC4"),
                ("vvc6_ifs", "VVC6"),
            ):
                yc = agg[tier_k][dk]["yield_counts"][ak]
                cols_y = " | ".join(str(yc[str(tc)]) for tc in T_CAPS)
                add(f"| `{d_s}` | {anm} | {cols_y} |")
        add("")

    add("## 5. Direct R=500 vs. R=100 Comparison on Tier A (47 Stars)")
    add("")
    add_para(
        "Narrowing the spectral bin 5x from `R = 100` to `R = 500` leaves photon-limited "
        "(`d = 0`) integration times exactly `5.00x` longer across all architectures. As "
        "dark current rises, `t_R500 / t_R100` remains near `5.0x` for 1-pixel MEFS but "
        "surges toward the `25.0x` pure-dark asymptote in multi-pixel IFS:"
    )
    add("")
    add(
        "| Dark | Arch | t500/t100 Min | Q25 | Median | Q75 | Max | "
        "R100 Spd | R500 Spd |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dk in DARK_KEYS:
        d_s = "0" if dk == "0" else dk
        r_blk = r5v1[dk]
        for ak, anm in (
            ("4qpm_mefs_opt", "MEFS"),
            ("vvc4_ifs", "VVC4"),
            ("vvc6_ifs", "VVC6"),
            ("best_vvc_ifs", "BestVVC"),
        ):
            rq = r_blk["t_r500_over_r100"][ak]
            sp100 = (
                "1.00x"
                if ak == "4qpm_mefs_opt"
                else (
                    f"{r_blk['r100_tier_a_speedups']['vs_vvc6']['median']:.2f}x"
                    if ak == "vvc6_ifs"
                    else f"{r_blk['r100_tier_a_speedups']['vs_best_vvc']['median']:.2f}x"
                )
            )
            sp500 = (
                "1.00x"
                if ak == "4qpm_mefs_opt"
                else (
                    f"{r_blk['r500_tier_a_speedups']['vs_vvc6']['median']:.2f}x"
                    if ak == "vvc6_ifs"
                    else f"{r_blk['r500_tier_a_speedups']['vs_best_vvc']['median']:.2f}x"
                )
            )
            add(
                f"| `{d_s}` | {anm} | {rq['min']:.2f}x | {rq['q25']:.2f}x | "
                f"{rq['median']:.2f}x | {rq['q75']:.2f}x | {rq['max']:.2f}x | "
                f"{sp100} | {sp500} |"
            )
    add("")

    add("## 6. Noise Variance Budgets & Detector Footprint")
    add("")
    add(
        "| Tier | Dark | Arch | N_eff,pix | Planet | Star | Zodi | "
        "Exozodi 3z | Dark |"
    )
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tier_k in ("AB", "A", "B"):
        for dk in ("0", "1e-3"):
            d_s = "0" if dk == "0" else dk
            for arch, anm in (
                ("mefs_opt", "4QPM+MEFS"),
                ("vvc4", "VVC4+IFS"),
                ("vvc6", "VVC6+IFS"),
            ):
                vm = agg[tier_k][dk]["variance_medians"][arch]
                npix = (
                    1.0
                    if arch == "mefs_opt"
                    else agg[tier_k][dk]["neff"][f"{arch}_n_eff_pixels"][
                        "median"
                    ]
                )
                add(
                    f"| {tier_k} | `{d_s}` | {anm} | {npix:.1f} | "
                    f"{100*vm['planet']:.1f}% | {100*vm['star']:.2f}% | "
                    f"{100*vm['zodi']:.1f}% | {100*vm['ez3z']:.1f}% | "
                    f"{100*vm['dark']:.2f}% |"
                )
    add("")

    add("## 7. Showcase Targets, Alpha Cen Crossover & Sensitivities")
    add("")
    add("### 7.1 Showcase Stars & Toliman (VVC4 vs. VVC6 Crossover)")
    add("")
    add(
        "|Target (T)|rho_p|r*|H|MEFS(0/1e-3)|VVC4(0/1e-3)|"
        "VVC6(0/1e-3)|BV|Spd(0/1e-3)|"
    )
    add("|---|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for tic in (*SHOWCASE_TICS, TOLIMAN_TIC):
        t = by_tic[tic]
        d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
        bv_c = "6" if d0["best_vvc_arch"] == "VVC6" else "4"
        hnm = "61 UMa" if tic == 101641846 else t["hostname"]
        add(
            f"|{hnm} ({t['target_group']})|{t['rho_p_ld']:.2f}|"
            f"{t['r_star_ld']:.4f}|{t['hmag']:.2f}|"
            f"{_fmt_hr_compact(d0['t_mefs_opt_hr'])}/"
            f"{_fmt_hr_compact(d3['t_mefs_opt_hr'])}|"
            f"{_fmt_hr_compact(d0['t_vvc4_hr'])}/"
            f"{_fmt_hr_compact(d3['t_vvc4_hr'])}|"
            f"{_fmt_hr_compact(d0['t_vvc6_hr'])}/"
            f"{_fmt_hr_compact(d3['t_vvc6_hr'])}|"
            f"{bv_c}|{d0['speedup_vs_best_vvc']:.2f}/"
            f"{d3['speedup_vs_best_vvc']:.2f}|"
        )
    add("")
    rk0 = by_tic[471011145]["dark_currents"]["0"]
    tol0 = by_tic[TOLIMAN_TIC]["dark_currents"]["0"]
    tol3 = by_tic[TOLIMAN_TIC]["dark_currents"]["1e-3"]
    rk_fx0 = rk0["t_mefs_1e9_hr"] / rk0["t_mefs_opt_hr"]
    tol_rl0 = tol0["t_vvc4_rl096_hr"] / tol0["t_vvc4_hr"]
    tol_rl3 = tol3["t_vvc4_rl096_hr"] / tol3["t_vvc4_hr"]
    add_para(
        "On Rigil Kentaurus (`r_star = 0.0758 l/D`) and Toliman (`r_star = 0.0529 l/D`), "
        f"VVC4 `r_star^4` stellar leakage reaches `{rk0['vvc4_star_leak_total']:.2e}` "
        f"(`{100*rk0['vvc4_frac_star']:.1f}%` variance share at `d=0`) "
        f"and `{tol0['vvc4_star_leak_total']:.2e}` (`{100*tol0['vvc4_frac_star']:.1f}%`), "
        "allowing VVC6 (`r_star^6`, `~1000x` lower leakage) to beat VVC4 on both stars "
        f"(`{rk0['t_vvc6_hr']:.2f}` vs `{rk0['t_vvc4_hr']:.2f} hr`, "
        f"`{tol0['t_vvc6_hr']:.2f}` vs `{tol0['t_vvc4_hr']:.2f} hr` at `d=0`). On all "
        "remaining 96 targets (`r_star <= 0.0202 l/D`), VVC4 outperforms VVC6. `4QPM+MEFS` "
        "remains fastest on all 98 targets."
    )
    add("")
    add("### 7.2 Solver Variants & Vortex Lyot-Stop Undersize (`R_L = 0.96`)")
    add("")
    fx0 = ab0["strategy_ratio"]["fixed_1e9_over_opt"]
    na0 = ab0["strategy_ratio"]["naive_over_opt"]
    add_bullet(
        f"**Naive matched filter**: `{na0['min']:.2f}x` to `{na0['max']:.1f}x` slower "
        f"(median **{na0['median']:.1f}x** at `d=0`) due to unnulled Stage-1 leakage."
    )
    add_bullet(
        f"**Fixed `10^9` raw contrast**: `{fx0['min']:.2f}x` to `{fx0['max']:.2f}x` slower "
        f"(median **{fx0['median']:.2f}x**), peaking at `{rk_fx0:.2f}x` on Rigil Kentaurus "
        f"where `snr_optimal` drives raw contrast to `{rk0['mefs_opt_raw_contrast']:.2e}`."
    )
    add_bullet(
        f"**Vortex `R_L = 0.96` vs `1.00`**: Median penalty across 98 stars is "
        f"`+{100*(ab0['lyot_0p96_ratio']['vvc4']['median']-1):.1f}%` (`d=0`) to "
        f"`+{100*(ab3['lyot_0p96_ratio']['vvc4']['median']-1):.1f}%` (`d=1e-3`) for VVC4, "
        f"and `+{100*(ab0['lyot_0p96_ratio']['vvc6']['median']-1):.1f}%` to "
        f"`+{100*(ab3['lyot_0p96_ratio']['vvc6']['median']-1):.1f}%` for VVC6. Notably on "
        "Toliman at `d=0`, VVC4 `R_L=0.96` trims stellar leakage faster than throughput "
        f"(`{tol_rl0:.3f}x`), whereas at `d=1e-3` it incurs a `+{100*(tol_rl3-1):.1f}%` "
        f"penalty (`{tol_rl3:.3f}x`)."
    )
    add("")

    add("## 8. Complete 98-Target Comparison Table (Sorted by MEFS `d=0` Time)")
    add("")
    add_para(
        "Columns: `T`=Tier (`A`/`B`); `r*` in `10^-3 l/D`; `MEFS`, `VVC4`, `VVC6` list "
        "`t_SNR=10 [hr]` at `d=0 / d=1e-3`; `BV`=Best VVC (`4`/`6`); `Spd`=Best VVC / MEFS."
    )
    add("")
    add(
        "|#|T|Hostname|H|rho|r*|MEFS(0/1e-3)|VVC4(0/1e-3)|VVC6(0/1e-3)|"
        "BV|Spd(0/1e-3)|"
    )
    add("|---:|:---:|---|---:|---:|---:|---:|---:|---:|:---:|---:|")
    sorted_all = sorted(
        targets, key=lambda x: x["dark_currents"]["0"]["t_mefs_opt_hr"]
    )
    for idx_t, t in enumerate(sorted_all, start=1):
        d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
        bv_c = "6" if d0["best_vvc_arch"] == "VVC6" else "4"
        host_s = t["hostname"]
        if len(host_s) > 16:
            host_s = host_s[:15] + "."
        add(
            f"|{idx_t}|{t['target_group']}|{host_s}|{t['hmag']:.2f}|"
            f"{t['rho_p_ld']:.2f}|{1e3*t['r_star_ld']:.1f}|"
            f"{_fmt_hr_compact(d0['t_mefs_opt_hr'])}/"
            f"{_fmt_hr_compact(d3['t_mefs_opt_hr'])}|"
            f"{_fmt_hr_compact(d0['t_vvc4_hr'])}/"
            f"{_fmt_hr_compact(d3['t_vvc4_hr'])}|"
            f"{_fmt_hr_compact(d0['t_vvc6_hr'])}/"
            f"{_fmt_hr_compact(d3['t_vvc6_hr'])}|"
            f"{bv_c}|{d0['speedup_vs_best_vvc']:.2f}/"
            f"{d3['speedup_vs_best_vvc']:.2f}|"
        )
    add("")

    add("## 9. Generated Figures")
    add("")
    for fn in (
        "fig1_hwo_ab_targets_and_coronagraphs.png",
        "fig2_showcase_2d_comparison_r500.png",
        "fig3_exposure_times_r500_by_target.png",
        "fig4_cumulative_yield_and_speedup_r500.png",
        "fig5_noise_budget_regimes_r500.png",
        "fig6_r500_vs_r100_and_sensitivity.png",
    ):
        add(f"- `figures/{fn}`")

    for i, ln in enumerate(lines, start=1):
        _assert_safe_unicode(ln, f"report line {i}")
    over = [(i + 1, len(ln), ln) for i, ln in enumerate(lines) if len(ln) > 100]
    if over:
        raise ValueError(f"Report lines > 100 chars: {over[:5]}")

    with OUT_REPORT_MD.open("w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags for curve caching during rapid layout iteration."""
    parser = argparse.ArgumentParser(
        description="Build R=500 Tiers A+B comparison, figures, slides, report."
    )
    parser.add_argument(
        "--curves-cache", type=Path, default=None,
        help="Optional NPZ path to cache/load smooth analytical fig1 curves.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute full analysis, figures, slides/PDF, and report export."""
    args = parse_args()
    t0 = time.perf_counter()

    print("1. Merging R=500 Tiers A+B & R=100 Tier A into CSV & JSON...")
    comp = build_comparison_data()

    print("2. Computing smooth analytical throughput & star-leak curves...")
    curves = _compute_analytical_curves(comp, cache_path=args.curves_cache)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("3. Rendering 6 publication-quality figures (250 DPI)...")
    make_fig1(
        comp, curves, FIG_DIR / "fig1_hwo_ab_targets_and_coronagraphs.png"
    )
    make_fig2(comp, FIG_DIR / "fig2_showcase_2d_comparison_r500.png")
    make_fig3(comp, FIG_DIR / "fig3_exposure_times_r500_by_target.png")
    make_fig4(comp, FIG_DIR / "fig4_cumulative_yield_and_speedup_r500.png")
    make_fig5(comp, FIG_DIR / "fig5_noise_budget_regimes_r500.png")
    make_fig6(comp, FIG_DIR / "fig6_r500_vs_r100_and_sensitivity.png")

    print("4. Building 10-slide PPTX, 10-page PDF, and 180 DPI previews...")
    build_presentation(comp)

    print("5. Writing comprehensive Markdown technical report...")
    build_markdown_report(comp)

    print(f"All deliverables built in {time.perf_counter() - t0:.2f} s.")
    for tier_k in ("AB", "A", "B"):
        print(f"=== Tier {tier_k} ===")
        for dk in DARK_KEYS:
            st = comp["aggregate_stats"][tier_k][dk]
            ts = st["t_snr10_hr"]
            sp = st["speedups"]
            yc = st["yield_counts"]
            print(
                f"  d={dk:4s} | Med: MEFS={ts['4qpm_mefs_opt']['median']:7.2f}h, "
                f"BestVVC={ts['best_vvc_ifs']['median']:8.2f}h | "
                f"Spd={sp['vs_best_vvc']['median']:5.2f}x | "
                f"Yield(100/500/1kh) MEFS={yc['4qpm_mefs_opt']['100']}/"
                f"{yc['4qpm_mefs_opt']['500']}/{yc['4qpm_mefs_opt']['1000']} "
                f"Best={yc['best_vvc_ifs']['100']}/"
                f"{yc['best_vvc_ifs']['500']}/{yc['best_vvc_ifs']['1000']}"
            )


if __name__ == "__main__":
    main()
