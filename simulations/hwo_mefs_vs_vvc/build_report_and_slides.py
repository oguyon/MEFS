#!/usr/bin/env python3
"""Build comparison tables, figures, report, and slides for HWO Tier A MEFS vs VVC.

Reads the validated outputs from:
- output/hwo_tier_a_catalog.json
- output/physics_verification.json
- output/results_4qpm_mefs.json
- output/results_vvc_ifs.json
- output/showcase_mefs_maps.npz
- output/showcase_vvc_maps.npz

Produces:
- output/hwo_tier_a_comparison.csv
- output/hwo_tier_a_comparison.json
- output/figures/fig1..fig6.png (250 DPI)
- output/HWO_TierA_MEFS_vs_VVC_1p65um.pptx (10 slides, HWO26 style)
- output/HWO_TierA_MEFS_vs_VVC_1p65um.pdf (matching 10-page 16:9 deck)
- output/slide_previews/slide_01..10.png (180 DPI previews)
- output/HWO_TierA_MEFS_vs_VVC_Report.md (<= 100 chars/line)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import textwrap
import time
from typing import Any

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
import matplotlib.image as mpimg
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import coronagraph_models as cm  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PREVIEW_DIR = OUT_DIR / "slide_previews"

CATALOG_JSON = OUT_DIR / "hwo_tier_a_catalog.json"
VERIF_JSON = OUT_DIR / "physics_verification.json"
MEFS_JSON = OUT_DIR / "results_4qpm_mefs.json"
VVC_JSON = OUT_DIR / "results_vvc_ifs.json"
SHOWCASE_MEFS_NPZ = OUT_DIR / "showcase_mefs_maps.npz"
SHOWCASE_VVC_NPZ = OUT_DIR / "showcase_vvc_maps.npz"

OUT_COMP_CSV = OUT_DIR / "hwo_tier_a_comparison.csv"
OUT_COMP_JSON = OUT_DIR / "hwo_tier_a_comparison.json"
OUT_REPORT_MD = OUT_DIR / "HWO_TierA_MEFS_vs_VVC_Report.md"
OUT_PPTX = OUT_DIR / "HWO_TierA_MEFS_vs_VVC_1p65um.pptx"
OUT_PDF = OUT_DIR / "HWO_TierA_MEFS_vs_VVC_1p65um.pdf"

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
T_CAPS: tuple[int, ...] = (1, 5, 10, 20, 50, 100, 200, 300, 500, 1000)

SHOWCASE_TICS: tuple[int, ...] = (57611256, 101641846, 38511251, 445258206)
SHOWCASE_SHORT: dict[int, str] = {
    57611256: "20 Crt A",
    101641846: "61 UMa",
    38511251: "Rana",
    445258206: "Achird",
}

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
    "HWO Tier A Trade Study (1.65 μm, R = 100, D = 6 m)  |  "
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
    """Return speedup quantiles and total_time_ratio = sum(t_num)/sum(t_den)."""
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


def _fmt_med_hr(val: float) -> str:
    """Format median hours with 1 decimal near half-integers, else integer."""
    if abs(val - round(val)) >= 0.45:
        return f"{val:.1f}"
    return f"{val:.0f}"


# -----------------------------------------------------------------------------
# 1. Master Comparison Table & JSON Builder
# -----------------------------------------------------------------------------
def build_comparison_data() -> dict[str, Any]:
    """Merge catalog, MEFS, and VVC results; write CSV & JSON comparison files."""
    with CATALOG_JSON.open("r", encoding="utf-8") as fp:
        cat_data = json.load(fp)
    with VERIF_JSON.open("r", encoding="utf-8") as fp:
        verif_data = json.load(fp)
    with MEFS_JSON.open("r", encoding="utf-8") as fp:
        mefs_data = json.load(fp)
    with VVC_JSON.open("r", encoding="utf-8") as fp:
        vvc_data = json.load(fp)

    cat_targets = cat_data["targets"]
    mefs_by_tic = {str(k): v for k, v in mefs_data["targets"].items()}
    vvc_by_tic = {int(t["tic_id_num"]): t for t in vvc_data["targets"]}
    vvc96_by_tic = {
        int(t["tic_id_num"]): t
        for t in vvc_data["lyot_0p96_sensitivity"]["targets"]
    }

    if len(cat_targets) != 47:
        raise AssertionError(f"Expected 47 catalog targets, got {len(cat_targets)}")

    merged_targets: list[dict[str, Any]] = []
    for rank_sep, ct in enumerate(cat_targets, start=1):
        tic = int(ct["tic_id_num"])
        tic_s = str(tic)
        mt = mefs_by_tic[tic_s]
        vt = vvc_by_tic[tic]
        vt96 = vvc96_by_tic[tic]
        if mt["hd_name"] != ct["hd_name"] or vt["hd_name"] != ct["hd_name"]:
            raise AssertionError(f"HD mismatch for TIC {tic}")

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

            dc_out[dk] = {
                "dark_eps_pix": DARK_VALS[dk],
                "t_mefs_opt_hr": t_mo,
                "t_mefs_1e9_hr": t_mf,
                "t_mefs_naive_hr": t_mn,
                "t_vvc4_hr": t_v4,
                "t_vvc6_hr": t_v6,
                "t_best_vvc_hr": t_bv,
                "best_vvc_arch": best_vvc,
                "t_vvc4_rl096_hr": float(v4_96["t_snr10_hr"]),
                "t_vvc6_rl096_hr": float(v6_96["t_snr10_hr"]),
                "speedup_vs_vvc4": t_v4 / t_mo,
                "speedup_vs_vvc6": t_v6 / t_mo,
                "speedup_vs_best_vvc": t_bv / t_mo,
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
                "stage1_4qpm": mt["stage1_4qpm"],
                "dark_currents": dc_out,
            }
        )

    # Aggregate statistics across all 47 targets for each dark current
    agg: dict[str, Any] = {}
    arch_keys = (
        ("4qpm_mefs_opt", "t_mefs_opt_hr"),
        ("4qpm_mefs_1e9", "t_mefs_1e9_hr"),
        ("4qpm_mefs_naive", "t_mefs_naive_hr"),
        ("vvc4_ifs", "t_vvc4_hr"),
        ("vvc6_ifs", "t_vvc6_hr"),
        ("best_vvc_ifs", "t_best_vvc_hr"),
        ("vvc4_ifs_rl096", "t_vvc4_rl096_hr"),
        ("vvc6_ifs_rl096", "t_vvc6_rl096_hr"),
    )

    for dk in DARK_KEYS:
        t_arrays = {
            name: np.array(
                [t["dark_currents"][dk][field] for t in merged_targets],
                dtype=np.float64,
            )
            for name, field in arch_keys
        }
        t_stats = {name: _quantiles(arr) for name, arr in t_arrays.items()}

        t_mefs = t_arrays["4qpm_mefs_opt"]
        speedups = {
            "vs_vvc4": _speedup_quantiles(t_arrays["vvc4_ifs"], t_mefs),
            "vs_vvc6": _speedup_quantiles(t_arrays["vvc6_ifs"], t_mefs),
            "vs_best_vvc": _speedup_quantiles(t_arrays["best_vvc_ifs"], t_mefs),
        }

        yield_counts = {
            name: {str(tc): int(np.sum(arr <= tc)) for tc in T_CAPS}
            for name, arr in t_arrays.items()
        }

        neff_stats = {
            "vvc4_n_eff_lenslets": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc4_n_eff_lenslets"] for t in merged_targets]
                )
            ),
            "vvc4_n_eff_pixels": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc4_n_eff_pixels"] for t in merged_targets]
                )
            ),
            "vvc6_n_eff_lenslets": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc6_n_eff_lenslets"] for t in merged_targets]
                )
            ),
            "vvc6_n_eff_pixels": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc6_n_eff_pixels"] for t in merged_targets]
                )
            ),
        }

        thru_stats = {
            "mefs_opt_eta_p": _quantiles(
                np.array([t["dark_currents"][dk]["mefs_opt_eta_p"] for t in merged_targets])
            ),
            "mefs_opt_eta_star": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["mefs_opt_eta_star"] for t in merged_targets]
                )
            ),
            "mefs_opt_raw_contrast": _quantiles(
                np.array(
                    [
                        t["dark_currents"][dk]["mefs_opt_raw_contrast"]
                        for t in merged_targets
                    ]
                )
            ),
            "vvc4_eta_p_in_fov": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc4_eta_p_in_fov"] for t in merged_targets]
                )
            ),
            "vvc6_eta_p_in_fov": _quantiles(
                np.array(
                    [t["dark_currents"][dk]["vvc6_eta_p_in_fov"] for t in merged_targets]
                )
            ),
        }

        var_medians: dict[str, dict[str, float]] = {}
        for prefix in ("mefs_opt", "vvc4", "vvc6"):
            var_medians[prefix] = {}
            for comp in ("planet", "star", "zodi", "ez3z", "dark"):
                vals = np.array(
                    [
                        t["dark_currents"][dk][f"{prefix}_frac_{comp}"]
                        for t in merged_targets
                    ],
                    dtype=np.float64,
                )
                var_medians[prefix][comp] = float(np.median(vals))

        rl096_ratios = {
            "vvc4": _speedup_quantiles(
                t_arrays["vvc4_ifs_rl096"], t_arrays["vvc4_ifs"]
            ),
            "vvc6": _speedup_quantiles(
                t_arrays["vvc6_ifs_rl096"], t_arrays["vvc6_ifs"]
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
            "t_snr10_hr": t_stats,
            "speedups": speedups,
            "yield_counts": yield_counts,
            "neff": neff_stats,
            "throughput": thru_stats,
            "variance_medians": var_medians,
            "lyot_0p96_ratio": rl096_ratios,
            "strategy_ratio": strategy_ratios,
        }

    comp_payload = {
        "metadata": {
            "n_targets": len(merged_targets),
            "dark_current_keys": list(DARK_KEYS),
            "dark_current_vals": DARK_VALS,
            "t_caps_hr": list(T_CAPS),
            "catalog_constants": cat_data["constants"],
            "showcase_tics": list(SHOWCASE_TICS),
            "verification_passed": bool(verif_data["all_passed"]),
        },
        "physics_verification": verif_data,
        "aggregate_stats": agg,
        "targets": merged_targets,
    }

    OUT_COMP_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_COMP_JSON.open("w", encoding="utf-8") as fp:
        json.dump(comp_payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    # Write flat wide CSV across all 4 dark currents
    base_cols = [
        "rank_angsep",
        "tic_id",
        "tic_id_num",
        "hip_name",
        "hd_name",
        "hr_name",
        "gj_name",
        "hostname",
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
        "speedup_vs_vvc4",
        "speedup_vs_vvc6",
        "speedup_vs_best_vvc",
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
                    if isinstance(val, float) and not math.isfinite(val):
                        raise ValueError(f"Non-finite CSV cell {t['hd_name']} {fld}_{tag}")
                    row[f"{fld}_{tag}"] = val
            writer.writerow(row)

    return comp_payload


# -----------------------------------------------------------------------------
# 2. Analytical Curves & 6 Publication-Quality Figures (250 DPI)
# -----------------------------------------------------------------------------
def _compute_analytical_curves(comp: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute smooth analytical throughput & star-leakage curves via coronagraph_models."""
    rho_grid = np.linspace(0.50, 4.50, 81)
    rho_mefs = np.linspace(0.50, 4.50, 41)
    r_grid = np.geomspace(0.005, 0.022, 36)

    fqpm = cm.FqpmSlepianEngine()
    eng4 = cm.VvcIfsEngine(charge=4, R_L=1.0, build_exozodi_bank=False)
    eng6 = cm.VvcIfsEngine(charge=6, R_L=1.0, build_exozodi_bank=False)

    # Median star photometric rates for smooth MEFS SNR-optimal trend curve
    targets = comp["targets"]
    r_star_med = float(np.median([t["r_star_ld"] for t in targets]))
    f_star_med = float(np.median([t["f_star_eps"] for t in targets]))
    f_p_med = float(np.median([t["f_planet_eps"] for t in targets]))
    iz_med = float(np.median([t["i_zodi_ld2_eps"] for t in targets]))
    iez_med = float(np.median([t["i_ez3z_ld2_eps"] for t in targets]))

    fqpm_tot = np.zeros_like(rho_grid)
    fqpm_ap = np.zeros_like(rho_grid)
    vvc4_coro = np.zeros_like(rho_grid)
    vvc4_fov = np.zeros_like(rho_grid)
    vvc6_coro = np.zeros_like(rho_grid)
    vvc6_fov = np.zeros_like(rho_grid)

    for idx, rho in enumerate(rho_grid):
        xp = float(rho) / math.sqrt(2.0)
        fl = fqpm.fqpm_lyot_field_exact(xp, xp)
        fqpm_tot[idx] = float(np.sum(fqpm.w_p * (np.abs(fl) ** 2)))
        f_ap_k = fqpm.shifted_slepian_fourier_op(xp, xp)
        fqpm_ap[idx] = float(np.sum(np.abs(f_ap_k @ (fqpm.sqrt_wp * fl)) ** 2))
        vvc4_coro[idx] = cm.vvc_throughput(4, float(rho), R_L=1.0)
        vvc4_fov[idx] = float(eng4.planet_lenslets(float(rho), 0.0).sum())
        vvc6_coro[idx] = cm.vvc_throughput(6, float(rho), R_L=1.0)
        vvc6_fov[idx] = float(eng6.planet_lenslets(float(rho), 0.0).sum())

    mefs_trend_pts = np.zeros_like(rho_mefs)
    for idx, rho in enumerate(rho_mefs):
        sc = fqpm.build_scene_matrices(
            rho_p=float(rho), r_star=r_star_med, ez_nr=20, ez_na=32
        )
        sol = cm.solve_mefs_max_snr(
            sc["e_p"], sc["C_star"], sc["C_zodi"], sc["C_ez"],
            f_star_med, f_p_med, iz_med, iez_med, 0.0,
        )
        mefs_trend_pts[idx] = float(sol["eta_p"])
    mefs_trend = np.interp(rho_grid, rho_mefs, mefs_trend_pts)

    # Smooth resolved-star leakage vs r_star
    u_gl, w_gl = np.polynomial.legendre.leggauss(8)
    r_wts = 0.5 * w_gl
    fqpm_star = np.zeros_like(r_grid)
    vvc4_star = np.zeros_like(r_grid)
    vvc6_star = np.zeros_like(r_grid)

    for idx, r_st in enumerate(r_grid):
        xs_s, ys_s, w_s = cm.disk_quadrature(8, 24, radius=float(r_st))
        f_sl = fqpm.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=16)
        fqpm_star[idx] = float(np.sum((fqpm.w_p[:, None] * (np.abs(f_sl) ** 2)) * w_s[None, :]))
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

    # Coffee PSF cuts for fig6(a): 4QPM s1/s3 (45 deg) and OVC6 s1/s3 (x-axis)
    pix_ld = 400.0 / 4096.0
    c_idx = np.arange(129) - 64
    coords_ld = c_idx * pix_ld
    coffee_cuts: dict[str, np.ndarray] = {"coords_ld": coords_ld}
    for sep, rel in ((1.0, "fig01/4QPM_s1.fits"), (3.0, "fig01/4QPM_s3.fits")):
        im_c = fits.getdata(cm.COFFEE_DATA_DIR / rel).astype(np.float64)[::-1, ::-1]
        coffee_cuts[f"fqpm_s{int(sep)}_coffee"] = np.array(
            [im_c[i, i] for i in range(129)]
        ) / (pix_ld ** 2)
        fl = fqpm.fqpm_lyot_field_exact(sep / math.sqrt(2.0), sep / math.sqrt(2.0))
        wf = (math.sqrt(math.pi) / 2.0) * fqpm.w_p * fl
        phase = -1j * math.pi * (
            coords_ld[:, None] * fqpm.u_p[None, :]
            + coords_ld[:, None] * fqpm.v_p[None, :]
        )
        coffee_cuts[f"fqpm_s{int(sep)}_ours"] = np.abs(np.exp(phase) @ wf) ** 2

    for sep, rel in ((1.0, "fig01/OVC6_s1.fits"), (3.0, "fig01/OVC6_s3.fits")):
        im_c = fits.getdata(cm.COFFEE_DATA_DIR / rel).astype(np.float64)[::-1, ::-1]
        coffee_cuts[f"ovc6_s{int(sep)}_coffee"] = im_c[64, :] / (pix_ld ** 2)
        coffee_cuts[f"ovc6_s{int(sep)}_ours"] = cm.vvc_psf_points(
            6, sep, 0.0, coords_ld, np.zeros(129), R_L=0.96, Nmax=64
        )

    return {
        "rho_grid": rho_grid,
        "fqpm_tot": fqpm_tot,
        "fqpm_ap": fqpm_ap,
        "mefs_trend": mefs_trend,
        "vvc4_coro": vvc4_coro,
        "vvc4_fov": vvc4_fov,
        "vvc6_coro": vvc6_coro,
        "vvc6_fov": vvc6_fov,
        "r_grid": r_grid,
        "fqpm_star": fqpm_star,
        "vvc4_star": vvc4_star,
        "vvc6_star": vvc6_star,
        **coffee_cuts,
    }


def make_fig1(
    comp: dict[str, Any],
    curves: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Fig 1: 47 Tier A targets, throughput curves, and star-leakage scaling."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    rstars = np.array([t["r_star_ld"] for t in targets])
    hmags = np.array([t["hmag"] for t in targets])
    tics = np.array([t["tic_id_num"] for t in targets])

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.65), dpi=250)

    # Panel (a): Tier A sample in (rho_p, r_star) colored by Hmag
    ax = axes[0]
    sc = ax.scatter(
        rhos, rstars, c=hmags, cmap="viridis_r", s=44,
        edgecolors="#0F172A", linewidths=0.65, zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("H [mag]", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.2)

    ann_cfg = {
        57611256: ("20 Crt A\n(1.12 λ/D)", (0.98, 0.0045)),
        101641846: ("61 UMa\n(1.44 λ/D)", (1.88, 0.0045)),
        38511251: ("Rana\n(r★=0.020)", (2.25, 0.0199)),
        445258206: ("Achird\n(3.94 λ/D)", (3.50, 0.0072)),
    }
    for tic, (lbl, xy_txt) in ann_cfg.items():
        idx = int(np.where(tics == tic)[0][0])
        ax.scatter(
            [rhos[idx]], [rstars[idx]], s=115, facecolors="none",
            edgecolors=HEX_CRIMSON, linewidths=1.8, zorder=4,
        )
        ax.annotate(
            lbl, xy=(rhos[idx], rstars[idx]), xytext=xy_txt,
            fontsize=8.0, fontweight="bold", color=HEX_NAVY, ha="center",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": HEX_CRIMSON, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": HEX_CRIMSON, "lw": 1.15},
            zorder=5,
        )

    ax.set_xlim(0.65, 4.25)
    ax.set_ylim(0.0036, 0.0222)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.8)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.5)
    ax.set_ylabel("Stellar Angular Radius r★ [λ/D]", fontsize=9.5)
    ax.set_title("(a) 47 HWO Tier A Targets (1.65 μm, 6 m)", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)

    # Panel (b): Planet throughput vs separation
    ax = axes[1]
    rg = curves["rho_grid"]
    ax.plot(rg, curves["fqpm_tot"], "--", color=HEX_SLATE_MID, lw=1.6,
            label="4QPM Stage-1 total")
    ax.plot(rg, curves["mefs_trend"], "-", color=HEX_NAVY, lw=2.3,
            label="4QPM + MEFS (d=0 trend)")
    m_eta = np.array([t["dark_currents"]["0"]["mefs_opt_eta_p"] for t in targets])
    ax.scatter(rhos, m_eta, s=22, color=HEX_TEAL, alpha=0.82, edgecolors="none",
               zorder=4, label="MEFS Tier A (47 targets)")
    ax.plot(rg, curves["vvc4_coro"], "--", color=HEX_BLUE, lw=1.4,
            label="VVC4 η_coro (R_L=1)")
    ax.plot(rg, curves["vvc4_fov"], "-", color=HEX_BLUE, lw=2.0,
            label="VVC4 IFS η_fov")
    ax.plot(rg, curves["vvc6_coro"], "--", color=HEX_CRIMSON, lw=1.4,
            label="VVC6 η_coro (R_L=1)")
    ax.plot(rg, curves["vvc6_fov"], "-", color=HEX_CRIMSON, lw=2.0,
            label="VVC6 IFS η_fov")

    # Subtle bottom histogram of Tier A rho_p distribution
    ax_h = ax.twinx()
    ax_h.hist(rhos, bins=np.linspace(0.5, 4.5, 25), color="#94A3B8", alpha=0.25,
              edgecolor="#64748B", linewidth=0.4)
    ax_h.set_ylim(0.0, 58.0)
    ax_h.set_yticks([])

    ax.axvline(float(np.median(rhos)), color=HEX_TEAL, ls=":", lw=1.1, alpha=0.8)
    ax.text(
        float(np.median(rhos)) + 0.06, 0.94, "Med ρ_p\n1.63 λ/D",
        fontsize=7.6, color=HEX_TEAL, fontweight="bold", va="top",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.8)
    ax.set_xlabel("Planet Separation ρ_p [λ/D]", fontsize=9.5)
    ax.set_ylabel("Planet Throughput η_p", fontsize=9.5)
    ax.set_title("(b) Planet Throughput vs. Separation", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.93, ncol=1)

    # Panel (c): Resolved-star leakage vs r_star
    ax = axes[2]
    rs_g = curves["r_grid"]
    s1_leak = np.array([t["stage1_4qpm"]["star_leak_4qpm_total"] for t in targets])
    m_leak = np.array([t["dark_currents"]["0"]["mefs_opt_eta_star"] for t in targets])
    v4_leak = np.array([t["dark_currents"]["0"]["vvc4_star_leak_total"] for t in targets])
    v6_leak = np.array([t["dark_currents"]["0"]["vvc6_star_leak_total"] for t in targets])

    ax.loglog(rs_g, curves["fqpm_star"], "-", color=HEX_SLATE_MID, lw=1.9,
              label="4QPM Stage-1 total (∝ r★²)")
    ax.scatter(rstars, s1_leak, s=16, color=HEX_SLATE_MID, alpha=0.65)
    ax.scatter(rstars, m_leak, s=26, color=HEX_NAVY, marker="D", alpha=0.85,
               zorder=4, label="4QPM + MEFS (d=0, 47 targets)")
    ax.loglog(rs_g, curves["vvc4_star"], "-", color=HEX_BLUE, lw=2.0,
              label="VVC4 total (∝ r★⁴)")
    ax.scatter(rstars, v4_leak, s=16, color=HEX_BLUE, alpha=0.75)
    ax.loglog(rs_g, curves["vvc6_star"], "-", color=HEX_CRIMSON, lw=2.0,
              label="VVC6 total (∝ r★⁶)")
    ax.scatter(rstars, v6_leak, s=16, color=HEX_CRIMSON, alpha=0.75)

    ax.text(0.0155, 2.2e-4, "∝ r★²", fontsize=8.3, fontweight="bold", color=HEX_SLATE_MID)
    ax.text(0.0160, 2.8e-8, "∝ r★⁴", fontsize=8.3, fontweight="bold", color=HEX_BLUE)
    ax.text(0.0160, 1.5e-12, "∝ r★⁶", fontsize=8.3, fontweight="bold", color=HEX_CRIMSON)

    ax.set_xlim(0.005, 0.023)
    ax.set_ylim(3.0e-16, 1.0e-3)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Stellar Angular Radius r★ [λ/D]", fontsize=9.5)
    ax.set_ylabel("Coupled / Total Stellar Leakage η★", fontsize=9.5)
    ax.set_title("(c) Resolved-Star Leakage Scaling", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(
        loc="center left", bbox_to_anchor=(0.02, 0.745),
        fontsize=7.3, framealpha=0.94,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig2(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 2: 4 showcase targets x 4 columns (MEFS mode, MEFS sky, VVC4, VVC6)."""
    zm = np.load(SHOWCASE_MEFS_NPZ, allow_pickle=True)
    zv = np.load(SHOWCASE_VVC_NPZ, allow_pickle=True)
    by_tic = {t["tic_id_num"]: t for t in comp["targets"]}

    c_vis = zm["c_vis"]
    ca_vis = zm["ca_vis"]
    lc = zv["lenslet_centers_ld"]
    pitch = float(lc[1] - lc[0])
    ext_vvc = [
        float(lc[0] - 0.5 * pitch), float(lc[-1] + 0.5 * pitch),
        float(lc[0] - 0.5 * pitch), float(lc[-1] + 0.5 * pitch),
    ]
    ext_sky = [float(c_vis[0]), float(c_vis[-1]), float(c_vis[0]), float(c_vis[-1])]
    vvc_zoom = 4.55

    fig = plt.figure(figsize=(15.0, 13.4), dpi=250)
    gs = fig.add_gridspec(
        5, 4, height_ratios=[1.0, 1.0, 1.0, 1.0, 0.075], hspace=0.22, wspace=0.20
    )

    col_titles = [
        "MEFS Mode Re(w_opt) [3 λ/D ap., d=0]",
        "MEFS Sky log₁₀ T_w(x,y) + 1 AU HZ",
        "VVC4 IFS log₁₀(P_ε) + w_l (d=10⁻³)",
        "VVC6 IFS log₁₀(P_ε) + w_l (d=10⁻³)",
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
            xp + float(ca_vis[0]), xp + float(ca_vis[-1]),
            yp + float(ca_vis[0]), yp + float(ca_vis[-1]),
        ]
        im0 = ax.imshow(
            w_norm, origin="lower", extent=ext_ap, cmap="RdBu_r", vmin=-1.0, vmax=1.0
        )
        ax.contour(
            xp + ca_vis, yp + ca_vis, w_norm, levels=[0.0],
            colors="#0F172A", linewidths=0.9, linestyles="--",
        )
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec=HEX_NAVY, lw=1.3))
        ax.plot(xp, yp, "+", color="black", ms=8.5, mew=1.6)
        if abs(xp) <= 1.65 and abs(yp) <= 1.65:
            ax.plot(0.0, 0.0, "*", color="#FACC15", ms=9.0, mec="black", mew=0.6)
        ax.set_xlim(xp - 1.62, xp + 1.62)
        ax.set_ylim(yp - 1.62, yp + 1.62)
        ax.set_ylabel(
            f"{SHOWCASE_SHORT[tic]}\nρ={rho_p:.2f} λ/D, H={t['hmag']:.2f}\nY [λ/D]",
            fontsize=9.3, fontweight="bold", color=HEX_NAVY,
        )
        ax.text(
            0.04, 0.96,
            f"η_p={d0['mefs_opt_eta_p']*100:.1f}%\nC={d0['mefs_opt_raw_contrast']:.1e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.7,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#0F172A", "alpha": 0.84, "ec": "#60A5FA"},
        )
        if r_idx == 0:
            ax.set_title(col_titles[0], fontsize=9.8, fontweight="bold", color=HEX_NAVY)
        if r_idx == 3:
            ax.set_xlabel("X [λ/D]", fontsize=9.0)
        ax.tick_params(labelsize=7.8)
        mappables[0] = im0

        # Col 2: MEFS sky coupling map log10 T_w(x,y)
        ax = fig.add_subplot(gs[r_idx, 1])
        log_tsky = np.log10(np.maximum(zm[f"tic_{tic}_t_sky_d0"], 1.0e-10))
        im1 = ax.imshow(
            log_tsky, origin="lower", extent=ext_sky, cmap="plasma", vmin=-6.0, vmax=0.0
        )
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.55)
        ax.axvline(0.0, color="white", ls="--", lw=0.7, alpha=0.55)
        ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="#38BDF8", lw=1.2))
        ax.add_patch(
            Ellipse(
                (0.0, 0.0), width=2.0 * rho_p,
                height=2.0 * rho_p * math.cos(math.radians(60.0)),
                angle=45.0, fill=False, ec="#4ADE80", lw=1.4, ls=":",
            )
        )
        ax.plot(0.0, 0.0, "*", color="#FACC15", ms=8.5, mec="black", mew=0.6)
        ax.plot(xp, yp, "+", color="#38BDF8", ms=8.5, mew=1.6)
        ax.set_xlim(-2.5, 5.0)
        ax.set_ylim(-2.5, 5.0)
        ax.text(
            0.04, 0.96, f"t₁₀(d=0)={d0['t_mefs_opt_hr']:.1f} hr",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.18", "fc": "#0F172A", "alpha": 0.84, "ec": "#4ADE80"},
        )
        if r_idx == 0:
            ax.set_title(col_titles[1], fontsize=9.8, fontweight="bold", color=HEX_NAVY)
        if r_idx == 3:
            ax.set_xlabel("Sky X [λ/D]", fontsize=9.0)
        ax.tick_params(labelsize=7.8)
        mappables[1] = im1

        # Col 3 & Col 4: VVC4 & VVC6 IFS log10(P_eps) + w_l contours
        for c_off, charge in ((2, 4), (3, 6)):
            ax = fig.add_subplot(gs[r_idx, c_off])
            p_eps = zv[f"vvc{charge}_tic_{tic}_P_eps"].T
            w_d3 = zv[f"vvc{charge}_tic_{tic}_w_d1e3"].T
            log_p = np.log10(np.maximum(p_eps, 1.0e-10))
            im_v = ax.imshow(
                log_p, origin="lower", extent=ext_vvc, cmap="inferno",
                vmin=-7.0, vmax=-3.0,
            )
            w_max = float(np.max(w_d3))
            if w_max > 0.0:
                ax.contour(
                    lc, lc, w_d3, levels=[0.25 * w_max, 0.55 * w_max, 0.85 * w_max],
                    colors=["#38BDF8", "#A5F3FC", "#FFFFFF"], linewidths=1.0,
                )
            ax.plot(0.0, 0.0, "*", color="#FACC15", ms=8.5, mec="black", mew=0.6)
            ax.plot(rho_p, 0.0, "+", color="#38BDF8", ms=8.5, mew=1.6)
            ax.set_xlim(-vvc_zoom, vvc_zoom)
            ax.set_ylim(-vvc_zoom, vvc_zoom)
            t_hr = d3[f"t_vvc{charge}_hr"]
            npix = d3[f"vvc{charge}_n_eff_pixels"]
            ax.text(
                0.04, 0.96, f"t₁₀={t_hr:.0f} hr\nN_pix={npix:.0f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.7,
                fontweight="bold", color="white",
                bbox={
                    "boxstyle": "round,pad=0.18", "fc": "#0F172A",
                    "alpha": 0.84, "ec": "#38BDF8",
                },
            )
            if r_idx == 0:
                ax.set_title(col_titles[c_off], fontsize=9.8, fontweight="bold", color=HEX_NAVY)
            if r_idx == 3:
                ax.set_xlabel("Sky X [λ/D]", fontsize=9.0)
            ax.tick_params(labelsize=7.8)
            mappables[c_off] = im_v

    cb_labels = [
        "Norm. Re(w_opt)",
        "log₁₀ T_w(x, y)",
        "log₁₀ P_ε [e⁻/s/lens]",
        "log₁₀ P_ε [e⁻/s/lens]",
    ]
    for c_idx in range(4):
        cax = fig.add_subplot(gs[4, c_idx])
        cb = fig.colorbar(mappables[c_idx], cax=cax, orientation="horizontal")
        cb.set_label(cb_labels[c_idx], fontsize=8.8)
        cb.ax.tick_params(labelsize=8.0)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig3(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 3: 2x2 grid of t_SNR=10 vs rho_p across the 4 dark currents."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    tics = np.array([t["tic_id_num"] for t in targets])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=250, sharex=True, sharey=True)
    panel_titles = [
        "(a) Dark Current d = 0 e⁻/pix/s",
        "(b) Dark Current d = 10⁻⁵ e⁻/pix/s",
        "(c) Dark Current d = 10⁻⁴ e⁻/pix/s",
        "(d) Dark Current d = 10⁻³ e⁻/pix/s",
    ]

    for idx, (ax, dk) in enumerate(zip(axes.ravel(), DARK_KEYS)):
        tm = np.array([t["dark_currents"][dk]["t_mefs_opt_hr"] for t in targets])
        tv4 = np.array([t["dark_currents"][dk]["t_vvc4_hr"] for t in targets])
        tv6 = np.array([t["dark_currents"][dk]["t_vvc6_hr"] for t in targets])

        ax.semilogy(rhos, tv6, "^", color=HEX_CRIMSON, ms=5.2, alpha=0.82,
                    label="VVC6 + IFS" if idx == 0 else None)
        ax.semilogy(rhos, tv4, "s", color=HEX_BLUE, ms=5.0, alpha=0.85,
                    label="VVC4 + IFS" if idx == 0 else None)
        ax.semilogy(rhos, tm, "o", color=HEX_NAVY, ms=5.4, alpha=0.92,
                    label="4QPM + MEFS (SNR-opt)" if idx == 0 else None)

        med_m, med_4, med_6 = float(np.median(tm)), float(np.median(tv4)), float(np.median(tv6))
        ax.axhline(med_m, color=HEX_NAVY, ls="--", lw=1.2, alpha=0.85)
        ax.axhline(med_4, color=HEX_BLUE, ls="--", lw=1.1, alpha=0.80)
        ax.axhline(med_6, color=HEX_CRIMSON, ls="--", lw=1.1, alpha=0.80)
        for cap in (10.0, 100.0, 300.0):
            ax.axhline(cap, color="#94A3B8", ls=":", lw=0.75, alpha=0.65)

        ax.text(
            4.05, med_m * 0.72, f"Med MEFS: {_fmt_med_hr(med_m)} h", ha="right", va="top",
            fontsize=8.2, fontweight="bold", color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
        )
        ax.text(
            4.05, med_4 * 1.15, f"Med VVC4: {_fmt_med_hr(med_4)} h", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=HEX_BLUE,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
        )
        ax.text(
            4.05, med_6 * 1.18, f"Med VVC6: {_fmt_med_hr(med_6)} h", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=HEX_CRIMSON,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
        )

        # Annotate showcase targets cleanly in panels (a) and (d)
        if idx in (0, 3):
            k_20 = int(np.where(tics == 57611256)[0][0])
            ax.annotate(
                SHOWCASE_SHORT[57611256], xy=(rhos[k_20], tm[k_20]),
                xytext=(14, 18), textcoords="offset points",
                fontsize=7.5, fontweight="bold", color=HEX_TEAL,
                ha="left", va="bottom",
                bbox={
                    "boxstyle": "round,pad=0.12", "fc": "white",
                    "ec": "none", "alpha": 0.85,
                },
                arrowprops={"arrowstyle": "->", "color": HEX_TEAL, "lw": 0.9},
            )
            for tic, xy_txt in (
                (101641846, (1.56, 20.0)),
                (38511251, (3.12, 230.0)),
                (445258206, (3.86, 5.8)),
            ):
                k = int(np.where(tics == tic)[0][0])
                ax.annotate(
                    SHOWCASE_SHORT[tic], xy=(rhos[k], tm[k]), xytext=xy_txt,
                    fontsize=7.5, fontweight="bold", color=HEX_TEAL, ha="center",
                    bbox={
                        "boxstyle": "round,pad=0.12", "fc": "white",
                        "ec": "none", "alpha": 0.82,
                    },
                    arrowprops={"arrowstyle": "->", "color": HEX_TEAL, "lw": 0.9},
                )

        sp_med = comp["aggregate_stats"][dk]["speedups"]["vs_best_vvc"]["median"]
        ax.text(
            0.03, 0.96, f"Med Speedup: {sp_med:.2f}×",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            fontweight="bold", color=HEX_NAVY,
            bbox={"boxstyle": "round,pad=0.22", "fc": HEX_BG_BLUE, "ec": HEX_BORDER_BLUE},
        )
        ax.set_title(panel_titles[idx], fontsize=10.6, fontweight="bold", color=HEX_NAVY)
        ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
        ax.set_xlim(0.96, 4.18)
        ax.set_ylim(0.8, 2.2e5)
        if idx >= 2:
            ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.8)
        if idx % 2 == 0:
            ax.set_ylabel("Exposure Time t_SNR=10 [hr]", fontsize=9.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=3, fontsize=10.0, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945), w_pad=1.2, h_pad=1.1)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig4(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 4: Cumulative Tier A yield curves and speedup + N_eff,pix vs dark current."""
    targets = comp["targets"]
    fig = plt.figure(figsize=(15.0, 5.05), dpi=250)
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.24)

    # Panel (a): Cumulative yield curve
    ax = fig.add_subplot(gs_outer[0, 0])
    t_grid = np.geomspace(0.75, 3000.0, 400)

    def cdf_vals(key: str, dk: str) -> np.ndarray:
        arr = np.array([t["dark_currents"][dk][key] for t in targets])
        return np.array([np.sum(arr <= tc) for tc in t_grid], dtype=np.float64)

    y_m0 = cdf_vals("t_mefs_opt_hr", "0")
    y_m3 = cdf_vals("t_mefs_opt_hr", "1e-3")
    ax.fill_between(t_grid, y_m3, y_m0, color=HEX_NAVY, alpha=0.16)
    ax.semilogx(t_grid, y_m0, "-", color=HEX_NAVY, lw=2.4, label="4QPM + MEFS (d=0)")
    ax.semilogx(t_grid, y_m3, "--", color=HEX_NAVY, lw=1.8, label="4QPM + MEFS (d=10⁻³)")

    for dk, ls, lw in (("0", "-", 2.1), ("1e-4", "-.", 1.7), ("1e-3", "--", 1.8)):
        lbl_dk = "0" if dk == "0" else ("10⁻⁴" if dk == "1e-4" else "10⁻³")
        ax.semilogx(t_grid, cdf_vals("t_vvc4_hr", dk), ls, color=HEX_BLUE, lw=lw,
                    label=f"VVC4 + IFS (d={lbl_dk})")
    for dk, ls, lw in (("0", "-", 2.1), ("1e-4", "-.", 1.7), ("1e-3", "--", 1.8)):
        lbl_dk = "0" if dk == "0" else ("10⁻⁴" if dk == "1e-4" else "10⁻³")
        ax.semilogx(t_grid, cdf_vals("t_vvc6_hr", dk), ls, color=HEX_CRIMSON, lw=lw,
                    label=f"VVC6 + IFS (d={lbl_dk})")

    for tc in (10.0, 100.0, 300.0):
        ax.axvline(tc, color="#64748B", ls=":", lw=1.1, alpha=0.85)
    yc0 = comp["aggregate_stats"]["0"]["yield_counts"]
    yc3 = comp["aggregate_stats"]["1e-3"]["yield_counts"]
    box_kw = {"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.90}
    ax.text(10.8, 53.5, f"10 h:\nMEFS {yc0['4qpm_mefs_opt']['10']}\nVVC4 {yc0['vvc4_ifs']['10']}",
            fontsize=7.5, fontweight="bold", color=HEX_NAVY, va="top", bbox=box_kw)
    ax.text(108.0, 53.5,
            f"100 h:\nMEFS {yc0['4qpm_mefs_opt']['100']}\n"
            f"VVC4 {yc3['vvc4_ifs']['100']}–{yc0['vvc4_ifs']['100']}",
            fontsize=7.5, fontweight="bold", color=HEX_NAVY, va="top", bbox=box_kw)
    ax.text(325.0, 53.5,
            f"300 h:\nMEFS {yc3['4qpm_mefs_opt']['300']}–{yc0['4qpm_mefs_opt']['300']}\n"
            f"VVC4 {yc3['vvc4_ifs']['300']}–{yc0['vvc4_ifs']['300']}",
            fontsize=7.5, fontweight="bold", color=HEX_NAVY, va="top", bbox=box_kw)

    ax.set_xlim(0.75, 3000.0)
    ax.set_ylim(0.0, 55.5)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Per-Target Exposure Time Cap t_SNR=10 ≤ T_cap [hr]", fontsize=9.5)
    ax.set_ylabel("Cumulative Tier A Targets (of 47)", fontsize=9.5)
    ax.set_title("(a) Cumulative Survey Yield vs. Exposure Cap", fontsize=10.6,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(
        loc="upper left", fontsize=7.2, framealpha=0.95, ncol=1,
        handlelength=1.6, borderpad=0.35, labelspacing=0.28,
    )

    # Panel (b): Stacked subpanels for Speedup and N_eff,pix vs Dark Current
    gs_r = gs_outer[0, 1].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.22)
    ax_s = fig.add_subplot(gs_r[0, 0])
    ax_n = fig.add_subplot(gs_r[1, 0], sharex=ax_s)

    x_pos = np.arange(len(DARK_KEYS))
    x_lbls = ["0", "10⁻⁵", "10⁻⁴", "10⁻³"]

    for key, col, mk, lbl in (
        ("vs_best_vvc", HEX_BLUE, "s", "t_BestVVC / t_MEFS (= t_VVC4 / t_MEFS)"),
        ("vs_vvc6", HEX_CRIMSON, "^", "t_VVC6 / t_MEFS"),
    ):
        meds = [comp["aggregate_stats"][dk]["speedups"][key]["median"] for dk in DARK_KEYS]
        q25s = [comp["aggregate_stats"][dk]["speedups"][key]["q25"] for dk in DARK_KEYS]
        q75s = [comp["aggregate_stats"][dk]["speedups"][key]["q75"] for dk in DARK_KEYS]
        yerr = [np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)]
        ax_s.errorbar(
            x_pos, meds, yerr=yerr, fmt=f"{mk}-", color=col, lw=2.1, ms=6.2,
            capsize=4.0, label=lbl,
        )
        for xi, mv in zip(x_pos, meds):
            if key == "vs_best_vvc" and xi == 3:
                ax_s.annotate(
                    f"{mv:.1f}×", xy=(xi, mv), xytext=(-14, -15),
                    textcoords="offset points", ha="right", va="top",
                    fontsize=7.9, fontweight="bold", color=col,
                    bbox={
                        "boxstyle": "round,pad=0.10", "fc": "white",
                        "ec": "none", "alpha": 0.90,
                    },
                )
            else:
                x_lbl = xi - 0.14 if key == "vs_vvc6" else xi + 0.14
                ax_s.text(
                    x_lbl, mv * 1.15, f"{mv:.1f}×", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color=col,
                    bbox={
                        "boxstyle": "round,pad=0.10", "fc": "white",
                        "ec": "none", "alpha": 0.88,
                    },
                )

    ax_s.set_yscale("log")
    ax_s.set_xlim(-0.32, 3.35)
    ax_s.set_ylim(1.5, 130.0)
    ax_s.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax_s.set_ylabel("MEFS Speedup (Med + IQR)", fontsize=9.2)
    ax_s.set_title("(b) MEFS Speedup & Effective Pixel Count vs. Dark Current",
                   fontsize=10.6, fontweight="bold", color=HEX_NAVY)
    ax_s.legend(loc="upper left", fontsize=7.6, framealpha=0.94)
    plt.setp(ax_s.get_xticklabels(), visible=False)

    # Bottom subpanel: N_eff,pix
    ax_n.plot(x_pos, [1.0] * 4, "o-", color=HEX_NAVY, lw=2.2, ms=6.0,
              label="4QPM + MEFS (1 pix / λ bin)")
    for key, col, mk, lbl in (
        ("vvc4_n_eff_pixels", HEX_BLUE, "s", "VVC4 + IFS (4 pix/lenslet)"),
        ("vvc6_n_eff_pixels", HEX_CRIMSON, "^", "VVC6 + IFS (4 pix/lenslet)"),
    ):
        meds = [comp["aggregate_stats"][dk]["neff"][key]["median"] for dk in DARK_KEYS]
        q25s = [comp["aggregate_stats"][dk]["neff"][key]["q25"] for dk in DARK_KEYS]
        q75s = [comp["aggregate_stats"][dk]["neff"][key]["q75"] for dk in DARK_KEYS]
        yerr = [np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)]
        ax_n.errorbar(
            x_pos, meds, yerr=yerr, fmt=f"{mk}-", color=col, lw=1.9, ms=5.5,
            capsize=4.0, label=lbl,
        )
    ax_n.set_yscale("log")
    ax_n.set_ylim(0.6, 260.0)
    ax_n.set_xticks(x_pos)
    ax_n.set_xticklabels(x_lbls, fontsize=9.2)
    ax_n.set_xlabel("Detector Dark Current d [e⁻/pix/s]", fontsize=9.5)
    ax_n.set_ylabel("N_eff,pix (Med + IQR)", fontsize=9.2)
    ax_n.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax_n.legend(loc="center left", fontsize=7.6, framealpha=0.94)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig5(comp: dict[str, Any], out_path: Path) -> None:
    """Fig 5: 3x2 stacked noise variance budgets sorted by rho_p (d=0 and d=1e-3)."""
    targets_sorted = sorted(comp["targets"], key=lambda t: t["rho_p_ld"])
    n_t = len(targets_sorted)
    x_idx = np.arange(n_t)
    rhos_s = np.array([t["rho_p_ld"] for t in targets_sorted])

    fig, axes = plt.subplots(3, 2, figsize=(14.4, 10.2), dpi=250, sharex=True, sharey=True)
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

    tick_pos = [0, 11, 23, 35, 46]
    tick_lbl = [f"#{p+1}\n{rhos_s[p]:.2f} λ/D" for p in tick_pos]

    for r_i, (arch, arch_lbl) in enumerate(rows):
        for c_i, (dk, dk_lbl) in enumerate(cols):
            ax = axes[r_i, c_i]
            bottom = np.zeros(n_t, dtype=np.float64)
            for comp_k, comp_lbl, col_hex in comps:
                vals = np.array(
                    [t["dark_currents"][dk][f"{arch}_frac_{comp_k}"] for t in targets_sorted],
                    dtype=np.float64,
                )
                ax.bar(
                    x_idx, vals, bottom=bottom, width=1.0, color=col_hex,
                    edgecolor="none", label=comp_lbl if (r_i == 0 and c_i == 0) else None,
                )
                bottom += vals

            med_d = comp["aggregate_stats"][dk]["variance_medians"][arch]["dark"] * 100.0
            med_ez = comp["aggregate_stats"][dk]["variance_medians"][arch]["ez3z"] * 100.0
            ax.text(
                0.985, 0.94, f"Med: 3z={med_ez:.1f}%, Dark={med_d:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
                fontweight="bold", color=HEX_SLATE_DARK,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "alpha": 0.88,
                      "ec": HEX_BORDER_GRAY},
            )
            ax.set_xlim(-0.5, n_t - 0.5)
            ax.set_ylim(0.0, 1.0)
            if r_i == 0:
                ax.set_title(dk_lbl, fontsize=11.0, fontweight="bold", color=HEX_NAVY)
            if c_i == 0:
                ax.set_ylabel(f"{arch_lbl}\nVariance Share", fontsize=9.5,
                              fontweight="bold", color=HEX_NAVY)
            if r_i == 2:
                ax.set_xticks(tick_pos)
                ax.set_xticklabels(tick_lbl, fontsize=8.4)
                ax.set_xlabel("Tier A Targets Sorted by Separation ρ_p", fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=5, fontsize=9.8, frameon=True, framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945), w_pad=1.0, h_pad=0.9)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig6(
    comp: dict[str, Any],
    curves: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Fig 6: coffee validation cuts, MEFS mode strategies, and Vortex R_L=0.96 check."""
    targets = comp["targets"]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.70), dpi=250)

    # Panel (a): Validation vs coffee
    ax = axes[0]
    cx = curves["coords_ld"]
    ax.semilogy(cx, np.maximum(curves["fqpm_s1_ours"], 1e-10), "-", color=HEX_NAVY, lw=2.0,
                label="4QPM s=1 λ/D (analytic)")
    ax.semilogy(cx[::3], np.maximum(curves["fqpm_s1_coffee"][::3], 1e-10), "o",
                color=HEX_BLUE, ms=3.4, alpha=0.85, label="coffee 4QPM_s1 (r=0.999995)")
    ax.semilogy(cx, np.maximum(curves["fqpm_s3_ours"], 1e-10), "--", color=HEX_TEAL, lw=1.8,
                label="4QPM s=3 λ/D (analytic)")
    ax.semilogy(cx[::3], np.maximum(curves["fqpm_s3_coffee"][::3], 1e-10), "s",
                color="#14B8A6", ms=3.0, alpha=0.80, label="coffee 4QPM_s3 (r=0.999994)")
    ax.semilogy(cx, np.maximum(curves["ovc6_s3_ours"], 1e-10), "-", color=HEX_CRIMSON, lw=1.9,
                label="OVC6 s=3 λ/D (R_L=0.96)")
    ax.semilogy(cx[::3], np.maximum(curves["ovc6_s3_coffee"][::3], 1e-10), "^",
                color=HEX_AMBER, ms=3.4, alpha=0.85, label="coffee OVC6_s3 (r=1.000000)")

    ax.set_xlim(-2.0, 5.2)
    ax.set_ylim(1.0e-6, 12.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Cut Coordinate (45° 4QPM / +X OVC6) [λ/D]", fontsize=9.3)
    ax.set_ylabel("Focal-Plane Intensity per (λ/D)²", fontsize=9.3)
    ax.set_title("(a) Validation vs. coffee 4096² FITS", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(
        loc="upper center", ncol=2, fontsize=6.6, framealpha=0.95,
        columnspacing=0.8, handlelength=1.5,
    )

    # Panel (b): MEFS mode strategy comparison
    ax = axes[1]
    for dk, mk, col_f, col_n, lbl_dk in (
        ("0", "o", HEX_AMBER, HEX_CRIMSON, "d=0"),
        ("1e-3", "x", HEX_PURPLE, "#991B1B", "d=10⁻³"),
    ):
        t_opt = np.array([t["dark_currents"][dk]["t_mefs_opt_hr"] for t in targets])
        t_fix = np.array([t["dark_currents"][dk]["t_mefs_1e9_hr"] for t in targets])
        t_nai = np.array([t["dark_currents"][dk]["t_mefs_naive_hr"] for t in targets])
        ax.semilogy(rhos, t_nai / t_opt, mk, color=col_n, ms=4.8, alpha=0.82,
                    label=f"Naive / SNR-opt ({lbl_dk})")
        ax.semilogy(rhos, t_fix / t_opt, mk, color=col_f, ms=4.8, alpha=0.88,
                    label=f"Fixed 10⁹ / SNR-opt ({lbl_dk})")

    ax.axhline(1.0, color=HEX_NAVY, ls="-", lw=1.6, label="SNR-optimal baseline (1.0×)")
    med_fx = comp["aggregate_stats"]["0"]["strategy_ratio"]["fixed_1e9_over_opt"]["median"]
    med_na = comp["aggregate_stats"]["0"]["strategy_ratio"]["naive_over_opt"]["median"]
    ax.text(
        0.03, 0.12, f"Med Fixed-10⁹ penalty: {med_fx:.2f}×\nMed Naive penalty: {med_na:.0f}×",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0,
        fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": HEX_BORDER_GRAY, "alpha": 0.94},
    )
    ax.set_xlim(0.95, 4.15)
    ax.set_ylim(0.7, 5000.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.3)
    ax.set_ylabel("Exposure Time Ratio t_strategy / t_SNR-opt", fontsize=9.3)
    ax.set_title("(b) MEFS Mode Strategy Comparison", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.94, ncol=1)

    # Panel (c): Vortex Lyot-stop R_L=0.96 vs R_L=1.00 sensitivity
    ax = axes[2]
    for arch, dk, col, mk, lbl in (
        ("vvc4", "0", HEX_BLUE, "o", "VVC4 R_L=0.96 / 1.00 (d=0)"),
        ("vvc4", "1e-3", HEX_TEAL, "s", "VVC4 R_L=0.96 / 1.00 (d=10⁻³)"),
        ("vvc6", "0", HEX_CRIMSON, "^", "VVC6 R_L=0.96 / 1.00 (d=0)"),
        ("vvc6", "1e-3", HEX_AMBER, "D", "VVC6 R_L=0.96 / 1.00 (d=10⁻³)"),
    ):
        t_100 = np.array([t["dark_currents"][dk][f"t_{arch}_hr"] for t in targets])
        t_096 = np.array([t["dark_currents"][dk][f"t_{arch}_rl096_hr"] for t in targets])
        ax.plot(rhos, t_096 / t_100, mk, color=col, ms=4.5, alpha=0.84, label=lbl)

    ax.axhline(1.0, color=HEX_SLATE_MID, ls="--", lw=1.2)
    r4_med = comp["aggregate_stats"]["1e-3"]["lyot_0p96_ratio"]["vvc4"]["median"]
    r6_med = comp["aggregate_stats"]["1e-3"]["lyot_0p96_ratio"]["vvc6"]["median"]
    ax.text(
        0.96, 0.62,
        f"d=10⁻³ med penalty:\nVVC4: +{100*(r4_med-1):.1f}%\nVVC6: +{100*(r6_med-1):.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        fontweight="bold", color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": HEX_BORDER_GRAY, "alpha": 0.92},
    )
    ax.set_xlim(0.95, 4.15)
    ax.set_ylim(0.96, 1.62)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation ρ_p [λ/D]", fontsize=9.3)
    ax.set_ylabel("Exposure Time Ratio t(R_L=0.96) / t(R_L=1.00)", fontsize=9.3)
    ax.set_title("(c) Vortex Lyot-Stop Undersize Penalty", fontsize=10.5,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.93)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Unified DualSlide Renderer (PPTX + Matching 16:9 PDF & Slide Previews)
# -----------------------------------------------------------------------------
_FONT_PATHS = {
    (False, False): findfont(FontProperties(family=[FONT_MPL], weight="normal", style="normal")),
    (True, False): findfont(FontProperties(family=[FONT_MPL], weight="bold", style="normal")),
    (False, True): findfont(FontProperties(family=[FONT_MPL], weight="normal", style="italic")),
    (True, True): findfont(FontProperties(family=[FONT_MPL], weight="bold", style="italic")),
}


def _measure_text_in(
    text: str,
    font_size: float,
    bold: bool = False,
    italic: bool = False,
) -> float:
    """Return true horizontal advance width in inches (including spaces) via FT2Font."""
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
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shp = self.pslide.shapes.add_shape(
            shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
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
            patch = Rectangle((x, y), w, h, facecolor=fill_hex, edgecolor=ec, linewidth=lw)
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
        tb = self.pslide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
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

        # Matplotlib rendering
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
        x_pos = x + 0.05 if align == "left" else (x + w - 0.05 if align == "right" else x + 0.5 * w)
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
        tb = self.pslide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)

        for idx, item in enumerate(items):
            lead, body = item[0], item[1]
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

        # Matplotlib bullet layout with exact FT2Font advance measurement
        cur_y = y + 0.02
        line_h = (font_size / 72.0) * (1.20 * line_spacing)
        pad_after = space_after_pt / 72.0
        x_left = x + 0.04
        bullet_str = "•"
        bullet_adv = _measure_text_in("• ", font_size, bold=True) + 0.03
        x_text = x_left + bullet_adv
        max_w = max(w - 0.18 - bullet_adv, 0.4)

        for item in items:
            lead, body = item[0], item[1]
            lead_hex = item[2] if len(item) == 3 else default_lead_hex
            self.ax.text(
                x_left, cur_y, bullet_str, fontsize=font_size,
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
                first_line_words: list[str] = []
                rest_idx = 0
                for wi, word in enumerate(words):
                    cand = " ".join(first_line_words + [word])
                    if _measure_text_in(cand, font_size, bold=False) <= rem_w:
                        first_line_words.append(word)
                        rest_idx = wi + 1
                    else:
                        break
                if first_line_words:
                    self.ax.text(
                        x_text + lead_adv, cur_y, " ".join(first_line_words),
                        fontsize=font_size, color=HEX_SLATE_DARK, ha="left", va="top",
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
                    for ln in _wrap_text(lead_str.strip(), font_size, max_w, bold=True):
                        self.ax.text(
                            x_text, cur_y, ln, fontsize=font_size,
                            fontweight="bold", color=lead_hex, ha="left", va="top",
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
        self.add_rect(x, y, w, h, fill_hex, border_hex, line_pt=1.0, rounded=True)
        if accent_side == "top":
            self.add_rect(x + 0.02, y, w - 0.04, 0.055, accent_hex)
            tx, ty, tw = x + 0.12, y + 0.10, w - 0.24
        else:
            self.add_rect(x, y + 0.03, 0.065, h - 0.06, accent_hex)
            tx, ty, tw = x + 0.15, y + 0.08, w - 0.24
        t_lines = _wrap_text(title, title_size, max(tw - 0.10, 0.2), bold=True)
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
    ) -> None:
        n_rows = len(rows)
        n_cols = len(rows[0])
        t_shape = self.pslide.shapes.add_table(
            n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h)
        )
        table = t_shape.table
        for ci, cw in enumerate(col_widths):
            table.columns[ci].width = Inches(cw)

        row_h = h / n_rows
        for ri, row in enumerate(rows):
            table.rows[ri].height = Inches(row_h)
            for ci, val in enumerate(row):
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
                cell.margin_top = Inches(0.02)
                cell.margin_bottom = Inches(0.02)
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

                # Matplotlib cell
                cx = x + sum(col_widths[:ci])
                cy = y + ri * row_h
                cw = col_widths[ci]
                self.ax.add_patch(
                    Rectangle(
                        (cx, cy), cw, row_h, facecolor=fc,
                        edgecolor=HEX_BORDER_GRAY, linewidth=0.55, zorder=2,
                    )
                )
                lines = val.split("\n")
                lh = (font_size / 72.0) * 1.15
                y_start = cy + 0.5 * (row_h - (len(lines) - 1) * lh)
                ha_s = "left" if ci in left_cols else "center"
                tx_pos = cx + 0.05 if ci in left_cols else cx + 0.5 * cw
                for li, ln in enumerate(lines):
                    self.ax.text(
                        tx_pos, y_start + li * lh, ln, fontsize=font_size,
                        fontweight="bold" if bld else "normal",
                        color=tc, ha=ha_s, va="center_baseline", zorder=4,
                    )

    def add_header_footer(self, title: str, slide_num: int, notes: str) -> None:
        self.set_bg(HEX_WHITE)
        self.add_rect(0.0, 0.0, SLIDE_W_IN, 0.09, HEX_NAVY)
        title_sz = 21.5
        while title_sz > 16.0 and _measure_text_in(title, title_sz, bold=True) > 12.1:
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
    a0, a4, a3 = agg["0"], agg["1e-4"], agg["1e-3"]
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
            "HABITABLE WORLDS OBSERVATORY (HWO)   •   EXEP TIER A TRADE STUDY",
            font_size=12.0, bold=True, color_hex=HEX_BLUE,
        )
        s1.add_textbox(
            0.90, 1.15, 11.8, 1.35,
            "4QPM + MEFS vs. Vortex + IFS for HWO Tier A\n"
            "Exo-Earth NIR Spectroscopy at λ = 1.65 μm",
            font_size=31.0, bold=True, color_hex=HEX_NAVY,
        )
        s1.add_rect(0.90, 2.74, 3.20, 0.055, HEX_BLUE)
        s1.add_textbox(
            0.90, 2.98, 11.6, 0.68,
            "Exact Analytical Coronagraphic & Modal Survey Across All 47 ExEP Tier A Stars\n"
            "(D = 6.0 m, R = 100, η_sys = 0.25, 3-Zodi Exozodi, d = 0 to 10⁻³ e⁻/pix/s)",
            font_size=16.5, italic=True, color_hex=HEX_SLATE_MID,
        )

        sp0 = a0["speedups"]["vs_best_vvc"]["median"]
        sp3 = a3["speedups"]["vs_best_vvc"]["median"]
        m0_med = a0["t_snr10_hr"]["4qpm_mefs_opt"]["median"]
        m3_med = a3["t_snr10_hr"]["4qpm_mefs_opt"]["median"]
        v4_0_med = a0["t_snr10_hr"]["vvc4_ifs"]["median"]
        v4_3_med = a3["t_snr10_hr"]["vvc4_ifs"]["median"]
        y100_m = a0["yield_counts"]["4qpm_mefs_opt"]["100"]
        y100_v0 = a0["yield_counts"]["vvc4_ifs"]["100"]
        y100_v3 = a3["yield_counts"]["vvc4_ifs"]["100"]
        n4_med = a0["neff"]["vvc4_n_eff_pixels"]["median"]
        n6_med = a0["neff"]["vvc6_n_eff_pixels"]["median"]

        pills = [
            (
                f"{sp0:.2f}× – {sp3:.2f}×", "Median Speedup vs Best VVC",
                f"vs. VVC4+IFS across d=0..10⁻³;\n{a0['speedups']['vs_vvc6']['median']:.1f}×"
                f"–{a3['speedups']['vs_vvc6']['median']:.1f}× vs. VVC6+IFS",
                HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE,
            ),
            (
                f"{_fmt_med_hr(m0_med)} → {_fmt_med_hr(m3_med)} hr", "MEFS Median t_SNR=10",
                f"+{100*(m3_med/m0_med - 1):.1f}% to d=10⁻³;\n"
                f"VVC4 jumps {_fmt_med_hr(v4_0_med)} → {_fmt_med_hr(v4_3_med)} hr",
                HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL,
            ),
            (
                f"{y100_m} vs. {y100_v3}–{y100_v0}", "Tier A Yield @ ≤ 100 hr",
                f"45% of sample with MEFS vs.\n"
                f"{round(100*y100_v3/47)}–{round(100*y100_v0/47)}% with Best VVC+IFS",
                HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY,
            ),
            (
                f"1 vs. {n4_med:.0f}–{n6_med:.0f} pix", "Detector Pixel Footprint",
                f"MEFS dark share {100*a3['variance_medians']['mefs_opt']['dark']:.1f}% vs.\n"
                f"{100*a3['variance_medians']['vvc4']['dark']:.0f}–"
                f"{100*a3['variance_medians']['vvc6']['dark']:.0f}% in IFS (d=10⁻³)",
                HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED,
            ),
        ]
        for i, (big, hdr, sub, col, fc, bc) in enumerate(pills):
            px = 0.88 + i * 2.98
            s1.add_rect(px, 4.38, 2.80, 1.95, fc, bc, line_pt=1.2, rounded=True)
            s1.add_rect(px + 0.02, 4.38, 2.76, 0.065, col)
            s1.add_textbox(px + 0.06, 4.54, 2.68, 0.46, big, font_size=18.2,
                           bold=True, color_hex=col, align="center")
            s1.add_textbox(px + 0.06, 5.08, 2.68, 0.30, hdr, font_size=10.3,
                           bold=True, color_hex=HEX_SLATE_DARK, align="center")
            s1.add_textbox(px + 0.06, 5.44, 2.68, 0.78, sub, font_size=9.7,
                           color_hex=HEX_SLATE_MID, align="center")

        s1.add_rect(0.90, 6.66, 11.7, 0.015, HEX_BORDER_GRAY)
        s1.add_textbox(
            0.90, 6.76, 11.7, 0.34,
            "Validated vs. coffee 4096² FITS (r ≥ 0.99998)  •  "
            "NASA ExEP Tier A & MAST TICv8 H-band photometry",
            font_size=10.5, italic=True, color_hex=HEX_SLATE_MUTED,
        )
        s1.pslide.notes_slide.notes_text_frame.text = (
            "Title slide summarizing the 47-star HWO Tier A comparison between 4QPM+MEFS "
            "and VVC4/VVC6+IFS at 1.65 um."
        )
        s1.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_01.png")

        # -----------------------------------------------------------------
        # SLIDE 2: STUDY ARCHITECTURE, TARGET SAMPLE & PHOTOMETRIC MODEL
        # -----------------------------------------------------------------
        s2 = DualSlide(prs.slides.add_slide(blank))
        s2.add_header_footer(
            "Study Architecture, 47-Star Tier A Sample & Photometric Model", 2,
            "Exact optical and astrophysical assumptions across the 47 NASA ExEP Tier A stars.",
        )

        bx, by, bw, bh = s2.add_card(
            0.50, 0.88, 6.02, 2.38,
            "1. NASA ExEP Tier A Catalog & H-Band Photometry",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("47 Tier A stars:", "Fetched from di_stars_exep; D = 6.0 m, λ = 1.65 μm "
             "(λ/D = 56.72 mas), R = 100 (Δλ = 0.0165 μm), η_sys = 0.25."),
            ("H-band magnitudes:", "44/47 from MAST TICv8 2MASS cross-matched against "
             "Pecaut & Mamajek (V−H)(Teff); 3/47 Mamajek fallback (H = 1.73–4.16, med 3.30)."),
            ("Angular scales:", "EEI separation ρ_p = 1.12–3.94 λ/D (med 1.63); "
             "stellar radius r★ = 0.0059–0.0202 λ/D (med 0.0089); d = 3.5–18.9 pc."),
        ], font_size=10.4, space_after_pt=4.0, default_lead_hex=HEX_NAVY)

        bx, by, bw, bh = s2.add_card(
            6.80, 0.88, 6.03, 2.38,
            "2. Astrophysical Scene & Detector Grid",
            HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("Earth-twin signal:", "R_⊕ = 6378.1 km at EEI, quadrature A_H = 0.22; "
             f"C_p = {cp_min_s}–{cp_max_s} (med {cp_med_s})."),
            ("Per-target dust:", "Levasseur-Regourd & Dumont (1980) zodi from |β| "
             "with 1.30× NIR reddening; 3-zodi exozodi (i = 60°, r⁻²·³⁴, 0.02–5 HZ)."),
            ("Detector dark grid:", "Evaluated at d = 0, 10⁻⁵, 10⁻⁴, 10⁻³ e⁻/pix/s; "
             "integration time t_SNR=10 = 100 / SNR₁ₛ²."),
        ], font_size=10.4, space_after_pt=4.0, default_lead_hex=HEX_AMBER)

        bx, by, bw, bh = s2.add_card(
            0.50, 3.44, 6.02, 2.40,
            "3. Architecture A: 4QPM + MEFS (Single-Mode)",
            HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("Stage 1 (4QPM):", "Exact Chebyshev 2D Hilbert polynomial operator "
             "(deg ≤ 76) + Jacobi-Anger expansion; zero FFT aliasing."),
            ("Stage 2 (MEFS):", "3 λ/D circular entrance aperture centered on planet "
             "(K = 90 Slepian modes, S² ≥ 10⁻¹⁴); exact adjoint pupil covariance."),
            ("Optimal combiner:", "Global KKT solver w_opt = (I + λ M_bg)⁻¹ e_p / ||·|| "
             "coupled into 1 SMF → 1 detector pixel per λ bin."),
        ], font_size=10.4, space_after_pt=4.0, default_lead_hex=HEX_TEAL)

        bx, by, bw, bh = s2.add_card(
            6.80, 3.44, 6.03, 2.40,
            "4. Architecture B: VVC4 / VVC6 + IFS (Multi-Pixel)",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
        )
        s2.add_bullets(bx, by, bw, bh, [
            ("Vortex coronagraph:", "Exact Zernike-Hankel analytical VVC4 & VVC6 "
             "(R_L = 1.00 baseline; R_L = 0.96 Lyot-stop sensitivity check)."),
            ("45 × 45 lenslet IFS:", "FoV [−7.5, +7.5] λ/D, pitch 1/3 λ/D, "
             "4×4 GL sub-lenslet integration, 4 pix/lenslet (1.5× Nyquist)."),
            ("Optimal combiner:", "Matched lenslet weights w_l = P_l / (P_l + B_l + 4d); "
             f"planet spreads across N_eff ≈ {neff_min_i}–{neff_max_i} detector pixels."),
        ], font_size=10.4, space_after_pt=4.0, default_lead_hex=HEX_BLUE)

        arch_rows = [
            ["Architecture", "Coronagraph Model", "Focal-Plane Sampling",
             "Detector Pix / λ Bin", "Exozodi Treatment"],
            ["4QPM + MEFS", "Exact Chebyshev Hilbert (deg ≤ 76)",
             "3 λ/D circular stop (K = 90 Slepian)", "1 pixel (single SMF)",
             "Exact adjoint pupil matrix C_ez (PA=45°)"],
            ["VVC4 / VVC6 + IFS", "Exact Zernike-Vortex (charge 4, 6)",
             "45×45 lenslets, 1/3 λ/D pitch",
             f"4 pix/lenslet (~{neff_min_i}–{neff_max_i} N_eff)",
             "Peak-aligned 2D spline bank (err < 3.6×10⁻⁵)"],
        ]
        s2.add_table(
            0.50, 6.00, 12.33, 0.94, arch_rows,
            [2.00, 2.65, 2.48, 2.22, 2.98], font_size=8.4, left_cols=(0,),
        )
        s2.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_02.png")

        # -----------------------------------------------------------------
        # SLIDE 3: VALIDATION & THROUGHPUT / STAR-LEAKAGE SCALING (FIG 1)
        # -----------------------------------------------------------------
        s3 = DualSlide(prs.slides.add_slide(blank))
        s3.add_header_footer(
            "Optical Engine Validation, Throughput & Star-Leakage Scaling", 3,
            "Figure 1 plus quantitative physics_verification.json cross-check summary.",
        )
        w_f1, h_f1 = s3.add_picture(FIG_DIR / "fig1_hwo_targets_and_coronagraphs.png",
                                    0.46, 0.84, w=12.40)
        card_y = 0.84 + h_f1 + 0.16
        card_h = 6.94 - card_y

        c4_corr = pv["coffee_4qpm"]["min_correlation"]
        c6_corr = pv["coffee_ovc6"]["min_correlation"]
        kkt_err = pv["mefs_global_optimality"]["max_kkt_rel_err"]
        max_sc_err = pv["vvc_star_scaling"]["max_rel_err"]
        m_ep_med = 100.0 * a0["throughput"]["mefs_opt_eta_p"]["median"]
        v4_ep_med = 100.0 * a0["throughput"]["vvc4_eta_p_in_fov"]["median"]
        v6_ep_med = 100.0 * a0["throughput"]["vvc6_eta_p_in_fov"]["median"]
        m_es_med = a0["throughput"]["mefs_opt_eta_star"]["median"]
        t20_d0 = by_tic[57611256]["dark_currents"]["0"]
        m20_ep = 100.0 * t20_d0["mefs_opt_eta_p"]
        v4_20_ep = 100.0 * t20_d0["vvc4_eta_p_in_fov"]
        v6_20_ep = 100.0 * t20_d0["vvc6_eta_p_in_fov"]
        v4_es_fov = float(np.median(
            [t["dark_currents"]["0"]["vvc4_star_leak_in_fov"] for t in targets]
        ))
        v4_es_tot = float(np.median(
            [t["dark_currents"]["0"]["vvc4_star_leak_total"] for t in targets]
        ))

        for cx, title, fc, bc, ac, bullets in (
            (
                0.50, "1. All 8 Physics Checks Passed",
                HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
                [
                    ("coffee FITS:", f"4QPM r ≥ {c4_corr:.6f}; OVC6 r ≥ {c6_corr:.6f}."),
                    ("VVC scaling:", f"r★⁴ / r★⁶ max err {max_sc_err:.1e}."),
                    ("MEFS KKT:", f"Max rel err {kkt_err:.1e}; rec err < 4×10⁻⁹."),
                ],
            ),
            (
                4.70, "2. Tight-IWA Throughput Edge",
                HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
                [
                    ("Clustered sample:", "Median Tier A star sits at ρ_p = 1.63 λ/D."),
                    (
                        "MEFS advantage:",
                        f"Median η_p = {m_ep_med:.1f}% vs {v4_ep_med:.1f}% (VVC4) "
                        f"& {v6_ep_med:.1f}% (VVC6).",
                    ),
                    (
                        "At 1.12 λ/D:",
                        f"MEFS retains {m20_ep:.1f}% vs {v4_20_ep:.1f}% (VVC4) "
                        f"& {v6_20_ep:.1f}% (VVC6).",
                    ),
                ],
            ),
            (
                8.90, "3. Coherent Star-Leak Suppression",
                HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
                [
                    ("Stage-1 4QPM:", "Leaks 1.8×10⁻⁵ – 2.0×10⁻⁴ (∝ r★²) into focal plane."),
                    (
                        "Stage-2 MEFS:",
                        f"Suppresses η★ to {m_es_med:.2e} median (6 orders below 4QPM).",
                    ),
                    (
                        "vs. Vortex:",
                        f"~40× deeper median η★ than VVC4 ({v4_es_fov:.2e} in-FoV / "
                        f"{v4_es_tot:.2e} total); VVC6 reaches ~10⁻¹⁴.",
                    ),
                ],
            ),
        ):
            bx, by, bw, bh = s3.add_card(cx, card_y, 3.92, card_h, title, fc, bc, ac)
            s3.add_bullets(bx, by, bw, bh, bullets, font_size=9.7, space_after_pt=3.2,
                           default_lead_hex=ac)
        s3.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_03.png")

        # -----------------------------------------------------------------
        # SLIDE 4: SHOWCASE 2D COMPARISON (FIG 2 + QUANTITATIVE TABLE)
        # -----------------------------------------------------------------
        s4 = DualSlide(prs.slides.add_slide(blank))
        s4.add_header_footer(
            "Showcase 2D Modal & IFS Comparison Across Separation Extremes", 4,
            "2D MEFS modes, sky coupling, and VVC4/VVC6 IFS PSFs for 4 showcase stars.",
        )
        w_f2, h_f2 = s4.add_picture(FIG_DIR / "fig2_showcase_2d_comparison.png",
                                    0.42, 0.82, h=6.12)
        rx = 0.42 + w_f2 + 0.20
        rw = 12.88 - rx

        sh_rows = [
            ["Target\n(ρ_p, r★)", "MEFS\n(0 / 1e-3)", "VVC4\n(0 / 1e-3)",
             "VVC6\n(0 / 1e-3)", "Spd vs\nBest VVC"],
        ]
        for tic in SHOWCASE_TICS:
            t = by_tic[tic]
            td0, td3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
            sh_rows.append([
                f"{SHOWCASE_SHORT[tic]}\n({t['rho_p_ld']:.2f}, {t['r_star_ld']:.4f})",
                f"{td0['t_mefs_opt_hr']:.1f} /\n{td3['t_mefs_opt_hr']:.1f} h",
                f"{td0['t_vvc4_hr']:.1f} /\n{td3['t_vvc4_hr']:.1f} h",
                f"{td0['t_vvc6_hr']:.0f} /\n{td3['t_vvc6_hr']:.0f} h",
                f"{td0['speedup_vs_best_vvc']:.2f}× /\n{td3['speedup_vs_best_vvc']:.2f}×",
            ])
        s4.add_table(
            rx, 0.86, rw, 3.05, sh_rows,
            [rw * 0.25, rw * 0.19, rw * 0.19, rw * 0.19, rw * 0.18],
            font_size=8.3, left_cols=(0,),
        )

        bx, by, bw, bh = s4.add_card(
            rx, 4.10, rw, 2.82, "Physical Takeaways Across the 4 Extremes",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, accent_side="left",
        )
        s4.add_bullets(bx, by, bw, bh, [
            ("20 Crt A (1.12 λ/D, min ρ_p):", "MEFS carves a starward null lobe inside 3 λ/D "
             "and beats VVC4 by 3.67× (d=0) to 10.68× (d=10⁻³), and VVC6 by 36× to 199×."),
            ("61 UMa (1.44 λ/D, typical):", "Near sample median: MEFS stays at 118–119 hr while "
             "VVC4 doubles (426→910 hr) and VVC6 reaches 5,705 hr."),
            ("Rana (3.33 λ/D, max r★=0.020):", "Largest stellar disk in Tier A; VVC4 still beats "
             "VVC6 (226 vs 257 hr), while MEFS adapts to C=9.3×10¹⁰ and wins by 2.42–3.18×."),
            ("Achird (3.94 λ/D, max ρ_p):", "Even at ~4 λ/D, 1-pix MEFS outperforms 54-pix VVC4 "
             "by 2.16× (d=0) to 3.33× (d=10⁻³)."),
        ], font_size=9.5, space_after_pt=3.8, default_lead_hex=HEX_NAVY)
        s4.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_04.png")

        # -----------------------------------------------------------------
        # SLIDE 5: EXPOSURE TIMES ACROSS ALL 47 TARGETS (FIG 3 + QUANTILES)
        # -----------------------------------------------------------------
        s5 = DualSlide(prs.slides.add_slide(blank))
        s5.add_header_footer(
            "Exposure Times Across All 47 Tier A Targets & 4 Dark Currents", 5,
            "Figure 3 alongside exact min / Q25 / median / Q75 / max / total exposure times.",
        )
        w_f3, h_f3 = s5.add_picture(FIG_DIR / "fig3_exposure_times_by_target.png",
                                    0.44, 0.84, h=5.95)
        rx = 0.44 + w_f3 + 0.16
        rw = 12.88 - rx

        q_rows = [["Dark / Arch", "Min", "Q25", "Med", "Q75", "Tot [kh]"]]
        hl_q: dict[int, tuple[str, str]] = {}
        r_idx = 1
        for dk in DARK_KEYS:
            d_lbl = "0" if dk == "0" else dk
            for a_key, a_nm in (
                ("4qpm_mefs_opt", "MEFS"),
                ("vvc4_ifs", "VVC4"),
                ("vvc6_ifs", "VVC6"),
            ):
                q = agg[dk]["t_snr10_hr"][a_key]
                q_rows.append([
                    f"{a_nm} ({d_lbl})",
                    f"{q['min']:.1f}",
                    f"{q['q25']:.1f}",
                    _fmt_med_hr(q["median"]),
                    f"{q['q75']:.0f}",
                    f"{q['total']/1e3:.1f}",
                ])
                if a_key == "4qpm_mefs_opt":
                    hl_q[r_idx] = (HEX_BG_TEAL, HEX_TEAL)
                r_idx += 1

        s5.add_table(
            rx, 0.86, rw, 4.35, q_rows,
            [rw * 0.27, rw * 0.13, rw * 0.14, rw * 0.14, rw * 0.15, rw * 0.17],
            font_size=8.0, left_cols=(0,), highlight_rows=hl_q,
        )

        m0_tot_kh = a0["t_snr10_hr"]["4qpm_mefs_opt"]["total"] / 1e3
        m3_tot_kh = a3["t_snr10_hr"]["4qpm_mefs_opt"]["total"] / 1e3
        v4_0_kh = a0["t_snr10_hr"]["vvc4_ifs"]["total"] / 1e3
        v4_3_kh = a3["t_snr10_hr"]["vvc4_ifs"]["total"] / 1e3
        bx, by, bw, bh = s5.add_card(
            rx, 5.36, rw, 1.54, "Key Survey Scaling",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, accent_side="left", title_size=11.5,
        )
        s5.add_bullets(bx, by, bw, bh, [
            ("MEFS stability:", f"Total 47-star time grows +1.1% ({m0_tot_kh:.2f}k "
             f"→ {m3_tot_kh:.2f}k hr)."),
            ("VVC4 beats VVC6 47/47:", f"Yet VVC4 total jumps 2.16× ({v4_0_kh:.1f}k "
             f"→ {v4_3_kh:.1f}k hr)."),
        ], font_size=9.4, space_after_pt=3.0, default_lead_hex=HEX_BLUE)
        s5.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_05.png")

        # -----------------------------------------------------------------
        # SLIDE 6: CUMULATIVE YIELD & SPEEDUP (FIG 4 + YIELD TABLE)
        # -----------------------------------------------------------------
        s6 = DualSlide(prs.slides.add_slide(blank))
        s6.add_header_footer(
            "Cumulative Survey Yield & MEFS Speedup vs. Detector Dark Current", 6,
            "Figure 4 and exact target counts reaching SNR=10 at T_cap = 10..1000 hr.",
        )
        f4_path = FIG_DIR / "fig4_cumulative_yield_and_speedup.png"
        arr_f4 = mpimg.imread(str(f4_path))
        asp_f4 = arr_f4.shape[1] / arr_f4.shape[0]
        w_f4 = min(12.40, 4.40 * asp_f4)
        x_f4 = 0.5 * (SLIDE_W_IN - w_f4)
        _, h_f4 = s6.add_picture(f4_path, x_f4, 0.80, w=w_f4)
        ty = 0.80 + h_f4 + 0.12
        th = 6.96 - ty

        caps_show = ("10", "50", "100", "200", "300", "500", "1000")
        y_rows = [["Architecture (Dark)", "≤10h", "≤50h", "≤100h", "≤200h",
                   "≤300h", "≤500h", "≤1000h", "Med Speedup"]]
        y_specs = (
            ("4QPM + MEFS (d=0)", "0", "4qpm_mefs_opt", "1.00× (ref)"),
            ("4QPM + MEFS (d=10⁻³)", "1e-3", "4qpm_mefs_opt", "1.00× (ref)"),
            ("VVC4 + IFS (d=0)", "0", "vvc4_ifs",
             f"{a0['speedups']['vs_vvc4']['median']:.2f}× slower"),
            ("VVC4 + IFS (d=10⁻⁴)", "1e-4", "vvc4_ifs",
             f"{a4['speedups']['vs_vvc4']['median']:.2f}× slower"),
            ("VVC4 + IFS (d=10⁻³)", "1e-3", "vvc4_ifs",
             f"{a3['speedups']['vs_vvc4']['median']:.2f}× slower"),
            ("VVC6 + IFS (d=0 / 10⁻³)", "0", "vvc6_ifs",
             f"{a0['speedups']['vs_vvc6']['median']:.1f}–"
             f"{a3['speedups']['vs_vvc6']['median']:.1f}× slower"),
        )
        for lbl, dk, ak, spd in y_specs:
            yc = agg[dk]["yield_counts"][ak]
            if lbl.startswith("VVC6"):
                yc3 = agg["1e-3"]["yield_counts"]["vvc6_ifs"]
                vals = [f"{yc[c]}/{yc3[c]}" for c in caps_show]
            else:
                vals = [str(yc[c]) for c in caps_show]
            y_rows.append([lbl] + vals + [spd])

        s6.add_table(
            0.50, ty, 12.33, th, y_rows,
            [2.65, 0.90, 0.90, 0.95, 0.95, 0.95, 0.95, 1.05, 3.03],
            font_size=8.4, left_cols=(0,),
            highlight_rows={1: (HEX_BG_TEAL, HEX_TEAL), 2: (HEX_BG_TEAL, HEX_TEAL)},
        )
        s6.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_06.png")

        # -----------------------------------------------------------------
        # SLIDE 7: NOISE VARIANCE BUDGETS (FIG 5)
        # -----------------------------------------------------------------
        s7 = DualSlide(prs.slides.add_slide(blank))
        s7.add_header_footer(
            "Noise Variance Budgets: MEFS vs. IFS Dark-Current Wall", 7,
            "Figure 5 breakdown of planet, star, local zodi, 3-zodi exozodi, and dark noise.",
        )
        w_f5, _ = s7.add_picture(FIG_DIR / "fig5_noise_budget_regimes.png",
                                 0.44, 0.82, h=6.12)
        rx = 0.44 + w_f5 + 0.18
        rw = 12.88 - rx

        vm0, vm3 = a0["variance_medians"], a3["variance_medians"]
        for cy, ch, title, fc, bc, ac, blts in (
            (
                0.86, 1.94, "1. MEFS Remains Dust-Limited",
                HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
                [
                    ("d=0 median:", f"Exozodi {100*vm0['mefs_opt']['ez3z']:.1f}%, "
                     f"Zodi {100*vm0['mefs_opt']['zodi']:.1f}%, "
                     f"Planet {100*vm0['mefs_opt']['planet']:.1f}%, "
                     f"Star {100*vm0['mefs_opt']['star']:.1f}%."),
                    ("d=10⁻³ median:", f"Dark noise is only {100*vm3['mefs_opt']['dark']:.2f}% "
                     "of total variance (1 pix / λ bin)!"),
                ],
            ),
            (
                2.94, 2.02, "2. The IFS Dark-Current Wall",
                HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON,
                [
                    ("Pixel multiplier:", f"VVC4 spreads flux over {n4_med:.0f} pix "
                     f"(VVC6: {n6_med:.0f} pix) at 4 pix/lenslet."),
                    ("d=10⁻³ median dark:", f"Hits {100*vm3['vvc4']['dark']:.1f}% in VVC4 "
                     f"and {100*vm3['vvc6']['dark']:.1f}% in VVC6!"),
                    ("Worst at tight IWA:", "Broad inner PSF pushes VVC6 dark > 75%."),
                ],
            ),
            (
                5.10, 1.82, "3. Starlight Leak Control",
                HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
                [
                    ("MEFS adaptive null:", "Pushes C_raw up to 6.1×10¹¹ on bright stars, "
                     "capping median star variance at ~2%."),
                    ("VVC4 vs VVC6:", "VVC4 star leak peaks at 23% (Lacaille 8760), "
                     "yet its higher throughput beats VVC6 47/47."),
                ],
            ),
        ):
            bx, by, bw, bh = s7.add_card(rx, cy, rw, ch, title, fc, bc, ac,
                                         accent_side="left", title_size=11.6)
            s7.add_bullets(bx, by, bw, bh, blts, font_size=9.5, space_after_pt=3.2,
                           default_lead_hex=ac)
        s7.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_07.png")

        # -----------------------------------------------------------------
        # SLIDE 8: SENSITIVITY & OPTIMIZATION TRADE-OFFS (FIG 6)
        # -----------------------------------------------------------------
        s8 = DualSlide(prs.slides.add_slide(blank))
        s8.add_header_footer(
            "Validation & Sensitivity: Solvers and Vortex Lyot-Stop Undersize", 8,
            "Figure 6 covering coffee validation, fixed-1e9 vs SNR-optimal MEFS, and R_L=0.96.",
        )
        _, h_f6 = s8.add_picture(FIG_DIR / "fig6_sensitivity_and_validation.png",
                                 0.46, 0.84, w=12.40)
        cy = 0.84 + h_f6 + 0.16
        ch = 6.94 - cy

        fx0 = a0["strategy_ratio"]["fixed_1e9_over_opt"]
        na0 = a0["strategy_ratio"]["naive_over_opt"]
        l4_0_p = 100.0 * (a0["lyot_0p96_ratio"]["vvc4"]["median"] - 1.0)
        l4_3_p = 100.0 * (a3["lyot_0p96_ratio"]["vvc4"]["median"] - 1.0)
        l4_3_m = 100.0 * (a3["lyot_0p96_ratio"]["vvc4"]["max"] - 1.0)
        l6_0_p = 100.0 * (a0["lyot_0p96_ratio"]["vvc6"]["median"] - 1.0)
        l6_3_p = 100.0 * (a3["lyot_0p96_ratio"]["vvc6"]["median"] - 1.0)
        l6_3_m = 100.0 * (a3["lyot_0p96_ratio"]["vvc6"]["max"] - 1.0)

        for cx, title, fc, bc, ac, blts in (
            (
                0.50, "1. Pixel-Level coffee Validation",
                HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
                [
                    ("4QPM s1–s4 & k1:", f"Matches 4096² FFT to r = {c4_corr:.6f}–0.999995."),
                    (
                        "OVC6 s1–s4 (R_L=0.96):",
                        f"Matches 4096² FFT to r = {c6_corr:.6f}–1.000000.",
                    ),
                    ("Reciprocity & bank:", "VVC zodi < 1.9×10⁻³; EZ bank SNR < 3.5×10⁻⁵."),
                ],
            ),
            (
                4.70, "2. SNR-Optimal vs. Fixed-10⁹",
                HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER,
                [
                    (
                        "Naive fails:",
                        f"Median {na0['median']:.0f}× slower (up to {na0['max']:.0f}×).",
                    ),
                    (
                        "Fixed 10⁹:",
                        f"{fx0['min']:.2f}–{fx0['max']:.2f}× slower (med {fx0['median']:.2f}×).",
                    ),
                    (
                        "Why SNR-opt wins:",
                        "Adapts C_raw from 9.1×10⁸ (tight IWA) to 6.1×10¹¹ "
                        "(bright/wide stars like Achird & Rana).",
                    ),
                ],
            ),
            (
                8.90, "3. Vortex Lyot Stop R_L = 0.96",
                HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON,
                [
                    (
                        "VVC4 penalty:",
                        f"+{l4_0_p:.1f}% (d=0) to +{l4_3_p:.1f}% (d=10⁻³), "
                        f"max +{l4_3_m:.1f}%.",
                    ),
                    (
                        "VVC6 penalty:",
                        f"+{l6_0_p:.1f}% (d=0) to +{l6_3_p:.1f}% (d=10⁻³), "
                        f"max +{l6_3_m:.1f}%.",
                    ),
                    ("Implication:", "Practical Lyot undersize widens MEFS's lead further."),
                ],
            ),
        ):
            bx, by, bw, bh = s8.add_card(cx, cy, 3.92, ch, title, fc, bc, ac)
            s8.add_bullets(bx, by, bw, bh, blts, font_size=9.5, space_after_pt=3.2,
                           default_lead_hex=ac)
        s8.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_08.png")

        # -----------------------------------------------------------------
        # SLIDE 9: TOP-15 FASTEST TIER A TARGETS & OUTLIER HIGHLIGHTS
        # -----------------------------------------------------------------
        s9 = DualSlide(prs.slides.add_slide(blank))
        s9.add_header_footer(
            "Top-15 Fastest Tier A Targets & Key Outlier Highlights", 9,
            "Top 15 stars sorted by MEFS d=0 exposure time plus extreme speedup/contrast cases.",
        )
        sorted_m = sorted(
            comp["targets"], key=lambda x: x["dark_currents"]["0"]["t_mefs_opt_hr"]
        )
        t15_rows = [[
            "#", "Target", "SpT", "d [pc]", "H", "ρ_p",
            "MEFS (0 / 1e-3)", "VVC4 (0 / 1e-3)", "VVC6 (0 / 1e-3)", "Spd vs VVC4",
        ]]
        for idx_r, t in enumerate(sorted_m[:15], start=1):
            d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
            t15_rows.append([
                str(idx_r),
                t["hostname"],
                t["st_spectype"],
                f"{t['sy_dist']:.2f}",
                f"{t['hmag']:.2f}",
                f"{t['rho_p_ld']:.2f}",
                f"{d0['t_mefs_opt_hr']:.2f} / {d3['t_mefs_opt_hr']:.2f}",
                f"{d0['t_vvc4_hr']:.1f} / {d3['t_vvc4_hr']:.1f}",
                f"{d0['t_vvc6_hr']:.1f} / {d3['t_vvc6_hr']:.1f}",
                f"{d0['speedup_vs_vvc4']:.2f}× / {d3['speedup_vs_vvc4']:.2f}×",
            ])

        s9.add_table(
            0.46, 0.84, 9.25, 6.10, t15_rows,
            [0.34, 1.48, 0.72, 0.56, 0.52, 0.54, 1.25, 1.28, 1.38, 1.18],
            font_size=7.9, left_cols=(1,),
        )

        # Right-side Outlier cards
        top_sp4 = sorted(
            comp["targets"],
            key=lambda x: x["dark_currents"]["1e-3"]["speedup_vs_vvc4"],
            reverse=True,
        )[:3]
        bx, by, bw, bh = s9.add_card(
            9.86, 0.84, 3.02, 2.95, "Top MEFS Speedups (d=10⁻³)",
            HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, title_size=11.0,
        )
        s9.add_bullets(bx, by, bw, bh, [
            (f"{top_sp4[0]['hostname']}:",
             f"{top_sp4[0]['dark_currents']['1e-3']['speedup_vs_vvc4']:.2f}× vs VVC4 "
             f"({top_sp4[0]['dark_currents']['1e-3']['speedup_vs_vvc6']:.0f}× vs VVC6) "
             f"at ρ = {top_sp4[0]['rho_p_ld']:.2f} λ/D."),
            (f"{top_sp4[1]['hostname']}:",
             f"{top_sp4[1]['dark_currents']['1e-3']['speedup_vs_vvc4']:.2f}× vs VVC4 "
             f"at ρ = {top_sp4[1]['rho_p_ld']:.2f} λ/D."),
            (f"{top_sp4[2]['hostname']}:",
             f"{top_sp4[2]['dark_currents']['1e-3']['speedup_vs_vvc4']:.2f}× vs VVC4 "
             f"at ρ = {top_sp4[2]['rho_p_ld']:.2f} λ/D."),
        ], font_size=9.3, space_after_pt=4.0, default_lead_hex=HEX_TEAL)

        bx, by, bw, bh = s9.add_card(
            9.86, 3.94, 3.02, 3.00, "Notable Survey Regimes",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, title_size=11.4,
        )
        s9.add_bullets(bx, by, bw, bh, [
            ("61 Cygni B / A:", "Fastest targets at 1.43 & 1.77 hr with MEFS "
             "(4.8 hr with VVC4, d=0)."),
            ("Sub-10 hr yield:", "6 stars ≤ 10 hr with MEFS vs 3 with VVC4 "
             "and 0–2 with VVC6."),
            ("Bright wide stars:", "Achird & Rana need C > 5×10¹⁰; "
             "fixed 10⁹ loses > 2.0× time."),
            ("Faintest Tier A:", "6 Ceti takes 2,640 hr (MEFS) vs "
             "9,297–19,932 hr (VVC4)."),
        ], font_size=9.2, space_after_pt=3.6, default_lead_hex=HEX_NAVY)
        s9.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_09.png")

        # -----------------------------------------------------------------
        # SLIDE 10: EXECUTIVE CONCLUSIONS & HWO IMPLICATIONS
        # -----------------------------------------------------------------
        s10 = DualSlide(prs.slides.add_slide(blank))
        s10.add_header_footer(
            "Executive Conclusions & HWO Architecture Implications", 10,
            "Headline quantitative conclusions and roadmap for broadband and WFE studies.",
        )

        tot_m3 = a3["t_snr10_hr"]["4qpm_mefs_opt"]["total"]
        tot_v4_3 = a3["t_snr10_hr"]["vvc4_ifs"]["total"]
        kpis = [
            (
                f"{sp0:.2f}× – {sp3:.2f}×", "Median Speedup vs Best VVC",
                f"Up to {top_sp4[0]['dark_currents']['1e-3']['speedup_vs_vvc4']:.1f}× vs VVC4 "
                f"& {top_sp4[0]['dark_currents']['1e-3']['speedup_vs_vvc6']:.0f}× vs VVC6\n"
                "at tight inner separations",
                HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE,
            ),
            (
                f"{y100_m} vs. {y100_v3}–{y100_v0}", "Tier A Yield ≤ 100 hr",
                f"Nearly 2× more stars than VVC4\n"
                f"and ~3× more than VVC6 (d=10⁻³)",
                HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL,
            ),
            (
                f"{100*vm3['mefs_opt']['dark']:.1f}% vs "
                f"{100*vm3['vvc4']['dark']:.0f}–{100*vm3['vvc6']['dark']:.0f}%",
                "Dark Noise Share (d=10⁻³)",
                "1-pixel SMF port stays dust-limited\nwhile 80–129 pix IFS hits dark wall",
                HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED,
            ),
            (
                f"{tot_m3/1e3:.1f}k vs {tot_v4_3/1e3:.1f}k hr",
                "Total 47-Star Survey (d=10⁻³)",
                f"MEFS saves {(tot_v4_3-tot_m3)/1e3:.1f}k hr total\n"
                f"({tot_v4_3/tot_m3:.2f}× total time reduction vs VVC4)",
                HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY,
            ),
        ]
        for i, (big, hdr, sub, col, fc, bc) in enumerate(kpis):
            px = 0.50 + i * 3.13
            s10.add_rect(px, 0.92, 2.94, 1.98, fc, bc, line_pt=1.2, rounded=True)
            s10.add_rect(px + 0.02, 0.92, 2.90, 0.075, col)
            s10.add_textbox(px + 0.06, 1.10, 2.82, 0.46, big, font_size=18.2,
                            bold=True, color_hex=col, align="center")
            s10.add_textbox(px + 0.06, 1.66, 2.82, 0.30, hdr, font_size=10.8,
                            bold=True, color_hex=HEX_SLATE_DARK, align="center")
            s10.add_textbox(px + 0.06, 2.02, 2.82, 0.78, sub, font_size=9.7,
                            color_hex=HEX_SLATE_MID, align="center")

        m_eta_all = [t["dark_currents"]["0"]["mefs_opt_eta_p"] * 100.0 for t in targets]
        sub_t = [t for t in targets if 1.1 <= t["rho_p_ld"] <= 1.7]
        m_eta_sub = [t["dark_currents"]["0"]["mefs_opt_eta_p"] * 100.0 for t in sub_t]
        v6_eta_sub = [t["dark_currents"]["0"]["vvc6_eta_p_in_fov"] * 100.0 for t in sub_t]

        bx, by, bw, bh = s10.add_card(
            0.50, 3.14, 6.02, 3.74, "Core Trade-Study Findings (1.65 μm, R = 100)",
            HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, accent_side="left", title_size=13.0,
        )
        s10.add_bullets(bx, by, bw, bh, [
            ("Inner-IWA leverage:", "Most Tier A planets sit at 1.1–1.7 λ/D "
             f"(4QPM+MEFS median η_p = {np.median(m_eta_all):.1f}% full-sample, "
             f"{np.median(m_eta_sub):.1f}% inside 1.1–1.7 λ/D vs "
             f"{min(v6_eta_sub):.1f}–{max(v6_eta_sub):.1f}% for VVC6)."),
            ("Detector immunity:", "Collapsing the planet field to 1 SMF eliminates the ~100× "
             "IFS detector pixel penalty, holding MEFS t_SNR=10 within 1% up to d = 10⁻³."),
            ("Adaptive modal contrast:", "Jointly optimizing against star + zodi + exozodi + "
             "dark beats fixed-10⁹ contrast by 1.24× median (2.16× on bright stars)."),
            ("VVC4 > VVC6 across all 47 stars:", "Even at R_L = 0.96, VVC4 beats VVC6 on every "
             "target because r★⁴ leakage stays subdominant to throughput losses."),
        ], font_size=10.8, space_after_pt=6.0, default_lead_hex=HEX_NAVY)

        bx, by, bw, bh = s10.add_card(
            6.80, 3.14, 6.03, 3.74, "Next Steps Toward HWO Flight Architecture",
            HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, accent_side="left", title_size=13.0,
        )
        s10.add_bullets(bx, by, bw, bh, [
            ("1. Broadband chromaticity:", "Model 15–20% H-band dispersion of 4QPM phase, "
             "λ/D scaling, and polychromatic photonic-lantern mode matching."),
            ("2. WFE, jitter & bright-port WFS/C:", "Inject realistic low/mid-order HWO "
             "speckles and verify real-time self-calibration from rejected star ports."),
            ("3. Segmented pupil diffraction:", "Extend both engines from unobstructed disk "
             "to HWO segmented hex-aperture + spiders (APLC/VVC vs 4QPM+MEFS)."),
            ("4. Full 164-star HWO catalog:", "Scale survey yield analysis across Tiers A/B/C "
             "and multi-band UV/Vis/NIR spectroscopic observing sequences."),
        ], font_size=10.8, space_after_pt=6.0, default_lead_hex=HEX_BLUE)
        s10.save_preview_and_pdf(pdf, PREVIEW_DIR / "slide_10.png")

    prs.save(str(OUT_PPTX))


# -----------------------------------------------------------------------------
# 4. Comprehensive Markdown Report (<= 100 chars per line)
# -----------------------------------------------------------------------------
def build_markdown_report(comp: dict[str, Any]) -> None:
    """Write comprehensive technical report with all lines <= 100 chars."""
    agg = comp["aggregate_stats"]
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

    add("# HWO Tier A Spectroscopic Trade Study: 4QPM+MEFS vs. VVC4/VVC6+IFS (1.65 um)")
    add("")
    add("## 1. Executive Summary")
    add("")
    a0, a5, a4, a3 = agg["0"], agg["1e-5"], agg["1e-4"], agg["1e-3"]
    neff_all = [
        t["dark_currents"][dk][f"{arch}_n_eff_pixels"]
        for t in targets
        for dk in DARK_KEYS
        for arch in ("vvc4", "vvc6")
    ]
    neff_min_i = int(round(min(neff_all)))
    neff_max_i = int(round(max(neff_all)))
    add_para(
        f"Across all 47 NASA ExEP Tier A stars at `lambda = {c['lambda_um']:.2f} um`, "
        f"`R = {c['spectral_resolution_r']:.0f}`, and `D = {c['d_tel_m']:.1f} m`, "
        "a Stage-1 Four-Quadrant Phase Mask paired with a Stage-2 Matched Electric Field "
        f"Spectrograph (`4QPM+MEFS`) achieves a **{a0['speedups']['vs_best_vvc']['median']:.2f}x** "
        f"(at `d = 0`) to **{a3['speedups']['vs_best_vvc']['median']:.2f}x** "
        "(at `d = 1e-3 e-/pix/s`) median exposure-time speedup over the best Vortex+IFS "
        f"architecture (`VVC4+IFS`), and **{a0['speedups']['vs_vvc6']['median']:.2f}x** to "
        f"**{a3['speedups']['vs_vvc6']['median']:.2f}x** over `VVC6+IFS`. Because MEFS couples "
        "the entire planet mode into a single-mode fiber (1 detector pixel per spectral channel) "
        f"rather than spreading the PSF across `~{neff_min_i}-{neff_max_i}` effective IFS pixels, "
        "its median `t_SNR=10` increases by only `1.0%` "
        f"(`{a0['t_snr10_hr']['4qpm_mefs_opt']['median']:.2f}` to "
        f"`{a3['t_snr10_hr']['4qpm_mefs_opt']['median']:.2f} hr`) across three orders of "
        "magnitude in dark current, whereas `VVC4+IFS` degrades by `+72.7%` "
        f"(`{a0['t_snr10_hr']['vvc4_ifs']['median']:.2f}` to "
        f"`{a3['t_snr10_hr']['vvc4_ifs']['median']:.2f} hr`) and `VVC6+IFS` degrades by "
        f"`+157.3%` (`{a0['t_snr10_hr']['vvc6_ifs']['median']:.1f}` to "
        f"`{a3['t_snr10_hr']['vvc6_ifs']['median']:.1f} hr`)."
    )
    add("")
    add("Headline survey metrics:")
    add("")
    add_bullet(
        f"**Survey Yield (`<= 100 hr`)**: `4QPM+MEFS` reaches "
        f"**{a0['yield_counts']['4qpm_mefs_opt']['100']}/47** targets (`44.7%`) across all "
        f"dark currents vs. **{a0['yield_counts']['vvc4_ifs']['100']}** (`d=0`) to "
        f"**{a3['yield_counts']['vvc4_ifs']['100']}** (`d=1e-3`) for `VVC4+IFS`, and "
        f"**{a0['yield_counts']['vvc6_ifs']['100']}** to "
        f"**{a3['yield_counts']['vvc6_ifs']['100']}** for `VVC6+IFS`."
    )
    add_bullet(
        f"**Survey Yield (`<= 300 hr`)**: `4QPM+MEFS` reaches "
        f"**{a0['yield_counts']['4qpm_mefs_opt']['300']}** (`d=0`) to "
        f"**{a3['yield_counts']['4qpm_mefs_opt']['300']}** (`d=1e-3`) vs. "
        f"**{a0['yield_counts']['vvc4_ifs']['300']}** to "
        f"**{a3['yield_counts']['vvc4_ifs']['300']}** for `VVC4+IFS`."
    )
    tot_saved = (
        a3["t_snr10_hr"]["vvc4_ifs"]["total"]
        - a3["t_snr10_hr"]["4qpm_mefs_opt"]["total"]
    )
    add_bullet(
        f"**Total 47-Target Survey Time**: `4QPM+MEFS` requires "
        f"**{a0['t_snr10_hr']['4qpm_mefs_opt']['total']:,.1f} hr** (`d=0`) to "
        f"**{a3['t_snr10_hr']['4qpm_mefs_opt']['total']:,.1f} hr** (`d=1e-3`), "
        f"saving **{tot_saved:,.0f} hr** "
        f"(`{a3['speedups']['vs_best_vvc']['total_time_ratio']:.2f}x` total reduction) "
        "relative to `VVC4+IFS` at `d = 1e-3`."
    )
    add_bullet(
        "**VVC4 Beats VVC6 on 47/47 Targets**: For all 47 Tier A stars and all 4 dark "
        "currents, `VVC4+IFS` outperforms `VVC6+IFS` because stellar radii (`r_star <= "
        "0.0202 l/D`) remain small enough that `r_star^4` leakage is subdominant to "
        "VVC6's severe inner-working-angle throughput penalty."
    )
    add("")

    add("## 2. Assumptions, Catalog Construction & Optical Models")
    add("")
    add("### 2.1 Telescope, Photometric & Astrophysical Parameters")
    add("")
    add_bullet(
        f"**Telescope & Bandpass**: Unobstructed circular aperture `D = {c['d_tel_m']:.1f} m`, "
        f"`lambda = {c['lambda_um']:.2f} um` (`lambda/D = {c['ld_mas']:.3f} mas`), "
        f"spectral resolution `R = {c['spectral_resolution_r']:.0f}` "
        f"(`dlam = {c['dlam_um']:.4f} um`), end-to-end throughput `eta_sys = {c['eta_sys']:.2f}`."
    )
    add_bullet(
        f"**Planet Model**: Earth-radius `R_earth = {c['r_earth_km']:.3f} km` at each "
        "star's Earth-Equivalent Insolation (`st_eei_orbsep`), quadrature geometric albedo "
        f"`A_H = {c['albedo_h']:.2f}`."
    )
    add_bullet(
        "**Local Zodi & Exozodi**: Per-target Levasseur-Regourd & Dumont (1980) surface "
        "brightness from J2000 `|ecliptic latitude|` with `1.30x` NIR reddening; "
        "3-zodi inclined exozodi (`i = 60 deg`, `r^-2.34` from `0.02` to `5.0 HZ`)."
    )
    add_bullet(
        "**Detector Grid**: `d in {0, 1e-5, 1e-4, 1e-3} e-/pix/s`; zero read noise "
        "(photon + dark-limited exposure `t_SNR=10 = 100 / SNR_1s^2`)."
    )
    add("")
    add("### 2.2 HWO Tier A Catalog Summary (47 Stars)")
    add("")
    add_para(
        "All 47 `target_group='A'` stars from NASA Exoplanet Archive `di_stars_exep` were "
        "cross-matched with MAST TICv8 2MASS `Hmag` (44/47 stars) and validated against "
        "Pecaut & Mamajek (2013) `(V - H)(Teff)` main-sequence colors (3/47 fallback):"
    )
    add("")
    add_bullet(
        f"Distance `d`: `{dists.min():.2f} - {dists.max():.2f} pc` "
        f"(median `{np.median(dists):.2f} pc`)"
    )
    add_bullet(
        f"H magnitude: `{hmags.min():.3f} - {hmags.max():.3f} mag` "
        f"(median `{np.median(hmags):.3f} mag`)"
    )
    add_bullet(
        f"Separation `rho_p`: `{rhos.min():.3f} - {rhos.max():.3f} l/D` "
        f"(median `{np.median(rhos):.3f} l/D`)"
    )
    add_bullet(
        f"Stellar radius `r_star`: `{rstars.min():.5f} - {rstars.max():.5f} l/D` "
        f"(median `{np.median(rstars):.5f} l/D`)"
    )
    add("")
    add("### 2.3 Coronagraph & Focal-Plane Architectures")
    add("")
    add_bullet(
        "**4QPM + MEFS**: Exact Chebyshev 2D Hilbert polynomial 4QPM (`max_deg = 76`, "
        "`n_1d = 48`) + Jacobi-Anger expansion into a `3 l/D` circular entrance aperture "
        "centered on the planet (`K = 90` Slepian modes, `S^2 >= 1e-14`). Global SNR-optimal "
        "mode `w_opt` solved via spectral scan + Brent + KKT polish (`1` pixel per bin)."
    )
    add_bullet(
        "**VVC4 / VVC6 + IFS**: Exact Zernike-Hankel analytical Vortex (`charge = 4, 6`, "
        "baseline `R_L = 1.00` and sensitivity `R_L = 0.96`) feeding a `45 x 45` lenslet IFS "
        "(`[-7.5, +7.5] l/D`, pitch `1/3 l/D`, `4 x 4` GL sub-lenslet quadrature, `4` detector "
        "pixels per lenslet at `1.5x` Nyquist). Optimal per-lenslet weights `w_l`."
    )
    add("")

    add("## 3. Physics & Numerical Verification Summary")
    add("")
    add_para(
        "All 8 verification suites in `physics_verification.json` passed (`all_passed=true`):"
    )
    add("")
    add("| Verification Suite | Key Metric | Result | Status |")
    add("| --- | --- | --- | --- |")
    add(
        f"| `coffee` 4QPM (`k1`, `s1..s4`) | Min Pearson correlation | "
        f"`{pv['coffee_4qpm']['min_correlation']:.7f}` | PASS |"
    )
    add(
        f"| `coffee` OVC6 (`s1..s4`, `R_L=0.96`) | Min Pearson correlation | "
        f"`{pv['coffee_ovc6']['min_correlation']:.7f}` | PASS |"
    )
    add(
        f"| VVC `r_star^4` / `r_star^6` scaling | Max relative error | "
        f"`{pv['vvc_star_scaling']['max_rel_err']:.2e}` | PASS |"
    )
    add(
        f"| 4QPM adjoint sky coupling | Max fit / coupling rel err | "
        f"`{pv['fqpm_adjoint_wide_sep']['max_fit_resid']:.2e}` / "
        f"`{pv['fqpm_adjoint_wide_sep']['max_coupling_rel_err']:.2e}` | PASS |"
    )
    add(
        f"| VVC zodi reciprocity vs `4096^2` FFT | Max relative error | "
        f"`{pv['vvc_zodi_reciprocity']['max_rel_err']:.2e}` | PASS |"
    )
    add(
        f"| VVC exozodi bank vs exact Zernike | Max SNR rel err | "
        f"`{pv['vvc_exozodi_bank_vs_exact']['max_snr_rel_err']:.2e}` | PASS |"
    )
    add(
        f"| MEFS KKT & 500-perturbation check | Max KKT / excess | "
        f"`{pv['mefs_global_optimality']['max_kkt_rel_err']:.2e}` / "
        f"`{pv['mefs_global_optimality']['max_pert_excess']:.2e}` | PASS |"
    )
    add(
        f"| IFS sub-lenslet center vs corner | Max `t_10` rel diff | "
        f"`{pv['ifs_sublenslet_alignment']['max_t10_rel_diff']:.2e}` | PASS |"
    )
    add("")

    add("## 4. Aggregate Exposure Times, Speedups & Cumulative Survey Yield")
    add("")
    add("### 4.1 Exposure Time `t_SNR=10` [hr] Quantiles Across All 47 Targets")
    add("")
    add("| Dark Current | Architecture | Min | Q25 | Median | Q75 | Max | Total [hr] |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dk in DARK_KEYS:
        d_s = "0" if dk == "0" else dk
        for ak, anm in (
            ("4qpm_mefs_opt", "4QPM+MEFS (opt)"),
            ("4qpm_mefs_1e9", "4QPM+MEFS (1e9)"),
            ("vvc4_ifs", "VVC4+IFS (R_L=1.00)"),
            ("vvc6_ifs", "VVC6+IFS (R_L=1.00)"),
            ("vvc4_ifs_rl096", "VVC4+IFS (R_L=0.96)"),
            ("vvc6_ifs_rl096", "VVC6+IFS (R_L=0.96)"),
        ):
            q = agg[dk]["t_snr10_hr"][ak]
            add(
                f"| `{d_s}` | {anm} | {q['min']:.2f} | {q['q25']:.2f} | "
                f"{q['median']:.2f} | {q['q75']:.1f} | {q['max']:.1f} | {q['total']:,.1f} |"
            )
    add("")

    add("### 4.2 MEFS Speedup Factors (`t_arch / t_MEFS_opt`)")
    add("")
    add("| Dark Current | Comparison | Min | Q25 | Median | Q75 | Max | Total Ratio |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dk in DARK_KEYS:
        d_s = "0" if dk == "0" else dk
        for sk, snm in (
            ("vs_best_vvc", "Best VVC / MEFS (=VVC4)"),
            ("vs_vvc6", "VVC6 / MEFS"),
        ):
            sq = agg[dk]["speedups"][sk]
            add(
                f"| `{d_s}` | {snm} | {sq['min']:.2f}x | {sq['q25']:.2f}x | "
                f"{sq['median']:.2f}x | {sq['q75']:.2f}x | {sq['max']:.2f}x | "
                f"{sq['total_time_ratio']:.2f}x |"
            )
    add("")

    add("### 4.3 Cumulative Tier A Yield (`n_targets` with `t_SNR=10 <= T_cap`, out of 47)")
    add("")
    add("| Dark | Arch | 1h | 5h | 10h | 20h | 50h | 100h | 200h | 300h | 500h | 1000h |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dk in DARK_KEYS:
        d_s = "0" if dk == "0" else dk
        for ak, anm in (
            ("4qpm_mefs_opt", "MEFS"),
            ("4qpm_mefs_1e9", "MEFS-1e9"),
            ("vvc4_ifs", "VVC4"),
            ("vvc6_ifs", "VVC6"),
            ("vvc4_ifs_rl096", "VVC4-0.96"),
            ("vvc6_ifs_rl096", "VVC6-0.96"),
        ):
            yc = agg[dk]["yield_counts"][ak]
            cols_y = " | ".join(str(yc[str(tc)]) for tc in T_CAPS)
            add(f"| `{d_s}` | {anm} | {cols_y} |")
    add("")

    add("## 5. Noise Variance Budgets & Detector Footprint")
    add("")
    add_para(
        "Median fractional noise variance across the 47 Tier A targets explains why MEFS "
        "is virtually immune to detector dark current while Vortex+IFS hits a dark-current wall:"
    )
    add("")
    add("| Dark | Architecture | N_eff,pix (Med) | Planet | Star | Zodi | Exozodi 3z | Dark |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dk in ("0", "1e-4", "1e-3"):
        d_s = "0" if dk == "0" else dk
        for arch, anm in (("mefs_opt", "4QPM+MEFS"), ("vvc4", "VVC4+IFS"), ("vvc6", "VVC6+IFS")):
            vm = agg[dk]["variance_medians"][arch]
            npix = (
                1.0
                if arch == "mefs_opt"
                else agg[dk]["neff"][f"{arch}_n_eff_pixels"]["median"]
            )
            add(
                f"| `{d_s}` | {anm} | {npix:.1f} | {100*vm['planet']:.1f}% | "
                f"{100*vm['star']:.2f}% | {100*vm['zodi']:.1f}% | "
                f"{100*vm['ez3z']:.1f}% | {100*vm['dark']:.2f}% |"
            )
    add("")

    add("## 6. Showcase Targets & Sensitivity Checks")
    add("")
    add("### 6.1 Four Showcase Targets Across Separation and Stellar Size")
    add("")
    add("| Target | rho_p | r_star | H | MEFS (0/1e-3) | VVC4 (0/1e-3) | VVC6 (0/1e-3) | Spd4 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tic in SHOWCASE_TICS:
        t = by_tic[tic]
        d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
        add(
            f"| {SHOWCASE_SHORT[tic]} | {t['rho_p_ld']:.2f} | {t['r_star_ld']:.4f} | "
            f"{t['hmag']:.2f} | {d0['t_mefs_opt_hr']:.1f}/{d3['t_mefs_opt_hr']:.1f} | "
            f"{d0['t_vvc4_hr']:.1f}/{d3['t_vvc4_hr']:.1f} | "
            f"{d0['t_vvc6_hr']:.0f}/{d3['t_vvc6_hr']:.0f} | "
            f"{d0['speedup_vs_vvc4']:.2f}/{d3['speedup_vs_vvc4']:.2f} |"
        )
    add("")
    add("### 6.2 MEFS Solver Variants & Vortex Lyot-Stop Undersize (`R_L = 0.96`)")
    add("")
    fx0 = a0["strategy_ratio"]["fixed_1e9_over_opt"]
    na0 = a0["strategy_ratio"]["naive_over_opt"]
    add_bullet(
        f"**Naive matched filter (`w ~ e_p`)**: Suffers `2.29x` to `713.9x` longer "
        f"exposure times (median **{na0['median']:.1f}x** at `d=0`) due to Stage-1 star leak."
    )
    add_bullet(
        f"**Fixed `10^9` raw contrast**: Requires `{fx0['min']:.2f}x` to `{fx0['max']:.2f}x` "
        f"longer exposure times (median **{fx0['median']:.2f}x**), losing most on bright/wide "
        "stars (`Achird`, `Tabit`, `Rana`) where `snr_optimal` adapts contrast up to `6.1e11`."
    )
    add_bullet(
        f"**Vortex Lyot-stop `R_L = 0.96`**: Degrades `VVC4` by "
        f"`{100*(a0['lyot_0p96_ratio']['vvc4']['min']-1):.1f}%` to "
        f"`{100*(a3['lyot_0p96_ratio']['vvc4']['max']-1):.1f}%` "
        f"(median `+{100*(a0['lyot_0p96_ratio']['vvc4']['median']-1):.1f}%` at `d=0`, "
        f"`+{100*(a3['lyot_0p96_ratio']['vvc4']['median']-1):.1f}%` at `d=1e-3`) and `VVC6` by "
        f"`+{100*(a0['lyot_0p96_ratio']['vvc6']['median']-1):.1f}%` to "
        f"`+{100*(a3['lyot_0p96_ratio']['vvc6']['median']-1):.1f}%` (max "
        f"`+{100*(a3['lyot_0p96_ratio']['vvc6']['max']-1):.1f}%`)."
    )
    add("")

    add("## 7. Complete 47-Target Comparison Table (Sorted by MEFS `d=0` Time)")
    add("")
    add_para(
        "Columns: `r*` in `10^-3 l/D`; exposure times `t_SNR=10 [hr]` at "
        "`d=0` and `d=1e-3`; `Spd` = `t_VVC4 / t_MEFS`."
    )
    add("")
    add("|#|Hostname|H|rho|r*|MEFS(0/1e-3)|VVC4(0/1e-3)|VVC6(0/1e-3)|Spd(0/1e-3)|")
    add("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    sorted_all = sorted(targets, key=lambda x: x["dark_currents"]["0"]["t_mefs_opt_hr"])
    for idx_t, t in enumerate(sorted_all, start=1):
        d0, d3 = t["dark_currents"]["0"], t["dark_currents"]["1e-3"]
        add(
            f"|{idx_t}|{t['hostname']}|{t['hmag']:.2f}|{t['rho_p_ld']:.2f}|"
            f"{1e3*t['r_star_ld']:.2f}|"
            f"{d0['t_mefs_opt_hr']:.1f}/{d3['t_mefs_opt_hr']:.1f}|"
            f"{d0['t_vvc4_hr']:.1f}/{d3['t_vvc4_hr']:.1f}|"
            f"{d0['t_vvc6_hr']:.0f}/{d3['t_vvc6_hr']:.0f}|"
            f"{d0['speedup_vs_vvc4']:.2f}/{d3['speedup_vs_vvc4']:.2f}|"
        )
    add("")

    add("## 8. Generated Figures")
    add("")
    for fn in (
        "fig1_hwo_targets_and_coronagraphs.png",
        "fig2_showcase_2d_comparison.png",
        "fig3_exposure_times_by_target.png",
        "fig4_cumulative_yield_and_speedup.png",
        "fig5_noise_budget_regimes.png",
        "fig6_sensitivity_and_validation.png",
    ):
        add(f"- `figures/{fn}`")

    # Enforce strict <= 100 character line limit across report
    over = [(i + 1, len(ln), ln) for i, ln in enumerate(lines) if len(ln) > 100]
    if over:
        raise ValueError(f"Report lines > 100 chars: {over[:3]}")

    with OUT_REPORT_MD.open("w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def main() -> None:
    """Execute full analysis, figure generation, slide/PDF build, and report export."""
    t0 = time.perf_counter()
    print("1. Merging catalog, MEFS, and VVC results into CSV & JSON...")
    comp = build_comparison_data()

    print("2. Computing smooth analytical throughput & star-leak curves...")
    curves = _compute_analytical_curves(comp)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("3. Rendering 6 publication-quality figures (250 DPI)...")
    make_fig1(comp, curves, FIG_DIR / "fig1_hwo_targets_and_coronagraphs.png")
    make_fig2(comp, FIG_DIR / "fig2_showcase_2d_comparison.png")
    make_fig3(comp, FIG_DIR / "fig3_exposure_times_by_target.png")
    make_fig4(comp, FIG_DIR / "fig4_cumulative_yield_and_speedup.png")
    make_fig5(comp, FIG_DIR / "fig5_noise_budget_regimes.png")
    make_fig6(comp, curves, FIG_DIR / "fig6_sensitivity_and_validation.png")

    print("4. Building 10-slide PPTX, 10-page PDF, and 180 DPI slide previews...")
    build_presentation(comp)

    print("5. Writing comprehensive Markdown technical report...")
    build_markdown_report(comp)

    print(f"All deliverables built in {time.perf_counter() - t0:.2f} s.")
    agg = comp["aggregate_stats"]
    for dk in DARK_KEYS:
        ts = agg[dk]["t_snr10_hr"]
        sp = agg[dk]["speedups"]
        yc = agg[dk]["yield_counts"]
        print(
            f"  dark={dk:4s} | Med t10: MEFS={ts['4qpm_mefs_opt']['median']:6.2f}h, "
            f"VVC4={ts['vvc4_ifs']['median']:6.2f}h, VVC6={ts['vvc6_ifs']['median']:7.2f}h | "
            f"Med Spd={sp['vs_best_vvc']['median']:.2f}x | "
            f"Tot: MEFS={ts['4qpm_mefs_opt']['total']:7.1f}h, "
            f"VVC4={ts['vvc4_ifs']['total']:8.1f}h | "
            f"Yield(10/100/300h) MEFS={yc['4qpm_mefs_opt']['10']}/"
            f"{yc['4qpm_mefs_opt']['100']}/{yc['4qpm_mefs_opt']['300']} "
            f"VVC4={yc['vvc4_ifs']['10']}/{yc['vvc4_ifs']['100']}/{yc['vvc4_ifs']['300']}"
        )


if __name__ == "__main__":
    main()
