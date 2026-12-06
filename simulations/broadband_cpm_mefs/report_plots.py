#!/usr/bin/env python3
"""Data merging and 7 publication-quality figures for Broadband CPM + MEFS."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np

# HWO26 visual palette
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

DARK_KEYS: tuple[str, ...] = ("0", "1e-5", "1e-4", "1e-3")
DARK_TAG: dict[str, str] = {"0": "d0", "1e-5": "d1e5", "1e-4": "d1e4", "1e-3": "d1e3"}
DARK_VALS: dict[str, float] = {"0": 0.0, "1e-5": 1.0e-5, "1e-4": 1.0e-4, "1e-3": 1.0e-3}
T_CAPS: tuple[int, ...] = (1, 5, 10, 20, 50, 100, 200, 300, 500, 1000, 3000, 10000)

SHOWCASE_4: tuple[int, ...] = (166646191, 101641846, 38511251, 471011145)
SHOWCASE_5: tuple[int, ...] = (166646191, 101641846, 38511251, 471011144, 471011145)
SHOWCASE_SHORT: dict[int, str] = {
    166646191: "Lalande 21185",
    101641846: "61 UMa",
    38511251: "Rana",
    471011144: "Toliman",
    471011145: "Rigil Kentaurus",
}

BASE_VVC = Path("/home/guyon/src/MEFS/simulations/hwo_mefs_vs_vvc")
REF_R500_COMP = BASE_VVC / "output_r500_ab" / "hwo_tier_ab_r500_comparison.json"
REF_R100_COMP = BASE_VVC / "output" / "hwo_tier_a_comparison.json"


def fmt_hr_compact(val: float) -> str:
    """Format exposure hours compactly for tables and callouts."""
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


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    """Return min, q25, median, q75, max, total for a finite array."""
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in _quantiles")
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "min": float(np.min(arr)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "max": float(np.max(arr)),
        "total": float(np.sum(arr)),
    }


def _ratio_quantiles(num: np.ndarray, den: np.ndarray) -> dict[str, float]:
    """Return quantiles and total ratio for positive arrays."""
    rat = num / den
    if not np.all(np.isfinite(rat)):
        raise ValueError("Non-finite ratios in _ratio_quantiles")
    q25, med, q75 = np.quantile(rat, [0.25, 0.50, 0.75])
    return {
        "min": float(np.min(rat)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "max": float(np.max(rat)),
        "total_ratio": float(np.sum(num) / np.sum(den)),
    }


def _aggregate_tier(entries: list[dict[str, Any]], include_r100: bool) -> dict[str, Any]:
    """Aggregate Broadband CPM+MEFS and baseline metrics for a tier slice."""
    fields = (
        ("cpm_band_med", "t_cpm_band_med_hr"),
        ("cpm_band_max", "t_cpm_band_max_hr"),
        ("cpm_1p65_sb", "t_cpm_1p65_sb_hr"),
        ("cpm_exact_1p65", "t_cpm_exact_1p65_hr"),
        ("cpm_stack", "t_cpm_stack_hr"),
        ("cpm_1e9_med", "t_cpm_1e9_med_hr"),
        ("cpm_naive_med", "t_cpm_naive_med_hr"),
        ("4qpm_mefs_1p65", "t_4qpm_mefs_1p65_hr"),
        ("vvc4_ifs_1p65", "t_vvc4_1p65_hr"),
        ("vvc6_ifs_1p65", "t_vvc6_1p65_hr"),
        ("best_vvc_ifs_1p65", "t_best_vvc_1p65_hr"),
    )
    out: dict[str, Any] = {"n_targets": len(entries), "r500": {}, "r100": {}}
    for dk in DARK_KEYS:
        t_arr = {
            k: np.array([e["r500"][dk][fld] for e in entries], dtype=np.float64)
            for k, fld in fields
        }
        t_stats = {k: _quantiles(v) for k, v in t_arr.items()}
        yields = {k: {str(tc): int(np.sum(v <= tc)) for tc in T_CAPS} for k, v in t_arr.items()}
        speedups = {
            "cpm_1p65_vs_best_vvc": _ratio_quantiles(
                t_arr["best_vvc_ifs_1p65"], t_arr["cpm_exact_1p65"]
            ),
            "cpm_med_vs_best_vvc": _ratio_quantiles(
                t_arr["best_vvc_ifs_1p65"], t_arr["cpm_band_med"]
            ),
            "cpm_1p65_vs_vvc6": _ratio_quantiles(
                t_arr["vvc6_ifs_1p65"], t_arr["cpm_exact_1p65"]
            ),
            "cpm_med_vs_vvc6": _ratio_quantiles(
                t_arr["vvc6_ifs_1p65"], t_arr["cpm_band_med"]
            ),
            "cpm_stack_vs_best_vvc_bin": _ratio_quantiles(
                t_arr["best_vvc_ifs_1p65"], t_arr["cpm_stack"]
            ),
            "cpm_1p65_over_4qpm_1p65": _ratio_quantiles(
                t_arr["cpm_exact_1p65"], t_arr["4qpm_mefs_1p65"]
            ),
            "cpm_med_over_4qpm_1p65": _ratio_quantiles(
                t_arr["cpm_band_med"], t_arr["4qpm_mefs_1p65"]
            ),
            "4qpm_vs_best_vvc": _ratio_quantiles(
                t_arr["best_vvc_ifs_1p65"], t_arr["4qpm_mefs_1p65"]
            ),
        }
        thru = {
            fld: _quantiles(np.array([e["r500"][dk][fld] for e in entries], dtype=np.float64))
            for fld in ("cpm_med_eta_p", "cpm_exact_1p65_eta_p", "cpm_med_contrast", "4qpm_eta_p")
        }
        if dk in ("0", "1e-3"):
            for kpl in ("k19", "k37"):
                arr_k = np.array(
                    [e["r500"][dk][f"t_cpm_{kpl}_med_hr"] for e in entries], dtype=np.float64
                )
                speedups[f"{kpl}_over_full_med"] = _ratio_quantiles(arr_k, t_arr["cpm_band_med"])
        out["r500"][dk] = {
            "t_snr10_hr": t_stats,
            "yield_counts": yields,
            "speedups": speedups,
            "throughput": thru,
        }

        if include_r100:
            r100_map = {
                "cpm_band_med": "t_cpm_band_med_hr",
                "cpm_exact_1p65": "t_cpm_exact_1p65_hr",
                "cpm_stack": "t_cpm_stack_hr",
                "4qpm_mefs_1p65": "t_4qpm_mefs_1p65_hr",
                "vvc4_ifs_1p65": "t_vvc4_1p65_hr",
                "vvc6_ifs_1p65": "t_vvc6_1p65_hr",
                "best_vvc_ifs_1p65": "t_best_vvc_1p65_hr",
            }
            a100 = {
                k: np.array([e["r100"][dk][fld] for e in entries], dtype=np.float64)
                for k, fld in r100_map.items()
                if all(e["r100"][dk].get(fld) is not None for e in entries)
            }
            st100 = {k: _quantiles(v) for k, v in a100.items()}
            sp100: dict[str, Any] = {}
            if "best_vvc_ifs_1p65" in a100:
                sp100["cpm_1p65_vs_best_vvc"] = _ratio_quantiles(
                    a100["best_vvc_ifs_1p65"], a100["cpm_exact_1p65"]
                )
                sp100["cpm_med_vs_best_vvc"] = _ratio_quantiles(
                    a100["best_vvc_ifs_1p65"], a100["cpm_band_med"]
                )
                sp100["cpm_1p65_over_4qpm_1p65"] = _ratio_quantiles(
                    a100["cpm_exact_1p65"], a100["4qpm_mefs_1p65"]
                )
                sp100["cpm_med_over_4qpm_1p65"] = _ratio_quantiles(
                    a100["cpm_band_med"], a100["4qpm_mefs_1p65"]
                )
            out["r100"][dk] = {"t_snr10_hr": st100, "speedups": sp100}
    return out


def build_comparison_data(out_dir: Path) -> dict[str, Any]:
    """Merge broadband CPM survey with Stage 1-4 and baseline R=500/R=100 data."""
    with (out_dir / "stage1_coronagraph.json").open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with (out_dir / "stage2_dm_conjugation.json").open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)
    with (out_dir / "stage3_dm_summary.json").open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    with (out_dir / "stage4_photonic_grid.json").open("r", encoding="utf-8") as fp:
        s4 = json.load(fp)
    with (out_dir / "results_broadband_cpm_mefs.json").open("r", encoding="utf-8") as fp:
        srv = json.load(fp)
    with (out_dir / "physics_verification.json").open("r", encoding="utf-8") as fp:
        pv = json.load(fp)
    with REF_R500_COMP.open("r", encoding="utf-8") as fp:
        ref500 = json.load(fp)
    with REF_R100_COMP.open("r", encoding="utf-8") as fp:
        ref100 = json.load(fp)

    cpm_by_tic = {int(k): v for k, v in srv["targets"].items()}
    r500_by_tic = {int(t["tic_id_num"]): t for t in ref500["targets"]}
    r100_by_tic = {int(t["tic_id_num"]): t for t in ref100["targets"]}

    merged: list[dict[str, Any]] = []
    for ref_t in ref500["targets"]:
        tic = int(ref_t["tic_id_num"])
        ct = cpm_by_tic[tic]
        r1_t = r100_by_tic.get(tic)
        dc_r500: dict[str, Any] = {}
        dc_r100: dict[str, Any] = {}

        for dk in DARK_KEYS:
            co = ct["r500"][dk]["snr_optimal"]
            cf = ct["r500"][dk]["fixed_1e9"]
            cn = ct["r500"][dk]["naive"]
            c165 = ct["r500"][dk]["exact_1p65_snr_optimal"]
            bd = ref_t["dark_currents"][dk]

            row500: dict[str, Any] = {
                "t_cpm_band_min_hr": float(co["t_band_min_hr"]),
                "t_cpm_band_med_hr": float(co["t_band_med_hr"]),
                "t_cpm_band_max_hr": float(co["t_band_max_hr"]),
                "t_cpm_1p65_sb_hr": float(co["t_1p65_subband_hr"]),
                "t_cpm_exact_1p65_hr": float(c165["t_snr10_hr"]),
                "t_cpm_stack_hr": float(co["t_broadband_stack_hr"]),
                "t_cpm_1e9_med_hr": float(cf["t_band_med_hr"]),
                "t_cpm_naive_med_hr": float(cn["t_band_med_hr"]),
                "cpm_med_eta_p": float(co["med_eta_p"]),
                "cpm_exact_1p65_eta_p": float(c165["eta_p"]),
                "cpm_med_contrast": float(co["med_raw_contrast"]),
                "t_4qpm_mefs_1p65_hr": float(bd["t_mefs_opt_hr"]),
                "t_vvc4_1p65_hr": float(bd["t_vvc4_hr"]),
                "t_vvc6_1p65_hr": float(bd["t_vvc6_hr"]),
                "t_best_vvc_1p65_hr": float(bd["t_best_vvc_hr"]),
                "4qpm_eta_p": float(bd["mefs_opt_eta_p"]),
                "cpm_1p65_vs_best_vvc": float(bd["t_best_vvc_hr"]) / float(c165["t_snr10_hr"]),
                "cpm_med_vs_best_vvc": float(bd["t_best_vvc_hr"]) / float(co["t_band_med_hr"]),
                "cpm_1p65_over_4qpm": float(c165["t_snr10_hr"]) / float(bd["t_mefs_opt_hr"]),
                "cpm_med_over_4qpm": float(co["t_band_med_hr"]) / float(bd["t_mefs_opt_hr"]),
                "subbands": co["subbands"],
            }
            if dk in ("0", "1e-3"):
                row500["t_cpm_k19_med_hr"] = float(
                    ct["r500"][dk]["k19_snr_optimal"]["t_band_med_hr"]
                )
                row500["t_cpm_k37_med_hr"] = float(
                    ct["r500"][dk]["k37_snr_optimal"]["t_band_med_hr"]
                )
            dc_r500[dk] = row500

            co100 = ct["r100"][dk]["snr_optimal"]
            c165_100 = ct["r100"][dk]["exact_1p65_snr_optimal"]
            row100: dict[str, Any] = {
                "t_cpm_band_med_hr": float(co100["t_band_med_hr"]),
                "t_cpm_band_max_hr": float(co100["t_band_max_hr"]),
                "t_cpm_exact_1p65_hr": float(c165_100["t_snr10_hr"]),
                "t_cpm_stack_hr": float(co100["t_broadband_stack_hr"]),
                "t_4qpm_mefs_1p65_hr": None,
                "t_vvc4_1p65_hr": None,
                "t_vvc6_1p65_hr": None,
                "t_best_vvc_1p65_hr": None,
            }
            if r1_t is not None:
                bd1 = r1_t["dark_currents"][dk]
                row100["t_4qpm_mefs_1p65_hr"] = float(bd1["t_mefs_opt_hr"])
                row100["t_vvc4_1p65_hr"] = float(bd1["t_vvc4_hr"])
                row100["t_vvc6_1p65_hr"] = float(bd1["t_vvc6_hr"])
                row100["t_best_vvc_1p65_hr"] = float(bd1["t_best_vvc_hr"])
            dc_r100[dk] = row100

        merged.append(
            {
                "tic_id": ct["tic_id"],
                "tic_id_num": tic,
                "hostname": ct["hostname"],
                "hd_name": ct["hd_name"],
                "target_group": ct["target_group"],
                "st_spectype": ct["st_spectype"],
                "sy_dist": ct["sy_dist"],
                "hmag": ct["hmag"],
                "st_teff": ct["st_teff"],
                "rho_p_ld": ct["rho_p_ld"],
                "r_star_ld": ct["r_star_ld"],
                "dm_mode": ct["dm_mode"],
                "dm_grid_rho_ld": ct["dm_grid_rho_ld"],
                "r500": dc_r500,
                "r100": dc_r100,
            }
        )

    tiers_a = [e for e in merged if e["target_group"] == "A"]
    tiers_b = [e for e in merged if e["target_group"] == "B"]
    agg = {
        "AB": _aggregate_tier(merged, include_r100=False),
        "A": _aggregate_tier(tiers_a, include_r100=True),
        "B": _aggregate_tier(tiers_b, include_r100=False),
    }

    # Write slim comparison JSON (without 20-subband arrays) & CSV
    slim_targets = []
    for e in merged:
        ec = {k: v for k, v in e.items() if k != "r500"}
        ec["r500"] = {
            dk: {sk: sv for sk, sv in dblk.items() if sk != "subbands"}
            for dk, dblk in e["r500"].items()
        }
        slim_targets.append(ec)

    out_json = out_dir / "hwo_tier_ab_broadband_cpm_comparison.json"
    comp_slim = {"metadata": srv["metadata"], "aggregate_stats": agg, "targets": slim_targets}
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(comp_slim, fp, indent=2)
        fp.write("\n")

    out_csv = out_dir / "hwo_tier_ab_broadband_cpm_comparison.csv"
    cols = [
        "tic_id_num", "hostname", "hd_name", "target_group", "hmag", "sy_dist",
        "st_teff", "rho_p_ld", "r_star_ld", "dm_mode", "dm_grid_rho_ld",
    ]
    per_dk = (
        "t_cpm_band_med_hr", "t_cpm_band_max_hr", "t_cpm_exact_1p65_hr",
        "t_cpm_stack_hr", "cpm_med_eta_p", "cpm_exact_1p65_eta_p",
        "t_4qpm_mefs_1p65_hr", "t_vvc4_1p65_hr", "t_vvc6_1p65_hr",
        "t_best_vvc_1p65_hr", "cpm_1p65_vs_best_vvc", "cpm_med_vs_best_vvc",
        "cpm_1p65_over_4qpm", "cpm_med_over_4qpm",
    )
    for dk in DARK_KEYS:
        cols.extend([f"{f}_{DARK_TAG[dk]}" for f in per_dk])
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=cols)
        wr.writeheader()
        for e in merged:
            row = {k: e[k] for k in cols[:11]}
            for dk in DARK_KEYS:
                for f in per_dk:
                    row[f"{f}_{DARK_TAG[dk]}"] = e["r500"][dk][f]
            wr.writerow(row)

    return {
        "stage1": s1,
        "stage2": s2,
        "stage3": s3,
        "stage4": s4,
        "survey": srv,
        "verification": pv,
        "aggregate_stats": agg,
        "targets": merged,
    }


def make_fig1(data: dict[str, Any], out_path: Path) -> None:
    """Fig 1: Stage-1 9-ring SiO2 profile, contrast vs LP bound, and core throughput."""
    s1 = data["stage1"]
    sel = s1["selected_design"]
    radii = np.array(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.array(sel["heights_um"], dtype=np.float64)
    n_sio = sel["sio2_n_at_1p0_1p4_1p65_1p8"]
    xval = s1["xval_2d_20_subbands"]
    lams = np.array(xval["lams_c_um"], dtype=np.float64)
    s_grid = np.array(xval["s_local_grid"], dtype=np.float64)
    c2d = np.array(xval["c_prof_2d"], dtype=np.float64)
    rhos_sc = np.array(xval["rho_scan_ref_ld"], dtype=np.float64)
    t_tot = np.array(xval["thru_tot_2d"], dtype=np.float64)
    iwa_ref = np.array(xval["iwa50_ref_ld"], dtype=np.float64)
    lp_rows = s1["lp_passive_bound"]["by_wavelength"]
    lp_lams = np.array([r["lam_um"] for r in lp_rows], dtype=np.float64)
    lp_pk = np.array([r["peak_contrast_lyot_norm"] for r in lp_rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=250)

    # Panel (a): 9-ring SiO2 etch depth & wrapped optical phase shift
    ax = axes[0]
    r_edges = np.concatenate([[0.0], radii, [2.05]])
    h_steps = np.concatenate([heights, [0.0, 0.0]])
    ax.step(r_edges, h_steps, where="post", color=HEX_NAVY, lw=2.3, label="SiO2 etch h(r) [um]")
    ax.fill_between(r_edges, h_steps, 0.0, step="post", color=HEX_BLUE, alpha=0.14)
    ax.axhline(0.0, color=HEX_SLATE_MUTED, lw=0.8, ls=":")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(-2.9, 4.3)
    ax.set_xlabel("Mask Radius r [lambda_1.65 / D]", fontsize=9.3)
    ax.set_ylabel("SiO2 Etch Height h(r) [um]", fontsize=9.3, color=HEX_NAVY)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)

    ax_p = ax.twinx()
    cols_l = [HEX_BLUE, HEX_TEAL, HEX_AMBER, HEX_CRIMSON]
    for lv, nv, cl in zip((1.0, 1.4, 1.65, 1.8), n_sio, cols_l):
        phi = 2.0 * math.pi * (nv - 1.0) * h_steps / lv
        phi_w = (phi + math.pi) % (2.0 * math.pi) - math.pi
        ax_p.step(r_edges, phi_w, where="post", color=cl, lw=1.2, ls="--", label=f"phi({lv}um)")
    ax_p.set_ylim(-3.5, 4.6)
    ax_p.set_ylabel("Wrapped Phase [rad]", fontsize=8.8, color=HEX_CRIMSON)
    ax_p.tick_params(labelsize=8.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_p.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, ncol=2, framealpha=0.92)
    ax.set_title("(a) 9-Ring SiO2 FPM Profile (PV=5.13 um)", fontsize=10.1, fontweight="bold",
                 color=HEX_NAVY)

    # Panel (b): Broadband radial raw PSF contrast vs LP bound
    ax = axes[1]
    sub_mask = (s_grid >= 1.0) & (s_grid <= 4.0)
    for b_idx, cl in ((0, HEX_BLUE), (6, HEX_TEAL), (12, HEX_AMBER), (17, HEX_CRIMSON),
                      (19, HEX_PURPLE)):
        ax.semilogy(s_grid[sub_mask], c2d[b_idx, sub_mask], color=cl, lw=1.5,
                    label=f"{lams[b_idx]:.2f} um")
    worst_env = np.max(c2d[:, sub_mask], axis=0)
    ax.semilogy(s_grid[sub_mask], worst_env, "k--", lw=2.0, label="20-band worst env.")
    ax.axhline(max(lp_pk), color=HEX_SLATE_DARK, ls=":", lw=1.6,
               label=f"LP passive bound ({max(lp_pk):.2e})")
    ax.set_xlim(1.0, 4.0)
    ax.set_ylim(3.0e-7, 2.0e-3)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Angular Separation s [lambda_local / D]", fontsize=9.3)
    ax.set_ylabel("2D Raw PSF Contrast (Lyot norm.)", fontsize=9.3)
    ax.set_title("(b) Stage-1 Broadband PSF Contrast [1, 4]", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=6.9, ncol=2, framealpha=0.93)

    # Panel (c): Stage-1 off-axis throughput & IWA_50%(lam)
    ax = axes[2]
    for b_idx, cl in ((0, HEX_BLUE), (6, HEX_TEAL), (12, HEX_AMBER), (17, HEX_CRIMSON),
                      (19, HEX_PURPLE)):
        ax.plot(rhos_sc, t_tot[b_idx], color=cl, lw=1.6, label=f"{lams[b_idx]:.2f} um")
    ax.axhline(0.50, color=HEX_SLATE_MUTED, ls="--", lw=1.0)
    ax.axvline(float(np.median(iwa_ref)), color=HEX_TEAL, ls=":", lw=1.3)
    ax.text(
        float(np.median(iwa_ref)) + 0.08, 0.08,
        f"Med IWA_50% = {np.median(iwa_ref):.2f} l_1.65/D\n"
        f"({np.min(iwa_ref):.2f}–{np.max(iwa_ref):.2f} across 1.0–1.8 um)",
        fontsize=7.3, fontweight="bold", color=HEX_TEAL,
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": HEX_BORDER_TEAL, "alpha": 0.92},
    )
    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Planet Separation [lambda_1.65 / D]", fontsize=9.3)
    ax.set_ylabel("Stage-1 Total Planet Throughput (R_L=0.98)", fontsize=9.1)
    ax.set_title("(c) Stage-1 Throughput & Broadband IWA_50%", fontsize=10.1,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.0, framealpha=0.93)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict[str, Any], out_dir: Path, out_path: Path) -> None:
    """Fig 2: Stage-2 (z1, dz) conjugation heatmap, DM shapes at 2 l/D, and contrast vs lam."""
    s2 = data["stage2"]
    s1 = data["stage1"]
    lams = np.array(s1["xval_2d_20_subbands"]["lams_c_um"], dtype=np.float64)
    npz = np.load(out_dir / "stage3_dm_shapes.npz")
    idx_20 = int(np.argmin(np.abs(npz["rhos_ref_ld"] - 2.0)))
    a1_20 = npz["a1_all_um"][idx_20]
    a2_20 = npz["a2_all_um"][idx_20]

    fig = plt.figure(figsize=(14.2, 8.8), dpi=250)
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.30)

    # Panel (a): (z1, dz) conjugation scatter heatmap
    ax = fig.add_subplot(gs[0, 0])
    coarse = s2["coarse_scan_224"]
    fine = s2["fine_scan_256"]
    for rows, sz, edge_lw in ((coarse, 85, 0.5), (fine, 155, 1.2)):
        z1v = np.array([r["z1_m"] for r in rows])
        dzv = np.array([r["dz_m"] for r in rows])
        mc = np.log10(np.array([r["mean_contrast"] for r in rows]))
        sc = ax.scatter(z1v, dzv, c=mc, cmap="viridis_r", vmin=-5.6, vmax=-3.9,
                        s=sz, edgecolors="#0F172A", linewidths=edge_lw, zorder=3)
    opt = s2["optimal_conjugation"]
    ax.scatter([opt["z1_m"]], [opt["dz_m"]], s=260, facecolors="none", edgecolors=HEX_CRIMSON,
               linewidths=2.4, zorder=5)
    ax.annotate(
        f"Optimal z1*={opt['z1_m']:+.0f}m, z2*={opt['z2_m']:+.0f}m\n"
        f"(dz*=12m, F_1.65=51.7)\nC={opt['metrics']['mean_contrast']:.2e}",
        xy=(opt["z1_m"], opt["dz_m"]), xytext=(-1.6, 10.6),
        fontsize=7.7, fontweight="bold", color=HEX_CRIMSON, ha="left",
        bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": HEX_CRIMSON, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": HEX_CRIMSON, "lw": 1.2}, zorder=6,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("log10 Mean DH Contrast (2.0 l_1.65/D)", fontsize=8.5)
    ax.axvline(0.0, color=HEX_SLATE_MID, ls="--", lw=1.0)
    ax.set_xlim(-6.6, 3.2)
    ax.set_ylim(-0.3, 13.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("DM1 Conjugation z1 [m] (32 mm beam)", fontsize=9.2)
    ax.set_ylabel("Inter-DM Separation dz = z2 - z1 [m]", fontsize=9.2)
    ax.set_title("(a) Dual-DM Conjugation Space Search (|z| <= 6 m)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)

    # Panel (b): Optimal DM1 and DM2 shapes at 2.0 l/D (top/bottom inset within subplot)
    gs_dm = gs[0, 1].subgridspec(1, 2, wspace=0.16)
    vlim = max(float(np.max(np.abs(a1_20))), float(np.max(np.abs(a2_20)))) * 1.0e3
    for j_dm, (arr_um, ttl) in enumerate(((a1_20, "DM1 (z1* = -6.0 m)"),
                                          (a2_20, "DM2 (z2* = +6.0 m)"))):
        ax_d = fig.add_subplot(gs_dm[0, j_dm])
        im_d = ax_d.imshow(arr_um.T * 1.0e3, origin="lower", extent=[-16, 16, -16, 16],
                           cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        ax_d.add_patch(Circle((0.0, 0.0), 16.0, fill=False, ec="#0F172A", lw=1.1, ls="--"))
        ax_d.set_xlabel("Pupil X [mm]", fontsize=8.4)
        if j_dm == 0:
            ax_d.set_ylabel("Pupil Y [mm]", fontsize=8.4)
        else:
            ax_d.set_yticks([])
        rms_nm = float(np.std(arr_um) * 1.0e3)
        ax_d.set_title(f"{ttl}\nRMS={rms_nm:.1f} nm (2.0 l/D)", fontsize=9.2,
                       fontweight="bold", color=HEX_NAVY)
    cax_d = fig.colorbar(im_d, ax=[fig.axes[-2], fig.axes[-1]], fraction=0.045, pad=0.03)
    cax_d.set_label("DM Surface Height [nm]", fontsize=8.5)

    # Panel (c): Contrast vs wavelength across Stage-2 configurations
    ax = fig.add_subplot(gs[1, 0])
    c_flat = np.array(s2["flat_dm_baseline"]["mean_c_per_lam"])
    c_sgl = np.array(s2["single_dm_baseline_256"]["mean_c_per_lam"])
    c_z0 = np.array(s2["best_z1_zero_256"]["mean_c_per_lam"])
    c_opt = np.array(opt["metrics"]["mean_c_per_lam"])
    ax.semilogy(lams, c_flat, "--", color=HEX_SLATE_MID, lw=2.0, label="Stage-1 Flat DMs")
    ax.semilogy(lams, c_sgl, "-.", color=HEX_AMBER, lw=1.8, label="Single Pupil DM (z=0)")
    ax.semilogy(lams, c_z0, ":", color=HEX_BLUE, lw=2.0, label="One-Sided Dual (0, +6m)")
    ax.semilogy(lams, c_opt, "o-", color=HEX_TEAL, lw=2.2, ms=4.2,
                label="Symmetric Dual (-6m, +6m)")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(2.0e-7, 1.0e-3)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength lambda [um]", fontsize=9.2)
    ax.set_ylabel("Mean DH Contrast (3 l_sub/D @ 2 l_1.65/D)", fontsize=9.0)
    ax.set_title("(c) Contrast vs. Wavelength by DM Conjugation", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.93)

    # Panel (d): Planet in-aperture throughput vs wavelength
    ax = fig.add_subplot(gs[1, 1])
    e_flat = np.array(s2["flat_dm_baseline"]["eta_p_ap_per_lam"])
    e_sgl = np.array(s2["single_dm_baseline_256"]["eta_p_ap_per_lam"])
    e_z0 = np.array(s2["best_z1_zero_256"]["eta_p_ap_per_lam"])
    e_opt = np.array(opt["metrics"]["eta_p_ap_per_lam"])
    ax.plot(lams, 100.0 * e_flat, "--", color=HEX_SLATE_MID, lw=2.0, label="Stage-1 Flat DMs")
    ax.plot(lams, 100.0 * e_sgl, "-.", color=HEX_AMBER, lw=1.8, label="Single DM (z=0)")
    ax.plot(lams, 100.0 * e_z0, ":", color=HEX_BLUE, lw=2.0, label="One-Sided (0, +6m)")
    ax.plot(lams, 100.0 * e_opt, "o-", color=HEX_TEAL, lw=2.2, ms=4.2,
            label="Symmetric (-6m, +6m)")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(35.0, 82.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Wavelength lambda [um]", fontsize=9.2)
    ax.set_ylabel("Planet Throughput in 3 l_sub/D [%]", fontsize=9.0)
    ax.set_title("(d) Stage-2 Planet Throughput Preservation (2.0 l/D)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.93)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict[str, Any], out_path: Path) -> None:
    """Fig 3: 16-separation Dual-DM dark-hole library (1.0 - 4.0 l_1.65/D)."""
    s3 = data["stage3"]
    seps = s3["separations"]
    rhos = np.array([r["rho_ref_ld"] for r in seps])
    c_flat = np.array([r["flat_mean_contrast_100"] for r in seps])
    c_dm = np.array([r["dm_mean_contrast_100"] for r in seps])
    c_pk = np.array([r["dm_worst_peak_100"] for r in seps])
    gains = np.array([r["contrast_gain"] for r in seps])
    e_flat = np.array([r["flat_mean_eta_p_ap_100"] for r in seps]) * 100.0
    e_dm = np.array([r["dm_mean_eta_p_ap_100"] for r in seps]) * 100.0
    rel_t = np.array([r["rel_thru_vs_flat"] for r in seps]) * 100.0
    rms1 = np.array([r["dm1_rms_nm"] for r in seps])
    rms2 = np.array([r["dm2_rms_nm"] for r in seps])
    pv1 = np.array([r["dm1_pv_nm"] for r in seps])
    pv2 = np.array([r["dm2_pv_nm"] for r in seps])

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=250)

    # Panel (a): Broadband mean DH contrast (100 GL wavelengths)
    ax = axes[0]
    ax.semilogy(rhos, c_flat, "s--", color=HEX_SLATE_MID, lw=1.9, ms=4.5, label="Flat DMs (mean)")
    ax.semilogy(rhos, c_dm, "o-", color=HEX_BLUE, lw=2.3, ms=5.0, label="Dual-DM (mean)")
    ax.semilogy(rhos, c_pk, "^:", color=HEX_AMBER, lw=1.4, ms=4.0, label="Dual-DM worst peak")
    for idx_k in (0, 2, 5, 10, 15):
        ax.text(rhos[idx_k], c_dm[idx_k] * 0.56, f"{gains[idx_k]:.1f}x", ha="center", va="top",
                fontsize=7.1, fontweight="bold", color=HEX_BLUE,
                bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.85})
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(2.0e-8, 2.0e-2)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.3)
    ax.set_ylabel("100-lam DH Contrast (3 l_sub/D)", fontsize=9.2)
    ax.set_title("(a) Broadband Dual-DM DH Contrast", fontsize=10.2, fontweight="bold",
                 color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.94)

    # Panel (b): Planet throughput preservation/boost
    ax = axes[1]
    ax.plot(rhos, e_flat, "s--", color=HEX_SLATE_MID, lw=1.9, ms=4.5, label="Flat DMs eta_p,ap")
    ax.plot(rhos, e_dm, "o-", color=HEX_TEAL, lw=2.3, ms=5.0, label="Dual-DM eta_p,ap")
    ax.set_ylim(25.0, 92.0)
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.3)
    ax.set_ylabel("Mean Planet Throughput [%]", fontsize=9.2)
    ax_r = ax.twinx()
    ax_r.plot(rhos, rel_t, "D:", color=HEX_CRIMSON, lw=1.6, ms=3.8, label="Rel DM / Flat [%]")
    ax_r.axhline(100.0, color=HEX_CRIMSON, ls=":", lw=0.9, alpha=0.6)
    ax_r.set_ylim(80.0, 130.0)
    ax_r.set_ylabel("Relative DM / Flat [%]", fontsize=8.8, color=HEX_CRIMSON)
    ax_r.tick_params(labelsize=8.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.3, framealpha=0.94)
    ax.set_title("(b) Broadband Planet Throughput", fontsize=10.2, fontweight="bold",
                 color=HEX_NAVY)

    # Panel (c): DM RMS & PV stroke
    ax = axes[2]
    ax.plot(rhos, rms1, "o-", color=HEX_BLUE, lw=2.0, ms=4.5, label="DM1 RMS [nm]")
    ax.plot(rhos, rms2, "s--", color=HEX_TEAL, lw=1.9, ms=4.2, label="DM2 RMS [nm]")
    ax.plot(rhos, pv1, "^:", color=HEX_CRIMSON, lw=1.5, ms=4.0, label="DM1 PV [nm]")
    ax.plot(rhos, pv2, "v:", color=HEX_AMBER, lw=1.5, ms=4.0, label="DM2 PV [nm]")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.0, max(float(np.max(pv1)), float(np.max(pv2))) * 1.15)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.3)
    ax.set_ylabel("Actuator Surface Stroke [nm]", fontsize=9.2)
    ax.set_title("(c) Dual 32x32 DM Stroke Budget", fontsize=10.2, fontweight="bold",
                 color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.94)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig4(data: dict[str, Any], out_path: Path) -> None:
    """Fig 4: Stage-4 20 sub-bands x 16 separations chip modes & lantern scaling."""
    s4 = data["stage4"]
    grid = s4["grid"]
    rhos = np.array([g["rho_ref_ld"] for g in grid])
    lams = np.array([sb["lam_c_um"] for sb in grid[0]["subbands"]])
    eta_o0 = np.array([[sb["opt0_eta_p"] for sb in g["subbands"]] for g in grid]) * 100.0
    eta_f9 = np.array([[sb["fix9_eta_p"] for sb in g["subbands"]] for g in grid]) * 100.0
    pm_rat = np.array([[sb["poly_over_mono_t10_ratio"] for sb in g["subbands"]] for g in grid])
    fd_rat = np.array([[sb["flat_over_dm_t10_ratio"] for sb in g["subbands"]] for g in grid])
    k19_rat = np.array([[sb["k19_over_full_t10_ratio"] for sb in g["subbands"]] for g in grid])
    k37_rat = np.array([[sb["k37_over_full_t10_ratio"] for sb in g["subbands"]] for g in grid])

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.8), dpi=250)

    # Panel (a): 20 sub-bands x 16 seps opt0 eta_p heatmap
    ax = axes[0, 0]
    im = ax.imshow(
        eta_o0.T, origin="lower", aspect="auto",
        extent=[rhos[0] - 0.1, rhos[-1] + 0.1, lams[0] - 0.02, lams[-1] + 0.02],
        cmap="viridis", vmin=5.0, vmax=80.0,
    )
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("SNR-opt Planet Throughput eta_p [%]", fontsize=8.5)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("Sub-Band Center Wavelength [um]", fontsize=9.2)
    ax.set_title("(a) 20-Sub-Band x 16-Sep Photonic Throughput", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)

    # Panel (b): opt0 vs fixed_1e9 eta_p(lam) at 5 separations
    ax = axes[0, 1]
    pick = ((0, HEX_CRIMSON, "1.0"), (2, HEX_AMBER, "1.4"), (5, HEX_TEAL, "2.0"),
            (10, HEX_BLUE, "3.0"), (15, HEX_NAVY, "4.0"))
    for idx_r, cl, lbl in pick:
        ax.plot(lams, eta_o0[idx_r], "o-", color=cl, lw=1.9, ms=3.5, label=f"SNR-opt {lbl} l/D")
        ax.plot(lams, eta_f9[idx_r], "--", color=cl, lw=1.2, alpha=0.80)
    ax.plot([], [], "k--", lw=1.2, label="Fixed C=1e9 (dashed)")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(0.0, 96.0)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [um]", fontsize=9.2)
    ax.set_ylabel("Chip Planet Throughput [%]", fontsize=9.2)
    ax.set_title("(b) SNR-Opt vs. Fixed-1e9 Contrast (r*=0.01 l/D)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", fontsize=6.9, ncol=3, framealpha=0.94)

    # Panel (c): Poly/Mono decoherence & Flat/DM dual-DM t_10 boost
    ax = axes[1, 0]
    med_pm = np.median(pm_rat, axis=1)
    med_fd = np.median(fd_rat, axis=1)
    q25_fd, q75_fd = np.quantile(fd_rat, [0.25, 0.75], axis=1)
    ax.plot(rhos, med_pm, "o--", color=HEX_CRIMSON, lw=2.0, ms=4.5,
            label=f"Poly/Mono decoherence (med {np.median(pm_rat):.2f}x)")
    ax.errorbar(
        rhos, med_fd, yerr=[med_fd - q25_fd, q75_fd - med_fd], fmt="s-", color=HEX_TEAL,
        lw=2.1, ms=4.8, capsize=3.2,
        label=f"Flat/Dual-DM t_10 boost (med {np.median(fd_rat):.2f}x)",
    )
    ax.axhline(1.0, color=HEX_SLATE_MID, ls=":", lw=1.1)
    ax.set_xlim(0.9, 4.1)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("Exposure Time Ratio (Med + IQR)", fontsize=9.2)
    ax.set_title("(c) Sub-Band Coherence & Dual-DM MEFS Boost", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.93)

    # Panel (d): Finite-mode lantern sensitivity K_PL = 19, 37 vs full Slepian
    ax = axes[1, 1]
    m19 = np.median(k19_rat, axis=1)
    m37 = np.median(k37_rat, axis=1)
    q75_19 = np.quantile(k19_rat, 0.75, axis=1)
    q25_19 = np.quantile(k19_rat, 0.25, axis=1)
    ax.errorbar(rhos, m19, yerr=[m19 - q25_19, q75_19 - m19], fmt="^-", color=HEX_AMBER,
                lw=2.0, ms=5.0, capsize=3.2,
                label=f"19-mode PL / Full (med {np.median(k19_rat):.3f}x)")
    ax.plot(rhos, m37, "D-", color=HEX_BLUE, lw=2.0, ms=4.5,
            label=f"37-mode PL / Full (med {np.median(k37_rat):.3f}x)")
    ax.axhline(1.0, color=HEX_NAVY, ls="--", lw=1.2, label="Full Slepian basis (K=88)")
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0.996, 1.064)
    ax.grid(True, ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Separation rho_p [lambda_1.65 / D]", fontsize=9.2)
    ax.set_ylabel("Exposure Penalty t_10(K_PL) / t_10(88)", fontsize=9.2)
    ax.set_title("(d) Finite-Mode Photonic Lantern Sensitivity", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    fig.tight_layout(w_pad=1.5, h_pad=1.5)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig5(data: dict[str, Any], out_dir: Path, out_path: Path) -> None:
    """Fig 5: Multi-wavelength 2D maps across 4 HWO showcase stars."""
    zm = np.load(out_dir / "showcase_cpm_maps.npz")
    by_tic = {t["tic_id_num"]: t for t in data["targets"]}
    ca_vis = zm["ca_vis"]
    lams_c = [float(sb["lam_c"]) for sb in data["stage1"]["subbands_20"]]

    fig = plt.figure(figsize=(15.4, 12.6), dpi=250)
    gs = fig.add_gridspec(5, 5, height_ratios=[1, 1, 1, 1, 0.08], hspace=0.26, wspace=0.22)

    titles = [
        "Flat DM log10 C_FP\n(1.36 um, Mid-Band)",
        "Dual-DM log10 C_FP\n(1.36 um, Dark Hole)",
        "Chip Re(w_opt) [Blue]\n(1.02 um, 3 l_sub/D)",
        "Chip Re(w_opt) [Red]\n(1.67 um, 3 l_sub/D)",
        "Sky log10 T_w(x,y)\n(1.67 um + 1 AU HZ)",
    ]
    maps: list[Any] = [None] * 5

    for r_i, tic in enumerate(SHOWCASE_4):
        t = by_tic[tic]
        rho_p = float(t["rho_p_ld"])
        cx = zm[f"tic_{tic}_cx_ref"]
        cy = zm[f"tic_{tic}_cy_ref"]
        ext = [float(cx[0]), float(cx[-1]), float(cy[0]), float(cy[-1])]
        d4 = t["r500"]["1e-4"]

        # Col 0 & 1: Flat vs Dual-DM log10 star PSF at b=10 (1.362 um)
        r_ap_10 = 1.5 * (lams_c[10] / 1.65)
        for c_i, key_im, lbl_c in ((0, "im_star_flat", "Flat"), (1, "im_star_dm", "Dual-DM")):
            ax = fig.add_subplot(gs[r_i, c_i])
            arr = np.log10(np.maximum(zm[f"tic_{tic}_b10_{key_im}"].T, 1.0e-8))
            im = ax.imshow(arr, origin="lower", extent=ext, cmap="inferno", vmin=-6.8, vmax=-2.0)
            ax.add_patch(Circle((rho_p, 0.0), r_ap_10, fill=False, ec="#38BDF8", lw=1.15, ls="--"))
            ax.plot(rho_p, 0.0, "+", color="#38BDF8", ms=7.5, mew=1.5)
            if ext[0] <= 0.0 <= ext[1]:
                ax.plot(0.0, 0.0, "*", color="#FACC15", ms=7.5, mec="black", mew=0.5)
            if c_i == 0:
                ax.set_ylabel(
                    f"{SHOWCASE_SHORT[tic]} ({t['target_group']})\n"
                    f"rho={rho_p:.2f} l/D, H={t['hmag']:.2f}\nY [l_1.65/D]",
                    fontsize=8.3, fontweight="bold", color=HEX_NAVY,
                )
            ax.text(
                0.04, 0.95, f"{lbl_c} ({'flat' if t['dm_mode'] == 'flat_wide' else 'WFC'})",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold",
                color="white", bbox={"boxstyle": "round,pad=0.14", "fc": "#0F172A", "alpha": 0.80},
            )
            if r_i == 0:
                ax.set_title(titles[c_i], fontsize=8.8, fontweight="bold", color=HEX_NAVY)
            if r_i == 3:
                ax.set_xlabel("X [l_1.65/D]", fontsize=8.4)
            ax.tick_params(labelsize=7.3)
            maps[c_i] = im

        # Col 2 & 3: Phase-aligned signed chip mode at b=0 (1.015 um) and b=17 (1.672 um)
        mid = len(ca_vis) // 2
        for c_i, b_id in ((2, 0), (3, 17)):
            ax = fig.add_subplot(gs[r_i, c_i])
            w2d = zm[f"tic_{tic}_b{b_id}_w_2d"].T
            ph_c = np.angle(w2d[mid, mid])
            w_al = np.real(w2d * np.exp(-1j * ph_c))
            w_n = w_al / np.nanmax(np.abs(w_al))
            r_ap_b = 1.5 * (lams_c[b_id] / 1.65)
            ext_w = [
                rho_p + float(ca_vis[0]) * (lams_c[b_id] / 1.65),
                rho_p + float(ca_vis[-1]) * (lams_c[b_id] / 1.65),
                float(ca_vis[0]) * (lams_c[b_id] / 1.65),
                float(ca_vis[-1]) * (lams_c[b_id] / 1.65),
            ]
            imw = ax.imshow(w_n, origin="lower", extent=ext_w, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            ax.add_patch(Circle((rho_p, 0.0), r_ap_b, fill=False, ec=HEX_NAVY, lw=1.1))
            ax.plot(rho_p, 0.0, "+", color="black", ms=7.0, mew=1.4)
            eta_b = d4["subbands"][b_id]["eta_p"] * 100.0
            ax.text(
                0.04, 0.95, f"eta_p={eta_b:.1f}%", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.2, fontweight="bold", color="white",
                bbox={"boxstyle": "round,pad=0.14", "fc": "#0F172A", "alpha": 0.82},
            )
            if r_i == 0:
                ax.set_title(titles[c_i], fontsize=8.8, fontweight="bold", color=HEX_NAVY)
            if r_i == 3:
                ax.set_xlabel("X [l_1.65/D]", fontsize=8.4)
            ax.tick_params(labelsize=7.3)
            maps[c_i] = imw

        # Col 4: Back-propagated sky coupling log10 T_w(x,y) at b=17 (1.672 um)
        ax = fig.add_subplot(gs[r_i, 4])
        r_ap_17 = 1.5 * (lams_c[17] / 1.65)
        lt = np.log10(np.maximum(zm[f"tic_{tic}_b17_t_sky"].T, 1.0e-8))
        ims = ax.imshow(lt, origin="lower", extent=ext, cmap="plasma", vmin=-5.5, vmax=0.0)
        ax.add_patch(Circle((rho_p, 0.0), r_ap_17, fill=False, ec="#38BDF8", lw=1.1))
        ax.add_patch(
            Ellipse(
                (0.0, 0.0), width=2.0 * rho_p, height=2.0 * rho_p * 0.5, angle=0.0,
                fill=False, ec="#4ADE80", lw=1.2, ls=":",
            )
        )
        ax.plot(rho_p, 0.0, "+", color="#38BDF8", ms=7.5, mew=1.5)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.text(
            0.04, 0.95, f"t_med={fmt_hr_compact(d4['t_cpm_band_med_hr'])}h",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold",
            color="white", bbox={"boxstyle": "round,pad=0.14", "fc": "#0F172A", "alpha": 0.84},
        )
        if r_i == 0:
            ax.set_title(titles[4], fontsize=8.8, fontweight="bold", color=HEX_NAVY)
        if r_i == 3:
            ax.set_xlabel("Sky X [l_1.65/D]", fontsize=8.4)
        ax.tick_params(labelsize=7.3)
        maps[4] = ims

    c_lbls = [
        "log10 Star C_FP (Flat)", "log10 Star C_FP (DM)", "Norm. Re(w_opt) Blue",
        "Norm. Re(w_opt) Red", "log10 T_w(x,y) Red",
    ]
    for ci in range(5):
        cax = fig.add_subplot(gs[4, ci])
        cb = fig.colorbar(maps[ci], cax=cax, orientation="horizontal")
        cb.set_label(c_lbls[ci], fontsize=8.0)
        cb.ax.tick_params(labelsize=7.3)

    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig6(data: dict[str, Any], out_path: Path) -> None:
    """Fig 6: 20-subband R=500 spectra + 98-target Tiers A+B comparison (d=1e-4)."""
    targets = data["targets"]
    by_tic = {t["tic_id_num"]: t for t in targets}
    lams = np.array([sb["lam_c_um"] for sb in data["stage4"]["grid"][0]["subbands"]])

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), dpi=250)

    # Panel (a): 20-sub-band exposure spectra for 6 representative stars (R=500, d=1e-4)
    ax = axes[0]
    specs = (
        (471011145, "Rigil Kent. (16.3 l/D, 5776K)", HEX_TEAL, "o-"),
        (471011144, "Toliman (9.39 l/D, 5244K)", HEX_BLUE, "s-"),
        (166646191, "Lalande 21185 (0.98 l/D, 3601K)", HEX_CRIMSON, "D-"),
        (38511251, "Rana (3.33 l/D, 5045K)", HEX_AMBER, "^-"),
        (101641846, "61 UMa (1.44 l/D, 5491K)", HEX_NAVY, "v-"),
        (326242565, "1 Eri (2.00 l/D, 6330K)", HEX_PURPLE, "P-"),
    )
    for tic, lbl, cl, fmt in specs:
        if tic not in by_tic:
            continue
        t = by_tic[tic]
        t_sbs = np.array([sb["t_snr10_hr"] for sb in t["r500"]["1e-4"]["subbands"]])
        ax.semilogy(lams, t_sbs, fmt, color=cl, lw=1.9, ms=3.8, label=lbl)
    ax.axvline(1.65, color=HEX_SLATE_MUTED, ls=":", lw=1.2)
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(0.15, 2.2e5)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Sub-Band Center Wavelength [um]", fontsize=9.4)
    ax.set_ylabel("Sub-Band t_SNR=10 [hr] (R=500, d=1e-4)", fontsize=9.4)
    ax.set_title("(a) Broadband Exposure Spectra Across 20 Sub-Bands", fontsize=10.3,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, framealpha=0.94, columnspacing=0.8)

    # Panel (b): All 98 targets vs rho_p (R=500, d=1e-4)
    ax = axes[1]
    rhos = np.array([t["rho_p_ld"] for t in targets])
    is_a = np.array([t["target_group"] == "A" for t in targets])
    t_cpm_med = np.array([t["r500"]["1e-4"]["t_cpm_band_med_hr"] for t in targets])
    t_cpm_165 = np.array([t["r500"]["1e-4"]["t_cpm_exact_1p65_hr"] for t in targets])
    t_4qpm = np.array([t["r500"]["1e-4"]["t_4qpm_mefs_1p65_hr"] for t in targets])
    t_bvvc = np.array([t["r500"]["1e-4"]["t_best_vvc_1p65_hr"] for t in targets])

    for arr, mk, cl, lbl in (
        (t_bvvc, "^", HEX_CRIMSON, "Best VVC+IFS (1.65 um)"),
        (t_4qpm, "s", HEX_BLUE, "4QPM+MEFS (1.65 um)"),
        (t_cpm_165, "D", HEX_AMBER, "CPM+Dual-DM+MEFS (1.65 um)"),
        (t_cpm_med, "o", HEX_TEAL, "CPM+Dual-DM+MEFS (20-band med)"),
    ):
        ax.loglog(rhos[is_a], arr[is_a], mk, color=cl, ms=4.8, alpha=0.88,
                  label=f"{lbl} [A]")
        ax.loglog(rhos[~is_a], arr[~is_a], mk, mfc="white", mec=cl, mew=1.1, ms=4.5, alpha=0.88)

    med_cpm = float(np.median(t_cpm_med))
    med_4qpm = float(np.median(t_4qpm))
    med_bvvc = float(np.median(t_bvvc))
    ax.axhline(med_cpm, color=HEX_TEAL, ls="-", lw=1.2, alpha=0.8)
    ax.axhline(med_4qpm, color=HEX_BLUE, ls="--", lw=1.2, alpha=0.8)
    ax.axhline(med_bvvc, color=HEX_CRIMSON, ls="--", lw=1.2, alpha=0.8)
    lbl_kw = dict(ha="right", fontsize=7.2, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax.text(19.6, med_cpm * 0.72, f"med {med_cpm:.0f} h", va="top", color=HEX_TEAL, **lbl_kw)
    ax.text(19.6, med_4qpm * 1.32, f"med {med_4qpm:.0f} h", va="bottom", color=HEX_BLUE, **lbl_kw)
    ax.text(19.6, med_bvvc * 1.28, f"med {med_bvvc:.0f} h", va="bottom",
            color=HEX_CRIMSON, **lbl_kw)
    ax.set_xlim(0.85, 20.0)
    ax.set_ylim(0.25, 2.5e6)
    ax.set_xticks([1, 2, 3, 5, 10, 20])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("EEI Planet Separation rho_p [lambda_1.65 / D]", fontsize=9.4)
    ax.set_ylabel("Exposure Time t_SNR=10 [hr] (R=500, d=1e-4)", fontsize=9.4)
    ax.set_title("(b) All 98 Tiers A+B Targets (Filled=A, Open=B)", fontsize=10.3,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.93)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig7(data: dict[str, Any], out_path: Path) -> None:
    """Fig 7: Tiers A+B cumulative yield, speedups vs d, and broadband noise budget."""
    targets = data["targets"]
    agg_ab = data["aggregate_stats"]["AB"]["r500"]
    agg_a5 = data["aggregate_stats"]["A"]["r500"]
    agg_a1 = data["aggregate_stats"]["A"]["r100"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=250)

    # Panel (a): Cumulative A+B yield at R=500 (d=1e-4 and d=1e-3)
    ax = axes[0]
    t_grid = np.geomspace(0.4, 25000.0, 350)
    curves = (
        ("t_cpm_stack_hr", "1e-4", "-", HEX_PURPLE, "CPM Stack 1-1.8um (d=1e-4)"),
        ("t_cpm_band_med_hr", "1e-4", "-", HEX_TEAL, "CPM Band-Med (d=1e-4)"),
        ("t_cpm_exact_1p65_hr", "1e-4", "--", HEX_AMBER, "CPM 1.65um (d=1e-4)"),
        ("t_4qpm_mefs_1p65_hr", "1e-4", "-", HEX_BLUE, "4QPM+MEFS 1.65um (d=1e-4)"),
        ("t_best_vvc_1p65_hr", "1e-4", "-", HEX_CRIMSON, "Best VVC+IFS 1.65um (d=1e-4)"),
        ("t_cpm_band_med_hr", "1e-3", ":", HEX_TEAL, "CPM Band-Med (d=1e-3)"),
        ("t_best_vvc_1p65_hr", "1e-3", ":", HEX_CRIMSON, "Best VVC+IFS (d=1e-3)"),
    )
    for fld, dk, ls, cl, lbl in curves:
        arr = np.array([t["r500"][dk][fld] for t in targets])
        yc = np.array([np.sum(arr <= tc) for tc in t_grid], dtype=np.float64)
        ax.semilogx(t_grid, yc, ls=ls, color=cl, lw=2.0, label=lbl)
    ax.axvline(100.0, color=HEX_SLATE_MUTED, ls=":", lw=1.0)
    ax.set_xlim(0.5, 25000.0)
    ax.set_ylim(0.0, 99.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Exposure Cap t_SNR=10 [hr]", fontsize=9.3)
    ax.set_ylabel("Completed Tiers A+B Targets (of 98)", fontsize=9.3)
    ax.set_title("(a) Tiers A+B Yield Curves (R=500)", fontsize=10.2, fontweight="bold",
                 color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.93)

    # Panel (b): Median speedup vs Best VVC+IFS across d=0..1e-3
    ax = axes[1]
    xp = np.arange(4)
    xlbl = ["0", "1e-5", "1e-4", "1e-3"]
    lines = (
        ([agg_ab[d]["speedups"]["cpm_med_vs_best_vvc"]["median"] for d in DARK_KEYS],
         "o-", HEX_TEAL, "R=500 A+B: CPM Band-Med vs VVC"),
        ([agg_ab[d]["speedups"]["cpm_1p65_vs_best_vvc"]["median"] for d in DARK_KEYS],
         "D--", HEX_AMBER, "R=500 A+B: CPM 1.65um vs VVC"),
        ([agg_ab[d]["speedups"]["4qpm_vs_best_vvc"]["median"] for d in DARK_KEYS],
         "s-", HEX_BLUE, "R=500 A+B: 4QPM 1.65um vs VVC"),
        ([agg_a1[d]["speedups"]["cpm_med_vs_best_vvc"]["median"] for d in DARK_KEYS],
         "v:", HEX_PURPLE, "R=100 Tier A: CPM Band-Med vs VVC"),
    )
    for vals, fmt, cl, lbl in lines:
        ax.semilogy(xp, vals, fmt, color=cl, lw=2.0, ms=5.0, label=lbl)
        ax.text(xp[-1] + 0.08, vals[-1], f"{vals[-1]:.1f}x", fontsize=7.6, fontweight="bold",
                color=cl, va="center")
    ax.axhline(1.0, color=HEX_SLATE_MID, ls=":", lw=1.0)
    ax.set_xlim(-0.25, 3.55)
    ax.set_ylim(1.0, 200.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(xlbl, fontsize=9.0)
    ax.grid(True, which="both", ls=":", color=HEX_BORDER_GRAY, alpha=0.75)
    ax.set_xlabel("Detector Dark Current d [e-/pix/s]", fontsize=9.3)
    ax.set_ylabel("Median Speedup vs. Best VVC+IFS (1.65 um)", fontsize=9.1)
    ax.set_title("(b) Dark-Current Resilience (R=500 & R=100)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper left", fontsize=6.9, framealpha=0.93)

    # Panel (c): 5-component fractional noise variance budget across 20 sub-bands (R=500, d=1e-3)
    ax = axes[2]
    lams = np.array([sb["lam_c_um"] for sb in data["stage4"]["grid"][0]["subbands"]])
    comps = (
        ("frac_planet", "Planet shot", HEX_BLUE),
        ("frac_star", "Star leak", HEX_CRIMSON),
        ("frac_zodi", "Local zodi", HEX_TEAL),
        ("frac_ez", "Exozodi (3z)", HEX_AMBER),
        ("frac_dark", "Dark (1 pix)", HEX_PURPLE),
    )
    bot = np.zeros(len(lams), dtype=np.float64)
    for fk, lbl, cl in comps:
        means = np.array(
            [np.mean([t["r500"]["1e-3"]["subbands"][b][fk] for t in targets]) for b in range(20)]
        )
        ax.bar(lams, means * 100.0, bottom=bot * 100.0, width=0.036, color=cl, label=lbl,
               edgecolor="white", linewidth=0.35)
        bot += means
    ax.set_xlim(0.98, 1.82)
    ax.set_ylim(0.0, 116.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Sub-Band Center Wavelength [um]", fontsize=9.3)
    ax.set_ylabel("Mean Tiers A+B Variance Share [%]", fontsize=9.2)
    ax.set_title("(c) Broadband Noise Budget (R=500, d=1e-3)", fontsize=10.2,
                 fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper center", ncol=3, fontsize=6.7, framealpha=0.95, columnspacing=0.6)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
