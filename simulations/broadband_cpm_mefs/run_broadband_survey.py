#!/usr/bin/env python3
"""Run the full 98-star HWO Tiers A+B broadband CPM + Dual-DM + MEFS survey.

Evaluates all 98 targets from `hwo_tier_ab_r500_catalog.json` (47 Tier A +
51 Tier B) across all 20 constant-R sub-bands (1.0 - 1.8 um, 5 GL nodes each):
- DM selection: 1.0 l_1.65/D DM for rho_p < 1.0, nearest 0.2 grid DM for
  1.0 <= rho_p <= 4.0, and flat DMs for Alpha Cen A/B (Toliman, Rigil K.).
- Per-target active photonic chip optimization w_b in every sub-band for
  R = 500 across d in {0, 1e-5, 1e-4, 1e-3} e-/pix/s (`snr_optimal`,
  `fixed_1e9`, `naive`), finite-mode lantern sensitivity (K_PL = 19, 37),
  and R = 100 across all 4 dark currents (`snr_optimal`).
- Direct 1.65 um channel comparison alongside full-band spectra, median/max
  characterization times, and broadband continuum-stacked detection times.
- High-resolution 2D showcase maps for Lalande 21185, 61 UMa, Rana, Toliman,
  and Rigil Kentaurus across 3 representative sub-bands.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.interpolate import griddata

from cpm_optics import (
    DARK_CURRENT_GRID,
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
    solve_polychromatic_mefs_fixed_contrast,
    solve_polychromatic_mefs_max_snr,
    solve_polychromatic_mefs_naive,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_coronagraph.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
OUT_JSON = OUT_DIR / "results_broadband_cpm_mefs.json"
OUT_CSV = OUT_DIR / "results_broadband_cpm_mefs.csv"
OUT_NPZ = OUT_DIR / "showcase_cpm_maps.npz"

DARK_SPECS: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-5", 1.0e-5),
    ("1e-4", 1.0e-4),
    ("1e-3", 1.0e-3),
)

# 5 HWO showcase stars: Lalande 21185, 61 UMa, Rana, Toliman, Rigil Kentaurus
SHOWCASE_TICS: tuple[int, ...] = (166646191, 101641846, 38511251, 471011144, 471011145)
SHOWCASE_SUBBANDS: tuple[int, ...] = (0, 10, 17)  # 1.015, 1.362, 1.672 um

_SSTATE: dict[str, Any] = {}


def _init_survey_worker(
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
) -> None:
    """Initialize optical engine and DM shape library per survey worker."""
    prop = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    mefs = BroadbandMefsEngine(prop)
    _SSTATE["mefs"] = mefs
    _SSTATE["subbands"] = build_subbands()
    _SSTATE["z1_m"] = float(z1_m)
    _SSTATE["z2_m"] = float(z2_m)
    _SSTATE["rhos_dm"] = rhos_dm
    _SSTATE["a1_all"] = a1_all
    _SSTATE["a2_all"] = a2_all
    _SSTATE["a_zero"] = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)


def _select_dm_for_target(rho_p: float) -> tuple[np.ndarray, np.ndarray, float | None, str]:
    """Select DM shape index per target separation rules."""
    rhos_dm: np.ndarray = _SSTATE["rhos_dm"]
    if rho_p > 4.2:
        return _SSTATE["a_zero"], _SSTATE["a_zero"], None, "flat_wide"
    if rho_p < 1.0:
        return _SSTATE["a1_all"][0], _SSTATE["a2_all"][0], float(rhos_dm[0]), "clamp_1p0"
    idx = int(np.argmin(np.abs(rhos_dm - rho_p)))
    return (
        _SSTATE["a1_all"][idx],
        _SSTATE["a2_all"][idx],
        float(rhos_dm[idx]),
        "nearest_grid",
    )


def _summarize_spectrum(
    t10_s_arr: np.ndarray,
    snr1s_sq_arr: np.ndarray,
    dlam_um_arr: np.ndarray,
    lam_c_arr: np.ndarray,
    r_spec: float,
) -> dict[str, float]:
    """Compute band quantiles, simultaneous characterization, and stacked times."""
    # Each sub-band b has width dlam_um[b] and contains n_bins = (dlam / (lam_c / R)) bins!
    # Wait: t10_s_arr[b] is the time to achieve SNR=10 in ONE R=r_spec bin at lam_c[b].
    # For broadband continuum detection (stacking all R=r_spec bins across 1.0 - 1.8 um),
    # total SNR_1s^2_band = sum_b n_bins(b) * snr1s_sq(b)!
    n_bins = dlam_um_arr / (lam_c_arr / float(r_spec))
    total_snr_sq = float(np.sum(n_bins * snr1s_sq_arr))
    t_stack_hr = (100.0 / total_snr_sq / 3600.0) if total_snr_sq > 0.0 else math.inf

    t_hr = t10_s_arr / 3600.0
    # Sub-band index 16 spans 1.599-1.648, index 17 spans 1.648-1.697 (contains 1.65 um)
    return {
        "t_band_min_hr": float(np.min(t_hr)),
        "t_band_q25_hr": float(np.quantile(t_hr, 0.25)),
        "t_band_med_hr": float(np.median(t_hr)),
        "t_band_q75_hr": float(np.quantile(t_hr, 0.75)),
        "t_band_max_hr": float(np.max(t_hr)),
        "t_1p65_subband_hr": float(t_hr[17]),
        "t_broadband_stack_hr": t_stack_hr,
        "best_subband_idx": int(np.argmin(t_hr)),
        "worst_subband_idx": int(np.argmax(t_hr)),
    }


def _extract_sb_record(sol: dict[str, Any]) -> dict[str, float]:
    """Extract compact JSON metrics for one sub-band solution."""
    t_hr = float(sol["t_10"]) / 3600.0
    return {
        "eta_p": float(sol["eta_p"]),
        "eta_star": float(sol["eta_star"]),
        "raw_contrast": float(sol["raw_contrast"]),
        "omega_zodi": float(sol["omega_zodi"]),
        "omega_ez1z": float(sol["omega_ez1z"]),
        "p_rate": float(sol["p_rate"]),
        "star_rate": float(sol["star_rate"]),
        "zodi_rate": float(sol["zodi_rate"]),
        "ez_rate": float(sol["ez_rate"]),
        "dark_rate": float(sol["dark_rate"]),
        "snr_1s_sq": float(sol["snr_1s_sq"]),
        "t_snr10_hr": t_hr,
        "frac_planet": float(sol["frac_planet"]),
        "frac_star": float(sol["frac_star"]),
        "frac_zodi": float(sol["frac_zodi"]),
        "frac_ez": float(sol["frac_ez"]),
        "frac_dark": float(sol["frac_dark"]),
    }


def _process_one_target(target: dict[str, Any]) -> dict[str, Any]:
    """Run all 20 sub-bands and solvers for one HWO target."""
    mefs: BroadbandMefsEngine = _SSTATE["mefs"]
    subbands = _SSTATE["subbands"]
    z1_m: float = _SSTATE["z1_m"]
    z2_m: float = _SSTATE["z2_m"]

    rho_p = float(target["rho_p_ld"])
    r_star = float(target["r_star_ld"])
    a1, a2, dm_rho, dm_mode = _select_dm_for_target(rho_p)
    z1_eff = 0.0 if dm_mode == "flat_wide" else z1_m
    z2_eff = 0.0 if dm_mode == "flat_wide" else z2_m

    n_sub = len(subbands)
    dlam_arr = np.array([sb["dlam_um"] for sb in subbands], dtype=np.float64)
    lam_c_arr = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)

    # Storage across dark currents and R=500 / R=100
    r500_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    r500_fix9: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    r500_naive: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    r500_k19: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}
    r500_k37: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}
    r100_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}

    showcase_w: dict[int, np.ndarray] = {}
    is_showcase = int(target["tic_id_num"]) in SHOWCASE_TICS

    for b, sb in enumerate(subbands):
        sc = mefs.build_subband_scene(
            sb,
            rho_ref=rho_p,
            r_star_ref=r_star,
            a1_um=a1,
            a2_um=a2,
            z1_m=z1_eff,
            z2_m=z2_eff,
        )
        rates_500 = broadband_target_rates(target, sb["lam_gl"], r_spec=500.0)
        rates_100 = broadband_target_rates(target, sb["lam_gl"], r_spec=100.0)

        for dk, dval in DARK_SPECS:
            sol_o = solve_polychromatic_mefs_max_snr(sc, rates_500, dval)
            sol_f = solve_polychromatic_mefs_fixed_contrast(
                sc, rates_500, dval, target_contrast=1.0e9
            )
            sol_n = solve_polychromatic_mefs_naive(sc, rates_500, dval)
            sol_100 = solve_polychromatic_mefs_max_snr(sc, rates_100, dval)

            r500_opt[dk].append(_extract_sb_record(sol_o))
            r500_fix9[dk].append(_extract_sb_record(sol_f))
            r500_naive[dk].append(_extract_sb_record(sol_n))
            r100_opt[dk].append(_extract_sb_record(sol_100))

            if dk in ("0", "1e-3"):
                sol_k19 = solve_polychromatic_mefs_max_snr(
                    sc, rates_500, dval, k_modes=19
                )
                sol_k37 = solve_polychromatic_mefs_max_snr(
                    sc, rates_500, dval, k_modes=37
                )
                r500_k19[dk].append(_extract_sb_record(sol_k19))
                r500_k37[dk].append(_extract_sb_record(sol_k37))

            if is_showcase and dk == "1e-4" and b in SHOWCASE_SUBBANDS:
                showcase_w[b] = sol_o["w"]

    # Also compute exact monochromatic 1.650 um evaluation for direct apples-to-apples
    # comparison with 4QPM+MEFS & VVC+IFS at 1.650 um (using sub-band 17 aperture).
    sb_165 = {
        "idx": 17,
        "lam_c": LAM_REF_UM,
        "dlam_um": LAM_REF_UM / 500.0,
        "lam_gl": np.array([LAM_REF_UM], dtype=np.float64),
        "w_gl": np.array([1.0], dtype=np.float64),
    }
    sc_165 = mefs.build_subband_scene(
        sb_165, rho_ref=rho_p, r_star_ref=r_star, a1_um=a1, a2_um=a2,
        z1_m=z1_eff, z2_m=z2_eff,
    )
    rates_165_500 = broadband_target_rates(target, np.array([LAM_REF_UM]), r_spec=500.0)
    rates_165_100 = broadband_target_rates(target, np.array([LAM_REF_UM]), r_spec=100.0)
    exact_1p65_r500: dict[str, Any] = {}
    exact_1p65_r100: dict[str, Any] = {}
    for dk, dval in DARK_SPECS:
        exact_1p65_r500[dk] = _extract_sb_record(
            solve_polychromatic_mefs_max_snr(sc_165, rates_165_500, dval)
        )
        exact_1p65_r100[dk] = _extract_sb_record(
            solve_polychromatic_mefs_max_snr(sc_165, rates_165_100, dval)
        )

    # Assemble dark-current summary blocks
    r500_summary: dict[str, Any] = {}
    r100_summary: dict[str, Any] = {}
    for dk, dval in DARK_SPECS:
        def _pack(sb_list: list[dict[str, float]], r_sp: float) -> dict[str, Any]:
            t10s = np.array([x["t_snr10_hr"] * 3600.0 for x in sb_list], dtype=np.float64)
            s2s = np.array([x["snr_1s_sq"] for x in sb_list], dtype=np.float64)
            summ = _summarize_spectrum(t10s, s2s, dlam_arr, lam_c_arr, r_sp)
            summ["med_eta_p"] = float(np.median([x["eta_p"] for x in sb_list]))
            summ["med_eta_star"] = float(np.median([x["eta_star"] for x in sb_list]))
            summ["med_raw_contrast"] = float(np.median([x["raw_contrast"] for x in sb_list]))
            summ["med_frac_planet"] = float(np.median([x["frac_planet"] for x in sb_list]))
            summ["med_frac_star"] = float(np.median([x["frac_star"] for x in sb_list]))
            summ["med_frac_zodi"] = float(np.median([x["frac_zodi"] for x in sb_list]))
            summ["med_frac_ez"] = float(np.median([x["frac_ez"] for x in sb_list]))
            summ["med_frac_dark"] = float(np.median([x["frac_dark"] for x in sb_list]))
            summ["subbands"] = sb_list
            return summ

        blk: dict[str, Any] = {
            "dark": float(dval),
            "snr_optimal": _pack(r500_opt[dk], 500.0),
            "fixed_1e9": _pack(r500_fix9[dk], 500.0),
            "naive": _pack(r500_naive[dk], 500.0),
            "exact_1p65_snr_optimal": exact_1p65_r500[dk],
        }
        if dk in ("0", "1e-3"):
            blk["k19_snr_optimal"] = _pack(r500_k19[dk], 500.0)
            blk["k37_snr_optimal"] = _pack(r500_k37[dk], 500.0)
        r500_summary[dk] = blk

        r100_summary[dk] = {
            "dark": float(dval),
            "snr_optimal": _pack(r100_opt[dk], 100.0),
            "exact_1p65_snr_optimal": exact_1p65_r100[dk],
        }

    return {
        "tic_id": target["tic_id"],
        "tic_id_num": int(target["tic_id_num"]),
        "hd_name": target["hd_name"],
        "hostname": target["hostname"],
        "target_group": target["target_group"],
        "st_spectype": target["st_spectype"],
        "sy_dist": float(target["sy_dist"]),
        "hmag": float(target["hmag"]),
        "st_teff": float(target["st_teff"]),
        "rho_p_ld": rho_p,
        "r_star_ld": r_star,
        "dm_grid_rho_ld": dm_rho,
        "dm_mode": dm_mode,
        "r500": r500_summary,
        "r100": r100_summary,
        "_showcase_w": showcase_w,
    }


def _generate_showcase_maps(
    targets_by_tic: dict[int, dict[str, Any]],
    results_by_tic: dict[int, dict[str, Any]],
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
) -> None:
    """Compute 2D focal-plane, mode, and sky-coupling showcase maps."""
    prop = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    mefs = BroadbandMefsEngine(prop)
    subbands = build_subbands()
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    n_vis = 181
    ap_vis_n = 121
    ca_vis = np.linspace(-1.5, 1.5, ap_vis_n)
    dx_g, dy_g = np.meshgrid(ca_vis, ca_vis, indexing="ij")
    ap_mask = (dx_g ** 2 + dy_g ** 2) <= (1.5 ** 2)
    arrays: dict[str, np.ndarray] = {
        "ca_vis": ca_vis,
        "showcase_tics": np.array(SHOWCASE_TICS, dtype=np.int64),
        "showcase_subbands": np.array(SHOWCASE_SUBBANDS, dtype=np.int64),
    }

    for tic in SHOWCASE_TICS:
        t = targets_by_tic[tic]
        r_out = results_by_tic[tic]
        w_dict = r_out["_showcase_w"]
        rho_p = float(t["rho_p_ld"])
        r_star = float(t["r_star_ld"])

        if rho_p > 4.2:
            a1, a2, z1_eff, z2_eff = a_zero, a_zero, 0.0, 0.0
        elif rho_p < 1.0:
            a1, a2, z1_eff, z2_eff = a1_all[0], a2_all[0], z1_m, z2_m
        else:
            idx = int(np.argmin(np.abs(rhos_dm - rho_p)))
            a1, a2, z1_eff, z2_eff = a1_all[idx], a2_all[idx], z1_m, z2_m

        # Focal window centered appropriately
        if rho_p <= 4.2:
            c_x = np.linspace(-2.5, 5.5, n_vis)
            c_y = np.linspace(-3.5, 3.5, n_vis)
        else:
            c_x = np.linspace(rho_p - 3.5, rho_p + 3.5, n_vis)
            c_y = np.linspace(-3.5, 3.5, n_vis)
        gx_ref, gy_ref = np.meshgrid(c_x, c_y, indexing="ij")
        arrays[f"tic_{tic}_cx_ref"] = c_x
        arrays[f"tic_{tic}_cy_ref"] = c_y

        for b in SHOWCASE_SUBBANDS:
            sb = subbands[b]
            lam_c = float(sb["lam_c"])
            sc = LAM_REF_UM / lam_c
            rho_loc = rho_p * sc
            r_star_loc = r_star * sc
            w_opt = w_dict[b]

            # 1. Stage-1 flat DM vs Dual-DM star+planet 2D intensity (in local l/D coords)
            x_loc_1d = c_x * sc
            y_loc_1d = c_y * sc
            # Unresolved + resolved stellar disk (4x12 GL)
            xs_s, ys_s, w_s = disk_quadrature(4, 12, radius=r_star_loc)

            def _star_fp_map(a1_u, a2_u, z1_u, z2_u):
                im = np.zeros((n_vis, n_vis), dtype=np.float64)
                for sx, sy, sw in zip(xs_s, ys_s, w_s):
                    ein = prop.p_ent * np.exp(
                        1j * math.pi * (sx * prop.uu + sy * prop.vv)
                    )
                    el, _ = prop.propagate_to_lyot(ein, lam_c, a1_u, a2_u, z1_u, z2_u)
                    ef = prop.propagate_to_focal_grid(el, x_loc_1d, y_loc_1d)
                    im += float(sw) * (np.abs(ef) ** 2) / prop.i_peak_lyot
                return im

            im_star_flat = _star_fp_map(a_zero, a_zero, 0.0, 0.0)
            im_star_dm = _star_fp_map(a1, a2, z1_eff, z2_eff)

            ein_p = prop.p_ent * np.exp(1j * math.pi * rho_loc * prop.uu)
            el_p, _ = prop.propagate_to_lyot(ein_p, lam_c, a1, a2, z1_eff, z2_eff)
            im_planet_dm = (
                np.abs(prop.propagate_to_focal_grid(el_p, x_loc_1d, y_loc_1d)) ** 2
            ) / prop.i_peak_lyot

            # 2. Optimal mode w_opt(dx, dy) inside 3 l_sub/D aperture
            w_ap_pts = (mefs.Q_K @ w_opt) / mefs.sqrt_dA_ap
            pts_src = np.column_stack([mefs.dx_ap, mefs.dy_ap])
            pts_dst = np.column_stack([dx_g[ap_mask], dy_g[ap_mask]])
            w_re = griddata(pts_src, w_ap_pts.real, pts_dst, method="cubic")
            w_im = griddata(pts_src, w_ap_pts.imag, pts_dst, method="cubic")
            bad = ~np.isfinite(w_re) | ~np.isfinite(w_im)
            if np.any(bad):
                w_re[bad] = griddata(
                    pts_src, w_ap_pts.real, pts_dst[bad], method="nearest"
                )
                w_im[bad] = griddata(
                    pts_src, w_ap_pts.imag, pts_dst[bad], method="nearest"
                )
            w_2d = np.full(ap_mask.shape, np.nan + 0.0j, dtype=np.complex128)
            w_2d[ap_mask] = w_re + 1j * w_im

            # 3. Back-propagated 2D sky coupling T_w(x, y)
            g_pup_mat = prop.backprop_slepian_modes(
                mefs.Q_K,
                mefs.dx_ap,
                mefs.dy_ap,
                mefs.sqrt_dA_ap,
                lam_c,
                lam_c,
                rho_p,
                a1,
                a2,
                z1_eff,
                z2_eff,
            )
            g_pup_w = g_pup_mat @ w_opt
            wg_conj = prop.w_ent * np.conj(g_pup_w)
            xs_f = (gx_ref * sc).ravel()
            ys_f = (gy_ref * sc).ravel()
            t_sky = np.empty(len(xs_f), dtype=np.float64)
            for i0 in range(0, len(xs_f), 2048):
                xc = xs_f[i0 : i0 + 2048]
                yc = ys_f[i0 : i0 + 2048]
                ph_s = 1j * math.pi * (
                    xc[:, None] * prop.u_ent[None, :]
                    + yc[:, None] * prop.v_ent[None, :]
                )
                t_sky[i0 : i0 + 2048] = np.abs(np.exp(ph_s) @ wg_conj) ** 2

            tag = f"tic_{tic}_b{b}"
            arrays[f"{tag}_im_star_flat"] = im_star_flat
            arrays[f"{tag}_im_star_dm"] = im_star_dm
            arrays[f"{tag}_im_planet_dm"] = im_planet_dm
            arrays[f"{tag}_w_2d"] = w_2d
            arrays[f"{tag}_t_sky"] = t_sky.reshape(n_vis, n_vis)

    np.savez_compressed(OUT_NPZ, **arrays)


def _compute_tier_quantiles(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute quantiles across targets for R=500 and R=100 metrics."""
    def _q(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "median": float(np.median(arr)),
            "q75": float(np.quantile(arr, 0.75)),
            "max": float(np.max(arr)),
            "total": float(np.sum(arr)),
        }

    out: dict[str, Any] = {"n_targets": len(entries), "r500": {}, "r100": {}}
    for dk, _ in DARK_SPECS:
        out["r500"][dk] = {}
        for fld in (
            "t_band_min_hr",
            "t_band_med_hr",
            "t_band_max_hr",
            "t_1p65_subband_hr",
            "t_broadband_stack_hr",
            "med_eta_p",
            "med_raw_contrast",
        ):
            vals = np.array([e["r500"][dk]["snr_optimal"][fld] for e in entries])
            out["r500"][dk][fld] = _q(vals)
        vals_165 = np.array(
            [e["r500"][dk]["exact_1p65_snr_optimal"]["t_snr10_hr"] for e in entries]
        )
        out["r500"][dk]["exact_1p65_t_snr10_hr"] = _q(vals_165)

        vals_100 = np.array([e["r100"][dk]["snr_optimal"]["t_band_med_hr"] for e in entries])
        vals_100_max = np.array(
            [e["r100"][dk]["snr_optimal"]["t_band_max_hr"] for e in entries]
        )
        vals_100_165 = np.array(
            [e["r100"][dk]["exact_1p65_snr_optimal"]["t_snr10_hr"] for e in entries]
        )
        out["r100"][dk] = {
            "t_band_med_hr": _q(vals_100),
            "t_band_max_hr": _q(vals_100_max),
            "exact_1p65_t_snr10_hr": _q(vals_100_165),
        }
    return out


def main() -> None:
    """Run full 98-star broadband CPM+MEFS survey."""
    t0 = time.perf_counter()
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat = json.load(fp)
    targets = cat["targets"]

    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)

    dm_npz = np.load(STAGE3_NPZ)
    rhos_dm = dm_npz["rhos_ref_ld"]
    z1_m = float(dm_npz["z1_m"])
    z2_m = float(dm_npz["z2_m"])
    a1_all = dm_npz["a1_all_um"]
    a2_all = dm_npz["a2_all_um"]

    print(
        f"1. Running 98-star Tiers A+B broadband survey across 20 sub-bands "
        f"(R=500 & R=100)..."
    )
    with ProcessPoolExecutor(
        max_workers=49,
        initializer=_init_survey_worker,
        initargs=(radii, heights, z1_m, z2_m, rhos_dm, a1_all, a2_all),
    ) as ex:
        results = list(ex.map(_process_one_target, targets))

    # Strip internal showcase weights and verify survey invariants
    results_by_tic: dict[int, dict[str, Any]] = {}
    targets_by_tic = {int(t["tic_id_num"]): t for t in targets}
    targets_clean: dict[str, Any] = {}

    for r in results:
        tic = int(r["tic_id_num"])
        results_by_tic[tic] = r
        # Assertions: monotonicity in dark current and K_PL modes
        prev_t = -1.0
        for dk, _ in DARK_SPECS:
            t_med = r["r500"][dk]["snr_optimal"]["t_band_med_hr"]
            if not math.isfinite(t_med) or t_med < prev_t * (1.0 - 1.0e-12):
                raise AssertionError(
                    f"Dark-current monotonicity failed for {r['hostname']} at d={dk}"
                )
            prev_t = t_med
            for sb_rec in r["r500"][dk]["snr_optimal"]["subbands"]:
                fsum = (
                    sb_rec["frac_planet"]
                    + sb_rec["frac_star"]
                    + sb_rec["frac_zodi"]
                    + sb_rec["frac_ez"]
                    + sb_rec["frac_dark"]
                )
                if abs(fsum - 1.0) >= 1.0e-9:
                    raise AssertionError(f"Variance sum {fsum} != 1.0")
            if dk in ("0", "1e-3"):
                t19 = r["r500"][dk]["k19_snr_optimal"]["t_band_med_hr"]
                t37 = r["r500"][dk]["k37_snr_optimal"]["t_band_med_hr"]
                if t19 < t37 * (1.0 - 1.0e-7) or t37 < t_med * (1.0 - 1.0e-7):
                    raise AssertionError(
                        f"K_PL monotonicity failed for {r['hostname']} d={dk}: "
                        f"t19={t19}, t37={t37}, tfull={t_med}"
                    )

        targets_clean[str(tic)] = {
            k: v for k, v in r.items() if k != "_showcase_w"
        }

    print("2. Generating 2D multi-wavelength showcase maps...")
    _generate_showcase_maps(
        targets_by_tic,
        results_by_tic,
        radii,
        heights,
        z1_m,
        z2_m,
        rhos_dm,
        a1_all,
        a2_all,
    )

    entries_list = list(targets_clean.values())
    entries_a = [e for e in entries_list if e["target_group"] == "A"]
    entries_b = [e for e in entries_list if e["target_group"] == "B"]
    summary_by_tier = {
        "AB": _compute_tier_quantiles(entries_list),
        "A": _compute_tier_quantiles(entries_a),
        "B": _compute_tier_quantiles(entries_b),
    }

    payload = {
        "metadata": {
            "n_targets": len(entries_list),
            "tiers": {"A": len(entries_a), "B": len(entries_b)},
            "lam_range_um": [1.0, 1.8],
            "n_subbands": 20,
            "lam_ref_um": LAM_REF_UM,
            "r_lyot": R_LYOT_DEFAULT,
            "z1_m": z1_m,
            "z2_m": z2_m,
            "dark_current_grid": list(DARK_CURRENT_GRID),
            "runtime_s": time.perf_counter() - t0,
        },
        "summary_by_tier": summary_by_tier,
        "targets": targets_clean,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")

    # Export flat CSV summary table
    csv_cols = [
        "tic_id_num", "hostname", "hd_name", "target_group", "hmag", "sy_dist",
        "st_teff", "rho_p_ld", "r_star_ld", "dm_mode", "dm_grid_rho_ld",
    ]
    for dk in ("0", "1e-5", "1e-4", "1e-3"):
        tag = dk.replace("-", "")
        csv_cols.extend([
            f"r500_d{tag}_t_band_min_hr",
            f"r500_d{tag}_t_band_med_hr",
            f"r500_d{tag}_t_band_max_hr",
            f"r500_d{tag}_t_1p65_sb_hr",
            f"r500_d{tag}_t_exact_1p65_hr",
            f"r500_d{tag}_t_stack_hr",
            f"r500_d{tag}_med_eta_p",
            f"r500_d{tag}_med_contrast",
            f"r100_d{tag}_t_band_med_hr",
            f"r100_d{tag}_t_exact_1p65_hr",
        ])
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_cols)
        writer.writeheader()
        for e in entries_list:
            row = {
                k: e[k]
                for k in (
                    "tic_id_num", "hostname", "hd_name", "target_group",
                    "hmag", "sy_dist", "st_teff", "rho_p_ld", "r_star_ld",
                    "dm_mode", "dm_grid_rho_ld",
                )
            }
            for dk in ("0", "1e-5", "1e-4", "1e-3"):
                tag = dk.replace("-", "")
                s_opt = e["r500"][dk]["snr_optimal"]
                row[f"r500_d{tag}_t_band_min_hr"] = s_opt["t_band_min_hr"]
                row[f"r500_d{tag}_t_band_med_hr"] = s_opt["t_band_med_hr"]
                row[f"r500_d{tag}_t_band_max_hr"] = s_opt["t_band_max_hr"]
                row[f"r500_d{tag}_t_1p65_sb_hr"] = s_opt["t_1p65_subband_hr"]
                row[f"r500_d{tag}_t_exact_1p65_hr"] = e["r500"][dk][
                    "exact_1p65_snr_optimal"
                ]["t_snr10_hr"]
                row[f"r500_d{tag}_t_stack_hr"] = s_opt["t_broadband_stack_hr"]
                row[f"r500_d{tag}_med_eta_p"] = s_opt["med_eta_p"]
                row[f"r500_d{tag}_med_contrast"] = s_opt["med_raw_contrast"]
                row[f"r100_d{tag}_t_band_med_hr"] = e["r100"][dk]["snr_optimal"][
                    "t_band_med_hr"
                ]
                row[f"r100_d{tag}_t_exact_1p65_hr"] = e["r100"][dk][
                    "exact_1p65_snr_optimal"
                ]["t_snr10_hr"]
            writer.writerow(row)

    print(f"\nSurvey completed in {time.perf_counter() - t0:.2f} s.")
    for tier_k in ("AB", "A", "B"):
        print(f"=== Tier {tier_k} (n={summary_by_tier[tier_k]['n_targets']}) ===")
        for dk, _ in DARK_SPECS:
            st = summary_by_tier[tier_k]["r500"][dk]
            print(
                f"  d={dk:4s} | BandMed={st['t_band_med_hr']['median']:7.2f}h "
                f"| BandMax={st['t_band_max_hr']['median']:7.2f}h "
                f"| 1.65um={st['exact_1p65_t_snr10_hr']['median']:7.2f}h "
                f"| Stack={st['t_broadband_stack_hr']['median']:6.2f}h "
                f"| MedEtaP={st['med_eta_p']['median']:.4f}"
            )


if __name__ == "__main__":
    main()
