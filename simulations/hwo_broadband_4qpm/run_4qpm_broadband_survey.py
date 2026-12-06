#!/usr/bin/env python3
"""Run unified 98-star HWO Tiers A+B 4QPM+Dual-DM/MEFS broadband survey (R=500).

Evaluates Ideal Achromatic pi-step 4QPM + Dual 32x32 DMs + 20-sub-band MEFS
(45-deg optimal planet diagonal, 5-pt GL quadrature) across all 98 Tiers A+B
HWO targets and 4 dark floors d in {0, 1e-5, 1e-4, 1e-3} e-/pix/s, merges the
exact cached CIRC/MEFS and Ideal VVC4/6+IFS 20-sub-band benchmarks from
`simulations/hwo_broadband_3way/output/survey_3way_r500.json` for a unified
3-way comparison, computes Stage-4 16-sep x 20-sub-band chip telemetry, and
generates 2D focal/planet/sky-coupling maps for all 98 stars and 8 showcases.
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

from optics_4qpm_core import (
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
    solve_polychromatic_mefs_fixed_contrast,
    solve_polychromatic_mefs_max_snr,
    solve_polychromatic_mefs_naive,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
THREEWAY_OUT = Path(__file__).resolve().parent.parent / "hwo_broadband_3way" / "output"
THREEWAY_SURVEY_JSON = THREEWAY_OUT / "survey_3way_r500.json"

STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE3_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"
STAGE3_JSON = OUT_DIR / "stage3_4qpm_dm_summary.json"
OUT_JSON = OUT_DIR / "survey_4qpm_3way_r500.json"
OUT_CSV = OUT_DIR / "survey_4qpm_3way_r500.csv"
OUT_ALL98_NPZ = OUT_DIR / "all98_4qpm_maps.npz"
OUT_SHOWCASE_NPZ = OUT_DIR / "showcase_4qpm_maps.npz"

DARK_SPECS: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-5", 1.0e-5),
    ("1e-4", 1.0e-4),
    ("1e-3", 1.0e-3),
)

# 8 deep-dive showcase stars spanning inner-to-wide & Tier A/B (identical to CIRC deck)
SHOWCASE_TICS: tuple[int, ...] = (
    166646191,  # Lalande 21185 (0.98 l/D, B)
    311063391,  # V538 Aurigae (0.99 l/D, B)
    213041474,  # HD 32147 (1.07 l/D, B)
    101641846,  # 61 UMa (1.44 l/D, A)
    259237827,  # Alsafi (2.02 l/D, A)
    38511251,   # Rana (3.33 l/D, A)
    471011144,  # Toliman (9.39 l/D, B)
    471011145,  # Rigil Kentaurus (16.32 l/D, B)
)
SHOWCASE_BANDS: tuple[int, ...] = (0, 10, 17)  # 1.015, 1.362, 1.672 um
MID_BAND_IDX = 10  # 1.362 um center band for all 98 dossiers

_WSTATE: dict[str, Any] = {}


def _init_worker(
    r_lyot: float,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
    regimes_dm: list[str],
) -> None:
    """Initialize 256x256 4QPM propagator and 20-sub-band MEFS engine per worker."""
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    _WSTATE["prop"] = prop
    _WSTATE["mefs"] = BroadbandMefs4qpmEngine(prop)
    _WSTATE["subbands"] = build_subbands()
    _WSTATE["z1_m"] = float(z1_m)
    _WSTATE["z2_m"] = float(z2_m)
    _WSTATE["rhos_dm"] = rhos_dm
    _WSTATE["a1_all"] = a1_all
    _WSTATE["a2_all"] = a2_all
    _WSTATE["regimes_dm"] = regimes_dm
    _WSTATE["a_zero"] = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)


def _select_dm(rho_p: float) -> tuple[np.ndarray, np.ndarray, float | None, str, bool]:
    """Select Stage-3 Dual-DM shape for separation rho_p [l_1.65/D]."""
    rhos_dm: np.ndarray = _WSTATE["rhos_dm"]
    regs: list[str] = _WSTATE["regimes_dm"]
    if rho_p > 4.2:
        return _WSTATE["a_zero"], _WSTATE["a_zero"], None, "flat_wide", True
    if rho_p < 1.0:
        is_fl = regs[0] == "flat_dm"
        return (
            _WSTATE["a1_all"][0],
            _WSTATE["a2_all"][0],
            float(rhos_dm[0]),
            "clamp_1p0",
            is_fl,
        )
    idx = int(np.argmin(np.abs(rhos_dm - rho_p)))
    is_fl = regs[idx] == "flat_dm"
    return (
        _WSTATE["a1_all"][idx],
        _WSTATE["a2_all"][idx],
        float(rhos_dm[idx]),
        "nearest_grid",
        is_fl,
    )


def _pack_mefs_rec(sol: dict[str, Any]) -> dict[str, float]:
    """Extract compact per-sub-band MEFS metrics."""
    return {
        "eta_p": float(sol["eta_p"]),
        "eta_star": float(sol["eta_star"]),
        "raw_contrast": float(sol["raw_contrast"]),
        "p_rate": float(sol["p_rate"]),
        "star_rate": float(sol["star_rate"]),
        "zodi_rate": float(sol["zodi_rate"]),
        "ez_rate": float(sol["ez_rate"]),
        "dark_rate": float(sol["dark_rate"]),
        "snr_1s_sq": float(sol["snr_1s_sq"]),
        "t_snr10_hr": float(sol["t_10"]) / 3600.0,
        "frac_planet": float(sol["frac_planet"]),
        "frac_star": float(sol["frac_star"]),
        "frac_zodi": float(sol["frac_zodi"]),
        "frac_ez": float(sol["frac_ez"]),
        "frac_dark": float(sol["frac_dark"]),
    }


def _summarize_20(sb_list: list[dict[str, Any]], t_key: str = "t_snr10_hr") -> dict[str, Any]:
    """Summarize 20 sub-bands using exact arithmetic mean t_band_mean_hr."""
    ts = np.array([float(x[t_key]) for x in sb_list], dtype=np.float64)
    return {
        "t_band_mean_hr": float(np.mean(ts)),
        "t_band_med_hr": float(np.median(ts)),
        "t_band_min_hr": float(np.min(ts)),
        "t_band_max_hr": float(np.max(ts)),
        "t_1p65_hr": float(ts[17]),
        "t_1p36_hr": float(ts[10]),
        "med_frac_planet": float(np.median([x["frac_planet"] for x in sb_list])),
        "med_frac_star": float(np.median([x["frac_star"] for x in sb_list])),
        "med_frac_zodi": float(np.median([x["frac_zodi"] for x in sb_list])),
        "med_frac_ez": float(np.median([x["frac_ez"] for x in sb_list])),
        "med_frac_dark": float(np.median([x["frac_dark"] for x in sb_list])),
        "mean_frac_planet": float(np.mean([x["frac_planet"] for x in sb_list])),
        "mean_frac_star": float(np.mean([x["frac_star"] for x in sb_list])),
        "mean_frac_zodi": float(np.mean([x["frac_zodi"] for x in sb_list])),
        "mean_frac_ez": float(np.mean([x["frac_ez"] for x in sb_list])),
        "mean_frac_dark": float(np.mean([x["frac_dark"] for x in sb_list])),
        "subbands": sb_list,
    }


def _compute_4qpm_dm_maps(
    sb: dict[str, Any],
    rho_p: float,
    r_star: float,
    a1: np.ndarray,
    a2: np.ndarray,
    z1_eff: float,
    z2_eff: float,
    w_opt: np.ndarray,
    n_vis: int,
    full_extra: bool,
) -> dict[str, np.ndarray]:
    """Compute 2D focal-plane, planet PSF, and sky-coupling maps along 45 deg."""
    prop: DualDm4qpmPropagator = _WSTATE["prop"]
    mefs: BroadbandMefs4qpmEngine = _WSTATE["mefs"]
    lam_c = float(sb["lam_c"])
    sc = LAM_REF_UM / lam_c
    c45 = 1.0 / math.sqrt(2.0)
    xp_ref = rho_p * c45
    yp_ref = xp_ref
    xp_loc = xp_ref * sc
    yp_loc = yp_ref * sc
    r_star_loc = r_star * sc

    if rho_p <= 4.2:
        c_x = np.linspace(-2.0, 4.5, n_vis)
        c_y = np.linspace(-2.0, 4.5, n_vis)
    else:
        c_x = np.linspace(xp_ref - 3.5, xp_ref + 3.5, n_vis)
        c_y = np.linspace(yp_ref - 3.5, yp_ref + 3.5, n_vis)
    gx_ref, gy_ref = np.meshgrid(c_x, c_y, indexing="ij")
    x_loc_1d = c_x * sc
    y_loc_1d = c_y * sc

    xs_s, ys_s, w_s = disk_quadrature(4, 12, radius=r_star_loc)
    ph_s = 1j * math.pi * (
        xs_s[:, None, None] * prop.uu[None, :, :]
        + ys_s[:, None, None] * prop.vv[None, :, :]
    )
    e_s_b = prop.p_ent[None, :, :] * np.exp(ph_s)

    def _star_fp(a1u: np.ndarray, a2u: np.ndarray, z1u: float, z2u: float) -> np.ndarray:
        e_l, _ = prop.propagate_to_lyot_batch(e_s_b, lam_c, a1u, a2u, z1u, z2u)
        e_f = prop.propagate_to_focal_grid(e_l, x_loc_1d, y_loc_1d)
        return np.sum(w_s[:, None, None] * (np.abs(e_f) ** 2), axis=0) / prop.i_peak_lyot

    im_star_dm = _star_fp(a1, a2, z1_eff, z2_eff)
    ein_p = prop.p_ent * np.exp(1j * math.pi * (xp_loc * prop.uu + yp_loc * prop.vv))
    el_p, _ = prop.propagate_to_lyot(ein_p, lam_c, a1, a2, z1_eff, z2_eff)
    im_planet_dm = (
        np.abs(prop.propagate_to_focal_grid(el_p, x_loc_1d, y_loc_1d)) ** 2
    ) / prop.i_peak_lyot

    g_pup_mat = prop.backprop_slepian_modes(
        mefs.Q_K, mefs.dx_ap, mefs.dy_ap, mefs.sqrt_dA_ap,
        lam_c, lam_c, rho_p, a1, a2, z1_eff, z2_eff,
    )
    wg_conj = prop.w_ent * np.conj(g_pup_mat @ w_opt)
    xs_f = (gx_ref * sc).ravel()
    ys_f = (gy_ref * sc).ravel()
    t_sky = np.empty(len(xs_f), dtype=np.float64)
    for i0 in range(0, len(xs_f), 2048):
        xc = xs_f[i0 : i0 + 2048]
        yc = ys_f[i0 : i0 + 2048]
        ph = 1j * math.pi * (xc[:, None] * prop.u_ent[None, :] + yc[:, None] * prop.v_ent[None, :])
        t_sky[i0 : i0 + 2048] = np.abs(np.exp(ph) @ wg_conj) ** 2

    out: dict[str, np.ndarray] = {
        "cx_ref": c_x.astype(np.float32),
        "cy_ref": c_y.astype(np.float32),
        "im_star_dm": im_star_dm.astype(np.float32),
        "im_planet_dm": im_planet_dm.astype(np.float32),
        "t_sky": t_sky.reshape(n_vis, n_vis).astype(np.float32),
    }
    if full_extra:
        a0 = _WSTATE["a_zero"]
        out["im_star_flat"] = _star_fp(a0, a0, 0.0, 0.0).astype(np.float32)
        ap_n = 101
        ca_vis = np.linspace(-1.5, 1.5, ap_n)
        dxg, dyg = np.meshgrid(ca_vis, ca_vis, indexing="ij")
        amask = (dxg ** 2 + dyg ** 2) <= (1.5 ** 2)
        w_pts = (mefs.Q_K @ w_opt) / mefs.sqrt_dA_ap
        psrc = np.column_stack([mefs.dx_ap, mefs.dy_ap])
        pdst = np.column_stack([dxg[amask], dyg[amask]])
        wre = griddata(psrc, w_pts.real, pdst, method="cubic")
        wim = griddata(psrc, w_pts.imag, pdst, method="cubic")
        bad = ~np.isfinite(wre) | ~np.isfinite(wim)
        if np.any(bad):
            wre[bad] = griddata(psrc, w_pts.real, pdst[bad], method="nearest")
            wim[bad] = griddata(psrc, w_pts.imag, pdst[bad], method="nearest")
        w2d = np.full(amask.shape, np.nan + 0.0j, dtype=np.complex128)
        w2d[amask] = wre + 1j * wim
        out["w_2d"] = w2d
        out["ca_vis"] = ca_vis.astype(np.float32)
    return out


def _process_one_target(
    task: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Run all 20 sub-bands for 4QPM+DM/MEFS and merge cached CIRC & VVC benchmarks."""
    target, ref_3w = task
    mefs: BroadbandMefs4qpmEngine = _WSTATE["mefs"]
    subbands = _WSTATE["subbands"]
    z1_m: float = _WSTATE["z1_m"]
    z2_m: float = _WSTATE["z2_m"]
    a_zero: np.ndarray = _WSTATE["a_zero"]

    tic = int(target["tic_id_num"])
    is_show = tic in SHOWCASE_TICS
    rho_p = float(target["rho_p_ld"])
    r_star = float(target["r_star_ld"])
    a1, a2, dm_rho, dm_mode, is_flat = _select_dm(rho_p)
    z1_eff = 0.0 if is_flat else z1_m
    z2_eff = 0.0 if is_flat else z2_m

    fq_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    fq_fix9: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    fq_naive: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    fq_flat_opt: list[dict[str, float]] = []
    fq_k19: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}
    fq_k37: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}

    maps_mid: dict[str, Any] = {}
    maps_show: dict[str, Any] = {}

    for b, sb in enumerate(subbands):
        sc_4q = mefs.build_subband_scene(sb, rho_p, r_star, a1, a2, z1_eff, z2_eff)
        rates_gl = broadband_target_rates(target, sb["lam_gl"], r_spec=500.0)

        w_mid = None
        for dk, dval in DARK_SPECS:
            so = solve_polychromatic_mefs_max_snr(sc_4q, rates_gl, dval)
            sf = solve_polychromatic_mefs_fixed_contrast(
                sc_4q, rates_gl, dval, target_contrast=1.0e9
            )
            sn = solve_polychromatic_mefs_naive(sc_4q, rates_gl, dval)
            fq_opt[dk].append(_pack_mefs_rec(so))
            fq_fix9[dk].append(_pack_mefs_rec(sf))
            fq_naive[dk].append(_pack_mefs_rec(sn))
            if dk == "1e-4":
                w_mid = so["w"]
            if dk in ("0", "1e-3"):
                fq_k19[dk].append(
                    _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_4q, rates_gl, dval, 19))
                )
                fq_k37[dk].append(
                    _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_4q, rates_gl, dval, 37))
                )

        if is_flat:
            fq_flat_opt.append(fq_opt["1e-4"][-1])
        else:
            sc_fl = mefs.build_subband_scene(
                sb, rho_p, r_star, a_zero, a_zero, 0.0, 0.0, ez_nr=32, ez_na=48
            )
            fq_flat_opt.append(
                _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_fl, rates_gl, 1.0e-4))
            )

        need_mid = b == MID_BAND_IDX
        need_show = is_show and (b in SHOWCASE_BANDS)
        if need_mid or need_show:
            assert w_mid is not None
            n_vis = 141 if need_show else 91
            m4 = _compute_4qpm_dm_maps(
                sb, rho_p, r_star, a1, a2, z1_eff, z2_eff, w_mid, n_vis, need_show
            )
            if need_mid:
                maps_mid = m4
            if need_show:
                maps_show[f"b{b}"] = m4

    fq_blk: dict[str, Any] = {}
    for dk, dval in DARK_SPECS:
        c_sum = _summarize_20(fq_opt[dk])
        cf_sum = _summarize_20(fq_fix9[dk])
        cn_sum = _summarize_20(fq_naive[dk])
        fq_blk[dk] = {
            "dark": float(dval),
            "snr_optimal": c_sum,
            "fixed_1e9": cf_sum,
            "naive": cn_sum,
        }
        if dk == "1e-4":
            fq_blk[dk]["flat_dm"] = _summarize_20(fq_flat_opt)
        if dk in ("0", "1e-3"):
            fq_blk[dk]["k19_snr_optimal"] = _summarize_20(fq_k19[dk])
            fq_blk[dk]["k37_snr_optimal"] = _summarize_20(fq_k37[dk])

    # Strict per-target invariants across all 3 architectures
    cpm_blk = ref_3w["cpm_mefs"]
    vvc_blk = ref_3w["vvc_ifs"]
    prev_q, prev_c, prev_v = -1.0, -1.0, -1.0
    for dk, _ in DARK_SPECS:
        tq = fq_blk[dk]["snr_optimal"]["t_band_mean_hr"]
        tc = cpm_blk[dk]["snr_optimal"]["t_band_mean_hr"]
        tv = vvc_blk[dk]["best"]["t_band_mean_hr"]
        if tq < prev_q - 1e-12 or tc < prev_c - 1e-12 or tv < prev_v - 1e-12:
            raise AssertionError(f"Non-monotonic dark scaling on {target['hostname']}")
        prev_q, prev_c, prev_v = tq, tc, tv
        for rec in fq_blk[dk]["snr_optimal"]["subbands"]:
            fsum = (
                rec["frac_planet"] + rec["frac_star"] + rec["frac_zodi"]
                + rec["frac_ez"] + rec["frac_dark"]
            )
            if abs(fsum - 1.0) >= 1.0e-8:
                raise AssertionError(f"Variance sum err {fsum} on {target['hostname']}")

    return {
        "tic_id": target["tic_id"],
        "tic_id_num": tic,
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
        "dm_is_flat": bool(is_flat),
        "fqpm_dm_mefs": fq_blk,
        "fqpm_analytic_mefs": ref_3w["fqpm_mefs"],
        "cpm_mefs": cpm_blk,
        "vvc_ifs": vvc_blk,
        "_maps_mid": maps_mid,
        "_maps_show": maps_show,
    }


def _aggregate_tier(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute quantile tables and speedups under strict R=500 band-avg metric."""
    def _q(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "q75": float(np.quantile(arr, 0.75)),
            "max": float(np.max(arr)),
            "total": float(np.sum(arr)),
        }

    out: dict[str, Any] = {"n_targets": len(entries)}
    for dk, _ in DARK_SPECS:
        t_4q = np.array([e["fqpm_dm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for e in entries])
        t_4q_165 = np.array([e["fqpm_dm_mefs"][dk]["snr_optimal"]["t_1p65_hr"] for e in entries])
        t_cpm = np.array([e["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for e in entries])
        t_vvc = np.array([e["vvc_ifs"][dk]["best"]["t_band_mean_hr"] for e in entries])
        t_vvc4 = np.array([e["vvc_ifs"][dk]["VVC4"]["t_band_mean_hr"] for e in entries])
        t_vvc6 = np.array([e["vvc_ifs"][dk]["VVC6"]["t_band_mean_hr"] for e in entries])

        y_4q = {str(cap): int(np.sum(t_4q <= cap)) for cap in (10, 100, 1000, 10000)}
        y_cpm = {str(cap): int(np.sum(t_cpm <= cap)) for cap in (10, 100, 1000, 10000)}
        y_vvc = {str(cap): int(np.sum(t_vvc <= cap)) for cap in (10, 100, 1000, 10000)}

        out[dk] = {
            "fqpm_dm_band_avg": _q(t_4q),
            "fqpm_dm_1p65": _q(t_4q_165),
            "cpm_band_avg": _q(t_cpm),
            "best_vvc_band_avg": _q(t_vvc),
            "vvc4_band_avg": _q(t_vvc4),
            "vvc6_band_avg": _q(t_vvc6),
            "speedups": {
                "fqpm_dm_vs_best_vvc": _q(t_vvc / t_4q),
                "fqpm_dm_vs_cpm": _q(t_cpm / t_4q),
                "cpm_vs_best_vvc": _q(t_vvc / t_cpm),
            },
            "yield_counts": {
                "fqpm_dm_band_avg": y_4q,
                "cpm_band_avg": y_cpm,
                "best_vvc_band_avg": y_vvc,
            },
        }
    return out


def _compute_stage4_grid(
    r_lyot: float,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
    s3_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Stage-4 chip grid (eta_p, fixed-1e9, poly/mono, K_PL) across 16 seps."""
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    mefs = BroadbandMefs4qpmEngine(prop)
    subbands = build_subbands()
    inner = [t for t in cat_targets if float(t["rho_p_ld"]) <= 4.2]

    grid_rows: list[dict[str, Any]] = []
    for ir, rho_k in enumerate(rhos_dm):
        nearest = sorted(inner, key=lambda t: abs(float(t["rho_p_ld"]) - float(rho_k)))[:5]
        canon = {"rho_p_ld": float(rho_k)}
        for k in (
            "hmag", "st_teff", "r_star_ld", "f_star_eps", "f_planet_eps",
            "i_zodi_ld2_eps", "i_ez3z_ld2_eps",
        ):
            canon[k] = float(np.median([float(t[k]) for t in nearest]))

        is_fl = s3_rows[ir]["regime"] == "flat_dm"
        z1_u = 0.0 if is_fl else z1_m
        z2_u = 0.0 if is_fl else z2_m

        sb_rows: list[dict[str, float]] = []
        for sb in subbands:
            sc = mefs.build_subband_scene(
                sb, float(rho_k), float(canon["r_star_ld"]),
                a1_all[ir], a2_all[ir], z1_u, z2_u, ez_nr=32, ez_na=48,
            )
            rates = broadband_target_rates(canon, sb["lam_gl"], r_spec=500.0)
            so = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4)
            sf = solve_polychromatic_mefs_fixed_contrast(sc, rates, 1.0e-4, 1.0e9)
            s19 = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4, k_modes=19)
            s37 = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4, k_modes=37)
            sc_m = {
                "w_gl": np.array([1.0], dtype=np.float64),
                "e_p_gl": sc["e_p_gl"][2:3],
                "C_star_gl": sc["C_star_gl"][2:3],
                "C_zodi_gl": sc["C_zodi_gl"][2:3],
                "C_ez_gl": sc["C_ez_gl"][2:3],
            }
            rm = broadband_target_rates(canon, np.array([sb["lam_c"]]), r_spec=500.0)
            sm = solve_polychromatic_mefs_max_snr(sc_m, rm, 1.0e-4)
            sb_rows.append(
                {
                    "lam_c_um": float(sb["lam_c"]),
                    "eta_p_opt": float(so["eta_p"]),
                    "eta_p_fix9": float(sf["eta_p"]),
                    "t10_opt_hr": float(so["t_10"]) / 3600.0,
                    "t10_mono_hr": float(sm["t_10"]) / 3600.0,
                    "poly_mono_ratio": float(so["t_10"] / sm["t_10"]),
                    "k19_ratio": float(s19["t_10"] / so["t_10"]),
                    "k37_ratio": float(s37["t_10"] / so["t_10"]),
                }
            )
        grid_rows.append(
            {
                "rho_ref_ld": float(rho_k),
                "flat_dm_speedup_s3": s3_rows[ir]["t_avg_speedup_vs_flat"],
                "subbands": sb_rows,
            }
        )
    return {"grid": grid_rows}


def main() -> None:
    """Execute unified 98-star 4QPM+DM/MEFS survey and merge CIRC & VVC baselines."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    d3 = np.load(STAGE3_NPZ)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        targets = json.load(fp)["targets"]
    with THREEWAY_SURVEY_JSON.open("r", encoding="utf-8") as fp:
        ref_survey = json.load(fp)
    ref_by_tic = {int(t["tic_id_num"]): t for t in ref_survey["targets"]}

    r_lyot = float(s1["selected_design"]["r_lyot"])
    z1_m = float(d3["z1_m"])
    z2_m = float(d3["z2_m"])
    rhos_dm = d3["rhos_ref_ld"].astype(np.float64)
    a1_all = d3["a1_all_um"].astype(np.float64)
    a2_all = d3["a2_all_um"].astype(np.float64)
    regimes_dm = [r["regime"] for r in s3["separations"]]

    tasks = [
        (tgt, ref_by_tic[int(tgt["tic_id_num"])])
        for tgt in sorted(targets, key=lambda t: -float(t["rho_p_ld"]))
    ]
    print(f"1. Running 4QPM+DM/MEFS 20-sub-band survey on {len(tasks)} targets (98 workers)...")
    with ProcessPoolExecutor(
        max_workers=98,
        initializer=_init_worker,
        initargs=(r_lyot, z1_m, z2_m, rhos_dm, a1_all, a2_all, regimes_dm),
    ) as ex:
        raw_res = list(ex.map(_process_one_target, tasks))

    all98_arrs: dict[str, np.ndarray] = {}
    show_arrs: dict[str, np.ndarray] = {}
    clean_res: list[dict[str, Any]] = []

    for rec in raw_res:
        tic = int(rec["tic_id_num"])
        m_mid = rec.pop("_maps_mid")
        m_show = rec.pop("_maps_show")
        clean_res.append(rec)

        p98 = f"tic_{tic}"
        all98_arrs[f"{p98}_4qpm_cx"] = m_mid["cx_ref"]
        all98_arrs[f"{p98}_4qpm_cy"] = m_mid["cy_ref"]
        all98_arrs[f"{p98}_4qpm_star"] = m_mid["im_star_dm"]
        all98_arrs[f"{p98}_4qpm_planet"] = m_mid["im_planet_dm"]
        all98_arrs[f"{p98}_4qpm_tsky"] = m_mid["t_sky"]

        for b_tag, bnd in m_show.items():
            ps = f"tic_{tic}_{b_tag}"
            for key, arr in bnd.items():
                show_arrs[f"{ps}_4qpm_{key}"] = arr

    clean_res.sort(key=lambda r: r["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])

    print("2. Saving 98-star & 8-showcase 4QPM 2D NPZ archives...")
    np.savez_compressed(OUT_ALL98_NPZ, **all98_arrs)
    np.savez_compressed(OUT_SHOWCASE_NPZ, **show_arrs)

    print("3. Computing Stage-4 chip grid telemetry across 16 separations...")
    stage4_grid = _compute_stage4_grid(
        r_lyot, z1_m, z2_m, rhos_dm, a1_all, a2_all, s3["separations"]
    )

    tier_a = [e for e in clean_res if e["target_group"] == "A"]
    tier_b = [e for e in clean_res if e["target_group"] == "B"]
    aggregate = {
        "AB": _aggregate_tier(clean_res),
        "A": _aggregate_tier(tier_a),
        "B": _aggregate_tier(tier_b),
    }

    print("\n   === R=500 Full-Band Average Summary (98 Tiers A+B) ===")
    for dk, _ in DARK_SPECS:
        ab = aggregate["AB"][dk]
        print(
            f"   d={dk:<4s} | 4QPM+DM={ab['fqpm_dm_band_avg']['median']:7.1f}h "
            f"| CIRC={ab['cpm_band_avg']['median']:7.1f}h "
            f"| VVC={ab['best_vvc_band_avg']['median']:8.1f}h "
            f"| Spd(4Q/VVC)={ab['speedups']['fqpm_dm_vs_best_vvc']['median']:5.2f}x "
            f"| Spd(4Q/CIRC)={ab['speedups']['fqpm_dm_vs_cpm']['median']:4.2f}x "
            f"| Y<=100h: {ab['yield_counts']['fqpm_dm_band_avg']['100']}/"
            f"{ab['yield_counts']['cpm_band_avg']['100']}/"
            f"{ab['yield_counts']['best_vvc_band_avg']['100']}"
        )

    subbands = build_subbands()
    payload = {
        "metric": "R=500 full-band (1.0-1.8 um) arithmetic mean t_SNR=10 across 20 subbands",
        "primary_architecture": "Ideal Achromatic pi-step 4QPM + Dual 32x32 DMs + 20-sub-band MEFS",
        "r_lyot": r_lyot,
        "z1_m": z1_m,
        "z2_m": z2_m,
        "n_targets": len(clean_res),
        "subbands": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sb.items()}
            for sb in subbands
        ],
        "aggregate": aggregate,
        "stage4": stage4_grid,
        "targets": clean_res,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "rank", "tic_id_num", "hostname", "target_group", "hmag", "rho_p_ld",
            "dm_mode", "fqpm_dm_avg_d1e4_hr", "cpm_avg_d1e4_hr", "vvc_avg_d1e4_hr",
            "best_vvc_ch_d1e4", "fqpm_dm_avg_d1e3_hr", "cpm_avg_d1e3_hr", "vvc_avg_d1e3_hr",
            "fqpm_vs_vvc_d1e4", "fqpm_vs_vvc_d1e3", "fqpm_vs_cpm_d1e4",
        ])
        for rk, r in enumerate(clean_res, start=1):
            q4 = r["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
            c4 = r["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
            v4 = r["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
            q3 = r["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
            c3 = r["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
            v3 = r["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
            writer.writerow([
                rk, r["tic_id_num"], r["hostname"], r["target_group"],
                f"{r['hmag']:.2f}", f"{r['rho_p_ld']:.4f}", r["dm_mode"],
                f"{q4:.4f}", f"{c4:.4f}", f"{v4:.4f}",
                r["vvc_ifs"]["1e-4"]["best_charge"],
                f"{q3:.4f}", f"{c3:.4f}", f"{v3:.4f}",
                f"{v4/q4:.4f}", f"{v3/q3:.4f}", f"{c4/q4:.4f}",
            ])

    print(
        f"Saved {OUT_JSON}, {OUT_CSV}, {OUT_ALL98_NPZ}, {OUT_SHOWCASE_NPZ} "
        f"in {time.perf_counter() - t0:.2f} s."
    )


if __name__ == "__main__":
    main()
