#!/usr/bin/env python3
"""Run unified 98-star HWO Tiers A+B 3-way broadband survey (1.0 - 1.8 um, R=500).

Evaluates ALL three architectures under identical catalog, Planck SED, 3-zodi
exozodi, local zodi, and R=500 full-band average t_SNR=10 assumptions across all
98 Tiers A+B targets, 20 constant-R sub-bands, and dark currents d in
{0, 1e-5, 1e-4, 1e-3} e-/pix/s:
  1. CIRC/MEFS (re-optimized SiO2 CPM + Dual 32x32 DMs + 20-sub-band MEFS)
  2. Ideal Achromatic 4QPM/MEFS (evaluated across 20 sub-bands)
  3. Ideal Achromatic VVC4 & VVC6 + IFS (evaluated across 20 sub-bands)

Also generates:
  - Compact 2D focal, sky-coupling, and 45x45 VVC IFS maps at 1.362 um (b=10)
    for ALL 98 targets (`output/all98_maps.npz`, float32).
  - High-resolution multi-band 2D/IFS maps for 8 showcase targets at
    b in {0, 10, 17} (`output/showcase_deep_maps.npz`).
  - Stage-4 chip decoherence & finite-mode lantern telemetry across 16 seps.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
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

import numpy as np
from scipy.interpolate import griddata

BASELINE_DIR = Path("/home/guyon/src/MEFS/simulations/hwo_mefs_vs_vvc")
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from coronagraph_models import (  # noqa: E402
    FqpmSlepianEngine,
    FqpmWideEngine,
    VvcIfsEngine,
    solve_ifs_snr,
    solve_mefs_fixed_contrast,
    solve_mefs_max_snr,
    solve_mefs_naive,
)
from optics_core import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
    eval_polychromatic_mode_metrics,
    solve_polychromatic_mefs_fixed_contrast,
    solve_polychromatic_mefs_max_snr,
    solve_polychromatic_mefs_naive,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_fpm_bandavg.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
STAGE3_JSON = OUT_DIR / "stage3_dm_summary.json"
OUT_JSON = OUT_DIR / "survey_3way_r500.json"
OUT_CSV = OUT_DIR / "survey_3way_r500.csv"
OUT_ALL98_NPZ = OUT_DIR / "all98_maps.npz"
OUT_SHOWCASE_NPZ = OUT_DIR / "showcase_deep_maps.npz"

DARK_SPECS: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-5", 1.0e-5),
    ("1e-4", 1.0e-4),
    ("1e-3", 1.0e-3),
)

# 8 deep-dive showcase stars spanning inner-to-wide & Tier A/B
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


def _init_wide_worker() -> None:
    """Initialize FqpmWideEngine once per wide-subband worker."""
    _WSTATE["fqpm_wide"] = FqpmWideEngine()


def _compute_wide_subband(
    task: tuple[
        int, int, float, float, float, float,
        float, float, float, float, bool, bool,
    ],
) -> tuple[int, int, dict[str, Any]]:
    """Compute 4QPM_wide + shifted VVC4/6 scenes & maps for one (star, subband)."""
    (
        tic, b, rho_p, lam_c, rho_loc, r_star_loc,
        f_s_c, f_p_c, i_z_c, i_e_c, need_mid, need_show,
    ) = task
    fq_eng: FqpmWideEngine = _WSTATE["fqpm_wide"]
    sc_4q = fq_eng.build_scene_matrices(rho_p=rho_loc, r_star=r_star_loc)

    fqpm_b: dict[str, dict[str, float]] = {}
    w_4q_mid = None
    for dk, dval in DARK_SPECS:
        s4 = solve_mefs_max_snr(
            sc_4q["e_p"], sc_4q["C_star"], sc_4q["C_zodi"], sc_4q["C_ez"],
            f_s_c, f_p_c, i_z_c, i_e_c, dval,
        )
        fqpm_b[dk] = _pack_mefs_rec(s4)
        if dk == "1e-4":
            w_4q_mid = s4["w"]

    vvc_b: dict[int, dict[str, dict[str, float]]] = {4: {}, 6: {}}
    vvc_scenes: dict[int, dict[str, np.ndarray]] = {}
    shift_x = float(VvcIfsEngine.recommended_shift_x(rho_loc))
    for ch in (4, 6):
        eng_v = VvcIfsEngine(
            charge=ch,
            R_L=1.0,
            Nmax=148,
            nr_lyot=96,
            shift_x=shift_x,
            shift_y=0.0,
            build_exozodi_bank=False,
        )
        sc_v = eng_v.build_scene_lenslets(rho_loc, r_star_loc, use_bank=True)
        vvc_scenes[ch] = sc_v
        for dk, dval in DARK_SPECS:
            sv = solve_ifs_snr(
                sc_v["P_unit"], sc_v["S_unit"], sc_v["Z_unit"], sc_v["EZ_unit"],
                f_s_c, f_p_c, i_z_c, i_e_c, dval,
            )
            vvc_b[ch][dk] = _pack_vvc_rec(sv, ch)

    maps_b: dict[str, Any] | None = None
    if need_mid or need_show:
        assert w_4q_mid is not None
        n_vis = 141 if need_show else 91
        m4 = _compute_4qpm_maps(fq_eng, sc_4q, w_4q_mid, lam_c, rho_p, n_vis)
        v4_s, v6_s = vvc_scenes[4], vvc_scenes[6]
        sx32 = np.float32(shift_x)
        maps_b = {
            "fqpm": m4,
            "vvc4_P": v4_s["P_unit"].astype(np.float32),
            "vvc4_S": v4_s["S_unit"].astype(np.float32),
            "vvc4_Z": v4_s["Z_unit"].astype(np.float32),
            "vvc4_EZ": v4_s["EZ_unit"].astype(np.float32),
            "vvc4_shift_x": sx32,
            "vvc6_P": v6_s["P_unit"].astype(np.float32),
            "vvc6_S": v6_s["S_unit"].astype(np.float32),
            "vvc6_Z": v6_s["Z_unit"].astype(np.float32),
            "vvc6_EZ": v6_s["EZ_unit"].astype(np.float32),
            "vvc6_shift_x": sx32,
        }
    return tic, b, {"fqpm": fqpm_b, "vvc4": vvc_b[4], "vvc6": vvc_b[6], "maps": maps_b}


def _init_worker(
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
    wide_cache: dict[tuple[int, int], dict[str, Any]],
) -> None:
    """Initialize CIRC/MEFS, 4QPM/MEFS, and VVC4/6+IFS engines per worker."""
    prop = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    _WSTATE["prop"] = prop
    _WSTATE["cpm_mefs"] = BroadbandMefsEngine(prop)
    _WSTATE["subbands"] = build_subbands()
    _WSTATE["z1_m"] = float(z1_m)
    _WSTATE["z2_m"] = float(z2_m)
    _WSTATE["rhos_dm"] = rhos_dm
    _WSTATE["a1_all"] = a1_all
    _WSTATE["a2_all"] = a2_all
    _WSTATE["a_zero"] = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    _WSTATE["fqpm_slep"] = FqpmSlepianEngine()
    _WSTATE["vvc_unshifted"] = {
        4: VvcIfsEngine(charge=4, R_L=1.0, Nmax=76, build_exozodi_bank=True),
        6: VvcIfsEngine(charge=6, R_L=1.0, Nmax=76, build_exozodi_bank=True),
    }
    _WSTATE["wide_cache"] = wide_cache


def _select_dm(rho_p: float) -> tuple[np.ndarray, np.ndarray, float | None, str]:
    """Select Stage-3 Dual-DM shape for separation rho_p [l_1.65/D]."""
    rhos_dm: np.ndarray = _WSTATE["rhos_dm"]
    if rho_p > 4.2:
        return _WSTATE["a_zero"], _WSTATE["a_zero"], None, "flat_wide"
    if rho_p < 1.0:
        return _WSTATE["a1_all"][0], _WSTATE["a2_all"][0], float(rhos_dm[0]), "clamp_1p0"
    idx = int(np.argmin(np.abs(rhos_dm - rho_p)))
    return (
        _WSTATE["a1_all"][idx],
        _WSTATE["a2_all"][idx],
        float(rhos_dm[idx]),
        "nearest_grid",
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


def _pack_vvc_rec(sol: dict[str, Any], charge: int) -> dict[str, float]:
    """Extract compact per-sub-band VVC+IFS metrics."""
    return {
        "charge": int(charge),
        "eta_p_fov": float(sol["eta_p_fov"]),
        "eta_star_fov": float(sol["eta_star_fov"]),
        "raw_contrast": float(sol["eta_p_fov"]) / max(float(sol["eta_star_fov"]), 1.0e-300),
        "n_eff_lenslets": float(sol["n_eff_lenslets"]),
        "n_eff_pixels": float(sol["n_eff_pixels"]),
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


def _compute_cpm_maps(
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
    """Compute 2D focal-plane and sky-coupling maps for CIRC/MEFS in one sub-band."""
    prop: DualDmCpmPropagator = _WSTATE["prop"]
    mefs: BroadbandMefsEngine = _WSTATE["cpm_mefs"]
    lam_c = float(sb["lam_c"])
    sc = LAM_REF_UM / lam_c
    rho_loc = rho_p * sc
    r_star_loc = r_star * sc

    if rho_p <= 4.2:
        c_x = np.linspace(-2.5, 5.5, n_vis)
        c_y = np.linspace(-3.5, 3.5, n_vis)
    else:
        c_x = np.linspace(rho_p - 3.5, rho_p + 3.5, n_vis)
        c_y = np.linspace(-3.5, 3.5, n_vis)
    gx_ref, gy_ref = np.meshgrid(c_x, c_y, indexing="ij")
    x_loc_1d = c_x * sc
    y_loc_1d = c_y * sc

    xs_s, ys_s, w_s = disk_quadrature(4, 12, radius=r_star_loc)

    def _star_fp(a1u, a2u, z1u, z2u):
        im = np.zeros((n_vis, n_vis), dtype=np.float64)
        for sx, sy, sw in zip(xs_s, ys_s, w_s):
            ein = prop.p_ent * np.exp(1j * math.pi * (sx * prop.uu + sy * prop.vv))
            el, _ = prop.propagate_to_lyot(ein, lam_c, a1u, a2u, z1u, z2u)
            ef = prop.propagate_to_focal_grid(el, x_loc_1d, y_loc_1d)
            im += float(sw) * (np.abs(ef) ** 2) / prop.i_peak_lyot
        return im

    im_star_dm = _star_fp(a1, a2, z1_eff, z2_eff)
    ein_p = prop.p_ent * np.exp(1j * math.pi * rho_loc * prop.uu)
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

    out = {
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


def _compute_4qpm_maps(
    eng: FqpmSlepianEngine | FqpmWideEngine,
    scene: dict[str, Any],
    w_opt: np.ndarray,
    lam_c: float,
    rho_p: float,
    n_vis: int,
) -> dict[str, np.ndarray]:
    """Compute 2D focal-plane and sky-coupling maps for 4QPM/MEFS in one sub-band."""
    sc = LAM_REF_UM / lam_c
    xp = float(scene["xp"])
    yp = float(scene["yp"])
    r_star_loc = float(scene["r_star"])
    xp_ref = rho_p / math.sqrt(2.0)

    if rho_p <= 4.2:
        c_x = np.linspace(-2.5, 5.0, n_vis)
        c_y = np.linspace(-2.5, 5.0, n_vis)
    else:
        c_x = np.linspace(xp_ref - 3.5, xp_ref + 3.5, n_vis)
        c_y = np.linspace(xp_ref - 3.5, xp_ref + 3.5, n_vis)
    gx, gy = np.meshgrid(c_x * sc, c_y * sc, indexing="ij")
    xs_v, ys_v = gx.ravel(), gy.ravel()

    # Star SVD Lyot modes + planet Lyot field
    xs_s, ys_s, w_s = disk_quadrature(6, 16, radius=r_star_loc)
    d_star = min(
        getattr(eng, "max_deg", getattr(eng, "max_deg_star", 28)),
        max(14, int(math.ceil(4.5 * math.pi * max(r_star_loc, 0.01))) + 8),
    )
    f_star_l = eng.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=d_star)
    s_mat = (eng.sqrt_wp[:, None] * f_star_l) * np.sqrt(w_s)[None, :]
    u_l, sv, _ = np.linalg.svd(s_mat, full_matrices=False)
    keep = sv > (1.0e-12 * sv[0])
    f_s_modes = u_l[:, keep] / eng.sqrt_wp[:, None]
    sv_k = sv[keep]

    i_pk = math.pi / 4.0  # Unocculted Airy peak in Fourier norm

    def _eval_fp(u_q, v_q, w_q, cols):
        wf = (math.sqrt(math.pi) / 2.0) * (w_q[:, None] * cols)
        out = np.empty((len(xs_v), cols.shape[1]), dtype=np.complex128)
        chk = 512 if len(u_q) > 20000 else 2048
        for i0 in range(0, len(xs_v), chk):
            xc = xs_v[i0 : i0 + chk]
            yc = ys_v[i0 : i0 + chk]
            ph = -1j * math.pi * (xc[:, None] * u_q[None, :] + yc[:, None] * v_q[None, :])
            out[i0 : i0 + chk] = np.exp(ph) @ wf
        return out

    fp_star = _eval_fp(eng.u_p, eng.v_p, eng.w_p, f_s_modes)
    im_star = (
        np.sum((sv_k[None, :] ** 2) * (np.abs(fp_star) ** 2), axis=1).reshape(n_vis, n_vis)
        / i_pk
    )

    if isinstance(eng, FqpmWideEngine):
        f_p = eng.fqpm_lyot_field_fft(xp, yp)
        fp_p = _eval_fp(eng.u_pix, eng.v_pix, eng.w_pix, f_p[:, None])
    else:
        f_p = eng.fqpm_lyot_field_exact(xp, yp)
        fp_p = _eval_fp(eng.u_p, eng.v_p, eng.w_p, f_p[:, None])
    im_planet = ((np.abs(fp_p[:, 0]) ** 2).reshape(n_vis, n_vis)) / i_pk

    t_sky = eng.eval_sky_coupling_pts(xs_v, ys_v, scene["G_pup"] @ w_opt).reshape(n_vis, n_vis)
    return {
        "cx_ref": c_x.astype(np.float32),
        "cy_ref": c_y.astype(np.float32),
        "im_star": im_star.astype(np.float32),
        "im_planet": im_planet.astype(np.float32),
        "t_sky": t_sky.astype(np.float32),
    }


def _process_one_target(target: dict[str, Any]) -> dict[str, Any]:
    """Run all 20 sub-bands across CIRC/MEFS, 4QPM/MEFS, and VVC4/6+IFS."""
    mefs_cpm: BroadbandMefsEngine = _WSTATE["cpm_mefs"]
    subbands = _WSTATE["subbands"]
    z1_m: float = _WSTATE["z1_m"]
    z2_m: float = _WSTATE["z2_m"]
    a_zero: np.ndarray = _WSTATE["a_zero"]

    tic = int(target["tic_id_num"])
    is_show = tic in SHOWCASE_TICS
    rho_p = float(target["rho_p_ld"])
    r_star = float(target["r_star_ld"])
    a1, a2, dm_rho, dm_mode = _select_dm(rho_p)
    z1_eff = 0.0 if dm_mode == "flat_wide" else z1_m
    z2_eff = 0.0 if dm_mode == "flat_wide" else z2_m

    # Storage dictionaries keyed by dark floor
    cpm_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    cpm_fix9: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    cpm_naive: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    cpm_flat_opt: list[dict[str, float]] = []
    cpm_k19: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}
    cpm_k37: dict[str, list[dict[str, float]]] = {dk: [] for dk in ("0", "1e-3")}

    fqpm_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    vvc4_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}
    vvc6_opt: dict[str, list[dict[str, float]]] = {dk: [] for dk, _ in DARK_SPECS}

    maps_mid: dict[str, Any] = {}
    maps_show: dict[str, Any] = {}

    fqpm_slep: FqpmSlepianEngine = _WSTATE["fqpm_slep"]
    vvc_unsh: dict[int, VvcIfsEngine] = _WSTATE["vvc_unshifted"]
    wide_cache: dict[tuple[int, int], dict[str, Any]] = _WSTATE["wide_cache"]

    for b, sb in enumerate(subbands):
        lam_c = float(sb["lam_c"])
        sc_lam = LAM_REF_UM / lam_c
        rho_loc = rho_p * sc_lam
        r_star_loc = r_star * sc_lam

        # 1. CIRC/MEFS (5-pt GL polychromatic)
        sc_cpm = mefs_cpm.build_subband_scene(
            sb, rho_p, r_star, a1, a2, z1_eff, z2_eff
        )
        rates_gl = broadband_target_rates(target, sb["lam_gl"], r_spec=500.0)
        rates_c = broadband_target_rates(target, lam_c, r_spec=500.0)
        f_s_c = float(rates_c["f_star"])
        f_p_c = float(rates_c["f_p"])
        i_z_c = float(rates_c["i_zodi"])
        i_e_c = float(rates_c["i_ez3z"])

        w_cpm_mid = None
        for dk, dval in DARK_SPECS:
            so = solve_polychromatic_mefs_max_snr(sc_cpm, rates_gl, dval)
            sf = solve_polychromatic_mefs_fixed_contrast(
                sc_cpm, rates_gl, dval, target_contrast=1.0e9
            )
            sn = solve_polychromatic_mefs_naive(sc_cpm, rates_gl, dval)
            cpm_opt[dk].append(_pack_mefs_rec(so))
            cpm_fix9[dk].append(_pack_mefs_rec(sf))
            cpm_naive[dk].append(_pack_mefs_rec(sn))
            if dk == "1e-4":
                w_cpm_mid = so["w"]
            if dk in ("0", "1e-3"):
                cpm_k19[dk].append(
                    _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_cpm, rates_gl, dval, 19))
                )
                cpm_k37[dk].append(
                    _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_cpm, rates_gl, dval, 37))
                )

        # Flat-DM CIRC comparison for Stage-4 speedup telemetry at d=1e-4
        if dm_mode == "flat_wide":
            cpm_flat_opt.append(cpm_opt["1e-4"][-1])
        else:
            sc_fl = mefs_cpm.build_subband_scene(
                sb, rho_p, r_star, a_zero, a_zero, 0.0, 0.0, ez_nr=32, ez_na=48
            )
            cpm_flat_opt.append(
                _pack_mefs_rec(solve_polychromatic_mefs_max_snr(sc_fl, rates_gl, 1.0e-4))
            )

        need_mid = b == MID_BAND_IDX
        need_show = is_show and (b in SHOWCASE_BANDS)
        w_entry = wide_cache.get((tic, b))

        if w_entry is not None:
            for dk, _ in DARK_SPECS:
                fqpm_opt[dk].append(w_entry["fqpm"][dk])
                vvc4_opt[dk].append(w_entry["vvc4"][dk])
                vvc6_opt[dk].append(w_entry["vvc6"][dk])
            if need_mid or need_show:
                n_vis = 141 if need_show else 91
                assert w_cpm_mid is not None
                mc = _compute_cpm_maps(
                    sb, rho_p, r_star, a1, a2, z1_eff, z2_eff, w_cpm_mid, n_vis, need_show
                )
                wm = w_entry["maps"]
                assert wm is not None
                bundle = {
                    "cpm": mc,
                    "fqpm": wm["fqpm"],
                    "vvc4_P": wm["vvc4_P"],
                    "vvc4_S": wm["vvc4_S"],
                    "vvc4_Z": wm["vvc4_Z"],
                    "vvc4_EZ": wm["vvc4_EZ"],
                    "vvc4_shift_x": wm["vvc4_shift_x"],
                    "vvc6_P": wm["vvc6_P"],
                    "vvc6_S": wm["vvc6_S"],
                    "vvc6_Z": wm["vvc6_Z"],
                    "vvc6_EZ": wm["vvc6_EZ"],
                    "vvc6_shift_x": wm["vvc6_shift_x"],
                    "rates": np.array([f_s_c, f_p_c, i_z_c, i_e_c], dtype=np.float64),
                    "lam_c": np.float64(lam_c),
                }
                if need_mid:
                    maps_mid = bundle
                if need_show:
                    maps_show[f"b{b}"] = bundle
            continue

        # 2. Ideal Achromatic 4QPM/MEFS (rho_loc <= 4.2 via fast Slepian engine)
        sc_4q = fqpm_slep.build_scene_matrices(rho_p=rho_loc, r_star=r_star_loc)
        w_4q_mid = None
        for dk, dval in DARK_SPECS:
            s4 = solve_mefs_max_snr(
                sc_4q["e_p"], sc_4q["C_star"], sc_4q["C_zodi"], sc_4q["C_ez"],
                f_s_c, f_p_c, i_z_c, i_e_c, dval,
            )
            fqpm_opt[dk].append(_pack_mefs_rec(s4))
            if dk == "1e-4":
                w_4q_mid = s4["w"]

        # 3. Ideal Achromatic VVC4 & VVC6 + IFS (rho_loc <= 4.2 unshifted bank)
        vvc_scenes: dict[int, dict[str, np.ndarray]] = {}
        vvc_engs: dict[int, VvcIfsEngine] = {}
        for ch, store in ((4, vvc4_opt), (6, vvc6_opt)):
            eng_v = vvc_unsh[ch]
            sc_v = eng_v.build_scene_lenslets(rho_loc, r_star_loc, use_bank=True)
            vvc_scenes[ch] = sc_v
            vvc_engs[ch] = eng_v
            for dk, dval in DARK_SPECS:
                sv = solve_ifs_snr(
                    sc_v["P_unit"], sc_v["S_unit"], sc_v["Z_unit"], sc_v["EZ_unit"],
                    f_s_c, f_p_c, i_z_c, i_e_c, dval,
                )
                store[dk].append(_pack_vvc_rec(sv, ch))

        # Capture 2D maps for b=10 (all 98 stars) and showcase bands
        if need_mid or need_show:
            n_vis = 141 if need_show else 91
            assert w_cpm_mid is not None and w_4q_mid is not None
            mc = _compute_cpm_maps(
                sb, rho_p, r_star, a1, a2, z1_eff, z2_eff, w_cpm_mid, n_vis, need_show
            )
            m4 = _compute_4qpm_maps(fqpm_slep, sc_4q, w_4q_mid, lam_c, rho_p, n_vis)
            v4_s = vvc_scenes[4]
            v6_s = vvc_scenes[6]
            bundle = {
                "cpm": mc,
                "fqpm": m4,
                "vvc4_P": v4_s["P_unit"].astype(np.float32),
                "vvc4_S": v4_s["S_unit"].astype(np.float32),
                "vvc4_Z": v4_s["Z_unit"].astype(np.float32),
                "vvc4_EZ": v4_s["EZ_unit"].astype(np.float32),
                "vvc4_shift_x": np.float32(vvc_engs[4].shift_x),
                "vvc6_P": v6_s["P_unit"].astype(np.float32),
                "vvc6_S": v6_s["S_unit"].astype(np.float32),
                "vvc6_Z": v6_s["Z_unit"].astype(np.float32),
                "vvc6_EZ": v6_s["EZ_unit"].astype(np.float32),
                "vvc6_shift_x": np.float32(vvc_engs[6].shift_x),
                "rates": np.array([f_s_c, f_p_c, i_z_c, i_e_c], dtype=np.float64),
                "lam_c": np.float64(lam_c),
            }
            if need_mid:
                maps_mid = bundle
            if need_show:
                maps_show[f"b{b}"] = bundle

    # Assemble dark-current summaries & determine per-(target, dark) Best VVC
    cpm_blk: dict[str, Any] = {}
    fqpm_blk: dict[str, Any] = {}
    vvc_blk: dict[str, Any] = {}

    for dk, dval in DARK_SPECS:
        c_sum = _summarize_20(cpm_opt[dk])
        cf_sum = _summarize_20(cpm_fix9[dk])
        cn_sum = _summarize_20(cpm_naive[dk])
        fl_sum = _summarize_20(cpm_flat_opt) if dk == "1e-4" else None

        cpm_blk[dk] = {
            "dark": float(dval),
            "snr_optimal": c_sum,
            "fixed_1e9": cf_sum,
            "naive": cn_sum,
        }
        if fl_sum is not None:
            cpm_blk[dk]["flat_dm"] = fl_sum
        if dk in ("0", "1e-3"):
            cpm_blk[dk]["k19_snr_optimal"] = _summarize_20(cpm_k19[dk])
            cpm_blk[dk]["k37_snr_optimal"] = _summarize_20(cpm_k37[dk])

        fqpm_blk[dk] = {"dark": float(dval), "snr_optimal": _summarize_20(fqpm_opt[dk])}

        v4_sum = _summarize_20(vvc4_opt[dk])
        v6_sum = _summarize_20(vvc6_opt[dk])
        if v4_sum["t_band_mean_hr"] <= v6_sum["t_band_mean_hr"]:
            best_ch, best_sum = 4, v4_sum
        else:
            best_ch, best_sum = 6, v6_sum
        vvc_blk[dk] = {
            "dark": float(dval),
            "best_charge": best_ch,
            "best": best_sum,
            "VVC4": v4_sum,
            "VVC6": v6_sum,
        }

    # Verify strict 3-way invariants per target
    prev_c, prev_q, prev_v = -1.0, -1.0, -1.0
    for dk, _ in DARK_SPECS:
        tc = cpm_blk[dk]["snr_optimal"]["t_band_mean_hr"]
        tq = fqpm_blk[dk]["snr_optimal"]["t_band_mean_hr"]
        tv = vvc_blk[dk]["best"]["t_band_mean_hr"]
        if tc < prev_c - 1e-12 or tq < prev_q - 1e-12 or tv < prev_v - 1e-12:
            raise AssertionError(f"Non-monotonic dark scaling on {target['hostname']}")
        prev_c, prev_q, prev_v = tc, tq, tv
        for blk_sb in (
            cpm_blk[dk]["snr_optimal"]["subbands"],
            fqpm_blk[dk]["snr_optimal"]["subbands"],
            vvc_blk[dk]["best"]["subbands"],
        ):
            for rec in blk_sb:
                fsum = (
                    rec["frac_planet"]
                    + rec["frac_star"]
                    + rec["frac_zodi"]
                    + rec["frac_ez"]
                    + rec["frac_dark"]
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
        "cpm_mefs": cpm_blk,
        "fqpm_mefs": fqpm_blk,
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
        t_cpm = np.array([e["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for e in entries])
        t_4qpm = np.array([e["fqpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"] for e in entries])
        t_vvc = np.array([e["vvc_ifs"][dk]["best"]["t_band_mean_hr"] for e in entries])
        t_vvc4 = np.array([e["vvc_ifs"][dk]["VVC4"]["t_band_mean_hr"] for e in entries])
        t_vvc6 = np.array([e["vvc_ifs"][dk]["VVC6"]["t_band_mean_hr"] for e in entries])
        t_165 = np.array([e["cpm_mefs"][dk]["snr_optimal"]["t_1p65_hr"] for e in entries])

        y_cpm = {str(cap): int(np.sum(t_cpm <= cap)) for cap in (10, 100, 1000, 10000)}
        y_4qpm = {str(cap): int(np.sum(t_4qpm <= cap)) for cap in (10, 100, 1000, 10000)}
        y_vvc = {str(cap): int(np.sum(t_vvc <= cap)) for cap in (10, 100, 1000, 10000)}

        out[dk] = {
            "cpm_band_avg": _q(t_cpm),
            "cpm_1p65": _q(t_165),
            "fqpm_band_avg": _q(t_4qpm),
            "best_vvc_band_avg": _q(t_vvc),
            "vvc4_band_avg": _q(t_vvc4),
            "vvc6_band_avg": _q(t_vvc6),
            "speedups": {
                "cpm_vs_best_vvc": _q(t_vvc / t_cpm),
                "fqpm_vs_best_vvc": _q(t_vvc / t_4qpm),
                "cpm_vs_fqpm": _q(t_4qpm / t_cpm),
                "fqpm_vs_cpm": _q(t_cpm / t_4qpm),
            },
            "yield_counts": {
                "cpm_band_avg": y_cpm,
                "fqpm_band_avg": y_4qpm,
                "best_vvc_band_avg": y_vvc,
            },
        }
    return out


def _compute_stage4_grid(
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    rhos_dm: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
) -> dict[str, Any]:
    """Compute Stage-4 chip grid (eta_p, fixed-1e9, poly/mono, K_PL) across 16 seps."""
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    prop = DualDmCpmPropagator(radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96)
    mefs = BroadbandMefsEngine(prop)
    subbands = build_subbands()
    inner = [t for t in cat_targets if float(t["rho_p_ld"]) <= 4.2]

    grid_rows: list[dict[str, Any]] = []
    for ir, rho_k in enumerate(rhos_dm):
        nearest = sorted(inner, key=lambda t: abs(float(t["rho_p_ld"]) - float(rho_k)))[:5]
        canon = {"rho_p_ld": float(rho_k)}
        for k in ("hmag", "st_teff", "r_star_ld", "f_star_eps", "f_planet_eps",
                  "i_zodi_ld2_eps", "i_ez3z_ld2_eps"):
            canon[k] = float(np.median([float(t[k]) for t in nearest]))

        sb_rows: list[dict[str, float]] = []
        for b, sb in enumerate(subbands):
            sc = mefs.build_subband_scene(
                sb, float(rho_k), float(canon["r_star_ld"]),
                a1_all[ir], a2_all[ir], z1_m, z2_m, ez_nr=32, ez_na=48,
            )
            rates = broadband_target_rates(canon, sb["lam_gl"], r_spec=500.0)
            so = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4)
            sf = solve_polychromatic_mefs_fixed_contrast(sc, rates, 1.0e-4, 1.0e9)
            s19 = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4, k_modes=19)
            s37 = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4, k_modes=37)
            # Monochromatic single-wavelength scene at center node (idx 2 of 5 GL nodes)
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
                "flat_dm_speedup_s3": s3["separations"][ir]["t_avg_speedup_vs_flat"],
                "subbands": sb_rows,
            }
        )
    return {"grid": grid_rows}


def main() -> None:
    """Execute unified 98-star 3-way survey across 20 sub-bands and 4 dark levels."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    d3 = np.load(STAGE3_NPZ)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        targets = json.load(fp)["targets"]

    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)
    z1_m = float(d3["z1_m"])
    z2_m = float(d3["z2_m"])
    rhos_dm = d3["rhos_ref_ld"].astype(np.float64)
    a1_all = d3["a1_all_um"].astype(np.float64)
    a2_all = d3["a2_all_um"].astype(np.float64)

    subbands = build_subbands()
    wide_tasks: list[tuple[Any, ...]] = []
    for tgt in targets:
        tic = int(tgt["tic_id_num"])
        rho_p = float(tgt["rho_p_ld"])
        r_star = float(tgt["r_star_ld"])
        is_show = tic in SHOWCASE_TICS
        for b, sb in enumerate(subbands):
            lam_c = float(sb["lam_c"])
            sc_lam = LAM_REF_UM / lam_c
            rho_loc = rho_p * sc_lam
            if rho_loc > 4.2:
                rc = broadband_target_rates(tgt, lam_c, r_spec=500.0)
                wide_tasks.append((
                    tic, b, rho_p, lam_c, rho_loc, r_star * sc_lam,
                    float(rc["f_star"]), float(rc["f_p"]),
                    float(rc["i_zodi"]), float(rc["i_ez3z"]),
                    b == MID_BAND_IDX, is_show and (b in SHOWCASE_BANDS),
                ))

    wide_cache: dict[tuple[int, int], dict[str, Any]] = {}
    if wide_tasks:
        print(
            f"0. Precomputing {len(wide_tasks)} wide (rho_loc>4.2) sub-band scenes "
            f"({len(wide_tasks)} workers)..."
        )
        with ProcessPoolExecutor(
            max_workers=len(wide_tasks), initializer=_init_wide_worker
        ) as ex:
            for tic_w, b_w, rec_w in ex.map(_compute_wide_subband, wide_tasks):
                wide_cache[(tic_w, b_w)] = rec_w

    # Sort descending by rho_p_ld so slow wide-separation stars launch immediately
    tasks = sorted(targets, key=lambda t: -float(t["rho_p_ld"]))
    print(f"1. Running 3-way 20-sub-band survey on {len(tasks)} targets (98 workers)...")
    with ProcessPoolExecutor(
        max_workers=98,
        initializer=_init_worker,
        initargs=(radii, heights, z1_m, z2_m, rhos_dm, a1_all, a2_all, wide_cache),
    ) as ex:
        raw_res = list(ex.map(_process_one_target, tasks))

    # Extract map bundles & clean results list ordered by TIC/CPM band-avg t10
    all98_arrs: dict[str, np.ndarray] = {}
    show_arrs: dict[str, np.ndarray] = {}
    clean_res: list[dict[str, Any]] = []

    for rec in raw_res:
        tic = int(rec["tic_id_num"])
        m_mid = rec.pop("_maps_mid")
        m_show = rec.pop("_maps_show")
        clean_res.append(rec)

        p98 = f"tic_{tic}"
        all98_arrs[f"{p98}_cpm_cx"] = m_mid["cpm"]["cx_ref"]
        all98_arrs[f"{p98}_cpm_cy"] = m_mid["cpm"]["cy_ref"]
        all98_arrs[f"{p98}_cpm_star"] = m_mid["cpm"]["im_star_dm"]
        all98_arrs[f"{p98}_cpm_planet"] = m_mid["cpm"]["im_planet_dm"]
        all98_arrs[f"{p98}_cpm_tsky"] = m_mid["cpm"]["t_sky"]
        all98_arrs[f"{p98}_4qpm_cx"] = m_mid["fqpm"]["cx_ref"]
        all98_arrs[f"{p98}_4qpm_cy"] = m_mid["fqpm"]["cy_ref"]
        all98_arrs[f"{p98}_4qpm_star"] = m_mid["fqpm"]["im_star"]
        all98_arrs[f"{p98}_4qpm_planet"] = m_mid["fqpm"]["im_planet"]
        all98_arrs[f"{p98}_4qpm_tsky"] = m_mid["fqpm"]["t_sky"]
        best_ch = int(rec["vvc_ifs"]["1e-4"]["best_charge"])
        pk = f"vvc{best_ch}"
        all98_arrs[f"{p98}_vvc_charge"] = np.int32(best_ch)
        all98_arrs[f"{p98}_vvc_shift_x"] = m_mid[f"{pk}_shift_x"]
        all98_arrs[f"{p98}_vvc_P"] = m_mid[f"{pk}_P"]
        all98_arrs[f"{p98}_vvc_S"] = m_mid[f"{pk}_S"]
        all98_arrs[f"{p98}_vvc_Z"] = m_mid[f"{pk}_Z"]
        all98_arrs[f"{p98}_vvc_EZ"] = m_mid[f"{pk}_EZ"]
        all98_arrs[f"{p98}_vvc_rates"] = m_mid["rates"]

        for b_tag, bnd in m_show.items():
            ps = f"tic_{tic}_{b_tag}"
            for key, arr in bnd["cpm"].items():
                show_arrs[f"{ps}_cpm_{key}"] = arr
            for key, arr in bnd["fqpm"].items():
                show_arrs[f"{ps}_4qpm_{key}"] = arr
            for key in ("vvc4_P", "vvc4_S", "vvc4_Z", "vvc4_EZ", "vvc4_shift_x",
                        "vvc6_P", "vvc6_S", "vvc6_Z", "vvc6_EZ", "vvc6_shift_x",
                        "rates", "lam_c"):
                show_arrs[f"{ps}_{key}"] = bnd[key]

    clean_res.sort(key=lambda r: r["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])

    print("2. Saving 98-star & 8-showcase 2D/IFS NPZ archives...")
    np.savez_compressed(OUT_ALL98_NPZ, **all98_arrs)
    np.savez_compressed(OUT_SHOWCASE_NPZ, **show_arrs)

    print("3. Computing Stage-4 chip grid telemetry across 16 separations...")
    stage4_grid = _compute_stage4_grid(radii, heights, z1_m, z2_m, rhos_dm, a1_all, a2_all)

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
            f"   d={dk:<4s} | CPM_med={ab['cpm_band_avg']['median']:7.1f}h "
            f"| 4QPM_med={ab['fqpm_band_avg']['median']:7.1f}h "
            f"| VVC_med={ab['best_vvc_band_avg']['median']:8.1f}h "
            f"| Spd(CPM/VVC)={ab['speedups']['cpm_vs_best_vvc']['median']:5.2f}x "
            f"| Y<=100h: {ab['yield_counts']['cpm_band_avg']['100']}/"
            f"{ab['yield_counts']['fqpm_band_avg']['100']}/"
            f"{ab['yield_counts']['best_vvc_band_avg']['100']}"
        )

    subbands = build_subbands()
    payload = {
        "metric": "R=500 full-band (1.0-1.8 um) arithmetic mean t_SNR=10 across 20 subbands",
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
            "dm_mode", "cpm_avg_d1e4_hr", "fqpm_avg_d1e4_hr", "vvc_avg_d1e4_hr",
            "best_vvc_ch_d1e4", "cpm_avg_d1e3_hr", "fqpm_avg_d1e3_hr", "vvc_avg_d1e3_hr",
            "cpm_vs_vvc_d1e4", "cpm_vs_vvc_d1e3", "cpm_vs_fqpm_d1e4",
        ])
        for rk, r in enumerate(clean_res, start=1):
            c4 = r["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
            q4 = r["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
            v4 = r["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
            c3 = r["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
            q3 = r["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
            v3 = r["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
            writer.writerow([
                rk, r["tic_id_num"], r["hostname"], r["target_group"],
                f"{r['hmag']:.2f}", f"{r['rho_p_ld']:.4f}", r["dm_mode"],
                f"{c4:.4f}", f"{q4:.4f}", f"{v4:.4f}",
                r["vvc_ifs"]["1e-4"]["best_charge"],
                f"{c3:.4f}", f"{q3:.4f}", f"{v3:.4f}",
                f"{v4/c4:.4f}", f"{v3/c3:.4f}", f"{q4/c4:.4f}",
            ])

    print(f"Saved {OUT_JSON}, {OUT_CSV}, {OUT_ALL98_NPZ}, {OUT_SHOWCASE_NPZ} in "
          f"{time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
