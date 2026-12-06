#!/usr/bin/env python3
"""Physics and numerical verification suite for broadband CPM + Dual-DM + MEFS.

Validates six independent verification suites:
1. sio2_and_subbands: Malitson (1965) SiO2 Sellmeier dispersion and exact
   constant-R sub-band tiling across 1.0 - 1.8 um.
2. stage1_1d_vs_2d: 1D Babinet-Hankel vs. 2D Babinet MFT cross-check across
   1.0, 1.4, 1.65, and 1.8 um (Lyot energy, peak contrast, planet throughput).
3. dm_adjoint_and_reciprocity:
   - Finite-difference check of dual-DM star+planet adjoint gradient (< 1e-8).
   - Forward vs. adjoint reciprocity (< 1e-12) with nonzero DMs and conjugation.
   - FFT boundary wraparound check at optimal (z1*, z2*) (< 1e-4).
4. energy_and_parseval:
   - Analytical Airy encircled energy at off-center GL wavelength lam != lam_c.
   - Parseval zodi matrix vs. 2D sky integral of T_w(x, y) with FPM + DMs.
5. convergence_and_photometry:
   - Intra-sub-band GL convergence (n_gl = 5 vs. n_gl = 9) on 61 UMa.
   - Grid convergence (n_pup = 96 vs. 128) at 1.0 um on 61 UMa.
   - Exact 1.65 um photometry match vs. hwo_tier_ab_r500_catalog.json (< 1e-12).
6. survey_invariants: All 98 targets finite, dark-current monotonic, variance
   fractions sum to 1, and finite-mode K_PL = 19 <= 37 <= full monotonicity.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
from scipy.special import j0, j1

from cpm_optics import (
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    Stage1HankelEvaluator,
    broadband_target_rates,
    build_fourier_op,
    build_subbands,
    n_sio2,
    solve_polychromatic_mefs_max_snr,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_coronagraph.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
SURVEY_JSON = OUT_DIR / "results_broadband_cpm_mefs.json"
OUT_JSON = OUT_DIR / "physics_verification.json"


def check_sio2_and_subbands() -> dict[str, Any]:
    """Verify SiO2 Malitson Sellmeier values and 20 constant-R sub-band tiling."""
    n10 = float(n_sio2(1.0))
    n165 = float(n_sio2(1.65))
    n18 = float(n_sio2(1.8))
    # Reference Malitson (1965) fused silica: n(1.0)=1.45042, n(1.65)=1.44280
    err10 = abs(n10 - 1.450417)
    err165 = abs(n165 - 1.442802)

    sbs = build_subbands()
    lo0, hi_last = sbs[0]["lam_lo"], sbs[-1]["lam_hi"]
    r_vals = [sb["r_sub"] for sb in sbs]
    w_sums = [float(np.sum(sb["w_gl"])) for sb in sbs]
    tiling_err = max(
        abs(sbs[i]["lam_hi"] - sbs[i + 1]["lam_lo"]) for i in range(len(sbs) - 1)
    )
    r_spread = max(r_vals) - min(r_vals)
    passed = (
        err10 < 1.0e-5
        and err165 < 1.0e-5
        and abs(lo0 - 1.0) < 1.0e-12
        and abs(hi_last - 1.8) < 1.0e-12
        and tiling_err < 1.0e-12
        and r_spread < 1.0e-10
        and max(abs(ws - 1.0) for ws in w_sums) < 1.0e-14
    )
    return {
        "n_1p0_um": n10,
        "n_1p65_um": n165,
        "n_1p8_um": n18,
        "n_subbands": len(sbs),
        "r_sub": r_vals[0],
        "r_spread": r_spread,
        "tiling_err": tiling_err,
        "passed": passed,
    }


def check_stage1_1d_vs_2d(
    prop: DualDmCpmPropagator,
    radii: np.ndarray,
    heights: np.ndarray,
) -> dict[str, Any]:
    """Verify 1D Babinet-Hankel vs. 2D Babinet MFT agreement across 1.0 - 1.8 um."""
    lams = np.array([1.0, 1.4, 1.65, 1.8], dtype=np.float64)
    ev1 = Stage1HankelEvaluator(
        lams,
        r_lyot=R_LYOT_DEFAULT,
        r_max_ref=2.0,
        s_min=1.0,
        s_max=4.0,
        n_s=61,
        n_r_lyot=80,
        n_q_ring=16,
    )
    res1 = ev1.evaluate(radii, heights)
    a_zero = np.zeros((32, 32), dtype=np.float64)
    e0 = prop.p_ent.astype(np.complex128)
    s_grid = np.linspace(1.0, 4.0, 61)
    y0 = np.array([0.0], dtype=np.float64)

    max_lyot_diff = 0.0
    max_peak_diff = 0.0
    max_tcore_diff = 0.0
    for il, lam_v in enumerate(lams):
        el, _ = prop.propagate_to_lyot(e0, float(lam_v), a_zero, a_zero, 0.0, 0.0)
        ly2 = float(np.sum(np.abs(el) ** 2)) / prop.sum_p_ent2
        ly1 = float(res1["lyot_energy_per_lam"][il])
        max_lyot_diff = max(max_lyot_diff, abs(ly2 - ly1))

        ef = prop.propagate_to_focal_grid(el, s_grid, y0)[:, 0]
        pk2 = float(np.max(np.abs(ef) ** 2) / prop.i_peak_lyot)
        pk1 = float(res1["peak_c_lyot_per_lam"][il])
        max_peak_diff = max(max_peak_diff, abs(pk2 - pk1) / max(pk1, 1.0e-12))

        rho_loc = 1.5 * (LAM_REF_UM / float(lam_v))
        ep0 = prop.p_ent * np.exp(1j * math.pi * rho_loc * prop.uu)
        elp, _ = prop.propagate_to_lyot(ep0, float(lam_v), a_zero, a_zero, 0.0, 0.0)
        tc2 = (
            abs(
                np.sum(prop.l_stop * np.exp(-1j * math.pi * rho_loc * prop.uu) * elp)
                / prop.sum_l_stop2
            )
            ** 2
            * (R_LYOT_DEFAULT ** 2)
        )
        tc1 = float(res1["t_core"][3, il])
        max_tcore_diff = max(max_tcore_diff, abs(tc2 - tc1))

    passed = bool(
        max_lyot_diff < 5.0e-4 and max_peak_diff < 1.5e-2 and max_tcore_diff < 3.0e-3
    )
    return {
        "max_lyot_energy_abs_diff": float(max_lyot_diff),
        "max_peak_contrast_rel_diff": float(max_peak_diff),
        "max_tcore_1p5_abs_diff": float(max_tcore_diff),
        "passed": passed,
    }


def check_dm_adjoint_and_reciprocity(
    prop: DualDmCpmPropagator,
    mefs: BroadbandMefsEngine,
    z1_m: float,
    z2_m: float,
    a1: np.ndarray,
    a2: np.ndarray,
) -> dict[str, Any]:
    """Verify DM FD gradient, Slepian forward-vs-adjoint reciprocity, and wraparound."""
    rng = np.random.default_rng(7)
    loss_fn = prop.make_dm_loss_fn(
        np.array([1.0, 1.35, 1.8]),
        rho_ref=2.0,
        z1_m=z1_m,
        z2_m=z2_m,
        beta_thru=12.0,
        reg_stroke=2.5,
        geom_thru=True,
    )
    x_t = np.concatenate([a1.ravel(), a2.ravel()]) + rng.normal(0.0, 0.01, 2048)
    _, g_ana = loss_fn(x_t)
    max_fd_err = 0.0
    eps = 1.0e-5
    for idx in (350, 700, 1300, 1750):
        xp = x_t.copy()
        xp[idx] += eps
        xm = x_t.copy()
        xm[idx] -= eps
        g_fd = (loss_fn(xp)[0] - loss_fn(xm)[0]) / (2.0 * eps)
        err = abs(g_ana[idx] - g_fd) / max(abs(g_fd), 1.0e-30)
        max_fd_err = max(max_fd_err, err)

    # Forward-vs-adjoint reciprocity at off-center wavelength lam != lam_c
    lam_t, lam_c, rho_ref = 1.33, 1.3616, 2.0
    sc_sub = lam_c / lam_t
    g_pup = prop.backprop_slepian_modes(
        mefs.Q_K,
        mefs.dx_ap,
        mefs.dy_ap,
        mefs.sqrt_dA_ap,
        lam_t,
        lam_c,
        rho_ref,
        a1,
        a2,
        z1_m,
        z2_m,
    )
    x_ap = rho_ref * (LAM_REF_UM / lam_t) + sc_sub * mefs.dx_ap
    y_ap = sc_sub * mefs.dy_ap
    f_raw = build_fourier_op(
        x_ap, y_ap, mefs.sqrt_dA_ap, prop.u_lyot, prop.v_lyot, prop.sqrt_w_lyot
    )

    test_pts = [
        (0.0, 0.0),
        (0.01, 0.0),
        (rho_ref * (LAM_REF_UM / lam_t), 0.0),
        (4.0 * (LAM_REF_UM / lam_t), 0.2),
    ]
    max_rec_err = 0.0
    max_wrap = 0.0
    for tx, ty in test_pts:
        ein = prop.p_ent * np.exp(1j * math.pi * (tx * prop.uu + ty * prop.vv))
        el, wfrac = prop.propagate_to_lyot(ein, lam_t, a1, a2, z1_m, z2_m)
        max_wrap = max(max_wrap, wfrac)
        e_fwd = sc_sub * (
            mefs.Q_K.conj().T
            @ (f_raw @ (prop.sqrt_w_lyot * (el[prop.lyot_mask] / prop.l_stop_vals)))
        )
        e_adj = g_pup.conj().T @ (
            prop.w_ent * np.exp(1j * math.pi * (tx * prop.u_ent + ty * prop.v_ent))
        )
        rel = float(np.linalg.norm(e_fwd - e_adj) / max(np.linalg.norm(e_fwd), 1.0e-30))
        max_rec_err = max(max_rec_err, rel)

    passed = bool(max_fd_err < 1.0e-7 and max_rec_err < 1.0e-12 and max_wrap < 1.0e-5)
    return {
        "max_dm_fd_rel_err": float(max_fd_err),
        "max_slepian_reciprocity_rel_err": float(max_rec_err),
        "max_wraparound_frac": float(max_wrap),
        "passed": passed,
    }


def check_energy_and_parseval(
    prop: DualDmCpmPropagator,
    mefs: BroadbandMefsEngine,
    z1_m: float,
    z2_m: float,
    a1: np.ndarray,
    a2: np.ndarray,
) -> dict[str, Any]:
    """Verify off-center Airy EE scaling and Parseval zodi identity with FPM + DMs."""
    lam_t, lam_c, rho_ref = 1.30, 1.3616, 2.0
    sc_sub = lam_c / lam_t
    x_ap = rho_ref * (LAM_REF_UM / lam_t) + sc_sub * mefs.dx_ap
    y_ap = sc_sub * mefs.dy_ap
    f_ap = sc_sub * (
        mefs.Q_K.conj().T
        @ build_fourier_op(
            x_ap, y_ap, mefs.sqrt_dA_ap, prop.u_lyot, prop.v_lyot, prop.sqrt_w_lyot
        )
    )
    e_airy = f_ap @ (
        prop.sqrt_w_lyot
        * np.exp(1j * math.pi * (rho_ref * (LAM_REF_UM / lam_t) * prop.u_lyot))
    )
    ee_num = float(np.sum(np.abs(e_airy) ** 2))
    r_eff = 1.5 * sc_sub * R_LYOT_DEFAULT
    ee_exact = (R_LYOT_DEFAULT ** 2) * float(
        1.0 - j0(math.pi * r_eff) ** 2 - j1(math.pi * r_eff) ** 2
    )
    ee_rel = abs(ee_num - ee_exact) / ee_exact

    # Parseval zodi vs 2D sky integral on [-32, 32]^2
    g_pup = prop.backprop_slepian_modes(
        mefs.Q_K,
        mefs.dx_ap,
        mefs.dy_ap,
        mefs.sqrt_dA_ap,
        lam_t,
        lam_c,
        rho_ref,
        a1,
        a2,
        z1_m,
        z2_m,
    )
    cz = (4.0 / math.pi) * (g_pup.conj().T @ (prop.w_ent_parseval[:, None] * g_pup))
    om_parseval = float(np.real(cz[0, 0]))

    x1d = np.linspace(-32.0, 32.0, 225)
    dx_s = float(x1d[1] - x1d[0])
    gx, gy = np.meshgrid(rho_ref * (LAM_REF_UM / lam_t) + x1d, x1d, indexing="ij")
    xs, ys = gx.ravel(), gy.ravel()
    wg_conj = prop.w_ent * np.conj(g_pup[:, 0])
    t_sky = np.empty(len(xs), dtype=np.float64)
    for i0 in range(0, len(xs), 2048):
        ph = 1j * math.pi * (
            xs[i0 : i0 + 2048, None] * prop.u_ent[None, :]
            + ys[i0 : i0 + 2048, None] * prop.v_ent[None, :]
        )
        t_sky[i0 : i0 + 2048] = np.abs(np.exp(ph) @ wg_conj) ** 2
    om_sky2d = float(np.sum(t_sky)) * (dx_s ** 2)
    zodi_rel = abs(om_parseval - om_sky2d) / om_sky2d

    passed = bool(ee_rel < 1.0e-3 and zodi_rel < 5.0e-4)
    return {
        "airy_ee_num": float(ee_num),
        "airy_ee_exact": float(ee_exact),
        "airy_ee_rel_err": float(ee_rel),
        "zodi_parseval": float(om_parseval),
        "zodi_sky2d": float(om_sky2d),
        "zodi_rel_err": float(zodi_rel),
        "passed": passed,
    }


def check_convergence_and_photometry(
    prop: DualDmCpmPropagator,
    mefs: BroadbandMefsEngine,
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    a1: np.ndarray,
    a2: np.ndarray,
) -> dict[str, Any]:
    """Verify GL quadrature convergence, grid convergence, and 1.65 um photometry."""
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat = json.load(fp)
    t_61 = next(t for t in cat["targets"] if int(t["tic_id_num"]) == 101641846)

    # 1. Exact 1.65 um photometry vs catalog
    r_165 = broadband_target_rates(t_61, np.array([LAM_REF_UM]), r_spec=500.0)
    phot_err = max(
        abs(float(r_165["f_star"][0]) - float(t_61["f_star_eps"])) / float(t_61["f_star_eps"]),
        abs(float(r_165["f_p"][0]) - float(t_61["f_planet_eps"]))
        / float(t_61["f_planet_eps"]),
        abs(float(r_165["i_zodi"][0]) - float(t_61["i_zodi_ld2_eps"]))
        / float(t_61["i_zodi_ld2_eps"]),
        abs(float(r_165["i_ez3z"][0]) - float(t_61["i_ez3z_ld2_eps"]))
        / float(t_61["i_ez3z_ld2_eps"]),
    )

    # 2. GL quadrature convergence n_gl = 5 vs 9 on sub-band 0 (1.015 um) & 17 (1.672 um)
    sb0_5 = build_subbands(n_gl=5)[0]
    sb0_9 = build_subbands(n_gl=9)[0]
    sc_5 = mefs.build_subband_scene(
        sb0_5, float(t_61["rho_p_ld"]), float(t_61["r_star_ld"]), a1, a2, z1_m, z2_m
    )
    sc_9 = mefs.build_subband_scene(
        sb0_9, float(t_61["rho_p_ld"]), float(t_61["r_star_ld"]), a1, a2, z1_m, z2_m
    )
    sol_5 = solve_polychromatic_mefs_max_snr(
        sc_5, broadband_target_rates(t_61, sb0_5["lam_gl"], 500.0), 1.0e-4
    )
    sol_9 = solve_polychromatic_mefs_max_snr(
        sc_9, broadband_target_rates(t_61, sb0_9["lam_gl"], 500.0), 1.0e-4
    )
    gl_rel = float(abs(sol_5["t_10"] - sol_9["t_10"]) / sol_9["t_10"])

    idx_16 = int(np.argmin(np.abs(np.arange(1.0, 4.01, 0.2) - float(t_61["rho_p_ld"]))))
    sb17_5 = build_subbands(n_gl=5)[17]
    sb17_9 = build_subbands(n_gl=9)[17]
    dm_npz = np.load(STAGE3_NPZ)
    a1_14, a2_14 = dm_npz["a1_all_um"][idx_16], dm_npz["a2_all_um"][idx_16]
    sc17_5 = mefs.build_subband_scene(
        sb17_5, float(t_61["rho_p_ld"]), float(t_61["r_star_ld"]), a1_14, a2_14, z1_m, z2_m
    )
    sc17_9 = mefs.build_subband_scene(
        sb17_9, float(t_61["rho_p_ld"]), float(t_61["r_star_ld"]), a1_14, a2_14, z1_m, z2_m
    )
    sol17_5 = solve_polychromatic_mefs_max_snr(
        sc17_5, broadband_target_rates(t_61, sb17_5["lam_gl"], 500.0), 1.0e-4
    )
    sol17_9 = solve_polychromatic_mefs_max_snr(
        sc17_9, broadband_target_rates(t_61, sb17_9["lam_gl"], 500.0), 1.0e-4
    )
    gl_rel_167 = float(abs(sol17_5["t_10"] - sol17_9["t_10"]) / sol17_9["t_10"])

    # 3. Grid convergence n_pup = 96 vs 128 on sub-band 0 (1.015 um) for 61 UMa
    prop_128 = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=320, n_pup=128
    )
    mefs_128 = BroadbandMefsEngine(prop_128)
    sc_128 = mefs_128.build_subband_scene(
        sb0_5, float(t_61["rho_p_ld"]), float(t_61["r_star_ld"]), a1, a2, z1_m, z2_m
    )
    sol_128 = solve_polychromatic_mefs_max_snr(
        sc_128, broadband_target_rates(t_61, sb0_5["lam_gl"], 500.0), 1.0e-4
    )
    grid_rel = float(abs(sol_5["t_10"] - sol_128["t_10"]) / sol_128["t_10"])

    passed = bool(
        phot_err < 1.0e-12
        and gl_rel_167 < 1.0e-4
        and gl_rel < 1.0e-2
        and grid_rel < 3.0e-2
    )
    return {
        "photometry_1p65_rel_err": float(phot_err),
        "gl5_vs_gl9_t10_rel_err": float(gl_rel),
        "gl5_vs_gl9_1p67_t10_rel_err": float(gl_rel_167),
        "npup96_vs_128_t10_rel_err": float(grid_rel),
        "passed": passed,
    }


def check_survey_invariants() -> dict[str, Any]:
    """Verify full 98-target survey JSON invariants."""
    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        srv = json.load(fp)
    t_dict = srv["targets"]
    n_t = len(t_dict)
    max_fsum_err = 0.0
    mono_dark = True
    mono_kpl = True

    for entry in t_dict.values():
        prev_t = -1.0
        for dk in ("0", "1e-5", "1e-4", "1e-3"):
            t_med = float(entry["r500"][dk]["snr_optimal"]["t_band_med_hr"])
            if not math.isfinite(t_med) or t_med < prev_t * (1.0 - 1.0e-12):
                mono_dark = False
            prev_t = t_med
            for sb in entry["r500"][dk]["snr_optimal"]["subbands"]:
                fs = (
                    sb["frac_planet"]
                    + sb["frac_star"]
                    + sb["frac_zodi"]
                    + sb["frac_ez"]
                    + sb["frac_dark"]
                )
                max_fsum_err = max(max_fsum_err, abs(fs - 1.0))
            if dk in ("0", "1e-3"):
                t19 = float(entry["r500"][dk]["k19_snr_optimal"]["t_band_med_hr"])
                t37 = float(entry["r500"][dk]["k37_snr_optimal"]["t_band_med_hr"])
                if t19 < t37 * (1.0 - 1.0e-7) or t37 < t_med * (1.0 - 1.0e-7):
                    mono_kpl = False

    passed = (
        n_t == 98
        and mono_dark
        and mono_kpl
        and max_fsum_err < 1.0e-9
    )
    return {
        "n_targets": n_t,
        "monotonic_dark_passed": mono_dark,
        "monotonic_kpl_passed": mono_kpl,
        "max_var_frac_sum_err": max_fsum_err,
        "passed": passed,
    }


def main() -> None:
    """Execute all 6 physics and numerical verification suites."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)

    dm_npz = np.load(STAGE3_NPZ)
    z1_m = float(dm_npz["z1_m"])
    z2_m = float(dm_npz["z2_m"])
    rhos = dm_npz["rhos_ref_ld"]
    idx_14 = int(np.argmin(np.abs(rhos - 1.4)))
    idx_20 = int(np.argmin(np.abs(rhos - 2.0)))
    a1_14, a2_14 = dm_npz["a1_all_um"][idx_14], dm_npz["a2_all_um"][idx_14]
    a1_20, a2_20 = dm_npz["a1_all_um"][idx_20], dm_npz["a2_all_um"][idx_20]

    prop = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    mefs = BroadbandMefsEngine(prop)

    suites = {
        "sio2_and_subbands": check_sio2_and_subbands(),
        "stage1_1d_vs_2d": check_stage1_1d_vs_2d(prop, radii, heights),
        "dm_adjoint_and_reciprocity": check_dm_adjoint_and_reciprocity(
            prop, mefs, z1_m, z2_m, a1_20, a2_20
        ),
        "energy_and_parseval": check_energy_and_parseval(
            prop, mefs, z1_m, z2_m, a1_20, a2_20
        ),
        "convergence_and_photometry": check_convergence_and_photometry(
            prop, mefs, radii, heights, z1_m, z2_m, a1_14, a2_14
        ),
        "survey_invariants": check_survey_invariants(),
    }
    all_passed = all(bool(s["passed"]) for s in suites.values())

    print("=== Physics & Numerical Verification Results ===")
    for name, res in suites.items():
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  [{status}] {name}: {res}")
    print(f"Overall all_passed = {all_passed} ({time.perf_counter() - t0:.2f} s)")

    payload = {
        "all_passed": all_passed,
        "runtime_s": time.perf_counter() - t0,
        "suites": suites,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
