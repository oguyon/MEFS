#!/usr/bin/env python3
"""Physics and numerical verification suite for R=500 Tiers A+B MEFS vs. VVC models.

Validates:
1. FqpmWideEngine vs. exact FqpmSlepianEngine at Achird (rho_p=3.94 l/D, R=100 & R=500).
2. FqpmWideEngine forward-vs-adjoint coupling at Toliman (9.388) and Rigil Kentaurus (16.324).
3. Sub-lambda/D Lalande 21185 (0.978 l/D, r_star=0.0117) for FqpmSlepianEngine & VvcIfsEngine.
4. Wide VvcIfsEngine (Nmax=124, shifted ROI) at 9.388 and 16.324 l/D (R_L=1.00 and R_L=0.96),
   including star disk convergence at r_star=0.0758, zodi reciprocity out to q=27 l/D, and
   exozodi_lenslets_hybrid vs. brute-force exact Zernike integration.
5. API backwards-compatibility assertions for existing coronagraph_models interfaces.

Writes structured diagnostics and pass/fail flags to
output_r500_ab/physics_verification_r500.json without touching output/.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

# Cap BLAS threads inside workers; scipy.fft uses explicit worker counts
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import scipy.fft

from coronagraph_models import (
    DARK_CURRENT_GRID,
    IFS_FOV_HALF_LD,
    IFS_N_LENSLETS,
    IFS_PITCH_LD,
    MEFS_APERTURE_RADIUS_LD,
    FqpmSlepianEngine,
    FqpmWideEngine,
    VvcIfsEngine,
    exozodi_disk_quadrature_3panel,
    solve_ifs_snr,
    solve_mefs_fixed_contrast,
    solve_mefs_max_snr,
    solve_mefs_naive,
    vvc_lyot_field,
    vvc_star_psf_radial,
    vvc_throughput,
    vvc_zodi_unit,
)

# Physical constants for HWO H-band R=500 photometry (D=6 m, 1.65 um, eta=0.25)
D_TEL_M = 6.0
LAMBDA_M = 1.65e-6
R_SPEC_500 = 500.0
DLAM_UM_500 = 1.65 / R_SPEC_500
ETA_SYS = 0.25
A_TEL_M2 = math.pi * (0.5 * D_TEL_M) ** 2
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
F_LAMBDA_0_H = 1.133e-9
E_PHOTON_H = H_PLANCK * C_LIGHT / LAMBDA_M
PHI_0_R500 = (F_LAMBDA_0_H * DLAM_UM_500) / E_PHOTON_H
RAD_TO_ARCSEC = 206264.80624709636
LD_AS = (LAMBDA_M / D_TEL_M) * RAD_TO_ARCSEC
OMEGA_LD_AS2 = LD_AS ** 2
ALBEDO_H = 0.22
R_EARTH_KM = 6378.137
AU_KM = 1.495978707e8
ZODI_H_RED = 1.30
V_MINUS_H_SUN = 1.49
M_H_SUN = 3.34
MU_H_EZ1_SUN = 22.53 - V_MINUS_H_SUN - 2.5 * math.log10(ZODI_H_RED)


def _r500_target_fluxes(
    hmag: float,
    dist_pc: float,
    orb_sep_au: float,
    mu_v_zodi: float = 22.95,
) -> tuple[float, float, float, float]:
    """Return realistic H-band R=500 (f_star, f_p, i_zodi, i_ez3z) rates [e-/s]."""
    c_p = ALBEDO_H * ((R_EARTH_KM / (orb_sep_au * AU_KM)) ** 2) / math.pi
    f_star = ETA_SYS * A_TEL_M2 * PHI_0_R500 * (10.0 ** (-0.4 * hmag))
    f_p = c_p * f_star
    mu_h_zodi = mu_v_zodi - V_MINUS_H_SUN - 2.5 * math.log10(ZODI_H_RED)
    i_zodi = ETA_SYS * A_TEL_M2 * PHI_0_R500 * OMEGA_LD_AS2 * (10.0 ** (-0.4 * mu_h_zodi))
    m_h_abs = hmag - 5.0 * math.log10(dist_pc / 10.0)
    i_ez3z = (
        3.0
        * ETA_SYS
        * A_TEL_M2
        * PHI_0_R500
        * OMEGA_LD_AS2
        * (10.0 ** (-0.4 * MU_H_EZ1_SUN))
        * (10.0 ** (-0.4 * (m_h_abs - M_H_SUN)))
        / (orb_sep_au ** 2)
    )
    return f_star, f_p, i_zodi, i_ez3z


def check_api_backwards_compat(
    mefs_sl: FqpmSlepianEngine,
    vvc4_unshifted: VvcIfsEngine,
) -> dict[str, Any]:
    """Verify existing public APIs, defaults, and output schemas are preserved."""
    assert mefs_sl.max_deg == 76
    assert mefs_sl.n_1d == 48
    assert mefs_sl.K == 90
    assert abs(mefs_sl.ap_radius - MEFS_APERTURE_RADIUS_LD) < 1.0e-12

    sc_m = mefs_sl.build_scene_matrices(rho_p=2.0, r_star=0.01)
    expected_mefs_keys = {
        "rho_p",
        "r_star",
        "xp",
        "yp",
        "e_p",
        "C_star",
        "C_zodi",
        "C_ez",
        "G_pup",
        "F_ap_K",
        "S_mat",
        "adjoint_max_fit_resid",
    }
    assert set(sc_m.keys()) == expected_mefs_keys

    sol_opt = solve_mefs_max_snr(
        sc_m["e_p"], sc_m["C_star"], sc_m["C_zodi"], sc_m["C_ez"],
        1.0e7, 0.01, 1.0e-3, 3.0e-3, 1.0e-4,
    )
    sol_fix = solve_mefs_fixed_contrast(
        sc_m["e_p"], sc_m["C_star"], sc_m["C_zodi"], sc_m["C_ez"],
        target_contrast=1.0e9, f_star=1.0e7, f_p=0.01,
        i_zodi=1.0e-3, i_ez3z=3.0e-3, dark=1.0e-4,
    )
    sol_naive = solve_mefs_naive(
        sc_m["e_p"], sc_m["C_star"], sc_m["C_zodi"], sc_m["C_ez"],
        1.0e7, 0.01, 1.0e-3, 3.0e-3, 1.0e-4,
    )
    assert sol_opt["kkt_rel_err"] < 1.0e-10
    assert abs(sol_fix["raw_contrast"] - 1.0e9) / 1.0e9 < 1.0e-6
    assert np.isfinite(sol_naive["t_10"])

    assert vvc4_unshifted.Nmax == 76
    assert vvc4_unshifted.n_lenslets == IFS_N_LENSLETS
    assert abs(vvc4_unshifted.fov_half_ld - IFS_FOV_HALF_LD) < 1.0e-12
    assert abs(vvc4_unshifted.pitch - IFS_PITCH_LD) < 1.0e-12
    sc_v = vvc4_unshifted.build_scene_lenslets(rho_p=2.0, r_star=0.01, use_bank=True)
    assert set(sc_v.keys()) == {"P_unit", "S_unit", "Z_unit", "EZ_unit"}
    ifs_res = solve_ifs_snr(
        sc_v["P_unit"], sc_v["S_unit"], sc_v["Z_unit"], sc_v["EZ_unit"],
        1.0e7, 0.01, 1.0e-3, 3.0e-3, 1.0e-4,
    )
    assert ifs_res["t_10"] > 0.0 and math.isfinite(ifs_res["t_10"])

    # Quick check of standalone VVC functions
    f_lyot = vvc_lyot_field(
        4, 2.0, 0.0, np.array([0.5]), np.array([0.0]), Nmax=40
    )
    assert f_lyot.shape == (1, 1) and np.all(np.isfinite(f_lyot))
    return {"passed": True}


def check_fqpm_wide_vs_exact_achird(
    mefs_sl: FqpmSlepianEngine,
    mefs_wide: FqpmWideEngine,
) -> dict[str, Any]:
    """Compare FqpmWideEngine vs. FqpmSlepianEngine at Achird (3.94 l/D) for R=100 & R=500."""
    cat_path = Path(__file__).resolve().parent / "output" / "hwo_tier_a_catalog.json"
    with cat_path.open("r", encoding="utf-8") as fp:
        cat = json.load(fp)
    achird = next(t for t in cat["targets"] if t["hostname"] == "Achird")
    rho_p = float(achird["rho_p_ld"])
    r_star = float(achird["r_star_ld"])
    f_star_100 = float(achird["f_star_eps"])
    f_p_100 = float(achird["f_planet_eps"])
    i_zodi_100 = float(achird["i_zodi_ld2_eps"])
    i_ez3z_100 = float(achird["i_ez3z_ld2_eps"])

    sc_ex = mefs_sl.build_scene_matrices(rho_p=rho_p, r_star=r_star)
    sc_wd = mefs_wide.build_scene_matrices(rho_p=rho_p, r_star=r_star)

    out: dict[str, Any] = {"rho_p_ld": rho_p, "r_star_ld": r_star}
    max_rel_err = 0.0
    metric_keys = ("eta_p", "eta_star", "omega_zodi", "omega_ez1z", "t_10")

    for r_label, scale in (("R100", 1.0), ("R500", 0.2)):
        reg_out: dict[str, Any] = {}
        for dark in DARK_CURRENT_GRID:
            s_ex = solve_mefs_max_snr(
                sc_ex["e_p"], sc_ex["C_star"], sc_ex["C_zodi"], sc_ex["C_ez"],
                f_star_100 * scale, f_p_100 * scale,
                i_zodi_100 * scale, i_ez3z_100 * scale, dark,
            )
            s_wd = solve_mefs_max_snr(
                sc_wd["e_p"], sc_wd["C_star"], sc_wd["C_zodi"], sc_wd["C_ez"],
                f_star_100 * scale, f_p_100 * scale,
                i_zodi_100 * scale, i_ez3z_100 * scale, dark,
            )
            assert s_wd["kkt_rel_err"] < 1.0e-10
            errs = {
                k: abs(s_wd[k] - s_ex[k]) / max(s_ex[k], 1.0e-300)
                for k in metric_keys
            }
            max_rel_err = max(max_rel_err, max(errs.values()))
            assert max(errs.values()) < 5.0e-3, (
                f"Achird {r_label} dark={dark} mismatch >= 0.5%: {errs}"
            )
            reg_out[f"d_{dark:.0e}"] = {
                "rel_errs": errs,
                "wide_kkt_rel_err": s_wd["kkt_rel_err"],
            }
        out[r_label] = reg_out

    out["max_rel_err"] = max_rel_err
    out["passed"] = max_rel_err < 5.0e-3
    return out


def check_fqpm_wide_adjoint_coupling(
    mefs_wide: FqpmWideEngine,
) -> dict[str, Any]:
    """Verify FqpmWideEngine forward-vs-adjoint coupling & C_ez at 9.388 and 16.324 l/D."""
    wide_cases = (
        ("Toliman", 9.388, 0.0529, 0.00, 1.347, 0.717),
        ("Rigil_Kentaurus", 16.324, 0.0758, -1.38, 1.347, 1.247),
    )
    out: dict[str, Any] = {}
    max_disc_err = 0.0
    max_rich_err = 0.0
    max_ez_cov_err = 0.0
    max_kkt_err = 0.0

    for name, rho_p, r_star, hmag, dist_pc, orb_au in wide_cases:
        f_star, f_p, i_zodi, i_ez3z = _r500_target_fluxes(hmag, dist_pc, orb_au)
        sc = mefs_wide.build_scene_matrices(rho_p=rho_p, r_star=r_star)
        sol = solve_mefs_max_snr(
            sc["e_p"], sc["C_star"], sc["C_zodi"], sc["C_ez"],
            f_star, f_p, i_zodi, i_ez3z, dark=1.0e-4,
        )
        max_kkt_err = max(max_kkt_err, sol["kkt_rel_err"])
        assert sol["kkt_rel_err"] < 1.0e-10

        w_opt = sol["w"]
        xp, yp = sc["xp"], sc["yp"]
        g_pup, fit_res = mefs_wide.build_adjoint_pupil_field(w_opt, xp, yp)
        assert fit_res < 1.0e-4

        # 1) Discrete self-adjointness across all sky angles (planet, offsets, axes, opp)
        disc_pts = [
            (xp, yp, "planet"),
            (xp + 0.5, yp, "off_x_0.5"),
            (xp, yp - 0.5, "off_y_0.5"),
            (rho_p, 0.0, "xaxis"),
            (0.5, 0.5, "diag_0.5"),
            (-xp, -yp, "opposite"),
        ]
        pt_results: dict[str, dict[str, float]] = {}
        for tx, ty, lbl in disc_pts:
            e_disc = mefs_wide.forward_slepian_field(
                tx, ty, xp, yp, use_richardson=False
            )
            t_disc = float(abs(np.vdot(w_opt, e_disc)) ** 2)
            t_adj = float(
                mefs_wide.eval_sky_coupling_pts(
                    np.array([tx]), np.array([ty]), g_pup
                )[0]
            )
            rel_disc = abs(t_disc - t_adj) / max(t_disc, 1.0e-30)
            max_disc_err = max(max_disc_err, rel_disc)
            assert rel_disc < 1.0e-10, (
                f"Discrete self-adjoint mismatch at {name} ({lbl}): {rel_disc}"
            )
            entry = {"t_disc": t_disc, "t_adj": t_adj, "disc_rel_err": rel_disc}
            if lbl in ("planet", "off_x_0.5", "off_y_0.5"):
                e_rich = mefs_wide.forward_slepian_field(
                    tx, ty, xp, yp, use_richardson=True
                )
                t_rich = float(abs(np.vdot(w_opt, e_rich)) ** 2)
                rel_rich = abs(t_rich - t_adj) / max(t_rich, 1.0e-30)
                max_rich_err = max(max_rich_err, rel_rich)
                assert rel_rich < 5.0e-3, (
                    f"Richardson-vs-adjoint mismatch at {name} ({lbl}): {rel_rich}"
                )
                entry["t_rich"] = t_rich
                entry["rich_rel_err"] = rel_rich
            pt_results[lbl] = entry

        # 2) Direct sky quadrature check of C_ez and Parseval check of C_zodi
        xs_ez, ys_ez, wt_ez, _ = exozodi_disk_quadrature_3panel(
            hz_ld=rho_p, disk_pa_deg=45.0
        )
        t_ez = mefs_wide.eval_sky_coupling_pts(xs_ez, ys_ez, g_pup)
        om_ez_dir = float(np.sum(wt_ez * t_ez))
        ez_cov_err = abs(sol["omega_ez1z"] - om_ez_dir) / om_ez_dir
        max_ez_cov_err = max(max_ez_cov_err, ez_cov_err)
        assert ez_cov_err < 1.0e-12

        out[name] = {
            "rho_p_ld": rho_p,
            "r_star_ld": r_star,
            "slepian_gram_resid": sc["adjoint_max_fit_resid"],
            "w_opt_pupil_norm_err": fit_res,
            "kkt_rel_err": sol["kkt_rel_err"],
            "point_checks": pt_results,
            "omega_ez_cov_vs_direct_rel_err": ez_cov_err,
            "eta_p": sol["eta_p"],
            "eta_star": sol["eta_star"],
            "t_10_s": sol["t_10"],
        }

    out["max_disc_rel_err"] = max_disc_err
    out["max_rich_rel_err"] = max_rich_err
    out["max_ez_cov_rel_err"] = max_ez_cov_err
    out["max_kkt_rel_err"] = max_kkt_err
    out["passed"] = (
        max_disc_err < 1.0e-10
        and max_rich_err < 5.0e-3
        and max_ez_cov_err < 1.0e-12
        and max_kkt_err < 1.0e-10
    )
    return out


def check_lalande_sub_ld(
    mefs_sl: FqpmSlepianEngine,
    vvc_unshifted: dict[int, VvcIfsEngine],
) -> dict[str, Any]:
    """Verify sub-l/D Lalande 21185 (rho_p=0.978, r_star=0.0117) on MEFS & VVC4/6."""
    rho_p = 0.978
    r_star = 0.0117
    f_star, f_p, i_zodi, i_ez3z = _r500_target_fluxes(3.60, 2.546, 0.141)

    # 1) FqpmSlepianEngine checks
    sc_m = mefs_sl.build_scene_matrices(rho_p=rho_p, r_star=r_star)
    assert sc_m["adjoint_max_fit_resid"] < 1.0e-8

    max_kkt = 0.0
    max_adj_fit = float(sc_m["adjoint_max_fit_resid"])
    max_fwd_adj = 0.0
    mefs_dark_res: dict[str, Any] = {}
    xp, yp = sc_m["xp"], sc_m["yp"]
    f_ap_k = sc_m["F_ap_K"]

    for dark in DARK_CURRENT_GRID:
        sol = solve_mefs_max_snr(
            sc_m["e_p"], sc_m["C_star"], sc_m["C_zodi"], sc_m["C_ez"],
            f_star, f_p, i_zodi, i_ez3z, dark,
        )
        max_kkt = max(max_kkt, sol["kkt_rel_err"])
        assert sol["kkt_rel_err"] < 1.0e-10
        mefs_dark_res[f"d_{dark:.0e}"] = {
            "kkt_rel_err": sol["kkt_rel_err"],
            "eta_p": sol["eta_p"],
            "t_10_s": sol["t_10"],
        }
        if dark == 1.0e-4:
            w_opt = sol["w"]
            g_pup, fit_res = mefs_sl.build_adjoint_pupil_field(w_opt, xp, yp)
            max_adj_fit = max(max_adj_fit, fit_res)
            assert fit_res < 1.0e-8
            for tx, ty in (
                (xp, yp),
                (r_star / math.sqrt(2.0), r_star / math.sqrt(2.0)),
                (0.5, 0.5),
                (rho_p, 0.0),
                (-xp, -yp),
            ):
                e_fwd = f_ap_k @ (
                    mefs_sl.sqrt_wp * mefs_sl.fqpm_lyot_field_exact(tx, ty)
                )
                t_fwd = float(abs(np.vdot(w_opt, e_fwd)) ** 2)
                t_adj = float(
                    mefs_sl.eval_sky_coupling_pts(
                        np.array([tx]), np.array([ty]), g_pup
                    )[0]
                )
                rel = abs(t_fwd - t_adj) / max(t_fwd, 1.0e-30)
                max_fwd_adj = max(max_fwd_adj, rel)
                assert rel < 1.0e-8

    # 2) VvcIfsEngine bank vs exact Zernike SNR (< 0.1%)
    vvc_out: dict[str, Any] = {}
    max_vvc_snr_err = 0.0
    for charge in (4, 6):
        eng = vvc_unshifted[charge]
        sc_b = eng.build_scene_lenslets(rho_p, r_star, use_bank=True)
        sc_e = eng.build_scene_lenslets(rho_p, r_star, use_bank=False)
        tvvc = vvc_throughput(charge, rho_p, R_L=1.0, Nmax=eng.Nmax)
        p_sum = float(sc_e["P_unit"].sum())
        assert p_sum <= tvvc * (1.0 + 1.0e-12)
        snr_errs: dict[str, float] = {}
        for dark in DARK_CURRENT_GRID:
            rb = solve_ifs_snr(
                sc_b["P_unit"], sc_b["S_unit"], sc_b["Z_unit"], sc_b["EZ_unit"],
                f_star, f_p, i_zodi, i_ez3z, dark,
            )
            re = solve_ifs_snr(
                sc_e["P_unit"], sc_e["S_unit"], sc_e["Z_unit"], sc_e["EZ_unit"],
                f_star, f_p, i_zodi, i_ez3z, dark,
            )
            s_err = abs(math.sqrt(rb["snr_1s_sq"]) - math.sqrt(re["snr_1s_sq"])) / math.sqrt(
                re["snr_1s_sq"]
            )
            max_vvc_snr_err = max(max_vvc_snr_err, s_err)
            assert s_err < 1.0e-3, (
                f"Lalande VVC{charge} d={dark} bank SNR err={s_err}"
            )
            snr_errs[f"d_{dark:.0e}"] = s_err
        vvc_out[f"VVC{charge}"] = {
            "eta_p_fov": p_sum,
            "vvc_throughput": tvvc,
            "snr_rel_errs": snr_errs,
        }

    return {
        "rho_p_ld": rho_p,
        "r_star_ld": r_star,
        "mefs_max_kkt_rel_err": max_kkt,
        "mefs_max_adjoint_fit_resid": max_adj_fit,
        "mefs_max_fwd_adj_rel_err": max_fwd_adj,
        "mefs_dark_currents": mefs_dark_res,
        "vvc_max_snr_rel_err": max_vvc_snr_err,
        "vvc": vvc_out,
        "passed": (
            max_kkt < 1.0e-10
            and max_adj_fit < 1.0e-8
            and max_fwd_adj < 1.0e-8
            and max_vvc_snr_err < 1.0e-3
        ),
    }


def check_vvc_wide_all(
    vvc_wide_zodi_fft_check: bool = True,
) -> dict[str, Any]:
    """Verify wide VvcIfsEngine (Nmax=124, shifted ROI) for R_L=1.00 and R_L=0.96."""
    out: dict[str, Any] = {}

    # 1) Stellar disk PSF convergence at r_star=0.0758 out to q=27 l/D
    q_star = np.array([0.5, 2.0, 9.4, 16.3, 25.0, 27.0], dtype=np.float64)
    star_conv: dict[str, float] = {}
    max_star_conv_err = 0.0
    for charge in (4, 6):
        for r_l in (1.0, 0.96):
            ref = vvc_star_psf_radial(
                charge, 0.0758, q_star, R_L=r_l, Nmax=72, nr_lyot=128
            )
            cur = vvc_star_psf_radial(
                charge, 0.0758, q_star, R_L=r_l, Nmax=40, nr_lyot=96
            )
            rel = float(np.max(np.abs(cur - ref) / np.maximum(ref, 1.0e-300)))
            max_star_conv_err = max(max_star_conv_err, rel)
            assert rel < 1.0e-11, f"Star convergence failed VVC{charge} RL={r_l}: {rel}"
            star_conv[f"VVC{charge}_RL_{r_l:.2f}"] = rel
    out["star_0p0758_conv_max_rel_err"] = max_star_conv_err
    out["star_0p0758_conv"] = star_conv

    # 2) Wide vvc_zodi_unit (Nmax=124) accuracy out to q=27 l/D vs T_VVC & 4096 FFT
    q_wide = np.array([9.388, 16.324, 24.0, 27.0], dtype=np.float64)
    zodi_out: dict[str, Any] = {}
    max_zodi_rl1_err = 0.0
    max_zodi_fft_err = 0.0

    # Prepare 4096x4096 FFT grid once for R_L=0.96 verification
    n_fft = 4096
    r_pix = 128.0
    yy, xx = np.mgrid[:n_fft, :n_fft] - n_fft // 2
    rr = np.hypot(xx, yy) / r_pix
    p_ent = rr <= 1.0
    p_lyot_96 = (rr <= 0.96).astype(np.float64)
    psi_f = np.arctan2(yy, xx)
    norm_ent = float(np.sum(p_ent))

    for charge in (4, 6):
        iz_124 = vvc_zodi_unit(charge, q_wide, R_L=1.0, Nmax=124)
        tvvc_150 = np.array(
            [vvc_throughput(charge, float(qv), R_L=1.0, Nmax=150) for qv in q_wide]
        )
        rl1_err = float(np.max(np.abs(iz_124 - tvvc_150) / tvvc_150))
        max_zodi_rl1_err = max(max_zodi_rl1_err, rl1_err)
        assert rl1_err < 1.0e-12
        zodi_out[f"VVC{charge}_RL_1.00_vs_Tvvc"] = {
            "q_ld": q_wide.tolist(),
            "max_rel_err": rl1_err,
        }

        if vvc_wide_zodi_fft_check:
            mask_v = np.exp(-1j * charge * psi_f)
            mask_v[n_fft // 2, n_fft // 2] = 0.0
            iz_96 = vvc_zodi_unit(charge, q_wide, R_L=0.96, Nmax=124)
            iz_fft = []
            for qv in q_wide:
                e_l = p_lyot_96 * np.exp(1j * math.pi * float(qv) * (xx / r_pix))
                e_f = (
                    scipy.fft.fftshift(
                        scipy.fft.fft2(scipy.fft.ifftshift(e_l), workers=16)
                    )
                    * mask_v
                )
                e_p = scipy.fft.fftshift(
                    scipy.fft.ifft2(scipy.fft.ifftshift(e_f), workers=16)
                )
                iz_fft.append(float(np.sum(np.abs(e_p[p_ent]) ** 2) / norm_ent))
            iz_fft_arr = np.array(iz_fft, dtype=np.float64)
            rel_errs = np.abs(iz_96 - iz_fft_arr) / iz_96
            fft_err = float(np.max(rel_errs))
            max_zodi_fft_err = max(max_zodi_fft_err, fft_err)
            assert fft_err < 5.0e-3, f"VVC{charge} wide zodi FFT err={fft_err}"
            zodi_out[f"VVC{charge}_RL_0.96_vs_FFT"] = {
                "q_ld": q_wide.tolist(),
                "I_zodi_reciprocity": iz_96.tolist(),
                "I_zodi_4096_fft": iz_fft_arr.tolist(),
                "rel_errs": rel_errs.tolist(),
                "max_rel_err": fft_err,
            }

    out["zodi_rl1_max_rel_err"] = max_zodi_rl1_err
    out["zodi_rl0p96_fft_max_rel_err"] = max_zodi_fft_err
    out["zodi_checks"] = zodi_out

    # 3) Shifted ROI VvcIfsEngine (Nmax=124, nr_lyot=96) hybrid vs brute-force exact
    wide_targets = (
        ("Toliman", 9.388, 0.0529, 0.00, 1.347, 0.717),
        ("Rigil_Kentaurus", 16.324, 0.0758, -1.38, 1.347, 1.247),
    )
    tasks = [
        (charge, r_l, tname, rho_p, r_star, hmag, dist_pc, orb_au)
        for charge in (4, 6)
        for r_l in (1.0, 0.96)
        for (tname, rho_p, r_star, hmag, dist_pc, orb_au) in wide_targets
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(len(tasks), 8)) as pool:
        case_outputs = pool.map(_run_wide_vvc_case, tasks)

    scene_checks: dict[str, Any] = {}
    max_ez_snr_err = 0.0
    max_star_spline_err = 0.0
    for key, rec, s_err, case_max_snr in case_outputs:
        scene_checks[key] = rec
        max_star_spline_err = max(max_star_spline_err, s_err)
        max_ez_snr_err = max(max_ez_snr_err, case_max_snr)

    out["max_star_spline_rel_err"] = max_star_spline_err
    out["max_ez_hybrid_vs_exact_snr_rel_err"] = max_ez_snr_err
    out["wide_scene_checks"] = scene_checks
    out["passed"] = (
        max_star_conv_err < 1.0e-11
        and max_zodi_rl1_err < 1.0e-12
        and max_zodi_fft_err < 5.0e-3
        and max_star_spline_err < 1.0e-6
        and max_ez_snr_err < 5.0e-3
    )
    return out


def _run_wide_vvc_case(
    task: tuple[int, float, str, float, float, float, float, float],
) -> tuple[str, dict[str, Any], float, float]:
    """Run one wide-separation VvcIfsEngine hybrid vs. exact Zernike comparison."""
    charge, r_l, tname, rho_p, r_star, hmag, dist_pc, orb_au = task
    sx = VvcIfsEngine.recommended_shift_x(rho_p)
    eng = VvcIfsEngine(
        charge=charge,
        R_L=r_l,
        Nmax=124,
        shift_x=sx,
        shift_y=0.0,
        nr_lyot=96,
    )
    sc_h = eng.build_scene_lenslets(rho_p, r_star, use_bank=True)
    assert np.all(np.isfinite(sc_h["EZ_unit"])) and sc_h["EZ_unit"].min() >= 0.0
    ez_hyb_match = eng.exozodi_lenslets_hybrid(rho_p, nr=48, na=64)
    ez_exact = eng.exozodi_lenslets_exact(rho_p, nr=48, na=64)

    tvvc = vvc_throughput(charge, rho_p, R_L=r_l, Nmax=124)
    p_sum = float(sc_h["P_unit"].sum())
    assert p_sum <= tvvc * (1.0 + 1.0e-12)

    s_dir = eng._integrate_lenslets(
        vvc_star_psf_radial(
            charge, r_star, eng.q_grid_2d.ravel(),
            R_L=r_l, Nmax=40, nr_lyot=96,
        ).reshape(eng.gx.shape)
    )
    s_err = float(np.linalg.norm(sc_h["S_unit"] - s_dir) / np.linalg.norm(s_dir))
    assert s_err < 1.0e-6

    f_star, f_p, i_zodi, i_ez3z = _r500_target_fluxes(hmag, dist_pc, orb_au)
    snr_errs: dict[str, float] = {}
    max_snr_err = 0.0
    for dark in DARK_CURRENT_GRID:
        rh = solve_ifs_snr(
            sc_h["P_unit"], sc_h["S_unit"], sc_h["Z_unit"],
            ez_hyb_match, f_star, f_p, i_zodi, i_ez3z, dark,
        )
        re = solve_ifs_snr(
            sc_h["P_unit"], sc_h["S_unit"], sc_h["Z_unit"],
            ez_exact, f_star, f_p, i_zodi, i_ez3z, dark,
        )
        serr = abs(
            math.sqrt(rh["snr_1s_sq"]) - math.sqrt(re["snr_1s_sq"])
        ) / math.sqrt(re["snr_1s_sq"])
        max_snr_err = max(max_snr_err, serr)
        assert serr < 5.0e-3, (
            f"Wide VVC{charge} RL={r_l} {tname} d={dark}: SNR err={serr}"
        )
        snr_errs[f"d_{dark:.0e}"] = serr

    ez_sum_err = float(
        abs(ez_hyb_match.sum() - ez_exact.sum()) / ez_exact.sum()
    )
    key = f"VVC{charge}_RL_{r_l:.2f}_{tname}"
    rec = {
        "shift_x_ld": sx,
        "eta_p_fov": p_sum,
        "vvc_throughput": tvvc,
        "star_lenslets_vs_direct_rel_err": s_err,
        "ez_sum_rel_err": ez_sum_err,
        "snr_rel_errs": snr_errs,
    }
    print(
        f"   [{key}] star_diff={s_err:.2e}, ez_sum_err={ez_sum_err:.2e}, "
        f"max_snr_err={max_snr_err:.2e}",
        flush=True,
    )
    return key, rec, s_err, max_snr_err


def main() -> None:
    """Run all R=500 Tiers A+B physics checks and write physics_verification_r500.json."""
    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    mefs_sl = FqpmSlepianEngine()
    timings["init_fqpm_slepian_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mefs_wide = FqpmWideEngine()
    timings["init_fqpm_wide_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    vvc_unshifted = {
        4: VvcIfsEngine(charge=4, R_L=1.0, build_exozodi_bank=True),
        6: VvcIfsEngine(charge=6, R_L=1.0, build_exozodi_bank=True),
    }
    timings["init_vvc_unshifted_s"] = time.perf_counter() - t0

    print("1. Checking existing API backwards-compatibility...")
    t0 = time.perf_counter()
    res_compat = check_api_backwards_compat(mefs_sl, vvc_unshifted[4])
    timings["check_api_compat_s"] = time.perf_counter() - t0

    print("2. Checking FqpmWideEngine vs. FqpmSlepianEngine at Achird (R=100 & R=500)...")
    t0 = time.perf_counter()
    res_achird = check_fqpm_wide_vs_exact_achird(mefs_sl, mefs_wide)
    timings["check_fqpm_wide_achird_s"] = time.perf_counter() - t0
    print(f"   max rel err = {res_achird['max_rel_err']:.3e}")

    print("3. Checking FqpmWideEngine forward-vs-adjoint at 9.388 & 16.324 l/D...")
    t0 = time.perf_counter()
    res_wide_adj = check_fqpm_wide_adjoint_coupling(mefs_wide)
    timings["check_fqpm_wide_adjoint_s"] = time.perf_counter() - t0
    print(
        f"   max disc err = {res_wide_adj['max_disc_rel_err']:.3e}, "
        f"max rich err = {res_wide_adj['max_rich_rel_err']:.3e}"
    )

    print("4. Checking sub-l/D Lalande 21185 (0.978 l/D, r_star=0.0117)...")
    t0 = time.perf_counter()
    res_lalande = check_lalande_sub_ld(mefs_sl, vvc_unshifted)
    timings["check_lalande_sub_ld_s"] = time.perf_counter() - t0
    print(
        f"   MEFS KKT = {res_lalande['mefs_max_kkt_rel_err']:.3e}, "
        f"VVC max SNR err = {res_lalande['vvc_max_snr_rel_err']:.3e}"
    )

    print("5. Checking wide VvcIfsEngine (Nmax=124, shifted ROI, R_L=1.00 & 0.96)...")
    t0 = time.perf_counter()
    res_vvc_wide = check_vvc_wide_all(vvc_wide_zodi_fft_check=True)
    timings["check_vvc_wide_s"] = time.perf_counter() - t0
    print(
        f"   star conv = {res_vvc_wide['star_0p0758_conv_max_rel_err']:.3e}, "
        f"zodi FFT = {res_vvc_wide['zodi_rl0p96_fft_max_rel_err']:.3e}, "
        f"EZ hybrid max SNR err = {res_vvc_wide['max_ez_hybrid_vs_exact_snr_rel_err']:.3e}"
    )

    timings["total_s"] = time.perf_counter() - t_total
    all_passed = all(
        [
            res_compat["passed"],
            res_achird["passed"],
            res_wide_adj["passed"],
            res_lalande["passed"],
            res_vvc_wide["passed"],
        ]
    )
    assert all_passed

    summary = {
        "all_passed": all_passed,
        "fqpm_wide_config": {
            "n_fft": mefs_wide.n_fft,
            "r_pix": mefs_wide.r_pix,
            "n_sub_aa": mefs_wide.n_sub_aa,
            "use_richardson_ep": mefs_wide.use_richardson_ep,
            "slepian_K": mefs_wide.K,
        },
        "timings_s": timings,
        "api_backwards_compat": res_compat,
        "fqpm_wide_vs_exact_achird": res_achird,
        "fqpm_wide_adjoint_coupling": res_wide_adj,
        "lalande_21185_sub_ld": res_lalande,
        "vvc_wide_r500": res_vvc_wide,
    }

    out_path = (
        Path(__file__).resolve().parent
        / "output_r500_ab"
        / "physics_verification_r500.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(f"ALL R=500 CHECKS PASSED in {timings['total_s']:.2f} s. Wrote {out_path}")


if __name__ == "__main__":
    main()
