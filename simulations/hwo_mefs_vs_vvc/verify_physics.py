#!/usr/bin/env python3
"""Physics and numerical verification suite for MEFS (4QPM) and VVC4/VVC6 IFS models.

Runs all accuracy, reciprocity, optimality, alignment, and coffee FITS cross-checks,
writing structured diagnostics and pass/fail flags to output/physics_verification.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import numpy as np

from coronagraph_models import (
    COFFEE_DATA_DIR,
    DARK_CURRENT_GRID,
    IFS_PITCH_LD,
    FqpmSlepianEngine,
    VvcIfsEngine,
    disk_quadrature,
    exozodi_disk_quadrature,
    solve_ifs_snr,
    solve_mefs_fixed_contrast,
    solve_mefs_max_snr,
    vvc_lyot_field,
    vvc_star_psf_radial,
    vvc_throughput,
    vvc_zodi_unit,
)

# Physical constants for realistic HWO H-band test fluxes (from mefs_4qpm_sim.py)
AU_KM = 1.495978707e8
R_EARTH_KM = 6400.0
M_V_SUN = 4.83
ALBEDO_H = 0.22
MV_ZODI_MED = 22.95
MV_EXOZODI_1Z = 22.53
ZODI_H_RED = 1.30


def _test_flux_rates(
    rho_p: float,
    f_star: float = 5.0e6,
) -> tuple[float, float, float, float]:
    """Return realistic (f_star, f_p, i_zodi, i_ez3z) photon/s rates at separation rho_p."""
    c_p = ALBEDO_H * ((R_EARTH_KM / AU_KM) ** 2) / math.pi
    f_p = f_star * c_p
    zodi_per_ld2 = (
        ZODI_H_RED * (10.0 ** (-0.4 * (MV_ZODI_MED - M_V_SUN))) / (100.0 * (rho_p ** 2))
    )
    ez1_per_ld2 = (
        ZODI_H_RED * (10.0 ** (-0.4 * (MV_EXOZODI_1Z - M_V_SUN))) / (100.0 * (rho_p ** 2))
    )
    i_zodi = f_star * zodi_per_ld2
    i_ez3z = 3.0 * f_star * ez1_per_ld2
    return f_star, f_p, i_zodi, i_ez3z


def check_coffee_4qpm(engine: FqpmSlepianEngine) -> dict[str, Any]:
    """Verify exact 4QPM PSFs against coffee 4096x4096 FITS benchmarks."""
    pix_ld = 400.0 / 4096.0
    c129 = (np.arange(129) - 64) * pix_ld
    fx, fy = np.meshgrid(c129, c129)
    xs = fx.ravel()
    ys = fy.ravel()

    checks = [
        (0.01, "fig11/4QPM_k1.fits"),
        (1.00, "fig01/4QPM_s1.fits"),
        (2.00, "fig01/4QPM_s2.fits"),
        (3.00, "fig01/4QPM_s3.fits"),
        (4.00, "fig01/4QPM_s4.fits"),
    ]
    out: dict[str, Any] = {}
    min_corr = 1.0
    for sep, rel_path in checks:
        fpath = COFFEE_DATA_DIR / rel_path
        im_coffee = fits.getdata(fpath).astype(np.float64)
        xld = sep / math.sqrt(2.0)
        f_lyot = engine.fqpm_lyot_field_exact(xld, xld)
        wf = (math.sqrt(math.pi) / 2.0) * engine.w_p * f_lyot
        e_fp = np.empty(len(xs), dtype=np.complex128)
        for i0 in range(0, len(xs), 2048):
            phase = -1j * math.pi * (
                xs[i0 : i0 + 2048, None] * engine.u_p[None, :]
                + ys[i0 : i0 + 2048, None] * engine.v_p[None, :]
            )
            e_fp[i0 : i0 + 2048] = np.exp(phase) @ wf
        im_ours = (np.abs(e_fp) ** 2 * (pix_ld ** 2)).reshape(129, 129)[::-1, ::-1]
        corr = float(
            np.sum(im_ours * im_coffee)
            / (np.linalg.norm(im_ours) * np.linalg.norm(im_coffee))
        )
        min_corr = min(min_corr, corr)
        assert corr > 0.99998, f"4QPM coffee correlation failed for {rel_path}: {corr}"
        out[rel_path] = {
            "sep_ld": sep,
            "coffee_sum": float(im_coffee.sum()),
            "ours_sum": float(im_ours.sum()),
            "correlation": corr,
        }
    out["min_correlation"] = min_corr
    out["passed"] = min_corr > 0.99998
    return out


def check_coffee_ovc6() -> dict[str, Any]:
    """Verify exact Zernike VVC6 (R_L = 0.96) PSFs against coffee OVC6_s1..s4 FITS."""
    r_l = 0.96
    nr, na = 40, 128
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r_nodes = r_l * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = (r_l ** 2) * 0.5 * w_gl
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    u_p = (rr * np.cos(pp)).ravel()
    v_p = (rr * np.sin(pp)).ravel()
    w_p = np.broadcast_to(r_wts[:, None] / na, rr.shape).ravel()

    pix_ld = 400.0 / 4096.0
    c129 = (np.arange(129) - 64) * pix_ld
    fx, fy = np.meshgrid(c129, c129)
    xs = fx.ravel()
    ys = fy.ravel()

    out: dict[str, Any] = {}
    min_corr = 1.0
    for sep in (1, 2, 3, 4):
        rel_path = f"fig01/OVC6_s{sep}.fits"
        im_coffee = fits.getdata(COFFEE_DATA_DIR / rel_path).astype(np.float64)
        f_lyot = vvc_lyot_field(6, float(sep), 0.0, r_nodes, phis, Nmax=64).ravel()
        wf = (math.sqrt(math.pi) / 2.0) * w_p * f_lyot
        e_fp = np.empty(len(xs), dtype=np.complex128)
        for i0 in range(0, len(xs), 2048):
            phase = -1j * math.pi * (
                xs[i0 : i0 + 2048, None] * u_p[None, :]
                + ys[i0 : i0 + 2048, None] * v_p[None, :]
            )
            e_fp[i0 : i0 + 2048] = np.exp(phase) @ wf
        im_ours = (np.abs(e_fp) ** 2 * (pix_ld ** 2)).reshape(129, 129)[::-1, ::-1]
        corr = float(
            np.sum(im_ours * im_coffee)
            / (np.linalg.norm(im_ours) * np.linalg.norm(im_coffee))
        )
        min_corr = min(min_corr, corr)
        assert corr > 0.99999, f"OVC6 coffee correlation failed for {rel_path}: {corr}"
        out[rel_path] = {
            "sep_ld": float(sep),
            "coffee_sum": float(im_coffee.sum()),
            "ours_sum": float(im_ours.sum()),
            "correlation": corr,
        }
    out["min_correlation"] = min_corr
    out["passed"] = min_corr > 0.99999
    return out


def check_vvc_star_scaling() -> dict[str, Any]:
    """Verify VVC4 r_star^4 and VVC6 r_star^6 analytical stellar leakage scaling."""
    q_arr = np.array([0.5, 1.5, 3.0], dtype=np.float64)
    out: dict[str, Any] = {}
    max_rel_err = 0.0

    for charge, power in ((4, 4), (6, 6)):
        expected_ratio = float(2 ** power)
        for r_l in (1.0, 0.96):
            i1 = vvc_star_psf_radial(charge, 0.005, q_arr, R_L=r_l)
            i2 = vvc_star_psf_radial(charge, 0.010, q_arr, R_L=r_l)
            ratio = i2 / i1
            rel_err = float(np.max(np.abs(ratio - expected_ratio) / expected_ratio))
            max_rel_err = max(max_rel_err, rel_err)
            assert rel_err < 1.0e-3, (
                f"VVC{charge} R_L={r_l} scaling error too large: {rel_err}"
            )
            key = f"VVC{charge}_RL_{r_l:.2f}"
            out[key] = {
                "expected_ratio": expected_ratio,
                "measured_ratios": ratio.tolist(),
                "max_rel_err": rel_err,
            }
    out["max_rel_err"] = max_rel_err
    out["passed"] = max_rel_err < 1.0e-3
    return out


def check_fqpm_adjoint_wide_sep(engine: FqpmSlepianEngine) -> dict[str, Any]:
    """Verify forward-vs-adjoint coupling and fit residuals at 1.12, 2.0, 3.94 l/D."""
    out: dict[str, Any] = {}
    max_fit_resid = 0.0
    max_coupling_rel_err = 0.0
    max_ez_cov_rel_err = 0.0

    for rho_p in (1.12, 2.0, 3.94):
        scene = engine.build_scene_matrices(rho_p=rho_p, r_star=0.01)
        f_star, f_p, i_zodi, i_ez3z = _test_flux_rates(rho_p)
        sol_snr = solve_mefs_max_snr(
            scene["e_p"],
            scene["C_star"],
            scene["C_zodi"],
            scene["C_ez"],
            f_star,
            f_p,
            i_zodi,
            i_ez3z,
            dark=1.0e-4,
        )
        w_opt = sol_snr["w"]
        xp, yp = scene["xp"], scene["yp"]
        g_pup, fit_resid = engine.build_adjoint_pupil_field(w_opt, xp, yp)
        max_fit_resid = max(max_fit_resid, fit_resid, scene["adjoint_max_fit_resid"])
        assert fit_resid < 1.0e-5, f"fit_resid failed at rho_p={rho_p}: {fit_resid}"
        assert scene["adjoint_max_fit_resid"] < 1.0e-5

        test_pts = [
            (xp, yp, "planet"),
            (0.01 / math.sqrt(2.0), 0.01 / math.sqrt(2.0), "star_limb"),
            (0.5 / math.sqrt(2.0), 0.5 / math.sqrt(2.0), "0.5_ld_diag"),
            (rho_p, 0.0, "xaxis"),
            (-xp, -yp, "opposite"),
        ]
        pt_checks: dict[str, dict[str, float]] = {}
        f_ap_k = scene["F_ap_K"]
        for tx, ty, label in test_pts:
            e_fwd = f_ap_k @ (engine.sqrt_wp * engine.fqpm_lyot_field_exact(tx, ty))
            t_fwd = float(abs(np.vdot(w_opt, e_fwd)) ** 2)
            t_adj = float(
                engine.eval_sky_coupling_pts(
                    np.array([tx]), np.array([ty]), g_pup
                )[0]
            )
            rel_err = abs(t_fwd - t_adj) / max(t_fwd, 1.0e-30)
            max_coupling_rel_err = max(max_coupling_rel_err, rel_err)
            assert rel_err < 1.0e-5, (
                f"Forward-adjoint mismatch at rho_p={rho_p} ({label}): {rel_err}"
            )
            pt_checks[label] = {"fwd": t_fwd, "adj": t_adj, "rel_err": rel_err}

        # Verify C_ez matrix expectation equals direct sky quadrature
        xs_ez, ys_ez, wt_ez, _ = exozodi_disk_quadrature(
            hz_ld=rho_p, disk_pa_deg=45.0, nr=48, na=72
        )
        t_ez = engine.eval_sky_coupling_pts(xs_ez, ys_ez, g_pup)
        om_ez_direct = float(np.sum(wt_ez * t_ez))
        ez_cov_err = abs(sol_snr["omega_ez1z"] - om_ez_direct) / om_ez_direct
        max_ez_cov_rel_err = max(max_ez_cov_rel_err, ez_cov_err)
        assert ez_cov_err < 1.0e-10

        out[f"rho_{rho_p:.2f}"] = {
            "w_opt_fit_resid": fit_resid,
            "slepian_max_fit_resid": scene["adjoint_max_fit_resid"],
            "point_checks": pt_checks,
            "omega_ez_cov_vs_direct_rel_err": ez_cov_err,
        }

    out["max_fit_resid"] = max_fit_resid
    out["max_coupling_rel_err"] = max_coupling_rel_err
    out["max_ez_cov_rel_err"] = max_ez_cov_rel_err
    out["passed"] = max_fit_resid < 1.0e-5 and max_coupling_rel_err < 1.0e-5
    return out


def check_vvc_zodi_reciprocity() -> dict[str, Any]:
    """Verify VVC4 & VVC6 zodi reciprocity (R_L=1.0, 0.96) vs 4096x4096 2D sky grid."""
    q_test = np.array([1.5, 3.5, 6.0], dtype=np.float64)
    n_fft = 4096
    r_pix = 128.0
    yy, xx = np.mgrid[:n_fft, :n_fft] - n_fft // 2
    rr = np.hypot(xx, yy) / r_pix
    p_ent = rr <= 1.0
    psi_f = np.arctan2(yy, xx)
    norm_ent = float(np.sum(p_ent))

    out: dict[str, Any] = {}
    max_rel_err = 0.0
    max_thru_rel_err = 0.0

    for charge in (4, 6):
        # Analytical reciprocity check for R_L = 1.0: I_zodi_unit(q) == T_VVC(q)
        iz_rl1 = vvc_zodi_unit(charge, q_test, R_L=1.0, Nmax=72)
        t_vvc = np.array([vvc_throughput(charge, float(qv), R_L=1.0, Nmax=72) for qv in q_test])
        thru_err = float(np.max(np.abs(iz_rl1 - t_vvc) / t_vvc))
        max_thru_rel_err = max(max_thru_rel_err, thru_err)
        assert thru_err < 1.0e-12

        mask_v = np.exp(-1j * charge * psi_f)
        mask_v[n_fft // 2, n_fft // 2] = 0.0
        for r_l in (1.0, 0.96):
            p_lyot = (rr <= r_l).astype(np.float64)
            iz_exact = vvc_zodi_unit(charge, q_test, R_L=r_l, Nmax=60)
            iz_2d = []
            for qv in q_test:
                e_l = p_lyot * np.exp(1j * math.pi * float(qv) * (xx / r_pix))
                e_f = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(e_l))) * mask_v
                e_p = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(e_f)))
                iz_2d.append(float(np.sum(np.abs(e_p[p_ent]) ** 2) / norm_ent))
            iz_2d_arr = np.array(iz_2d, dtype=np.float64)
            rel_errs = np.abs(iz_exact - iz_2d_arr) / iz_exact
            case_max = float(np.max(rel_errs))
            max_rel_err = max(max_rel_err, case_max)
            assert case_max < 5.0e-3, (
                f"VVC{charge} R_L={r_l} zodi reciprocity err={case_max}"
            )
            out[f"VVC{charge}_RL_{r_l:.2f}"] = {
                "q_ld": q_test.tolist(),
                "I_zodi_reciprocity": iz_exact.tolist(),
                "I_zodi_2d_wide_fft": iz_2d_arr.tolist(),
                "rel_errs": rel_errs.tolist(),
                "max_rel_err": case_max,
            }

    out["rl1_vs_t_vvc_max_rel_err"] = max_thru_rel_err
    out["max_rel_err"] = max_rel_err
    out["passed"] = max_rel_err < 5.0e-3
    return out


def check_vvc_exozodi_bank(
    engines: dict[int, VvcIfsEngine],
) -> dict[str, Any]:
    """Verify VVC4 & VVC6 exozodi PSF bank vs brute-force exact Zernike integration."""
    out: dict[str, Any] = {}
    max_snr_rel_err = 0.0
    max_ez_sum_rel_err = 0.0

    for charge in (4, 6):
        eng = engines[charge]
        for rho_p in (1.12, 1.80, 3.94):
            f_star, f_p, i_zodi, i_ez3z = _test_flux_rates(rho_p)
            p_unit = eng.planet_lenslets(rho_p, 0.0)
            s_unit = eng.star_lenslets(0.01)
            ez_bank = eng.exozodi_lenslets_bank(rho_p)
            ez_exact = eng.exozodi_lenslets_exact(rho_p, nr=48, na=64)

            sum_err = float(abs(ez_bank.sum() - ez_exact.sum()) / ez_exact.sum())
            max_ez_sum_rel_err = max(max_ez_sum_rel_err, sum_err)

            snr_errs: dict[str, float] = {}
            for dark in DARK_CURRENT_GRID:
                res_b = solve_ifs_snr(
                    p_unit, s_unit, eng.Z_unit, ez_bank, f_star, f_p, i_zodi, i_ez3z, dark
                )
                res_e = solve_ifs_snr(
                    p_unit, s_unit, eng.Z_unit, ez_exact, f_star, f_p, i_zodi, i_ez3z, dark
                )
                snr_b = math.sqrt(res_b["snr_1s_sq"])
                snr_e = math.sqrt(res_e["snr_1s_sq"])
                s_err = abs(snr_b - snr_e) / snr_e
                max_snr_rel_err = max(max_snr_rel_err, s_err)
                assert s_err < 5.0e-3, (
                    f"VVC{charge} rho={rho_p} d={dark} bank SNR err={s_err}"
                )
                snr_errs[f"d_{dark:.0e}"] = s_err

            out[f"VVC{charge}_rho_{rho_p:.2f}"] = {
                "ez_sum_rel_err": sum_err,
                "snr_rel_errs": snr_errs,
            }

    out["max_snr_rel_err"] = max_snr_rel_err
    out["max_ez_sum_rel_err"] = max_ez_sum_rel_err
    out["passed"] = max_snr_rel_err < 5.0e-3
    return out


def check_mefs_global_optimality(engine: FqpmSlepianEngine) -> dict[str, Any]:
    """Verify MEFS KKT residual < 1e-8 and 500 random unit-sphere perturbations."""
    rng = np.random.default_rng(12345)
    out: dict[str, Any] = {}
    max_kkt_err = 0.0
    max_pert_excess = -math.inf

    for rho_p in (1.12, 2.0, 3.94):
        scene = engine.build_scene_matrices(rho_p=rho_p, r_star=0.01)
        f_star, f_p, i_zodi, i_ez3z = _test_flux_rates(rho_p)
        ep = scene["e_p"]
        cs = scene["C_star"]
        cz = scene["C_zodi"]
        cez = scene["C_ez"]
        k_dim = len(ep)

        # Also check fixed-contrast C=1e9 helper works cleanly
        fc_res = solve_mefs_fixed_contrast(
            ep, cs, cz, cez, target_contrast=1.0e9,
            f_star=f_star, f_p=f_p, i_zodi=i_zodi, i_ez3z=i_ez3z, dark=1.0e-4,
        )
        assert abs(fc_res["raw_contrast"] - 1.0e9) / 1.0e9 < 1.0e-6

        case_kkt: dict[str, float] = {}
        case_pert: dict[str, float] = {}
        for dark in DARK_CURRENT_GRID:
            sol = solve_mefs_max_snr(ep, cs, cz, cez, f_star, f_p, i_zodi, i_ez3z, dark)
            kkt_err = sol["kkt_rel_err"]
            max_kkt_err = max(max_kkt_err, kkt_err)
            assert kkt_err < 1.0e-8, (
                f"KKT residual failed at rho={rho_p}, dark={dark}: {kkt_err}"
            )
            case_kkt[f"d_{dark:.0e}"] = kkt_err

            # 500 perturbations on the unit sphere (local + global)
            w_opt = sol["w"]
            snr_opt = sol["snr_1s_sq"]
            m_bg = (
                f_star * cs + i_zodi * cz + i_ez3z * cez + dark * np.eye(k_dim)
            )
            best_pert = 0.0
            for idx_p in range(500):
                scale = (10.0 ** (-5.0 + 4.0 * (idx_p / 249.0))) if idx_p < 250 else 1.0
                dv = rng.standard_normal(k_dim) + 1j * rng.standard_normal(k_dim)
                w_cand = (w_opt + scale * dv) if idx_p < 250 else dv
                w_cand /= np.linalg.norm(w_cand)
                p_c = float(abs(np.vdot(w_cand, ep)) ** 2)
                b_c = float(np.real(np.vdot(w_cand, m_bg @ w_cand)))
                tot_c = f_p * p_c + b_c
                snr_c = ((f_p * p_c) ** 2) / tot_c if tot_c > 0.0 else 0.0
                best_pert = max(best_pert, snr_c)

            excess = (best_pert / snr_opt) - 1.0
            max_pert_excess = max(max_pert_excess, excess)
            assert excess <= 1.0e-13, (
                f"Random perturbation beat w_opt at rho={rho_p}, d={dark}: {excess}"
            )
            case_pert[f"d_{dark:.0e}"] = excess

        out[f"rho_{rho_p:.2f}"] = {
            "kkt_rel_errs": case_kkt,
            "max_pert_excess": case_pert,
            "fixed_1e9_eta_p": fc_res["eta_p"],
        }

    out["max_kkt_rel_err"] = max_kkt_err
    out["max_pert_excess"] = max_pert_excess
    out["passed"] = max_kkt_err < 1.0e-8 and max_pert_excess <= 1.0e-13
    return out


def check_ifs_sublenslet_alignment(
    engines_aligned: dict[int, VvcIfsEngine],
) -> dict[str, Any]:
    """Verify IFS sub-lenslet alignment sensitivity < 1% in t_10 (center vs corner)."""
    out: dict[str, Any] = {}
    max_t10_rel_diff = 0.0
    half_pitch = 0.5 * IFS_PITCH_LD

    for charge in (4, 6):
        eng_base = engines_aligned[charge]
        for rho_p in (1.12, 1.80, 3.94):
            f_star, f_p, i_zodi, i_ez3z = _test_flux_rates(rho_p)
            # Align lenslet grid so planet (rho_p, 0) lies exactly on a lenslet center,
            # then shift by (Delta/2, Delta/2) so it lies on a 4-lenslet corner vertex.
            sx_center = rho_p - round(rho_p / IFS_PITCH_LD) * IFS_PITCH_LD
            eng_c = VvcIfsEngine(
                charge=charge,
                R_L=1.0,
                shift_x=sx_center,
                shift_y=0.0,
                source_engine=eng_base,
            )
            eng_v = VvcIfsEngine(
                charge=charge,
                R_L=1.0,
                shift_x=sx_center + half_pitch,
                shift_y=half_pitch,
                source_engine=eng_base,
            )

            sc_c = eng_c.build_scene_lenslets(rho_p, 0.01, use_bank=True)
            sc_v = eng_v.build_scene_lenslets(rho_p, 0.01, use_bank=True)

            diffs: dict[str, float] = {}
            for dark in DARK_CURRENT_GRID:
                res_c = solve_ifs_snr(
                    sc_c["P_unit"],
                    sc_c["S_unit"],
                    sc_c["Z_unit"],
                    sc_c["EZ_unit"],
                    f_star,
                    f_p,
                    i_zodi,
                    i_ez3z,
                    dark,
                )
                res_v = solve_ifs_snr(
                    sc_v["P_unit"],
                    sc_v["S_unit"],
                    sc_v["Z_unit"],
                    sc_v["EZ_unit"],
                    f_star,
                    f_p,
                    i_zodi,
                    i_ez3z,
                    dark,
                )
                rel = abs(res_v["t_10"] - res_c["t_10"]) / res_c["t_10"]
                max_t10_rel_diff = max(max_t10_rel_diff, rel)
                assert rel < 0.01, (
                    f"Alignment sensitivity >= 1% for VVC{charge} rho={rho_p}: {rel}"
                )
                diffs[f"d_{dark:.0e}"] = rel

            # Also record unshifted baseline engine throughput at (rho_p, 0)
            p_base = eng_base.planet_lenslets(rho_p, 0.0)
            out[f"VVC{charge}_rho_{rho_p:.2f}"] = {
                "t10_rel_diffs_center_vs_corner": diffs,
                "eta_p_fov_unshifted": float(p_base.sum()),
            }

    out["max_t10_rel_diff"] = max_t10_rel_diff
    out["passed"] = max_t10_rel_diff < 0.01
    return out


def main() -> None:
    """Execute full verification suite and save physics_verification.json."""
    t_total = time.time()
    timings: dict[str, float] = {}

    t0 = time.time()
    mefs_engine = FqpmSlepianEngine()
    timings["init_fqpm_slepian_engine_s"] = time.time() - t0

    t0 = time.time()
    vvc_engines = {
        4: VvcIfsEngine(charge=4, R_L=1.0, build_exozodi_bank=True),
        6: VvcIfsEngine(charge=6, R_L=1.0, build_exozodi_bank=True),
    }
    timings["init_vvc4_vvc6_ifs_engines_s"] = time.time() - t0

    print("1. Checking coffee 4QPM_k1 and 4QPM_s1..s4...")
    t0 = time.time()
    res_4qpm_coffee = check_coffee_4qpm(mefs_engine)
    timings["check_coffee_4qpm_s"] = time.time() - t0
    print(f"   min corr = {res_4qpm_coffee['min_correlation']:.8f}")

    print("2. Checking coffee OVC6_s1..s4 (R_L=0.96)...")
    t0 = time.time()
    res_ovc6_coffee = check_coffee_ovc6()
    timings["check_coffee_ovc6_s"] = time.time() - t0
    print(f"   min corr = {res_ovc6_coffee['min_correlation']:.8f}")

    print("3. Checking VVC4 r_star^4 & VVC6 r_star^6 scaling...")
    t0 = time.time()
    res_star_scaling = check_vvc_star_scaling()
    timings["check_vvc_star_scaling_s"] = time.time() - t0
    print(f"   max rel err = {res_star_scaling['max_rel_err']:.3e}")

    print("4. Checking 4QPM forward-vs-adjoint coupling at 1.12, 2.0, 3.94 l/D...")
    t0 = time.time()
    res_fqpm_adj = check_fqpm_adjoint_wide_sep(mefs_engine)
    timings["check_fqpm_adjoint_s"] = time.time() - t0
    print(
        f"   max fit_resid = {res_fqpm_adj['max_fit_resid']:.3e}, "
        f"max fwd-adj rel err = {res_fqpm_adj['max_coupling_rel_err']:.3e}"
    )

    print("5. Checking VVC4 & VVC6 zodi reciprocity (R_L=1.0, 0.96) vs 4096x4096 FFT...")
    t0 = time.time()
    res_vvc_zodi = check_vvc_zodi_reciprocity()
    timings["check_vvc_zodi_reciprocity_s"] = time.time() - t0
    print(f"   max rel err = {res_vvc_zodi['max_rel_err']:.3e}")

    print("6. Checking VVC4 & VVC6 exozodi bank vs brute-force exact Zernike...")
    t0 = time.time()
    res_vvc_ez = check_vvc_exozodi_bank(vvc_engines)
    timings["check_vvc_exozodi_bank_s"] = time.time() - t0
    print(f"   max SNR rel err = {res_vvc_ez['max_snr_rel_err']:.3e}")

    print("7. Checking MEFS global optimality (KKT + 500 unit-sphere perturbations)...")
    t0 = time.time()
    res_mefs_opt = check_mefs_global_optimality(mefs_engine)
    timings["check_mefs_global_optimality_s"] = time.time() - t0
    print(
        f"   max KKT err = {res_mefs_opt['max_kkt_rel_err']:.3e}, "
        f"max pert excess = {res_mefs_opt['max_pert_excess']:.3e}"
    )

    print("8. Checking IFS sub-lenslet alignment sensitivity (< 1% in t_10)...")
    t0 = time.time()
    res_ifs_align = check_ifs_sublenslet_alignment(vvc_engines)
    timings["check_ifs_alignment_s"] = time.time() - t0
    print(f"   max t_10 rel diff = {res_ifs_align['max_t10_rel_diff']:.3e}")

    timings["total_s"] = time.time() - t_total

    all_passed = all(
        [
            res_4qpm_coffee["passed"],
            res_ovc6_coffee["passed"],
            res_star_scaling["passed"],
            res_fqpm_adj["passed"],
            res_vvc_zodi["passed"],
            res_vvc_ez["passed"],
            res_mefs_opt["passed"],
            res_ifs_align["passed"],
        ]
    )
    assert all_passed

    summary = {
        "all_passed": all_passed,
        "slepian_K": mefs_engine.K,
        "timings_s": timings,
        "coffee_4qpm": res_4qpm_coffee,
        "coffee_ovc6": res_ovc6_coffee,
        "vvc_star_scaling": res_star_scaling,
        "fqpm_adjoint_wide_sep": res_fqpm_adj,
        "vvc_zodi_reciprocity": res_vvc_zodi,
        "vvc_exozodi_bank_vs_exact": res_vvc_ez,
        "mefs_global_optimality": res_mefs_opt,
        "ifs_sublenslet_alignment": res_ifs_align,
    }

    out_path = Path(__file__).resolve().parent / "output" / "physics_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"ALL CHECKS PASSED in {timings['total_s']:.2f} s. Wrote {out_path}")


if __name__ == "__main__":
    main()
