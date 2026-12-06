#!/usr/bin/env python3
"""Verify all 7 physics, gradient, regression, and Monte Carlo suites."""

from __future__ import annotations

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

BASELINE_DIR = Path("/home/guyon/src/MEFS/simulations/hwo_mefs_vs_vvc")
BASELINE_CMP = BASELINE_DIR / "output_r500_ab" / "hwo_tier_ab_r500_comparison.json"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from coronagraph_models import (  # noqa: E402
    FqpmSlepianEngine,
    FqpmWideEngine,
    VvcIfsEngine,
    solve_ifs_snr,
    solve_mefs_max_snr,
)
from optics_core import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    Stage1HankelEvaluator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_fpm_bandavg.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
SURVEY_JSON = OUT_DIR / "survey_3way_r500.json"
ALL98_NPZ = OUT_DIR / "all98_maps.npz"
SHOW_NPZ = OUT_DIR / "showcase_deep_maps.npz"
OUT_JSON = OUT_DIR / "physics_verification_3way.json"


def check_new_gradients_fd() -> dict[str, Any]:
    """Suite 1: Central FD checks (eps=1e-5) on both new bandavg gradients."""
    eps = 1.0e-5
    lams = np.geomspace(1.0, 1.8, 7)
    ev = Stage1HankelEvaluator(lams, s_min=0.8, s_max=5.2, n_s=89, n_q_ring=14)
    rng = np.random.default_rng(123)
    n_r = 6
    x0 = np.concatenate([rng.normal(0.0, 0.4, n_r + 1), rng.uniform(-2.0, 2.0, n_r)])
    _, grad_s1 = ev.obj_and_grad_bandavg(
        x0, n_r, c_bg_ref=2.0e-5, alpha_star=1.0, h_reg=1.0e-5, w_minimax=0.05
    )
    fd_s1 = np.zeros_like(x0)
    for idx in range(len(x0)):
        xp, xm = x0.copy(), x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        vp, _ = ev.obj_and_grad_bandavg(
            xp, n_r, c_bg_ref=2.0e-5, alpha_star=1.0, h_reg=1.0e-5, w_minimax=0.05
        )
        vm, _ = ev.obj_and_grad_bandavg(
            xm, n_r, c_bg_ref=2.0e-5, alpha_star=1.0, h_reg=1.0e-5, w_minimax=0.05
        )
        fd_s1[idx] = (vp - vm) / (2.0 * eps)
    s1_rel = float(np.linalg.norm(grad_s1 - fd_s1) / max(np.linalg.norm(fd_s1), 1.0e-30))

    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)["selected_design"]
    d3 = np.load(STAGE3_NPZ)
    prop = DualDmCpmPropagator(
        np.array(s1["radii_ref_ld"], dtype=np.float64),
        np.array(s1["heights_um"], dtype=np.float64),
        r_lyot=R_LYOT_DEFAULT,
        n_grid=256,
        n_pup=96,
    )
    lams_c = np.array([sb["lam_c"] for sb in build_subbands()[:5]], dtype=np.float64)
    loss_fn = prop.make_dm_bandavg_loss_fn(
        lams_c, rho_ref=1.6, z1_m=float(d3["z1_m"]), z2_m=float(d3["z2_m"]),
        c_bg_ref=2.0e-6, gamma_star=1.0, w_core=0.5, reg_stroke=1.0, n_dh=36,
    )
    a_init = np.concatenate([d3["a1_all_um"][3].ravel(), d3["a2_all_um"][3].ravel()])
    _, g_dm = loss_fn(a_init)
    idxs = [105, 341, 495, 650, 811, 1130, 1365, 1519, 1690, 1890]
    g_an = g_dm[idxs]
    g_fd = np.empty(len(idxs), dtype=np.float64)
    for ii, k in enumerate(idxs):
        xp, xm = a_init.copy(), a_init.copy()
        xp[k] += eps
        xm[k] -= eps
        g_fd[ii] = (loss_fn(xp)[0] - loss_fn(xm)[0]) / (2.0 * eps)
    dm_rel = float(np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_fd), 1.0e-30))
    passed = bool(s1_rel < 1.0e-7 and dm_rel < 1.0e-8)
    return {
        "stage1_bandavg_fd_rel_err": s1_rel,
        "dm_bandavg_fd_rel_err": dm_rel,
        "passed": passed,
    }


def check_stage1_1d_vs_2d() -> dict[str, Any]:
    """Suite 2: Verify Stage-1 1D Hankel vs 2D Babinet MFT across 20 sub-bands."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    sel = s1["selected_design"]
    xv = s1["xval_2d_20_subbands"]
    lams_c = np.array(xv["lams_c_um"], dtype=np.float64)
    radii = np.array(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.array(sel["heights_um"], dtype=np.float64)

    ev = Stage1HankelEvaluator(
        lams_c, r_lyot=R_LYOT_DEFAULT, r_max_ref=max(float(radii[-1]) + 0.02, 2.0),
        s_min=0.0, s_max=4.5, n_s=91, n_r_lyot=80, n_q_ring=16,
    )
    res_1d = ev.evaluate(radii, heights)
    lyot_diff = float(
        np.max(np.abs(np.array(xv["lyot_energy_2d"]) - res_1d["lyot_energy_per_lam"]))
    )
    peak_diff = float(xv["max_1d_vs_2d_peak_rel_diff"])
    passed = bool(peak_diff < 0.025 and lyot_diff < 1.0e-3)
    return {
        "max_1d_vs_2d_peak_rel_diff": peak_diff,
        "max_lyot_energy_abs_diff": lyot_diff,
        "passed": passed,
    }


def check_dm_reciprocity_parseval() -> dict[str, Any]:
    """Suite 3: Slepian reciprocity, FFT wraparound, Airy EE, and Parseval zodi."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        sel = json.load(fp)["selected_design"]
    d3 = np.load(STAGE3_NPZ)
    radii = np.array(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.array(sel["heights_um"], dtype=np.float64)
    a1 = d3["a1_all_um"][3]
    a2 = d3["a2_all_um"][3]
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])

    prop = DualDmCpmPropagator(radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96)
    mefs = BroadbandMefsEngine(prop)
    lam_f, lam_c, rho_ref = 1.672, 1.672, float(d3["rhos_ref_ld"][3])

    # Slepian reciprocity
    g_pup = prop.backprop_slepian_modes(
        mefs.Q_K, mefs.dx_ap, mefs.dy_ap, mefs.sqrt_dA_ap,
        lam_f, lam_c, rho_ref, a1, a2, z1_m, z2_m,
    )
    rng = np.random.default_rng(77)
    e_rand = (rng.normal(size=prop.n_grid ** 2) + 1j * rng.normal(size=prop.n_grid ** 2)).reshape(
        prop.n_grid, prop.n_grid
    )
    e_in = e_rand * prop.p_ent
    e_lyot, wrap = prop.propagate_to_lyot(e_in, lam_f, a1, a2, z1_m, z2_m)
    xp_loc = rho_ref * (LAM_REF_UM / lam_f)
    # Direct focal inner product with Q_K via MFT (w_pix since e_lyot already carries l_stop)
    phase_fp = -1j * math.pi * (
        (xp_loc + mefs.dx_ap)[:, None] * prop.u_lyot[None, :]
        + mefs.dy_ap[:, None] * prop.v_lyot[None, :]
    )
    e_fp_ap = (
        (math.sqrt(math.pi) / 2.0)
        * (np.exp(phase_fp) @ (prop.w_pix * e_lyot[prop.lyot_mask]))
        * mefs.sqrt_dA_ap
    )
    c_fwd = mefs.Q_K.conj().T @ e_fp_ap
    c_adj = (g_pup.conj().T * prop.w_ent[None, :]) @ e_rand[prop.ent_mask]
    recip_err = float(np.linalg.norm(c_fwd - c_adj) / max(np.linalg.norm(c_fwd), 1.0e-30))

    # Airy encircled energy (r_lyot=1.05 so l_stop=1 on p_ent; integrate with w_pix)
    prop0 = DualDmCpmPropagator(
        np.array([1.0]), np.array([0.0]), r_lyot=1.05, n_grid=256, n_pup=96
    )
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    el0, _ = prop0.propagate_to_lyot(prop0.p_ent.astype(np.complex128), 1.65, a0, a0, 0.0, 0.0)
    dx_a, dy_a, w_a = disk_quadrature(36, 96, radius=1.22)
    ph_a = -1j * math.pi * (
        dx_a[:, None] * prop0.u_lyot[None, :] + dy_a[:, None] * prop0.v_lyot[None, :]
    )
    ef_a = (math.sqrt(math.pi) / 2.0) * (np.exp(ph_a) @ (prop0.w_pix * el0[prop0.lyot_mask]))
    ee_num = float((math.pi * 1.22 ** 2) * np.sum(w_a * (np.abs(ef_a) ** 2)))
    from scipy.special import j0 as _j0, j1 as _j1
    ee_ex = float(1.0 - _j0(math.pi * 1.22) ** 2 - _j1(math.pi * 1.22) ** 2)
    airy_err = abs(ee_num - ee_ex) / ee_ex

    # Exact discrete Parseval zodi over full Nyquist Brillouin zone [-n_pup/2, n_pup/2)^2
    c_zodi_p = (4.0 / math.pi) * (g_pup.conj().T @ (prop.w_ent_parseval[:, None] * g_pup))
    zodi_p = float(np.real(np.trace(c_zodi_p)))
    n_fft = 256
    df = 2.0 / prop.dx_pup
    dA_fft = (df / n_fft) ** 2
    buf = np.zeros((g_pup.shape[1], n_fft, n_fft), dtype=np.complex128)
    buf[:, prop.ent_mask] = (prop.w_ent[:, None] * np.conj(g_pup)).T
    sky_f = np.fft.fft2(buf, axes=(-2, -1))
    zodi_sky = float(dA_fft * np.sum(np.abs(sky_f) ** 2))
    fx = np.fft.fftfreq(n_fft, d=1.0 / df)
    fxx, fyy = np.meshgrid(fx, fx, indexing="ij")
    sky_int = np.sum(np.abs(sky_f) ** 2, axis=0)
    zodi_r35_frac = float(dA_fft * np.sum(sky_int[(fxx ** 2 + fyy ** 2) <= (35.0 ** 2)])) / zodi_p
    zodi_err = abs(zodi_p - zodi_sky) / max(zodi_sky, 1.0e-12)

    passed = bool(
        recip_err < 1.0e-12
        and wrap < 1.0e-4
        and airy_err < 1.0e-3
        and zodi_err < 1.0e-12
        and zodi_r35_frac > 0.995
    )
    return {
        "slepian_reciprocity_rel_err": recip_err,
        "wraparound_frac": float(wrap),
        "airy_ee_rel_err": airy_err,
        "parseval_zodi_rel_err": zodi_err,
        "zodi_r35_captured_frac": zodi_r35_frac,
        "passed": passed,
    }


def check_baseline_1p65_regression() -> dict[str, Any]:
    """Suite 4: Verify 4QPM/MEFS & VVC4/6+IFS match R=500 1.65um baselines <1e-4."""
    with BASELINE_CMP.open("r", encoding="utf-8") as fp:
        base_targets = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}

    check_tics = (166646191, 101641846, 259237827, 38511251, 471011144)
    fq_s = FqpmSlepianEngine()
    fq_w = FqpmWideEngine()
    v4_u = VvcIfsEngine(charge=4, R_L=1.0, Nmax=76, build_exozodi_bank=True)
    v6_u = VvcIfsEngine(charge=6, R_L=1.0, Nmax=76, build_exozodi_bank=True)

    max_err_4q = 0.0
    max_err_v4 = 0.0
    max_err_v6 = 0.0
    for tic in check_tics:
        tgt = cat_targets[tic]
        ref = base_targets[tic]["dark_currents"]["1e-4"]
        rho_p = float(tgt["rho_p_ld"])
        r_star = float(tgt["r_star_ld"])
        fs, fp_r = float(tgt["f_star_eps"]), float(tgt["f_planet_eps"])
        iz, ie = float(tgt["i_zodi_ld2_eps"]), float(tgt["i_ez3z_ld2_eps"])

        fe = fq_w if rho_p > 4.2 else fq_s
        sc_f = fe.build_scene_matrices(rho_p, r_star)
        t_4q = (
            float(
                solve_mefs_max_snr(
                    sc_f["e_p"], sc_f["C_star"], sc_f["C_zodi"], sc_f["C_ez"],
                    fs, fp_r, iz, ie, 1.0e-4,
                )["t_10"]
            )
            / 3600.0
        )
        max_err_4q = max(max_err_4q, abs(t_4q - ref["t_mefs_opt_hr"]) / ref["t_mefs_opt_hr"])

        for ch, ueng, rkey, emax_k in (
            (4, v4_u, "t_vvc4_hr", "v4"),
            (6, v6_u, "t_vvc6_hr", "v6"),
        ):
            if rho_p <= 4.2:
                ev = ueng
            else:
                ev = VvcIfsEngine(
                    charge=ch, R_L=1.0, Nmax=124, nr_lyot=96,
                    shift_x=VvcIfsEngine.recommended_shift_x(rho_p),
                    build_exozodi_bank=False,
                )
            sc_v = ev.build_scene_lenslets(rho_p, r_star, use_bank=True)
            t_v = (
                float(
                    solve_ifs_snr(
                        sc_v["P_unit"], sc_v["S_unit"], sc_v["Z_unit"], sc_v["EZ_unit"],
                        fs, fp_r, iz, ie, 1.0e-4,
                    )["t_10"]
                )
                / 3600.0
            )
            err = abs(t_v - ref[rkey]) / ref[rkey]
            if emax_k == "v4":
                max_err_v4 = max(max_err_v4, err)
            else:
                max_err_v6 = max(max_err_v6, err)

    passed = bool(max(max_err_4q, max_err_v4, max_err_v6) < 1.0e-4)
    return {
        "max_4qpm_rel_diff": max_err_4q,
        "max_vvc4_rel_diff": max_err_v4,
        "max_vvc6_rel_diff": max_err_v6,
        "passed": passed,
    }


def check_achromatic_quadrature() -> dict[str, Any]:
    """Suite 5: 1-pt lam_c vs 5-pt GL quadrature check for achromatic 4QPM & VVC."""
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    tgt = cat_targets[101641846]  # 61 UMa
    rho_p, r_star = float(tgt["rho_p_ld"]), float(tgt["r_star_ld"])
    subbands = build_subbands()
    fq_s = FqpmSlepianEngine()
    v6_u = VvcIfsEngine(charge=6, R_L=1.0, Nmax=76, build_exozodi_bank=True)

    max_4q_diff = 0.0
    max_v6_diff = 0.0
    for b_idx in (0, 17):
        sb = subbands[b_idx]
        lam_c = float(sb["lam_c"])
        sc_c = LAM_REF_UM / lam_c
        rc_s = fq_s.build_scene_matrices(rho_p * sc_c, r_star * sc_c)
        rc_r = broadband_target_rates(tgt, lam_c, r_spec=500.0)
        s_4c = solve_mefs_max_snr(
            rc_s["e_p"], rc_s["C_star"], rc_s["C_zodi"], rc_s["C_ez"],
            float(rc_r["f_star"]), float(rc_r["f_p"]),
            float(rc_r["i_zodi"]), float(rc_r["i_ez3z"]), 1.0e-4,
        )
        t_4_1pt = float(s_4c["t_10"])

        vc_s = v6_u.build_scene_lenslets(rho_p * sc_c, r_star * sc_c, use_bank=True)
        s_vc = solve_ifs_snr(
            vc_s["P_unit"], vc_s["S_unit"], vc_s["Z_unit"], vc_s["EZ_unit"],
            float(rc_r["f_star"]), float(rc_r["f_p"]),
            float(rc_r["i_zodi"]), float(rc_r["i_ez3z"]), 1.0e-4,
        )
        t_v_1pt = float(s_vc["t_10"])

        # 5-pt GL quadrature averaging snr_1s_sq across sb['lam_gl']
        snr2_4_gl = 0.0
        snr2_v_gl = 0.0
        rates_gl = broadband_target_rates(tgt, sb["lam_gl"], r_spec=500.0)
        for j, lam_j in enumerate(sb["lam_gl"]):
            wj = float(sb["w_gl"][j])
            sc_j = LAM_REF_UM / float(lam_j)
            fs_j = float(rates_gl["f_star"][j])
            fp_j = float(rates_gl["f_p"][j])
            iz_j = float(rates_gl["i_zodi"][j])
            ie_j = float(rates_gl["i_ez3z"][j])
            sj = fq_s.build_scene_matrices(rho_p * sc_j, r_star * sc_j)
            snr2_4_gl += wj * float(
                solve_mefs_max_snr(
                    sj["e_p"], sj["C_star"], sj["C_zodi"], sj["C_ez"],
                    fs_j, fp_j, iz_j, ie_j, 1.0e-4,
                )["snr_1s_sq"]
            )
            vj = v6_u.build_scene_lenslets(rho_p * sc_j, r_star * sc_j, use_bank=True)
            snr2_v_gl += wj * float(
                solve_ifs_snr(
                    vj["P_unit"], vj["S_unit"], vj["Z_unit"], vj["EZ_unit"],
                    fs_j, fp_j, iz_j, ie_j, 1.0e-4,
                )["snr_1s_sq"]
            )
        t_4_5pt = 100.0 / snr2_4_gl
        t_v_5pt = 100.0 / snr2_v_gl
        max_4q_diff = max(max_4q_diff, abs(t_4_1pt - t_4_5pt) / t_4_5pt)
        max_v6_diff = max(max_v6_diff, abs(t_v_1pt - t_v_5pt) / t_v_5pt)

    passed = bool(max_4q_diff < 0.01 and max_v6_diff < 0.01)
    return {
        "max_4qpm_1pt_vs_5pt_rel_diff": max_4q_diff,
        "max_vvc6_1pt_vs_5pt_rel_diff": max_v6_diff,
        "passed": passed,
    }


def check_noisy_ifs_monte_carlo() -> dict[str, Any]:
    """Suite 6: N=2000 Poisson photon + dark-shot Monte Carlo on 61 UMa IFS."""
    d_maps = np.load(ALL98_NPZ)
    pf = "tic_101641846_vvc"
    p_u = d_maps[f"{pf}_P"].astype(np.float64)
    s_u = d_maps[f"{pf}_S"].astype(np.float64)
    z_u = d_maps[f"{pf}_Z"].astype(np.float64)
    ez_u = d_maps[f"{pf}_EZ"].astype(np.float64)
    fs, fp_r, iz, ie = d_maps[f"{pf}_rates"].astype(np.float64)

    rng = np.random.default_rng(2026)
    res_mc: dict[str, Any] = {}
    all_ok = True
    n_trials = 2000
    for dk, dval in (("0", 0.0), ("1e-4", 1.0e-4), ("1e-3", 1.0e-3)):
        sol = solve_ifs_snr(p_u, s_u, z_u, ez_u, fs, fp_r, iz, ie, dval)
        t_exp = float(sol["t_10"])
        p_l = fp_r * p_u
        b_l = fs * s_u + iz * z_u + ie * ez_u
        d_l = 4.0 * dval
        w_l = np.where((p_l + b_l + d_l) > 0.0, p_l / np.maximum(p_l + b_l + d_l, 1.0e-300), 0.0)
        mu_astro = (p_l + b_l) * t_exp
        mu_dark = d_l * t_exp
        mu_bg = b_l * t_exp

        n_astro = rng.poisson(mu_astro[None, :, :], size=(n_trials,) + p_u.shape)
        if mu_dark > 0.0:
            n_dark = rng.poisson(mu_dark, size=(n_trials,) + p_u.shape)
        else:
            n_dark = 0
        resid = n_astro + n_dark - (mu_bg + mu_dark)[None, :, :]
        num = np.sum(w_l[None, :, :] * resid, axis=(1, 2))
        sigma_true = math.sqrt(float(np.sum((w_l ** 2) * (p_l + b_l + d_l) * t_exp)))
        snr_real = num / sigma_true
        mean_snr = float(np.mean(snr_real))
        std_snr = float(np.std(snr_real, ddof=1))
        rel_mean_err = abs(mean_snr - 10.0) / 10.0
        std_err = abs(std_snr - 1.0)
        all_ok = all_ok and (rel_mean_err < 0.03) and (std_err < 0.05)
        res_mc[dk] = {
            "mean_snr": mean_snr,
            "std_snr": std_snr,
            "rel_mean_err": rel_mean_err,
            "std_abs_err": std_err,
        }
    res_mc["passed"] = bool(all_ok)
    return res_mc


def check_survey_invariants() -> dict[str, Any]:
    """Suite 7: Verify all 98 targets, mean t10 identity, monotonicity, and NPZ finite."""
    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        surv = json.load(fp)
    targets = surv["targets"]
    n_t = len(targets)
    dark_keys = ("0", "1e-5", "1e-4", "1e-3")

    max_mean_err = 0.0
    max_var_err = 0.0
    mono_ok = True
    for t in targets:
        prev_c, prev_q, prev_v = -1.0, -1.0, -1.0
        for dk in dark_keys:
            cb = t["cpm_mefs"][dk]["snr_optimal"]
            qb = t["fqpm_mefs"][dk]["snr_optimal"]
            vb = t["vvc_ifs"][dk]["best"]
            for blk in (cb, qb, vb):
                mean_sb = float(np.mean([sb["t_snr10_hr"] for sb in blk["subbands"]]))
                max_mean_err = max(max_mean_err, abs(blk["t_band_mean_hr"] - mean_sb))
                for sb in blk["subbands"]:
                    fsum = (
                        sb["frac_planet"] + sb["frac_star"] + sb["frac_zodi"]
                        + sb["frac_ez"] + sb["frac_dark"]
                    )
                    max_var_err = max(max_var_err, abs(fsum - 1.0))
            if (
                cb["t_band_mean_hr"] < prev_c - 1e-12
                or qb["t_band_mean_hr"] < prev_q - 1e-12
                or vb["t_band_mean_hr"] < prev_v - 1e-12
            ):
                mono_ok = False
            prev_c, prev_q, prev_v = (
                cb["t_band_mean_hr"], qb["t_band_mean_hr"], vb["t_band_mean_hr"]
            )

    npz_ok = True
    for path in (ALL98_NPZ, SHOW_NPZ):
        z = np.load(path)
        for k in z.files:
            arr = z[k]
            if k.endswith("_w_2d"):
                # w_2d masks corners outside r<=1.5 with NaN intentionally
                if not np.any(np.isfinite(arr)):
                    npz_ok = False
            elif not np.all(np.isfinite(arr)):
                npz_ok = False

    passed = bool(
        n_t == 98 and mono_ok and max_mean_err < 1.0e-12 and max_var_err < 1.0e-9 and npz_ok
    )
    return {
        "n_targets": n_t,
        "monotonic_dark_passed": mono_ok,
        "max_bandavg_identity_err": max_mean_err,
        "max_var_frac_sum_err": max_var_err,
        "all_npz_finite": npz_ok,
        "passed": passed,
    }


def main() -> None:
    """Run all 7 physics & numerical verification suites."""
    t0 = time.perf_counter()
    suites = {
        "new_gradients_fd": check_new_gradients_fd(),
        "stage1_1d_vs_2d": check_stage1_1d_vs_2d(),
        "dm_reciprocity_parseval": check_dm_reciprocity_parseval(),
        "baseline_1p65_regression": check_baseline_1p65_regression(),
        "achromatic_subband_quadrature": check_achromatic_quadrature(),
        "noisy_ifs_monte_carlo": check_noisy_ifs_monte_carlo(),
        "survey_3way_invariants": check_survey_invariants(),
    }
    all_ok = all(bool(v["passed"]) for v in suites.values())
    print("=== 3-Way Physics & Numerical Verification Results ===")
    for nm, res in suites.items():
        tag = "PASS" if res["passed"] else "FAIL"
        print(f"  [{tag}] {nm}: {res}")
    out = {"all_passed": all_ok, "runtime_s": time.perf_counter() - t0, "suites": suites}
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
        fp.write("\n")
    print(f"Overall all_passed = {all_ok} ({time.perf_counter() - t0:.2f} s)")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
