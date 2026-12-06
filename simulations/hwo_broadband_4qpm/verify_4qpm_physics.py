#!/usr/bin/env python3
"""Verify all 7 physics, gradient, reciprocity, regression, and MC suites for 4QPM."""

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
from scipy.special import j0 as _j0
from scipy.special import j1 as _j1

BASELINE_DIR = Path("/home/guyon/src/MEFS/simulations/hwo_mefs_vs_vvc")
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from coronagraph_models import (  # noqa: E402
    FqpmSlepianEngine,
    FqpmWideEngine,
    solve_ifs_snr,
    solve_mefs_max_snr,
)
from optics_4qpm_core import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    disk_quadrature,
    solve_polychromatic_mefs_max_snr,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
THREEWAY_OUT = Path(__file__).resolve().parent.parent / "hwo_broadband_3way" / "output"
STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE3_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"
SURVEY_JSON = OUT_DIR / "survey_4qpm_3way_r500.json"
ALL98_NPZ = OUT_DIR / "all98_4qpm_maps.npz"
SHOW_NPZ = OUT_DIR / "showcase_4qpm_maps.npz"
THREEWAY_ALL98_NPZ = THREEWAY_OUT / "all98_maps.npz"
THREEWAY_SURVEY_JSON = THREEWAY_OUT / "survey_3way_r500.json"
OUT_JSON = OUT_DIR / "physics_verification_4qpm.json"


def check_dual_dm_4qpm_gradients() -> dict[str, Any]:
    """Suite 1: Central-FD adjoint grad, self-adjointness, and Rouan on-axis null."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        r_lyot = float(json.load(fp)["selected_design"]["r_lyot"])
    d3 = np.load(STAGE3_NPZ)
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)

    rng = np.random.default_rng(123)
    x_f = rng.normal(size=(256, 256)) + 1j * rng.normal(size=(256, 256))
    y_f = rng.normal(size=(256, 256)) + 1j * rng.normal(size=(256, 256))
    lhs = np.vdot(x_f, prop.apply_4qpm_pupil(y_f))
    rhs = np.vdot(prop.apply_4qpm_pupil(x_f), y_f)
    self_adj_err = float(abs(lhs - rhs) / max(abs(lhs), 1.0e-30))
    null_max = float(np.max(np.abs(prop.apply_4qpm_pupil(prop.p_ent.astype(np.complex128)))))

    lams_5 = np.array([sb["lam_c"] for sb in build_subbands()[:5]], dtype=np.float64)
    loss_fn = prop.make_dm_bandavg_loss_fn(
        lams_5, rho_ref=1.6, r_star_ref=0.020,
        z1_m=float(d3["z1_m"]), z2_m=float(d3["z2_m"]),
        c_bg_ref=5.0e-6, gamma_star=1.0, w_core=0.75, reg_stroke=10.0, n_dh=36,
    )
    a_init = rng.normal(0.0, 0.012, 2 * N_DM_ACT * N_DM_ACT)
    _, g_an = loss_fn(a_init)
    eps = 1.0e-5
    idxs = [105, 341, 495, 650, 811, 1130, 1365, 1519, 1690, 1890]
    g_fd = np.empty(len(idxs), dtype=np.float64)
    for ii, k in enumerate(idxs):
        xp, xm = a_init.copy(), a_init.copy()
        xp[k] += eps
        xm[k] -= eps
        g_fd[ii] = (loss_fn(xp)[0] - loss_fn(xm)[0]) / (2.0 * eps)
    dm_rel = float(np.linalg.norm(g_an[idxs] - g_fd) / max(np.linalg.norm(g_fd), 1.0e-30))
    passed = bool(self_adj_err < 1.0e-13 and null_max < 1.0e-14 and dm_rel < 1.0e-8)
    return {
        "self_adjoint_rel_err": self_adj_err,
        "on_axis_null_max_amp": null_max,
        "dm_bandavg_fd_rel_err": dm_rel,
        "passed": passed,
    }


def check_stage1_vs_analytic() -> dict[str, Any]:
    """Suite 2: Verify Stage-1 2D 4QPM vs analytic FqpmSlepianEngine & R_star^2 law."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    xv = s1["xval_20_subbands"]
    max_diff = float(xv["max_rel_diff"])
    mean_diff = float(xv["mean_rel_diff"])
    r2_ratio = float(s1["radial_contrast_0_to_4p5"]["rstar_sq_scaling_ratio_1p5ld"])
    c_onaxis = float(s1["selected_design"]["on_axis_null_contrast"])
    passed = bool(
        max_diff < 0.03
        and mean_diff < 0.015
        and abs(r2_ratio - 1.0) < 0.02
        and c_onaxis < 1.0e-25
    )
    return {
        "max_20band_rel_diff": max_diff,
        "mean_20band_rel_diff": mean_diff,
        "rstar_sq_scaling_ratio": r2_ratio,
        "on_axis_contrast_r0": c_onaxis,
        "passed": passed,
    }


def check_dm_reciprocity_parseval() -> dict[str, Any]:
    """Suite 3: Slepian reciprocity, wraparound, Airy EE, and exact Parseval zodi."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        r_lyot = float(json.load(fp)["selected_design"]["r_lyot"])
    d3 = np.load(STAGE3_NPZ)
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    mefs = BroadbandMefs4qpmEngine(prop)

    # Use a non-zero test DM shape (10 nm RMS) so Fresnel+DM adjoint is stressed
    rng = np.random.default_rng(77)
    a1 = rng.normal(0.0, 0.010, (N_DM_ACT, N_DM_ACT))
    a2 = rng.normal(0.0, 0.010, (N_DM_ACT, N_DM_ACT))
    lam_f, lam_c, rho_ref = 1.362, 1.362, 1.6
    g_pup = prop.backprop_slepian_modes(
        mefs.Q_K, mefs.dx_ap, mefs.dy_ap, mefs.sqrt_dA_ap,
        lam_f, lam_c, rho_ref, a1, a2, z1_m, z2_m,
    )
    e_rand = (
        rng.normal(size=prop.n_grid ** 2) + 1j * rng.normal(size=prop.n_grid ** 2)
    ).reshape(prop.n_grid, prop.n_grid)
    e_in = e_rand * prop.p_ent
    e_lyot, wrap = prop.propagate_to_lyot(e_in, lam_f, a1, a2, z1_m, z2_m)
    c45 = 1.0 / math.sqrt(2.0)
    xp_loc = rho_ref * c45 * (LAM_REF_UM / lam_f)
    yp_loc = xp_loc
    phase_fp = -1j * math.pi * (
        (xp_loc + mefs.dx_ap)[:, None] * prop.u_lyot[None, :]
        + (yp_loc + mefs.dy_ap)[:, None] * prop.v_lyot[None, :]
    )
    e_fp_ap = (
        (math.sqrt(math.pi) / 2.0)
        * (np.exp(phase_fp) @ (prop.w_pix * e_lyot[prop.lyot_mask]))
        * mefs.sqrt_dA_ap
    )
    c_fwd = mefs.Q_K.conj().T @ e_fp_ap
    c_adj = (g_pup.conj().T * prop.w_ent[None, :]) @ e_rand[prop.ent_mask]
    recip_err = float(np.linalg.norm(c_fwd - c_adj) / max(np.linalg.norm(c_fwd), 1.0e-30))

    # Airy encircled energy (unocculted clear aperture check via propagate_to_focal_grid)
    dx_a, dy_a, w_a = disk_quadrature(36, 96, radius=1.22)
    ph_a = -1j * math.pi * (
        dx_a[:, None] * prop.u_ent[None, :] + dy_a[:, None] * prop.v_ent[None, :]
    )
    ef_a = (math.sqrt(math.pi) / 2.0) * (np.exp(ph_a) @ prop.w_ent)
    ee_num = float((math.pi * 1.22 ** 2) * np.sum(w_a * (np.abs(ef_a) ** 2)))
    ee_ex = float(1.0 - _j0(math.pi * 1.22) ** 2 - _j1(math.pi * 1.22) ** 2)
    airy_err = abs(ee_num - ee_ex) / ee_ex

    # Exact discrete Parseval zodi identity over full Brillouin zone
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
        and airy_err < 2.0e-3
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
    """Suite 4: Verify Flat 2D 4QPM vs analytic engines and exact 3-way merge."""
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_by_tic = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        r_lyot = float(json.load(fp)["selected_design"]["r_lyot"])

    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    mefs = BroadbandMefs4qpmEngine(prop)
    fq_s = FqpmSlepianEngine()
    fq_w = FqpmWideEngine()
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    sb_165 = {
        "idx": 0, "lam_c": LAM_REF_UM, "dlam_um": 0.01,
        "lam_gl": np.array([LAM_REF_UM]), "w_gl": np.array([1.0]),
    }

    max_err_4q = 0.0
    for tic in (166646191, 101641846, 259237827, 38511251, 471011145):
        tgt = cat_by_tic[tic]
        rho, rs = float(tgt["rho_p_ld"]), float(tgt["r_star_ld"])
        sc_2d = mefs.build_subband_scene(sb_165, rho, rs, a0, a0, 0.0, 0.0)
        rt = broadband_target_rates(tgt, sb_165["lam_gl"], r_spec=500.0)
        t_2d = float(solve_polychromatic_mefs_max_snr(sc_2d, rt, 1.0e-4)["t_10"]) / 3600.0
        eng_r = fq_w if rho > 4.2 else fq_s
        sc_r = eng_r.build_scene_matrices(rho, rs)
        t_r = float(
            solve_mefs_max_snr(
                sc_r["e_p"], sc_r["C_star"], sc_r["C_zodi"], sc_r["C_ez"],
                float(tgt["f_star_eps"]), float(tgt["f_planet_eps"]),
                float(tgt["i_zodi_ld2_eps"]), float(tgt["i_ez3z_ld2_eps"]), 1.0e-4,
            )["t_10"]
        ) / 3600.0
        max_err_4q = max(max_err_4q, abs(t_2d - t_r) / t_r)

    # Verify exact benchmark merge parity with hwo_broadband_3way
    with SURVEY_JSON.open("r", encoding="utf-8") as fp:
        s4q = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    with THREEWAY_SURVEY_JSON.open("r", encoding="utf-8") as fp:
        s3w = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    max_merge_err = 0.0
    for tic, rec in s4q.items():
        ref = s3w[tic]
        for dk in ("0", "1e-5", "1e-4", "1e-3"):
            tc1 = rec["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            tc2 = ref["cpm_mefs"][dk]["snr_optimal"]["t_band_mean_hr"]
            tv1 = rec["vvc_ifs"][dk]["best"]["t_band_mean_hr"]
            tv2 = ref["vvc_ifs"][dk]["best"]["t_band_mean_hr"]
            max_merge_err = max(max_merge_err, abs(tc1 - tc2), abs(tv1 - tv2))

    passed = bool(max_err_4q < 0.03 and max_merge_err < 1.0e-12)
    return {
        "max_4qpm_2d_vs_analytic_rel_diff": max_err_4q,
        "max_benchmark_merge_abs_err": max_merge_err,
        "passed": passed,
    }


def check_subband_gl_quadrature() -> dict[str, Any]:
    """Suite 5: Verify 5-pt vs 9-pt GL convergence & separate-chip 1-pt vs 5-pt."""
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_by_tic = {int(t["tic_id_num"]): t for t in json.load(fp)["targets"]}
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        r_lyot = float(json.load(fp)["selected_design"]["r_lyot"])
    d3 = np.load(STAGE3_NPZ)
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    mefs = BroadbandMefs4qpmEngine(prop)
    tgt = cat_by_tic[101641846]  # 61 UMa (1.44 l/D)
    rho, rs = float(tgt["rho_p_ld"]), float(tgt["r_star_ld"])
    a1, a2 = d3["a1_all_um"][2], d3["a2_all_um"][2]
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])

    sb5_all = build_subbands(n_gl=5)
    sb9_all = build_subbands(n_gl=9)
    max_5_vs_9 = 0.0
    max_sep_1_vs_5 = 0.0
    max_poly_decoh = 0.0
    for b_idx in (0, 17):
        sb5, sb9 = sb5_all[b_idx], sb9_all[b_idx]
        sb1 = {
            "idx": b_idx, "lam_c": sb5["lam_c"], "dlam_um": sb5["dlam_um"],
            "lam_gl": np.array([sb5["lam_c"]]), "w_gl": np.array([1.0]),
        }
        sc1 = mefs.build_subband_scene(sb1, rho, rs, a1, a2, z1_m, z2_m, ez_nr=28, ez_na=48)
        sc5 = mefs.build_subband_scene(sb5, rho, rs, a1, a2, z1_m, z2_m, ez_nr=28, ez_na=48)
        sc9 = mefs.build_subband_scene(sb9, rho, rs, a1, a2, z1_m, z2_m, ez_nr=28, ez_na=48)
        r1 = broadband_target_rates(tgt, sb1["lam_gl"], 500.0)
        r5 = broadband_target_rates(tgt, sb5["lam_gl"], 500.0)
        r9 = broadband_target_rates(tgt, sb9["lam_gl"], 500.0)
        t1 = float(solve_polychromatic_mefs_max_snr(sc1, r1, 1.0e-4)["t_10"])
        t5 = float(solve_polychromatic_mefs_max_snr(sc5, r5, 1.0e-4)["t_10"])
        t9 = float(solve_polychromatic_mefs_max_snr(sc9, r9, 1.0e-4)["t_10"])

        # Per-node optimal-chip SNR^2 quadrature isolates quadrature vs decoherence
        snr2_sep = 0.0
        for j in range(5):
            sc_j = {
                "w_gl": np.array([1.0], dtype=np.float64),
                "e_p_gl": sc5["e_p_gl"][j : j + 1],
                "C_star_gl": sc5["C_star_gl"][j : j + 1],
                "C_zodi_gl": sc5["C_zodi_gl"][j : j + 1],
                "C_ez_gl": sc5["C_ez_gl"][j : j + 1],
            }
            r_j = {k: v[j : j + 1] for k, v in r5.items()}
            snr2_sep += float(sb5["w_gl"][j]) * float(
                solve_polychromatic_mefs_max_snr(sc_j, r_j, 1.0e-4)["snr_1s_sq"]
            )
        t_sep5 = 100.0 / snr2_sep
        max_5_vs_9 = max(max_5_vs_9, abs(t5 - t9) / t9)
        max_sep_1_vs_5 = max(max_sep_1_vs_5, abs(t1 - t_sep5) / t_sep5)
        max_poly_decoh = max(max_poly_decoh, t5 / t1)

    passed = bool(max_5_vs_9 < 1.0e-6 and max_sep_1_vs_5 < 0.01)
    return {
        "max_5pt_vs_9pt_gl_rel_diff": max_5_vs_9,
        "max_sep_chip_1pt_vs_5pt_rel_diff": max_sep_1_vs_5,
        "max_poly_chip_decoherence_ratio": max_poly_decoh,
        "passed": passed,
    }


def check_noisy_ifs_monte_carlo() -> dict[str, Any]:
    """Suite 6: N=2000 Poisson photon + dark-shot Monte Carlo on 61 UMa IFS."""
    d_maps = np.load(THREEWAY_ALL98_NPZ)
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
        w_l = np.where(
            (p_l + b_l + d_l) > 0.0,
            p_l / np.maximum(p_l + b_l + d_l, 1.0e-300),
            0.0,
        )
        mu_astro = (p_l + b_l) * t_exp
        mu_dark = d_l * t_exp
        mu_bg = b_l * t_exp

        n_astro = rng.poisson(mu_astro[None, :, :], size=(n_trials,) + p_u.shape)
        n_dark = rng.poisson(mu_dark, size=(n_trials,) + p_u.shape) if mu_dark > 0.0 else 0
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
        prev_q, prev_c, prev_v = -1.0, -1.0, -1.0
        for dk in dark_keys:
            qb = t["fqpm_dm_mefs"][dk]["snr_optimal"]
            cb = t["cpm_mefs"][dk]["snr_optimal"]
            vb = t["vvc_ifs"][dk]["best"]
            for blk in (qb, cb, vb):
                mean_sb = float(np.mean([sb["t_snr10_hr"] for sb in blk["subbands"]]))
                max_mean_err = max(max_mean_err, abs(blk["t_band_mean_hr"] - mean_sb))
                for sb in blk["subbands"]:
                    fsum = (
                        sb["frac_planet"] + sb["frac_star"] + sb["frac_zodi"]
                        + sb["frac_ez"] + sb["frac_dark"]
                    )
                    max_var_err = max(max_var_err, abs(fsum - 1.0))
            if (
                qb["t_band_mean_hr"] < prev_q - 1e-12
                or cb["t_band_mean_hr"] < prev_c - 1e-12
                or vb["t_band_mean_hr"] < prev_v - 1e-12
            ):
                mono_ok = False
            prev_q, prev_c, prev_v = (
                qb["t_band_mean_hr"], cb["t_band_mean_hr"], vb["t_band_mean_hr"]
            )

    npz_ok = True
    for path in (ALL98_NPZ, SHOW_NPZ):
        z = np.load(path)
        for k in z.files:
            arr = z[k]
            if k.endswith("_w_2d"):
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
    """Run all 7 physics & numerical verification suites for 4QPM+DM/MEFS."""
    t0 = time.perf_counter()
    suites = {
        "dual_dm_4qpm_gradients_fd": check_dual_dm_4qpm_gradients(),
        "stage1_4qpm_vs_analytic": check_stage1_vs_analytic(),
        "dm_reciprocity_parseval": check_dm_reciprocity_parseval(),
        "baseline_1p65_regression": check_baseline_1p65_regression(),
        "subband_5pt_gl_quadrature": check_subband_gl_quadrature(),
        "noisy_ifs_monte_carlo": check_noisy_ifs_monte_carlo(),
        "survey_4qpm_3way_invariants": check_survey_invariants(),
    }
    all_ok = all(bool(v["passed"]) for v in suites.values())
    print("=== 4QPM+DM/MEFS 7-Suite Physics & Numerical Verification ===")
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
