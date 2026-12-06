#!/usr/bin/env python3
"""Re-optimize Stage-1 concentric-ring SiO2 CPM for full-band average t_10.

Computes the exact LP passive contrast bound (reference), runs a parallel
multi-start analytical-gradient search across ring counts N in {2,4,6,8,10},
outer mask radii r_max in {1.15, 1.45, 1.75, 2.0} l_1.65/D, and band-average
vs. minimax contrast objectives, then scores a 24-candidate Pareto pool
plus the previous 9-ring FPM directly with the real 20-sub-band MEFS +
Dual-DM engine on four canonical HWO catalog stars.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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
from scipy.optimize import minimize

from optics_core import (
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    PREV_STAGE1_JSON,
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    Stage1HankelEvaluator,
    broadband_target_rates,
    build_subbands,
    compute_lp_passive_bound,
    n_sio2,
    solve_polychromatic_mefs_max_snr,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_JSON = OUT_DIR / "stage1_fpm_bandavg.json"

LAMS_OPT = np.geomspace(1.0, 1.8, 25)
R_LYOT = R_LYOT_DEFAULT
RHO_THRU_REF = (1.0, 1.25, 1.5, 2.0, 3.0)
RING_COUNTS = (2, 4, 6, 8, 10)
R_MAX_GRID = (1.15, 1.45, 1.75, 2.0)

# Canonical HWO stars spanning inner to outer catalog separations:
# Lalande 21185 (0.98), 61 UMa (1.44), Alsafi (2.02), Rana (3.33)
CANONICAL_TICS = (166646191, 101641846, 259237827, 38511251)

_SEARCH_EVS: dict[float, Stage1HankelEvaluator] = {}


def _init_search_worker() -> None:
    """Initialize Stage1HankelEvaluator cache across r_max_ref grid."""
    for rm in R_MAX_GRID:
        _SEARCH_EVS[rm] = Stage1HankelEvaluator(
            LAMS_OPT,
            r_lyot=R_LYOT,
            r_max_ref=rm,
            s_min=0.8,
            s_max=5.2,
            n_s=89,
            n_r_lyot=64,
            n_q_ring=14,
            rho_thru_ref=RHO_THRU_REF,
        )


def _prune_rings(
    radii: np.ndarray, heights: np.ndarray, min_width: float = 1.0e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Remove degenerate zero-width concentric rings safely."""
    widths = np.diff(np.concatenate([[0.0], radii]))
    keep = widths >= min_width
    if np.all(keep) or int(np.sum(keep)) == 0:
        return radii, heights
    return radii[keep], heights[keep]


def _run_search_trial(
    task: tuple[int, float, str, float, float, float, int],
) -> dict[str, Any]:
    """Execute one analytical-gradient multi-start trial."""
    n_rings, r_max, mode, c_bg, a_star, w_arg, seed = task
    ev = _SEARCH_EVS[r_max]
    rng = np.random.default_rng(seed)

    u0 = rng.normal(0.0, 0.45, n_rings + 1)
    u0[-1] = rng.uniform(-4.5, -0.3)
    h0 = rng.uniform(-4.0, 4.0, n_rings)
    x = np.concatenate([u0, h0])
    bounds = [(-12.0, 12.0)] * (n_rings + 1) + [(-6.5, 6.5)] * n_rings

    if mode == "bandavg":
        for p_n, maxit in ((16.0, 180), (32.0, 220)):
            res = minimize(
                lambda xv: ev.obj_and_grad_bandavg(
                    xv,
                    n_rings,
                    c_bg_ref=c_bg,
                    alpha_star=a_star,
                    h_reg=2.0e-5,
                    w_minimax=w_arg,
                    p_norm=p_n,
                ),
                x,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxit, "ftol": 1.0e-13, "gtol": 1.0e-9},
            )
            x = res.x
    else:
        for p_n, maxit in ((2.0, 120), (8.0, 140), (32.0, 160), (64.0, 180)):
            res = minimize(
                lambda xv: ev.obj_and_grad(
                    xv, n_rings, p_norm=p_n, w_thru=w_arg, h_reg=2.0e-5
                ),
                x,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxit, "ftol": 1.0e-13, "gtol": 1.0e-9},
            )
            x = res.x

    rad_raw, ht_raw, _ = ev._decode_params(x, n_rings)
    rad_p, ht_p = _prune_rings(rad_raw, ht_raw)
    ev_res = ev.evaluate(rad_p, ht_p)
    hpv = float(max(0.0, float(np.max(ht_p))) - min(0.0, float(np.min(ht_p))))

    # Evaluate canonical 1D bandavg surrogate J at c_bg=2e-5
    t_mat = np.maximum(ev_res["t_core"], 1.0e-4)
    c_loc = np.einsum("kls,ls->kl", ev._w_star_loc, ev_res["c_lyot"])
    lam2 = (ev.lams / LAM_REF_UM) ** 2
    j_mean = np.mean((2.0e-5 * lam2[None, :] + c_loc) / (t_mat ** 2), axis=1)
    surr_gmean = float(np.exp(np.mean(np.log(np.maximum(j_mean, 1.0e-12)))))

    return {
        "n_rings": int(len(rad_p)),
        "r_max_cap": float(r_max),
        "r_outer_ld": float(rad_p[-1]),
        "mode": f"{mode}_cb{c_bg:.0e}_a{a_star:.2f}_w{w_arg:.2f}",
        "radii_ref": rad_p,
        "heights_um": ht_p,
        "worst_peak_c_lyot": ev_res["worst_peak_c_lyot"],
        "mean_c_lyot": ev_res["mean_c_lyot"],
        "t_core_1p0": float(np.mean(ev_res["t_core"][0])),
        "t_core_1p5": float(np.mean(ev_res["t_core"][2])),
        "t_core_2p0": float(np.mean(ev_res["t_core"][3])),
        "h_pv_um": hpv,
        "surr_gmean": surr_gmean,
    }


def _select_pareto_24(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 24 Pareto-diverse Stage-1 FPM candidates with well-behaved contrast."""
    feasible = [
        r
        for r in trials
        if r["mean_c_lyot"] <= 5.0e-3
        and r["t_core_1p0"] >= 0.25
        and r["r_outer_ld"] >= 0.55
    ]
    if len(feasible) < 24:
        feasible = [r for r in trials if r["mean_c_lyot"] <= 1.5e-2] or trials

    chosen: list[dict[str, Any]] = []

    def _add_unique(cand: dict[str, Any]) -> bool:
        for ex in chosen:
            if (
                ex["n_rings"] == cand["n_rings"]
                and abs(ex["r_outer_ld"] - cand["r_outer_ld"]) < 0.02
                and abs(ex["mean_c_lyot"] - cand["mean_c_lyot"])
                < 0.03 * max(ex["mean_c_lyot"], 1.0e-12)
            ):
                return False
        chosen.append(cand)
        return True

    # 1. Best surrogate per ring count N in {2..10}
    for nr in RING_COUNTS:
        sub = [r for r in feasible if r["n_rings"] <= nr and r["n_rings"] >= max(2, nr - 1)]
        if sub:
            _add_unique(min(sub, key=lambda r: r["surr_gmean"]))

    # 2. Best surrogate per r_max_cap
    for rm in R_MAX_GRID:
        sub = [r for r in feasible if abs(r["r_max_cap"] - rm) < 1.0e-6]
        if sub:
            _add_unique(min(sub, key=lambda r: r["surr_gmean"]))

    # 3. Best high-throughput candidates across contrast strata
    for c_cap in (5.0e-4, 1.2e-3, 2.5e-3, 5.0e-3):
        sub = [r for r in feasible if r["mean_c_lyot"] <= c_cap]
        if sub:
            _add_unique(min(sub, key=lambda r: r["surr_gmean"]))
            _add_unique(max(sub, key=lambda r: r["t_core_1p0"] * r["t_core_1p5"]))
            _add_unique(min(sub, key=lambda r: r["worst_peak_c_lyot"]))

    # 4. Fill remaining slots up to 24 sorted by bandavg surrogate
    for r in sorted(feasible, key=lambda item: item["surr_gmean"]):
        if len(chosen) >= 24:
            break
        _add_unique(r)

    return chosen[:24]


def _score_candidate_worker(
    args: tuple[int, dict[str, Any], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Score one Stage-1 FPM candidate across 4 canonical stars with real 20-band MEFS."""
    cid, cand, canon_targets = args
    radii = np.asarray(cand["radii_ref"], dtype=np.float64)
    heights = np.asarray(cand["heights_um"], dtype=np.float64)
    subbands = build_subbands()
    lams_c = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)

    ev1d = Stage1HankelEvaluator(
        lams_c, r_lyot=R_LYOT, r_max_ref=max(float(radii[-1]) + 0.02, 2.0),
        s_min=1.0, s_max=4.0, n_s=61, n_r_lyot=64, n_q_ring=14,
        rho_thru_ref=(1.0, 1.5, 2.0),
    )
    res_1d = ev1d.evaluate(radii, heights)

    prop = DualDmCpmPropagator(radii, heights, r_lyot=R_LYOT, n_grid=256, n_pup=96)
    mefs = BroadbandMefsEngine(prop)

    # Check 1D vs 2D peak contrast agreement across 20 sub-bands
    e_star0 = prop.p_ent.astype(np.complex128)
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    s_grid = np.linspace(1.0, 4.0, 61)
    y0_arr = np.array([0.0], dtype=np.float64)
    peak_2d = np.empty(len(lams_c), dtype=np.float64)
    mean_2d = np.empty(len(lams_c), dtype=np.float64)
    max_diff_1d2d = 0.0
    for il, lam_v in enumerate(lams_c):
        el, _ = prop.propagate_to_lyot(e_star0, float(lam_v), a_zero, a_zero, 0.0, 0.0)
        efp = prop.propagate_to_focal_grid(el, s_grid, y0_arr)[:, 0]
        c_prof = (np.abs(efp) ** 2) / prop.i_peak_lyot
        peak_2d[il] = float(np.max(c_prof))
        mean_2d[il] = float(np.mean(c_prof))
        pk1 = float(res_1d["peak_c_lyot_per_lam"][il])
        max_diff_1d2d = max(max_diff_1d2d, abs(peak_2d[il] - pk1) / max(pk1, 1.0e-12))

    # Evaluate canonical stars under Flat DM and 120-iter z=+-6m Dual-DM WFC
    star_scores: list[dict[str, Any]] = []
    dm_t_avg_list: list[float] = []
    flat_t_avg_list: list[float] = []
    max_wrap = 0.0
    n2 = N_DM_ACT * N_DM_ACT

    for tgt in canon_targets:
        rho_p = float(tgt["rho_p_ld"])
        r_star = float(tgt["r_star_ld"])
        loss_fn = prop.make_dm_bandavg_loss_fn(
            lams_c,
            rho_ref=rho_p,
            z1_m=-6.0,
            z2_m=6.0,
            c_bg_ref=3.0e-6,
            gamma_star=1.0,
            w_core=0.5,
            reg_stroke=1.5,
            n_dh=44,
        )
        res_dm = minimize(
            loss_fn,
            np.zeros(2 * n2, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 120, "ftol": 1.0e-12, "gtol": 1.0e-8},
        )
        a1 = res_dm.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
        a2 = res_dm.x[n2:].reshape(N_DM_ACT, N_DM_ACT)

        t_flat_sbs = np.empty(len(subbands), dtype=np.float64)
        t_dm_sbs = np.empty(len(subbands), dtype=np.float64)
        eta_dm_sbs = np.empty(len(subbands), dtype=np.float64)
        for b, sb in enumerate(subbands):
            rates = broadband_target_rates(tgt, sb["lam_gl"], r_spec=500.0)
            sc_f = mefs.build_subband_scene(
                sb, rho_p, r_star, a_zero, a_zero, 0.0, 0.0, ez_nr=32, ez_na=48
            )
            sc_d = mefs.build_subband_scene(
                sb, rho_p, r_star, a1, a2, -6.0, 6.0, ez_nr=32, ez_na=48
            )
            sol_f = solve_polychromatic_mefs_max_snr(sc_f, rates, 1.0e-4)
            sol_d = solve_polychromatic_mefs_max_snr(sc_d, rates, 1.0e-4)
            t_flat_sbs[b] = float(sol_f["t_10"]) / 3600.0
            t_dm_sbs[b] = float(sol_d["t_10"]) / 3600.0
            eta_dm_sbs[b] = float(sol_d["eta_p"])

        ev_w = prop.evaluate_dh_and_planet(lams_c, rho_p, a1, a2, -6.0, 6.0, n_dh=40)
        max_wrap = max(max_wrap, ev_w["max_wrap_frac"])
        t_flat_avg = float(np.mean(t_flat_sbs))
        t_dm_avg = float(np.mean(t_dm_sbs))
        flat_t_avg_list.append(t_flat_avg)
        dm_t_avg_list.append(t_dm_avg)
        star_scores.append(
            {
                "hostname": tgt["hostname"],
                "rho_p_ld": rho_p,
                "flat_t_bandavg_hr": t_flat_avg,
                "dm_t_bandavg_hr": t_dm_avg,
                "dm_med_eta_p": float(np.median(eta_dm_sbs)),
                "dm1_rms_nm": float(np.std(a1) * 1.0e3),
            }
        )

    gmean_dm = float(np.exp(np.mean(np.log(np.array(dm_t_avg_list)))))
    gmean_flat = float(np.exp(np.mean(np.log(np.array(flat_t_avg_list)))))
    hpv = float(max(0.0, float(np.max(heights))) - min(0.0, float(np.min(heights))))

    return {
        "cand_id": int(cid),
        "label": cand["label"],
        "n_rings": int(len(radii)),
        "r_outer_ld": float(radii[-1]),
        "radii_ref_ld": radii.tolist(),
        "heights_um": heights.tolist(),
        "h_pv_um": hpv,
        "peak_c_lyot_2d": float(np.max(peak_2d)),
        "mean_c_lyot_2d": float(np.mean(mean_2d)),
        "max_1d_vs_2d_diff": float(max_diff_1d2d),
        "max_wrap_frac": float(max_wrap),
        "t_core_1p0": float(np.mean(res_1d["t_core"][0])),
        "t_core_1p5": float(np.mean(res_1d["t_core"][1])),
        "t_core_2p0": float(np.mean(res_1d["t_core"][2])),
        "gmean_flat_t_bandavg_hr": gmean_flat,
        "gmean_dm_t_bandavg_hr": gmean_dm,
        "canonical_stars": star_scores,
    }


def compute_full_xval_2d(
    radii_ref: np.ndarray, heights_um: np.ndarray
) -> dict[str, Any]:
    """Run high-resolution 20-sub-band 1D vs 2D Babinet MFT cross-validation."""
    subbands = build_subbands()
    lams_c = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)
    r_max_ev = max(float(radii_ref[-1]) + 0.02, 2.0)
    ev1d = Stage1HankelEvaluator(
        lams_c, r_lyot=R_LYOT, r_max_ref=r_max_ev,
        s_min=0.0, s_max=4.5, n_s=91, n_r_lyot=80, n_q_ring=16,
        rho_thru_ref=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0),
    )
    res_1d = ev1d.evaluate(radii_ref, heights_um)

    prop = DualDmCpmPropagator(radii_ref, heights_um, r_lyot=R_LYOT, n_grid=224, n_pup=96)
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    e_star0 = prop.p_ent.astype(np.complex128)
    s_grid = np.linspace(0.0, 4.5, 91)
    m_14 = (s_grid >= 1.0) & (s_grid <= 4.0)
    y0_arr = np.array([0.0], dtype=np.float64)

    rho_scan = np.linspace(0.2, 4.0, 39)
    n_dh = 36
    dx_dh = 3.1 / n_dh
    xdh0 = (np.arange(n_dh) - 0.5 * (n_dh - 1)) * dx_dh
    xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
    dh_mask = (xxd ** 2 + yyd ** 2) <= (1.5 ** 2)
    dA_dh = dx_dh ** 2
    e_pup_tot = float(np.sum(prop.p_ent ** 2)) * (prop.dx_pup ** 2)

    peak_2d = np.empty(len(lams_c), dtype=np.float64)
    mean_2d = np.empty(len(lams_c), dtype=np.float64)
    lyot_e_2d = np.empty(len(lams_c), dtype=np.float64)
    c_prof_2d = np.empty((len(lams_c), len(s_grid)), dtype=np.float64)
    thru_tot_2d = np.empty((len(lams_c), len(rho_scan)), dtype=np.float64)
    thru_ap_2d = np.empty((len(lams_c), len(rho_scan)), dtype=np.float64)
    iwa50_ref_ld = np.empty(len(lams_c), dtype=np.float64)
    max_diff = 0.0

    for il, lam in enumerate(lams_c):
        el, _ = prop.propagate_to_lyot(e_star0, float(lam), a_zero, a_zero, 0.0, 0.0)
        lyot_e_2d[il] = float(np.sum(np.abs(el) ** 2)) / prop.sum_p_ent2
        efp = prop.propagate_to_focal_grid(el, s_grid, y0_arr)[:, 0]
        c_prof = (np.abs(efp) ** 2) / prop.i_peak_lyot
        c_prof_2d[il] = c_prof
        peak_2d[il] = float(np.max(c_prof[m_14]))
        mean_2d[il] = float(np.mean(c_prof[m_14]))
        pk1 = float(np.max(res_1d["c_lyot"][il, m_14]))
        max_diff = max(max_diff, abs(peak_2d[il] - pk1) / max(pk1, 1.0e-12))

        sc = LAM_REF_UM / float(lam)
        for ir, rr in enumerate(rho_scan):
            rloc = float(rr) * sc
            ep = prop.p_ent * np.exp(1j * math.pi * rloc * prop.uu)
            elp, _ = prop.propagate_to_lyot(ep, float(lam), a_zero, a_zero, 0.0, 0.0)
            thru_tot_2d[il, ir] = float(np.sum(np.abs(elp) ** 2)) / prop.sum_p_ent2
            e_dhp = prop.propagate_to_focal_grid(elp, rloc + xdh0, xdh0)
            thru_ap_2d[il, ir] = (
                float(np.sum(np.abs(e_dhp[dh_mask]) ** 2)) * dA_dh / e_pup_tot
            )

        tc = thru_tot_2d[il]
        idx_hi = np.where(tc >= 0.50)[0]
        if len(idx_hi) > 0 and idx_hi[0] > 0:
            i1 = int(idx_hi[0])
            i0 = i1 - 1
            frac = (0.50 - tc[i0]) / max(tc[i1] - tc[i0], 1.0e-12)
            iwa_r = rho_scan[i0] + frac * (rho_scan[i1] - rho_scan[i0])
        elif len(idx_hi) > 0:
            iwa_r = float(rho_scan[0])
        else:
            iwa_r = float(rho_scan[-1])
        iwa50_ref_ld[il] = iwa_r

    return {
        "lams_c_um": lams_c.tolist(),
        "s_local_grid": s_grid.tolist(),
        "rho_scan_ref_ld": rho_scan.tolist(),
        "c_prof_1d": res_1d["c_lyot"].tolist(),
        "c_prof_2d": c_prof_2d.tolist(),
        "peak_c_lyot_2d": peak_2d.tolist(),
        "mean_c_lyot_2d": mean_2d.tolist(),
        "lyot_energy_2d": lyot_e_2d.tolist(),
        "thru_tot_2d": thru_tot_2d.tolist(),
        "thru_ap_2d": thru_ap_2d.tolist(),
        "iwa50_ref_ld": iwa50_ref_ld.tolist(),
        "max_1d_vs_2d_peak_rel_diff": float(max_diff),
    }


def main() -> None:
    """Run Stage-1 SiO2 CPM re-optimization for band-average t_10."""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    by_tic = {int(t["tic_id_num"]): t for t in cat_targets}
    canon_targets = [by_tic[tic] for tic in CANONICAL_TICS]

    print("1. Computing exact LP passive bound (R_L=0.98, r<=2.0)...")
    lp_bound = compute_lp_passive_bound(
        LAMS_OPT, r_lyot=R_LYOT, r_max_ref=2.0, s_min=1.0, s_max=4.0, n_s=61
    )
    print(f"   LP worst peak [1,4]: {lp_bound['worst_peak_lyot_norm']:.3e}")

    regimes = (
        ("bandavg", 3.0e-6, 1.0, 0.05),
        ("bandavg", 2.0e-5, 1.0, 0.02),
        ("bandavg", 1.0e-4, 1.0, 0.01),
        ("bandavg", 3.0e-4, 0.25, 0.005),
        ("minimax", 0.0, 1.0, 0.50),
        ("minimax", 0.0, 1.0, 1.50),
    )
    tasks: list[tuple[int, float, str, float, float, float, int]] = []
    seed = 2000
    for n_r in RING_COUNTS:
        for rm in R_MAX_GRID:
            for mode, c_bg, a_st, w_arg in regimes:
                for _ in range(3):
                    tasks.append((n_r, rm, mode, c_bg, a_st, w_arg, seed))
                    seed += 1

    print(f"2. Running {len(tasks)} parallel 1D analytical-gradient searches...")
    with ProcessPoolExecutor(max_workers=64, initializer=_init_search_worker) as ex:
        trials = list(ex.map(_run_search_trial, tasks))

    pareto_24 = _select_pareto_24(trials)
    with PREV_STAGE1_JSON.open("r", encoding="utf-8") as fp:
        prev_s1 = json.load(fp)["selected_design"]

    pool: list[dict[str, Any]] = [
        {
            "label": "prev_9ring_baseline",
            "radii_ref": prev_s1["radii_ref_ld"],
            "heights_um": prev_s1["heights_um"],
        }
    ]
    for idx, c in enumerate(pareto_24, start=1):
        pool.append(
            {
                "label": f"cand_{idx:02d}_N{c['n_rings']}_r{c['r_outer_ld']:.2f}",
                "radii_ref": c["radii_ref"],
                "heights_um": c["heights_um"],
            }
        )

    print(
        f"3. Scoring all {len(pool)} Stage-1 candidates with real 20-sub-band MEFS + Dual-DM..."
    )
    score_tasks = [(idx, cand, canon_targets) for idx, cand in enumerate(pool)]
    with ProcessPoolExecutor(max_workers=min(25, len(score_tasks))) as ex:
        scored = list(ex.map(_score_candidate_worker, score_tasks))

    scored_sorted = sorted(scored, key=lambda s: s["gmean_dm_t_bandavg_hr"])
    print("\n   Top 10 Stage-1 Candidates by Real Dual-DM Band-Average t_10 (4-star gmean):")
    print(
        "   ID | Label                    | N | r_N   | meanC_2D  | T(1.0/1.5)  | "
        "Flat_t  | DM_t    | 1D/2D"
    )
    for s in scored_sorted[:10]:
        print(
            f"   {s['cand_id']:2d} | {s['label']:<24s} | {s['n_rings']:2d} | "
            f"{s['r_outer_ld']:.3f} | {s['mean_c_lyot_2d']:.2e} | "
            f"{s['t_core_1p0']:.3f}/{s['t_core_1p5']:.3f} | "
            f"{s['gmean_flat_t_bandavg_hr']:7.2f} | {s['gmean_dm_t_bandavg_hr']:7.2f} | "
            f"{100.0*s['max_1d_vs_2d_diff']:.2f}%"
        )

    prev_rec = next(s for s in scored if s["cand_id"] == 0)
    print(
        f"\n   Previous 9-ring (#0): gmean_flat={prev_rec['gmean_flat_t_bandavg_hr']:.2f}h, "
        f"gmean_dm={prev_rec['gmean_dm_t_bandavg_hr']:.2f}h"
    )

    valid = [
        s
        for s in scored_sorted
        if s["max_1d_vs_2d_diff"] < 0.03
        and s["mean_c_lyot_2d"] <= 5.0e-3
        and s["max_wrap_frac"] < 1.0e-4
    ]
    winner = valid[0] if valid else scored_sorted[0]
    win_rad = np.array(winner["radii_ref_ld"], dtype=np.float64)
    win_ht = np.array(winner["heights_um"], dtype=np.float64)
    prev_rad = np.array(prev_rec["radii_ref_ld"], dtype=np.float64)
    prev_ht = np.array(prev_rec["heights_um"], dtype=np.float64)

    print(
        f"\n4. Selected Stage-1 Winner: {winner['label']} "
        f"(DM gmean {winner['gmean_dm_t_bandavg_hr']:.2f}h vs prev "
        f"{prev_rec['gmean_dm_t_bandavg_hr']:.2f}h)"
    )
    print("5. Running 20-sub-band 2D Babinet MFT cross-validation for winner & prev...")
    xval_win = compute_full_xval_2d(win_rad, win_ht)
    xval_prev = compute_full_xval_2d(prev_rad, prev_ht)

    payload = {
        "lam_ref_um": LAM_REF_UM,
        "r_lyot": R_LYOT,
        "canonical_tics": list(CANONICAL_TICS),
        "lp_passive_bound": lp_bound,
        "search_pareto_count": len(trials),
        "scored_candidates": scored,
        "prev_9ring_baseline": {
            "summary": prev_rec,
            "xval_2d_20_subbands": xval_prev,
        },
        "selected_design": {
            "label": winner["label"],
            "n_rings": winner["n_rings"],
            "radii_ref_ld": winner["radii_ref_ld"],
            "heights_um": winner["heights_um"],
            "h_pv_um": winner["h_pv_um"],
            "r_outer_ld": winner["r_outer_ld"],
            "sio2_n_at_1p0_1p4_1p65_1p8": [
                float(n_sio2(x)) for x in (1.0, 1.4, 1.65, 1.8)
            ],
            "worst_peak_c_lyot_2d": float(max(xval_win["peak_c_lyot_2d"])),
            "mean_c_lyot_2d": float(np.mean(xval_win["mean_c_lyot_2d"])),
            "t_core_1p0": winner["t_core_1p0"],
            "t_core_1p5": winner["t_core_1p5"],
            "t_core_2p0": winner["t_core_2p0"],
            "iwa50_med_ref_ld": float(np.median(xval_win["iwa50_ref_ld"])),
            "gmean_flat_t_bandavg_hr": winner["gmean_flat_t_bandavg_hr"],
            "gmean_dm_t_bandavg_hr": winner["gmean_dm_t_bandavg_hr"],
            "speedup_vs_prev_9ring": (
                prev_rec["gmean_dm_t_bandavg_hr"] / winner["gmean_dm_t_bandavg_hr"]
            ),
            "canonical_stars": winner["canonical_stars"],
        },
        "xval_2d_20_subbands": xval_win,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
