#!/usr/bin/env python3
"""Stage-1 characterization of Ideal Achromatic pi-step 4QPM + Lyot stop.

Sweeps Lyot stop radius R_L in [0.80, 1.00] on both passive contrast/throughput
and real 20-sub-band R=500 MEFS exposure times (Lalande 21185, 61 UMa, Rana),
computes radial contrast & planet throughput starting strictly at 0.0 l/D
(along 45 deg diagonal, 22.5 deg, 10 deg, and 0 deg seam), evaluates the 2D
focal-plane transmission map, and cross-validates against analytic
FqpmSlepianEngine across all 20 sub-bands.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

from optics_4qpm_core import (
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    PLANET_PA_4QPM_DEG,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    five_point_disk_quadrature,
    solve_polychromatic_mefs_max_snr,
)

BASELINE_DIR = Path("/home/guyon/src/MEFS/simulations/hwo_mefs_vs_vvc")
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from coronagraph_models import FqpmSlepianEngine, solve_mefs_max_snr  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
OUT_NPZ = OUT_DIR / "stage1_4qpm_2d_thru.npz"

RL_SCAN = (0.80, 0.85, 0.90, 0.94, 0.96, 0.98, 0.99, 1.00)
STAR_TICS_RL = (166646191, 101641846, 38511251)  # Lalande 21185, 61 UMa, Rana
RSTAR_CURVES = (0.0, 0.005, 0.010, 0.020, 0.030, 0.050)
AZ_DEG_CURVES = (45.0, 22.5, 10.0, 0.0)


def _eval_one_rl_star(task: tuple[float, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate one (R_L, star) pair on real 20-sub-band R=500 MEFS."""
    rl, tgt = task
    prop = DualDm4qpmPropagator(r_lyot=rl, n_grid=256, n_pup=96)
    mefs = BroadbandMefs4qpmEngine(prop)
    subbands = build_subbands()
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    rho_p = float(tgt["rho_p_ld"])
    r_star = float(tgt["r_star_ld"])
    ts = np.empty(len(subbands), dtype=np.float64)
    etas = np.empty(len(subbands), dtype=np.float64)
    for b, sb in enumerate(subbands):
        sc = mefs.build_subband_scene(
            sb, rho_p, r_star, a0, a0, 0.0, 0.0, ez_nr=32, ez_na=48
        )
        rt = broadband_target_rates(tgt, sb["lam_gl"], r_spec=500.0)
        sol = solve_polychromatic_mefs_max_snr(sc, rt, 1.0e-4)
        ts[b] = float(sol["t_10"]) / 3600.0
        etas[b] = float(sol["eta_p"])
    return {
        "r_lyot": float(rl),
        "k_slepian_modes": int(mefs.K),
        "hostname": tgt["hostname"],
        "rho_p_ld": rho_p,
        "t_bandavg_hr": float(np.mean(ts)),
        "med_eta_p": float(np.median(etas)),
    }


def _assemble_rl_rows(
    star_res: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine parallel (R_L, star) results with passive contrast/throughput."""
    by_rl: dict[float, list[dict[str, Any]]] = {float(rl): [] for rl in RL_SCAN}
    for row in star_res:
        by_rl[row["r_lyot"]].append(row)
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for rl in RL_SCAN:
        prop = DualDm4qpmPropagator(r_lyot=rl, n_grid=256, n_pup=96)
        ev = prop.evaluate_dh_and_planet(
            np.array([LAM_REF_UM]), 1.5, 0.015, a0, a0, 0.0, 0.0, n_dh=44
        )
        c_pas = float(ev["mean_contrast"])
        t_ap = float(ev["mean_eta_p_ap"])
        t_core = float(ev["mean_eta_p_core"])
        srows = by_rl[float(rl)]
        t_avgs = np.array([r["t_bandavg_hr"] for r in srows], dtype=np.float64)
        rows.append(
            {
                "r_lyot": float(rl),
                "lyot_area_frac": float(rl ** 2),
                "k_slepian_modes": int(srows[0]["k_slepian_modes"]),
                "passive_c_rho1p5_rs015": c_pas,
                "passive_eta_ap_rho1p5": t_ap,
                "passive_eta_core_rho1p5": t_core,
                "passive_c_over_t2": c_pas / max(t_ap ** 2, 1.0e-12),
                "gmean_t_bandavg_hr": float(np.exp(np.mean(np.log(t_avgs)))),
                "stars": [
                    {
                        "hostname": r["hostname"],
                        "rho_p_ld": r["rho_p_ld"],
                        "t_bandavg_hr": r["t_bandavg_hr"],
                        "med_eta_p": r["med_eta_p"],
                    }
                    for r in srows
                ],
            }
        )
    return rows


def _compute_radial_contrast_curves(
    prop: DualDm4qpmPropagator,
) -> dict[str, Any]:
    """Compute radial contrast from 0.0 to 4.5 l_local/D along 45 deg for R_star grid."""
    s_grid = np.linspace(0.0, 4.5, 91)
    c45 = 1.0 / math.sqrt(2.0)
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    curves: dict[str, list[float]] = {}
    curves_full: dict[str, list[float]] = {}
    for rs in RSTAR_CURVES:
        xs_s, ys_s, ws_s = five_point_disk_quadrature(rs)
        ph_s = 1j * math.pi * (
            xs_s[:, None, None] * prop.uu[None, :, :]
            + ys_s[:, None, None] * prop.vv[None, :, :]
        )
        e_b = prop.p_ent[None, :, :] * np.exp(ph_s)
        e_lyot, _ = prop.propagate_to_lyot_batch(e_b, LAM_REF_UM, a0, a0, 0.0, 0.0)
        # Evaluate along 45 deg diagonal: (x, y) = (s/sqrt(2), s/sqrt(2))
        c_arr = np.empty(len(s_grid), dtype=np.float64)
        cf_arr = np.empty(len(s_grid), dtype=np.float64)
        for ii, sv in enumerate(s_grid):
            xp = np.array([sv * c45], dtype=np.float64)
            ef = prop.propagate_to_focal_grid(e_lyot, xp, xp)[:, 0, 0]
            ival = float(np.sum(ws_s * (np.abs(ef) ** 2)))
            c_arr[ii] = ival / prop.i_peak_lyot
            cf_arr[ii] = ival / prop.i_peak_full
        key = f"{rs:.3f}"
        curves[key] = c_arr.tolist()
        curves_full[key] = cf_arr.tolist()

    # Verify exact R_star^2 scaling between R_star=0.010 and R_star=0.030 at s=1.5 l/D
    idx_15 = int(np.argmin(np.abs(s_grid - 1.5)))
    c_010 = curves["0.010"][idx_15]
    c_030 = curves["0.030"][idx_15]
    ratio_r2 = (c_030 / max(c_010, 1.0e-30)) / (3.0 ** 2)
    return {
        "s_local_ld": s_grid.tolist(),
        "r_star_list_ld": list(RSTAR_CURVES),
        "c_lyot_by_rstar": curves,
        "c_full_by_rstar": curves_full,
        "rstar_sq_scaling_ratio_1p5ld": float(ratio_r2),
    }


def _compute_planet_throughput_curves(
    prop: DualDm4qpmPropagator,
) -> dict[str, Any]:
    """Compute broadband planet throughput from 0.0 to 4.5 l_1.65/D across azimuths."""
    rho_grid = np.linspace(0.0, 4.5, 46)
    lams_eval = (1.0, 1.362, 1.65, 1.8)
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    by_az: dict[str, dict[str, Any]] = {}
    for pa in AZ_DEG_CURVES:
        t_ap_by_lam: dict[str, list[float]] = {}
        t_core_by_lam: dict[str, list[float]] = {}
        t_tot_by_lam: dict[str, list[float]] = {}
        for lam in lams_eval:
            ap_l: list[float] = []
            co_l: list[float] = []
            to_l: list[float] = []
            for rv in rho_grid:
                ev = prop.evaluate_dh_and_planet(
                    np.array([lam]), float(rv), 0.0, a0, a0, 0.0, 0.0,
                    n_dh=36, planet_pa_deg=pa,
                )
                ap_l.append(float(ev["mean_eta_p_ap"]))
                co_l.append(float(ev["mean_eta_p_core"]))
                to_l.append(float(ev["mean_eta_p_tot"]))
            lk = f"{lam:.3f}"
            t_ap_by_lam[lk] = ap_l
            t_core_by_lam[lk] = co_l
            t_tot_by_lam[lk] = to_l

        # Compute IWA50 at 1.65 um (50% of asymptotic outer aperture throughput)
        ap_165 = np.asarray(t_ap_by_lam["1.650"], dtype=np.float64)
        tot_165 = np.asarray(t_tot_by_lam["1.650"], dtype=np.float64)
        t_asymp_ap = float(ap_165[-1]) if pa > 1.0 else 0.785
        t_asymp_tot = float(tot_165[-1]) if pa > 1.0 else 1.0
        half_ap = 0.5 * t_asymp_ap
        half_tot = 0.5 * t_asymp_tot
        iwa50_ap = (
            float(np.interp(half_ap, ap_165, rho_grid)) if ap_165[-1] >= half_ap else math.inf
        )
        iwa50_tot = (
            float(np.interp(half_tot, tot_165, rho_grid)) if tot_165[-1] >= half_tot else math.inf
        )
        by_az[f"{pa:.1f}"] = {
            "pa_deg": float(pa),
            "t_ap_by_lam": t_ap_by_lam,
            "t_core_by_lam": t_core_by_lam,
            "t_tot_by_lam": t_tot_by_lam,
            "iwa50_ap_1p65_ld": iwa50_ap if math.isfinite(iwa50_ap) else None,
            "iwa50_tot_1p65_ld": iwa50_tot if math.isfinite(iwa50_tot) else None,
            "asymp_t_ap_1p65": float(ap_165[-1]),
            "asymp_t_tot_1p65": float(tot_165[-1]),
        }

    return {
        "rho_ref_ld": rho_grid.tolist(),
        "lams_um": list(lams_eval),
        "by_azimuth_deg": by_az,
    }


def _compute_2d_thru_map(prop: DualDm4qpmPropagator, n_xy: int = 61) -> dict[str, np.ndarray]:
    """Compute 2D focal-plane total Lyot transmission T_tot(x, y) over [-3, +3]^2 l/D."""
    xy = np.linspace(-3.0, 3.0, n_xy)
    t_map = np.zeros((n_xy, n_xy), dtype=np.float64)
    # Exploit 4-quadrant mirror symmetry: compute only x >= 0, y >= 0
    pos_idx = np.where(xy >= -1.0e-12)[0]
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    for ix in pos_idx:
        xv = float(xy[ix])
        yv_arr = xy[pos_idx]
        ph = 1j * math.pi * (
            xv * prop.uu[None, :, :] + yv_arr[:, None, None] * prop.vv[None, :, :]
        )
        e_b = prop.p_ent[None, :, :] * np.exp(ph)
        e_l, _ = prop.propagate_to_lyot_batch(e_b, LAM_REF_UM, a0, a0, 0.0, 0.0)
        vals = np.sum(np.abs(e_l) ** 2, axis=(-2, -1)) / prop.sum_p_ent2
        for k, iy in enumerate(pos_idx):
            v = float(vals[k])
            t_map[ix, iy] = v
            t_map[n_xy - 1 - ix, iy] = v
            t_map[ix, n_xy - 1 - iy] = v
            t_map[n_xy - 1 - ix, n_xy - 1 - iy] = v
    return {"xy_ld": xy.astype(np.float32), "t_tot_2d": t_map.astype(np.float32)}


def _xval_20_subbands(
    prop: DualDm4qpmPropagator,
    cat_by_tic: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Cross-validate DualDm4qpmPropagator vs analytic FqpmSlepianEngine over 20 bands."""
    tgt = cat_by_tic[38511251]  # Rana (3.33 l/D, R_star=0.0202)
    rho_p = float(tgt["rho_p_ld"])
    r_star = float(tgt["r_star_ld"])
    mefs = BroadbandMefs4qpmEngine(prop)
    fq_ref = FqpmSlepianEngine()
    subbands = build_subbands()
    a0 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    lams_c: list[float] = []
    t_2d_list: list[float] = []
    t_ref_list: list[float] = []
    eta_2d_list: list[float] = []
    eta_ref_list: list[float] = []
    rel_diffs: list[float] = []

    for sb in subbands:
        lam_c = float(sb["lam_c"])
        sc_l = LAM_REF_UM / lam_c
        # Compare at identical single wavelength lam_c to isolate optical engine accuracy
        sb_1 = {
            "idx": sb["idx"],
            "lam_c": lam_c,
            "dlam_um": sb["dlam_um"],
            "lam_gl": np.array([lam_c]),
            "w_gl": np.array([1.0]),
        }
        sc_2d = mefs.build_subband_scene(
            sb_1, rho_p, r_star, a0, a0, 0.0, 0.0, ez_nr=36, ez_na=56
        )
        rt_1 = broadband_target_rates(tgt, np.array([lam_c]), r_spec=500.0)
        s_2d = solve_polychromatic_mefs_max_snr(sc_2d, rt_1, 1.0e-4)

        sc_ref = fq_ref.build_scene_matrices(rho_p * sc_l, r_star * sc_l)
        s_ref = solve_mefs_max_snr(
            sc_ref["e_p"], sc_ref["C_star"], sc_ref["C_zodi"], sc_ref["C_ez"],
            float(rt_1["f_star"][0]), float(rt_1["f_p"][0]),
            float(rt_1["i_zodi"][0]), float(rt_1["i_ez3z"][0]), 1.0e-4,
        )
        t2 = float(s_2d["t_10"]) / 3600.0
        tr = float(s_ref["t_10"]) / 3600.0
        lams_c.append(lam_c)
        t_2d_list.append(t2)
        t_ref_list.append(tr)
        eta_2d_list.append(float(s_2d["eta_p"]))
        eta_ref_list.append(float(s_ref["eta_p"]))
        rel_diffs.append(abs(t2 - tr) / tr)

    return {
        "star": tgt["hostname"],
        "rho_p_ld": rho_p,
        "r_star_ld": r_star,
        "lams_c_um": lams_c,
        "t10_2d_hr": t_2d_list,
        "t10_analytic_hr": t_ref_list,
        "eta_p_2d": eta_2d_list,
        "eta_p_analytic": eta_ref_list,
        "rel_diff_per_band": rel_diffs,
        "max_rel_diff": float(max(rel_diffs)),
        "mean_rel_diff": float(np.mean(rel_diffs)),
    }


def main() -> None:
    """Execute Stage-1 4QPM Lyot stop scan and full 0-to-4.5 l/D characterization."""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    by_tic = {int(t["tic_id_num"]): t for t in cat_targets}
    rl_stars = [by_tic[tic] for tic in STAR_TICS_RL]

    rl_tasks = [(rl, tgt) for rl in RL_SCAN for tgt in rl_stars]
    print(f"1. Scanning {len(RL_SCAN)} Lyot stop radii R_L ({len(rl_tasks)} workers)...")
    with ProcessPoolExecutor(max_workers=len(rl_tasks)) as ex:
        star_res = list(ex.map(_eval_one_rl_star, rl_tasks))
    rl_rows = _assemble_rl_rows(star_res)

    for r in rl_rows:
        print(
            f"   R_L={r['r_lyot']:.2f} (area={100*r['lyot_area_frac']:5.1f}%, "
            f"K={r['k_slepian_modes']}): gmean_t10={r['gmean_t_bandavg_hr']:6.2f}h | "
            f"C(1.5,0.015)={r['passive_c_rho1p5_rs015']:.2e} | "
            f"T_ap={100*r['passive_eta_ap_rho1p5']:5.1f}%"
        )

    winner = min(rl_rows, key=lambda r: r["gmean_t_bandavg_hr"])
    r_lyot_opt = float(winner["r_lyot"])
    print(
        f"\n2. Selected Optimal Lyot Stop: R_L* = {r_lyot_opt:.2f} "
        f"(gmean t_10 = {winner['gmean_t_bandavg_hr']:.2f} h)"
    )

    prop_opt = DualDm4qpmPropagator(r_lyot=r_lyot_opt, n_grid=256, n_pup=96)
    print("3. Computing 0.0 -> 4.5 l/D radial contrast & azimuthal planet throughput...")
    radial_c = _compute_radial_contrast_curves(prop_opt)
    thru_curves = _compute_planet_throughput_curves(prop_opt)
    map_2d = _compute_2d_thru_map(prop_opt, n_xy=61)
    np.savez_compressed(OUT_NPZ, **map_2d)

    print("4. Cross-validating 2D 4QPM vs analytic FqpmSlepianEngine across 20 sub-bands...")
    xval = _xval_20_subbands(prop_opt, by_tic)
    az45 = thru_curves["by_azimuth_deg"]["45.0"]
    print(
        f"   45-deg IWA50 (ap/tot) = {az45['iwa50_ap_1p65_ld']:.3f} / "
        f"{az45['iwa50_tot_1p65_ld']:.3f} l/D | R_star^2 ratio = "
        f"{radial_c['rstar_sq_scaling_ratio_1p5ld']:.4f}"
    )
    print(
        f"   20-sub-band cross-val on {xval['star']}: "
        f"max rel diff = {100*xval['max_rel_diff']:.2f}%, "
        f"mean = {100*xval['mean_rel_diff']:.2f}%"
    )

    payload = {
        "architecture": "Ideal Achromatic pi-step 4QPM (45 deg optimal planet diagonal)",
        "planet_pa_deg": PLANET_PA_4QPM_DEG,
        "lyot_scan": rl_rows,
        "selected_design": {
            "r_lyot": r_lyot_opt,
            "lyot_area_frac": float(r_lyot_opt ** 2),
            "k_slepian_modes": int(winner["k_slepian_modes"]),
            "phase_shift_rad": math.pi,
            "bandwidth_um": [1.0, 1.8],
            "on_axis_null_contrast": float(radial_c["c_lyot_by_rstar"]["0.000"][30]),
            "iwa50_ap_45deg_1p65_ld": az45["iwa50_ap_1p65_ld"],
            "iwa50_tot_45deg_1p65_ld": az45["iwa50_tot_1p65_ld"],
            "asymp_t_ap_45deg_1p65": az45["asymp_t_ap_1p65"],
            "gmean_t_bandavg_hr": winner["gmean_t_bandavg_hr"],
        },
        "radial_contrast_0_to_4p5": radial_c,
        "planet_throughput_0_to_4p5": thru_curves,
        "xval_20_subbands": xval,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"Saved {OUT_JSON} & {OUT_NPZ} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
