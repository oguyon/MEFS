#!/usr/bin/env python3
"""Optimize dual-DM conjugation locations (z1, z2) for broadband WFC.

Loads the Stage-1 concentric-ring SiO2 FPM design and scans DM conjugation
positions (z1, dz = z2 - z1) on a D_beam = 32 mm (1 mm pitch, 32x32 actuators)
optical relay. Both DMs sit upstream of the FPM. Optimizes broadband contrast
in a wavelength-scaled 3.0 l_sub/D circular disk centered at 2.0 l_1.65/D
across 1.0 - 1.8 um with explicit planet-throughput preservation.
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

from cpm_optics import (
    D_BEAM_MM,
    LAM_REF_UM,
    N_DM_ACT,
    R_LYOT_DEFAULT,
    DualDmCpmPropagator,
    build_subbands,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_coronagraph.json"
OUT_JSON = OUT_DIR / "stage2_dm_conjugation.json"

RHO_TARGET_REF = 2.0
BETA_THRU = 5.0
REG_STROKE = 1.0e-6

Z1_COARSE = (-5.0, -3.5, -2.0, -1.0, 0.0, 1.0, 2.5)
DZ_COARSE = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
MAX_ABS_Z_M = 6.0
LAMS_COARSE = np.geomspace(1.0, 1.8, 10)

_PROP_COARSE: DualDmCpmPropagator | None = None
_PROP_FINE: DualDmCpmPropagator | None = None
_LAMS_FINE: np.ndarray | None = None


def _fresnel_number(lam_um: float, z_m: float) -> float:
    """Compute dimensionless Fresnel number F = D_beam^2 / (lam * |z|)."""
    if abs(z_m) < 1.0e-12:
        return math.inf
    return ((D_BEAM_MM * 1.0e-3) ** 2) / ((lam_um * 1.0e-6) * abs(z_m))


def _init_coarse_worker(radii: np.ndarray, heights: np.ndarray) -> None:
    """Initialize 224x224 coarse propagator per worker process."""
    global _PROP_COARSE
    _PROP_COARSE = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=224, n_pup=80
    )


def _run_coarse_pair(task: tuple[float, float]) -> dict[str, Any]:
    """Optimize dual 32x32 DMs at one coarse (z1, dz) conjugation pair."""
    z1_m, dz_m = task
    z2_m = z1_m + dz_m
    prop = _PROP_COARSE
    assert prop is not None

    loss_fn = prop.make_dm_loss_fn(
        LAMS_COARSE,
        rho_ref=RHO_TARGET_REF,
        z1_m=z1_m,
        z2_m=z2_m,
        beta_thru=BETA_THRU,
        reg_stroke=REG_STROKE,
        n_dh=40,
    )
    x0 = np.zeros(2 * N_DM_ACT * N_DM_ACT, dtype=np.float64)
    res = minimize(
        loss_fn,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1.0e-14, "gtol": 1.0e-10},
    )
    n2 = N_DM_ACT * N_DM_ACT
    a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
    a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
    ev = prop.evaluate_dh_and_planet(
        LAMS_COARSE, RHO_TARGET_REF, a1, a2, z1_m, z2_m, n_dh=44
    )
    return {
        "z1_m": float(z1_m),
        "dz_m": float(dz_m),
        "z2_m": float(z2_m),
        "f_1p65_dz": _fresnel_number(LAM_REF_UM, dz_m),
        "mean_contrast": ev["mean_contrast"],
        "worst_peak_contrast": ev["worst_peak_contrast"],
        "mean_eta_p_ap": ev["mean_eta_p_ap"],
        "mean_eta_p_tot": ev["mean_eta_p_tot"],
        "max_wrap_frac": ev["max_wrap_frac"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "nit": int(res.nit),
    }


def _init_fine_worker(radii: np.ndarray, heights: np.ndarray) -> None:
    """Initialize 256x256 production propagator per worker process."""
    global _PROP_FINE, _LAMS_FINE
    _PROP_FINE = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    _LAMS_FINE = np.array([sb["lam_c"] for sb in build_subbands()], dtype=np.float64)


def _run_fine_pair(task: tuple[float, float, int]) -> dict[str, Any]:
    """Optimize dual 32x32 DMs at one fine (z1, dz) pair across 20 sub-bands."""
    z1_m, dz_m, maxiter = task
    z2_m = z1_m + dz_m
    prop = _PROP_FINE
    lams = _LAMS_FINE
    assert prop is not None and lams is not None

    loss_fn = prop.make_dm_loss_fn(
        lams,
        rho_ref=RHO_TARGET_REF,
        z1_m=z1_m,
        z2_m=z2_m,
        beta_thru=BETA_THRU,
        reg_stroke=REG_STROKE,
        n_dh=44,
    )
    x0 = np.zeros(2 * N_DM_ACT * N_DM_ACT, dtype=np.float64)
    res = minimize(
        loss_fn,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1.0e-14, "gtol": 1.0e-10},
    )
    n2 = N_DM_ACT * N_DM_ACT
    a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
    a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
    ev = prop.evaluate_dh_and_planet(lams, RHO_TARGET_REF, a1, a2, z1_m, z2_m, n_dh=48)
    return {
        "z1_m": float(z1_m),
        "dz_m": float(dz_m),
        "z2_m": float(z2_m),
        "mean_contrast": ev["mean_contrast"],
        "worst_peak_contrast": ev["worst_peak_contrast"],
        "mean_c_per_lam": ev["mean_c_per_lam"].tolist(),
        "peak_c_per_lam": ev["peak_c_per_lam"].tolist(),
        "eta_p_ap_per_lam": ev["eta_p_ap_per_lam"].tolist(),
        "eta_p_tot_per_lam": ev["eta_p_tot_per_lam"].tolist(),
        "mean_eta_p_ap": ev["mean_eta_p_ap"],
        "min_eta_p_ap": ev["min_eta_p_ap"],
        "mean_eta_p_tot": ev["mean_eta_p_tot"],
        "max_wrap_frac": ev["max_wrap_frac"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "dm1_pv_nm": float((np.max(a1) - np.min(a1)) * 1.0e3),
        "dm2_pv_nm": float((np.max(a2) - np.min(a2)) * 1.0e3),
        "a1_um": a1,
        "a2_um": a2,
        "nit": int(res.nit),
    }


def main() -> None:
    """Execute coarse and fine dual-DM conjugation optimization."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)

    # Flat-DM baseline at 256x256 across all 20 sub-bands
    prop_256 = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    lams_20 = np.array([sb["lam_c"] for sb in build_subbands()], dtype=np.float64)
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    flat_ev = prop_256.evaluate_dh_and_planet(
        lams_20, RHO_TARGET_REF, a_zero, a_zero, 0.0, 0.0, n_dh=48
    )
    print(
        f"1. Stage-1 Flat-DM baseline (3 l_sub/D @ 2.0 l_1.65/D): "
        f"mean C={flat_ev['mean_contrast']:.3e}, peak C={flat_ev['worst_peak_contrast']:.3e}, "
        f"eta_p_ap={flat_ev['mean_eta_p_ap']:.4f}"
    )

    # Coarse 2D parallel scan subject to max(|z1|, |z2|) <= MAX_ABS_Z_M + single-DM
    coarse_tasks = [
        (z1, dz)
        for z1 in Z1_COARSE
        for dz in DZ_COARSE
        if max(abs(z1), abs(z1 + dz)) <= MAX_ABS_Z_M + 1.0e-9
    ] + [(0.0, 0.0)]
    print(
        f"2. Running {len(coarse_tasks)} coarse (z1, dz) conjugation pairs on 224x224..."
    )
    t1 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=len(coarse_tasks),
        initializer=_init_coarse_worker,
        initargs=(radii, heights),
    ) as ex:
        coarse_res = list(ex.map(_run_coarse_pair, coarse_tasks))
    single_dm = coarse_res[-1]
    coarse_grid = coarse_res[:-1]
    print(f"   Coarse scan finished in {time.perf_counter() - t1:.1f} s.")
    print(
        f"   Single-DM (z1=0, z2=0): mean C={single_dm['mean_contrast']:.3e}, "
        f"eta_p_ap={single_dm['mean_eta_p_ap']:.4f}"
    )

    # Rank coarse pairs by throughput-weighted contrast: mean_C / (eta_p_ap^beta)
    for rec in coarse_grid:
        rec["score_c_over_eta_b"] = rec["mean_contrast"] / max(
            rec["mean_eta_p_ap"] ** BETA_THRU, 1.0e-12
        )
    coarse_sorted = sorted(coarse_grid, key=lambda r: r["score_c_over_eta_b"])
    print("   Top 10 coarse (z1, dz) pairs:")
    for r in coarse_sorted[:10]:
        print(
            f"     z1={r['z1_m']:+5.2f}m, dz={r['dz_m']:5.2f}m "
            f"(F1.65={r['f_1p65_dz']:6.1f}): meanC={r['mean_contrast']:.3e}, "
            f"eta_p={r['mean_eta_p_ap']:.4f}, wrap={r['max_wrap_frac']:.2e}, "
            f"rms={r['dm1_rms_nm']:.1f}/{r['dm2_rms_nm']:.1f}nm"
        )

    # Fine local grid around top coarse candidate + symmetric straddle + z1=0 slices
    best_c = coarse_sorted[0]
    z1_c, dz_c = best_c["z1_m"], best_c["dz_m"]
    z1_off = [round(z1_c + off, 3) for off in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    dz_vals = sorted(
        set(max(0.5, round(dz_c * fac, 3)) for fac in (0.6, 0.8, 1.0, 1.2, 1.4))
    )
    pair_set: set[tuple[float, float]] = set()
    for dz_v in dz_vals:
        for z1_v in z1_off + [round(-0.5 * dz_v, 3), 0.0]:
            if max(abs(z1_v), abs(z1_v + dz_v)) <= MAX_ABS_Z_M + 1.0e-9:
                pair_set.add((z1_v, dz_v))
    fine_tasks = [(z1, dz, 400) for (z1, dz) in sorted(pair_set)]
    # Include z1=0, dz=0 single-DM at 256x256
    fine_tasks.append((0.0, 0.0, 400))

    print(
        f"3. Running {len(fine_tasks)} fine 256x256 optimizations across 20 sub-bands..."
    )
    t2 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(36, len(fine_tasks)),
        initializer=_init_fine_worker,
        initargs=(radii, heights),
    ) as ex:
        fine_res = list(ex.map(_run_fine_pair, fine_tasks))
    print(f"   Fine refinement finished in {time.perf_counter() - t2:.1f} s.")

    fine_single = fine_res[-1]
    fine_grid = fine_res[:-1]
    for rec in fine_grid:
        rec["score_c_over_eta_b"] = rec["mean_contrast"] / max(
            rec["mean_eta_p_ap"] ** BETA_THRU, 1.0e-12
        )
    fine_valid = [
        r
        for r in fine_grid
        if r["max_wrap_frac"] < 1.0e-5
        and r["mean_eta_p_ap"] >= 0.80 * flat_ev["mean_eta_p_ap"]
    ]
    if not fine_valid:
        fine_valid = [r for r in fine_grid if r["max_wrap_frac"] < 1.0e-4] or fine_grid
    best_fine = min(fine_valid, key=lambda r: r["score_c_over_eta_b"])
    z1_zero_valid = [r for r in fine_valid if abs(r["z1_m"]) < 1.0e-9]
    best_z1_zero = (
        min(z1_zero_valid, key=lambda r: r["score_c_over_eta_b"])
        if z1_zero_valid
        else min(
            [r for r in fine_grid if abs(r["z1_m"]) < 1.0e-9],
            key=lambda r: r["score_c_over_eta_b"],
        )
    )

    z1_star = best_fine["z1_m"]
    z2_star = best_fine["z2_m"]
    dz_star = best_fine["dz_m"]
    gain_vs_flat = flat_ev["mean_contrast"] / best_fine["mean_contrast"]
    gain_vs_single = fine_single["mean_contrast"] / best_fine["mean_contrast"]
    rel_thru = best_fine["mean_eta_p_ap"] / flat_ev["mean_eta_p_ap"]

    print("\n4. Optimal Dual-DM Conjugation Selected:")
    print(
        f"   z1* = {z1_star:+.4f} m ({z1_star*1e3:+.1f} mm), "
        f"z2* = {z2_star:+.4f} m ({z2_star*1e3:+.1f} mm), dz* = {dz_star:.4f} m"
    )
    for lam_v in (1.0, 1.4, 1.65, 1.8):
        print(
            f"   Fresnel(lam={lam_v:.2f} um): F(z1)={_fresnel_number(lam_v, z1_star):.1f}, "
            f"F(z2)={_fresnel_number(lam_v, z2_star):.1f}, "
            f"F(dz)={_fresnel_number(lam_v, dz_star):.1f}"
        )
    print(
        f"   Mean DH contrast: {best_fine['mean_contrast']:.3e} "
        f"(gain vs flat = {gain_vs_flat:.2f}x, gain vs single-DM = {gain_vs_single:.2f}x)"
    )
    print(
        f"   Planet in-aperture throughput: {best_fine['mean_eta_p_ap']:.4f} "
        f"({100.0 * rel_thru:.2f}% of Stage-1 flat DM)"
    )
    print(
        f"   DM1/DM2 RMS stroke: {best_fine['dm1_rms_nm']:.1f} / "
        f"{best_fine['dm2_rms_nm']:.1f} nm | max wraparound = {best_fine['max_wrap_frac']:.2e}"
    )

    # Strip heavy 2D DM arrays before JSON export
    fine_summary = [
        {k: v for k, v in r.items() if k not in ("a1_um", "a2_um")} for r in fine_grid
    ]
    best_opt_clean = {
        k: v for k, v in best_fine.items() if k not in ("a1_um", "a2_um")
    }
    best_z0_clean = {
        k: v for k, v in best_z1_zero.items() if k not in ("a1_um", "a2_um")
    }
    single_clean = {
        k: v for k, v in fine_single.items() if k not in ("a1_um", "a2_um")
    }

    payload = {
        "d_beam_mm": D_BEAM_MM,
        "pitch_mm": D_BEAM_MM / N_DM_ACT,
        "mems_9p6mm_scale_factor": (9.6 / D_BEAM_MM) ** 2,
        "n_act": N_DM_ACT,
        "rho_target_ref_ld": RHO_TARGET_REF,
        "beta_thru": BETA_THRU,
        "reg_stroke": REG_STROKE,
        "flat_dm_baseline": {
            "mean_contrast": flat_ev["mean_contrast"],
            "worst_peak_contrast": flat_ev["worst_peak_contrast"],
            "mean_eta_p_ap": flat_ev["mean_eta_p_ap"],
            "mean_eta_p_tot": flat_ev["mean_eta_p_tot"],
            "mean_c_per_lam": flat_ev["mean_c_per_lam"].tolist(),
            "eta_p_ap_per_lam": flat_ev["eta_p_ap_per_lam"].tolist(),
        },
        "single_dm_baseline_256": single_clean,
        "coarse_scan_224": coarse_grid,
        "fine_scan_256": fine_summary,
        "optimal_conjugation": {
            "z1_m": float(z1_star),
            "z2_m": float(z2_star),
            "dz_m": float(dz_star),
            "z1_mm": float(z1_star * 1.0e3),
            "z2_mm": float(z2_star * 1.0e3),
            "dz_mm": float(dz_star * 1.0e3),
            "z1_mems_9p6mm_m": float(z1_star * ((9.6 / D_BEAM_MM) ** 2)),
            "z2_mems_9p6mm_m": float(z2_star * ((9.6 / D_BEAM_MM) ** 2)),
            "dz_mems_9p6mm_m": float(dz_star * ((9.6 / D_BEAM_MM) ** 2)),
            "fresnel_z1": {
                f"{lv:.2f}": _fresnel_number(lv, z1_star)
                for lv in (1.0, 1.4, 1.65, 1.8)
            },
            "fresnel_z2": {
                f"{lv:.2f}": _fresnel_number(lv, z2_star)
                for lv in (1.0, 1.4, 1.65, 1.8)
            },
            "fresnel_dz": {
                f"{lv:.2f}": _fresnel_number(lv, dz_star)
                for lv in (1.0, 1.4, 1.65, 1.8)
            },
            "gain_vs_flat_mean_contrast": float(gain_vs_flat),
            "gain_vs_single_dm_mean_contrast": float(gain_vs_single),
            "rel_planet_throughput_vs_flat": float(rel_thru),
            "metrics": best_opt_clean,
        },
        "best_z1_zero_256": best_z0_clean,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
