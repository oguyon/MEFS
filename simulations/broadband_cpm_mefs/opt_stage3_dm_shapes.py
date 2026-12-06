#!/usr/bin/env python3
"""Optimize dual 32x32 DM shapes across 16 separations (1.0 - 4.0 l_1.65/D).

Fixes the optimal conjugation locations (z1*, z2*) from Stage 2 and optimizes
(a1, a2) independently at each separation rho_k in {1.0, 1.2, ..., 4.0}
l_1.65/D for broadband contrast over the wavelength-scaled 3.0 l_sub/D planet
aperture across all 20 sub-bands, while preserving planet throughput.
Evaluates converged DMs and flat DMs across all 100 GL intra-sub-band nodes.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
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
    N_DM_ACT,
    R_LYOT_DEFAULT,
    DualDmCpmPropagator,
    build_subbands,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_coronagraph.json"
STAGE2_JSON = OUT_DIR / "stage2_dm_conjugation.json"
OUT_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
OUT_JSON = OUT_DIR / "stage3_dm_summary.json"

RHOS_REF = np.round(np.arange(1.0, 4.01, 0.2), 4)
BETA_THRU = 12.0
REG_STROKE = 2.5
MAXITER = 450

_WORKER_STATE: dict[str, Any] = {}


def _init_worker(
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
) -> None:
    """Initialize 256x256 propagator and wavelength grids per worker."""
    subbands = build_subbands()
    lams_c = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)
    lams_100 = np.concatenate([sb["lam_gl"] for sb in subbands])
    _WORKER_STATE["prop"] = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    _WORKER_STATE["lams_c"] = lams_c
    _WORKER_STATE["lams_100"] = lams_100
    _WORKER_STATE["z1_m"] = float(z1_m)
    _WORKER_STATE["z2_m"] = float(z2_m)


def _optimize_one_sep(rho_ref: float) -> dict[str, Any]:
    """Optimize dual 32x32 DM shapes at one separation rho_ref [l_1.65/D]."""
    prop: DualDmCpmPropagator = _WORKER_STATE["prop"]
    lams_c: np.ndarray = _WORKER_STATE["lams_c"]
    lams_100: np.ndarray = _WORKER_STATE["lams_100"]
    z1_m: float = _WORKER_STATE["z1_m"]
    z2_m: float = _WORKER_STATE["z2_m"]

    t0 = time.perf_counter()
    loss_fn = prop.make_dm_loss_fn(
        lams_c,
        rho_ref=float(rho_ref),
        z1_m=z1_m,
        z2_m=z2_m,
        beta_thru=BETA_THRU,
        reg_stroke=REG_STROKE,
        n_dh=44,
        geom_thru=True,
    )
    x0 = np.zeros(2 * N_DM_ACT * N_DM_ACT, dtype=np.float64)
    res = minimize(
        loss_fn,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": MAXITER, "ftol": 1.0e-14, "gtol": 1.0e-10},
    )
    n2 = N_DM_ACT * N_DM_ACT
    a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
    a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    # Evaluate both Dual-DM and Flat-DM across all 100 intra-sub-band GL wavelengths
    ev_dm = prop.evaluate_dh_and_planet(
        lams_100, float(rho_ref), a1, a2, z1_m, z2_m, n_dh=48
    )
    ev_flat = prop.evaluate_dh_and_planet(
        lams_100, float(rho_ref), a_zero, a_zero, 0.0, 0.0, n_dh=48
    )

    return {
        "rho_ref_ld": float(rho_ref),
        "a1_um": a1,
        "a2_um": a2,
        "nit": int(res.nit),
        "runtime_s": time.perf_counter() - t0,
        "dm_mean_contrast_100": ev_dm["mean_contrast"],
        "dm_worst_peak_100": ev_dm["worst_peak_contrast"],
        "dm_mean_eta_p_ap_100": ev_dm["mean_eta_p_ap"],
        "dm_min_eta_p_ap_100": ev_dm["min_eta_p_ap"],
        "dm_mean_eta_p_tot_100": ev_dm["mean_eta_p_tot"],
        "dm_max_wrap_100": ev_dm["max_wrap_frac"],
        "dm_mean_c_per_lam_100": ev_dm["mean_c_per_lam"].tolist(),
        "dm_eta_p_ap_per_lam_100": ev_dm["eta_p_ap_per_lam"].tolist(),
        "flat_mean_contrast_100": ev_flat["mean_contrast"],
        "flat_worst_peak_100": ev_flat["worst_peak_contrast"],
        "flat_mean_eta_p_ap_100": ev_flat["mean_eta_p_ap"],
        "flat_mean_eta_p_tot_100": ev_flat["mean_eta_p_tot"],
        "flat_mean_c_per_lam_100": ev_flat["mean_c_per_lam"].tolist(),
        "flat_eta_p_ap_per_lam_100": ev_flat["eta_p_ap_per_lam"].tolist(),
        "contrast_gain": ev_flat["mean_contrast"] / ev_dm["mean_contrast"],
        "rel_thru_vs_flat": ev_dm["mean_eta_p_ap"] / ev_flat["mean_eta_p_ap"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "dm1_pv_nm": float((np.max(a1) - np.min(a1)) * 1.0e3),
        "dm2_pv_nm": float((np.max(a2) - np.min(a2)) * 1.0e3),
    }


def main() -> None:
    """Optimize and evaluate dual-DM shapes across all 16 separations."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE2_JSON.open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)

    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)
    z1_m = float(s2["optimal_conjugation"]["z1_m"])
    z2_m = float(s2["optimal_conjugation"]["z2_m"])

    print(
        f"Optimizing dual 32x32 DMs across {len(RHOS_REF)} separations "
        f"at z1={z1_m:+.4f} m, z2={z2_m:+.4f} m..."
    )
    with ProcessPoolExecutor(
        max_workers=len(RHOS_REF),
        initializer=_init_worker,
        initargs=(radii, heights, z1_m, z2_m),
    ) as ex:
        results = list(ex.map(_optimize_one_sep, RHOS_REF.tolist()))

    a1_all = np.stack([r["a1_um"] for r in results], axis=0)
    a2_all = np.stack([r["a2_um"] for r in results], axis=0)
    np.savez_compressed(
        OUT_NPZ,
        rhos_ref_ld=RHOS_REF,
        z1_m=np.float64(z1_m),
        z2_m=np.float64(z2_m),
        a1_all_um=a1_all,
        a2_all_um=a2_all,
    )

    print(
        "\nrho [l/D] | Flat C_mean | Dual-DM C_mean | Gain   | "
        "Flat/DM eta_p_ap | DM1/DM2 RMS [nm]"
    )
    summary_rows: list[dict[str, Any]] = []
    for r in results:
        print(
            f"  {r['rho_ref_ld']:5.2f}   |  {r['flat_mean_contrast_100']:.3e}  |   "
            f"{r['dm_mean_contrast_100']:.3e}    | {r['contrast_gain']:5.1f}x | "
            f"{r['flat_mean_eta_p_ap_100']:.3f} / {r['dm_mean_eta_p_ap_100']:.3f}   | "
            f"{r['dm1_rms_nm']:5.1f} / {r['dm2_rms_nm']:5.1f}"
        )
        summary_rows.append(
            {k: v for k, v in r.items() if k not in ("a1_um", "a2_um")}
        )

    payload = {
        "rhos_ref_ld": RHOS_REF.tolist(),
        "z1_m": z1_m,
        "z2_m": z2_m,
        "beta_thru": BETA_THRU,
        "reg_stroke": REG_STROKE,
        "geom_thru": True,
        "maxiter": MAXITER,
        "separations": summary_rows,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"\nSaved {OUT_NPZ} & {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
