#!/usr/bin/env python3
"""Optimize Stage-2 photonic chip modes across 16 separations and 20 sub-bands.

Evaluates all 16 separations (1.0 - 4.0 l_1.65/D, step 0.2) x 20 constant-R
sub-bands (5 GL quadrature wavelengths per sub-band) using exact polychromatic
Slepian lantern back-propagation through the optimized Dual-DM + Fresnel +
SiO2 FPM optical system. Compares:
- fixed_1e9 and fixed_1e10 raw broadband contrast (r_star = 0 and 0.01 l/D)
- naive matched filter vs. fiducial Solar-twin SNR-optimal (R=500, d=0 & 1e-3)
- finite-mode lantern sensitivity (K_PL = 19 and 37 vs. full Slepian basis)
- monochromatic sub-band center vs. 5-node GL polychromatic decoherence
- flat DMs vs. optimized dual 32x32 DMs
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

from cpm_optics import (
    R_LYOT_DEFAULT,
    BroadbandMefsEngine,
    DualDmCpmPropagator,
    broadband_target_rates,
    build_subbands,
    solve_polychromatic_mefs_fixed_contrast,
    solve_polychromatic_mefs_max_snr,
    solve_polychromatic_mefs_naive,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_coronagraph.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"
OUT_JSON = OUT_DIR / "stage4_photonic_grid.json"
OUT_NPZ = OUT_DIR / "stage4_chip_modes.npz"

# Fiducial Solar-twin target at d = 10 pc (H = 3.34, Teff = 5778 K)
FIDUCIAL_TARGET = {
    "st_teff": 5778.0,
    "f_star_eps": 2.946e6,
    "f_planet_eps": 2.946e6 * 1.270e-10,
    "i_zodi_ld2_eps": 1.38e-3,
    "i_ez3z_ld2_eps": 1.43e-2,
}

_WSTATE: dict[str, Any] = {}


def _init_worker(
    radii: np.ndarray,
    heights: np.ndarray,
    z1_m: float,
    z2_m: float,
    rhos: np.ndarray,
    a1_all: np.ndarray,
    a2_all: np.ndarray,
) -> None:
    """Initialize 256x256 MEFS engine and DM arrays per worker."""
    prop = DualDmCpmPropagator(
        radii, heights, r_lyot=R_LYOT_DEFAULT, n_grid=256, n_pup=96
    )
    mefs = BroadbandMefsEngine(prop)
    _WSTATE["mefs"] = mefs
    _WSTATE["subbands"] = build_subbands()
    _WSTATE["z1_m"] = float(z1_m)
    _WSTATE["z2_m"] = float(z2_m)
    _WSTATE["rhos"] = rhos
    _WSTATE["a1_all"] = a1_all
    _WSTATE["a2_all"] = a2_all


def _process_one_sep(idx_rho: int) -> dict[str, Any]:
    """Build all 20 sub-bands at separation idx_rho and solve chip modes."""
    mefs: BroadbandMefsEngine = _WSTATE["mefs"]
    subbands = _WSTATE["subbands"]
    z1_m: float = _WSTATE["z1_m"]
    z2_m: float = _WSTATE["z2_m"]
    rho_ref = float(_WSTATE["rhos"][idx_rho])
    a1 = _WSTATE["a1_all"][idx_rho]
    a2 = _WSTATE["a2_all"][idx_rho]
    a_zero = np.zeros_like(a1)

    t0 = time.perf_counter()
    n_sub = len(subbands)
    w_fix9 = np.empty((n_sub, mefs.K), dtype=np.complex128)
    w_snr0 = np.empty((n_sub, mefs.K), dtype=np.complex128)
    w_snr3 = np.empty((n_sub, mefs.K), dtype=np.complex128)
    sb_rows: list[dict[str, Any]] = []

    for b, sb in enumerate(subbands):
        # 1. Polychromatic scene with resolved fiducial star r_star = 0.01 l_1.65/D
        sc_dm = mefs.build_subband_scene(
            sb, rho_ref=rho_ref, r_star_ref=0.01, a1_um=a1, a2_um=a2,
            z1_m=z1_m, z2_m=z2_m,
        )
        # 2. Point-source scene (r_star = 0.0) for pure Stage-1/2 contrast check
        sc_pt = mefs.build_subband_scene(
            sb, rho_ref=rho_ref, r_star_ref=0.0, a1_um=a1, a2_um=a2,
            z1_m=z1_m, z2_m=z2_m, ez_nr=20, ez_na=32,
        )
        # 3. Flat-DM resolved-star scene (quantifies dual-DM boost)
        sc_flat = mefs.build_subband_scene(
            sb, rho_ref=rho_ref, r_star_ref=0.01, a1_um=a_zero, a2_um=a_zero,
            z1_m=0.0, z2_m=0.0, ez_nr=24, ez_na=40,
        )

        rates = broadband_target_rates(FIDUCIAL_TARGET, sb["lam_gl"], r_spec=500.0)

        sol_f9 = solve_polychromatic_mefs_fixed_contrast(
            sc_dm, rates, dark=0.0, target_contrast=1.0e9
        )
        sol_f10 = solve_polychromatic_mefs_fixed_contrast(
            sc_dm, rates, dark=0.0, target_contrast=1.0e10
        )
        sol_pt9 = solve_polychromatic_mefs_fixed_contrast(
            sc_pt, rates, dark=0.0, target_contrast=1.0e9
        )
        sol_naive = solve_polychromatic_mefs_naive(sc_dm, rates, dark=0.0)
        sol_opt0 = solve_polychromatic_mefs_max_snr(sc_dm, rates, dark=0.0)
        sol_opt3 = solve_polychromatic_mefs_max_snr(sc_dm, rates, dark=1.0e-3)
        sol_k19 = solve_polychromatic_mefs_max_snr(
            sc_dm, rates, dark=0.0, k_modes=19
        )
        sol_k37 = solve_polychromatic_mefs_max_snr(
            sc_dm, rates, dark=0.0, k_modes=37
        )
        sol_flat0 = solve_polychromatic_mefs_max_snr(sc_flat, rates, dark=0.0)
        sol_flat_f9 = solve_polychromatic_mefs_fixed_contrast(
            sc_flat, rates, dark=0.0, target_contrast=1.0e9
        )

        # Monochromatic center-wavelength check inside sub-band (node j=2)
        j_mid = len(sb["lam_gl"]) // 2
        sc_mono = {
            "sub_idx": sc_dm["sub_idx"],
            "lam_c": sc_dm["lam_c"],
            "dlam_um": sc_dm["dlam_um"],
            "lam_gl": sc_dm["lam_gl"][j_mid : j_mid + 1],
            "w_gl": np.array([1.0], dtype=np.float64),
            "e_p_gl": sc_dm["e_p_gl"][j_mid : j_mid + 1],
            "C_star_gl": sc_dm["C_star_gl"][j_mid : j_mid + 1],
            "C_zodi_gl": sc_dm["C_zodi_gl"][j_mid : j_mid + 1],
            "C_ez_gl": sc_dm["C_ez_gl"][j_mid : j_mid + 1],
        }
        rates_mono = broadband_target_rates(
            FIDUCIAL_TARGET, sc_mono["lam_gl"], r_spec=500.0
        )
        sol_mono_opt0 = solve_polychromatic_mefs_max_snr(
            sc_mono, rates_mono, dark=0.0
        )
        sol_mono_f9 = solve_polychromatic_mefs_fixed_contrast(
            sc_mono, rates_mono, dark=0.0, target_contrast=1.0e9
        )

        w_fix9[b] = sol_f9["w"]
        w_snr0[b] = sol_opt0["w"]
        w_snr3[b] = sol_opt3["w"]

        sb_rows.append(
            {
                "sub_idx": b,
                "lam_c_um": float(sb["lam_c"]),
                "pt_fix9_eta_p": sol_pt9["eta_p"],
                "pt_fix9_contrast": sol_pt9["raw_contrast"],
                "fix9_eta_p": sol_f9["eta_p"],
                "fix9_eta_star": sol_f9["eta_star"],
                "fix9_contrast": sol_f9["raw_contrast"],
                "fix10_eta_p": sol_f10["eta_p"],
                "fix10_contrast": sol_f10["raw_contrast"],
                "naive_eta_p": sol_naive["eta_p"],
                "naive_contrast": sol_naive["raw_contrast"],
                "naive_t10_hr": sol_naive["t_10"] / 3600.0,
                "opt0_eta_p": sol_opt0["eta_p"],
                "opt0_contrast": sol_opt0["raw_contrast"],
                "opt0_t10_hr": sol_opt0["t_10"] / 3600.0,
                "opt0_grad_norm": sol_opt0["sphere_grad_norm"],
                "opt3_eta_p": sol_opt3["eta_p"],
                "opt3_contrast": sol_opt3["raw_contrast"],
                "opt3_t10_hr": sol_opt3["t_10"] / 3600.0,
                "k19_eta_p": sol_k19["eta_p"],
                "k19_t10_hr": sol_k19["t_10"] / 3600.0,
                "k37_eta_p": sol_k37["eta_p"],
                "k37_t10_hr": sol_k37["t_10"] / 3600.0,
                "flat_opt0_eta_p": sol_flat0["eta_p"],
                "flat_opt0_t10_hr": sol_flat0["t_10"] / 3600.0,
                "flat_fix9_eta_p": sol_flat_f9["eta_p"],
                "mono_opt0_eta_p": sol_mono_opt0["eta_p"],
                "mono_opt0_t10_hr": sol_mono_opt0["t_10"] / 3600.0,
                "mono_fix9_eta_p": sol_mono_f9["eta_p"],
                "poly_over_mono_t10_ratio": sol_opt0["t_10"] / sol_mono_opt0["t_10"],
                "flat_over_dm_t10_ratio": sol_flat0["t_10"] / sol_opt0["t_10"],
                "k19_over_full_t10_ratio": sol_k19["t_10"] / sol_opt0["t_10"],
                "k37_over_full_t10_ratio": sol_k37["t_10"] / sol_opt0["t_10"],
            }
        )

    return {
        "rho_ref_ld": rho_ref,
        "runtime_s": time.perf_counter() - t0,
        "subbands": sb_rows,
        "w_fix9": w_fix9,
        "w_snr0": w_snr0,
        "w_snr3": w_snr3,
    }


def main() -> None:
    """Evaluate all 16 separations x 20 sub-bands and save chip grid outputs."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    radii = np.array(s1["selected_design"]["radii_ref_ld"], dtype=np.float64)
    heights = np.array(s1["selected_design"]["heights_um"], dtype=np.float64)

    dm_npz = np.load(STAGE3_NPZ)
    rhos = dm_npz["rhos_ref_ld"]
    z1_m = float(dm_npz["z1_m"])
    z2_m = float(dm_npz["z2_m"])
    a1_all = dm_npz["a1_all_um"]
    a2_all = dm_npz["a2_all_um"]

    print(
        f"Optimizing Stage-2 photonic chip modes across {len(rhos)} separations "
        f"x 20 sub-bands..."
    )
    with ProcessPoolExecutor(
        max_workers=len(rhos),
        initializer=_init_worker,
        initargs=(radii, heights, z1_m, z2_m, rhos, a1_all, a2_all),
    ) as ex:
        results = list(ex.map(_process_one_sep, range(len(rhos))))

    w_fix9_all = np.stack([r["w_fix9"] for r in results], axis=0)
    w_snr0_all = np.stack([r["w_snr0"] for r in results], axis=0)
    w_snr3_all = np.stack([r["w_snr3"] for r in results], axis=0)
    np.savez_compressed(
        OUT_NPZ,
        rhos_ref_ld=rhos,
        w_fix9_all=w_fix9_all,
        w_snr0_all=w_snr0_all,
        w_snr3_all=w_snr3_all,
    )

    print(
        "\nrho [l/D] | Med fix9 eta_p | Med opt0 eta_p | Poly/Mono t10 | "
        "Flat/DM t10 | K19/Full | K37/Full"
    )
    rows_clean: list[dict[str, Any]] = []
    for r in results:
        sbs = r["subbands"]
        med_f9 = float(np.median([x["fix9_eta_p"] for x in sbs]))
        med_o0 = float(np.median([x["opt0_eta_p"] for x in sbs]))
        med_pm = float(np.median([x["poly_over_mono_t10_ratio"] for x in sbs]))
        med_fd = float(np.median([x["flat_over_dm_t10_ratio"] for x in sbs]))
        med_k19 = float(np.median([x["k19_over_full_t10_ratio"] for x in sbs]))
        med_k37 = float(np.median([x["k37_over_full_t10_ratio"] for x in sbs]))
        print(
            f"  {r['rho_ref_ld']:5.2f}   |     {med_f9:.4f}     |     {med_o0:.4f}     "
            f"|     {med_pm:.4f}    |    {med_fd:.3f}    |  {med_k19:.4f}  |  {med_k37:.4f}"
        )
        rows_clean.append(
            {
                "rho_ref_ld": r["rho_ref_ld"],
                "runtime_s": r["runtime_s"],
                "subbands": sbs,
            }
        )

    payload = {
        "rhos_ref_ld": rhos.tolist(),
        "z1_m": z1_m,
        "z2_m": z2_m,
        "k_slepian_full": int(w_fix9_all.shape[2]),
        "grid": rows_clean,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"\nSaved {OUT_NPZ} & {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
