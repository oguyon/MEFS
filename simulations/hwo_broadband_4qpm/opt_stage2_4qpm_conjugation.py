#!/usr/bin/env python3
"""Stage-2 Dual-DM conjugation optimization (z1, z2) for Ideal 4QPM + MEFS.

Loads the Stage-1 optimal Lyot stop R_L* from `output/stage1_4qpm_lyot.json`,
scans (z1, dz = z2 - z1) with |z1|, |z2| <= 6.0 m (32 mm beam, 1 mm pitch)
using finite-star `make_dm_bandavg_loss_fn`, and scores top fine candidates
plus Flat DM, Single Pupil DM (0, 0), One-Sided (0, +6 m), and symmetric pairs
directly through the 20-sub-band `BroadbandMefs4qpmEngine` on Lalande 21185
(0.98 l/D), 61 UMa (1.44 l/D), and 107 Piscium (1.55 l/D) at R=500, d=1e-4.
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

from optics_4qpm_core import (
    D_BEAM_MM,
    DEFAULT_CATALOG_PATH,
    LAM_REF_UM,
    N_DM_ACT,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    solve_polychromatic_mefs_max_snr,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
OUT_JSON = OUT_DIR / "stage2_4qpm_conjugation.json"

RHO_SCAN_REF = 1.4
RSTAR_SCAN_REF = 0.015
C_BG_REF = 1.0e-5
REG_STROKE = 500.0
W_CORE = 0.75

Z1_COARSE = (-5.0, -3.5, -2.0, -1.0, 0.0, 1.0, 2.5)
DZ_COARSE = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
MAX_ABS_Z_M = 6.0
LAMS_COARSE = np.geomspace(1.0, 1.8, 10)
# Inner/mid stars where Dual-DM micro-stroke boosts planet core & finite-star control
STAR_TICS_STAGE2 = (166646191, 101641846, 113710966)  # Lalande 21185, 61 UMa, 107 Psc

_STATE: dict[str, Any] = {}


def _fresnel_number(lam_um: float, z_m: float) -> float:
    """Compute dimensionless Fresnel number F = D_beam^2 / (lam * |z|)."""
    if abs(z_m) < 1.0e-12:
        return math.inf
    return ((D_BEAM_MM * 1.0e-3) ** 2) / ((lam_um * 1.0e-6) * abs(z_m))


def _proxy_bandavg_score(ev: dict[str, Any]) -> float:
    """Evaluate band-average surrogate score from evaluate_dh_and_planet."""
    lams = np.asarray(ev["lams_um"], dtype=np.float64)
    c_l = np.asarray(ev["mean_c_per_lam"], dtype=np.float64)
    t_ap = np.asarray(ev["eta_p_ap_per_lam"], dtype=np.float64)
    t_co = np.asarray(ev["eta_p_core_per_lam"], dtype=np.float64)
    eta_eff = (1.0 - W_CORE) * t_ap + W_CORE * (t_co / 0.65)
    bg = C_BG_REF * ((lams / LAM_REF_UM) ** 2)
    return float(np.mean((bg + c_l) / np.maximum(eta_eff ** 2, 1.0e-8)))


def _seed_vec() -> np.ndarray:
    """Return deterministic tiny non-zero seed to break exact flat-DM symmetry."""
    return np.random.default_rng(7).normal(0.0, 1.0e-4, 2 * N_DM_ACT * N_DM_ACT)


def _init_coarse_worker(r_lyot: float) -> None:
    """Initialize 224x224 4QPM propagator per coarse worker."""
    _STATE["prop_c"] = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=224, n_pup=80)


def _run_coarse_pair(task: tuple[float, float]) -> dict[str, Any]:
    """Optimize dual 32x32 DMs at one coarse (z1, dz) conjugation pair."""
    z1_m, dz_m = task
    z2_m = z1_m + dz_m
    prop: DualDm4qpmPropagator = _STATE["prop_c"]
    loss_fn = prop.make_dm_bandavg_loss_fn(
        LAMS_COARSE,
        rho_ref=RHO_SCAN_REF,
        r_star_ref=RSTAR_SCAN_REF,
        z1_m=z1_m,
        z2_m=z2_m,
        c_bg_ref=C_BG_REF,
        gamma_star=1.0,
        w_core=W_CORE,
        reg_stroke=REG_STROKE,
        n_dh=36,
    )
    n2 = N_DM_ACT * N_DM_ACT
    res = minimize(
        loss_fn,
        _seed_vec(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 140, "ftol": 1.0e-13, "gtol": 1.0e-9},
    )
    a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
    a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
    ev = prop.evaluate_dh_and_planet(
        LAMS_COARSE, RHO_SCAN_REF, RSTAR_SCAN_REF, a1, a2, z1_m, z2_m, n_dh=40
    )
    return {
        "z1_m": float(z1_m),
        "dz_m": float(dz_m),
        "z2_m": float(z2_m),
        "f_1p65_dz": _fresnel_number(LAM_REF_UM, dz_m),
        "mean_contrast": ev["mean_contrast"],
        "worst_peak_contrast": ev["worst_peak_contrast"],
        "mean_eta_p_ap": ev["mean_eta_p_ap"],
        "mean_eta_p_core": ev["mean_eta_p_core"],
        "max_wrap_frac": ev["max_wrap_frac"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "proxy_bandavg": _proxy_bandavg_score(ev),
    }


def _init_fine_worker(r_lyot: float) -> None:
    """Initialize 256x256 4QPM propagator and 20-sub-band MEFS engine per worker."""
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    _STATE["prop_f"] = prop
    _STATE["mefs"] = BroadbandMefs4qpmEngine(prop)
    _STATE["subbands"] = build_subbands()
    _STATE["lams_20"] = np.array([sb["lam_c"] for sb in _STATE["subbands"]], dtype=np.float64)


def _run_fine_pair(task: tuple[float, float, int]) -> dict[str, Any]:
    """Optimize dual 32x32 DMs at one fine (z1, dz) pair across 20 sub-bands."""
    z1_m, dz_m, maxiter = task
    z2_m = z1_m + dz_m
    prop: DualDm4qpmPropagator = _STATE["prop_f"]
    lams: np.ndarray = _STATE["lams_20"]
    loss_fn = prop.make_dm_bandavg_loss_fn(
        lams,
        rho_ref=RHO_SCAN_REF,
        r_star_ref=RSTAR_SCAN_REF,
        z1_m=z1_m,
        z2_m=z2_m,
        c_bg_ref=C_BG_REF,
        gamma_star=1.0,
        w_core=W_CORE,
        reg_stroke=REG_STROKE,
        n_dh=40,
    )
    n2 = N_DM_ACT * N_DM_ACT
    res = minimize(
        loss_fn,
        _seed_vec(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1.0e-13, "gtol": 1.0e-9},
    )
    a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
    a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
    ev = prop.evaluate_dh_and_planet(
        lams, RHO_SCAN_REF, RSTAR_SCAN_REF, a1, a2, z1_m, z2_m, n_dh=44
    )
    return {
        "z1_m": float(z1_m),
        "dz_m": float(dz_m),
        "z2_m": float(z2_m),
        "mean_contrast": ev["mean_contrast"],
        "worst_peak_contrast": ev["worst_peak_contrast"],
        "mean_c_per_lam": ev["mean_c_per_lam"].tolist(),
        "eta_p_ap_per_lam": ev["eta_p_ap_per_lam"].tolist(),
        "eta_p_core_per_lam": ev["eta_p_core_per_lam"].tolist(),
        "mean_eta_p_ap": ev["mean_eta_p_ap"],
        "mean_eta_p_core": ev["mean_eta_p_core"],
        "max_wrap_frac": ev["max_wrap_frac"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "proxy_bandavg": _proxy_bandavg_score(ev),
    }


def _score_real_mefs_worker(
    task: tuple[float, float, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Score one (z1, z2) pair via 20-sub-band MEFS on Lalande 21185, 61 UMa & 107 Psc."""
    z1_m, z2_m, targets = task
    prop: DualDm4qpmPropagator = _STATE["prop_f"]
    mefs: BroadbandMefs4qpmEngine = _STATE["mefs"]
    subbands = _STATE["subbands"]
    lams: np.ndarray = _STATE["lams_20"]
    n2 = N_DM_ACT * N_DM_ACT

    star_recs: list[dict[str, Any]] = []
    t_avgs: list[float] = []
    max_wrap = 0.0
    mean_c_all = 0.0
    mean_eta_all = 0.0
    n_t = float(len(targets))

    for tgt in targets:
        rho_p = float(tgt["rho_p_ld"])
        r_star = float(tgt["r_star_ld"])
        loss_fn = prop.make_dm_bandavg_loss_fn(
            lams,
            rho_ref=rho_p,
            r_star_ref=r_star,
            z1_m=z1_m,
            z2_m=z2_m,
            c_bg_ref=C_BG_REF,
            gamma_star=1.0,
            w_core=W_CORE,
            reg_stroke=REG_STROKE,
            n_dh=40,
        )
        res = minimize(
            loss_fn,
            _seed_vec(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 160, "ftol": 1.0e-13, "gtol": 1.0e-9},
        )
        a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
        a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)

        t_sbs = np.empty(len(subbands), dtype=np.float64)
        eta_sbs = np.empty(len(subbands), dtype=np.float64)
        for b, sb in enumerate(subbands):
            sc = mefs.build_subband_scene(
                sb, rho_p, r_star, a1, a2, z1_m, z2_m, ez_nr=32, ez_na=48
            )
            rates = broadband_target_rates(tgt, sb["lam_gl"], r_spec=500.0)
            sol = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4)
            t_sbs[b] = float(sol["t_10"]) / 3600.0
            eta_sbs[b] = float(sol["eta_p"])

        ev = prop.evaluate_dh_and_planet(lams, rho_p, r_star, a1, a2, z1_m, z2_m, n_dh=44)
        max_wrap = max(max_wrap, ev["max_wrap_frac"])
        mean_c_all += ev["mean_contrast"] / n_t
        mean_eta_all += ev["mean_eta_p_ap"] / n_t
        t_avg = float(np.mean(t_sbs))
        t_avgs.append(t_avg)
        star_recs.append(
            {
                "hostname": tgt["hostname"],
                "rho_p_ld": rho_p,
                "t_bandavg_hr": t_avg,
                "med_eta_p": float(np.median(eta_sbs)),
                "mean_c_dh": ev["mean_contrast"],
                "dm1_rms_nm": float(np.std(a1) * 1.0e3),
                "dm2_rms_nm": float(np.std(a2) * 1.0e3),
            }
        )

    gmean_t = float(np.exp(np.mean(np.log(np.asarray(t_avgs, dtype=np.float64)))))
    return {
        "z1_m": float(z1_m),
        "z2_m": float(z2_m),
        "dz_m": float(z2_m - z1_m),
        "gmean_t_bandavg_hr": gmean_t,
        "max_wrap_frac": float(max_wrap),
        "mean_contrast_3star": float(mean_c_all),
        "mean_eta_p_ap_3star": float(mean_eta_all),
        "stars": star_recs,
    }


def main() -> None:
    """Execute coarse, fine, and real 3-star Stage-2 4QPM conjugation scan."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]
    by_tic = {int(t["tic_id_num"]): t for t in cat_targets}
    test_stars = [by_tic[tic] for tic in STAR_TICS_STAGE2]

    r_lyot = float(s1["selected_design"]["r_lyot"])

    # Flat-DM baseline on 256x256 and real MEFS
    prop_256 = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    mefs_256 = BroadbandMefs4qpmEngine(prop_256)
    subbands = build_subbands()
    lams_20 = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
    flat_ev = prop_256.evaluate_dh_and_planet(
        lams_20, RHO_SCAN_REF, RSTAR_SCAN_REF, a_zero, a_zero, 0.0, 0.0, n_dh=44
    )
    flat_t_avgs: list[float] = []
    for tgt in test_stars:
        ts: list[float] = []
        for sb in subbands:
            sc = mefs_256.build_subband_scene(
                sb, float(tgt["rho_p_ld"]), float(tgt["r_star_ld"]),
                a_zero, a_zero, 0.0, 0.0, ez_nr=32, ez_na=48,
            )
            rates = broadband_target_rates(tgt, sb["lam_gl"], r_spec=500.0)
            ts.append(float(solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4)["t_10"]) / 3600.0)
        flat_t_avgs.append(float(np.mean(ts)))

    coarse_tasks = [
        (z1, dz)
        for z1 in Z1_COARSE
        for dz in DZ_COARSE
        if max(abs(z1), abs(z1 + dz)) <= MAX_ABS_Z_M + 1.0e-9
    ] + [(0.0, 0.0)]
    print(f"1. Running {len(coarse_tasks)} coarse (z1, dz) optimizations (224x224)...")
    with ProcessPoolExecutor(
        max_workers=len(coarse_tasks),
        initializer=_init_coarse_worker,
        initargs=(r_lyot,),
    ) as ex:
        coarse_res = list(ex.map(_run_coarse_pair, coarse_tasks))

    coarse_sorted = sorted(coarse_res[:-1], key=lambda r: r["proxy_bandavg"])
    best_c = coarse_sorted[0]
    z1_c, dz_c = best_c["z1_m"], best_c["dz_m"]
    z1_off = [round(z1_c + o, 3) for o in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    dz_vals = sorted(
        set(max(0.5, round(dz_c * f, 3)) for f in (0.6, 0.8, 1.0, 1.2, 1.4))
        | {6.0, 10.0, 12.0}
    )
    pair_set: set[tuple[float, float]] = {
        (-6.0, 12.0), (-5.0, 10.0), (-4.0, 8.0), (-3.0, 6.0), (0.0, 6.0), (0.0, 4.0)
    }
    for dz_v in dz_vals:
        for z1_v in z1_off + [round(-0.5 * dz_v, 3), 0.0]:
            if max(abs(z1_v), abs(z1_v + dz_v)) <= MAX_ABS_Z_M + 1.0e-9:
                pair_set.add((z1_v, dz_v))
    fine_tasks = [(z1, dz, 180) for (z1, dz) in sorted(pair_set)] + [(0.0, 0.0, 180)]

    print(f"2. Running {len(fine_tasks)} fine (z1, dz) optimizations (256x256, 20-band)...")
    with ProcessPoolExecutor(
        max_workers=min(40, len(fine_tasks)),
        initializer=_init_fine_worker,
        initargs=(r_lyot,),
    ) as ex:
        fine_res = list(ex.map(_run_fine_pair, fine_tasks))

    fine_single = fine_res[-1]
    fine_grid = fine_res[:-1]
    fine_valid = [r for r in fine_grid if r["max_wrap_frac"] < 1.0e-5] or fine_grid
    top8 = sorted(fine_valid, key=lambda r: r["proxy_bandavg"])[:8]

    real_pairs: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    extra_pairs = [(-6.0, 6.0), (-5.0, 5.0), (-4.0, 4.0), (-3.0, 3.0), (0.0, 6.0), (0.0, 0.0)]
    for p in [(r["z1_m"], r["z2_m"]) for r in top8] + extra_pairs:
        key = (round(p[0], 3), round(p[1], 3))
        if key not in seen:
            seen.add(key)
            real_pairs.append((float(p[0]), float(p[1])))

    print(
        f"3. Scoring {len(real_pairs)} conjugation pairs with real 20-band MEFS "
        f"({len(test_stars)} stars)..."
    )
    with ProcessPoolExecutor(
        max_workers=len(real_pairs),
        initializer=_init_fine_worker,
        initargs=(r_lyot,),
    ) as ex:
        real_scores = list(
            ex.map(_score_real_mefs_worker, [(z1, z2, test_stars) for z1, z2 in real_pairs])
        )

    real_valid = [r for r in real_scores if r["max_wrap_frac"] < 1.0e-5] or real_scores
    real_sorted = sorted(real_valid, key=lambda r: r["gmean_t_bandavg_hr"])
    winner = real_sorted[0]
    rec_single = next(r for r in real_scores if abs(r["z1_m"]) < 1e-6 and abs(r["z2_m"]) < 1e-6)
    rec_one_side = min(
        [r for r in real_scores if abs(r["z1_m"]) < 1e-6 and r["z2_m"] > 0.5],
        key=lambda r: r["gmean_t_bandavg_hr"],
    )

    z1_star, z2_star = winner["z1_m"], winner["z2_m"]
    dz_star = winner["dz_m"]
    best_fine = min(
        fine_res,
        key=lambda r: abs(r["z1_m"] - z1_star) + abs(r["z2_m"] - z2_star),
    )
    flat_gmean = float(np.exp(np.mean(np.log(np.asarray(flat_t_avgs, dtype=np.float64)))))

    print(
        f"\n4. Optimal Dual-DM Conjugation: z1*={z1_star:+.2f} m, z2*={z2_star:+.2f} m "
        f"(dz*={dz_star:.2f} m, F1.65={_fresnel_number(LAM_REF_UM, dz_star):.1f})"
    )
    print(
        f"   Real {len(test_stars)}-star gmean bandavg t_10: "
        f"{winner['gmean_t_bandavg_hr']:.2f}h (flat={flat_gmean:.2f}h, "
        f"single={rec_single['gmean_t_bandavg_hr']:.2f}h, "
        f"one-sided={rec_one_side['gmean_t_bandavg_hr']:.2f}h)"
    )

    payload = {
        "r_lyot": r_lyot,
        "d_beam_mm": D_BEAM_MM,
        "pitch_mm": D_BEAM_MM / N_DM_ACT,
        "mems_9p6mm_scale_factor": (9.6 / D_BEAM_MM) ** 2,
        "n_act": N_DM_ACT,
        "rho_scan_ref_ld": RHO_SCAN_REF,
        "rstar_scan_ref_ld": RSTAR_SCAN_REF,
        "flat_dm_baseline": {
            "mean_contrast": flat_ev["mean_contrast"],
            "mean_eta_p_ap": flat_ev["mean_eta_p_ap"],
            "mean_eta_p_core": flat_ev["mean_eta_p_core"],
            "mean_c_per_lam": flat_ev["mean_c_per_lam"].tolist(),
            "eta_p_ap_per_lam": flat_ev["eta_p_ap_per_lam"].tolist(),
            "star_t_bandavg_hr": flat_t_avgs,
            "gmean_t_bandavg_hr": flat_gmean,
        },
        "coarse_scan_224": coarse_res[:-1],
        "fine_scan_256": fine_grid,
        "single_dm_256": fine_single,
        "real_3star_scores": real_sorted,
        "real_single_dm": rec_single,
        "real_one_sided": rec_one_side,
        "optimal_conjugation": {
            "z1_m": float(z1_star),
            "z2_m": float(z2_star),
            "dz_m": float(dz_star),
            "fresnel_1p65_dz": _fresnel_number(LAM_REF_UM, dz_star),
            "z1_mems_9p6mm_m": float(z1_star * ((9.6 / D_BEAM_MM) ** 2)),
            "z2_mems_9p6mm_m": float(z2_star * ((9.6 / D_BEAM_MM) ** 2)),
            "gmean_t_bandavg_hr": winner["gmean_t_bandavg_hr"],
            "stars": winner["stars"],
            "fine_metrics": best_fine,
            "rel_planet_throughput_vs_flat": (
                best_fine["mean_eta_p_ap"] / flat_ev["mean_eta_p_ap"]
            ),
            "rel_core_vs_flat": (
                best_fine["mean_eta_p_core"] / flat_ev["mean_eta_p_core"]
            ),
        },
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
