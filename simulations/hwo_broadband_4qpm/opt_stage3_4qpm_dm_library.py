#!/usr/bin/env python3
"""Stage-3 16-separation Dual-DM library for Ideal 4QPM + 20-sub-band MEFS.

Across rho_k in {1.0, 1.2, ..., 4.0} l_1.65/D (16 separations), sweeps 7
DM actuation regimes (nano_stroke -> aggressive) plus flat_dm (128 parallel
candidates), evaluates EVERY candidate through the exact 20-sub-band 5-pt-GL
`BroadbandMefs4qpmEngine` (R=500, d=1e-4) on a canonical HWO star at rho_k,
and selects the DM pair strictly minimizing true band-average t_SNR=10.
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

from optics_4qpm_core import (
    DEFAULT_CATALOG_PATH,
    N_DM_ACT,
    BroadbandMefs4qpmEngine,
    DualDm4qpmPropagator,
    broadband_target_rates,
    build_subbands,
    solve_polychromatic_mefs_max_snr,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE2_JSON = OUT_DIR / "stage2_4qpm_conjugation.json"
OUT_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"
OUT_JSON = OUT_DIR / "stage3_4qpm_dm_summary.json"

RHOS_REF = np.round(np.arange(1.0, 4.01, 0.2), 4)
MAXITER = 180

# 7 actuation regimes tailored to 4QPM micro-stroke planet & finite-star control
REGIMES: tuple[tuple[str, float, float, float], ...] = (
    ("nano_stroke", 5000.0, 3.0e-5, 0.90),
    ("micro_stroke", 1800.0, 2.0e-5, 0.85),
    ("ultra_gentle", 700.0, 1.0e-5, 0.80),
    ("gentle", 300.0, 6.0e-6, 0.75),
    ("moderate", 100.0, 3.0e-6, 0.70),
    ("balanced", 30.0, 1.5e-6, 0.60),
    ("deep_dh", 8.0, 5.0e-7, 0.50),
)

_S3: dict[str, Any] = {}


def _build_canonical_star_for_rho(
    cat_targets: list[dict[str, Any]], rho_k: float
) -> dict[str, Any]:
    """Build representative HWO catalog star at separation rho_k via k=5 median."""
    inner = [t for t in cat_targets if float(t["rho_p_ld"]) <= 4.2]
    nearest = sorted(inner, key=lambda t: abs(float(t["rho_p_ld"]) - rho_k))[:5]
    keys = (
        "sy_dist",
        "hmag",
        "st_teff",
        "r_star_ld",
        "f_star_eps",
        "f_planet_eps",
        "i_zodi_ld2_eps",
        "i_ez3z_ld2_eps",
    )
    star: dict[str, Any] = {
        "hostname": f"Canon_{rho_k:.1f}lD",
        "rho_p_ld": float(rho_k),
    }
    for k in keys:
        star[k] = float(np.median([float(t[k]) for t in nearest]))
    return star


def _init_worker(r_lyot: float, z1_m: float, z2_m: float) -> None:
    """Initialize 256x256 4QPM propagator and 20-sub-band MEFS engine per worker."""
    subbands = build_subbands()
    prop = DualDm4qpmPropagator(r_lyot=r_lyot, n_grid=256, n_pup=96)
    _S3["prop"] = prop
    _S3["mefs"] = BroadbandMefs4qpmEngine(prop)
    _S3["subbands"] = subbands
    _S3["lams_c"] = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)
    _S3["lams_100"] = np.concatenate([sb["lam_gl"] for sb in subbands])
    _S3["z1_m"] = float(z1_m)
    _S3["z2_m"] = float(z2_m)


def _run_candidate_task(
    task: tuple[int, str, float, float, float, dict[str, Any]],
) -> dict[str, Any]:
    """Optimize one (sep, regime) candidate and evaluate exact 20-band MEFS t_10."""
    irho, r_name, reg_stroke, c_bg, w_core, canon_star = task
    rho_ref = float(RHOS_REF[irho])
    prop: DualDm4qpmPropagator = _S3["prop"]
    mefs: BroadbandMefs4qpmEngine = _S3["mefs"]
    subbands = _S3["subbands"]
    lams_c: np.ndarray = _S3["lams_c"]
    z1_m: float = _S3["z1_m"]
    z2_m: float = _S3["z2_m"]
    r_star = float(canon_star["r_star_ld"])

    t0 = time.perf_counter()
    if r_name == "flat_dm":
        a1 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
        a2 = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)
        z1_eff, z2_eff = 0.0, 0.0
        nit = 0
    else:
        loss_fn = prop.make_dm_bandavg_loss_fn(
            lams_c,
            rho_ref=rho_ref,
            r_star_ref=r_star,
            z1_m=z1_m,
            z2_m=z2_m,
            c_bg_ref=c_bg,
            gamma_star=1.0,
            w_core=w_core,
            reg_stroke=reg_stroke,
            n_dh=40,
        )
        n2 = N_DM_ACT * N_DM_ACT
        seed = np.random.default_rng(100 + irho).normal(0.0, 1.0e-4, 2 * n2)
        res = minimize(
            loss_fn,
            seed,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": MAXITER, "ftol": 1.0e-13, "gtol": 1.0e-9},
        )
        a1 = res.x[:n2].reshape(N_DM_ACT, N_DM_ACT)
        a2 = res.x[n2:].reshape(N_DM_ACT, N_DM_ACT)
        z1_eff, z2_eff = z1_m, z2_m
        nit = int(res.nit)

    t_sbs = np.empty(len(subbands), dtype=np.float64)
    eta_sbs = np.empty(len(subbands), dtype=np.float64)
    for b, sb in enumerate(subbands):
        sc = mefs.build_subband_scene(
            sb, rho_ref, r_star, a1, a2, z1_eff, z2_eff, ez_nr=32, ez_na=48
        )
        rates = broadband_target_rates(canon_star, sb["lam_gl"], r_spec=500.0)
        sol = solve_polychromatic_mefs_max_snr(sc, rates, 1.0e-4)
        t_sbs[b] = float(sol["t_10"]) / 3600.0
        eta_sbs[b] = float(sol["eta_p"])

    ev_20 = prop.evaluate_dh_and_planet(
        lams_c, rho_ref, r_star, a1, a2, z1_eff, z2_eff, n_dh=44
    )
    return {
        "irho": int(irho),
        "rho_ref_ld": rho_ref,
        "r_star_canon_ld": r_star,
        "regime": r_name,
        "reg_stroke": float(reg_stroke),
        "c_bg_ref": float(c_bg),
        "w_core": float(w_core),
        "nit": nit,
        "runtime_s": time.perf_counter() - t0,
        "a1_um": a1,
        "a2_um": a2,
        "t_bandavg_hr": float(np.mean(t_sbs)),
        "t_bandmed_hr": float(np.median(t_sbs)),
        "med_eta_p_mefs": float(np.median(eta_sbs)),
        "mean_c_20": ev_20["mean_contrast"],
        "mean_eta_p_ap_20": ev_20["mean_eta_p_ap"],
        "mean_eta_p_core_20": ev_20["mean_eta_p_core"],
        "max_wrap_20": ev_20["max_wrap_frac"],
        "dm1_rms_nm": float(np.std(a1) * 1.0e3),
        "dm2_rms_nm": float(np.std(a2) * 1.0e3),
        "dm1_pv_nm": float((np.max(a1) - np.min(a1)) * 1.0e3),
        "dm2_pv_nm": float((np.max(a2) - np.min(a2)) * 1.0e3),
    }


def _eval_100gl_worker(
    task: tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str],
) -> dict[str, Any]:
    """Evaluate winner Dual-DM and Flat-DM across all 100 intra-sub-band GL nodes."""
    irho, r_star, a1, a2, a1_f, a2_f, reg_name = task
    rho_ref = float(RHOS_REF[irho])
    prop: DualDm4qpmPropagator = _S3["prop"]
    lams_100: np.ndarray = _S3["lams_100"]
    z1_eff = 0.0 if reg_name == "flat_dm" else _S3["z1_m"]
    z2_eff = 0.0 if reg_name == "flat_dm" else _S3["z2_m"]
    ev_dm = prop.evaluate_dh_and_planet(
        lams_100, rho_ref, r_star, a1, a2, z1_eff, z2_eff, n_dh=44
    )
    ev_fl = prop.evaluate_dh_and_planet(
        lams_100, rho_ref, r_star, a1_f, a2_f, 0.0, 0.0, n_dh=44
    )
    return {
        "irho": int(irho),
        "dm_mean_contrast_100": ev_dm["mean_contrast"],
        "dm_worst_peak_100": ev_dm["worst_peak_contrast"],
        "dm_mean_eta_p_ap_100": ev_dm["mean_eta_p_ap"],
        "dm_mean_eta_p_core_100": ev_dm["mean_eta_p_core"],
        "dm_max_wrap_100": ev_dm["max_wrap_frac"],
        "dm_mean_c_per_lam_100": ev_dm["mean_c_per_lam"].tolist(),
        "dm_eta_p_ap_per_lam_100": ev_dm["eta_p_ap_per_lam"].tolist(),
        "flat_mean_contrast_100": ev_fl["mean_contrast"],
        "flat_worst_peak_100": ev_fl["worst_peak_contrast"],
        "flat_mean_eta_p_ap_100": ev_fl["mean_eta_p_ap"],
        "flat_mean_eta_p_core_100": ev_fl["mean_eta_p_core"],
        "flat_mean_c_per_lam_100": ev_fl["mean_c_per_lam"].tolist(),
        "flat_eta_p_ap_per_lam_100": ev_fl["eta_p_ap_per_lam"].tolist(),
        "contrast_gain": ev_fl["mean_contrast"] / max(ev_dm["mean_contrast"], 1.0e-30),
        "rel_thru_vs_flat": ev_dm["mean_eta_p_ap"] / max(ev_fl["mean_eta_p_ap"], 1.0e-30),
        "rel_core_vs_flat": ev_dm["mean_eta_p_core"] / max(ev_fl["mean_eta_p_core"], 1.0e-30),
    }


def main() -> None:
    """Run 16x8 Stage-3 4QPM DM library optimization anchored to band-average t_10."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE2_JSON.open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)
    with DEFAULT_CATALOG_PATH.open("r", encoding="utf-8") as fp:
        cat_targets = json.load(fp)["targets"]

    r_lyot = float(s1["selected_design"]["r_lyot"])
    z1_m = float(s2["optimal_conjugation"]["z1_m"])
    z2_m = float(s2["optimal_conjugation"]["z2_m"])

    canon_stars = [_build_canonical_star_for_rho(cat_targets, float(r)) for r in RHOS_REF]
    tasks: list[tuple[int, str, float, float, float, dict[str, Any]]] = []
    for ir in range(len(RHOS_REF)):
        tasks.append((ir, "flat_dm", 0.0, 0.0, 0.0, canon_stars[ir]))
        for r_nm, reg_s, cbg, wc in REGIMES:
            tasks.append((ir, r_nm, reg_s, cbg, wc, canon_stars[ir]))

    print(
        f"1. Running {len(tasks)} parallel 4QPM DM-actuation sweep optimizations & "
        f"real 20-band MEFS checks ({len(tasks)} workers)..."
    )
    with ProcessPoolExecutor(
        max_workers=len(tasks),
        initializer=_init_worker,
        initargs=(r_lyot, z1_m, z2_m),
    ) as ex:
        cand_res = list(ex.map(_run_candidate_task, tasks))

    by_rho: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(RHOS_REF))}
    for rec in cand_res:
        by_rho[rec["irho"]].append(rec)

    winners: list[dict[str, Any]] = []
    tradeoff_table: list[dict[str, Any]] = []
    a_zero = np.zeros((N_DM_ACT, N_DM_ACT), dtype=np.float64)

    for ir in range(len(RHOS_REF)):
        cands = by_rho[ir]
        flat_c = next(c for c in cands if c["regime"] == "flat_dm")
        feas = [c for c in cands if c["max_wrap_20"] < 5.0e-5] or [flat_c]
        win = min(feas, key=lambda c: c["t_bandavg_hr"])
        winners.append(win)
        for c in cands:
            row = {k: v for k, v in c.items() if k not in ("a1_um", "a2_um")}
            row["t_avg_speedup_vs_flat"] = flat_c["t_bandavg_hr"] / c["t_bandavg_hr"]
            tradeoff_table.append(row)

    print("2. Evaluating winning DM shapes vs Flat across all 100 GL wavelengths...")
    gl_tasks = [
        (
            ir,
            float(canon_stars[ir]["r_star_ld"]),
            winners[ir]["a1_um"],
            winners[ir]["a2_um"],
            a_zero,
            a_zero,
            winners[ir]["regime"],
        )
        for ir in range(len(RHOS_REF))
    ]
    with ProcessPoolExecutor(
        max_workers=len(RHOS_REF),
        initializer=_init_worker,
        initargs=(r_lyot, z1_m, z2_m),
    ) as ex:
        gl_res = list(ex.map(_eval_100gl_worker, gl_tasks))

    a1_all = np.stack([w["a1_um"] for w in winners], axis=0)
    a2_all = np.stack([w["a2_um"] for w in winners], axis=0)
    np.savez_compressed(
        OUT_NPZ,
        r_lyot=np.float64(r_lyot),
        rhos_ref_ld=RHOS_REF,
        z1_m=np.float64(z1_m),
        z2_m=np.float64(z2_m),
        a1_all_um=a1_all,
        a2_all_um=a2_all,
    )

    print(
        "\nrho [l/D] | Winner Regime | Flat_t  | DM_t    | Spd    | "
        "Gain  | Rel Core | DM1/DM2 RMS [nm]"
    )
    summary_rows: list[dict[str, Any]] = []
    for ir, w in enumerate(winners):
        flat_c = next(c for c in by_rho[ir] if c["regime"] == "flat_dm")
        gl = gl_res[ir]
        spd = flat_c["t_bandavg_hr"] / w["t_bandavg_hr"]
        print(
            f"  {w['rho_ref_ld']:5.2f}   | {w['regime']:<13s} | {flat_c['t_bandavg_hr']:7.2f} | "
            f"{w['t_bandavg_hr']:7.2f} | {spd:5.3f}x | {gl['contrast_gain']:4.2f}x | "
            f"{100.0*gl['rel_core_vs_flat']:6.2f}%  | "
            f"{w['dm1_rms_nm']:5.2f} / {w['dm2_rms_nm']:5.2f}"
        )
        merged = {k: v for k, v in w.items() if k not in ("a1_um", "a2_um")}
        merged.update(gl)
        merged["flat_t_bandavg_hr"] = flat_c["t_bandavg_hr"]
        merged["t_avg_speedup_vs_flat"] = spd
        summary_rows.append(merged)

    payload = {
        "r_lyot": r_lyot,
        "rhos_ref_ld": RHOS_REF.tolist(),
        "z1_m": z1_m,
        "z2_m": z2_m,
        "regimes": [
            {"name": n, "reg_stroke": rs, "c_bg_ref": cb, "w_core": wc}
            for n, rs, cb, wc in REGIMES
        ],
        "separations": summary_rows,
        "tradeoff_all": tradeoff_table,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"\nSaved {OUT_NPZ} & {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
