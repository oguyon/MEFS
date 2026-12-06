#!/usr/bin/env python3
"""Run the HWO VVC4 and VVC6 IFS coronagraph survey.

Evaluates all 47 Tier A or 98 Tiers A+B targets from a catalog JSON using exact
Zernike-Vortex coronagraph + 45 x 45 square-lenslet IFS models (`VvcIfsEngine`)
across:
- Topological charges: VVC4 (charge=4) and VVC6 (charge=6)
- Lyot stop radii: R_L = 1.0 (baseline) and R_L = 0.96 (sensitivity sweep)
- Detector dark currents: 0, 1e-5, 1e-4, and 1e-3 e-/s/pix

Targets with `rho_p_ld <= wide_sep_threshold` use the unshifted `VvcIfsEngine`
(`Nmax=76`), while wide-separation targets (`rho_p_ld > wide_sep_threshold`) use a
shifted-ROI `VvcIfsEngine` (`Nmax=124, nr_lyot=96`) centered near `rho_p_ld`.

Defaults preserve exact backwards compatibility with the R=100 Tier A survey:
- `output/results_vvc_ifs.json`
- `output/showcase_vvc_maps.npz`
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP before importing NumPy/SciPy so forked
# worker processes neither deadlock nor oversubscribe CPU cores.
for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import argparse
from collections.abc import Sequence
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np

from coronagraph_models import (
    DARK_CURRENT_GRID,
    EXOZODI_ALPHA,
    EXOZODI_INCL_DEG,
    EXOZODI_R_IN_HZ,
    EXOZODI_R_OUT_HZ,
    IFS_FOV_HALF_LD,
    IFS_N_LENSLETS,
    IFS_PITCH_LD,
    IFS_SUB_GL,
    VvcIfsEngine,
    solve_ifs_snr,
    vvc_throughput,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
CATALOG_PATH = OUTPUT_DIR / "hwo_tier_a_catalog.json"
RESULTS_PATH = OUTPUT_DIR / "results_vvc_ifs.json"
SHOWCASE_MAPS_PATH = OUTPUT_DIR / "showcase_vvc_maps.npz"

CHARGES: tuple[int, ...] = (4, 6)
BASELINE_RL = 1.0
SENSITIVITY_RL = 0.96
DARK_KEY_GRID: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-5", 1.0e-5),
    ("1e-4", 1.0e-4),
    ("1e-3", 1.0e-3),
)
SHOWCASE_TICS: tuple[int, ...] = (57611256, 101641846, 38511251, 445258206)
WIDE_SEP_THRESHOLD_LD = 4.2
WIDE_NMAX = 124
WIDE_NR_LYOT = 96
STAR_LEAK_NMAX = 40

# Populated in parent before fork() so worker processes share read-only spline banks.
_WORKER_ENGINES: dict[tuple[int, float], VvcIfsEngine] = {}


def load_catalog(
    catalog_path: Path = CATALOG_PATH,
    showcase_tics: Sequence[int] | None = SHOWCASE_TICS,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and validate 47 or 98 unique targets keyed by tic_id_num and hd_name."""
    with catalog_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)

    targets: list[dict[str, Any]] = payload["targets"]
    if len(targets) not in (47, 98):
        raise ValueError(f"Expected 47 or 98 targets, got {len(targets)}")

    by_tic: dict[int, dict[str, Any]] = {}
    by_hd: dict[str, dict[str, Any]] = {}
    for target in targets:
        tic_num = int(target["tic_id_num"])
        hd_name = str(target["hd_name"]).strip()
        target_group = str(target.get("target_group", "")).strip()
        if tic_num in by_tic:
            raise ValueError(f"Duplicate tic_id_num in catalog: {tic_num}")
        if not hd_name or hd_name in by_hd:
            raise ValueError(f"Missing or duplicate hd_name in catalog: {hd_name!r}")
        if target_group not in ("A", "B"):
            raise ValueError(
                f"Invalid target_group {target_group!r} for TIC {tic_num}"
            )
        by_tic[tic_num] = target
        by_hd[hd_name] = target

    if showcase_tics is not None:
        missing_showcase = [tic for tic in showcase_tics if tic not in by_tic]
        if missing_showcase:
            raise ValueError(f"Missing showcase TIC IDs in catalog: {missing_showcase}")

    return targets, by_tic, by_hd


def load_tier_a_catalog(
    catalog_path: Path = CATALOG_PATH,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Backwards-compatible wrapper loading and validating the 47-target Tier A catalog."""
    targets, by_tic, by_hd = load_catalog(
        catalog_path=catalog_path,
        showcase_tics=SHOWCASE_TICS,
    )
    if len(targets) != 47:
        raise ValueError(f"Expected 47 Tier A targets, got {len(targets)}")
    return targets, by_tic, by_hd


def compute_star_leak_total(
    charge: int,
    r_star: float,
    r_l: float,
    n_max: int = STAR_LEAK_NMAX,
) -> float:
    """Compute 8-pt radial Gauss-Legendre integral of vvc_throughput over [0, r_star]."""
    if r_star <= 0.0:
        return 0.0
    u_gl, w_gl = np.polynomial.legendre.leggauss(8)
    r_nodes = r_star * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = 0.5 * w_gl
    total = 0.0
    for r_s, wt in zip(r_nodes, r_wts):
        total += float(wt) * vvc_throughput(charge, float(r_s), R_L=r_l, Nmax=n_max)
    return float(total)


def _check_finite_dict(data: dict[str, Any], label: str) -> None:
    """Assert every numeric value in a flat result dictionary is finite."""
    for key, val in data.items():
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            raise ValueError(f"Non-finite value for {label}.{key}: {val!r}")


def _build_showcase_maps(
    scene: dict[str, np.ndarray],
    f_star: float,
    f_planet: float,
    i_zodi: float,
    i_ez3z: float,
) -> dict[str, np.ndarray]:
    """Build 45 x 45 unit, rate, and optimal-weight lenslet maps for showcase targets."""
    p_unit = scene["P_unit"]
    s_unit = scene["S_unit"]
    z_unit = scene["Z_unit"]
    ez_unit = scene["EZ_unit"]

    p_eps = f_planet * p_unit
    b_eps = f_star * s_unit + i_zodi * z_unit + i_ez3z * ez_unit

    denom_d0 = p_eps + b_eps
    w_d0 = np.where(denom_d0 > 0.0, p_eps / np.maximum(denom_d0, 1.0e-300), 0.0)

    denom_d1e3 = p_eps + b_eps + 4.0 * 1.0e-3
    w_d1e3 = np.where(denom_d1e3 > 0.0, p_eps / np.maximum(denom_d1e3, 1.0e-300), 0.0)

    return {
        "P_unit": p_unit.astype(np.float64),
        "S_unit": s_unit.astype(np.float64),
        "Z_unit": z_unit.astype(np.float64),
        "EZ_unit": ez_unit.astype(np.float64),
        "P_eps": p_eps.astype(np.float64),
        "B_eps": b_eps.astype(np.float64),
        "w_d0": w_d0.astype(np.float64),
        "w_d1e3": w_d1e3.astype(np.float64),
    }


def _evaluate_with_engine(
    idx: int,
    charge: int,
    r_l: float,
    target: dict[str, Any],
    engine: VvcIfsEngine,
    showcase_set: set[int],
) -> tuple[
    int,
    int,
    float,
    float,
    float,
    int,
    dict[str, dict[str, float]],
    dict[str, np.ndarray] | None,
]:
    """Evaluate one (target, charge, R_L) scene with an instantiated VvcIfsEngine."""
    rho_p = float(target["rho_p_ld"])
    r_star = float(target["r_star_ld"])
    f_star = float(target["f_star_eps"])
    f_planet = float(target["f_planet_eps"])
    i_zodi = float(target["i_zodi_ld2_eps"])
    i_ez3z = float(target["i_ez3z_ld2_eps"])

    scene = engine.build_scene_lenslets(rho_p=rho_p, r_star=r_star, use_bank=True)
    p_unit = scene["P_unit"]
    p_sum = float(np.sum(p_unit))
    if p_sum <= 0.0 or not math.isfinite(p_sum):
        raise ValueError(
            f"Invalid P_unit sum {p_sum} for {target['hd_name']} VVC{charge} R_L={r_l}"
        )

    eta_p_coro = float(vvc_throughput(charge, rho_p, R_L=r_l, Nmax=engine.Nmax))
    star_leak_total = compute_star_leak_total(
        charge, r_star, r_l=r_l, n_max=STAR_LEAK_NMAX
    )
    peak_lenslet_p_frac = float(np.max(p_unit) / p_sum)

    dark_results: dict[str, dict[str, float]] = {}
    prev_t10 = -math.inf
    for dark_key, dark in DARK_KEY_GRID:
        res = solve_ifs_snr(
            p_unit,
            scene["S_unit"],
            scene["Z_unit"],
            scene["EZ_unit"],
            f_star,
            f_planet,
            i_zodi,
            i_ez3z,
            dark,
        )
        eta_p_in_fov = float(res["eta_p_fov"])
        star_leak_in_fov = float(res["eta_star_fov"])
        snr_1s_sq = float(res["snr_1s_sq"])
        snr_1s = math.sqrt(snr_1s_sq)
        t_snr10_s = float(res["t_10"])
        t_snr10_hr = t_snr10_s / 3600.0

        frac_planet = float(res["frac_planet"])
        frac_star = float(res["frac_star"])
        frac_zodi = float(res["frac_zodi"])
        frac_ez3z = float(res["frac_ez"])
        frac_dark = float(res["frac_dark"])

        frac_sum = frac_planet + frac_star + frac_zodi + frac_ez3z + frac_dark
        if abs(frac_sum - 1.0) > 1.0e-9:
            raise AssertionError(
                f"Variance fraction sum {frac_sum:.12f} != 1.0 for "
                f"{target['hd_name']} VVC{charge} R_L={r_l} dark={dark_key}"
            )
        if t_snr10_s < prev_t10:
            raise AssertionError(
                f"t_snr10_s decreased with dark ({prev_t10} -> {t_snr10_s}) "
                f"for {target['hd_name']} VVC{charge} R_L={r_l}"
            )
        prev_t10 = t_snr10_s

        if eta_p_in_fov > eta_p_coro:
            raise AssertionError(
                f"eta_p_in_fov ({eta_p_in_fov}) > eta_p_coro ({eta_p_coro}) for "
                f"{target['hd_name']} VVC{charge} R_L={r_l}"
            )
        if star_leak_in_fov > star_leak_total * (1.0 + 1.0e-9):
            raise AssertionError(
                f"star_leak_in_fov ({star_leak_in_fov}) > star_leak_total "
                f"({star_leak_total}) for {target['hd_name']} VVC{charge} R_L={r_l}"
            )

        entry = {
            "eta_p_coro": eta_p_coro,
            "eta_p_in_fov": eta_p_in_fov,
            "star_leak_total": star_leak_total,
            "star_leak_in_fov": star_leak_in_fov,
            "omega_zodi_fov": float(res["omega_zodi_fov"]),
            "omega_ez1z_fov": float(res["omega_ez1z_fov"]),
            "P_tot_eps": f_planet * eta_p_in_fov,
            "snr_1s": snr_1s,
            "snr_1s_sq": snr_1s_sq,
            "t_snr10_s": t_snr10_s,
            "t_snr10_hr": t_snr10_hr,
            "n_eff_lenslets": float(res["n_eff_lenslets"]),
            "n_eff_pixels": float(res["n_eff_pixels"]),
            "frac_planet": frac_planet,
            "frac_star": frac_star,
            "frac_zodi": frac_zodi,
            "frac_ez3z": frac_ez3z,
            "frac_dark": frac_dark,
            "peak_lenslet_p_frac": peak_lenslet_p_frac,
        }
        _check_finite_dict(
            entry, f"{target['hd_name']}.VVC{charge}.RL{r_l}.{dark_key}"
        )
        dark_results[dark_key] = entry

    showcase_maps: dict[str, np.ndarray] | None = None
    if abs(r_l - BASELINE_RL) < 1.0e-12 and int(target["tic_id_num"]) in showcase_set:
        showcase_maps = _build_showcase_maps(scene, f_star, f_planet, i_zodi, i_ez3z)

    return (
        idx,
        charge,
        r_l,
        float(engine.shift_x),
        float(engine.shift_y),
        int(engine.Nmax),
        dark_results,
        showcase_maps,
    )


def _evaluate_worker_task(
    task: tuple[str, Any],
) -> list[
    tuple[
        int,
        int,
        float,
        float,
        float,
        int,
        dict[str, dict[str, float]],
        dict[str, np.ndarray] | None,
    ]
]:
    """Execute either one unshifted scene task or a wide-separation group task."""
    kind = task[0]
    if kind == "unshifted":
        _, idx, charge, r_l, target, showcase_set = task
        engine = _WORKER_ENGINES[(charge, r_l)]
        return [
            _evaluate_with_engine(idx, charge, r_l, target, engine, showcase_set)
        ]

    if kind != "wide":
        raise ValueError(f"Unknown worker task kind: {kind!r}")

    _, charge, r_l, wide_items, showcase_set = task
    source_engine: VvcIfsEngine | None = None
    shift_cache: dict[float, VvcIfsEngine] = {}
    results = []
    # wide_items is sorted descending by |shift_x| so the widest engine feeds source_engine.
    for idx, target in wide_items:
        rho_p = float(target["rho_p_ld"])
        shift_x = VvcIfsEngine.recommended_shift_x(rho_p)
        engine = shift_cache.get(shift_x)
        if engine is None:
            engine = VvcIfsEngine(
                charge=charge,
                R_L=r_l,
                Nmax=WIDE_NMAX,
                nr_lyot=WIDE_NR_LYOT,
                shift_x=shift_x,
                shift_y=0.0,
                build_exozodi_bank=False,
                source_engine=source_engine,
            )
            shift_cache[shift_x] = engine
            if source_engine is None or (
                float(engine._q_spl_grid[-1]) > float(source_engine._q_spl_grid[-1])
            ):
                source_engine = engine
        results.append(
            _evaluate_with_engine(idx, charge, r_l, target, engine, showcase_set)
        )
    return results


def _summarize_regime(
    target_records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute min, median, max, and total quantiles across target records."""
    metric_keys = (
        "t_snr10_s",
        "t_snr10_hr",
        "snr_1s",
        "eta_p_coro",
        "eta_p_in_fov",
        "star_leak_total",
        "star_leak_in_fov",
        "n_eff_lenslets",
        "n_eff_pixels",
        "frac_planet",
        "frac_star",
        "frac_zodi",
        "frac_ez3z",
        "frac_dark",
        "peak_lenslet_p_frac",
    )
    summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for charge in CHARGES:
        coro_key = f"VVC{charge}"
        summary[coro_key] = {}
        for dark_key, _ in DARK_KEY_GRID:
            summary[coro_key][dark_key] = {}
            for mkey in metric_keys:
                vals = np.array(
                    [rec[coro_key][dark_key][mkey] for rec in target_records],
                    dtype=np.float64,
                )
                summary[coro_key][dark_key][mkey] = {
                    "min": float(np.min(vals)),
                    "median": float(np.median(vals)),
                    "max": float(np.max(vals)),
                    "total": float(np.sum(vals)),
                }
    return summary


def _summarize_by_tier(
    target_records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute summary quantiles separately for Tier A, Tier B, and combined AB."""
    summary_by_tier: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for tier in ("A", "B"):
        tier_records = [rec for rec in target_records if rec.get("target_group") == tier]
        if tier_records:
            summary_by_tier[tier] = _summarize_regime(tier_records)
    summary_by_tier["AB"] = _summarize_regime(target_records)
    return summary_by_tier


def _build_target_stub(
    target: dict[str, Any],
    include_full_catalog_fields: bool,
) -> dict[str, Any]:
    """Create base per-target JSON record carrying unique TIC/HD identifiers."""
    stub: dict[str, Any] = {
        "tic_id": target["tic_id"],
        "tic_id_num": int(target["tic_id_num"]),
        "hd_name": target["hd_name"],
        "hostname": target["hostname"],
        "target_group": str(target["target_group"]).strip(),
        "rho_p_ld": float(target["rho_p_ld"]),
        "r_star_ld": float(target["r_star_ld"]),
    }
    if include_full_catalog_fields:
        stub.update(
            {
                "hip_name": target["hip_name"],
                "st_spectype": target["st_spectype"],
                "sy_dist": float(target["sy_dist"]),
                "hmag": float(target["hmag"]),
                "c_planet": float(target["c_planet"]),
                "f_star_eps": float(target["f_star_eps"]),
                "f_planet_eps": float(target["f_planet_eps"]),
                "i_zodi_ld2_eps": float(target["i_zodi_ld2_eps"]),
                "i_ez3z_ld2_eps": float(target["i_ez3z_ld2_eps"]),
            }
        )
    return stub


def validate_survey_results(
    baseline_records: list[dict[str, Any]],
    sens_records: list[dict[str, Any]],
    showcase_payload: dict[str, np.ndarray],
    n_expected: int,
    showcase_tics: Sequence[int],
) -> None:
    """Run final structural, completeness, monotonicity, and showcase map checks."""
    if len(baseline_records) != n_expected or len(sens_records) != n_expected:
        raise AssertionError(
            f"Survey must contain exactly {n_expected} targets for R_L=1.0 and R_L=0.96"
        )

    for label, records in (("R_L=1.0", baseline_records), ("R_L=0.96", sens_records)):
        tics = {rec["tic_id_num"] for rec in records}
        hds = {rec["hd_name"] for rec in records}
        if len(tics) != n_expected or len(hds) != n_expected:
            raise AssertionError(f"Target keys not unique in {label}")
        for rec in records:
            if rec.get("target_group") not in ("A", "B"):
                raise AssertionError(
                    f"Missing or invalid target_group in {label}: {rec['hd_name']}"
                )
            for charge in CHARGES:
                coro_key = f"VVC{charge}"
                if coro_key not in rec:
                    raise AssertionError(f"Missing {coro_key} for {rec['hd_name']} ({label})")
                prev_t10 = -math.inf
                for dark_key, _ in DARK_KEY_GRID:
                    entry = rec[coro_key][dark_key]
                    _check_finite_dict(entry, f"{label}.{rec['hd_name']}.{coro_key}.{dark_key}")
                    fsum = (
                        entry["frac_planet"]
                        + entry["frac_star"]
                        + entry["frac_zodi"]
                        + entry["frac_ez3z"]
                        + entry["frac_dark"]
                    )
                    if abs(fsum - 1.0) > 1.0e-9:
                        raise AssertionError(f"Variance sum {fsum} != 1.0 in {label}")
                    if entry["t_snr10_s"] < prev_t10:
                        raise AssertionError(f"Non-monotonic t_snr10_s in {label}")
                    if entry["eta_p_in_fov"] > entry["eta_p_coro"]:
                        raise AssertionError(
                            f"eta_p_in_fov > eta_p_coro in {label} ({rec['hd_name']})"
                        )
                    prev_t10 = entry["t_snr10_s"]

    # Cross-check showcase coordinates and optimal weights against JSON SNR^2
    lenslet_centers = showcase_payload["lenslet_centers_ld"]
    if lenslet_centers.shape != (IFS_N_LENSLETS,):
        raise AssertionError(f"Unexpected lenslet_centers_ld shape: {lenslet_centers.shape}")

    by_tic_base = {rec["tic_id_num"]: rec for rec in baseline_records}
    map_names = ("P_unit", "S_unit", "Z_unit", "EZ_unit", "P_eps", "B_eps", "w_d0", "w_d1e3")
    for tic in showcase_tics:
        rec = by_tic_base[tic]
        lx = showcase_payload[f"vvc_tic_{tic}_lenslet_x_ld"]
        ly = showcase_payload[f"vvc_tic_{tic}_lenslet_y_ld"]
        if lx.shape != (IFS_N_LENSLETS,) or ly.shape != (IFS_N_LENSLETS,):
            raise AssertionError(f"Invalid lenslet coord shape for TIC {tic}")
        if not np.allclose(lx, lenslet_centers + rec["shift_x_ld"], rtol=0.0, atol=1.0e-12):
            raise AssertionError(f"vvc_tic_{tic}_lenslet_x_ld shift mismatch")
        if not np.allclose(ly, lenslet_centers, rtol=0.0, atol=1.0e-12):
            raise AssertionError(f"vvc_tic_{tic}_lenslet_y_ld mismatch")

        for charge in CHARGES:
            prefix = f"vvc{charge}_tic_{tic}_"
            for mname in map_names:
                arr = showcase_payload[prefix + mname]
                if arr.shape != (IFS_N_LENSLETS, IFS_N_LENSLETS) or not np.all(np.isfinite(arr)):
                    raise AssertionError(f"Invalid showcase map {prefix}{mname}")
            p_eps = showcase_payload[prefix + "P_eps"]
            w_d0 = showcase_payload[prefix + "w_d0"]
            w_d1e3 = showcase_payload[prefix + "w_d1e3"]
            snr2_d0 = float(np.sum(w_d0 * p_eps))
            snr2_d1e3 = float(np.sum(w_d1e3 * p_eps))
            ref_d0 = rec[f"VVC{charge}"]["0"]["snr_1s_sq"]
            ref_d1e3 = rec[f"VVC{charge}"]["1e-3"]["snr_1s_sq"]
            if abs(snr2_d0 - ref_d0) / max(ref_d0, 1.0e-300) > 1.0e-12:
                raise AssertionError(f"Showcase w_d0 SNR mismatch for {prefix}")
            if abs(snr2_d1e3 - ref_d1e3) / max(ref_d1e3, 1.0e-300) > 1.0e-12:
                raise AssertionError(f"Showcase w_d1e3 SNR mismatch for {prefix}")


def print_summary_table(
    summary_base: dict[str, Any],
    summary_sens: dict[str, Any],
    summary_by_tier_base: dict[str, Any],
    n_targets: int,
    runtime_s: float,
) -> None:
    """Print runtime and t_snr10 quantiles across VVC4/VVC6, R_L, and dark current."""
    print(f"\nVVC4/VVC6 IFS Survey complete in {runtime_s:.2f} s ({n_targets} targets)")
    for r_label, summary in (("R_L=1.00", summary_base), ("R_L=0.96", summary_sens)):
        print(f"\n=== {r_label} Summary (t_snr10_hr: min / median / max / total [hr]) ===")
        for charge in CHARGES:
            coro_key = f"VVC{charge}"
            for dark_key, _ in DARK_KEY_GRID:
                qt_s = summary[coro_key][dark_key]["t_snr10_s"]
                qt_h = summary[coro_key][dark_key]["t_snr10_hr"]
                eta_med = summary[coro_key][dark_key]["eta_p_in_fov"]["median"]
                neff_med = summary[coro_key][dark_key]["n_eff_lenslets"]["median"]
                print(
                    f"  {coro_key} d={dark_key:4s}: "
                    f"{qt_h['min']:7.3f} / {qt_h['median']:8.3f} / "
                    f"{qt_h['max']:9.3f} / {qt_h['total']:10.2f} hr "
                    f"(s: {qt_s['min']:.2e}/{qt_s['median']:.2e}/{qt_s['max']:.2e}/"
                    f"{qt_s['total']:.2e}; med eta_fov={eta_med:.4f}, "
                    f"n_eff_lens={neff_med:.2f})"
                )

    if "A" in summary_by_tier_base and "B" in summary_by_tier_base:
        print("\n=== R_L=1.00 Tier Breakdown (t_snr10_hr: min / median / max / total [hr]) ===")
        for tier in ("A", "B", "AB"):
            tsum = summary_by_tier_base[tier]
            print(f"  Tier {tier}:")
            for charge in CHARGES:
                coro_key = f"VVC{charge}"
                for dark_key, _ in DARK_KEY_GRID:
                    qt_h = tsum[coro_key][dark_key]["t_snr10_hr"]
                    print(
                        f"    {coro_key} d={dark_key:4s}: "
                        f"{qt_h['min']:7.3f} / {qt_h['median']:8.3f} / "
                        f"{qt_h['max']:9.3f} / {qt_h['total']:10.2f} hr"
                    )


def run_vvc_ifs_survey(
    catalog_path: Path = CATALOG_PATH,
    out_json: Path = RESULTS_PATH,
    out_npz: Path = SHOWCASE_MAPS_PATH,
    showcase_tics: Sequence[int] = SHOWCASE_TICS,
    wide_sep_threshold: float = WIDE_SEP_THRESHOLD_LD,
    n_workers: int | None = None,
) -> dict[str, Any]:
    """Execute full VVC4/VVC6 R_L=1.0 and R_L=0.96 IFS survey and write outputs."""
    t_start = time.perf_counter()

    if [d for _, d in DARK_KEY_GRID] != list(DARK_CURRENT_GRID):
        raise AssertionError("DARK_KEY_GRID mismatch with coronagraph_models.DARK_CURRENT_GRID")

    showcase_tuple = tuple(int(t) for t in showcase_tics)
    showcase_set = set(showcase_tuple)
    targets, _, _ = load_catalog(catalog_path, showcase_tics=showcase_tuple)

    unshifted_targets: list[tuple[int, dict[str, Any]]] = []
    wide_targets: list[tuple[int, dict[str, Any]]] = []
    for idx, target in enumerate(targets):
        if float(target["rho_p_ld"]) > wide_sep_threshold:
            wide_targets.append((idx, target))
        else:
            unshifted_targets.append((idx, target))

    # Sort wide targets descending by |shift_x| so largest q_grid initializes source_engine.
    wide_targets.sort(
        key=lambda item: abs(VvcIfsEngine.recommended_shift_x(float(item[1]["rho_p_ld"]))),
        reverse=True,
    )

    print(
        f"Loaded {len(targets)} targets ({len(unshifted_targets)} unshifted <= "
        f"{wide_sep_threshold:.2f} l/D, {len(wide_targets)} wide) from {catalog_path}"
    )
    print("Instantiating unshifted VVC4 and VVC6 engines (R_L=1.0 and R_L=0.96)...")
    t_eng = time.perf_counter()
    _WORKER_ENGINES.clear()
    for r_l in (BASELINE_RL, SENSITIVITY_RL):
        for charge in CHARGES:
            _WORKER_ENGINES[(charge, r_l)] = VvcIfsEngine(charge=charge, R_L=r_l)
    engine_init_s = time.perf_counter() - t_eng
    print(f"  4 unshifted engines initialized in {engine_init_s:.2f} s")

    # Schedule wide groups and slower R_L=0.96 tasks first to saturate workers evenly.
    tasks: list[tuple[str, Any]] = []
    if wide_targets:
        for r_l in (SENSITIVITY_RL, BASELINE_RL):
            for charge in CHARGES:
                tasks.append(("wide", charge, r_l, wide_targets, showcase_set))
    for r_l in (SENSITIVITY_RL, BASELINE_RL):
        for charge in CHARGES:
            for idx, target in unshifted_targets:
                tasks.append(("unshifted", idx, charge, r_l, target, showcase_set))

    cpu_avail = os.cpu_count() or 1
    workers = min(len(tasks), cpu_avail, 128) if n_workers is None else int(n_workers)
    workers = max(1, workers)
    print(f"Running {len(tasks)} worker task(s) across {workers} forked worker(s)...")

    t_eval = time.perf_counter()
    if workers == 1:
        nested_outputs = [_evaluate_worker_task(task) for task in tasks]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            nested_outputs = pool.map(_evaluate_worker_task, tasks, chunksize=1)
    eval_s = time.perf_counter() - t_eval
    print(f"  Scene evaluations finished in {eval_s:.2f} s")

    baseline_records = [_build_target_stub(t, include_full_catalog_fields=True) for t in targets]
    sens_records = [_build_target_stub(t, include_full_catalog_fields=False) for t in targets]

    lenslet_centers = (
        -IFS_FOV_HALF_LD + (np.arange(IFS_N_LENSLETS) + 0.5) * IFS_PITCH_LD
    ).astype(np.float64)
    showcase_payload: dict[str, np.ndarray] = {
        "lenslet_centers_ld": lenslet_centers,
        "showcase_tics": np.array(showcase_tuple, dtype=np.int64),
    }

    for group_outputs in nested_outputs:
        for idx, charge, r_l, shift_x, shift_y, n_max, dark_results, showcase_maps in group_outputs:
            coro_key = f"VVC{charge}"
            if abs(r_l - BASELINE_RL) < 1.0e-12:
                rec = baseline_records[idx]
                rec["shift_x_ld"] = shift_x
                rec["Nmax"] = n_max
                rec[coro_key] = dark_results
                if showcase_maps is not None:
                    tic_num = int(targets[idx]["tic_id_num"])
                    x_key = f"vvc_tic_{tic_num}_lenslet_x_ld"
                    y_key = f"vvc_tic_{tic_num}_lenslet_y_ld"
                    if x_key not in showcase_payload:
                        showcase_payload[x_key] = (lenslet_centers + shift_x).astype(np.float64)
                        showcase_payload[y_key] = (lenslet_centers + shift_y).astype(np.float64)
                    prefix = f"vvc{charge}_tic_{tic_num}_"
                    for map_name, arr in showcase_maps.items():
                        showcase_payload[prefix + map_name] = arr
            else:
                rec = sens_records[idx]
                rec["shift_x_ld"] = shift_x
                rec["Nmax"] = n_max
                rec[coro_key] = dark_results

    validate_survey_results(
        baseline_records,
        sens_records,
        showcase_payload,
        n_expected=len(targets),
        showcase_tics=showcase_tuple,
    )

    summary_base = _summarize_regime(baseline_records)
    summary_sens = _summarize_regime(sens_records)
    summary_by_tier_base = _summarize_by_tier(baseline_records)
    summary_by_tier_sens = _summarize_by_tier(sens_records)
    total_runtime_s = time.perf_counter() - t_start

    n_tier_a = sum(1 for rec in baseline_records if rec["target_group"] == "A")
    n_tier_b = sum(1 for rec in baseline_records if rec["target_group"] == "B")
    wide_meta = [
        {
            "tic_id_num": int(t["tic_id_num"]),
            "hostname": t["hostname"],
            "rho_p_ld": float(t["rho_p_ld"]),
            "shift_x_ld": float(VvcIfsEngine.recommended_shift_x(float(t["rho_p_ld"]))),
            "Nmax": WIDE_NMAX,
            "nr_lyot": WIDE_NR_LYOT,
        }
        for _, t in wide_targets
    ]

    results_payload: dict[str, Any] = {
        "metadata": {
            "catalog_path": str(catalog_path),
            "n_targets": len(targets),
            "n_targets_by_tier": {"A": n_tier_a, "B": n_tier_b},
            "coronagraphs": [f"VVC{c}" for c in CHARGES],
            "baseline_R_L": BASELINE_RL,
            "sensitivity_R_L": SENSITIVITY_RL,
            "wide_sep_threshold_ld": float(wide_sep_threshold),
            "wide_targets": wide_meta,
            "dark_current_grid_eps_per_pix": {k: v for k, v in DARK_KEY_GRID},
            "ifs_n_lenslets": IFS_N_LENSLETS,
            "ifs_fov_half_ld": IFS_FOV_HALF_LD,
            "ifs_pitch_ld": IFS_PITCH_LD,
            "ifs_sub_gl": IFS_SUB_GL,
            "n_pix_per_lenslet": 4,
            "exozodi_incl_deg": EXOZODI_INCL_DEG,
            "exozodi_pa_deg": 0.0,
            "exozodi_alpha": EXOZODI_ALPHA,
            "exozodi_r_in_hz": EXOZODI_R_IN_HZ,
            "exozodi_r_out_hz": EXOZODI_R_OUT_HZ,
            "exozodi_zodi_level": 3.0,
            "showcase_tics": list(showcase_tuple),
            "engine_init_s": engine_init_s,
            "scene_eval_s": eval_s,
            "runtime_s": total_runtime_s,
            "n_workers": workers,
        },
        "summary": summary_base,
        "summary_by_tier": summary_by_tier_base,
        "targets": baseline_records,
        "lyot_0p96_sensitivity": {
            "R_L": SENSITIVITY_RL,
            "summary": summary_sens,
            "summary_by_tier": summary_by_tier_sens,
            "targets": sens_records,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(results_payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **showcase_payload)

    combined_summary = {
        "runtime_s": total_runtime_s,
        "engine_init_s": engine_init_s,
        "scene_eval_s": eval_s,
        "baseline_R_L_1p0": summary_base,
        "baseline_by_tier_R_L_1p0": summary_by_tier_base,
        "sensitivity_R_L_0p96": summary_sens,
        "sensitivity_by_tier_R_L_0p96": summary_by_tier_sens,
    }
    print_summary_table(
        summary_base,
        summary_sens,
        summary_by_tier_base,
        n_targets=len(targets),
        runtime_s=total_runtime_s,
    )
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_npz}")
    return combined_summary


def parse_showcase_tics(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integer TIC IDs into a unique tuple."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("At least one showcase TIC ID must be provided")
    tics = tuple(int(part) for part in parts)
    if len(set(tics)) != len(tics):
        raise ValueError(f"Duplicate showcase TIC IDs: {tics}")
    return tics


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser for the VVC4/VVC6 IFS survey."""
    default_tics = ",".join(str(tic) for tic in SHOWCASE_TICS)
    parser = argparse.ArgumentParser(
        description="Run HWO VVC4/VVC6 45x45 lenslet IFS coronagraph survey."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to input catalog JSON (default: Tier A R=100 catalog).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=RESULTS_PATH,
        help="Path to output JSON results.",
    )
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=SHOWCASE_MAPS_PATH,
        help="Path to output showcase 2D lenslet maps NPZ.",
    )
    parser.add_argument(
        "--showcase-tics",
        type=str,
        default=default_tics,
        help="Comma-separated TIC IDs for 2D showcase lenslet maps.",
    )
    parser.add_argument(
        "--wide-sep-threshold",
        type=float,
        default=WIDE_SEP_THRESHOLD_LD,
        help="Separation threshold [l/D] for shifted wide-ROI VVC engines.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="Optional override for number of forked worker processes.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entry point executing the VVC4/VVC6 IFS survey and returning the summary."""
    args = build_arg_parser().parse_args(argv)
    showcase_tics = parse_showcase_tics(args.showcase_tics)
    return run_vvc_ifs_survey(
        catalog_path=args.catalog,
        out_json=args.out_json,
        out_npz=args.out_npz,
        showcase_tics=showcase_tics,
        wide_sep_threshold=args.wide_sep_threshold,
        n_workers=args.n_workers,
    )


if __name__ == "__main__":
    main()
