#!/usr/bin/env python3
"""Run the HWO 4QPM + MEFS coronagraph survey and generate 2D showcase maps.

Reads targets from a catalog JSON (default ``output/hwo_tier_a_catalog.json``),
dispatches between ``FqpmSlepianEngine`` (rho_p <= wide_sep_threshold) and
``FqpmWideEngine`` (rho_p > wide_sep_threshold), evaluates exact 4QPM + MEFS
scenes across four detector dark current floors, runs three modal projection
solvers (``snr_optimal``, ``fixed_1e9``, ``naive``), verifies physical and
numerical invariants, writes the survey JSON, and saves high-resolution 2D
focal-plane, sky-coupling, and aperture-mode maps for showcase targets.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import time
from typing import Any

# Cap BLAS threads before importing NumPy to avoid contention with sibling jobs
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

from coronagraph_models import (
    DARK_CURRENT_GRID,
    EXOZODI_ALPHA,
    EXOZODI_INCL_DEG,
    EXOZODI_R_IN_HZ,
    EXOZODI_R_OUT_HZ,
    MEFS_APERTURE_RADIUS_LD,
    FqpmSlepianEngine,
    FqpmWideEngine,
    disk_quadrature,
    solve_mefs_fixed_contrast,
    solve_mefs_max_snr,
    solve_mefs_naive,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
CATALOG_PATH = OUTPUT_DIR / "hwo_tier_a_catalog.json"
OUT_RESULTS_JSON = OUTPUT_DIR / "results_4qpm_mefs.json"
OUT_SHOWCASE_NPZ = OUTPUT_DIR / "showcase_mefs_maps.npz"

DARK_CURRENT_SPECS: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-5", 1.0e-5),
    ("1e-4", 1.0e-4),
    ("1e-3", 1.0e-3),
)

SOLVER_NAMES: tuple[str, ...] = ("snr_optimal", "fixed_1e9", "naive")

# Default Tier A showcase targets ordered by ascending separation:
# 20 Crateris A (1.12 l/D), 61 UMa (1.44 l/D), Rana (3.33 l/D), Achird (3.94 l/D)
SHOWCASE_TICS: tuple[int, ...] = (57611256, 101641846, 38511251, 445258206)
DEFAULT_SHOWCASE_TICS_STR = ",".join(str(tic) for tic in SHOWCASE_TICS)

DEFAULT_WIDE_SEP_THRESHOLD = 4.2
WIDE_FP_HALF_WIDTH_LD = 3.75
FP_VIS_MIN_LD = -2.5
FP_VIS_MAX_LD = 5.0
FP_VIS_N = 225
AP_VIS_N = 161

FqpmEngine = FqpmSlepianEngine | FqpmWideEngine


def parse_showcase_tics(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integer TIC IDs."""
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return tuple(int(tok) for tok in tokens)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the 4QPM + MEFS survey runner."""
    parser = argparse.ArgumentParser(
        description="Run the HWO 4QPM + MEFS survey and generate 2D showcase maps.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Input HWO target catalog JSON path.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=OUT_RESULTS_JSON,
        help="Output survey results JSON path.",
    )
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=OUT_SHOWCASE_NPZ,
        help="Output 2D showcase maps NPZ path.",
    )
    parser.add_argument(
        "--showcase-tics",
        type=str,
        default=DEFAULT_SHOWCASE_TICS_STR,
        help="Comma-separated TIC IDs for 2D showcase map generation.",
    )
    parser.add_argument(
        "--wide-sep-threshold",
        type=float,
        default=DEFAULT_WIDE_SEP_THRESHOLD,
        help="Separation threshold [lambda/D] above which FqpmWideEngine is used.",
    )
    return parser.parse_args(argv)


def load_catalog(
    catalog_path: Path = CATALOG_PATH,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and validate catalog targets keyed uniquely by TIC ID and HD name."""
    with catalog_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    targets = payload["targets"]
    if not targets:
        raise AssertionError(f"Catalog {catalog_path} contains no targets")

    tics = [int(t["tic_id_num"]) for t in targets]
    hds = [str(t["hd_name"]).strip() for t in targets]
    if len(set(tics)) != len(targets):
        raise AssertionError("Duplicate tic_id_num entries in catalog")
    if any(not hd for hd in hds) or len(set(hds)) != len(targets):
        raise AssertionError("Missing or duplicate hd_name entries in catalog")
    for t in targets:
        grp = t.get("target_group")
        if grp not in ("A", "B"):
            raise AssertionError(
                f"Invalid target_group {grp!r} for TIC {t['tic_id_num']}"
            )
    return payload["constants"], targets


def _star_disk_lyot_fields(
    engine: FqpmEngine,
    r_star: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate post-4QPM Lyot fields and disk weights for a uniform stellar disk."""
    xs_s, ys_s, w_s = disk_quadrature(8, 24, radius=r_star)
    d_star = min(
        engine.max_deg,
        max(14, int(math.ceil(4.5 * math.pi * max(r_star, 0.01))) + 8),
    )
    f_star_lyot = engine.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=d_star)
    return f_star_lyot, w_s


def compute_stage1_metrics(
    engine: FqpmEngine,
    scene: dict[str, Any],
) -> dict[str, Any]:
    """Compute Stage-1 4QPM total and in-aperture throughput and stellar leakage."""
    if isinstance(engine, FqpmWideEngine):
        f_p_lyot = engine.fqpm_lyot_field_fft(scene["xp"], scene["yp"])
        eta_p_4qpm_total = float(np.sum(engine.w_pix * (np.abs(f_p_lyot) ** 2)))
    else:
        f_p_lyot = engine.fqpm_lyot_field_exact(scene["xp"], scene["yp"])
        eta_p_4qpm_total = float(np.sum(engine.w_p * (np.abs(f_p_lyot) ** 2)))
    eta_p_in_ap = float(np.sum(np.abs(scene["e_p"]) ** 2))

    f_star_lyot, w_s = _star_disk_lyot_fields(engine, scene["r_star"])
    star_leak_4qpm_total = float(
        np.sum((engine.w_p[:, None] * (np.abs(f_star_lyot) ** 2)) * w_s[None, :])
    )
    star_leak_in_ap = float(np.real(np.trace(scene["C_star"])))

    return {
        "engine": type(engine).__name__,
        "eta_p_4qpm_total": eta_p_4qpm_total,
        "eta_p_in_ap": eta_p_in_ap,
        "star_leak_4qpm_total": star_leak_4qpm_total,
        "star_leak_in_ap": star_leak_in_ap,
        "adjoint_max_fit_resid": float(scene["adjoint_max_fit_resid"]),
    }


def extract_solver_metrics(
    sol: dict[str, Any],
    include_lam: bool,
    include_kkt: bool,
) -> dict[str, float]:
    """Extract standardized JSON-serializable metrics from a MEFS solver output."""
    t_10 = float(sol["t_10"])
    snr_1s_sq = float(sol["snr_1s_sq"])
    record: dict[str, float] = {
        "eta_p": float(sol["eta_p"]),
        "eta_star": float(sol["eta_star"]),
        "raw_contrast": float(sol["raw_contrast"]),
        "omega_zodi": float(sol["omega_zodi"]),
        "omega_ez_1z": float(sol["omega_ez1z"]),
        "P_eps": float(sol["p_rate"]),
        "B_star_eps": float(sol["star_rate"]),
        "B_zodi_eps": float(sol["zodi_rate"]),
        "B_ez3z_eps": float(sol["ez_rate"]),
        "dark_eps": float(sol["dark_rate"]),
        "total_var_rate": float(sol["total_var_rate"]),
        "snr_1s": math.sqrt(snr_1s_sq),
        "snr_1s_sq": snr_1s_sq,
        "t_snr10_s": t_10,
        "t_snr10_hr": t_10 / 3600.0,
        "frac_planet": float(sol["frac_planet"]),
        "frac_star": float(sol["frac_star"]),
        "frac_zodi": float(sol["frac_zodi"]),
        "frac_ez3z": float(sol["frac_ez"]),
        "frac_dark": float(sol["frac_dark"]),
    }
    if include_lam:
        record["lam_opt"] = float(sol["lam_opt"])
    if include_kkt:
        record["kkt_rel_err"] = float(sol["kkt_rel_err"])

    for key, val in record.items():
        if not math.isfinite(val):
            raise AssertionError(f"Non-finite solver metric {key}: {val}")

    frac_sum = (
        record["frac_planet"]
        + record["frac_star"]
        + record["frac_zodi"]
        + record["frac_ez3z"]
        + record["frac_dark"]
    )
    if abs(frac_sum - 1.0) >= 1.0e-9:
        raise AssertionError(f"Variance fractions sum to {frac_sum:.12f}, expected 1.0")
    return record


def eval_fp_fields_batched(
    engine: FqpmEngine,
    f_lyot_cols: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    u_pup: np.ndarray | None = None,
    v_pup: np.ndarray | None = None,
    w_pup: np.ndarray | None = None,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Propagate batched Lyot-plane fields (N_pup, N_fields) to focal-plane (xs, ys)."""
    u_q = engine.u_p if u_pup is None else u_pup
    v_q = engine.v_p if v_pup is None else v_pup
    w_q = engine.w_p if w_pup is None else w_pup
    eff_chunk = min(chunk_size, 512) if len(u_q) > 20000 else chunk_size

    wf_mat = (math.sqrt(math.pi) / 2.0) * (w_q[:, None] * f_lyot_cols)
    out = np.empty((len(xs), f_lyot_cols.shape[1]), dtype=np.complex128)
    for i0 in range(0, len(xs), eff_chunk):
        xc = xs[i0 : i0 + eff_chunk]
        yc = ys[i0 : i0 + eff_chunk]
        phase = -1j * math.pi * (
            xc[:, None] * u_q[None, :] + yc[:, None] * v_q[None, :]
        )
        out[i0 : i0 + eff_chunk, :] = np.exp(phase) @ wf_mat
    return out


def _star_svd_lyot_modes(
    engine: FqpmEngine,
    r_star: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pupil-normalized star SVD Lyot modes (N_pup, M) and singular values."""
    f_star_lyot, w_s = _star_disk_lyot_fields(engine, r_star)
    s_lyot_mat = (engine.sqrt_wp[:, None] * f_star_lyot) * np.sqrt(w_s)[None, :]
    u_lyot, s_vals, _ = np.linalg.svd(s_lyot_mat, full_matrices=False)
    keep = s_vals > (1.0e-14 * s_vals[0])
    f_modes = u_lyot[:, keep] / engine.sqrt_wp[:, None]
    return f_modes, s_vals[keep]


def _slepian_lyot_preimage(
    engine: FqpmEngine,
    w_opt: np.ndarray,
    xp: float,
    yp: float,
) -> tuple[np.ndarray, float]:
    """Compute Lyot field g_lyot_w reproducing w_opt via Slepian pseudoinverse."""
    f_ap_k = engine.shifted_slepian_fourier_op(xp, yp)
    s_k = engine.S_sl[: engine.K]
    g_lyot_w = (f_ap_k.conj().T @ (w_opt / (s_k ** 2))) / engine.sqrt_wp

    w_check = f_ap_k @ (engine.sqrt_wp * g_lyot_w)
    recon_err = float(np.linalg.norm(w_check - w_opt))
    if recon_err >= 1.0e-12:
        raise AssertionError(f"Slepian mode reconstruction error too large: {recon_err}")
    return g_lyot_w, recon_err


def _compute_fp_planet_and_star_maps(
    engine: FqpmEngine,
    xp: float,
    yp: float,
    r_star: float,
    xs_v: np.ndarray,
    ys_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D planet and stellar-leakage focal-plane intensity maps for one target."""
    if isinstance(engine, FqpmWideEngine):
        f_p_lyot = engine.fqpm_lyot_field_fft(xp, yp)
        fp_planet = eval_fp_fields_batched(
            engine,
            f_p_lyot[:, None],
            xs_v,
            ys_v,
            u_pup=engine.u_pix,
            v_pup=engine.v_pix,
            w_pup=engine.w_pix,
        )
        im_planet_fp = (np.abs(fp_planet[:, 0]) ** 2).reshape(FP_VIS_N, FP_VIS_N)
        f_star_modes, s_vals = _star_svd_lyot_modes(engine, r_star)
        fp_star = eval_fp_fields_batched(engine, f_star_modes, xs_v, ys_v)
        im_star_fp = np.sum(
            (s_vals[None, :] ** 2) * (np.abs(fp_star) ** 2),
            axis=1,
        ).reshape(FP_VIS_N, FP_VIS_N)
        return im_planet_fp, im_star_fp

    f_p_lyot = engine.fqpm_lyot_field_exact(xp, yp)
    f_star_modes, s_vals = _star_svd_lyot_modes(engine, r_star)
    fp_all = eval_fp_fields_batched(
        engine, np.hstack([f_p_lyot[:, None], f_star_modes]), xs_v, ys_v
    )
    im_planet_fp = (np.abs(fp_all[:, 0]) ** 2).reshape(FP_VIS_N, FP_VIS_N)
    im_star_fp = np.sum(
        (s_vals[None, :] ** 2) * (np.abs(fp_all[:, 1:]) ** 2),
        axis=1,
    ).reshape(FP_VIS_N, FP_VIS_N)
    return im_planet_fp, im_star_fp


def build_showcase_maps(
    showcase_cache: dict[int, dict[str, Any]],
    showcase_tics: Sequence[int] = SHOWCASE_TICS,
    out_npz: Path = OUT_SHOWCASE_NPZ,
    ap_radius: float = MEFS_APERTURE_RADIUS_LD,
) -> dict[str, float]:
    """Generate and save 2D focal-plane, sky-coupling, and mode maps for showcase TICs."""
    c_vis = np.linspace(FP_VIS_MIN_LD, FP_VIS_MAX_LD, FP_VIS_N)
    gx_shared, gy_shared = np.meshgrid(c_vis, c_vis)
    xs_shared = gx_shared.ravel()
    ys_shared = gy_shared.ravel()

    ca_vis = np.linspace(-ap_radius, ap_radius, AP_VIS_N)
    d_ca = float(ca_vis[1] - ca_vis[0])
    dx_g, dy_g = np.meshgrid(ca_vis, ca_vis)
    ap_mask = (dx_g ** 2 + dy_g ** 2) <= (ap_radius ** 2)

    # Pre-batch Slepian showcase targets sharing the standard [-2.5, 5.0] grid
    slep_cols: list[np.ndarray] = []
    slep_slices: dict[int, tuple[int, int, np.ndarray]] = {}
    slep_engine: FqpmSlepianEngine | None = None
    col_offset = 0
    for tic in showcase_tics:
        entry = showcase_cache[tic]
        eng = entry["engine"]
        scene = entry["scene"]
        if isinstance(eng, FqpmSlepianEngine) and float(scene["rho_p"]) <= 4.2:
            if slep_engine is None:
                slep_engine = eng
            f_p_lyot = eng.fqpm_lyot_field_exact(scene["xp"], scene["yp"])
            f_star_modes, s_vals = _star_svd_lyot_modes(eng, scene["r_star"])
            n_star = f_star_modes.shape[1]
            slep_cols.append(f_p_lyot[:, None])
            slep_cols.append(f_star_modes)
            slep_slices[tic] = (col_offset, col_offset + 1 + n_star, s_vals)
            col_offset += 1 + n_star

    fp_shared = (
        eval_fp_fields_batched(slep_engine, np.hstack(slep_cols), xs_shared, ys_shared)
        if slep_engine is not None and slep_cols
        else None
    )

    hostnames: list[str] = []
    hd_names: list[str] = []
    arrays: dict[str, np.ndarray] = {
        "c_vis": c_vis,
        "ca_vis": ca_vis,
        "showcase_tics": np.array(showcase_tics, dtype=np.int64),
    }

    max_recon_err = 0.0
    max_norm_err = 0.0
    for tic in showcase_tics:
        entry = showcase_cache[tic]
        eng = entry["engine"]
        target = entry["target"]
        scene = entry["scene"]
        w_d0 = entry["w_opt"]["0"]
        w_d1e3 = entry["w_opt"]["1e-3"]
        rho_p = float(scene["rho_p"])
        xp = float(scene["xp"])
        yp = float(scene["yp"])
        r_star = float(scene["r_star"])

        hostnames.append(target["hostname"])
        hd_names.append(target["hd_name"])

        if rho_p <= 4.2:
            c_vis_x = c_vis.copy()
            c_vis_y = c_vis.copy()
            xs_v, ys_v = xs_shared, ys_shared
        else:
            c_vis_x = np.linspace(
                xp - WIDE_FP_HALF_WIDTH_LD, xp + WIDE_FP_HALF_WIDTH_LD, FP_VIS_N
            )
            c_vis_y = np.linspace(
                yp - WIDE_FP_HALF_WIDTH_LD, yp + WIDE_FP_HALF_WIDTH_LD, FP_VIS_N
            )
            gx_t, gy_t = np.meshgrid(c_vis_x, c_vis_y)
            xs_v, ys_v = gx_t.ravel(), gy_t.ravel()

        if tic in slep_slices and fp_shared is not None:
            c0, c1, s_vals = slep_slices[tic]
            im_planet_fp = (np.abs(fp_shared[:, c0]) ** 2).reshape(FP_VIS_N, FP_VIS_N)
            im_star_fp = np.sum(
                (s_vals[None, :] ** 2) * (np.abs(fp_shared[:, c0 + 1 : c1]) ** 2),
                axis=1,
            ).reshape(FP_VIS_N, FP_VIS_N)
        else:
            im_planet_fp, im_star_fp = _compute_fp_planet_and_star_maps(
                eng, xp, yp, r_star, xs_v, ys_v
            )

        g_pup_d0 = scene["G_pup"] @ w_d0
        g_pup_d1e3 = scene["G_pup"] @ w_d1e3
        t_sky_d0 = eng.eval_sky_coupling_pts(xs_v, ys_v, g_pup_d0).reshape(
            FP_VIS_N, FP_VIS_N
        )
        t_sky_d1e3 = eng.eval_sky_coupling_pts(xs_v, ys_v, g_pup_d1e3).reshape(
            FP_VIS_N, FP_VIS_N
        )

        g_lyot_d0, err_d0 = _slepian_lyot_preimage(eng, w_d0, xp, yp)
        g_lyot_d1e3, err_d1e3 = _slepian_lyot_preimage(eng, w_d1e3, xp, yp)
        max_recon_err = max(max_recon_err, err_d0, err_d1e3)

        ax_in = xp + dx_g[ap_mask]
        ay_in = yp + dy_g[ap_mask]
        w_ap_cols = eval_fp_fields_batched(
            eng, np.column_stack([g_lyot_d0, g_lyot_d1e3]), ax_in, ay_in
        )
        w_2d_d0 = np.full(ap_mask.shape, np.nan + 0.0j, dtype=np.complex128)
        w_2d_d1e3 = np.full(ap_mask.shape, np.nan + 0.0j, dtype=np.complex128)
        w_2d_d0[ap_mask] = w_ap_cols[:, 0]
        w_2d_d1e3[ap_mask] = w_ap_cols[:, 1]

        norm_d0 = float(np.sum(np.abs(w_2d_d0[ap_mask]) ** 2) * (d_ca ** 2))
        norm_d1e3 = float(np.sum(np.abs(w_2d_d1e3[ap_mask]) ** 2) * (d_ca ** 2))
        max_norm_err = max(max_norm_err, abs(norm_d0 - 1.0), abs(norm_d1e3 - 1.0))

        for name, arr in (
            ("im_planet_fp", im_planet_fp),
            ("im_star_fp", im_star_fp),
            ("t_sky_d0", t_sky_d0),
            ("t_sky_d1e3", t_sky_d1e3),
        ):
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"Non-finite values in tic_{tic}_{name}")

        prefix = f"tic_{tic}"
        arrays[f"{prefix}_c_vis_x"] = c_vis_x
        arrays[f"{prefix}_c_vis_y"] = c_vis_y
        arrays[f"{prefix}_im_planet_fp"] = im_planet_fp
        arrays[f"{prefix}_im_star_fp"] = im_star_fp
        arrays[f"{prefix}_t_sky_d0"] = t_sky_d0
        arrays[f"{prefix}_t_sky_d1e3"] = t_sky_d1e3
        arrays[f"{prefix}_w_2d_d0"] = w_2d_d0
        arrays[f"{prefix}_w_2d_d1e3"] = w_2d_d1e3
        arrays[f"{prefix}_xp"] = np.float64(xp)
        arrays[f"{prefix}_yp"] = np.float64(yp)
        arrays[f"{prefix}_rho_p_ld"] = np.float64(rho_p)
        arrays[f"{prefix}_r_star_ld"] = np.float64(r_star)
        arrays[f"{prefix}_ap_radius_ld"] = np.float64(eng.ap_radius)

    arrays["showcase_hostnames"] = np.array(hostnames)
    arrays["showcase_hd_names"] = np.array(hd_names)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    return {
        "max_w_recon_err": max_recon_err,
        "max_w_2d_norm_err": max_norm_err,
    }


def compute_summary_quantiles(
    targets_out: dict[str, Any],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute min, median, max, and total t_snr10_hr quantiles across dark currents."""
    if not targets_out:
        raise AssertionError("Cannot compute quantiles on empty target set")
    quantiles: dict[str, dict[str, dict[str, float]]] = {}
    for solver in SOLVER_NAMES:
        solver_q: dict[str, dict[str, float]] = {}
        for d_key, _ in DARK_CURRENT_SPECS:
            vals = np.array(
                [
                    entry["dark_currents"][d_key][solver]["t_snr10_hr"]
                    for entry in targets_out.values()
                ],
                dtype=np.float64,
            )
            solver_q[d_key] = {
                "min": float(np.min(vals)),
                "median": float(np.median(vals)),
                "max": float(np.max(vals)),
                "total": float(np.sum(vals)),
            }
        quantiles[solver] = solver_q
    return quantiles


def compute_summary_by_tier(
    targets_out: dict[str, Any],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute t_snr10_hr summary quantiles stratified by Tier A, Tier B, and A+B."""
    by_tier: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    targets_a = {
        k: v for k, v in targets_out.items() if v.get("target_group") == "A"
    }
    targets_b = {
        k: v for k, v in targets_out.items() if v.get("target_group") == "B"
    }
    if targets_a:
        by_tier["A"] = compute_summary_quantiles(targets_a)
    if targets_b:
        by_tier["B"] = compute_summary_quantiles(targets_b)
    if targets_a and targets_b:
        by_tier["AB"] = compute_summary_quantiles(targets_out)
    elif targets_out and "AB" not in by_tier:
        by_tier["AB"] = compute_summary_quantiles(targets_out)
    return by_tier


def verify_survey_results(
    targets_out: dict[str, Any],
    expected_n_targets: int | None = None,
) -> dict[str, Any]:
    """Verify target count, KKT accuracy, dark-current monotonicity, and variance sum."""
    if expected_n_targets is not None and len(targets_out) != expected_n_targets:
        raise AssertionError(
            f"Expected {expected_n_targets} processed targets, got {len(targets_out)}"
        )

    max_kkt_err = 0.0
    max_adj_resid = 0.0
    max_frac_sum_err = 0.0
    monotonic_pass = True

    for tic_key, entry in targets_out.items():
        if entry.get("target_group") not in ("A", "B"):
            raise AssertionError(f"Missing/invalid target_group for TIC {tic_key}")
        max_adj_resid = max(max_adj_resid, entry["stage1_4qpm"]["adjoint_max_fit_resid"])
        for solver in SOLVER_NAMES:
            prev_t10 = -1.0
            for d_key, _ in DARK_CURRENT_SPECS:
                rec = entry["dark_currents"][d_key][solver]
                t10 = rec["t_snr10_s"]
                if t10 < prev_t10:
                    monotonic_pass = False
                    raise AssertionError(
                        f"t_snr10_s decreased with dark current for TIC {tic_key} "
                        f"({solver}, d={d_key}): {t10} < {prev_t10}"
                    )
                prev_t10 = t10

                f_sum = (
                    rec["frac_planet"]
                    + rec["frac_star"]
                    + rec["frac_zodi"]
                    + rec["frac_ez3z"]
                    + rec["frac_dark"]
                )
                f_err = abs(f_sum - 1.0)
                max_frac_sum_err = max(max_frac_sum_err, f_err)
                if f_err >= 1.0e-9:
                    raise AssertionError(
                        f"Fraction sum error {f_err} >= 1e-9 for TIC {tic_key}"
                    )

                if solver == "snr_optimal":
                    kkt_err = rec["kkt_rel_err"]
                    max_kkt_err = max(max_kkt_err, kkt_err)
                    if kkt_err >= 1.0e-8:
                        raise AssertionError(
                            f"KKT error {kkt_err} >= 1e-8 for TIC {tic_key} d={d_key}"
                        )

    return {
        "n_targets_verified": len(targets_out),
        "all_finite_json_passed": True,
        "monotonic_dark_t_snr10_passed": monotonic_pass,
        "max_kkt_rel_err": max_kkt_err,
        "kkt_lt_1e8_passed": max_kkt_err < 1.0e-8,
        "max_frac_sum_err": max_frac_sum_err,
        "frac_sum_lt_1e9_passed": max_frac_sum_err < 1.0e-9,
        "max_adjoint_fit_resid": max_adj_resid,
    }


def _print_quantiles_block(
    label: str,
    quantiles: dict[str, dict[str, dict[str, float]]],
) -> None:
    """Print snr_optimal t_snr10_hr quantiles across the dark-current grid."""
    print(f"\nSummary quantiles of t_snr10_hr (snr_optimal, {label}):")
    for d_key, _ in DARK_CURRENT_SPECS:
        q = quantiles["snr_optimal"][d_key]
        print(
            f"  dark={d_key:<4s} | min={q['min']:7.3f} | med={q['median']:7.3f} "
            f"| max={q['max']:8.3f} | total={q['total']:9.2f} hr"
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Execute the 4QPM + MEFS survey and write JSON and NPZ outputs."""
    if [val for _, val in DARK_CURRENT_SPECS] != list(DARK_CURRENT_GRID):
        raise AssertionError("DARK_CURRENT_SPECS out of sync with coronagraph_models")

    args = parse_args(argv)
    catalog_path = Path(args.catalog)
    out_json = Path(args.out_json)
    out_npz = Path(args.out_npz)
    showcase_tics = parse_showcase_tics(args.showcase_tics)
    wide_sep_threshold = float(args.wide_sep_threshold)

    t_start = time.perf_counter()
    constants, catalog_targets = load_catalog(catalog_path)
    n_targets = len(catalog_targets)
    catalog_tic_set = {int(t["tic_id_num"]) for t in catalog_targets}
    missing_showcase = [tic for tic in showcase_tics if tic not in catalog_tic_set]
    if missing_showcase:
        raise AssertionError(f"Showcase TICs not found in catalog: {missing_showcase}")

    need_slepian = any(
        float(t["rho_p_ld"]) <= wide_sep_threshold for t in catalog_targets
    )
    need_wide = any(
        float(t["rho_p_ld"]) > wide_sep_threshold for t in catalog_targets
    )

    t0 = time.perf_counter()
    slepian_engine = FqpmSlepianEngine() if need_slepian else None
    wide_engine = FqpmWideEngine() if need_wide else None
    t_engine = time.perf_counter() - t0
    ref_engine: FqpmEngine = (
        slepian_engine if slepian_engine is not None else wide_engine
    )
    print(
        f"Initialized engines (slepian={slepian_engine is not None}, "
        f"wide={wide_engine is not None}, K={ref_engine.K}) in {t_engine:.2f} s"
    )

    showcase_set = set(showcase_tics)
    showcase_cache: dict[int, dict[str, Any]] = {}
    targets_out: dict[str, Any] = {}
    hd_to_tic: dict[str, str] = {}
    tier_counts: dict[str, int] = {}

    t_survey_start = time.perf_counter()
    for idx, t in enumerate(catalog_targets, start=1):
        tic_num = int(t["tic_id_num"])
        tic_key = str(tic_num)
        hd_name = str(t["hd_name"])
        target_group = str(t["target_group"])
        hd_to_tic[hd_name] = tic_key
        tier_counts[target_group] = tier_counts.get(target_group, 0) + 1

        rho_p = float(t["rho_p_ld"])
        r_star = float(t["r_star_ld"])
        engine: FqpmEngine = (
            wide_engine
            if (rho_p > wide_sep_threshold and wide_engine is not None)
            else slepian_engine
        )
        scene = engine.build_scene_matrices(rho_p=rho_p, r_star=r_star)
        stage1 = compute_stage1_metrics(engine, scene)

        f_star = float(t["f_star_eps"])
        f_p = float(t["f_planet_eps"])
        i_zodi = float(t["i_zodi_ld2_eps"])
        i_ez3z = float(t["i_ez3z_ld2_eps"])
        ep = scene["e_p"]
        cs = scene["C_star"]
        cz = scene["C_zodi"]
        cez = scene["C_ez"]

        dark_results: dict[str, Any] = {}
        w_opt_showcase: dict[str, np.ndarray] = {}
        for d_key, dark in DARK_CURRENT_SPECS:
            sol_opt = solve_mefs_max_snr(
                ep, cs, cz, cez, f_star, f_p, i_zodi, i_ez3z, dark
            )
            sol_fix = solve_mefs_fixed_contrast(
                ep,
                cs,
                cz,
                cez,
                target_contrast=1.0e9,
                f_star=f_star,
                f_p=f_p,
                i_zodi=i_zodi,
                i_ez3z=i_ez3z,
                dark=dark,
                mode="ratio",
            )
            sol_naive = solve_mefs_naive(
                ep,
                cs,
                cz,
                cez,
                f_star=f_star,
                f_p=f_p,
                i_zodi=i_zodi,
                i_ez3z=i_ez3z,
                dark=dark,
            )

            dark_results[d_key] = {
                "dark": float(dark),
                "snr_optimal": extract_solver_metrics(
                    sol_opt, include_lam=True, include_kkt=True
                ),
                "fixed_1e9": extract_solver_metrics(
                    sol_fix, include_lam=True, include_kkt=False
                ),
                "naive": extract_solver_metrics(
                    sol_naive, include_lam=False, include_kkt=False
                ),
            }
            if tic_num in showcase_set and d_key in ("0", "1e-3"):
                w_opt_showcase[d_key] = sol_opt["w"]

        if tic_num in showcase_set:
            showcase_cache[tic_num] = {
                "target": t,
                "scene": scene,
                "w_opt": w_opt_showcase,
                "engine": engine,
            }

        targets_out[tic_key] = {
            "tic_id": t["tic_id"],
            "tic_id_num": tic_num,
            "hd_name": hd_name,
            "hostname": t["hostname"],
            "target_group": target_group,
            "st_spectype": t["st_spectype"],
            "sy_dist": float(t["sy_dist"]),
            "sy_vmag": float(t["sy_vmag"]),
            "hmag": float(t["hmag"]),
            "st_teff": float(t["st_teff"]),
            "st_eei_orbsep": float(t["st_eei_orbsep"]),
            "st_eei_angsep": float(t["st_eei_angsep"]),
            "rho_p_ld": rho_p,
            "r_star_ld": r_star,
            "c_planet": float(t["c_planet"]),
            "f_star_eps": f_star,
            "f_planet_eps": f_p,
            "i_zodi_ld2_eps": i_zodi,
            "i_ez3z_ld2_eps": i_ez3z,
            "stage1_4qpm": stage1,
            "dark_currents": dark_results,
        }

        if idx % 10 == 0 or idx == n_targets or isinstance(engine, FqpmWideEngine):
            t10_mid = dark_results["1e-4"]["snr_optimal"]["t_snr10_hr"]
            print(
                f"  [{idx:2d}/{n_targets}] {t['hostname']:<20s} "
                f"({target_group}, {type(engine).__name__}) "
                f"rho={rho_p:.2f} l/D  t10(d=1e-4)={t10_mid:.3f} hr"
            )

    t_survey = time.perf_counter() - t_survey_start

    t0 = time.perf_counter()
    showcase_checks = build_showcase_maps(
        showcase_cache=showcase_cache,
        showcase_tics=showcase_tics,
        out_npz=out_npz,
        ap_radius=float(ref_engine.ap_radius),
    )
    t_showcase = time.perf_counter() - t0

    verification = verify_survey_results(targets_out, expected_n_targets=n_targets)
    verification.update(showcase_checks)
    quantiles = compute_summary_quantiles(targets_out)
    summary_by_tier = compute_summary_by_tier(targets_out)
    total_runtime_s = time.perf_counter() - t_start

    payload = {
        "metadata": {
            "architecture": "4QPM_MEFS",
            "catalog_path": str(catalog_path),
            "n_targets": len(targets_out),
            "n_targets_by_tier": tier_counts,
            "slepian_K": int(ref_engine.K),
            "ap_radius_ld": float(MEFS_APERTURE_RADIUS_LD),
            "slepian_thresh": float(ref_engine.slepian_thresh),
            "wide_sep_threshold_ld": wide_sep_threshold,
            "wide_engine_used": wide_engine is not None,
            "dark_current_keys": [k for k, _ in DARK_CURRENT_SPECS],
            "dark_current_grid": {k: float(v) for k, v in DARK_CURRENT_SPECS},
            "solver_variants": list(SOLVER_NAMES),
            "exozodi_model": {
                "n_zodi": 3.0,
                "alpha": float(EXOZODI_ALPHA),
                "r_in_hz": float(EXOZODI_R_IN_HZ),
                "r_out_hz": float(EXOZODI_R_OUT_HZ),
                "incl_deg": float(EXOZODI_INCL_DEG),
                "disk_pa_deg": 45.0,
            },
            "showcase_tics": list(showcase_tics),
            "showcase_npz_path": str(out_npz),
            "catalog_constants": constants,
            "timings_s": {
                "engine_init_s": t_engine,
                "survey_targets_s": t_survey,
                "showcase_maps_s": t_showcase,
                "total_s": total_runtime_s,
            },
        },
        "verification": verification,
        "summary_quantiles_t_snr10_hr": quantiles,
        "summary_by_tier": summary_by_tier,
        "target_order_tic": [int(k) for k in targets_out],
        "hd_to_tic": hd_to_tic,
        "targets": targets_out,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    print(f"\nCompleted {n_targets}-target 4QPM + MEFS survey in {total_runtime_s:.2f} s")
    print(
        f"  Engine init: {t_engine:.2f} s | Survey: {t_survey:.2f} s "
        f"| Maps: {t_showcase:.2f} s"
    )
    print(f"  Max KKT rel err:       {verification['max_kkt_rel_err']:.3e}")
    print(f"  Max adjoint fit resid: {verification['max_adjoint_fit_resid']:.3e}")
    print(f"  Max frac sum err:      {verification['max_frac_sum_err']:.3e}")
    print(f"  Max w_2d recon err:    {verification['max_w_recon_err']:.3e}")
    print(f"  Max w_2d L2 norm err:  {verification['max_w_2d_norm_err']:.3e}")
    _print_quantiles_block("ALL", quantiles)
    for tier_key in ("A", "B", "AB"):
        if tier_key in summary_by_tier:
            _print_quantiles_block(f"Tier {tier_key}", summary_by_tier[tier_key])
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_npz}")


if __name__ == "__main__":
    main()
