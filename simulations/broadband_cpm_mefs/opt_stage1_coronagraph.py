#!/usr/bin/env python3
"""Optimize Stage-1 concentric-ring SiO2 circular phase mask (1.0 - 1.8 um).

Computes the exact linear-programming (LP) passive lower bound for any radial
focal-plane mask |M(q)| <= 1 with r_N <= 2.0 l_1.65/D and 98% Lyot stop, then
runs a parallel multi-start analytical-gradient search over N in {2, 4, 6, 8, 10}
concentric SiO2 rings (Malitson 1965 dispersion) across a contrast vs.
throughput/IWA Pareto sweep, followed by SLSQP minimax polishing and 2D Babinet
MFT cross-validation across all 20 sub-bands.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any

# Prevent BLAS thread contention across parallel workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

from cpm_optics import (
    LAM_REF_UM,
    R_LYOT_DEFAULT,
    DualDmCpmPropagator,
    Stage1HankelEvaluator,
    build_subbands,
    compute_lp_passive_bound,
    n_sio2,
)

OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_JSON = OUT_DIR / "stage1_coronagraph.json"

LAMS_OPT = np.geomspace(1.0, 1.8, 25)
R_MAX_REF = 2.0
R_LYOT = R_LYOT_DEFAULT
RING_COUNTS = (2, 4, 6, 8, 10)
PARETO_W_THRU = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
N_STARTS_PER_COMBO = 32  # 5 * 6 * 32 = 960 multi-starts? No: run 256 for N=10 + 32 for N<10!

_WORKER_EV: Stage1HankelEvaluator | None = None


def _init_worker() -> None:
    """Initialize per-worker Stage1HankelEvaluator."""
    global _WORKER_EV
    _WORKER_EV = Stage1HankelEvaluator(
        LAMS_OPT,
        r_lyot=R_LYOT,
        r_max_ref=R_MAX_REF,
        s_min=1.0,
        s_max=4.0,
        n_s=61,
        n_r_lyot=64,
        n_q_ring=12,
        rho_thru_ref=(0.75, 1.0, 1.25, 1.5, 2.0),
    )


def _run_one_trial(task: tuple[int, float, float, int]) -> dict[str, Any]:
    """Run one multi-start L-BFGS-B continuation trial for (n_rings, w_thru, h_lim, seed)."""
    n_rings, w_thru, h_lim, seed = task
    ev = _WORKER_EV
    assert ev is not None
    rng = np.random.default_rng(seed)

    u0 = rng.normal(0.0, 0.45, n_rings + 1)
    u0[-1] = rng.uniform(-5.0, -0.5)
    h0 = rng.uniform(-h_lim, h_lim, n_rings)
    x = np.concatenate([u0, h0])
    bounds = [(-12.0, 12.0)] * (n_rings + 1) + [(-h_lim, h_lim)] * n_rings

    for p_norm, maxit in ((2.0, 180), (8.0, 220), (32.0, 260), (96.0, 260)):
        res = minimize(
            lambda xv: ev.obj_and_grad(
                xv, n_rings, p_norm=p_norm, w_thru=w_thru, h_reg=1.0e-5
            ),
            x,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxit, "ftol": 1.0e-14, "gtol": 1.0e-10},
        )
        x = res.x

    radii, heights, _ = ev._decode_params(x, n_rings)
    ev_res = ev.evaluate(radii, heights)
    t_mean_15 = float(np.mean(ev_res["t_core"][3]))  # at rho = 1.5 l_1.65/D
    t_mean_10 = float(np.mean(ev_res["t_core"][1]))  # at rho = 1.0 l_1.65/D
    t_mean_20 = float(np.mean(ev_res["t_core"][4]))  # at rho = 2.0 l_1.65/D
    return {
        "n_rings": int(n_rings),
        "w_thru": float(w_thru),
        "h_lim": float(h_lim),
        "x_opt": x,
        "radii_ref": radii,
        "heights_um": heights,
        "worst_peak_c_lyot": ev_res["worst_peak_c_lyot"],
        "worst_peak_c_full": ev_res["worst_peak_c_full"],
        "mean_c_lyot": ev_res["mean_c_lyot"],
        "mean_lyot_e": float(np.mean(ev_res["lyot_energy_per_lam"])),
        "t_core_1p0": t_mean_10,
        "t_core_1p5": t_mean_15,
        "t_core_2p0": t_mean_20,
    }


def _slsqp_minimax_polish(
    ev: Stage1HankelEvaluator,
    x_init: np.ndarray,
    n_rings: int,
    h_lim: float,
    t_floor_15: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run explicit epigraph SLSQP polish to minimize exact peak contrast."""
    # Evaluate on slightly denser wavelength + separation grid inside polish?
    # Keep ev's grid so exact constraints match!
    # Variables: [x (2*n_rings+1), t_epigraph (in units of sqrt(C) or log(C))]
    # Wait: use t = peak C_lyot directly (scaled by 1e4 for conditioning!)
    radii0, h0, _ = ev._decode_params(x_init, n_rings)
    r0_res = ev.evaluate(radii0, h0)
    t0 = r0_res["worst_peak_c_lyot"] * 1.0e4
    y0 = np.concatenate([x_init, [t0]])

    def _eval_c_and_jac(x_vec: np.ndarray):
        radii, h, probs = ev._decode_params(x_vec, n_rings)
        r_edges = np.concatenate([[0.0], radii])
        exp_kh = np.exp(1j * np.outer(ev.k_sio2, h))
        dm = exp_kh - 1.0
        jump = np.empty_like(dm)
        jump[:, :-1] = dm[:, :-1] - dm[:, 1:]
        jump[:, -1] = dm[:, -1]

        n_l, n_s = len(ev.lams), len(ev.s_eval)
        qa = r_edges[:-1][None, :] * ev.scales[:, None]
        qb = r_edges[1:][None, :] * ev.scales[:, None]
        q_pts = (
            0.5 * (qa + qb)[:, :, None]
            + 0.5 * (qb - qa)[:, :, None] * ev.q_u[None, None, :]
        )
        w_pts = 0.5 * (qb - qa)[:, :, None] * ev.q_w[None, None, :]
        k_flat = ev._k_sci(q_pts.ravel())
        wt_flat = (math.pi * w_pts * np.sinc(0.0) * 0.0)  # placeholder avoided below
        wt_flat = (
            math.pi * w_pts * __import__("scipy.special").special.j1(math.pi * q_pts)
        ).ravel()
        b_all = (wt_flat[:, None] * k_flat).reshape(n_l, n_rings, len(ev.q_u), n_s).sum(
            axis=2
        )
        e_sci = ev.e_sci_0[None, :] + np.einsum("lm,lms->ls", dm, b_all)
        c_mat = (np.abs(e_sci) ** 2) / ev.i_peak_lyot
        return c_mat, e_sci, dm, exp_kh, jump, b_all, qb, probs, q_pts, w_pts

    from scipy.special import j1 as _j1

    cache: dict[str, Any] = {}

    def _compute(y: np.ndarray) -> dict[str, Any]:
        key = y.tobytes()
        if cache.get("key") == key:
            return cache["val"]
        x_vec = y[:-1]
        radii, h, probs = ev._decode_params(x_vec, n_rings)
        r_edges = np.concatenate([[0.0], radii])
        exp_kh = np.exp(1j * np.outer(ev.k_sio2, h))
        dm = exp_kh - 1.0
        jump = np.empty_like(dm)
        jump[:, :-1] = dm[:, :-1] - dm[:, 1:]
        jump[:, -1] = dm[:, -1]

        n_l, n_s = len(ev.lams), len(ev.s_eval)
        qa = r_edges[:-1][None, :] * ev.scales[:, None]
        qb = r_edges[1:][None, :] * ev.scales[:, None]
        q_pts = (
            0.5 * (qa + qb)[:, :, None]
            + 0.5 * (qb - qa)[:, :, None] * ev.q_u[None, None, :]
        )
        w_pts = 0.5 * (qb - qa)[:, :, None] * ev.q_w[None, None, :]
        k_flat = ev._k_sci(q_pts.ravel())
        wt_flat = (math.pi * w_pts * _j1(math.pi * q_pts)).ravel()
        b_all = (wt_flat[:, None] * k_flat).reshape(n_l, n_rings, len(ev.q_u), n_s).sum(
            axis=2
        )
        e_sci = ev.e_sci_0[None, :] + np.einsum("lm,lms->ls", dm, b_all)
        d_e_dh = (1j * ev.k_sio2[:, None] * exp_kh)[:, :, None] * b_all
        k_b = ev._k_sci(qb.ravel()).reshape(n_l, n_rings, n_s)
        d_e_dr = (jump * ev.scales[:, None] * math.pi * _j1(math.pi * qb))[
            :, :, None
        ] * k_b

        c_mat = (np.abs(e_sci) ** 2) / ev.i_peak_lyot
        # Jacobian of c_mat[l, s] w.r.t. x_vec:
        dc_de = (2.0 / ev.i_peak_lyot) * np.conj(e_sci)
        dc_dh = np.real(dc_de[:, None, :] * d_e_dh)  # (L, N, S)
        dc_dr = np.real(dc_de[:, None, :] * d_e_dr)  # (L, N, S)
        # Map dc_dr -> dc_du
        dc_ddr = np.cumsum(dc_dr[:, ::-1, :], axis=1)[:, ::-1, :]
        dc_dp = np.zeros((n_l, n_rings + 1, n_s), dtype=np.float64)
        dc_dp[:, :n_rings, :] = ev.r_max_ref * dc_ddr
        dot_p = np.einsum("m,lms->ls", probs, dc_dp)
        dc_du = probs[None, :, None] * (dc_dp - dot_p[:, None, :])
        dc_dx = np.concatenate(
            [dc_du.transpose(0, 2, 1), dc_dh.transpose(0, 2, 1)], axis=2
        ).reshape(n_l * n_s, 2 * n_rings + 1)

        # Planet throughput at rho=1.5 (idx 3)
        t_mean_15 = 0.0
        dt_dx = np.zeros(2 * n_rings + 1, dtype=np.float64)
        if t_floor_15 is not None:
            grad_r_t = np.zeros(n_rings, dtype=np.float64)
            grad_h_t = np.zeros(n_rings, dtype=np.float64)
            for il in range(n_l):
                w_q = np.interp(q_pts[il], ev._q_tab, ev._w_cross[3, il])
                b_p = np.sum(w_pts[il] * w_q, axis=1)
                a_p = (ev.r_lyot ** 2) + np.sum(dm[il] * b_p)
                t_val = (abs(a_p) ** 2) / (ev.r_lyot ** 2)
                t_mean_15 += t_val / n_l
                w_a = (2.0 / (n_l * (ev.r_lyot ** 2))) * np.conj(a_p)
                grad_h_t += np.real(w_a * (1j * ev.k_sio2[il] * exp_kh[il]) * b_p)
                w_qb = np.interp(qb[il], ev._q_tab, ev._w_cross[3, il])
                grad_r_t += np.real(w_a * jump[il] * ev.scales[il] * w_qb)
            grad_dr_t = np.cumsum(grad_r_t[::-1])[::-1]
            grad_p_t = np.zeros(n_rings + 1, dtype=np.float64)
            grad_p_t[:n_rings] = ev.r_max_ref * grad_dr_t
            grad_u_t = probs * (grad_p_t - np.sum(probs * grad_p_t))
            dt_dx = np.concatenate([grad_u_t, grad_h_t])

        val = {
            "c_flat": c_mat.ravel() * 1.0e4,
            "jac_c_dx": dc_dx * 1.0e4,
            "t_mean_15": t_mean_15,
            "dt_dx": dt_dx,
        }
        cache["key"] = key
        cache["val"] = val
        return val

    def obj(y: np.ndarray) -> tuple[float, np.ndarray]:
        g = np.zeros_like(y)
        g[-1] = 1.0
        return float(y[-1]), g

    def ineq_c(y: np.ndarray) -> np.ndarray:
        v = _compute(y)
        return y[-1] - v["c_flat"]

    def jac_c(y: np.ndarray) -> np.ndarray:
        v = _compute(y)
        n_c = len(v["c_flat"])
        jac = np.empty((n_c, len(y)), dtype=np.float64)
        jac[:, :-1] = -v["jac_c_dx"]
        jac[:, -1] = 1.0
        return jac

    cons: list[dict[str, Any]] = [
        {"type": "ineq", "fun": ineq_c, "jac": jac_c}
    ]
    if t_floor_15 is not None:
        cons.append(
            {
                "type": "ineq",
                "fun": lambda y: _compute(y)["t_mean_15"] - t_floor_15,
                "jac": lambda y: np.concatenate([_compute(y)["dt_dx"], [0.0]]),
            }
        )

    bounds = (
        [(-12.0, 12.0)] * (n_rings + 1)
        + [(-h_lim, h_lim)] * n_rings
        + [(0.0, 1000.0)]
    )
    res = minimize(
        obj,
        y0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 250, "ftol": 1.0e-10},
    )
    radii, heights, _ = ev._decode_params(res.x[:-1], n_rings)
    return radii, heights, ev.evaluate(radii, heights)


def compute_radial_psf_and_iwa(
    prop: DualDmCpmPropagator,
    subbands: list[dict[str, Any]],
    radii_ref: np.ndarray,
    heights_um: np.ndarray,
) -> dict[str, Any]:
    """Cross-validate Stage-1 design in 2D Babinet MFT across all 20 sub-bands."""
    lams_c = np.array([sb["lam_c"] for sb in subbands], dtype=np.float64)
    ev_1d = Stage1HankelEvaluator(
        lams_c,
        r_lyot=R_LYOT,
        r_max_ref=R_MAX_REF,
        s_min=0.0,
        s_max=4.5,
        n_s=91,
        n_r_lyot=80,
        n_q_ring=16,
        rho_thru_ref=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0),
    )
    res_1d = ev_1d.evaluate(radii_ref, heights_um)

    # 2D cross-check at all 20 sub-band centers
    a_zero = np.zeros((32, 32), dtype=np.float64)
    e_star0 = prop.p_ent.astype(np.complex128)
    s_grid = np.linspace(0.0, 4.5, 91)
    m_14 = (s_grid >= 1.0) & (s_grid <= 4.0)
    y0_arr = np.array([0.0], dtype=np.float64)

    peak_c_2d = np.empty(len(lams_c), dtype=np.float64)
    mean_c_2d = np.empty(len(lams_c), dtype=np.float64)
    lyot_e_2d = np.empty(len(lams_c), dtype=np.float64)
    c_prof_2d = np.empty((len(lams_c), len(s_grid)), dtype=np.float64)

    # Throughput + IWA50 curve vs rho_ref in [0.2, 4.0] l_1.65/D
    rho_scan = np.linspace(0.2, 4.0, 39)
    ap_dx, ap_dy, ap_w = __import__("cpm_optics").disk_quadrature(18, 48, 1.5)
    ap_dA = math.pi * (1.5 ** 2) * ap_w
    e_pup_tot = float(np.sum(prop.p_ent ** 2)) * (prop.dx_pup ** 2)

    thru_tot_2d = np.empty((len(lams_c), len(rho_scan)), dtype=np.float64)
    thru_ap_2d = np.empty((len(lams_c), len(rho_scan)), dtype=np.float64)
    iwa50_ref_ld = np.empty(len(lams_c), dtype=np.float64)
    iwa50_loc_ld = np.empty(len(lams_c), dtype=np.float64)

    # Fine 2D DH grid at 3 l_sub/D around each rho
    n_dh = 36
    dx_dh = 3.1 / n_dh
    xdh0 = (np.arange(n_dh) - 0.5 * (n_dh - 1)) * dx_dh
    xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
    dh_mask = (xxd ** 2 + yyd ** 2) <= (1.5 ** 2)
    dA_dh = dx_dh ** 2

    max_1d_2d_diff = 0.0
    for il, lam in enumerate(lams_c):
        e_lyot, _ = prop.propagate_to_lyot(e_star0, float(lam), a_zero, a_zero, 0.0, 0.0)
        lyot_e_2d[il] = float(np.sum(np.abs(e_lyot) ** 2)) / prop.sum_p_ent2
        e_fp = prop.propagate_to_focal_grid(e_lyot, s_grid, y0_arr)[:, 0]
        c_prof = (np.abs(e_fp) ** 2) / prop.i_peak_lyot
        c_prof_2d[il] = c_prof
        peak_c_2d[il] = float(np.max(c_prof[m_14]))
        mean_c_2d[il] = float(np.mean(c_prof[m_14]))

        pk_1d = float(np.max(res_1d["c_lyot"][il, m_14]))
        max_1d_2d_diff = max(
            max_1d_2d_diff, abs(peak_c_2d[il] - pk_1d) / max(pk_1d, 1.0e-12)
        )

        sc = LAM_REF_UM / float(lam)
        for ir, rr in enumerate(rho_scan):
            rloc = float(rr) * sc
            e_p = prop.p_ent * np.exp(1j * math.pi * rloc * prop.uu)
            elp, _ = prop.propagate_to_lyot(e_p, float(lam), a_zero, a_zero, 0.0, 0.0)
            thru_tot_2d[il, ir] = float(np.sum(np.abs(elp) ** 2)) / prop.sum_p_ent2
            e_dhp = prop.propagate_to_focal_grid(elp, rloc + xdh0, xdh0)
            thru_ap_2d[il, ir] = (
                float(np.sum(np.abs(e_dhp[dh_mask]) ** 2)) * dA_dh / e_pup_tot
            )

        # IWA_50%: separation where total planet throughput reaches 50%
        # (relative to unocculted entrance pupil; also check 50% of R_L^2 = 0.4802)
        t_curve = thru_tot_2d[il]
        idx_hi = np.where(t_curve >= 0.50)[0]
        if len(idx_hi) > 0 and idx_hi[0] > 0:
            i1 = int(idx_hi[0])
            i0 = i1 - 1
            frac = (0.50 - t_curve[i0]) / max(t_curve[i1] - t_curve[i0], 1.0e-12)
            iwa_r = rho_scan[i0] + frac * (rho_scan[i1] - rho_scan[i0])
        elif len(idx_hi) > 0:
            iwa_r = float(rho_scan[0])
        else:
            iwa_r = float(rho_scan[-1])
        iwa50_ref_ld[il] = iwa_r
        iwa50_loc_ld[il] = iwa_r * sc

    return {
        "lams_c_um": lams_c.tolist(),
        "s_local_grid": s_grid.tolist(),
        "rho_scan_ref_ld": rho_scan.tolist(),
        "c_prof_1d": res_1d["c_lyot"].tolist(),
        "c_prof_2d": c_prof_2d.tolist(),
        "peak_c_lyot_2d": peak_c_2d.tolist(),
        "mean_c_lyot_2d": mean_c_2d.tolist(),
        "lyot_energy_2d": lyot_e_2d.tolist(),
        "thru_tot_2d": thru_tot_2d.tolist(),
        "thru_ap_2d": thru_ap_2d.tolist(),
        "iwa50_ref_ld": iwa50_ref_ld.tolist(),
        "iwa50_loc_ld": iwa50_loc_ld.tolist(),
        "max_1d_vs_2d_peak_rel_diff": float(max_1d_2d_diff),
    }


def main() -> None:
    """Execute Stage-1 SiO2 concentric-ring FPM optimization and cross-check."""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Computing exact LP passive lower bound (|M(q)| <= 1, R_L=0.98, r<=2.0)...")
    lp_bound = compute_lp_passive_bound(
        LAMS_OPT, r_lyot=R_LYOT, r_max_ref=R_MAX_REF, s_min=1.0, s_max=4.0, n_s=61
    )
    print(
        f"   LP lower bound worst peak C [1,4] l_loc/D: "
        f"{lp_bound['worst_peak_lyot_norm']:.3e} (Lyot-norm) / "
        f"{lp_bound['worst_peak_full_norm']:.3e} (full-norm)"
    )

    # Build multi-start sweep tasks across N in {2,4,6,8,10} and Pareto weights
    tasks: list[tuple[int, float, float, int]] = []
    seed = 1000
    for n_r in RING_COUNTS:
        n_st = 48 if n_r == 10 else (24 if n_r >= 6 else 16)
        for wt in PARETO_W_THRU:
            for h_lim in (4.5, 8.0):
                for _ in range(n_st // 2):
                    tasks.append((n_r, wt, h_lim, seed))
                    seed += 1

    print(
        f"2. Running {len(tasks)} parallel analytical-gradient optimizations "
        f"across N={RING_COUNTS}..."
    )
    with ProcessPoolExecutor(max_workers=64, initializer=_init_worker) as ex:
        results = list(ex.map(_run_one_trial, tasks))

    # Summarize best result per (n_rings, w_thru)
    ev_main = Stage1HankelEvaluator(
        LAMS_OPT, r_lyot=R_LYOT, r_max_ref=R_MAX_REF, s_min=1.0, s_max=4.0
    )
    pareto_summary: list[dict[str, Any]] = []
    best_by_combo: dict[tuple[int, float], dict[str, Any]] = {}
    for rec in results:
        key = (rec["n_rings"], rec["w_thru"])
        # Score by log(peak_c) - 0.5*w_thru*log(t_15) for ranking inside combo
        cur = best_by_combo.get(key)
        score = math.log(max(rec["worst_peak_c_lyot"], 1.0e-12)) - (
            0.35 * rec["w_thru"] * math.log(max(rec["t_core_1p5"], 1.0e-6))
        )
        if cur is None or score < cur["_score"]:
            rec["_score"] = score
            best_by_combo[key] = rec

    print("\n   Stage-1 Pareto Summary (best per N_rings, w_thru):")
    print("   N  | w_thru | peakC_lyot | meanC_lyot | T_core(1.0/1.5/2.0) | r_N   | h_PV")
    refined_candidates: list[dict[str, Any]] = []
    for n_r in RING_COUNTS:
        for wt in PARETO_W_THRU:
            rec = best_by_combo[(n_r, wt)]
            rad = rec["radii_ref"]
            ht = rec["heights_um"]
            hpv = float(max(0.0, float(np.max(ht))) - min(0.0, float(np.min(ht))))
            print(
                f"   {n_r:2d} | {wt:6.2f} | {rec['worst_peak_c_lyot']:10.3e} | "
                f"{rec['mean_c_lyot']:10.3e} | "
                f"{rec['t_core_1p0']:.3f}/{rec['t_core_1p5']:.3f}/{rec['t_core_2p0']:.3f} | "
                f"{rad[-1]:.3f} | {hpv:5.2f}um"
            )
            pareto_summary.append(
                {
                    "n_rings": n_r,
                    "w_thru": wt,
                    "worst_peak_c_lyot": rec["worst_peak_c_lyot"],
                    "worst_peak_c_full": rec["worst_peak_c_full"],
                    "mean_c_lyot": rec["mean_c_lyot"],
                    "mean_lyot_e": rec["mean_lyot_e"],
                    "t_core_1p0": rec["t_core_1p0"],
                    "t_core_1p5": rec["t_core_1p5"],
                    "t_core_2p0": rec["t_core_2p0"],
                    "r_outer_ld": float(rad[-1]),
                    "h_pv_um": hpv,
                }
            )
            if n_r >= 8:
                refined_candidates.append(rec)

    # Polish top candidates with SLSQP minimax (both unconstrained T and T_1.5 >= 0.55)
    print("\n3. Polishing top N=8,10 candidates with exact SLSQP minimax...")
    polished: list[dict[str, Any]] = []
    # Sort refined_candidates by worst_peak_c_lyot and also pick best throughput-balanced ones
    refined_candidates.sort(key=lambda r: r["worst_peak_c_lyot"])
    polish_pool = refined_candidates[:4] + sorted(
        [r for r in refined_candidates if r["t_core_1p5"] >= 0.55],
        key=lambda r: r["worst_peak_c_lyot"],
    )[:4]

    for idx_p, cand in enumerate(polish_pool):
        t_floor = 0.58 if cand["w_thru"] >= 0.5 else None
        rad_p, ht_p, ev_p = _slsqp_minimax_polish(
            ev_main, cand["x_opt"], cand["n_rings"], cand["h_lim"], t_floor_15=t_floor
        )
        t10 = float(np.mean(ev_p["t_core"][1]))
        t15 = float(np.mean(ev_p["t_core"][3]))
        t20 = float(np.mean(ev_p["t_core"][4]))
        hpv = float(max(0.0, float(np.max(ht_p))) - min(0.0, float(np.min(ht_p))))
        print(
            f"   Polish #{idx_p+1} (N={cand['n_rings']}, wt={cand['w_thru']:.2f}, "
            f"floor={t_floor}): peakC={ev_p['worst_peak_c_lyot']:.3e}, "
            f"meanC={ev_p['mean_c_lyot']:.3e}, T(1.0/1.5/2.0)="
            f"{t10:.3f}/{t15:.3f}/{t20:.3f}, r_N={rad_p[-1]:.3f}, h_PV={hpv:.2f}um"
        )
        polished.append(
            {
                "n_rings": cand["n_rings"],
                "w_thru": cand["w_thru"],
                "t_floor": t_floor,
                "radii_ref": rad_p,
                "heights_um": ht_p,
                "worst_peak_c_lyot": ev_p["worst_peak_c_lyot"],
                "worst_peak_c_full": ev_p["worst_peak_c_full"],
                "mean_c_lyot": ev_p["mean_c_lyot"],
                "t_core_1p0": t10,
                "t_core_1p5": t15,
                "t_core_2p0": t20,
                "h_pv_um": hpv,
                "ev": ev_p,
            }
        )

    # Select best Pareto-optimal design balancing broadband contrast (<~2.5e-4 or best)
    # and high throughput / small IWA (t_core_1.5 >= 0.55 and t_core_1.0 >= 0.35).
    viable = [
        p
        for p in polished
        if p["t_core_1p5"] >= 0.55 and p["t_core_1p0"] >= 0.35
    ]
    if viable:
        # Minimize peak_c / (t_core_1.0 * t_core_1.5)^0.5 among viable high-throughput masks
        selected = min(
            viable,
            key=lambda p: p["worst_peak_c_lyot"]
            / math.sqrt(max(p["t_core_1p0"] * p["t_core_1p5"], 1.0e-6)),
        )
    else:
        selected = min(
            polished,
            key=lambda p: p["worst_peak_c_lyot"]
            / max(p["t_core_1p5"] ** 2, 1.0e-6),
        )

    best_unconstrained = min(polished, key=lambda p: p["worst_peak_c_lyot"])

    rad_sel = selected["radii_ref"]
    ht_sel = selected["heights_um"]
    # Prune any collapsed degenerate rings (width < 1e-3 l_1.65/D)
    widths = np.diff(np.concatenate([[0.0], rad_sel]))
    keep = widths >= 1.0e-3
    if not np.all(keep):
        rad_sel = rad_sel[keep]
        ht_sel = ht_sel[keep]
        ev_pruned = ev_main.evaluate(rad_sel, ht_sel)
        selected["n_rings"] = int(len(rad_sel))
        selected["radii_ref"] = rad_sel
        selected["heights_um"] = ht_sel
        selected["worst_peak_c_lyot"] = ev_pruned["worst_peak_c_lyot"]
        selected["worst_peak_c_full"] = ev_pruned["worst_peak_c_full"]
        selected["mean_c_lyot"] = ev_pruned["mean_c_lyot"]
        selected["t_core_1p0"] = float(np.mean(ev_pruned["t_core"][1]))
        selected["t_core_1p5"] = float(np.mean(ev_pruned["t_core"][3]))
        selected["t_core_2p0"] = float(np.mean(ev_pruned["t_core"][4]))

    print(
        f"\n4. Selected Stage-1 SiO2 Design (N={selected['n_rings']} rings, "
        f"R_L={R_LYOT}):"
    )
    print(f"   worst peak C_lyot [1,4]: {selected['worst_peak_c_lyot']:.3e}")
    print(f"   mean C_lyot [1,4]:       {selected['mean_c_lyot']:.3e}")
    print(
        f"   T_core(1.0/1.5/2.0):     "
        f"{selected['t_core_1p0']:.3f} / {selected['t_core_1p5']:.3f} / "
        f"{selected['t_core_2p0']:.3f}"
    )
    print(f"   radii (l_1.65/D):        {np.round(rad_sel, 5).tolist()}")
    print(f"   heights (um):            {np.round(ht_sel, 5).tolist()}")

    # Cross-validate selected design across all 20 sub-bands in 2D Babinet MFT
    print("5. Cross-validating selected design in 2D Babinet MFT across 20 sub-bands...")
    subbands = build_subbands()
    prop = DualDmCpmPropagator(rad_sel, ht_sel, r_lyot=R_LYOT, n_grid=192, n_pup=96)
    xval = compute_radial_psf_and_iwa(prop, subbands, rad_sel, ht_sel)
    print(
        f"   2D peak C_lyot [1,4] min/med/max: "
        f"{min(xval['peak_c_lyot_2d']):.3e} / "
        f"{float(np.median(xval['peak_c_lyot_2d'])):.3e} / "
        f"{max(xval['peak_c_lyot_2d']):.3e}"
    )
    print(
        f"   2D mean C_lyot [1,4] min/med/max: "
        f"{min(xval['mean_c_lyot_2d']):.3e} / "
        f"{float(np.median(xval['mean_c_lyot_2d'])):.3e} / "
        f"{max(xval['mean_c_lyot_2d']):.3e}"
    )
    print(
        f"   2D IWA_50% (l_1.65/D) min/med/max: "
        f"{min(xval['iwa50_ref_ld']):.3f} / "
        f"{float(np.median(xval['iwa50_ref_ld'])):.3f} / "
        f"{max(xval['iwa50_ref_ld']):.3f}"
    )
    print(f"   1D vs 2D max rel diff: {xval['max_1d_vs_2d_peak_rel_diff']:.3e}")

    payload = {
        "lam_ref_um": LAM_REF_UM,
        "r_lyot": R_LYOT,
        "r_max_ref_ld": R_MAX_REF,
        "lams_opt_um": LAMS_OPT.tolist(),
        "lp_passive_bound": lp_bound,
        "pareto_grid": pareto_summary,
        "best_unconstrained_contrast": {
            "n_rings": int(best_unconstrained["n_rings"]),
            "radii_ref_ld": best_unconstrained["radii_ref"].tolist(),
            "heights_um": best_unconstrained["heights_um"].tolist(),
            "worst_peak_c_lyot": float(best_unconstrained["worst_peak_c_lyot"]),
            "mean_c_lyot": float(best_unconstrained["mean_c_lyot"]),
            "t_core_1p0": float(best_unconstrained["t_core_1p0"]),
            "t_core_1p5": float(best_unconstrained["t_core_1p5"]),
            "t_core_2p0": float(best_unconstrained["t_core_2p0"]),
            "h_pv_um": float(best_unconstrained["h_pv_um"]),
        },
        "selected_design": {
            "n_rings": int(selected["n_rings"]),
            "radii_ref_ld": rad_sel.tolist(),
            "heights_um": ht_sel.tolist(),
            "sio2_n_at_1p0_1p4_1p65_1p8": [
                float(n_sio2(x)) for x in (1.0, 1.4, 1.65, 1.8)
            ],
            "worst_peak_c_lyot_1d": float(selected["worst_peak_c_lyot"]),
            "worst_peak_c_full_1d": float(selected["worst_peak_c_full"]),
            "mean_c_lyot_1d": float(selected["mean_c_lyot"]),
            "t_core_1p0": float(selected["t_core_1p0"]),
            "t_core_1p5": float(selected["t_core_1p5"]),
            "t_core_2p0": float(selected["t_core_2p0"]),
            "h_pv_um": float(selected["h_pv_um"]),
        },
        "subbands_20": [
            {
                "idx": sb["idx"],
                "lam_lo": sb["lam_lo"],
                "lam_hi": sb["lam_hi"],
                "lam_c": sb["lam_c"],
                "dlam_um": sb["dlam_um"],
                "r_sub": sb["r_sub"],
            }
            for sb in subbands
        ],
        "xval_2d_20_subbands": xval,
        "runtime_s": time.perf_counter() - t0,
    }
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
