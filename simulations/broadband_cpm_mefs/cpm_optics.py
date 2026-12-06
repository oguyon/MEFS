"""Core optical, dual-DM Fresnel, Babinet FPM, and 20-sub-band MEFS engine.

Implements:
1. Fused silica (SiO2) Sellmeier dispersion (Malitson 1965) and 20 constant-R
   sub-bands spanning 1.0 to 1.8 um with 5-point Gauss-Legendre quadrature.
2. Stage-1 exact 1D Babinet-Hankel evaluator with analytical gradients w.r.t.
   ring radii and etch depths, off-axis coherent planet throughput, and exact
   LP passive lower bound (`scipy.optimize.linprog`).
3. 2D Dual-DM Fresnel angular-spectrum + Babinet MFT coronagraph propagator
   with exact reverse-mode adjoint gradients for both star and planet terms.
4. Stage-2 polychromatic Slepian photonic lantern & active photonic chip
   engine (`BroadbandMefsEngine`) with exact intra-sub-band coordinate scaling,
   exact adjoint back-propagation through dual DMs + Fresnel + Babinet FPM,
   Parseval zodi, inclined 60 deg exozodi, and global SNR-optimal solver.
5. Broadband blackbody photometry anchored strictly to HWO catalog values at
   1.65 um.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.fft
from scipy.optimize import linprog, minimize
from scipy.special import j0, j1

# Physical & Reference Constants
LAM_REF_UM = 1.65
LAM_MIN_UM = 1.0
LAM_MAX_UM = 1.8
N_SUBBANDS = 20
N_GL_SUBBAND = 5
R_LYOT_DEFAULT = 0.98
D_TEL_M = 6.0
D_BEAM_MM = 32.0
N_DM_ACT = 32
ETA_SYS = 0.25
ALBEDO_H = 0.22
T_SUN_K = 5778.0

H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
K_BOLTZ = 1.380649e-23

MEFS_APERTURE_RADIUS_LD = 1.5
EXOZODI_ALPHA = -2.34
EXOZODI_R_IN_HZ = 0.02
EXOZODI_R_OUT_HZ = 5.0
EXOZODI_INCL_DEG = 60.0
EXOZODI_PA_DEG = 0.0
DARK_CURRENT_GRID = (0.0, 1.0e-5, 1.0e-4, 1.0e-3)

REPO_SIM_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = (
    REPO_SIM_DIR
    / "hwo_mefs_vs_vvc"
    / "output_r500_ab"
    / "hwo_tier_ab_r500_catalog.json"
)


# -----------------------------------------------------------------------------
# 1. Material Dispersion & Constant-R Sub-Band Grid
# -----------------------------------------------------------------------------
def n_sio2(lam_um: np.ndarray | float) -> np.ndarray | float:
    """Return refractive index of fused silica (SiO2) via Malitson (1965)."""
    l2 = np.asarray(lam_um, dtype=np.float64) ** 2
    n2 = (
        1.0
        + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
        + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
        + 0.8974794 * l2 / (l2 - 9.896161 ** 2)
    )
    res = np.sqrt(n2)
    return float(res) if np.ndim(lam_um) == 0 else res


def k_sio2_rad_per_um(lam_um: np.ndarray | float) -> np.ndarray | float:
    """Return SiO2-air optical phase coefficient 2*pi*(n(lam)-1)/lam [rad/um]."""
    lam = np.asarray(lam_um, dtype=np.float64)
    val = 2.0 * math.pi * (n_sio2(lam) - 1.0) / lam
    return float(val) if np.ndim(lam_um) == 0 else val


def build_subbands(
    lam_min: float = LAM_MIN_UM,
    lam_max: float = LAM_MAX_UM,
    n_sub: int = N_SUBBANDS,
    n_gl: int = N_GL_SUBBAND,
) -> list[dict[str, Any]]:
    """Build constant-R sub-bands across [lam_min, lam_max] with GL nodes."""
    edges = np.geomspace(lam_min, lam_max, n_sub + 1)
    u_gl, w_gl = np.polynomial.legendre.leggauss(n_gl)
    w_norm = 0.5 * w_gl
    subbands: list[dict[str, Any]] = []
    for idx in range(n_sub):
        lam_lo = float(edges[idx])
        lam_hi = float(edges[idx + 1])
        lam_c = math.sqrt(lam_lo * lam_hi)
        dlam = lam_hi - lam_lo
        r_sub = lam_c / dlam
        lam_gl = 0.5 * dlam * u_gl + 0.5 * (lam_lo + lam_hi)
        subbands.append(
            {
                "idx": idx,
                "lam_lo": lam_lo,
                "lam_hi": lam_hi,
                "lam_c": lam_c,
                "dlam_um": dlam,
                "r_sub": r_sub,
                "lam_gl": lam_gl,
                "w_gl": w_norm.copy(),
            }
        )
    return subbands


# -----------------------------------------------------------------------------
# 2. Shared Quadrature & Exozodi Helpers
# -----------------------------------------------------------------------------
def disk_quadrature(
    nr: int,
    na: int,
    radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polar Gauss-Legendre quadrature on a disk (weights sum to 1)."""
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r_nodes = radius * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = 0.5 * w_gl
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    ww = np.broadcast_to(r_wts[:, None] / na, rr.shape)
    return (rr * np.cos(pp)).ravel(), (rr * np.sin(pp)).ravel(), ww.ravel()


def exozodi_disk_quadrature(
    hz_ld: float,
    r_in_hz: float = EXOZODI_R_IN_HZ,
    r_out_hz: float = EXOZODI_R_OUT_HZ,
    alpha: float = EXOZODI_ALPHA,
    incl_deg: float = EXOZODI_INCL_DEG,
    disk_pa_deg: float = EXOZODI_PA_DEG,
    nr: int = 44,
    na: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-polar GL quadrature for an inclined power-law 1-zodi exozodi disk."""
    t_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    t_min = math.log(r_in_hz * hz_ld)
    t_max = math.log(r_out_hz * hz_ld)
    r_nodes = np.exp(0.5 * (t_max - t_min) * t_gl + 0.5 * (t_max + t_min))
    wt = 0.5 * (t_max - t_min) * w_gl
    dphi = 2.0 * math.pi / na
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    wt_2d = np.broadcast_to(wt[:, None] * dphi, rr.shape)

    cos_i = math.cos(math.radians(incl_deg))
    xd = rr * np.cos(pp)
    yd = rr * np.sin(pp) * cos_i
    pa = math.radians(disk_pa_deg)
    xs = (xd * math.cos(pa) - yd * math.sin(pa)).ravel()
    ys = (xd * math.sin(pa) + yd * math.cos(pa)).ravel()
    wt_ez = (wt_2d * (rr ** 2) * ((rr / hz_ld) ** alpha)).ravel()
    return xs, ys, wt_ez


def exozodi_disk_quadrature_3panel(
    hz_ld: float,
    r_in_hz: float = EXOZODI_R_IN_HZ,
    r_out_hz: float = EXOZODI_R_OUT_HZ,
    alpha: float = EXOZODI_ALPHA,
    incl_deg: float = EXOZODI_INCL_DEG,
    disk_pa_deg: float = EXOZODI_PA_DEG,
    r_mid_hz: tuple[float, float] = (0.50, 1.60),
    nr_panels: tuple[int, int, int] = (14, 40, 14),
    na_panels: tuple[int, int, int] = (40, 160, 40),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite 3-panel exozodi quadrature resolving wide HZ annuli cleanly."""
    r0 = r_in_hz * hz_ld
    r1 = r_mid_hz[0] * hz_ld
    r2 = r_mid_hz[1] * hz_ld
    r3 = r_out_hz * hz_ld
    cos_i = math.cos(math.radians(incl_deg))
    pa = math.radians(disk_pa_deg)
    cp, sp = math.cos(pa), math.sin(pa)

    xs_l: list[np.ndarray] = []
    ys_l: list[np.ndarray] = []
    wt_l: list[np.ndarray] = []
    specs = (
        (r0, r1, nr_panels[0], na_panels[0], True),
        (r1, r2, nr_panels[1], na_panels[1], False),
        (r2, r3, nr_panels[2], na_panels[2], True),
    )
    for ra, rb, nr_k, na_k, is_log in specs:
        ug, wg = np.polynomial.legendre.leggauss(nr_k)
        if is_log:
            la, lb = math.log(ra), math.log(rb)
            rn = np.exp(0.5 * (lb - la) * ug + 0.5 * (lb + la))
            wr = 0.5 * (lb - la) * wg * (rn ** 2)
        else:
            rn = 0.5 * (rb - ra) * ug + 0.5 * (rb + ra)
            wr = 0.5 * (rb - ra) * wg * rn
        da = 2.0 * math.pi / na_k
        aa_1d = np.arange(na_k) * da
        rr, aa = np.meshgrid(rn, aa_1d, indexing="ij")
        xd = rr * np.cos(aa)
        yd = rr * np.sin(aa) * cos_i
        xs_l.append((xd * cp - yd * sp).ravel())
        ys_l.append((xd * sp + yd * cp).ravel())
        wt_l.append(
            (np.broadcast_to(wr[:, None] * da, rr.shape) * ((rr / hz_ld) ** alpha)).ravel()
        )
    return np.concatenate(xs_l), np.concatenate(ys_l), np.concatenate(wt_l)


def build_fourier_op(
    x_fp: np.ndarray,
    y_fp: np.ndarray,
    sqrt_dA_fp: np.ndarray,
    u_pup: np.ndarray,
    v_pup: np.ndarray,
    sqrt_w_pup: np.ndarray,
) -> np.ndarray:
    """Weighted pupil-to-focal-plane Fourier operator preserving continuous L2 norm."""
    phase = -1j * math.pi * (
        x_fp[:, None] * u_pup[None, :] + y_fp[:, None] * v_pup[None, :]
    )
    return (math.sqrt(math.pi) / 2.0) * (
        sqrt_dA_fp[:, None] * np.exp(phase) * sqrt_w_pup[None, :]
    )


# -----------------------------------------------------------------------------
# 3. Stage-1 Exact 1D Babinet-Hankel Coronagraph + LP Bound
# -----------------------------------------------------------------------------
def compute_lp_passive_bound(
    lams_um: np.ndarray,
    r_lyot: float = R_LYOT_DEFAULT,
    r_max_ref: float = 2.0,
    s_min: float = 1.0,
    s_max: float = 4.0,
    n_s: int = 61,
    m_bins: int = 60,
) -> dict[str, Any]:
    """Compute exact LP lower bound of any passive radial FPM |M(q)| <= 1."""
    u_l, w_l = np.polynomial.legendre.leggauss(64)
    r_l = 0.5 * r_lyot * (u_l + 1.0)
    wr_l = 0.5 * r_lyot * w_l * r_l
    s_eval = np.linspace(s_min, s_max, n_s)
    h_sci = math.pi * j0(math.pi * np.outer(s_eval, r_l)) * wr_l[None, :]
    i_peak_lyot = (0.5 * math.pi * (r_lyot ** 2)) ** 2
    i_peak_full = (0.5 * math.pi) ** 2
    e_sci_0 = h_sci @ np.ones_like(r_l)
    q_u, q_w = np.polynomial.legendre.leggauss(8)

    rows: list[dict[str, float]] = []
    for lam in np.asarray(lams_um, dtype=np.float64):
        q_max = r_max_ref * (LAM_REF_UM / float(lam))
        edges = np.linspace(0.0, q_max, m_bins + 1)
        b_mat = np.zeros((m_bins, n_s), dtype=np.float64)
        for m in range(m_bins):
            qa, qb = edges[m], edges[m + 1]
            qp = 0.5 * (qb - qa) * q_u + 0.5 * (qb + qa)
            wp = 0.5 * (qb - qa) * q_w
            k_mat = j0(math.pi * np.outer(qp, r_l)) @ h_sci.T
            b_mat[m] = (math.pi * wp * j1(math.pi * qp)) @ k_mat

        c_vec = np.zeros(m_bins + 1, dtype=np.float64)
        c_vec[-1] = 1.0
        a_ub = np.vstack(
            [
                np.hstack([b_mat.T, -np.ones((n_s, 1))]),
                np.hstack([-b_mat.T, -np.ones((n_s, 1))]),
            ]
        )
        b_ub = np.concatenate([-e_sci_0, e_sci_0])
        bounds = [(-2.0, 0.0)] * m_bins + [(0.0, None)]
        res = linprog(c_vec, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        t_opt = float(res.x[-1])
        d_opt = res.x[:-1]
        n_trans = int(np.sum(np.abs(np.diff(d_opt)) > 0.1))
        rows.append(
            {
                "lam_um": float(lam),
                "q_max_local": float(q_max),
                "peak_contrast_lyot_norm": (t_opt ** 2) / i_peak_lyot,
                "peak_contrast_full_norm": (t_opt ** 2) / i_peak_full,
                "n_transitions": n_trans,
            }
        )
    return {
        "r_lyot": float(r_lyot),
        "r_max_ref_ld": float(r_max_ref),
        "s_range_local_ld": [float(s_min), float(s_max)],
        "by_wavelength": rows,
        "worst_peak_lyot_norm": max(r["peak_contrast_lyot_norm"] for r in rows),
        "worst_peak_full_norm": max(r["peak_contrast_full_norm"] for r in rows),
    }


class Stage1HankelEvaluator:
    """Exact 1D Babinet-Hankel evaluator with analytical radii & height grads."""

    def __init__(
        self,
        lams_um: np.ndarray,
        r_lyot: float = R_LYOT_DEFAULT,
        r_max_ref: float = 2.0,
        s_min: float = 1.0,
        s_max: float = 4.0,
        n_s: int = 61,
        n_r_lyot: int = 64,
        n_q_ring: int = 12,
        rho_thru_ref: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5, 2.0),
    ) -> None:
        self.lams = np.asarray(lams_um, dtype=np.float64)
        self.scales = LAM_REF_UM / self.lams
        self.k_sio2 = k_sio2_rad_per_um(self.lams)
        self.r_lyot = float(r_lyot)
        self.r_max_ref = float(r_max_ref)
        self.s_eval = np.linspace(s_min, s_max, n_s)

        u_l, w_l = np.polynomial.legendre.leggauss(n_r_lyot)
        self.r_l = 0.5 * self.r_lyot * (u_l + 1.0)
        self.wr_l = 0.5 * self.r_lyot * w_l * self.r_l
        self.h_sci = (
            math.pi * j0(math.pi * np.outer(self.s_eval, self.r_l)) * self.wr_l[None, :]
        )
        self.i_peak_lyot = (0.5 * math.pi * (self.r_lyot ** 2)) ** 2
        self.i_peak_full = (0.5 * math.pi) ** 2
        self.e_sci_0 = self.h_sci @ np.ones_like(self.r_l)

        self.q_u, self.q_w = np.polynomial.legendre.leggauss(n_q_ring)
        self.rho_thru_ref = tuple(float(x) for x in rho_thru_ref)

        # Precompute exact azimuthal average Airy PSF W_airy(q; rho_loc)
        # for fast coherent off-axis planet core throughput and its gradients.
        # E_f(x,y) = (sqrt(pi)/2) * [2 J1(pi d)/(pi d)], and
        # E_{f,L}(x,y) = (sqrt(pi)/2) * R_L^2 * [2 J1(pi R_L d)/(pi R_L d)].
        # A_p = R_L^2 + sum_m delta_m * int_{q_{m-1}}^{q_m} W_cross(q) * 2*pi*q dq.
        n_q_grid = 256
        q_max_grid = self.r_max_ref * (LAM_REF_UM / float(np.min(self.lams))) + 0.05
        self._q_tab = np.linspace(0.0, q_max_grid, n_q_grid)
        theta_tab = np.linspace(0.0, math.pi, 48, endpoint=False) + 0.5 * math.pi / 48.0
        # 2*J1(z)/z helper
        self._w_cross = np.zeros(
            (len(self.rho_thru_ref), len(self.lams), n_q_grid), dtype=np.float64
        )
        for ir, rho_r in enumerate(self.rho_thru_ref):
            for il, sc in enumerate(self.scales):
                rho_loc = rho_r * sc
                dx = self._q_tab[:, None] * np.cos(theta_tab)[None, :] - rho_loc
                dy = self._q_tab[:, None] * np.sin(theta_tab)[None, :]
                d = np.hypot(dx, dy)
                z1 = math.pi * d
                z2 = math.pi * self.r_lyot * d
                airy1 = np.where(z1 > 1e-10, 2.0 * j1(z1) / np.maximum(z1, 1e-30), 1.0)
                airy2 = np.where(z2 > 1e-10, 2.0 * j1(z2) / np.maximum(z2, 1e-30), 1.0)
                val = (0.25 * math.pi * (self.r_lyot ** 2)) * np.mean(
                    airy1 * airy2, axis=1
                )
                self._w_cross[ir, il] = 2.0 * math.pi * self._q_tab * val

    def _k_sci(self, q_arr: np.ndarray) -> np.ndarray:
        """Compute K(q, s) = pi * int_0^{R_L} J0(pi s r) J0(pi q r) r dr."""
        return j0(math.pi * np.outer(q_arr, self.r_l)) @ self.h_sci.T

    def _decode_params(
        self, params: np.ndarray, n_rings: int, r_max: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map unconstrained vector (u[0..N], h[0..N-1]) to sorted radii and heights."""
        rm = self.r_max_ref if r_max is None else r_max
        u = params[: n_rings + 1]
        h = params[n_rings + 1 :]
        eu = np.exp(u - np.max(u))
        probs = eu / np.sum(eu)
        radii = np.cumsum(rm * probs[:n_rings])
        return radii, h, probs

    def evaluate(
        self,
        radii_ref: np.ndarray,
        heights_um: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate exact 1D Babinet-Hankel star contrast and coherent planet throughput."""
        n_rings = len(radii_ref)
        r_edges = np.concatenate([[0.0], radii_ref])
        exp_kh = np.exp(1j * np.outer(self.k_sio2, heights_um))
        dm = exp_kh - 1.0
        n_l, n_s = len(self.lams), len(self.s_eval)

        qa = r_edges[:-1][None, :] * self.scales[:, None]
        qb = r_edges[1:][None, :] * self.scales[:, None]
        q_pts = (
            0.5 * (qa + qb)[:, :, None]
            + 0.5 * (qb - qa)[:, :, None] * self.q_u[None, None, :]
        )
        w_pts = 0.5 * (qb - qa)[:, :, None] * self.q_w[None, None, :]

        # Science focal plane field
        k_flat = self._k_sci(q_pts.ravel())
        wt_flat = (math.pi * w_pts * j1(math.pi * q_pts)).ravel()
        b_all = (wt_flat[:, None] * k_flat).reshape(n_l, n_rings, len(self.q_u), n_s).sum(
            axis=2
        )
        e_sci = self.e_sci_0[None, :] + np.einsum("lm,lms->ls", dm, b_all)
        c_lyot = (np.abs(e_sci) ** 2) / self.i_peak_lyot
        c_full = (np.abs(e_sci) ** 2) / self.i_peak_full

        # Lyot-plane energy fraction
        j0_flat = j0(math.pi * np.outer(q_pts.ravel(), self.r_l))
        b_lyot = (wt_flat[:, None] * j0_flat).reshape(
            n_l, n_rings, len(self.q_u), len(self.r_l)
        ).sum(axis=2)
        e_lyot = 1.0 + np.einsum("lm,lmr->lr", dm, b_lyot)
        lyot_e = 2.0 * np.sum(self.wr_l[None, :] * (np.abs(e_lyot) ** 2), axis=1)

        # Coherent core planet throughput
        t_core = np.zeros((len(self.rho_thru_ref), n_l), dtype=np.float64)
        for ir in range(len(self.rho_thru_ref)):
            for il in range(n_l):
                w_q = np.interp(q_pts[il], self._q_tab, self._w_cross[ir, il])
                b_p = np.sum(w_pts[il] * w_q, axis=1)
                a_p = (self.r_lyot ** 2) + np.sum(dm[il] * b_p)
                t_core[ir, il] = (abs(a_p) ** 2) / (self.r_lyot ** 2)

        return {
            "radii_ref": radii_ref,
            "heights_um": heights_um,
            "c_lyot": c_lyot,
            "c_full": c_full,
            "peak_c_lyot_per_lam": np.max(c_lyot, axis=1),
            "peak_c_full_per_lam": np.max(c_full, axis=1),
            "mean_c_lyot_per_lam": np.mean(c_lyot, axis=1),
            "worst_peak_c_lyot": float(np.max(c_lyot)),
            "worst_peak_c_full": float(np.max(c_full)),
            "mean_c_lyot": float(np.mean(c_lyot)),
            "lyot_energy_per_lam": lyot_e,
            "t_core": t_core,
        }

    def obj_and_grad(
        self,
        params: np.ndarray,
        n_rings: int,
        p_norm: float = 16.0,
        w_thru: float = 0.0,
        h_reg: float = 0.0,
    ) -> tuple[float, np.ndarray]:
        """Compute smooth-max contrast + coherent planet throughput loss and exact grad."""
        radii, h, probs = self._decode_params(params, n_rings)
        r_edges = np.concatenate([[0.0], radii])
        exp_kh = np.exp(1j * np.outer(self.k_sio2, h))
        dm = exp_kh - 1.0
        jump = np.empty_like(dm)
        jump[:, :-1] = dm[:, :-1] - dm[:, 1:]
        jump[:, -1] = dm[:, -1]

        n_l, n_s = len(self.lams), len(self.s_eval)
        qa = r_edges[:-1][None, :] * self.scales[:, None]
        qb = r_edges[1:][None, :] * self.scales[:, None]
        q_pts = (
            0.5 * (qa + qb)[:, :, None]
            + 0.5 * (qb - qa)[:, :, None] * self.q_u[None, None, :]
        )
        w_pts = 0.5 * (qb - qa)[:, :, None] * self.q_w[None, None, :]

        k_flat = self._k_sci(q_pts.ravel())
        wt_flat = (math.pi * w_pts * j1(math.pi * q_pts)).ravel()
        b_all = (wt_flat[:, None] * k_flat).reshape(n_l, n_rings, len(self.q_u), n_s).sum(
            axis=2
        )
        e_sci = self.e_sci_0[None, :] + np.einsum("lm,lms->ls", dm, b_all)
        d_e_dh = (1j * self.k_sio2[:, None] * exp_kh)[:, :, None] * b_all
        k_b = self._k_sci(qb.ravel()).reshape(n_l, n_rings, n_s)
        d_e_dr = (jump * self.scales[:, None] * math.pi * j1(math.pi * qb))[
            :, :, None
        ] * k_b

        c_mat = (np.abs(e_sci) ** 2) / self.i_peak_lyot
        c_safe = np.maximum(c_mat, 1.0e-18)
        z = p_norm * np.log(c_safe)
        z_max = float(np.max(z))
        ez = np.exp(z - z_max)
        sum_ez = float(np.sum(ez))
        val_c = (z_max + math.log(sum_ez / c_mat.size)) / p_norm

        dval_dc = (ez / sum_ez) / c_safe
        w_e = (2.0 / self.i_peak_lyot) * dval_dc * np.conj(e_sci)
        grad_h = np.real(np.einsum("ls,lms->m", w_e, d_e_dh))
        grad_r = np.real(np.einsum("ls,lms->m", w_e, d_e_dr))

        # Off-axis coherent planet throughput term (prioritize small IWA + high throughput)
        val_t = 0.0
        if w_thru > 0.0:
            rho_wts = np.array([0.25, 0.30, 0.25, 0.15, 0.05], dtype=np.float64)
            rho_wts = rho_wts[: len(self.rho_thru_ref)]
            rho_wts /= np.sum(rho_wts)
            for ir in range(len(self.rho_thru_ref)):
                wt_ir = w_thru * float(rho_wts[ir]) / n_l
                for il in range(n_l):
                    w_q = np.interp(q_pts[il], self._q_tab, self._w_cross[ir, il])
                    b_p = np.sum(w_pts[il] * w_q, axis=1)
                    a_p = (self.r_lyot ** 2) + np.sum(dm[il] * b_p)
                    t_val = max((abs(a_p) ** 2) / (self.r_lyot ** 2), 1.0e-12)
                    val_t -= wt_ir * math.log(t_val)
                    w_a = -wt_ir * 2.0 * np.conj(a_p) / (abs(a_p) ** 2 + 1.0e-12)
                    grad_h += np.real(w_a * (1j * self.k_sio2[il] * exp_kh[il]) * b_p)
                    w_qb = np.interp(qb[il], self._q_tab, self._w_cross[ir, il])
                    grad_r += np.real(w_a * jump[il] * self.scales[il] * w_qb)

        val = val_c + val_t + h_reg * float(np.sum(h ** 2))
        grad_h += 2.0 * h_reg * h

        grad_dr = np.cumsum(grad_r[::-1])[::-1]
        grad_p = np.zeros(n_rings + 1, dtype=np.float64)
        grad_p[:n_rings] = self.r_max_ref * grad_dr
        grad_u = probs * (grad_p - np.sum(probs * grad_p))
        return float(val), np.concatenate([grad_u, grad_h])


# -----------------------------------------------------------------------------
# 4. 2D Dual-DM Fresnel + Babinet MFT Coronagraph Propagator
# -----------------------------------------------------------------------------
class DualDmCpmPropagator:
    """2D angular-spectrum Fresnel + Dual 32x32 DM + Babinet MFT CPM engine."""

    def __init__(
        self,
        radii_ref: np.ndarray,
        heights_um: np.ndarray,
        r_lyot: float = R_LYOT_DEFAULT,
        n_grid: int = 256,
        n_pup: int = 96,
        d_beam_mm: float = D_BEAM_MM,
        n_act: int = N_DM_ACT,
        act_coupling: float = 0.20,
        n_sub_aa: int = 8,
    ) -> None:
        self.radii_ref = np.asarray(radii_ref, dtype=np.float64)
        self.heights_um = np.asarray(heights_um, dtype=np.float64)
        self.r_lyot = float(r_lyot)
        self.n_grid = int(n_grid)
        self.n_pup = int(n_pup)
        self.d_beam_mm = float(d_beam_mm)
        self.n_act = int(n_act)
        self.act_coupling = float(act_coupling)

        self.dx_pup = 2.0 / self.n_pup
        self.coords = (
            np.arange(self.n_grid, dtype=np.float64) - 0.5 * (self.n_grid - 1)
        ) * self.dx_pup
        self.uu, self.vv = np.meshgrid(self.coords, self.coords, indexing="ij")
        self.rr = np.hypot(self.uu, self.vv)

        self.p_ent = self._aa_disk(1.0, n_sub_aa)
        self.l_stop = self._aa_disk(self.r_lyot, n_sub_aa)
        self.ent_mask = self.p_ent > 0.0
        self.lyot_mask = self.l_stop > 0.0

        self.u_ent = self.uu[self.ent_mask]
        self.v_ent = self.vv[self.ent_mask]
        self.p_ent_vals = self.p_ent[self.ent_mask]
        self.w_pix = (self.dx_pup ** 2) / math.pi
        self.w_ent = self.w_pix * self.p_ent_vals
        self.w_ent_parseval = self.w_pix * (self.p_ent_vals ** 2)
        self.sqrt_w_ent = np.sqrt(self.w_ent)
        self.sum_p_ent2 = float(np.sum(self.p_ent ** 2))
        self.sum_l_stop2 = float(np.sum(self.l_stop ** 2))

        self.u_lyot = self.uu[self.lyot_mask]
        self.v_lyot = self.vv[self.lyot_mask]
        self.l_stop_vals = self.l_stop[self.lyot_mask]
        self.w_lyot = self.w_pix * self.l_stop_vals
        self.sqrt_w_lyot = np.sqrt(self.w_lyot)

        # Unocculted focal peak normalization (consistent with 1D Hankel)
        self.i_peak_lyot = (float(np.sum(self.l_stop)) * (self.dx_pup ** 2) / 2.0) ** 2
        self.i_peak_full = (float(np.sum(self.p_ent)) * (self.dx_pup ** 2) / 2.0) ** 2

        # Fresnel frequency grid in physical meters
        self.dx_m = (self.d_beam_mm * 1.0e-3) / self.n_pup
        f1d = scipy.fft.fftfreq(self.n_grid, d=self.dx_m)
        self.f2_grid = f1d[:, None] ** 2 + f1d[None, :] ** 2

        # 32x32 separable Gaussian influence function matrix
        pitch = 2.0 / self.n_act
        act_c = (np.arange(self.n_act, dtype=np.float64) - 0.5 * (self.n_act - 1)) * pitch
        sig = pitch / math.sqrt(2.0 * math.log(1.0 / self.act_coupling))
        g_dm = np.exp(-0.5 * ((self.coords[:, None] - act_c[None, :]) / sig) ** 2)
        g_dm /= float(np.max(np.sum(g_dm, axis=1)))
        self.g_dm = g_dm

        # Precompute subpixel grid for antialiased Babinet FPM construction
        offs = (np.arange(8, dtype=np.float64) + 0.5) / 8.0 - 0.5
        self._ox_fpm, self._oy_fpm = np.meshgrid(offs, offs, indexing="ij")
        self._fpm_cache: dict[float, tuple[np.ndarray, np.ndarray, float]] = {}

    def _aa_disk(self, rad: float, n_sub: int) -> np.ndarray:
        """Build antialiased circular disk mask on the 2D pupil grid."""
        mask = np.zeros_like(self.rr)
        mask[self.rr <= rad - self.dx_pup] = 1.0
        bi, bj = np.where((self.rr > rad - self.dx_pup) & (self.rr < rad + self.dx_pup))
        offs = (np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub - 0.5
        ox, oy = np.meshgrid(offs, offs, indexing="ij")
        uc = self.uu[bi, bj][:, None] + ox.ravel()[None, :] * self.dx_pup
        vc = self.vv[bi, bj][:, None] + oy.ravel()[None, :] * self.dx_pup
        mask[bi, bj] = np.mean((uc ** 2 + vc ** 2) <= (rad ** 2), axis=1)
        return mask

    def dm_surface_um(self, act_grid: np.ndarray) -> np.ndarray:
        """Map 32x32 actuator heights [um] to 2D DM surface [um]."""
        return self.g_dm @ act_grid @ self.g_dm.T

    def fresnel_kernel(self, z_m: float, lam_um: float) -> np.ndarray:
        """Return 2D angular-spectrum Fresnel transfer function H(fx, fy; z, lam)."""
        if abs(z_m) < 1.0e-14:
            return np.ones_like(self.f2_grid, dtype=np.complex128)
        lam_m = lam_um * 1.0e-6
        return np.exp(-1j * math.pi * lam_m * z_m * self.f2_grid)

    def get_fpm_operator(
        self, lam_um: float
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return cached (M_fwd, delta_M_2d, norm_mft) at wavelength lam_um."""
        key = round(float(lam_um), 9)
        if key in self._fpm_cache:
            return self._fpm_cache[key]

        sc = LAM_REF_UM / float(lam_um)
        k_s = k_sio2_rad_per_um(float(lam_um))
        r_max_loc = float(self.radii_ref[-1]) * sc
        r_box = r_max_loc + 0.06 * sc
        n_fpm = max(128, int(math.ceil(2.0 * r_box / 0.032)))
        if n_fpm % 2 == 1:
            n_fpm += 1
        dxf = 2.0 * r_box / n_fpm
        xf = (np.arange(n_fpm, dtype=np.float64) - 0.5 * (n_fpm - 1)) * dxf
        re_loc = np.concatenate([[0.0], self.radii_ref * sc])
        dm_vals = np.exp(1j * k_s * self.heights_um) - 1.0

        # Vectorized radial subpixel averaging on the FPM grid
        rc = np.hypot(
            xf[:, None, None, None] + self._ox_fpm[None, None, :, :] * dxf,
            xf[None, :, None, None] + self._oy_fpm[None, None, :, :] * dxf,
        )
        dm_2d = np.zeros((n_fpm, n_fpm), dtype=np.complex128)
        for m in range(len(self.radii_ref)):
            frac = np.mean((rc >= re_loc[m]) & (rc < re_loc[m + 1]), axis=(2, 3))
            if np.any(frac > 0.0):
                dm_2d += frac * dm_vals[m]

        m_fwd = np.exp(-1j * math.pi * np.outer(xf, self.coords))
        norm_mft = (self.dx_pup ** 2 / 2.0) * (dxf ** 2 / 2.0)
        res = (m_fwd, dm_2d, norm_mft)
        self._fpm_cache[key] = res
        return res

    def propagate_to_lyot(
        self,
        e_ent_2d: np.ndarray,
        lam_um: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
    ) -> tuple[np.ndarray, float]:
        """Propagate 2D entrance field through DM1, DM2, FPM, and Lyot stop."""
        k_dm = 4.0 * math.pi / float(lam_um)
        ph1 = np.exp(1j * k_dm * self.dm_surface_um(a1_um))
        ph2 = np.exp(1j * k_dm * self.dm_surface_um(a2_um))

        h1 = self.fresnel_kernel(z1_m, lam_um)
        h12 = self.fresnel_kernel(z2_m - z1_m, lam_um)
        h2b = self.fresnel_kernel(-z2_m, lam_um)

        e1_pre = scipy.fft.ifft2(scipy.fft.fft2(e_ent_2d) * h1)
        e1_post = e1_pre * ph1
        e2_pre = scipy.fft.ifft2(scipy.fft.fft2(e1_post) * h12)
        e2_post = e2_pre * ph2
        e_pup = scipy.fft.ifft2(scipy.fft.fft2(e2_post) * h2b)

        # Wraparound energy diagnostic near FFT box boundary
        edge_thr = 0.90 * float(np.max(np.abs(self.coords)))
        wrap_mask = (np.abs(self.uu) > edge_thr) | (np.abs(self.vv) > edge_thr)
        wrap_frac = float(np.sum(np.abs(e_pup[wrap_mask]) ** 2)) / max(
            float(np.sum(np.abs(e_ent_2d) ** 2)), 1.0e-30
        )

        m_fwd, dm_2d, norm_mft = self.get_fpm_operator(lam_um)
        e_fpm = m_fwd @ e_pup @ m_fwd.T
        e_lyot = self.l_stop * (
            e_pup + norm_mft * (m_fwd.conj().T @ (dm_2d * e_fpm) @ m_fwd.conj())
        )
        return e_lyot, wrap_frac

    def propagate_to_focal_grid(
        self,
        e_lyot_2d: np.ndarray,
        x_fp_loc: np.ndarray,
        y_fp_loc: np.ndarray,
    ) -> np.ndarray:
        """Propagate 2D Lyot field to separable focal-plane coordinates (x_fp_loc, y_fp_loc)."""
        mx = np.exp(-1j * math.pi * np.outer(x_fp_loc, self.coords))
        my = np.exp(-1j * math.pi * np.outer(y_fp_loc, self.coords))
        return (self.dx_pup ** 2 / 2.0) * (mx @ e_lyot_2d @ my.T)

    def make_dm_loss_fn(
        self,
        lams_um: np.ndarray,
        rho_ref: float,
        z1_m: float,
        z2_m: float,
        beta_thru: float = 2.0,
        reg_stroke: float = 1.0e-6,
        n_dh: int = 44,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        geom_thru: bool = False,
    ):
        """Build broadband DM optimization loss+grad over 3 l_sub/D DH + planet thru."""
        lams = np.asarray(lams_um, dtype=np.float64)
        dh_r = ap_radius + 0.05
        dx_dh = 2.0 * dh_r / n_dh
        xdh0 = (np.arange(n_dh, dtype=np.float64) - 0.5 * (n_dh - 1)) * dx_dh
        xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
        dh_mask = (xxd ** 2 + yyd ** 2) <= (ap_radius ** 2)
        n_dh_pts = int(np.sum(dh_mask))

        # Precompute operators at each wavelength
        # Note: for sub-band centered at lam_i, dark hole is 3 l_sub/D centered at
        # x_c = rho_ref * (1.65 / lam_i) in local lambda/D!
        ops: list[dict[str, Any]] = []
        e_star0 = self.p_ent.astype(np.complex128)
        for lam_i in lams:
            sc = LAM_REF_UM / float(lam_i)
            xc = rho_ref * sc
            m_fwd, dm_2d, norm_mft = self.get_fpm_operator(float(lam_i))
            xd_i = xc + xdh0
            yd_i = xdh0
            mx = np.exp(-1j * math.pi * np.outer(xd_i, self.coords))
            my = np.exp(-1j * math.pi * np.outer(yd_i, self.coords))
            e_pl0 = self.p_ent * np.exp(1j * math.pi * xc * self.uu)
            ops.append(
                {
                    "lam": float(lam_i),
                    "k_dm": 4.0 * math.pi / float(lam_i),
                    "h1": self.fresnel_kernel(z1_m, float(lam_i)),
                    "h12": self.fresnel_kernel(z2_m - z1_m, float(lam_i)),
                    "h2b": self.fresnel_kernel(-z2_m, float(lam_i)),
                    "m_fwd": m_fwd,
                    "dm_2d": dm_2d,
                    "norm_mft": norm_mft,
                    "mx": mx,
                    "my": my,
                    "e_pl0": e_pl0,
                }
            )

        # Parseval: int |E_fp|^2 dx dy = sum |E_p|^2 * dx_pup^2.
        e_pup_tot = float(np.sum(self.p_ent ** 2)) * (self.dx_pup ** 2)
        dA_dh = dx_dh ** 2

        def loss_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
            """Evaluate loss and exact reverse-mode adjoint gradient."""
            n2 = self.n_act * self.n_act
            a1 = x_vec[:n2].reshape(self.n_act, self.n_act)
            a2 = x_vec[n2:].reshape(self.n_act, self.n_act)
            s1 = self.dm_surface_um(a1)
            s2 = self.dm_surface_um(a2)

            c_means = np.empty(len(ops), dtype=np.float64)
            t_vals = np.empty(len(ops), dtype=np.float64)
            g_s1_c = np.zeros_like(s1)
            g_s2_c = np.zeros_like(s2)
            g_s1_t = np.zeros_like(s1)
            g_s2_t = np.zeros_like(s2)

            # Accumulate star and planet sensitivities per wavelength
            g_s1_list = []
            g_s2_list = []
            gt_s1_list = []
            gt_s2_list = []

            for il, op in enumerate(ops):
                k_dm = op["k_dm"]
                ph1 = np.exp(1j * k_dm * s1)
                ph2 = np.exp(1j * k_dm * s2)
                h1, h12, h2b = op["h1"], op["h12"], op["h2b"]
                m_fwd, dm_2d, norm_mft = op["m_fwd"], op["dm_2d"], op["norm_mft"]
                mx, my = op["mx"], op["my"]

                # Forward + Adjoint helper for any entrance field
                def _fwd_adj(e_in: np.ndarray, scale_out: float, is_mean: bool):
                    e1_pre = scipy.fft.ifft2(scipy.fft.fft2(e_in) * h1)
                    e1_post = e1_pre * ph1
                    e2_pre = scipy.fft.ifft2(scipy.fft.fft2(e1_post) * h12)
                    e2_post = e2_pre * ph2
                    e_pup = scipy.fft.ifft2(scipy.fft.fft2(e2_post) * h2b)
                    e_fpm = m_fwd @ e_pup @ m_fwd.T
                    e_lyot = self.l_stop * (
                        e_pup
                        + norm_mft * (m_fwd.conj().T @ (dm_2d * e_fpm) @ m_fwd.conj())
                    )
                    e_dh = (self.dx_pup ** 2 / 2.0) * (mx @ e_lyot @ my.T)
                    vals = np.abs(e_dh[dh_mask]) ** 2
                    metric = float(np.mean(vals) if is_mean else np.sum(vals)) * scale_out

                    adj_dh = np.zeros_like(e_dh)
                    fac = (2.0 * scale_out / n_dh_pts) if is_mean else (2.0 * scale_out)
                    adj_dh[dh_mask] = fac * e_dh[dh_mask]
                    adj_lyot = (self.dx_pup ** 2 / 2.0) * (mx.conj().T @ adj_dh @ my.conj())
                    adj_pre_l = self.l_stop * adj_lyot
                    adj_fpm = m_fwd @ adj_pre_l @ m_fwd.T
                    adj_pup = adj_pre_l + norm_mft * (
                        m_fwd.conj().T @ (np.conj(dm_2d) * adj_fpm) @ m_fwd.conj()
                    )
                    adj_e2_post = scipy.fft.ifft2(scipy.fft.fft2(adj_pup) * np.conj(h2b))
                    gs2 = np.real(np.conj(adj_e2_post) * (1j * k_dm * e2_post))
                    adj_e2_pre = adj_e2_post * np.conj(ph2)
                    adj_e1_post = scipy.fft.ifft2(scipy.fft.fft2(adj_e2_pre) * np.conj(h12))
                    gs1 = np.real(np.conj(adj_e1_post) * (1j * k_dm * e1_post))
                    return metric, gs1, gs2

                c_i, gs1_c, gs2_c = _fwd_adj(e_star0, 1.0 / self.i_peak_lyot, True)
                t_i, gs1_t, gs2_t = _fwd_adj(op["e_pl0"], dA_dh / e_pup_tot, False)
                c_means[il] = c_i
                t_vals[il] = t_i
                g_s1_list.append(gs1_c)
                g_s2_list.append(gs2_c)
                gt_s1_list.append(gs1_t)
                gt_s2_list.append(gs2_t)

            bar_c = float(np.mean(c_means))
            w_c = 1.0 / (len(ops) * bar_c)
            if geom_thru:
                t_safe = np.maximum(t_vals, 1.0e-12)
                thru_term = -beta_thru * float(np.mean(np.log(t_safe)))
                for il in range(len(ops)):
                    w_t_il = -beta_thru / (len(ops) * float(t_safe[il]))
                    g_s1_c += w_c * g_s1_list[il] + w_t_il * gt_s1_list[il]
                    g_s2_c += w_c * g_s2_list[il] + w_t_il * gt_s2_list[il]
            else:
                bar_t = max(float(np.mean(t_vals)), 1.0e-12)
                thru_term = -beta_thru * math.log(bar_t)
                w_t = -beta_thru / (len(ops) * bar_t)
                for il in range(len(ops)):
                    g_s1_c += w_c * g_s1_list[il] + w_t * gt_s1_list[il]
                    g_s2_c += w_c * g_s2_list[il] + w_t * gt_s2_list[il]

            reg_val = reg_stroke * float(np.mean(a1 ** 2) + np.mean(a2 ** 2))
            loss = math.log(bar_c) + thru_term + reg_val
            g_a1 = self.g_dm.T @ g_s1_c @ self.g_dm + (2.0 * reg_stroke / n2) * a1
            g_a2 = self.g_dm.T @ g_s2_c @ self.g_dm + (2.0 * reg_stroke / n2) * a2
            return float(loss), np.concatenate([g_a1.ravel(), g_a2.ravel()])

        return loss_and_grad

    def evaluate_dh_and_planet(
        self,
        lams_um: np.ndarray,
        rho_ref: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
        n_dh: int = 44,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
    ) -> dict[str, Any]:
        """Evaluate mean/peak dark-hole contrast, planet throughput, and wraparound."""
        lams = np.asarray(lams_um, dtype=np.float64)
        dh_r = ap_radius + 0.05
        dx_dh = 2.0 * dh_r / n_dh
        xdh0 = (np.arange(n_dh, dtype=np.float64) - 0.5 * (n_dh - 1)) * dx_dh
        xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
        dh_mask = (xxd ** 2 + yyd ** 2) <= (ap_radius ** 2)
        e_pup_tot = float(np.sum(self.p_ent ** 2)) * (self.dx_pup ** 2)
        dA_dh = dx_dh ** 2

        mean_c = np.empty(len(lams), dtype=np.float64)
        peak_c = np.empty(len(lams), dtype=np.float64)
        eta_p_ap = np.empty(len(lams), dtype=np.float64)
        eta_p_tot = np.empty(len(lams), dtype=np.float64)
        max_wrap = 0.0
        e_star0 = self.p_ent.astype(np.complex128)

        for il, lam_i in enumerate(lams):
            sc = LAM_REF_UM / float(lam_i)
            xc = rho_ref * sc
            e_ls, w1 = self.propagate_to_lyot(
                e_star0, float(lam_i), a1_um, a2_um, z1_m, z2_m
            )
            e_dh_s = self.propagate_to_focal_grid(e_ls, xc + xdh0, xdh0)
            c_dh = (np.abs(e_dh_s[dh_mask]) ** 2) / self.i_peak_lyot
            mean_c[il] = float(np.mean(c_dh))
            peak_c[il] = float(np.max(c_dh))

            e_pl0 = self.p_ent * np.exp(1j * math.pi * xc * self.uu)
            e_lp, w2 = self.propagate_to_lyot(
                e_pl0, float(lam_i), a1_um, a2_um, z1_m, z2_m
            )
            e_dh_p = self.propagate_to_focal_grid(e_lp, xc + xdh0, xdh0)
            eta_p_ap[il] = float(np.sum(np.abs(e_dh_p[dh_mask]) ** 2)) * dA_dh / e_pup_tot
            eta_p_tot[il] = float(np.sum(np.abs(e_lp) ** 2)) / self.sum_p_ent2
            max_wrap = max(max_wrap, w1, w2)

        return {
            "lams_um": lams,
            "mean_c_per_lam": mean_c,
            "peak_c_per_lam": peak_c,
            "eta_p_ap_per_lam": eta_p_ap,
            "eta_p_tot_per_lam": eta_p_tot,
            "mean_contrast": float(np.mean(mean_c)),
            "worst_peak_contrast": float(np.max(peak_c)),
            "mean_eta_p_ap": float(np.mean(eta_p_ap)),
            "min_eta_p_ap": float(np.min(eta_p_ap)),
            "mean_eta_p_tot": float(np.mean(eta_p_tot)),
            "max_wrap_frac": float(max_wrap),
        }

    def backprop_slepian_modes(
        self,
        q_k: np.ndarray,
        dx_ap: np.ndarray,
        dy_ap: np.ndarray,
        sqrt_dA_ap: np.ndarray,
        lam_um: float,
        lam_c_um: float,
        rho_ref: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
    ) -> np.ndarray:
        """Back-propagate K Slepian aperture modes through DM+Fresnel+FPM to entrance pupil.

        Includes the exact (lam_c / lam_um) Jacobian for wavelength-scaled 3 l_sub/D
        aperture integration and captures all Fresnel + off-axis DM beam walk.
        Returns G_pup of shape (N_ent_active, K) satisfying continuous inner product
        <E_in, G_pup[:, k]>_{w_ent} == <Q_K[:, k], E_fp_sub(lam_um)>.
        """
        n_k = q_k.shape[1]
        sc_ref = LAM_REF_UM / float(lam_um)
        sc_sub = float(lam_c_um) / float(lam_um)
        xp_loc = rho_ref * sc_ref
        x_ap = xp_loc + sc_sub * dx_ap
        y_ap = sc_sub * dy_ap

        # Forward focal operator F_ap maps sqrt(w_lyot)*E_lyot -> sqrt(dA_ap_c)*E_fp:
        # E_fp(x,y) = (sqrt(pi)/2) * sum_l w_lyot * E_lyot * exp(-i pi (x u_l + y v_l))
        # Inner product <Q_K, sqrt(dA_ap_loc) * E_fp> = sc_sub * <Q_K, sqrt(dA_ap_c) * E_fp>.
        # Using F_ap^H Q_K on active Lyot pixels:
        wt_q = (
            sc_sub * (math.sqrt(math.pi) / 2.0) * sqrt_dA_ap[:, None] * q_k
        )  # (N_ap, K)
        # Batched MFT from (x_ap, y_ap) to (u_lyot, v_lyot): (N_lyot, K)
        g_lyot_a = np.empty((len(self.u_lyot), n_k), dtype=np.complex128)
        for i0 in range(0, len(self.u_lyot), 1024):
            uc = self.u_lyot[i0 : i0 + 1024]
            vc = self.v_lyot[i0 : i0 + 1024]
            ph = 1j * math.pi * (uc[:, None] * x_ap[None, :] + vc[:, None] * y_ap[None, :])
            g_lyot_a[i0 : i0 + 1024] = np.exp(ph) @ wt_q

        # Forward was: e_lyot = L_stop * FPM(e_pup), and F_ap maps w_pix * e_lyot
        # to focal plane. Adjoint of (L_stop * ...) applies L_stop once more.
        g_grid = np.zeros((n_k, self.n_grid, self.n_grid), dtype=np.complex128)
        g_grid[:, self.lyot_mask] = (
            self.w_pix * self.l_stop_vals[:, None] * g_lyot_a
        ).T

        m_fwd, dm_2d, norm_mft = self.get_fpm_operator(float(lam_um))
        k_dm = 4.0 * math.pi / float(lam_um)
        ph1_c = np.exp(-1j * k_dm * self.dm_surface_um(a1_um))
        ph2_c = np.exp(-1j * k_dm * self.dm_surface_um(a2_um))
        h1_c = np.conj(self.fresnel_kernel(z1_m, float(lam_um)))
        h12_c = np.conj(self.fresnel_kernel(z2_m - z1_m, float(lam_um)))
        h2b_c = np.conj(self.fresnel_kernel(-z2_m, float(lam_um)))

        # Batched adjoint Babinet MFT across all K modes via fast BLAS matmul:
        # Forward: E_fpm = M_fwd @ E @ M_fwd.T; dE = M_fwd.conj().T @ (dm * E_fpm) @ M_fwd.conj()
        adj_fpm = (m_fwd @ g_grid) @ m_fwd.T
        adj_dm = dm_2d.conj()[None, :, :] * adj_fpm
        adj_pup = g_grid + norm_mft * ((m_fwd.conj().T @ adj_dm) @ m_fwd.conj())

        # Batched adjoint Fresnel + DMs
        e2_post_adj = scipy.fft.ifft2(
            scipy.fft.fft2(adj_pup, axes=(-2, -1)) * h2b_c[None, :, :],
            axes=(-2, -1),
            overwrite_x=True,
        )
        e2_pre_adj = e2_post_adj * ph2_c[None, :, :]
        e1_post_adj = scipy.fft.ifft2(
            scipy.fft.fft2(e2_pre_adj, axes=(-2, -1)) * h12_c[None, :, :],
            axes=(-2, -1),
            overwrite_x=True,
        )
        e1_pre_adj = e1_post_adj * ph1_c[None, :, :]
        e0_adj = scipy.fft.ifft2(
            scipy.fft.fft2(e1_pre_adj, axes=(-2, -1)) * h1_c[None, :, :],
            axes=(-2, -1),
            overwrite_x=True,
        )

        # Extract G_pup such that <w_ent * g_pup, E_ent_raw> == <e0_adj, p_ent * E_ent_raw>
        g_pup = (1.0 / self.w_pix) * e0_adj[:, self.ent_mask].T
        return g_pup


# -----------------------------------------------------------------------------
# 5. Stage-2 Polychromatic Slepian Lantern & Chip Engine
# -----------------------------------------------------------------------------
class BroadbandMefsEngine:
    """20-sub-band polychromatic Slepian lantern + active photonic chip engine."""

    def __init__(
        self,
        propagator: DualDmCpmPropagator,
        ap_nr: int = 24,
        ap_na: int = 64,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        slepian_thresh: float = 1.0e-14,
    ) -> None:
        self.prop = propagator
        self.ap_radius = float(ap_radius)
        self.slepian_thresh = float(slepian_thresh)

        self.dx_ap, self.dy_ap, w_ap_unit = disk_quadrature(
            ap_nr, ap_na, radius=self.ap_radius
        )
        self.dA_ap = (math.pi * (self.ap_radius ** 2)) * w_ap_unit
        self.sqrt_dA_ap = np.sqrt(self.dA_ap)

        # Origin-centered Slepian basis on the Lyot stop pupil
        self.F0 = build_fourier_op(
            self.dx_ap,
            self.dy_ap,
            self.sqrt_dA_ap,
            self.prop.u_lyot,
            self.prop.v_lyot,
            self.prop.sqrt_w_lyot,
        )
        u_sl, s_sl, _ = np.linalg.svd(self.F0, full_matrices=False)
        self.S_sl = s_sl
        self.K = int(np.sum((s_sl ** 2) >= slepian_thresh))
        self.Q_K = u_sl[:, : self.K]

    def build_subband_scene(
        self,
        subband: dict[str, Any],
        rho_ref: float,
        r_star_ref: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
        disk_pa_deg: float = EXOZODI_PA_DEG,
        incl_deg: float = EXOZODI_INCL_DEG,
        ez_nr: int = 40,
        ez_na: int = 64,
    ) -> dict[str, Any]:
        """Build 5-node GL polychromatic Slepian scene matrices in one sub-band."""
        lam_c = float(subband["lam_c"])
        lam_gl = subband["lam_gl"]
        w_gl = subband["w_gl"]
        n_gl = len(lam_gl)

        u_e = self.prop.u_ent
        v_e = self.prop.v_ent
        w_e = self.prop.w_ent

        e_p_list = np.empty((n_gl, self.K), dtype=np.complex128)
        c_star_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)
        c_zodi_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)
        c_ez_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)

        # Use finer stellar disk quadrature for large resolved stars (Alpha Cen)
        st_nr, st_na = (8, 24) if r_star_ref > 0.025 else (6, 16)
        xs_s0, ys_s0, w_s0 = disk_quadrature(st_nr, st_na, radius=1.0)
        sqrt_ws = np.sqrt(w_s0)

        for j, lam_j in enumerate(lam_gl):
            lam_f = float(lam_j)
            sc_ref = LAM_REF_UM / lam_f
            rho_loc = rho_ref * sc_ref
            r_star_loc = r_star_ref * sc_ref

            g_pup = self.prop.backprop_slepian_modes(
                self.Q_K,
                self.dx_ap,
                self.dy_ap,
                self.sqrt_dA_ap,
                lam_f,
                lam_c,
                rho_ref,
                a1_um,
                a2_um,
                z1_m,
                z2_m,
            )  # (N_ent, K)
            gw = g_pup.conj().T * w_e[None, :]  # (K, N_ent)

            # Planet field vector e_p(lam_j) in C^K via exact self-adjointness
            e_p_list[j] = gw @ np.exp(1j * math.pi * rho_loc * u_e)

            # Resolved stellar disk covariance C_star(lam_j)
            if r_star_loc > 0.0:
                xs_s = r_star_loc * xs_s0
                ys_s = r_star_loc * ys_s0
                ph_s = 1j * math.pi * (
                    u_e[:, None] * xs_s[None, :] + v_e[:, None] * ys_s[None, :]
                )
                s_mat = gw @ (np.exp(ph_s) * sqrt_ws[None, :])
            else:
                s_mat = (gw @ np.ones(len(u_e), dtype=np.complex128))[:, None]
            cs = s_mat @ s_mat.conj().T
            c_star_list[j] = 0.5 * (cs + cs.conj().T)

            # Exact Parseval zodi covariance C_zodi(lam_j)
            cz = (4.0 / math.pi) * (
                g_pup.conj().T @ (self.prop.w_ent_parseval[:, None] * g_pup)
            )
            c_zodi_list[j] = 0.5 * (cz + cz.conj().T)

            # Exact inclined 1-zodi exozodi covariance C_ez(lam_j)
            if rho_loc > 4.2:
                xs_ez, ys_ez, wt_ez = exozodi_disk_quadrature_3panel(
                    hz_ld=rho_loc,
                    incl_deg=incl_deg,
                    disk_pa_deg=disk_pa_deg,
                )
            else:
                xs_ez, ys_ez, wt_ez = exozodi_disk_quadrature(
                    hz_ld=rho_loc,
                    incl_deg=incl_deg,
                    disk_pa_deg=disk_pa_deg,
                    nr=ez_nr,
                    na=ez_na,
                )
            e_ez = np.empty((self.K, len(xs_ez)), dtype=np.complex128)
            for i0 in range(0, len(xs_ez), 1024):
                xc = xs_ez[i0 : i0 + 1024]
                yc = ys_ez[i0 : i0 + 1024]
                ph_ez = 1j * math.pi * (
                    u_e[:, None] * xc[None, :] + v_e[:, None] * yc[None, :]
                )
                e_ez[:, i0 : i0 + 1024] = gw @ np.exp(ph_ez)
            cez = (e_ez * wt_ez[None, :]) @ e_ez.conj().T
            c_ez_list[j] = 0.5 * (cez + cez.conj().T)

        return {
            "sub_idx": int(subband["idx"]),
            "lam_c": lam_c,
            "dlam_um": float(subband["dlam_um"]),
            "lam_gl": lam_gl,
            "w_gl": w_gl,
            "rho_ref": float(rho_ref),
            "r_star_ref": float(r_star_ref),
            "e_p_gl": e_p_list,
            "C_star_gl": c_star_list,
            "C_zodi_gl": c_zodi_list,
            "C_ez_gl": c_ez_list,
        }


# -----------------------------------------------------------------------------
# 6. Broadband Photometry & Polychromatic Chip Solvers
# -----------------------------------------------------------------------------
def _planck_b_lam(lam_um: np.ndarray | float, teff_k: float) -> np.ndarray | float:
    """Compute relative spectral radiance B_lambda(lam, T) up to constant factor."""
    lam_m = np.asarray(lam_um, dtype=np.float64) * 1.0e-6
    x = np.minimum((H_PLANCK * C_LIGHT) / (lam_m * K_BOLTZ * teff_k), 700.0)
    val = 1.0 / ((lam_m ** 5) * np.expm1(x))
    return float(val) if np.ndim(lam_um) == 0 else val


def broadband_target_rates(
    target: dict[str, Any],
    lam_um: np.ndarray | float,
    r_spec: float = 500.0,
) -> dict[str, np.ndarray | float]:
    """Compute broadband (f_star, f_p, i_zodi, i_ez3z) [e-/s] at lam_um and R.

    Anchored strictly to the catalog 1.65 um R=500 rates via Planck blackbody
    scaling for the star (st_teff) and solar-blackbody zodi (5778 K), plus
    geometric solid-angle scaling (lam / 1.65)^2 for sky surface brightness
    per (lam / D)^2!
    """
    lam = np.asarray(lam_um, dtype=np.float64)
    teff = float(target["st_teff"])
    r_scale = 500.0 / float(r_spec)

    # Photon rate per spectral bin of fixed R scales as:
    # Phi_bin(lam) ~ F_lam(lam) * (lam/R) * (lam / (h*c)) ~ B_lam(lam, T) * lam^2.
    # Ratio relative to lam_ref = 1.65 um:
    b_star_ratio = (_planck_b_lam(lam, teff) * (lam ** 2)) / (
        _planck_b_lam(LAM_REF_UM, teff) * (LAM_REF_UM ** 2)
    )
    b_sun_ratio = (_planck_b_lam(lam, T_SUN_K) * (lam ** 2)) / (
        _planck_b_lam(LAM_REF_UM, T_SUN_K) * (LAM_REF_UM ** 2)
    )
    # Sky solid angle of 1 (lam/D)^2 scales as (lam / 1.65)^2
    omega_ratio = (lam / LAM_REF_UM) ** 2

    f_star = float(target["f_star_eps"]) * r_scale * b_star_ratio
    f_p = float(target["f_planet_eps"]) * r_scale * b_star_ratio
    i_zodi = float(target["i_zodi_ld2_eps"]) * r_scale * b_sun_ratio * omega_ratio
    i_ez3z = float(target["i_ez3z_ld2_eps"]) * r_scale * b_star_ratio * omega_ratio
    return {
        "f_star": f_star,
        "f_p": f_p,
        "i_zodi": i_zodi,
        "i_ez3z": i_ez3z,
    }


def eval_polychromatic_mode_metrics(
    w: np.ndarray,
    scene: dict[str, Any],
    rates_gl: dict[str, np.ndarray],
    dark: float,
    k_modes: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact GL-quadrature polychromatic rates, contrast, and SNR^2."""
    k_use = len(w) if k_modes is None else min(len(w), int(k_modes))
    w_u = w[:k_use]
    w_gl = scene["w_gl"]
    e_p = scene["e_p_gl"][:, :k_use]
    c_s = scene["C_star_gl"][:, :k_use, :k_use]
    c_z = scene["C_zodi_gl"][:, :k_use, :k_use]
    c_e = scene["C_ez_gl"][:, :k_use, :k_use]

    eta_p_gl = np.abs(e_p @ w_u.conj()) ** 2
    eta_s_gl = np.real(np.einsum("i,gij,j->g", w_u.conj(), c_s, w_u))
    om_z_gl = np.real(np.einsum("i,gij,j->g", w_u.conj(), c_z, w_u))
    om_e_gl = np.real(np.einsum("i,gij,j->g", w_u.conj(), c_e, w_u))

    f_star = np.asarray(rates_gl["f_star"], dtype=np.float64)
    f_p = np.asarray(rates_gl["f_p"], dtype=np.float64)
    i_zodi = np.asarray(rates_gl["i_zodi"], dtype=np.float64)
    i_ez3z = np.asarray(rates_gl["i_ez3z"], dtype=np.float64)

    p_rate = float(np.sum(w_gl * f_p * eta_p_gl))
    s_rate = float(np.sum(w_gl * f_star * eta_s_gl))
    z_rate = float(np.sum(w_gl * i_zodi * om_z_gl))
    ez_rate = float(np.sum(w_gl * i_ez3z * om_e_gl))
    d_rate = float(dark)
    tot_var = p_rate + s_rate + z_rate + ez_rate + d_rate
    snr_1s_sq = (p_rate ** 2) / tot_var if tot_var > 0.0 else 0.0
    t_10 = 100.0 / snr_1s_sq if snr_1s_sq > 0.0 else math.inf

    eta_p_mean = float(np.sum(w_gl * eta_p_gl))
    eta_s_mean = float(np.sum(w_gl * eta_s_gl))
    inv_v = 1.0 / tot_var if tot_var > 0.0 else 0.0
    return {
        "w": w_u.copy(),
        "k_modes": int(k_use),
        "eta_p": eta_p_mean,
        "eta_star": eta_s_mean,
        "raw_contrast": eta_p_mean / max(eta_s_mean, 1.0e-300),
        "omega_zodi": float(np.sum(w_gl * om_z_gl)),
        "omega_ez1z": float(np.sum(w_gl * om_e_gl)),
        "p_rate": p_rate,
        "star_rate": s_rate,
        "zodi_rate": z_rate,
        "ez_rate": ez_rate,
        "dark_rate": d_rate,
        "total_var_rate": tot_var,
        "snr_1s_sq": snr_1s_sq,
        "t_10": t_10,
        "frac_planet": p_rate * inv_v,
        "frac_star": s_rate * inv_v,
        "frac_zodi": z_rate * inv_v,
        "frac_ez": ez_rate * inv_v,
        "frac_dark": d_rate * inv_v,
    }


def _solve_rayleigh_max_snr_rank1(
    e_p: np.ndarray,
    m_bg: np.ndarray,
    f_p: float,
) -> tuple[np.ndarray, float]:
    """Exact global KKT eigensolver for rank-1 planet field e_p."""
    m_h = 0.5 * (m_bg + m_bg.conj().T)
    evals, vecs = np.linalg.eigh(m_h)
    mu = np.maximum(evals, 0.0)
    a = vecs.conj().T @ e_p
    a2 = np.abs(a) ** 2

    def eval_lam(lam: float) -> float:
        g = 1.0 / (1.0 + lam * mu)
        den = float(np.sum(a2 * (g ** 2)))
        p_val = (float(np.sum(a2 * g)) ** 2) / den
        b_val = float(np.sum(mu * a2 * (g ** 2))) / den
        tot = f_p * p_val + b_val
        return ((f_p * p_val) ** 2) / tot if tot > 0.0 else 0.0

    lam_grid = np.geomspace(1.0e-12, 1.0e18, 250)
    snrs = np.array([eval_lam(float(lam)) for lam in lam_grid])
    i_b = int(np.argmax(snrs))
    lam_best = float(lam_grid[i_b])
    if eval_lam(0.0) > snrs[i_b]:
        lam_best = 0.0
    v = vecs @ (a / (1.0 + lam_best * mu))
    return v / np.linalg.norm(v), float(eval_lam(lam_best))


def _polish_sphere_snr(
    w_init: np.ndarray,
    p_mat: np.ndarray,
    m_bg: np.ndarray,
    f_p_eff: float,
    maxiter: int = 120,
) -> tuple[np.ndarray, float]:
    """Polish unit vector w on complex sphere to maximize exact polychromatic SNR^2."""
    k_dim = len(w_init)
    p_h = 0.5 * (p_mat + p_mat.conj().T)
    m_h = 0.5 * (m_bg + m_bg.conj().T)

    def obj_and_grad(x_ri: np.ndarray) -> tuple[float, np.ndarray]:
        v = x_ri[:k_dim] + 1j * x_ri[k_dim:]
        nv = float(np.linalg.norm(v))
        w = v / max(nv, 1.0e-30)
        pv = p_h @ w
        mv = m_h @ w
        p_val = max(float(np.real(np.vdot(w, pv))), 1.0e-300)
        b_val = float(np.real(np.vdot(w, mv)))
        p_rate = f_p_eff * p_val
        tot = p_rate + b_val
        snr2 = (p_rate ** 2) / max(tot, 1.0e-300)
        # Maximize log(snr2) = 2*log(p_rate) - log(tot)
        # Euclidean grad = 2 * d log(snr2) / dw^*
        g_w = 2.0 * ((2.0 / p_val - f_p_eff / tot) * pv - (1.0 / tot) * mv)
        # Project onto tangent space of sphere and pull back through v / ||v||
        g_tan = g_w - float(np.real(np.vdot(w, g_w))) * w
        g_v = -g_tan / max(nv, 1.0e-30)  # minus for minimization
        return -math.log(max(snr2, 1.0e-300)), np.concatenate([g_v.real, g_v.imag])

    x0 = np.concatenate([w_init.real, w_init.imag])
    res = minimize(
        obj_and_grad,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1.0e-15, "gtol": 1.0e-12},
    )
    v_opt = res.x[:k_dim] + 1j * res.x[k_dim:]
    w_opt = v_opt / np.linalg.norm(v_opt)
    _, grad_f = obj_and_grad(np.concatenate([w_opt.real, w_opt.imag]))
    return w_opt, float(np.linalg.norm(grad_f))


def solve_polychromatic_mefs_max_snr(
    scene: dict[str, Any],
    rates_gl: dict[str, np.ndarray],
    dark: float,
    k_modes: int | None = None,
) -> dict[str, Any]:
    """Solve global max-SNR achromatic photonic chip mode w_b in one sub-band."""
    k_full = scene["e_p_gl"].shape[1]
    k_use = k_full if k_modes is None else min(k_full, int(k_modes))
    w_gl = scene["w_gl"]
    e_p = scene["e_p_gl"][:, :k_use]
    c_s = scene["C_star_gl"][:, :k_use, :k_use]
    c_z = scene["C_zodi_gl"][:, :k_use, :k_use]
    c_e = scene["C_ez_gl"][:, :k_use, :k_use]

    f_star = np.asarray(rates_gl["f_star"], dtype=np.float64)
    f_p = np.asarray(rates_gl["f_p"], dtype=np.float64)
    i_zodi = np.asarray(rates_gl["i_zodi"], dtype=np.float64)
    i_ez3z = np.asarray(rates_gl["i_ez3z"], dtype=np.float64)

    # Exact sub-band-averaged planet coherence matrix P_mat and background M_bg
    p_mat = np.zeros((k_use, k_use), dtype=np.complex128)
    m_bg = float(dark) * np.eye(k_use, dtype=np.complex128)
    f_p_mean = float(np.sum(w_gl * f_p))
    for j in range(len(w_gl)):
        wj = float(w_gl[j])
        p_mat += (wj * f_p[j] / max(f_p_mean, 1.0e-300)) * np.outer(
            e_p[j], e_p[j].conj()
        )
        m_bg += wj * (
            f_star[j] * c_s[j] + i_zodi[j] * c_z[j] + i_ez3z[j] * c_e[j]
        )
    p_mat = 0.5 * (p_mat + p_mat.conj().T)
    m_bg = 0.5 * (m_bg + m_bg.conj().T)

    # Multi-seed initialization: dominant planet eigenvector + central KKT rayleigh solution
    evals_p, vecs_p = np.linalg.eigh(p_mat)
    e_dom = math.sqrt(max(float(evals_p[-1]), 0.0)) * vecs_p[:, -1]
    e_mid = e_p[len(w_gl) // 2]
    w_init_1, _ = _solve_rayleigh_max_snr_rank1(e_dom, m_bg, f_p_mean)
    w_init_2, _ = _solve_rayleigh_max_snr_rank1(e_mid, m_bg, f_p_mean)

    w_1, g_1 = _polish_sphere_snr(w_init_1, p_mat, m_bg, f_p_mean)
    w_2, g_2 = _polish_sphere_snr(w_init_2, p_mat, m_bg, f_p_mean)

    m_1 = eval_polychromatic_mode_metrics(w_1, scene, rates_gl, dark, k_modes=k_use)
    m_2 = eval_polychromatic_mode_metrics(w_2, scene, rates_gl, dark, k_modes=k_use)
    if m_1["snr_1s_sq"] >= m_2["snr_1s_sq"]:
        m_1["sphere_grad_norm"] = g_1
        return m_1
    m_2["sphere_grad_norm"] = g_2
    return m_2


def solve_polychromatic_mefs_fixed_contrast(
    scene: dict[str, Any],
    rates_gl: dict[str, np.ndarray],
    dark: float,
    target_contrast: float = 1.0e9,
    k_modes: int | None = None,
) -> dict[str, Any]:
    """Solve polychromatic fixed-contrast mode w_b maximizing planet throughput."""
    k_full = scene["e_p_gl"].shape[1]
    k_use = k_full if k_modes is None else min(k_full, int(k_modes))
    w_gl = scene["w_gl"]
    e_p = scene["e_p_gl"][:, :k_use]
    c_s = scene["C_star_gl"][:, :k_use, :k_use]

    p_mat = np.zeros((k_use, k_use), dtype=np.complex128)
    c_star_mean = np.zeros((k_use, k_use), dtype=np.complex128)
    for j in range(len(w_gl)):
        wj = float(w_gl[j])
        p_mat += wj * np.outer(e_p[j], e_p[j].conj())
        c_star_mean += wj * c_s[j]
    p_mat = 0.5 * (p_mat + p_mat.conj().T)
    c_star_mean = 0.5 * (c_star_mean + c_star_mean.conj().T)

    # Generalized eigenproblem: maximize (w^H P w) / (w^H (I + lam C_star) w)
    # Solve across log-spaced lam so eta_p / eta_star == target_contrast
    evals_p, vecs_p = np.linalg.eigh(p_mat)
    e_dom = math.sqrt(max(float(evals_p[-1]), 0.0)) * vecs_p[:, -1]
    evals_s, vecs_s = np.linalg.eigh(c_star_mean)
    mu_s = np.maximum(evals_s, 0.0)
    p_proj = vecs_s.conj().T @ e_dom

    def _eval_lam(lam: float) -> tuple[np.ndarray, float]:
        v = vecs_s @ (p_proj / (1.0 + lam * mu_s))
        w = v / np.linalg.norm(v)
        ep = float(np.real(np.vdot(w, p_mat @ w)))
        es = float(np.real(np.vdot(w, c_star_mean @ w)))
        return w, ep / max(es, 1.0e-300)

    w0, c0 = _eval_lam(0.0)
    if c0 >= target_contrast:
        w_opt = w0
    else:
        lo, hi = -4.0, 26.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            _, cmid = _eval_lam(10.0 ** mid)
            if cmid < target_contrast:
                lo = mid
            else:
                hi = mid
        w_opt, _ = _eval_lam(10.0 ** (0.5 * (lo + hi)))
    return eval_polychromatic_mode_metrics(w_opt, scene, rates_gl, dark, k_modes=k_use)


def solve_polychromatic_mefs_naive(
    scene: dict[str, Any],
    rates_gl: dict[str, np.ndarray],
    dark: float,
    k_modes: int | None = None,
) -> dict[str, Any]:
    """Evaluate naive polychromatic matched-filter mode (dominant P_mat eigenvector)."""
    k_full = scene["e_p_gl"].shape[1]
    k_use = k_full if k_modes is None else min(k_full, int(k_modes))
    w_gl = scene["w_gl"]
    e_p = scene["e_p_gl"][:, :k_use]
    p_mat = np.zeros((k_use, k_use), dtype=np.complex128)
    for j in range(len(w_gl)):
        p_mat += float(w_gl[j]) * np.outer(e_p[j], e_p[j].conj())
    p_mat = 0.5 * (p_mat + p_mat.conj().T)
    _, vecs_p = np.linalg.eigh(p_mat)
    w_naive = vecs_p[:, -1] / np.linalg.norm(vecs_p[:, -1])
    return eval_polychromatic_mode_metrics(
        w_naive, scene, rates_gl, dark, k_modes=k_use
    )
