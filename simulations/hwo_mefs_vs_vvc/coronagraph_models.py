"""Exact physical coronagraph models for HWO Tier A MEFS vs. Vortex IFS comparison.

Implements two high-precision monochromatic coronagraph + detector engines:
1. 4QPM + MEFS Exact Slepian Engine:
   - Exact Chebyshev 2D Hilbert polynomial operator (Rouan et al. 2000) combined with
     Jacobi-Anger expansion, eliminating monomial Vandermonde conditioning issues up to
     wide separations (rho_p >= 4.0 lambda/D, aperture edge reaching 5.5 lambda/D).
   - Fixed origin-centered Slepian subspace Q_K (S_sl[K]^2 < 1e-14) over a 3 lambda/D
     circular entrance aperture, with exact shift invariance and self-adjoint pupil
     back-propagation for Parseval zodi and inclined exozodi covariance matrices.
   - Global SNR-optimal single-mode solver via spectral scan + Brent + KKT root polish,
     alongside fixed-contrast (1e9) and naive matched-filter modes.

2. Exact Zernike-Vortex (VVC4, VVC6) + IFS Engine:
   - Exact analytical Zernike radial expansion of off-axis Lyot-plane fields for even
     topological charge and arbitrary Lyot stop radius R_L in (0, 1].
   - Exact Hankel focal-plane fields, 8-point Gauss-Legendre resolved stellar disk PSFs,
     and exact Parseval/Weber-Schafheitlin zodiacal reciprocity (both R_L=1 and R_L<1).
   - 45 x 45 square lenslet IFS ([-7.5, +7.5] l/D, pitch 1/3 l/D) with 4 x 4
     Gauss-Legendre sub-lenslet integration, fast peak-aligned cubic-spline PSF bank
     for inclined exozodi, and optimal per-lenslet SNR combiner.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import scipy.fft
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import brentq, minimize_scalar
from scipy.special import eval_chebyt, eval_jacobi, gammaln, hyp2f1, j1, jv

COFFEE_DATA_DIR = Path(
    "/home/guyon/src/coffee/coronagraphs/examples/guyon2006/data"
)

# Geometry and astrophysical defaults
MEFS_APERTURE_RADIUS_LD = 1.5
IFS_N_LENSLETS = 45
IFS_FOV_HALF_LD = 7.5
IFS_PITCH_LD = 1.0 / 3.0
IFS_SUB_GL = 4

EXOZODI_ALPHA = -2.34
EXOZODI_R_IN_HZ = 0.02
EXOZODI_R_OUT_HZ = 5.0
EXOZODI_INCL_DEG = 60.0

DARK_CURRENT_GRID = (0.0, 1.0e-5, 1.0e-4, 1.0e-3)


# -----------------------------------------------------------------------------
# Shared Quadrature & Fourier Helpers
# -----------------------------------------------------------------------------
def disk_quadrature(
    nr: int,
    na: int,
    radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polar Gauss-Legendre quadrature on a disk of given radius (weights sum to 1)."""
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r_nodes = radius * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = 0.5 * w_gl
    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    ww = np.broadcast_to(r_wts[:, None] / na, rr.shape)
    return (rr * np.cos(pp)).ravel(), (rr * np.sin(pp)).ravel(), ww.ravel()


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


def exozodi_disk_quadrature(
    hz_ld: float,
    r_in_hz: float = EXOZODI_R_IN_HZ,
    r_out_hz: float = EXOZODI_R_OUT_HZ,
    alpha: float = EXOZODI_ALPHA,
    incl_deg: float = EXOZODI_INCL_DEG,
    disk_pa_deg: float = 45.0,
    nr: int = 48,
    na: int = 72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Log-polar Gauss-Legendre sky nodes and 1-zodi weights for an inclined power-law disk."""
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
    return xs, ys, wt_ez, r_nodes


def exozodi_disk_quadrature_3panel(
    hz_ld: float,
    r_in_hz: float = EXOZODI_R_IN_HZ,
    r_out_hz: float = EXOZODI_R_OUT_HZ,
    alpha: float = EXOZODI_ALPHA,
    incl_deg: float = EXOZODI_INCL_DEG,
    disk_pa_deg: float = 45.0,
    r_mid_hz: tuple[float, float] = (0.50, 1.60),
    nr_panels: tuple[int, int, int] = (16, 48, 16),
    na_panels: tuple[int, int, int] = (48, 192, 48),
    half_angle_offset: bool = False,
    sym_fold: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    rn_l: list[np.ndarray] = []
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
        off = 0.5 if half_angle_offset else 0.0
        aa_1d = (np.arange(na_k // sym_fold) + off) * da
        rr, aa = np.meshgrid(rn, aa_1d, indexing="ij")
        xd = rr * np.cos(aa)
        yd = rr * np.sin(aa) * cos_i
        xs_l.append((xd * cp - yd * sp).ravel())
        ys_l.append((xd * sp + yd * cp).ravel())
        wt_l.append(
            (np.broadcast_to(wr[:, None] * da, rr.shape) * ((rr / hz_ld) ** alpha)).ravel()
        )
        rn_l.append(rn)
    return (
        np.concatenate(xs_l),
        np.concatenate(ys_l),
        np.concatenate(wt_l),
        np.concatenate(rn_l),
    )


# -----------------------------------------------------------------------------
# 1. Exact Chebyshev 4QPM + MEFS Slepian Engine
# -----------------------------------------------------------------------------
def _cheb_t_mul_u_hilbert(b: int, j: int) -> dict[int, float]:
    """Compute H_v[T_b(v') U_j(v') sqrt(1 - v'^2)](v) in Chebyshev T basis."""
    terms: dict[int, float] = {}
    for idx in (j + b, j - b):
        if idx >= 0:
            terms[idx + 1] = terms.get(idx + 1, 0.0) + 0.5
        elif idx <= -2:
            n_idx = -idx - 2
            terms[n_idx + 1] = terms.get(n_idx + 1, 0.0) - 0.5
    return terms


def _mul_u_cheb(arr: np.ndarray) -> np.ndarray:
    """Multiply 2D Chebyshev T-series coefficients arr[p, q] by u = T_1(u)."""
    p_len, q_len = arr.shape
    out = np.zeros((p_len + 1, q_len), dtype=np.float64)
    out[1, :] += arr[0, :]
    if p_len > 1:
        out[2 : p_len + 1, :] += 0.5 * arr[1:p_len, :]
        out[0 : p_len - 1, :] += 0.5 * arr[1:p_len, :]
    return out


def build_fqpm_cheb_table(max_deg: int = 76) -> dict[tuple[int, int], np.ndarray]:
    """Build exact 4QPM operator table H_u H_v[T_a(u) T_b(v) 1_disk] in Chebyshev T basis.

    Every entry M_cheb[(a, b)] stores the 2D Chebyshev T-basis coefficients of the exact
    2D Hilbert transform inside the unit disk, avoiding the 2^k round-off amplification of
    power-basis monomials up to deg > 80.
    """
    table: dict[tuple[int, int], np.ndarray] = {(0, 0): np.zeros((1, 1), dtype=np.float64)}
    for deg in range(1, max_deg + 1):
        for a in range(deg, -1, -1):
            b = deg - a
            if a >= 1:
                m_prev = a - 1
                um = _mul_u_cheb(table[(m_prev, b)])
                rows = max(um.shape[0], deg + 1)
                cols = max(um.shape[1], deg + 1)
                res = np.zeros((rows, cols), dtype=np.float64)
                res[: um.shape[0], : um.shape[1]] += um
                if m_prev % 2 == 0:
                    k = m_prev // 2
                    if k == 0:
                        u_terms = [(0, 2.0)]
                    else:
                        sign = (-1.0) ** k
                        u_terms = [
                            (2 * k, sign / (2 * k + 1)),
                            (2 * k - 2, sign / (2 * k - 1)),
                        ]
                    for j, w in u_terms:
                        for q_idx, c_val in _cheb_t_mul_u_hilbert(b, j).items():
                            res[0, q_idx] -= (w / math.pi) * c_val
                if a == 1:
                    table[(a, b)] = res
                else:
                    prev2 = table[(m_prev - 1, b)]
                    res2 = 2.0 * res
                    res2[: prev2.shape[0], : prev2.shape[1]] -= prev2
                    table[(a, b)] = res2
            else:
                table[(0, b)] = table[(b, 0)].T.copy()
    return table


class FqpmSlepianEngine:
    """Exact Slepian-space 4QPM + MEFS optical and background covariance engine."""

    def __init__(
        self,
        max_deg: int = 76,
        n_1d: int = 48,
        pup_nr: int = 36,
        pup_na: int = 96,
        ap_nr: int = 24,
        ap_na: int = 64,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        slepian_thresh: float = 1.0e-14,
    ) -> None:
        self.max_deg = max_deg
        self.n_1d = n_1d
        self.ap_radius = ap_radius
        self.slepian_thresh = slepian_thresh

        # Pupil and origin-centered aperture quadratures
        self.u_p, self.v_p, self.w_p = disk_quadrature(pup_nr, pup_na, radius=1.0)
        self.sqrt_wp = np.sqrt(self.w_p)
        self.dx_ap, self.dy_ap, w_ap_unit = disk_quadrature(
            ap_nr, ap_na, radius=ap_radius
        )
        self.dA_ap = (math.pi * (ap_radius ** 2)) * w_ap_unit
        self.sqrt_dA_ap = np.sqrt(self.dA_ap)

        # Origin-centered Fourier operator F0 and Slepian SVD truncation
        self.F0 = build_fourier_op(
            self.dx_ap,
            self.dy_ap,
            self.sqrt_dA_ap,
            self.u_p,
            self.v_p,
            self.sqrt_wp,
        )
        u_sl, s_sl, vh_sl = np.linalg.svd(self.F0, full_matrices=False)
        self.S_sl = s_sl
        self.K = int(np.sum((s_sl ** 2) >= slepian_thresh))
        self.Q_K = u_sl[:, : self.K]
        self.SVh_K = s_sl[: self.K, None] * vh_sl[: self.K, :]

        # Chebyshev 4QPM operator matrix and pupil basis evaluations
        self.c_tab = build_fqpm_cheb_table(max_deg)
        pairs = [
            (a, deg - a)
            for deg in range(0, max_deg + 1)
            for a in range(min(deg, n_1d) + 1)
            if (deg - a) <= n_1d
        ]
        self.a_idx = np.array([p[0] for p in pairs], dtype=np.int32)
        self.b_idx = np.array([p[1] for p in pairs], dtype=np.int32)
        self.deg_idx = self.a_idx + self.b_idx
        self.C_mat = np.zeros(
            ((max_deg + 1) * (max_deg + 1), len(pairs)), dtype=np.float64
        )
        for idx, ab in enumerate(pairs):
            ca = self.c_tab[ab]
            p_dim, q_dim = ca.shape
            tmp = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)
            tmp[:p_dim, :q_dim] = ca
            self.C_mat[:, idx] = tmp.ravel()

        self.Tu = np.array([eval_chebyt(k, self.u_p) for k in range(max_deg + 1)])
        self.Tv = np.array([eval_chebyt(k, self.v_p) for k in range(max_deg + 1)])

    def _jacobi_anger_1d(self, coords: np.ndarray, n_max: int) -> np.ndarray:
        """Compute Chebyshev T expansion coefficients of exp(i * pi * coords * t)."""
        orders = np.arange(n_max + 1)
        vals = jv(orders[:, None], math.pi * coords[None, :]).astype(np.complex128)
        vals[1:, :] *= 2.0 * (1j ** orders[1:, None])
        return vals

    def _eval_cheb_pupil(
        self,
        cheb_coeffs: np.ndarray,
        deg_cap: int | None = None,
    ) -> np.ndarray:
        """Evaluate batched 2D Chebyshev T-series on pupil quadrature nodes."""
        d_use = self.max_deg if deg_cap is None else min(deg_cap, self.max_deg)
        n_batch = cheb_coeffs.shape[1]
        c3 = cheb_coeffs.reshape(self.max_deg + 1, self.max_deg + 1, n_batch)
        c3_sub = c3[: d_use + 1, : d_use + 1, :]
        t1 = (self.Tu[: d_use + 1].T @ c3_sub.reshape(d_use + 1, -1)).reshape(
            len(self.u_p), d_use + 1, n_batch
        )
        return np.sum(t1 * self.Tv[: d_use + 1].T[:, :, None], axis=1)

    def fqpm_lyot_field_exact(
        self,
        xld: float,
        yld: float,
    ) -> np.ndarray:
        """Evaluate exact post-4QPM Lyot-plane complex amplitude for point at (xld, yld)."""
        return self.fqpm_lyot_field_batch(
            np.array([xld], dtype=np.float64),
            np.array([yld], dtype=np.float64),
        )[:, 0]

    def fqpm_lyot_field_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        deg_cap: int | None = None,
    ) -> np.ndarray:
        """Evaluate post-4QPM Lyot-plane complex amplitude for an array of sky points."""
        d_use = self.max_deg if deg_cap is None else min(deg_cap, self.max_deg)
        n_use = min(self.n_1d, d_use)
        mask = self.deg_idx <= d_use
        a_m = self.a_idx[mask]
        b_m = self.b_idx[mask]
        ax = self._jacobi_anger_1d(np.asarray(xs, dtype=np.float64), n_use)
        ay = self._jacobi_anger_1d(np.asarray(ys, dtype=np.float64), n_use)
        c_in = ax[a_m, :] * ay[b_m, :]
        c_out = self.C_mat[:, mask] @ c_in
        return self._eval_cheb_pupil(c_out, deg_cap=d_use)

    def shifted_slepian_fourier_op(self, xp: float, yp: float) -> np.ndarray:
        """Return Q_K^H F_ap of shape (K, N_pup) for aperture centered at (xp, yp)."""
        shift = np.exp(-1j * math.pi * (xp * self.u_p + yp * self.v_p))
        return self.SVh_K * shift[None, :]

    def full_aperture_fourier_op(self, xp: float, yp: float) -> np.ndarray:
        """Return full aperture Fourier operator F_ap of shape (N_ap, N_pup)."""
        shift = np.exp(-1j * math.pi * (xp * self.u_p + yp * self.v_p))
        return self.F0 * shift[None, :]

    def build_adjoint_pupil_matrix(
        self,
        xp: float,
        yp: float,
    ) -> tuple[np.ndarray, float]:
        """Back-propagate all K Slepian modes Q_K through 4QPM to entrance pupil.

        Returns (G_pup, max_rel_fit_resid) where G_pup has shape (N_pup, K).
        """
        x_ap = xp + self.dx_ap
        y_ap = yp + self.dy_ap
        ax = self._jacobi_anger_1d(x_ap, self.n_1d)
        ay = self._jacobi_anger_1d(y_ap, self.n_1d)
        wt_q = (math.sqrt(math.pi) / 2.0) * self.sqrt_dA_ap[:, None] * self.Q_K
        c_lyot = (ax[self.a_idx, :] * ay[self.b_idx, :]) @ wt_q

        # Verify Chebyshev representation fidelity against F_ap^H Q_K
        g_lyot_ref = self.shifted_slepian_fourier_op(xp, yp).conj().T
        c_rec = np.zeros(
            ((self.max_deg + 1) * (self.max_deg + 1), self.K), dtype=np.complex128
        )
        flat_idx = self.a_idx * (self.max_deg + 1) + self.b_idx
        c_rec[flat_idx, :] = c_lyot
        g_lyot_rec = self.sqrt_wp[:, None] * self._eval_cheb_pupil(c_rec)
        norms = np.maximum(np.linalg.norm(g_lyot_ref, axis=0), 1.0e-30)
        max_resid = float(
            np.max(np.linalg.norm(g_lyot_rec - g_lyot_ref, axis=0) / norms)
        )

        c_out = self.C_mat @ c_lyot
        g_pup = self._eval_cheb_pupil(c_out)
        return g_pup, max_resid

    def build_adjoint_pupil_field(
        self,
        w_slep: np.ndarray,
        xp: float,
        yp: float,
    ) -> tuple[np.ndarray, float]:
        """Back-propagate a single Slepian mode vector w_slep in C^K to entrance pupil."""
        w_ap = self.Q_K @ w_slep
        x_ap = xp + self.dx_ap
        y_ap = yp + self.dy_ap
        ax = self._jacobi_anger_1d(x_ap, self.n_1d)
        ay = self._jacobi_anger_1d(y_ap, self.n_1d)
        wt_w = (math.sqrt(math.pi) / 2.0) * self.sqrt_dA_ap * w_ap
        c_lyot = (ax[self.a_idx, :] * ay[self.b_idx, :]) @ wt_w[:, None]

        g_lyot_ref = self.shifted_slepian_fourier_op(xp, yp).conj().T @ w_slep
        c_rec = np.zeros(
            ((self.max_deg + 1) * (self.max_deg + 1), 1), dtype=np.complex128
        )
        flat_idx = self.a_idx * (self.max_deg + 1) + self.b_idx
        c_rec[flat_idx, 0] = c_lyot[:, 0]
        g_lyot_rec = self.sqrt_wp * self._eval_cheb_pupil(c_rec)[:, 0]
        fit_resid = float(
            np.linalg.norm(g_lyot_rec - g_lyot_ref)
            / max(np.linalg.norm(g_lyot_ref), 1.0e-30)
        )

        c_out = self.C_mat @ c_lyot
        g_pup = self._eval_cheb_pupil(c_out)[:, 0]
        return g_pup, fit_resid

    def eval_sky_coupling_pts(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        g_pup: np.ndarray,
        chunk_size: int = 1024,
    ) -> np.ndarray:
        """Evaluate exact sky coupling efficiency T_w(x, y) = |w^H e(x, y)|^2."""
        wg_conj = self.w_p * np.conj(g_pup)
        out = np.empty(len(xs), dtype=np.float64)
        for i0 in range(0, len(xs), chunk_size):
            xc = xs[i0 : i0 + chunk_size]
            yc = ys[i0 : i0 + chunk_size]
            phase = 1j * math.pi * (
                xc[:, None] * self.u_p[None, :] + yc[:, None] * self.v_p[None, :]
            )
            out[i0 : i0 + chunk_size] = np.abs(np.exp(phase) @ wg_conj) ** 2
        return out

    def build_scene_matrices(
        self,
        rho_p: float,
        r_star: float,
        disk_pa_deg: float = 45.0,
        incl_deg: float = EXOZODI_INCL_DEG,
        alpha: float = EXOZODI_ALPHA,
        r_in_hz: float = EXOZODI_R_IN_HZ,
        r_out_hz: float = EXOZODI_R_OUT_HZ,
        ez_nr: int = 48,
        ez_na: int = 72,
    ) -> dict[str, Any]:
        """Build Slepian-space e_p, C_star, C_zodi, and 1-zodi C_ez for (rho_p, r_star)."""
        xp = rho_p / math.sqrt(2.0)
        yp = xp
        f_ap_k = self.shifted_slepian_fourier_op(xp, yp)

        # Planet field in C^K
        f_p_lyot = self.fqpm_lyot_field_exact(xp, yp)
        e_p = f_ap_k @ (self.sqrt_wp * f_p_lyot)

        # Partially resolved stellar disk covariance C_star in C^{K x K}
        xs_s, ys_s, w_s = disk_quadrature(8, 24, radius=r_star)
        d_star = min(
            self.max_deg, max(14, int(math.ceil(4.5 * math.pi * max(r_star, 0.01))) + 8)
        )
        f_star_lyot = self.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=d_star)
        s_mat = f_ap_k @ (
            self.sqrt_wp[:, None] * (f_star_lyot * np.sqrt(w_s)[None, :])
        )
        c_star = s_mat @ s_mat.conj().T
        c_star = 0.5 * (c_star + c_star.conj().T)

        # Adjoint back-propagation matrix G_pup in C^{N_pup x K}
        g_pup, max_fit_resid = self.build_adjoint_pupil_matrix(xp, yp)
        c_zodi = (4.0 / math.pi) * (g_pup.conj().T @ (self.w_p[:, None] * g_pup))
        c_zodi = 0.5 * (c_zodi + c_zodi.conj().T)

        # Inclined 1-zodi exozodi covariance C_ez in C^{K x K}
        xs_ez, ys_ez, wt_ez, _ = exozodi_disk_quadrature(
            hz_ld=rho_p,
            r_in_hz=r_in_hz,
            r_out_hz=r_out_hz,
            alpha=alpha,
            incl_deg=incl_deg,
            disk_pa_deg=disk_pa_deg,
            nr=ez_nr,
            na=ez_na,
        )
        gw = g_pup.conj().T * self.w_p[None, :]
        e_ez = np.empty((self.K, len(xs_ez)), dtype=np.complex128)
        for i0 in range(0, len(xs_ez), 1024):
            xc = xs_ez[i0 : i0 + 1024]
            yc = ys_ez[i0 : i0 + 1024]
            phase = 1j * math.pi * (
                self.u_p[:, None] * xc[None, :] + self.v_p[:, None] * yc[None, :]
            )
            e_ez[:, i0 : i0 + 1024] = gw @ np.exp(phase)
        c_ez = (e_ez * wt_ez[None, :]) @ e_ez.conj().T
        c_ez = 0.5 * (c_ez + c_ez.conj().T)

        return {
            "rho_p": float(rho_p),
            "r_star": float(r_star),
            "xp": float(xp),
            "yp": float(yp),
            "e_p": e_p,
            "C_star": c_star,
            "C_zodi": c_zodi,
            "C_ez": c_ez,
            "G_pup": g_pup,
            "F_ap_K": f_ap_k,
            "S_mat": s_mat,
            "adjoint_max_fit_resid": max_fit_resid,
        }


class FqpmWideEngine:
    """High-resolution padded 2D-FFT 4QPM + exact-star Chebyshev MEFS engine.

    Designed for wide-separation targets (rho_p > 4.2 l/D, e.g. Toliman at 9.39 l/D
    and Rigil Kentaurus at 16.32 l/D) where high-degree 2D Chebyshev polynomial tables
    become prohibitive. Stellar leakage C_star uses the exact Chebyshev 2D Hilbert table
    on a fine polar pupil quadrature, while planet e_p and Slepian adjoint modes G_pup
    use an antialiased, half-pixel-centered 2D-FFT 4QPM propagator.
    """

    def __init__(
        self,
        n_fft: int = 4096,
        r_pix: int = 128,
        n_sub_aa: int = 16,
        max_deg_star: int = 28,
        n_1d_star: int = 20,
        pup_nr: int = 64,
        pup_na: int = 192,
        ap_nr: int = 24,
        ap_na: int = 64,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        slepian_thresh: float = 1.0e-14,
        fft_workers: int | None = None,
        use_richardson_ep: bool = True,
    ) -> None:
        self.n_fft = int(n_fft)
        self.r_pix = int(r_pix)
        self.n_sub_aa = int(n_sub_aa)
        self.max_deg_star = int(max_deg_star)
        self.max_deg = self.max_deg_star
        self.n_1d_star = int(n_1d_star)
        self.ap_radius = float(ap_radius)
        self.slepian_thresh = float(slepian_thresh)
        self.use_richardson_ep = bool(use_richardson_ep)
        if fft_workers is None:
            self.fft_workers = min(16, os.cpu_count() or 1)
        else:
            self.fft_workers = max(1, int(fft_workers))

        # Fine polar quadrature for exact C_star and origin-centered Slepian basis
        self.u_p, self.v_p, self.w_p = disk_quadrature(pup_nr, pup_na, radius=1.0)
        self.sqrt_wp = np.sqrt(self.w_p)
        self.dx_ap, self.dy_ap, w_ap_unit = disk_quadrature(
            ap_nr, ap_na, radius=ap_radius
        )
        self.dA_ap = (math.pi * (ap_radius ** 2)) * w_ap_unit
        self.sqrt_dA_ap = np.sqrt(self.dA_ap)

        self.F0 = build_fourier_op(
            self.dx_ap,
            self.dy_ap,
            self.sqrt_dA_ap,
            self.u_p,
            self.v_p,
            self.sqrt_wp,
        )
        u_sl, s_sl, vh_sl = np.linalg.svd(self.F0, full_matrices=False)
        self.S_sl = s_sl
        self.K = int(np.sum((s_sl ** 2) >= slepian_thresh))
        self.Q_K = u_sl[:, : self.K]
        self.SVh_K = s_sl[: self.K, None] * vh_sl[: self.K, :]

        # Compact exact Chebyshev 4QPM table for stellar disk (r_star <= 0.1 l/D)
        self.c_tab = build_fqpm_cheb_table(max_deg_star)
        pairs = [
            (a, deg - a)
            for deg in range(0, max_deg_star + 1)
            for a in range(min(deg, n_1d_star) + 1)
            if (deg - a) <= n_1d_star
        ]
        self.a_idx = np.array([p[0] for p in pairs], dtype=np.int32)
        self.b_idx = np.array([p[1] for p in pairs], dtype=np.int32)
        self.deg_idx = self.a_idx + self.b_idx
        self.C_mat = np.zeros(
            ((max_deg_star + 1) * (max_deg_star + 1), len(pairs)), dtype=np.float64
        )
        for idx, ab in enumerate(pairs):
            ca = self.c_tab[ab]
            p_dim, q_dim = ca.shape
            tmp = np.zeros((max_deg_star + 1, max_deg_star + 1), dtype=np.float64)
            tmp[:p_dim, :q_dim] = ca
            self.C_mat[:, idx] = tmp.ravel()

        self.Tu = np.array([eval_chebyt(k, self.u_p) for k in range(max_deg_star + 1)])
        self.Tv = np.array([eval_chebyt(k, self.v_p) for k in range(max_deg_star + 1)])

        # Antialiased FFT pupil grids (primary + optional half-res Richardson grid)
        self._fine_grid = self._build_fft_pupil_grid(
            self.n_fft, self.r_pix, self.n_sub_aa
        )
        self.u_pix = self._fine_grid["u_pix"]
        self.v_pix = self._fine_grid["v_pix"]
        self.w_pix = self._fine_grid["w_pix"]
        self._coarse_grid = (
            self._build_fft_pupil_grid(
                self.n_fft // 2, self.r_pix // 2, self.n_sub_aa
            )
            if self.use_richardson_ep
            else None
        )

    @staticmethod
    def _build_fft_pupil_grid(
        n_fft: int,
        r_pix: int,
        n_sub_aa: int,
    ) -> dict[str, Any]:
        """Build antialiased pupil bounding box and half-pixel FP centering vectors."""
        c_p = 0.5 * (n_fft - 1)
        coords = (np.arange(n_fft, dtype=np.float64) - c_p) / r_pix
        sub_idx = np.where(np.abs(coords) <= (1.0 + 1.5 / r_pix))[0]
        i0, i1 = int(sub_idx[0]), int(sub_idx[-1]) + 1
        cs = coords[i0:i1]
        uu, vv = np.meshgrid(cs, cs, indexing="ij")
        rr = np.hypot(uu, vv)

        pup_sub = np.zeros_like(rr)
        dr = 1.0 / r_pix
        pup_sub[rr <= (1.0 - dr)] = 1.0
        ri, rj = np.where((rr > (1.0 - dr)) & (rr < (1.0 + dr)))
        offs = (np.arange(n_sub_aa, dtype=np.float64) + 0.5) / n_sub_aa - 0.5
        ox, oy = np.meshgrid(offs, offs, indexing="ij")
        uc = uu[ri, rj][:, None] + ox.ravel()[None, :] * dr
        vc = vv[ri, rj][:, None] + oy.ravel()[None, :] * dr
        pup_sub[ri, rj] = np.mean((uc ** 2 + vc ** 2) <= 1.0, axis=1)

        m_sub = pup_sub > 0.0
        u_pix = uu[m_sub]
        v_pix = vv[m_sub]
        w_pix = pup_sub[m_sub] / (math.pi * (r_pix ** 2))

        idx_1d = np.arange(n_fft, dtype=np.float64)
        p_1d = np.exp(1j * (math.pi * (n_fft - 1) / n_fft) * idx_1d)
        sgn_1d = np.ones(n_fft, dtype=np.float64)
        sgn_1d[: n_fft // 2] = -1.0

        return {
            "n_fft": n_fft,
            "r_pix": r_pix,
            "i0": i0,
            "i1": i1,
            "cs": cs,
            "pup_sub": pup_sub,
            "m_sub": m_sub,
            "u_pix": u_pix,
            "v_pix": v_pix,
            "w_pix": w_pix,
            "p_1d": p_1d,
            "p_1d_conj": np.conj(p_1d),
            "sgn_1d": sgn_1d,
        }

    def _jacobi_anger_1d(self, coords: np.ndarray, n_max: int) -> np.ndarray:
        """Compute Chebyshev T expansion coefficients of exp(i * pi * coords * t)."""
        orders = np.arange(n_max + 1)
        vals = jv(orders[:, None], math.pi * coords[None, :]).astype(np.complex128)
        vals[1:, :] *= 2.0 * (1j ** orders[1:, None])
        return vals

    def _eval_cheb_pupil(
        self,
        cheb_coeffs: np.ndarray,
        deg_cap: int | None = None,
    ) -> np.ndarray:
        """Evaluate batched 2D Chebyshev T-series on polar pupil quadrature nodes."""
        d_use = self.max_deg_star if deg_cap is None else min(deg_cap, self.max_deg_star)
        n_batch = cheb_coeffs.shape[1]
        c3 = cheb_coeffs.reshape(
            self.max_deg_star + 1, self.max_deg_star + 1, n_batch
        )
        c3_sub = c3[: d_use + 1, : d_use + 1, :]
        t1 = (self.Tu[: d_use + 1].T @ c3_sub.reshape(d_use + 1, -1)).reshape(
            len(self.u_p), d_use + 1, n_batch
        )
        return np.sum(t1 * self.Tv[: d_use + 1].T[:, :, None], axis=1)

    def fqpm_lyot_field_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        deg_cap: int | None = None,
    ) -> np.ndarray:
        """Evaluate exact Chebyshev 4QPM Lyot field for small-offset sources (star disk)."""
        d_use = self.max_deg_star if deg_cap is None else min(deg_cap, self.max_deg_star)
        n_use = min(self.n_1d_star, d_use)
        mask = self.deg_idx <= d_use
        a_m = self.a_idx[mask]
        b_m = self.b_idx[mask]
        ax = self._jacobi_anger_1d(np.asarray(xs, dtype=np.float64), n_use)
        ay = self._jacobi_anger_1d(np.asarray(ys, dtype=np.float64), n_use)
        c_in = ax[a_m, :] * ay[b_m, :]
        c_out = self.C_mat[:, mask] @ c_in
        return self._eval_cheb_pupil(c_out, deg_cap=d_use)

    def shifted_slepian_fourier_op(self, xp: float, yp: float) -> np.ndarray:
        """Return Q_K^H F_ap of shape (K, N_pup_quad) for aperture centered at (xp, yp)."""
        shift = np.exp(-1j * math.pi * (xp * self.u_p + yp * self.v_p))
        return self.SVh_K * shift[None, :]

    def _eval_g_lyot_on_pts(
        self,
        xp: float,
        yp: float,
        u_pts: np.ndarray,
        v_pts: np.ndarray,
        modes_ap: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate F_ap^H Q_K (or single mode F_ap^H w_ap) on pupil pixel coordinates."""
        x_ap = xp + self.dx_ap
        y_ap = yp + self.dy_ap
        q_mat = self.Q_K if modes_ap is None else modes_ap
        wt_q = (math.sqrt(math.pi) / 2.0) * self.sqrt_dA_ap[:, None] * q_mat
        out = np.empty((len(u_pts), q_mat.shape[1]), dtype=np.complex128)
        for k0 in range(0, len(u_pts), 8192):
            uc = u_pts[k0 : k0 + 8192]
            vc = v_pts[k0 : k0 + 8192]
            ph = 1j * math.pi * (uc[:, None] * x_ap[None, :] + vc[:, None] * y_ap[None, :])
            out[k0 : k0 + 8192] = np.exp(ph) @ wt_q
        return out

    def _propagate_4qpm_fft_batch(
        self,
        fields_pix: np.ndarray,
        grid: dict[str, Any],
        batch_sz: int = 15,
    ) -> np.ndarray:
        """Propagate (N_pix, M) pupil fields through half-pixel 2D-FFT 4QPM mask."""
        n_fft = grid["n_fft"]
        i0, i1 = grid["i0"], grid["i1"]
        pup_sub = grid["pup_sub"]
        m_sub = grid["m_sub"]
        p_1d = grid["p_1d"]
        p_1d_conj = grid["p_1d_conj"]
        sgn_1d = grid["sgn_1d"]
        w_ent = pup_sub[m_sub]

        n_modes = fields_pix.shape[1]
        out = np.empty_like(fields_pix)
        for k0 in range(0, n_modes, batch_sz):
            k1 = min(k0 + batch_sz, n_modes)
            bs = k1 - k0
            barr = np.zeros((bs, n_fft, n_fft), dtype=np.complex128)
            sub_blk = np.zeros((bs, *pup_sub.shape), dtype=np.complex128)
            sub_blk[:, m_sub] = (w_ent[:, None] * fields_pix[:, k0:k1]).T
            barr[:, i0:i1, i0:i1] = sub_blk
            barr *= p_1d[None, :, None]
            barr *= p_1d[None, None, :]
            barr = scipy.fft.fft2(
                barr, axes=(-2, -1), overwrite_x=True, workers=self.fft_workers
            )
            barr *= -sgn_1d[None, :, None]
            barr *= sgn_1d[None, None, :]
            barr = scipy.fft.ifft2(
                barr, axes=(-2, -1), overwrite_x=True, workers=self.fft_workers
            )
            f_sub = (
                p_1d_conj[None, i0:i1, None] * p_1d_conj[None, None, i0:i1]
            ) * barr[:, i0:i1, i0:i1]
            out[:, k0:k1] = f_sub[:, m_sub].T
        return out

    def fqpm_lyot_field_fft(
        self,
        xld: float,
        yld: float,
        grid: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Evaluate post-4QPM Lyot field on antialiased FFT pupil pixels."""
        g = self._fine_grid if grid is None else grid
        e_ent = np.exp(
            1j * math.pi * (xld * g["u_pix"] + yld * g["v_pix"])
        )[:, None]
        return self._propagate_4qpm_fft_batch(e_ent, g, batch_sz=1)[:, 0]

    def fqpm_lyot_field_exact(self, xld: float, yld: float) -> np.ndarray:
        """Evaluate post-4QPM Lyot field interpolated onto polar quadrature (u_p, v_p)."""
        g = self._fine_grid
        n_fft = g["n_fft"]
        i0, i1 = g["i0"], g["i1"]
        pup_sub = g["pup_sub"]
        m_sub = g["m_sub"]
        p_1d = g["p_1d"]
        p_1d_conj = g["p_1d_conj"]
        sgn_1d = g["sgn_1d"]

        barr = np.zeros((n_fft, n_fft), dtype=np.complex128)
        sub = np.zeros_like(pup_sub, dtype=np.complex128)
        sub[m_sub] = pup_sub[m_sub] * np.exp(
            1j * math.pi * (xld * g["u_pix"] + yld * g["v_pix"])
        )
        barr[i0:i1, i0:i1] = sub
        barr *= p_1d[:, None]
        barr *= p_1d[None, :]
        barr = scipy.fft.fft2(barr, overwrite_x=True, workers=self.fft_workers)
        barr *= -sgn_1d[:, None]
        barr *= sgn_1d[None, :]
        barr = scipy.fft.ifft2(barr, overwrite_x=True, workers=self.fft_workers)
        f_sub = (p_1d_conj[i0:i1, None] * p_1d_conj[None, i0:i1]) * barr[i0:i1, i0:i1]

        # Clamp sample radius slightly inside unit circle to avoid boundary dropoff
        r_p = np.hypot(self.u_p, self.v_p)
        r_safe = 1.0 - 0.75 / g["r_pix"]
        scale = np.where(r_p > r_safe, r_safe / np.maximum(r_p, 1.0e-30), 1.0)
        cs = g["cs"]
        du = cs[1] - cs[0]
        iu = (self.u_p * scale - cs[0]) / du
        iv = (self.v_p * scale - cs[0]) / du
        f_re = map_coordinates(f_sub.real, [iu, iv], order=1, mode="nearest")
        f_im = map_coordinates(f_sub.imag, [iu, iv], order=1, mode="nearest")
        return f_re + 1j * f_im

    def forward_slepian_field(
        self,
        xld: float,
        yld: float,
        xp: float,
        yp: float,
        use_richardson: bool | None = None,
    ) -> np.ndarray:
        """Compute forward Slepian field vector e(xld, yld) in C^K via 2D-FFT 4QPM."""
        use_r = self.use_richardson_ep if use_richardson is None else bool(use_richardson)
        gf = self._fine_grid
        f_fine = self.fqpm_lyot_field_fft(xld, yld, grid=gf)
        g_fine = self._eval_g_lyot_on_pts(xp, yp, gf["u_pix"], gf["v_pix"])
        e_fine = g_fine.conj().T @ (gf["w_pix"] * f_fine)
        if not use_r or self._coarse_grid is None:
            return e_fine
        gc = self._coarse_grid
        f_coarse = self.fqpm_lyot_field_fft(xld, yld, grid=gc)
        g_coarse = self._eval_g_lyot_on_pts(xp, yp, gc["u_pix"], gc["v_pix"])
        e_coarse = g_coarse.conj().T @ (gc["w_pix"] * f_coarse)
        return 2.0 * e_fine - e_coarse

    def build_adjoint_pupil_matrix(
        self,
        xp: float,
        yp: float,
    ) -> tuple[np.ndarray, float]:
        """Back-propagate all K Slepian modes Q_K through 2D-FFT 4QPM to entrance pupil."""
        gf = self._fine_grid
        g_lyot = self._eval_g_lyot_on_pts(xp, yp, gf["u_pix"], gf["v_pix"])
        gram = g_lyot.conj().T @ (gf["w_pix"][:, None] * g_lyot)
        gram_ref = np.diag(self.S_sl[: self.K] ** 2)
        gram_err = float(
            np.linalg.norm(gram - gram_ref) / max(np.linalg.norm(gram_ref), 1.0e-30)
        )
        g_pup = self._propagate_4qpm_fft_batch(g_lyot, gf, batch_sz=15)
        return g_pup, gram_err

    def build_adjoint_pupil_field(
        self,
        w_slep: np.ndarray,
        xp: float,
        yp: float,
    ) -> tuple[np.ndarray, float]:
        """Back-propagate a single Slepian vector w_slep in C^K to entrance pupil."""
        gf = self._fine_grid
        w_ap = (self.Q_K @ w_slep)[:, None]
        g_lyot = self._eval_g_lyot_on_pts(
            xp, yp, gf["u_pix"], gf["v_pix"], modes_ap=w_ap
        )
        norm_fft = float(np.real(np.sum(gf["w_pix"] * (np.abs(g_lyot[:, 0]) ** 2))))
        norm_ref = float(np.sum((self.S_sl[: self.K] ** 2) * (np.abs(w_slep) ** 2)))
        rel_err = abs(norm_fft - norm_ref) / max(norm_ref, 1.0e-30)
        g_pup = self._propagate_4qpm_fft_batch(g_lyot, gf, batch_sz=1)[:, 0]
        return g_pup, rel_err

    def eval_sky_coupling_pts(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        g_pup: np.ndarray,
        chunk_size: int = 512,
    ) -> np.ndarray:
        """Evaluate sky coupling efficiency T_w(x, y) = |<g_pup, exp(i pi (x u + y v))>|^2."""
        if len(g_pup) == len(self.u_pix):
            u_q, v_q, w_q = self.u_pix, self.v_pix, self.w_pix
        else:
            u_q, v_q, w_q = self.u_p, self.v_p, self.w_p
        wg_conj = w_q * np.conj(g_pup)
        out = np.empty(len(xs), dtype=np.float64)
        for i0 in range(0, len(xs), chunk_size):
            xc = xs[i0 : i0 + chunk_size]
            yc = ys[i0 : i0 + chunk_size]
            phase = 1j * math.pi * (
                xc[:, None] * u_q[None, :] + yc[:, None] * v_q[None, :]
            )
            out[i0 : i0 + chunk_size] = np.abs(np.exp(phase) @ wg_conj) ** 2
        return out

    def build_scene_matrices(
        self,
        rho_p: float,
        r_star: float,
        disk_pa_deg: float = 45.0,
        incl_deg: float = EXOZODI_INCL_DEG,
        alpha: float = EXOZODI_ALPHA,
        r_in_hz: float = EXOZODI_R_IN_HZ,
        r_out_hz: float = EXOZODI_R_OUT_HZ,
        ez_nr: int | None = None,
        ez_na: int | None = None,
    ) -> dict[str, Any]:
        """Build Slepian-space e_p, C_star, C_zodi, and 1-zodi C_ez for wide separation."""
        xp = rho_p / math.sqrt(2.0)
        yp = xp
        f_ap_k = self.shifted_slepian_fourier_op(xp, yp)

        # Planet field in C^K (high-res 2D-FFT 4QPM with optional Richardson extrapolation)
        e_p = self.forward_slepian_field(xp, yp, xp, yp)

        # Exact Chebyshev stellar disk covariance C_star on fine (64, 192) quadrature
        xs_s, ys_s, w_s = disk_quadrature(8, 24, radius=r_star)
        d_star = min(
            self.max_deg_star,
            max(14, int(math.ceil(4.5 * math.pi * max(r_star, 0.01))) + 8),
        )
        f_star_lyot = self.fqpm_lyot_field_batch(xs_s, ys_s, deg_cap=d_star)
        s_mat = f_ap_k @ (
            self.sqrt_wp[:, None] * (f_star_lyot * np.sqrt(w_s)[None, :])
        )
        c_star = s_mat @ s_mat.conj().T
        c_star = 0.5 * (c_star + c_star.conj().T)

        # Adjoint back-propagation matrix G_pup on antialiased FFT pupil grid
        g_pup, max_fit_resid = self.build_adjoint_pupil_matrix(xp, yp)
        c_zodi = (4.0 / math.pi) * (g_pup.conj().T @ (self.w_pix[:, None] * g_pup))
        c_zodi = 0.5 * (c_zodi + c_zodi.conj().T)

        # Inclined 1-zodi exozodi covariance C_ez in C^{K x K}
        if ez_nr is None and ez_na is None and rho_p > 4.2:
            xs_ez, ys_ez, wt_ez, _ = exozodi_disk_quadrature_3panel(
                hz_ld=rho_p,
                r_in_hz=r_in_hz,
                r_out_hz=r_out_hz,
                alpha=alpha,
                incl_deg=incl_deg,
                disk_pa_deg=disk_pa_deg,
            )
        else:
            xs_ez, ys_ez, wt_ez, _ = exozodi_disk_quadrature(
                hz_ld=rho_p,
                r_in_hz=r_in_hz,
                r_out_hz=r_out_hz,
                alpha=alpha,
                incl_deg=incl_deg,
                disk_pa_deg=disk_pa_deg,
                nr=48 if ez_nr is None else ez_nr,
                na=72 if ez_na is None else ez_na,
            )
        gw = g_pup.conj().T * self.w_pix[None, :]
        e_ez = np.empty((self.K, len(xs_ez)), dtype=np.complex128)
        for i0 in range(0, len(xs_ez), 256):
            xc = xs_ez[i0 : i0 + 256]
            yc = ys_ez[i0 : i0 + 256]
            phase = 1j * math.pi * (
                self.u_pix[:, None] * xc[None, :] + self.v_pix[:, None] * yc[None, :]
            )
            e_ez[:, i0 : i0 + 256] = gw @ np.exp(phase)
        c_ez = (e_ez * wt_ez[None, :]) @ e_ez.conj().T
        c_ez = 0.5 * (c_ez + c_ez.conj().T)

        return {
            "rho_p": float(rho_p),
            "r_star": float(r_star),
            "xp": float(xp),
            "yp": float(yp),
            "e_p": e_p,
            "C_star": c_star,
            "C_zodi": c_zodi,
            "C_ez": c_ez,
            "G_pup": g_pup,
            "F_ap_K": f_ap_k,
            "S_mat": s_mat,
            "adjoint_max_fit_resid": max_fit_resid,
        }


def _mefs_mode_metrics(
    w: np.ndarray,
    e_p: np.ndarray,
    c_star: np.ndarray,
    c_zodi: np.ndarray,
    c_ez: np.ndarray,
    f_star: float,
    f_p: float,
    i_zodi: float,
    i_ez3z: float,
    dark: float,
) -> dict[str, Any]:
    """Compute exact throughput, background rates, SNR^2, t_10, and variance fractions."""
    eta_p = float(abs(np.vdot(w, e_p)) ** 2)
    eta_star = float(np.real(np.vdot(w, c_star @ w)))
    omega_zodi = float(np.real(np.vdot(w, c_zodi @ w)))
    omega_ez1z = float(np.real(np.vdot(w, c_ez @ w)))

    p_rate = f_p * eta_p
    s_rate = f_star * eta_star
    z_rate = i_zodi * omega_zodi
    ez_rate = i_ez3z * omega_ez1z
    d_rate = float(dark)
    tot_var = p_rate + s_rate + z_rate + ez_rate + d_rate
    snr_1s_sq = (p_rate ** 2) / tot_var if tot_var > 0.0 else 0.0
    t_10 = 100.0 / snr_1s_sq if snr_1s_sq > 0.0 else math.inf

    inv_var = 1.0 / tot_var if tot_var > 0.0 else 0.0
    return {
        "w": w,
        "eta_p": eta_p,
        "eta_star": eta_star,
        "raw_contrast": eta_p / max(eta_star, 1.0e-300),
        "omega_zodi": omega_zodi,
        "omega_ez1z": omega_ez1z,
        "p_rate": p_rate,
        "star_rate": s_rate,
        "zodi_rate": z_rate,
        "ez_rate": ez_rate,
        "dark_rate": d_rate,
        "total_var_rate": tot_var,
        "snr_1s_sq": snr_1s_sq,
        "t_10": t_10,
        "frac_planet": p_rate * inv_var,
        "frac_star": s_rate * inv_var,
        "frac_zodi": z_rate * inv_var,
        "frac_ez": ez_rate * inv_var,
        "frac_dark": d_rate * inv_var,
    }


def solve_mefs_max_snr(
    e_p: np.ndarray,
    C_star: np.ndarray,
    C_zodi: np.ndarray,
    C_ez: np.ndarray,
    f_star: float,
    f_p: float,
    i_zodi: float,
    i_ez3z: float,
    dark: float,
) -> dict[str, Any]:
    """Solve global SNR-optimal single-mode projection w over unit sphere in C^K."""
    k_dim = len(e_p)
    m_bg = (
        f_star * C_star
        + i_zodi * C_zodi
        + i_ez3z * C_ez
        + dark * np.eye(k_dim, dtype=np.complex128)
    )
    m_bg = 0.5 * (m_bg + m_bg.conj().T)
    evals, vecs = np.linalg.eigh(m_bg)
    mu = np.maximum(evals, 0.0)
    a = vecs.conj().T @ e_p
    a2 = np.abs(a) ** 2

    def eval_lam(lam: float) -> tuple[float, float, float]:
        g = 1.0 / (1.0 + lam * mu)
        den = float(np.sum(a2 * (g ** 2)))
        p_val = (float(np.sum(a2 * g)) ** 2) / den
        b_val = float(np.sum(mu * a2 * (g ** 2))) / den
        tot = f_p * p_val + b_val
        snr2 = ((f_p * p_val) ** 2) / tot if tot > 0.0 else 0.0
        return snr2, p_val, b_val

    lam_grid = np.geomspace(1.0e-12, 1.0e18, 400)
    snrs = np.array([eval_lam(float(lam))[0] for lam in lam_grid])
    snr0, p0, b0 = eval_lam(0.0)
    i_best = int(np.argmax(snrs))
    lo_u = math.log10(float(lam_grid[max(0, i_best - 1)]))
    hi_u = math.log10(float(lam_grid[min(len(lam_grid) - 1, i_best + 1)]))

    res = minimize_scalar(
        lambda u: -eval_lam(10.0 ** u)[0],
        bounds=(lo_u, hi_u),
        method="bounded",
        options={"xatol": 1.0e-12},
    )
    u_opt = float(res.x)
    snr_opt, p_opt, b_opt = eval_lam(10.0 ** u_opt)

    def kkt_fn(u: float) -> float:
        lam = 10.0 ** u
        _, pv, bv = eval_lam(lam)
        return lam * (f_p * pv + bv) - 1.0

    # Refine to machine precision on the KKT fixed-point equation lam == 1/(f_p*p + b)
    if (f_p * p_opt + b_opt) > 0.0:
        u_kkt_est = math.log10(1.0 / (f_p * p_opt + b_opt))
        for center_u in (u_opt, u_kkt_est):
            bracketed = False
            for hw in (1.0e-4, 1.0e-2, 0.5, 5.0):
                ua = max(-16.0, center_u - hw)
                ub = min(22.0, center_u + hw)
                if kkt_fn(ua) * kkt_fn(ub) <= 0.0:
                    u_cand = float(brentq(kkt_fn, ua, ub, xtol=1.0e-15, rtol=1.0e-15))
                    snr_cand, _, _ = eval_lam(10.0 ** u_cand)
                    if snr_cand >= snr_opt * (1.0 - 1.0e-14):
                        u_opt = u_cand
                        snr_opt = snr_cand
                    bracketed = True
                    break
            if bracketed:
                break

    lam_opt = 10.0 ** u_opt
    snr_opt, p_opt, b_opt = eval_lam(lam_opt)
    if snr0 > snr_opt * (1.0 + 1.0e-15):
        lam_opt = 0.0
        snr_opt, p_opt, b_opt = snr0, p0, b0

    v = vecs @ (a / (1.0 + lam_opt * mu))
    w_opt = v / np.linalg.norm(v)
    tot_opt = f_p * p_opt + b_opt
    kkt_lam = (1.0 / tot_opt) if tot_opt > 0.0 else math.inf
    kkt_rel_err = (
        abs(lam_opt - kkt_lam) / max(lam_opt, 1.0e-300)
        if np.isfinite(kkt_lam)
        else 0.0
    )

    out = _mefs_mode_metrics(
        w_opt, e_p, C_star, C_zodi, C_ez, f_star, f_p, i_zodi, i_ez3z, dark
    )
    out["lam_opt"] = float(lam_opt)
    out["kkt_lam"] = float(kkt_lam)
    out["kkt_rel_err"] = float(kkt_rel_err)
    return out


def solve_mefs_fixed_contrast(
    e_p: np.ndarray,
    C_star: np.ndarray,
    C_zodi: np.ndarray,
    C_ez: np.ndarray,
    target_contrast: float = 1.0e9,
    f_star: float = 0.0,
    f_p: float = 0.0,
    i_zodi: float = 0.0,
    i_ez3z: float = 0.0,
    dark: float = 0.0,
    mode: str = "ratio",
) -> dict[str, Any]:
    """Solve fixed raw-contrast MEFS projection w(lam) = (I + lam C_star)^{-1} e_p / ||.||."""
    c_herm = 0.5 * (C_star + C_star.conj().T)
    evals, vecs = np.linalg.eigh(c_herm)
    evals_star = np.maximum(evals, 0.0)
    p_proj = vecs.conj().T @ e_p
    p_pow = np.abs(p_proj) ** 2

    def eval_at(lam: float) -> tuple[float, float, float]:
        inv1 = 1.0 / (1.0 + lam * evals_star)
        den = float(np.sum(p_pow * (inv1 ** 2)))
        ep_v = (float(np.sum(p_pow * inv1)) ** 2) / den
        es_v = float(np.sum(evals_star * p_pow * (inv1 ** 2))) / den
        metric = (
            (ep_v / max(es_v, 1.0e-300))
            if mode == "ratio"
            else (1.0 / max(es_v, 1.0e-300))
        )
        return ep_v, es_v, metric

    _, _, m0 = eval_at(0.0)
    if m0 >= target_contrast:
        lam_opt = 0.0
    else:
        lo, hi = -4.0, 26.0
        for _ in range(110):
            mid = 0.5 * (lo + hi)
            _, _, m_mid = eval_at(10.0 ** mid)
            if m_mid < target_contrast:
                lo = mid
            else:
                hi = mid
        lam_opt = 10.0 ** (0.5 * (lo + hi))

    v = vecs @ (p_proj / (1.0 + lam_opt * evals_star))
    w_opt = v / np.linalg.norm(v)
    out = _mefs_mode_metrics(
        w_opt, e_p, C_star, C_zodi, C_ez, f_star, f_p, i_zodi, i_ez3z, dark
    )
    out["lam_opt"] = float(lam_opt)
    return out


def solve_mefs_naive(
    e_p: np.ndarray,
    C_star: np.ndarray,
    C_zodi: np.ndarray,
    C_ez: np.ndarray,
    f_star: float = 0.0,
    f_p: float = 0.0,
    i_zodi: float = 0.0,
    i_ez3z: float = 0.0,
    dark: float = 0.0,
) -> dict[str, Any]:
    """Evaluate naive matched-filter projection w = e_p / ||e_p||."""
    w_naive = e_p / np.linalg.norm(e_p)
    return _mefs_mode_metrics(
        w_naive, e_p, C_star, C_zodi, C_ez, f_star, f_p, i_zodi, i_ez3z, dark
    )


# -----------------------------------------------------------------------------
# 2. Exact Zernike-Vortex (VVC4, VVC6) + IFS Engine
# -----------------------------------------------------------------------------
def zernike_R(
    n_deg: int,
    m_abs: int,
    r: np.ndarray | float,
) -> np.ndarray | float:
    """Exact Zernike radial polynomial R_N^m(r) = (-1)^k r^m P_k^{(m, 0)}(1 - 2 r^2)."""
    k = (n_deg - m_abs) // 2
    return ((-1.0) ** k) * (r ** m_abs) * eval_jacobi(k, m_abs, 0, 1.0 - 2.0 * (r ** 2))


def vvc_lyot_field(
    charge: int,
    sep: float,
    phi0: float,
    r_nodes: np.ndarray,
    phis: np.ndarray,
    Nmax: int = 64,
) -> np.ndarray:
    """Exact off-axis Lyot-plane complex field for even-charge vortex coronagraph.

    Evaluated on polar grid (r_nodes, phis) with r_nodes <= R_L <= 1.0, returning shape
    (len(r_nodes), len(phis)).
    """
    r_arr = np.asarray(r_nodes, dtype=np.float64)
    p_arr = np.asarray(phis, dtype=np.float64)
    if sep == 0.0:
        return np.zeros((len(r_arr), len(p_arr)), dtype=np.complex128)

    pq = math.pi * sep
    j_vals = jv(np.arange(1, Nmax + 2), pq) / pq
    m_min = charge - Nmax
    m_max = Nmax
    ang_modes = np.zeros((m_max - m_min + 1, len(r_arr)), dtype=np.complex128)

    for idx_m, mp in enumerate(range(m_min, m_max + 1)):
        m_in = mp - charge
        n_start = max(abs(mp), abs(m_in))
        if (n_start - abs(mp)) % 2 != 0:
            n_start += 1
        if n_start > Nmax:
            continue
        pref_m = (1j ** abs(mp)) * np.exp(-1j * m_in * phi0)
        acc = np.zeros(len(r_arr), dtype=np.complex128)
        for n_deg in range(n_start, Nmax + 1, 2):
            kp = (n_deg - abs(mp)) // 2
            coeff = 2.0 * (n_deg + 1) * ((-1.0) ** kp) * j_vals[n_deg] * pref_m
            acc += coeff * zernike_R(n_deg, abs(mp), r_arr)
        ang_modes[idx_m] = acc

    mp_arr = np.arange(m_min, m_max + 1)
    exp_ang = np.exp(1j * mp_arr[:, None] * p_arr[None, :])
    return ang_modes.T @ exp_ang


def _vvc_hankel_radial_eval(
    q_arr: np.ndarray,
    R_L: float = 1.0,
    Nmax: int = 72,
    nr_lyot: int = 64,
) -> tuple[np.ndarray | None, dict[tuple[int, int], np.ndarray] | None]:
    """Compute radial Hankel integrals h_{N, |m'|}(q; R_L) for R_L in (0, 1]."""
    q_vec = np.asarray(q_arr, dtype=np.float64)
    pq = math.pi * q_vec
    nz = pq > 0.0

    if abs(R_L - 1.0) < 1.0e-14:
        h_n = np.zeros((Nmax + 1, len(q_vec)), dtype=np.float64)
        for n_deg in range(Nmax + 1):
            h_n[n_deg, nz] = math.sqrt(math.pi) * jv(n_deg + 1, pq[nz]) / pq[nz]
        h_n[0, ~nz] = 0.5 * math.sqrt(math.pi)
        return h_n, None

    u_gl, w_gl = np.polynomial.legendre.leggauss(nr_lyot)
    r_gl = 0.5 * R_L * (u_gl + 1.0)
    w_r = 0.5 * R_L * w_gl * r_gl
    pq_r = math.pi * q_vec[:, None] * r_gl[None, :]
    h_dict: dict[tuple[int, int], np.ndarray] = {}
    for m_abs in range(0, Nmax + 1):
        jm = jv(m_abs, pq_r) * w_r[None, :]
        n_vals = np.arange(m_abs, Nmax + 1, 2)
        rmat = np.array(
            [((-1.0) ** ((n - m_abs) // 2)) * zernike_R(n, m_abs, r_gl) for n in n_vals]
        )
        vals = math.sqrt(math.pi) * (rmat @ jm.T)
        for idx, n_deg in enumerate(n_vals):
            h_dict[(int(n_deg), m_abs)] = vals[idx]
    return None, h_dict


def vvc_psf_points(
    charge: int,
    sep: float,
    phi0: float,
    x_fp: np.ndarray,
    y_fp: np.ndarray,
    R_L: float = 1.0,
    Nmax: int = 72,
    nr_lyot: int = 64,
) -> np.ndarray:
    """Evaluate exact VVC focal-plane PSF intensity |E_fp(x, y)|^2 at (x_fp, y_fp)."""
    x_vec = np.asarray(x_fp, dtype=np.float64)
    y_vec = np.asarray(y_fp, dtype=np.float64)
    if sep == 0.0:
        return np.zeros(len(x_vec), dtype=np.float64)

    q = np.hypot(x_vec, y_vec)
    psi = np.arctan2(y_vec, x_vec)
    h_n, h_dict = _vvc_hankel_radial_eval(q, R_L=R_L, Nmax=Nmax, nr_lyot=nr_lyot)

    pq_s = math.pi * sep
    j_rho = jv(np.arange(1, Nmax + 2), pq_s) / pq_s
    e_fp = np.zeros(len(q), dtype=np.complex128)
    for mp in range(charge - Nmax, Nmax + 1):
        n_start = max(abs(mp), abs(mp - charge))
        if (n_start - abs(mp)) % 2 != 0:
            n_start += 1
        if n_start > Nmax:
            continue
        rad_sum = np.zeros(len(q), dtype=np.float64)
        for n_deg in range(n_start, Nmax + 1, 2):
            if h_n is not None:
                h_val = h_n[n_deg]
            else:
                assert h_dict is not None
                h_val = h_dict[(n_deg, abs(mp))]
            rad_sum += 2.0 * (n_deg + 1) * j_rho[n_deg] * h_val
        e_fp += np.exp(1j * (mp * (psi - phi0) + charge * phi0)) * rad_sum
    return np.abs(e_fp) ** 2


def vvc_star_psf_radial(
    charge: int,
    r_star: float,
    q_arr: np.ndarray,
    R_L: float = 1.0,
    Nmax: int = 40,
    nr_lyot: int = 96,
) -> np.ndarray:
    """Evaluate exact radially symmetric uniform stellar disk intensity at radii q_arr.

    Uses 8-point radial Gauss-Legendre quadrature on the stellar disk [0, r_star].
    """
    q_vec = np.asarray(q_arr, dtype=np.float64)
    if r_star <= 0.0:
        return np.zeros(len(q_vec), dtype=np.float64)

    u_gl, w_gl = np.polynomial.legendre.leggauss(8)
    rho_nodes = r_star * np.sqrt(0.5 * (u_gl + 1.0))
    rho_wts = 0.5 * w_gl
    pq_s = math.pi * rho_nodes
    j_rho = np.array([jv(n + 1, pq_s) / pq_s for n in range(Nmax + 1)])

    h_n, h_dict = _vvc_hankel_radial_eval(q_vec, R_L=R_L, Nmax=Nmax, nr_lyot=nr_lyot)
    i_out = np.zeros(len(q_vec), dtype=np.float64)
    for mp in range(charge - Nmax, Nmax + 1):
        n_start = max(abs(mp), abs(mp - charge))
        if (n_start - abs(mp)) % 2 != 0:
            n_start += 1
        if n_start > Nmax:
            continue
        amp = np.zeros((len(rho_nodes), len(q_vec)), dtype=np.float64)
        for n_deg in range(n_start, Nmax + 1, 2):
            if h_n is not None:
                h_val = h_n[n_deg]
            else:
                assert h_dict is not None
                h_val = h_dict[(n_deg, abs(mp))]
            amp += 2.0 * (n_deg + 1) * np.outer(j_rho[n_deg], h_val)
        i_out += np.sum(rho_wts[:, None] * (amp ** 2), axis=0)
    return i_out


def vvc_throughput(
    charge: int,
    sep: float,
    R_L: float = 1.0,
    Nmax: int = 72,
) -> float:
    """Compute total Lyot-plane energy throughput T_VVC(sep, R_L) for a point source."""
    if sep == 0.0:
        return 0.0
    if abs(R_L - 1.0) < 1.0e-14:
        pq = math.pi * sep
        total = 0.0
        for n_deg in range(charge // 2, Nmax + 1):
            n_mp = n_deg - charge // 2 + 1
            total += 4.0 * (n_deg + 1) * n_mp * ((jv(n_deg + 1, pq) / pq) ** 2)
        return float(total)

    nr_l = max(48, (Nmax // 2) + 16)
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr_l)
    r_nodes = R_L * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = (R_L ** 2) * 0.5 * w_gl
    pq_s = math.pi * sep
    j_vals = jv(np.arange(1, Nmax + 2), pq_s) / pq_s
    total = 0.0
    for mp in range(charge - Nmax, Nmax + 1):
        n_start = max(abs(mp), abs(mp - charge))
        if (n_start - abs(mp)) % 2 != 0:
            n_start += 1
        if n_start > Nmax:
            continue
        acc = np.zeros(len(r_nodes), dtype=np.float64)
        for n_deg in range(n_start, Nmax + 1, 2):
            kp = (n_deg - abs(mp)) // 2
            acc += 2.0 * (n_deg + 1) * ((-1.0) ** kp) * j_vals[n_deg] * zernike_R(
                n_deg, abs(mp), r_nodes
            )
        total += float(np.sum(r_wts * (acc ** 2)))
    return float(total)


def _vvc_throughput_vec(
    charge: int,
    sep_arr: np.ndarray,
    R_L: float = 1.0,
    Nmax: int = 124,
) -> np.ndarray:
    """Vectorized T_VVC(sep, R_L) over an array of source separations."""
    seps = np.asarray(sep_arr, dtype=np.float64)
    if abs(R_L - 1.0) < 1.0e-14:
        pq = math.pi * seps
        out = np.zeros_like(seps)
        nz = pq > 0.0
        for n_deg in range(charge // 2, Nmax + 1):
            n_mp = n_deg - charge // 2 + 1
            out[nz] += 4.0 * (n_deg + 1) * n_mp * ((jv(n_deg + 1, pq[nz]) / pq[nz]) ** 2)
        return out

    nr_l = max(64, (Nmax // 2) + 20)
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr_l)
    r_nodes = R_L * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = (R_L ** 2) * 0.5 * w_gl
    pq_s = math.pi * seps
    j_vals = np.zeros((len(seps), Nmax + 1), dtype=np.float64)
    nz = seps > 0.0
    for n_deg in range(Nmax + 1):
        j_vals[nz, n_deg] = jv(n_deg + 1, pq_s[nz]) / pq_s[nz]

    total = np.zeros(len(seps), dtype=np.float64)
    for mp in range(charge - Nmax, Nmax + 1):
        n_start = max(abs(mp), abs(mp - charge))
        if (n_start - abs(mp)) % 2 != 0:
            n_start += 1
        if n_start > Nmax:
            continue
        acc = np.zeros((len(seps), len(r_nodes)), dtype=np.float64)
        for n_deg in range(n_start, Nmax + 1, 2):
            kp = (n_deg - abs(mp)) // 2
            rad = zernike_R(n_deg, abs(mp), r_nodes)
            acc += (
                2.0 * (n_deg + 1) * ((-1.0) ** kp)
            ) * j_vals[:, n_deg : n_deg + 1] * rad[None, :]
        total += np.sum(r_wts[None, :] * (acc ** 2), axis=1)
    return total


def vvc_zodi_unit(
    charge: int,
    q_arr: np.ndarray,
    R_L: float = 1.0,
    Nmax: int = 60,
) -> np.ndarray:
    """Exact uniform zodiacal intensity I_zodi_unit(q) in units of surface brightness.

    For R_L = 1.0, exact reciprocity holds: I_zodi_unit(q) = T_VVC(rho = q).
    For R_L < 1.0, evaluates exact Parseval energy inside entrance pupil r <= 1 via
    analytic interior Zernike sum (r < R_L) plus Weber-Schafheitlin annular integral
    (R_L < r <= 1), converging exponentially in Nmax.
    """
    q_vec = np.asarray(q_arr, dtype=np.float64)
    pq_l = math.pi * q_vec * R_L
    j_ql = np.zeros((Nmax + 1, len(q_vec)), dtype=np.float64)
    nz = pq_l > 0.0
    for n_deg in range(Nmax + 1):
        j_ql[n_deg, nz] = jv(n_deg + 1, pq_l[nz]) / pq_l[nz]
    j_ql[0, ~nz] = 0.5

    part1 = np.zeros(len(q_vec), dtype=np.float64)
    for n_deg in range(charge // 2, Nmax + 1):
        n_mp = n_deg - charge // 2 + 1
        part1 += (R_L ** 2) * 4.0 * (n_deg + 1) * n_mp * (j_ql[n_deg] ** 2)

    if abs(R_L - 1.0) < 1.0e-14:
        return part1

    u_gl, w_gl = np.polynomial.legendre.leggauss(24)
    r_ann = 0.5 * (1.0 - R_L) * u_gl + 0.5 * (1.0 + R_L)
    w_ann = 0.5 * (1.0 - R_L) * w_gl * (2.0 * r_ann)
    x_ratio = (R_L / r_ann) ** 2

    part2 = np.zeros(len(q_vec), dtype=np.float64)
    for mp in range(-(Nmax + charge), Nmax + charge + 1):
        m_in = mp + charge
        n_min = abs(m_in)
        if abs(mp) <= n_min or (abs(mp) - n_min) % 2 != 0:
            continue
        n_top = min(Nmax, abs(mp) - 2)
        if n_top < n_min:
            continue
        field_ann = np.zeros((len(r_ann), len(q_vec)), dtype=np.float64)
        for n_deg in range(n_min, n_top + 1, 2):
            p_ord = (abs(mp) - n_deg - 2) // 2
            pref_ws = math.exp(
                gammaln(0.5 * (n_deg + abs(mp) + 2))
                - gammaln(n_deg + 2.0)
                - gammaln(p_ord + 1.0)
            )
            g_r = ((R_L / r_ann) ** (n_deg + 2)) * pref_ws * hyp2f1(
                0.5 * (n_deg + abs(mp) + 2), -p_ord, n_deg + 2.0, x_ratio
            )
            field_ann += np.outer(g_r, 2.0 * (n_deg + 1) * j_ql[n_deg])
        part2 += np.sum(w_ann[:, None] * (field_ann ** 2), axis=0)
    return part1 + part2


class VvcIfsEngine:
    """Exact Zernike-Vortex coronagraph coupled to a 45 x 45 square-lenslet IFS."""

    def __init__(
        self,
        charge: int,
        R_L: float = 1.0,
        Nmax: int = 76,
        n_lenslets: int = IFS_N_LENSLETS,
        fov_half_ld: float = IFS_FOV_HALF_LD,
        sub_gl: int = IFS_SUB_GL,
        shift_x: float = 0.0,
        shift_y: float = 0.0,
        build_exozodi_bank: bool = True,
        source_engine: "VvcIfsEngine | None" = None,
        nr_lyot: int | None = None,
    ) -> None:
        self.charge = int(charge)
        self.R_L = float(R_L)
        self.Nmax = int(Nmax)
        self.n_lenslets = int(n_lenslets)
        self.fov_half_ld = float(fov_half_ld)
        self.pitch = (2.0 * fov_half_ld) / n_lenslets
        self.sub_gl = int(sub_gl)
        self.shift_x = float(shift_x)
        self.shift_y = float(shift_y)
        self.nr_lyot = (
            int(nr_lyot) if nr_lyot is not None else (96 if self.Nmax >= 100 else 64)
        )

        # Build 45 x 45 x 4 x 4 sub-lenslet Gauss-Legendre quadrature grid
        u_sub, w_sub = np.polynomial.legendre.leggauss(sub_gl)
        cx = -fov_half_ld + (np.arange(n_lenslets) + 0.5) * self.pitch + shift_x
        cy = -fov_half_ld + (np.arange(n_lenslets) + 0.5) * self.pitch + shift_y
        self.sub_x_1d = (cx[:, None] + 0.5 * self.pitch * u_sub[None, :]).ravel()
        self.sub_y_1d = (cy[:, None] + 0.5 * self.pitch * u_sub[None, :]).ravel()
        wx_1d = np.tile(0.5 * self.pitch * w_sub, n_lenslets)
        wy_1d = np.tile(0.5 * self.pitch * w_sub, n_lenslets)
        self.w_2d = np.outer(wx_1d, wy_1d)
        self.gx, self.gy = np.meshgrid(self.sub_x_1d, self.sub_y_1d, indexing="ij")
        self.q_grid_2d = np.hypot(self.gx, self.gy)
        self.psi_grid_2d = np.arctan2(self.gy, self.gx)

        can_reuse = (
            source_engine is not None
            and source_engine.charge == self.charge
            and abs(source_engine.R_L - self.R_L) < 1.0e-12
            and source_engine.Nmax >= self.Nmax
            and float(source_engine._q_spl_grid[-1]) >= float(np.max(self.q_grid_2d))
        )
        if can_reuse:
            assert source_engine is not None
            self._q_spl_grid = source_engine._q_spl_grid
            self._mp_vals = source_engine._mp_vals
            self._h_spl = source_engine._h_spl
            self._m_mat = source_engine._m_mat
            self._h_all_spl = source_engine._h_all_spl
            self._h_all_vals = source_engine._h_all_vals
            self._row_n = source_engine._row_n
            self._row_m = source_engine._row_m
            self._m_nm = source_engine._m_nm
            self._bank_rhos = source_engine._bank_rhos
            self._bank_u = source_engine._bank_u
            self._bank_v = source_engine._bank_v
            self._bank_coeffs = source_engine._bank_coeffs
        else:
            q_max = float(np.max(self.q_grid_2d)) + 0.5
            n_q_spl = max(541, int(math.ceil(q_max / 0.02)) + 1)
            self._q_spl_grid = np.linspace(0.0, q_max, n_q_spl)
            self._init_radial_splines()
            self._bank_rhos = None
            self._bank_u = None
            self._bank_v = None
            self._bank_coeffs = None
            is_unshifted = (
                abs(self.shift_x) <= 1.0e-12 and abs(self.shift_y) <= 1.0e-12
            )
            if build_exozodi_bank and is_unshifted:
                self._build_exozodi_bank()

        # Precompute exact uniform zodi lenslet map (independent of planet position)
        z_nmax = max(60, self.Nmax)
        self.Z_unit = self._integrate_lenslets(
            vvc_zodi_unit(
                self.charge, self.q_grid_2d.ravel(), R_L=self.R_L, Nmax=z_nmax
            ).reshape(self.gx.shape)
        )

    @staticmethod
    def recommended_shift_x(rho_p: float) -> float:
        """Return lenslet-pitch-aligned horizontal ROI shift for wide separations."""
        return round(float(rho_p) * 3.0) / 3.0

    def _init_radial_splines(self) -> None:
        """Build 1D CubicSpline representation of h_{N, |m'|}(q; R_L)."""
        q_g = self._q_spl_grid
        mp_vals = np.arange(self.charge - self.Nmax, self.Nmax + 1)
        self._mp_vals = mp_vals

        if abs(self.R_L - 1.0) < 1.0e-14:
            h_n, _ = _vvc_hankel_radial_eval(q_g, R_L=1.0, Nmax=self.Nmax)
            self._h_spl = CubicSpline(q_g, h_n, axis=1)
            self._m_mat = np.zeros((len(mp_vals), self.Nmax + 1), dtype=np.float64)
            for idx, mp in enumerate(mp_vals):
                n0 = max(abs(mp), abs(mp - self.charge))
                if (n0 - abs(mp)) % 2 != 0:
                    n0 += 1
                for n_deg in range(n0, self.Nmax + 1, 2):
                    self._m_mat[idx, n_deg] = 2.0 * (n_deg + 1)
            self._h_all_spl = None
            self._h_all_vals = None
            self._row_n = None
            self._row_m = None
            self._m_nm = None
            return

        _, h_dict = _vvc_hankel_radial_eval(
            q_g, R_L=self.R_L, Nmax=self.Nmax, nr_lyot=self.nr_lyot
        )
        nm_pairs = sorted(h_dict.keys())  # type: ignore[union-attr]
        all_vals = np.array([h_dict[pair] for pair in nm_pairs])  # type: ignore[index]
        self._h_all_vals = all_vals
        self._h_all_spl = CubicSpline(q_g, all_vals, axis=1)
        self._row_n = np.array([pair[0] for pair in nm_pairs], dtype=np.int32)
        self._row_m = np.array([pair[1] for pair in nm_pairs], dtype=np.int32)
        nm_to_row = {pair: i for i, pair in enumerate(nm_pairs)}
        self._m_nm = np.zeros((len(mp_vals), len(nm_pairs)), dtype=np.float64)
        for idx_mp, mp in enumerate(mp_vals):
            n0 = max(abs(mp), abs(mp - self.charge))
            if (n0 - abs(mp)) % 2 != 0:
                n0 += 1
            for n_deg in range(n0, self.Nmax + 1, 2):
                self._m_nm[idx_mp, nm_to_row[(n_deg, abs(mp))]] = 2.0 * (n_deg + 1)
        self._h_spl = None
        self._m_mat = None

    def _eval_psf_from_splines(
        self,
        sep: float,
        q_pts: np.ndarray,
        psi_pts: np.ndarray,
    ) -> np.ndarray:
        """Evaluate exact VVC PSF at phi0=0 on arbitrary (q_pts, psi_pts) via splines."""
        if sep == 0.0:
            return np.zeros(len(q_pts), dtype=np.float64)
        pq_s = math.pi * sep
        j_rho = jv(np.arange(1, self.Nmax + 2), pq_s) / pq_s

        if self._h_spl is not None:
            h_val = self._h_spl(q_pts)
            w_mp = (self._m_mat * j_rho[None, :]) @ h_val
        else:
            h_all = self._h_all_spl(q_pts)  # type: ignore[misc]
            w_mp = (self._m_nm * j_rho[self._row_n][None, :]) @ h_all  # type: ignore[index]

        z = np.exp(1j * psi_pts)
        zc = np.conj(z)
        zero_idx = 0 - (self.charge - self.Nmax)
        e_fp = w_mp[zero_idx].astype(np.complex128)
        zp = z.copy()
        for mp in range(1, self.Nmax + 1):
            e_fp += w_mp[mp - (self.charge - self.Nmax)] * zp
            zp *= z
        zm = zc.copy()
        for mp in range(-1, self.charge - self.Nmax - 1, -1):
            e_fp += w_mp[mp - (self.charge - self.Nmax)] * zm
            zm *= zc
        return np.abs(e_fp) ** 2

    def _integrate_lenslets(self, sub_vals: np.ndarray) -> np.ndarray:
        """Integrate sub-lenslet 2D intensity map over each 4 x 4 lenslet block."""
        n_l = self.n_lenslets
        n_s = self.sub_gl
        return (sub_vals * self.w_2d).reshape(n_l, n_s, n_l, n_s).sum(axis=(1, 3))

    def _build_exozodi_bank(self) -> None:
        """Precompute peak-aligned 2D cubic B-spline PSF bank over [0.015, 20.5] l/D."""
        u_g = np.linspace(-31.0, 12.0, 431)
        v_g = np.linspace(0.0, 11.0, 111)
        uu, vv = np.meshgrid(u_g, v_g, indexing="ij")
        rhos = np.concatenate(
            [
                np.geomspace(0.015, 0.4, 15, endpoint=False),
                np.linspace(0.4, 2.5, 42, endpoint=False),
                np.linspace(2.5, 6.0, 28, endpoint=False),
                np.geomspace(6.0, 20.5, 25),
            ]
        )
        q_cap = float(np.max(self.q_grid_2d)) + 0.35
        coeffs = np.zeros((len(rhos), len(u_g), len(v_g)), dtype=np.float64)
        for k, rho in enumerate(rhos):
            x = rho + uu
            y = vv
            q = np.hypot(x, y)
            mask = q <= q_cap
            vals = np.zeros_like(q)
            if np.any(mask):
                psim = np.arctan2(y[mask], x[mask])
                vals[mask] = self._eval_psf_from_splines(float(rho), q[mask], psim)
            coeffs[k] = spline_filter(vals, order=3, mode="nearest")
        self._bank_rhos = rhos
        self._bank_u = u_g
        self._bank_v = v_g
        self._bank_coeffs = coeffs

    def planet_lenslets(self, xp: float, yp: float) -> np.ndarray:
        """Compute exact 45 x 45 lenslet-integrated planet PSF for source at (xp, yp)."""
        sep = math.hypot(xp, yp)
        phi0 = math.atan2(yp, xp)
        q_vec = self.q_grid_2d.ravel()
        psi_vec = (self.psi_grid_2d - phi0).ravel()
        vals = self._eval_psf_from_splines(sep, q_vec, psi_vec).reshape(self.gx.shape)
        return self._integrate_lenslets(vals)

    def star_lenslets(self, r_star: float) -> np.ndarray:
        """Compute exact 45 x 45 lenslet-integrated stellar leakage for disk radius r_star."""
        if r_star <= 0.0:
            return np.zeros((self.n_lenslets, self.n_lenslets), dtype=np.float64)
        n_star = min(self.Nmax, 40)
        q_vec = self.q_grid_2d.ravel()
        if self._h_spl is None and self._h_all_vals is None:
            vals = vvc_star_psf_radial(
                self.charge,
                r_star,
                q_vec,
                R_L=self.R_L,
                Nmax=n_star,
                nr_lyot=self.nr_lyot,
            ).reshape(self.gx.shape)
            return self._integrate_lenslets(vals)

        u_gl, w_gl = np.polynomial.legendre.leggauss(8)
        rho_nodes = r_star * np.sqrt(0.5 * (u_gl + 1.0))
        rho_wts = 0.5 * w_gl
        pq_s = math.pi * rho_nodes
        j_rho = np.array([jv(n + 1, pq_s) / pq_s for n in range(n_star + 1)])

        i_out = np.zeros(len(q_vec), dtype=np.float64)
        if self._h_spl is not None:
            h_n = self._h_spl(q_vec)[: n_star + 1]
            for mp in range(self.charge - n_star, n_star + 1):
                n0 = max(abs(mp), abs(mp - self.charge))
                if (n0 - abs(mp)) % 2 != 0:
                    n0 += 1
                if n0 > n_star:
                    continue
                n_arr = np.arange(n0, n_star + 1, 2)
                c_mat = 2.0 * (n_arr[:, None] + 1.0) * j_rho[n_arr]
                amp = c_mat.T @ h_n[n_arr]
                i_out += np.sum(rho_wts[:, None] * (amp ** 2), axis=0)
        else:
            assert self._h_all_vals is not None
            assert self._row_n is not None
            assert self._row_m is not None
            row_mask = self._row_n <= n_star
            h_sub = CubicSpline(
                self._q_spl_grid, self._h_all_vals[row_mask], axis=1
            )(q_vec)
            rn_sub = self._row_n[row_mask]
            rm_sub = self._row_m[row_mask]
            nm_to_sub = {
                (int(rn_sub[i]), int(rm_sub[i])): i for i in range(len(rn_sub))
            }
            for mp in range(self.charge - n_star, n_star + 1):
                n0 = max(abs(mp), abs(mp - self.charge))
                if (n0 - abs(mp)) % 2 != 0:
                    n0 += 1
                if n0 > n_star:
                    continue
                n_arr = np.arange(n0, n_star + 1, 2)
                rows = [nm_to_sub[(int(nd), abs(mp))] for nd in n_arr]
                c_mat = 2.0 * (n_arr[:, None] + 1.0) * j_rho[n_arr]
                amp = c_mat.T @ h_sub[rows]
                i_out += np.sum(rho_wts[:, None] * (amp ** 2), axis=0)
        return self._integrate_lenslets(i_out.reshape(self.gx.shape))

    def exozodi_lenslets_bank(
        self,
        rho_p: float,
        incl_deg: float = EXOZODI_INCL_DEG,
        alpha: float = EXOZODI_ALPHA,
        r_in_hz: float = EXOZODI_R_IN_HZ,
        r_out_hz: float = EXOZODI_R_OUT_HZ,
        nr: int = 48,
        na: int = 48,
    ) -> np.ndarray:
        """Compute 1-zodi inclined exozodi (PA = 0 deg) via precomputed peak-aligned bank."""
        if self._bank_coeffs is None:
            self._build_exozodi_bank()
        assert self._bank_rhos is not None
        assert self._bank_u is not None
        assert self._bank_v is not None
        assert self._bank_coeffs is not None

        symmetric_grid = (
            abs(self.shift_x) <= 1.0e-12 and abs(self.shift_y) <= 1.0e-12
        )
        t_gl, w_gl = np.polynomial.legendre.leggauss(nr)
        t_min = math.log(r_in_hz * rho_p)
        t_max = math.log(r_out_hz * rho_p)
        r_ez = np.exp(0.5 * (t_max - t_min) * t_gl + 0.5 * (t_max + t_min))
        wr_ez = 0.5 * (t_max - t_min) * w_gl

        n_ang = na // 4 if symmetric_grid else na
        dalpha = 2.0 * math.pi / na
        alphas = (np.arange(n_ang) + 0.5) * dalpha
        cos_i = math.cos(math.radians(incl_deg))
        rr, aa = np.meshgrid(r_ez, alphas, indexing="ij")
        xd = rr * np.cos(aa)
        yd = rr * np.sin(aa) * cos_i
        rho_sky = np.hypot(xd, yd).ravel()
        phi_sky = np.arctan2(yd, xd).ravel()
        wt_sky = (
            np.broadcast_to(wr_ez[:, None] * dalpha, rr.shape)
            * (rr ** 2)
            * ((rr / rho_p) ** alpha)
        ).ravel()

        rhos = self._bank_rhos
        u_g = self._bank_u
        v_g = self._bank_v
        du = u_g[1] - u_g[0]
        dv = v_g[1] - v_g[0]

        ez_acc = np.zeros_like(self.gx)
        for m in range(len(rho_sky)):
            r_m = float(rho_sky[m])
            phi = float(phi_sky[m])
            cp = math.cos(phi)
            sp = math.sin(phi)
            x_rot = self.gx * cp + self.gy * sp
            y_rot = np.abs(-self.gx * sp + self.gy * cp)
            u_q = (x_rot - r_m - u_g[0]) / du
            v_q = (y_rot - v_g[0]) / dv
            idx = int(np.searchsorted(rhos, r_m)) - 1
            k0 = min(max(idx - 1, 0), len(rhos) - 4)
            r0, r1, r2, r3 = rhos[k0], rhos[k0 + 1], rhos[k0 + 2], rhos[k0 + 3]
            w0 = ((r_m - r1) * (r_m - r2) * (r_m - r3)) / (
                (r0 - r1) * (r0 - r2) * (r0 - r3)
            )
            w1 = ((r_m - r0) * (r_m - r2) * (r_m - r3)) / (
                (r1 - r0) * (r1 - r2) * (r1 - r3)
            )
            w2 = ((r_m - r0) * (r_m - r1) * (r_m - r3)) / (
                (r2 - r0) * (r2 - r1) * (r2 - r3)
            )
            w3 = ((r_m - r0) * (r_m - r1) * (r_m - r2)) / (
                (r3 - r0) * (r3 - r1) * (r3 - r2)
            )
            sl = (
                w0 * self._bank_coeffs[k0]
                + w1 * self._bank_coeffs[k0 + 1]
                + w2 * self._bank_coeffs[k0 + 2]
                + w3 * self._bank_coeffs[k0 + 3]
            )
            pts = map_coordinates(
                sl,
                [u_q.ravel(), v_q.ravel()],
                order=3,
                mode="nearest",
                prefilter=False,
            ).reshape(self.gx.shape)
            ez_acc += wt_sky[m] * np.maximum(pts, 0.0)

        ez_lens = self._integrate_lenslets(ez_acc)
        if symmetric_grid:
            return ez_lens + ez_lens[::-1, :] + ez_lens[:, ::-1] + ez_lens[::-1, ::-1]
        return ez_lens

    def _exozodi_sky_nodes(
        self,
        rho_p: float,
        incl_deg: float,
        alpha: float,
        r_in_hz: float,
        r_out_hz: float,
        nr: int | None = None,
        na: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]:
        """Build log-polar (or 3-panel wide) exozodi sky quadrature nodes."""
        if nr is None and na is None and rho_p > 4.2:
            sym_xy = abs(self.shift_x) <= 1.0e-12 and abs(self.shift_y) <= 1.0e-12
            sym_y = (not sym_xy) and (abs(self.shift_y) <= 1.0e-12)
            fold = 4 if sym_xy else (2 if sym_y else 1)
            xd, yd, wt_sky, _ = exozodi_disk_quadrature_3panel(
                hz_ld=rho_p,
                r_in_hz=r_in_hz,
                r_out_hz=r_out_hz,
                alpha=alpha,
                incl_deg=incl_deg,
                disk_pa_deg=0.0,
                half_angle_offset=True,
                sym_fold=fold,
            )
            return xd, yd, np.hypot(xd, yd), np.arctan2(yd, xd), wt_sky, sym_xy, sym_y

        nr_eff = 48 if nr is None else nr
        na_eff = 64 if na is None else na
        t_gl, w_gl = np.polynomial.legendre.leggauss(nr_eff)
        t_min = math.log(r_in_hz * rho_p)
        t_max = math.log(r_out_hz * rho_p)
        r_ez = np.exp(0.5 * (t_max - t_min) * t_gl + 0.5 * (t_max + t_min))
        wr_ez = 0.5 * (t_max - t_min) * w_gl
        cos_i = math.cos(math.radians(incl_deg))

        sym_xy = (
            abs(self.shift_x) <= 1.0e-12
            and abs(self.shift_y) <= 1.0e-12
            and (na_eff % 4 == 0)
        )
        sym_y = (not sym_xy) and (abs(self.shift_y) <= 1.0e-12) and (na_eff % 2 == 0)
        n_ang = na_eff // 4 if sym_xy else (na_eff // 2 if sym_y else na_eff)
        dalpha = 2.0 * math.pi / na_eff
        alphas = (np.arange(n_ang) + 0.5) * dalpha

        rr, aa = np.meshgrid(r_ez, alphas, indexing="ij")
        xd = (rr * np.cos(aa)).ravel()
        yd = (rr * np.sin(aa) * cos_i).ravel()
        rho_sky = np.hypot(xd, yd)
        phi_sky = np.arctan2(yd, xd)
        wt_sky = (
            np.broadcast_to(wr_ez[:, None] * dalpha, rr.shape)
            * (rr ** 2)
            * ((rr / rho_p) ** alpha)
        ).ravel()
        return xd, yd, rho_sky, phi_sky, wt_sky, sym_xy, sym_y

    def _apply_ez_symmetry(
        self,
        ez_lens: np.ndarray,
        sym_xy: bool,
        sym_y: bool,
    ) -> np.ndarray:
        """Fold quadrant or half-plane exozodi accumulation onto full lenslet grid."""
        if sym_xy:
            return ez_lens + ez_lens[::-1, :] + ez_lens[:, ::-1] + ez_lens[::-1, ::-1]
        if sym_y:
            return ez_lens + ez_lens[:, ::-1]
        return ez_lens

    def exozodi_lenslets_exact(
        self,
        rho_p: float,
        incl_deg: float = EXOZODI_INCL_DEG,
        alpha: float = EXOZODI_ALPHA,
        r_in_hz: float = EXOZODI_R_IN_HZ,
        r_out_hz: float = EXOZODI_R_OUT_HZ,
        nr: int | None = None,
        na: int | None = None,
    ) -> np.ndarray:
        """Compute 1-zodi inclined exozodi (PA = 0 deg) via brute-force exact Zernike PSFs."""
        _, _, rho_sky, phi_sky, wt_sky, sym_xy, sym_y = self._exozodi_sky_nodes(
            rho_p, incl_deg, alpha, r_in_hz, r_out_hz, nr, na
        )

        # Pre-evaluate radial Hankel splines once on the sub-lenslet grid
        q_flat = self.q_grid_2d.ravel()
        psi_flat = self.psi_grid_2d.ravel()
        mp_vals = self._mp_vals
        exp_psi = np.exp(1j * mp_vals[:, None] * psi_flat[None, :])
        if self._h_spl is not None:
            h_grid = self._h_spl(q_flat)
        else:
            h_grid = self._h_all_spl(q_flat)  # type: ignore[misc]

        orders = np.arange(1, self.Nmax + 2)
        ez_acc = np.zeros(len(q_flat), dtype=np.float64)
        for m_idx in range(len(rho_sky)):
            pq_s = math.pi * float(rho_sky[m_idx])
            j_rho = jv(orders, pq_s) / pq_s
            if self._h_spl is not None:
                w_mp = (self._m_mat * j_rho[None, :]) @ h_grid
            else:
                w_mp = (
                    self._m_nm * j_rho[self._row_n][None, :]  # type: ignore[index]
                ) @ h_grid
            e_fp = np.sum(
                exp_psi
                * np.exp(-1j * mp_vals * float(phi_sky[m_idx]))[:, None]
                * w_mp,
                axis=0,
            )
            ez_acc += float(wt_sky[m_idx]) * (np.abs(e_fp) ** 2)

        ez_lens = self._integrate_lenslets(ez_acc.reshape(self.gx.shape))
        return self._apply_ez_symmetry(ez_lens, sym_xy, sym_y)

    def exozodi_lenslets_hybrid(
        self,
        rho_p: float,
        r_split: float = 7.5,
        incl_deg: float = EXOZODI_INCL_DEG,
        alpha: float = EXOZODI_ALPHA,
        r_in_hz: float = EXOZODI_R_IN_HZ,
        r_out_hz: float = EXOZODI_R_OUT_HZ,
        nr: int | None = None,
        na: int | None = None,
    ) -> np.ndarray:
        """Compute wide-separation 1-zodi inclined exozodi via exact-inner + Airy-outer."""
        xd, yd, rho_sky, phi_sky, wt_sky, sym_xy, sym_y = self._exozodi_sky_nodes(
            rho_p, incl_deg, alpha, r_in_hz, r_out_hz, nr, na
        )
        q_flat = self.q_grid_2d.ravel()
        psi_flat = self.psi_grid_2d.ravel()
        gx_flat = self.gx.ravel()
        gy_flat = self.gy.ravel()
        ez_acc = np.zeros(len(q_flat), dtype=np.float64)

        # Inner coronagraphic region (rho_sky <= r_split): exact Zernike PSF accumulation
        in_idx = np.where(rho_sky <= r_split)[0]
        if len(in_idx) > 0:
            n_cap = min(
                self.Nmax, max(24, int(math.ceil(math.pi * r_split)) + 20)
            )
            orders = np.arange(1, n_cap + 2)
            pq_s = math.pi * rho_sky[in_idx]
            j_rho_all = jv(orders[None, :], pq_s[:, None]) / pq_s[:, None]
            mp_vals = np.arange(self.charge - n_cap, n_cap + 1)
            exp_psi_all = np.exp(1j * mp_vals[:, None] * psi_flat[None, :])
            ph_m_all = np.exp(-1j * phi_sky[in_idx, None] * mp_vals[None, :])

            mp_terms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            if self._h_spl is not None:
                h_grid = self._h_spl(q_flat)[: n_cap + 1]
                for idx_m, mp in enumerate(mp_vals):
                    n0 = max(abs(mp), abs(mp - self.charge))
                    if (n0 - abs(mp)) % 2 != 0:
                        n0 += 1
                    if n0 > n_cap:
                        continue
                    n_arr = np.arange(n0, n_cap + 1, 2)
                    c_arr = (
                        (2.0 * (n_arr + 1))
                        * j_rho_all[:, n_arr]
                        * ph_m_all[:, idx_m : idx_m + 1]
                    )
                    mp_terms.append((c_arr, h_grid[n_arr], exp_psi_all[idx_m]))
            else:
                assert self._h_all_vals is not None
                assert self._row_n is not None
                assert self._m_nm is not None
                row_mask = self._row_n <= n_cap
                all_h = CubicSpline(
                    self._q_spl_grid, self._h_all_vals[row_mask], axis=1
                )(q_flat)
                row_orig_to_sub = np.full(len(self._row_n), -1, dtype=np.int32)
                row_orig_to_sub[row_mask] = np.arange(
                    int(np.sum(row_mask)), dtype=np.int32
                )
                mp_offset = self.charge - self.Nmax
                for idx_m, mp in enumerate(mp_vals):
                    row_mp = self._m_nm[mp - mp_offset]
                    cols = np.where((row_mp != 0.0) & row_mask)[0]
                    if len(cols) == 0:
                        continue
                    n_arr = self._row_n[cols]
                    sub_cols = row_orig_to_sub[cols]
                    c_arr = (
                        row_mp[cols][None, :]
                        * j_rho_all[:, n_arr]
                        * ph_m_all[:, idx_m : idx_m + 1]
                    )
                    mp_terms.append((c_arr, all_h[sub_cols], exp_psi_all[idx_m]))

            # Chunk over pixels (2048) and sky points (64) to stay cache-resident
            n_in = len(in_idx)
            for q0 in range(0, len(q_flat), 2048):
                q1 = min(q0 + 2048, len(q_flat))
                q_w = q1 - q0
                for b0 in range(0, n_in, 64):
                    b1 = min(b0 + 64, n_in)
                    sl = in_idx[b0:b1]
                    e_fp = np.zeros((b1 - b0, q_w), dtype=np.complex128)
                    for c_arr, h_sub, ep_m in mp_terms:
                        e_fp += (c_arr[b0:b1] @ h_sub[:, q0:q1]) * ep_m[None, q0:q1]
                    ez_acc[q0:q1] += wt_sky[sl] @ (np.abs(e_fp) ** 2)

        # Outer region (rho_sky > r_split): T_VVC(rho_sky) * shifted unit-energy Airy PSF
        out_idx = np.where(rho_sky > r_split)[0]
        if len(out_idx) > 0:
            rl = self.R_L
            r_max_o = float(np.max(rho_sky[out_idx]))
            r_cap = min(r_max_o * 1.01, 40.0)
            r_spl = np.geomspace(
                min(float(np.min(rho_sky[out_idx])) * 0.99, r_cap * 0.99), r_cap, 48
            )
            nmax_t = max(self.Nmax, int(math.ceil(math.pi * r_cap)) + 24)
            t_spl = _vvc_throughput_vec(self.charge, r_spl, R_L=rl, Nmax=nmax_t)
            t_vvc_out = np.empty(len(out_idx), dtype=np.float64)
            m_cap = rho_sky[out_idx] <= r_cap
            if np.any(m_cap):
                t_vvc_out[m_cap] = CubicSpline(r_spl, t_spl)(
                    rho_sky[out_idx[m_cap]]
                )
            if np.any(~m_cap):
                c_asymp = max(0.0, (rl ** 2) - float(t_spl[-1])) * r_cap
                t_vvc_out[~m_cap] = (rl ** 2) - c_asymp / rho_sky[out_idx[~m_cap]]

            d_max = float(
                np.hypot(
                    np.max(np.abs(gx_flat)) + np.max(np.abs(xd[out_idx])),
                    np.max(np.abs(gy_flat)) + np.max(np.abs(yd[out_idx])),
                )
            ) + 0.5
            d_g = np.linspace(0.0, d_max, int(math.ceil(d_max / 0.02)) + 1)
            pr_g = math.pi * rl * d_g
            airy_g = np.where(
                pr_g > 1.0e-12, 2.0 * j1(pr_g) / np.maximum(pr_g, 1.0e-30), 1.0
            )
            psf_g = (0.25 * math.pi * (rl ** 2)) * (airy_g ** 2)
            airy_spl = CubicSpline(d_g, psf_g)

            for k0 in range(0, len(out_idx), 128):
                sl = out_idx[k0 : k0 + 128]
                d = np.hypot(
                    gx_flat[None, :] - xd[sl, None],
                    gy_flat[None, :] - yd[sl, None],
                )
                ez_acc += (wt_sky[sl] * t_vvc_out[k0 : k0 + 128]) @ np.maximum(
                    airy_spl(d), 0.0
                )

        ez_lens = self._integrate_lenslets(ez_acc.reshape(self.gx.shape))
        return self._apply_ez_symmetry(ez_lens, sym_xy, sym_y)

    def build_scene_lenslets(
        self,
        rho_p: float,
        r_star: float,
        use_bank: bool = True,
    ) -> dict[str, np.ndarray]:
        """Build 45 x 45 unit-rate lenslet maps (P_unit, S_unit, Z_unit, EZ_unit)."""
        p_unit = self.planet_lenslets(rho_p, 0.0)
        s_unit = self.star_lenslets(r_star)
        if use_bank:
            is_unshifted = (
                abs(self.shift_x) <= 1.0e-12 and abs(self.shift_y) <= 1.0e-12
            )
            if rho_p <= 4.2 and is_unshifted:
                ez_unit = self.exozodi_lenslets_bank(rho_p)
            else:
                ez_unit = self.exozodi_lenslets_hybrid(rho_p)
        else:
            ez_unit = self.exozodi_lenslets_exact(rho_p)
        return {
            "P_unit": p_unit,
            "S_unit": s_unit,
            "Z_unit": self.Z_unit,
            "EZ_unit": ez_unit,
        }


def solve_ifs_snr(
    P_unit: np.ndarray,
    S_unit: np.ndarray,
    Z_unit: np.ndarray,
    EZ_unit: np.ndarray,
    f_star: float,
    f_p: float,
    i_zodi: float,
    i_ez3z: float,
    dark: float,
) -> dict[str, Any]:
    """Compute optimal per-lenslet IFS SNR^2, t_10, n_eff, and variance fractions."""
    p_l = f_p * P_unit
    s_l = f_star * S_unit
    z_l = i_zodi * Z_unit
    ez_l = i_ez3z * EZ_unit
    b_l = s_l + z_l + ez_l
    d_l = 4.0 * dark
    denom = p_l + b_l + d_l

    w_l = np.where(denom > 0.0, p_l / np.maximum(denom, 1.0e-300), 0.0)
    wp = w_l * p_l
    snr_1s_sq = float(np.sum(wp))
    t_10 = 100.0 / snr_1s_sq if snr_1s_sq > 0.0 else math.inf

    wp2_sum = float(np.sum(wp ** 2))
    n_eff_lenslets = (snr_1s_sq ** 2) / wp2_sum if wp2_sum > 0.0 else 0.0
    n_eff_pixels = 4.0 * n_eff_lenslets

    w2 = w_l ** 2
    tot_var = float(np.sum(w2 * denom))
    inv_var = 1.0 / tot_var if tot_var > 0.0 else 0.0
    d_arr = np.full_like(p_l, d_l)
    return {
        "snr_1s_sq": snr_1s_sq,
        "t_10": t_10,
        "n_eff_lenslets": n_eff_lenslets,
        "n_eff_pixels": n_eff_pixels,
        "eta_p_fov": float(np.sum(P_unit)),
        "eta_star_fov": float(np.sum(S_unit)),
        "omega_zodi_fov": float(np.sum(Z_unit)),
        "omega_ez1z_fov": float(np.sum(EZ_unit)),
        "frac_planet": float(np.sum(w2 * p_l)) * inv_var,
        "frac_star": float(np.sum(w2 * s_l)) * inv_var,
        "frac_zodi": float(np.sum(w2 * z_l)) * inv_var,
        "frac_ez": float(np.sum(w2 * ez_l)) * inv_var,
        "frac_dark": float(np.sum(w2 * d_arr)) * inv_var,
    }
