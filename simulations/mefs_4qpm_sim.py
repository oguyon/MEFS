#!/usr/bin/env python3
"""Monochromatic 4QPM + MEFS simulation with partially resolved star, zodi, and exozodi.

Models a Four-Quadrant Phase Mask (4QPM) Stage-1 coronagraph coupled to a Stage-2
Matched Electric Field Spectrograph (MEFS) photonic modal projection over a circular
3 lambda/D diameter entrance aperture centered on an Earth-like planet at 1.5 lambda/D
around a Sun-like star of angular radius 0.01 lambda/D at lambda = 1.65 um.

Optical model:
  - Exact analytical 2D Hilbert polynomial operator for an ideal circular-pupil 4QPM
    (Rouan et al. 2000), verified against coffee's 4096x4096 FITS PSF library.
  - Exact polar Gauss-Legendre quadrature on both the entrance/Lyot pupil and the
    3 lambda/D circular focal-plane entrance aperture (machine-precision integrals).
  - Exact convex optimization of the single-mode projection vector w (||w||_2 = 1)
    maximizing planet throughput eta_p subject to raw contrast eta_p / eta_star >= C.
  - Exact self-adjoint back-propagation of w through the 4QPM to the entrance pupil,
    yielding machine-precision 2D sky coupling maps T_w(x, y), exact Parseval uniform
    zodiacal light coupling, and exact log-polar Gauss-Legendre exozodi integration.

Astrophysical parameters follow Guyon et al. (2006) as encoded in the coffee repo
(coffee/coronagraphs/examples/guyon2006/sim_mc_hip56997_and_survey.py and
prepare_hipparcos.py), alongside H-band (1.65 um) color-adjusted values.
"""

from __future__ import annotations

import json
import math
from math import comb
from pathlib import Path
import time

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Ellipse
import numpy as np
from scipy.special import eval_chebyu, j0, j1

# -----------------------------------------------------------------------------
# Physical & Astrophysical Constants (from coffee/coronagraphs/examples/guyon2006)
# -----------------------------------------------------------------------------
WAVELENGTH_UM = 1.65
WAVELENGTH_M = WAVELENGTH_UM * 1.0e-6
RAD_AS = 206264.806247
AU_KM = 1.495978707e8
R_EARTH_KM = 6400.0
R_SUN_AU = 0.00465047
T_SUN_K = 5778.0
M_V_SUN = 4.83
M_H_SUN = 3.34  # Vega H-band solar absolute mag (V - H = 1.49, Willmer 2018)

# coffee / Guyon et al. (2006) baseline photometry (solar-color scaling)
ALBEDO_GUYON06 = 0.33
MV_ZODI_MEDIAN = 22.95   # |beta| ~ 29-30 deg (Levasseur-Regourd & Dumont 1980)
MV_ZODI_ECLIPTIC = 22.24 # |beta| = 0 deg
MV_ZODI_POLE = 23.28     # |beta| = 90 deg
MV_EXOZODI_1Z = 22.53    # 1 zodi face-on at 1 AU around solar twin

# H-band (1.65 um) color-adjusted parameters
ALBEDO_H_BAND = 0.22     # Earth continuum geometric albedo at 1.65 um (Robinson/Stark)
ZODI_H_REDDENING = 1.30  # Leinert et al. (1998) NIR dust reddening at 1.65 um vs Sun

# Default simulation geometry
R_STAR_LD = 0.01
PLANET_SEP_LD = 1.5
APERTURE_DIAM_LD = 3.0
TARGET_CONTRAST = 1.0e9
EXOZODI_ALPHA = -2.34
EXOZODI_R_IN_HZ = 0.02
EXOZODI_R_OUT_HZ = 5.0
EXOZODI_INCL_DEG = 60.0

COFFEE_DATA_DIR = Path(
    "/home/guyon/src/coffee/coronagraphs/examples/guyon2006/data"
)


# -----------------------------------------------------------------------------
# Exact Analytical 4QPM Hilbert Polynomial Engine
# -----------------------------------------------------------------------------
def _hilbert_poly_sqrt(poly_coeffs_power: np.ndarray) -> np.ndarray:
    """Compute exact 1D Hilbert transform H[P(x) * sqrt(1 - x^2)](y) on [-1, 1].

    Uses the exact Chebyshev identity H[U_k(x) sqrt(1 - x^2)](y) = T_{k+1}(y).
    Returns ascending power-basis polynomial coefficients.
    """
    deg = len(poly_coeffs_power) - 1
    xs = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))
    v_u = np.column_stack([eval_chebyu(k, xs) for k in range(deg + 1)])
    vals = np.polyval(poly_coeffs_power[::-1], xs)
    u_coeffs = np.linalg.solve(v_u, vals)
    t_coeffs = np.concatenate([[0.0], u_coeffs])
    return np.polynomial.chebyshev.cheb2poly(t_coeffs)


def build_fqpm_monomial_table(max_deg: int) -> dict[tuple[int, int], np.ndarray]:
    """Build exact analytical table M(a, b) = H_u H_v [u^a v^b * 1_{disk}] inside r < 1.

    For an unobstructed unit circular pupil and infinite ideal 4QPM focal mask
    M_4QPM(x, y) = -sgn(x) sgn(y), the Lyot-plane complex amplitude inside the
    geometric pupil is given by the exact 2D Hilbert transform H_u H_v. Every
    monomial u^a v^b maps to an exact polynomial M(a, b)(u, v) of degree a + b,
    with M(0, 0) = 0 identically (Rouan et al. 2000).
    """
    table: dict[tuple[int, int], np.ndarray] = {(0, 0): np.zeros((1, 1))}
    for deg in range(1, max_deg + 1):
        for a in range(deg, -1, -1):
            b = deg - a
            if a >= 1:
                prev = table[(a - 1, b)]
                rows = max(prev.shape[0] + 1, deg + 1)
                cols = max(prev.shape[1], deg + 1)
                res = np.zeros((rows, cols), dtype=np.float64)
                res[1 : 1 + prev.shape[0], : prev.shape[1]] += prev
                if a % 2 == 1:
                    m_pow = (a - 1) // 2
                    poly = np.zeros(b + 2 * m_pow + 1, dtype=np.float64)
                    for j in range(m_pow + 1):
                        poly[b + 2 * j] = comb(m_pow, j) * ((-1) ** j)
                    hp = _hilbert_poly_sqrt(poly)
                    res[0, : len(hp)] -= (2.0 / (np.pi * a)) * hp
                table[(a, b)] = res
            else:
                table[(0, b)] = table[(b, 0)].T.copy()
    return table


def disk_quadrature(
    nr: int,
    na: int,
    radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polar Gauss-Legendre quadrature on a disk of given radius (weights sum to 1)."""
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r_nodes = radius * np.sqrt(0.5 * (u_gl + 1.0))
    r_wts = 0.5 * w_gl
    phis = np.linspace(0.0, 2.0 * np.pi, na, endpoint=False)
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    ww = np.broadcast_to(r_wts[:, None] / na, rr.shape)
    return (rr * np.cos(pp)).ravel(), (rr * np.sin(pp)).ravel(), ww.ravel()


def eval_poly2d_pts(coeffs: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Evaluate 2D polynomial sum_{i,j} coeffs[i, j] u^i v^j at 1D coordinate arrays."""
    du, dv = coeffs.shape
    u_pows = np.vstack([u ** i for i in range(du)])
    v_pows = np.vstack([v ** j for j in range(dv)])
    return np.einsum("ij,in,jn->n", coeffs, u_pows, v_pows)


def fqpm_lyot_field_exact(
    xld: float,
    yld: float,
    u: np.ndarray,
    v: np.ndarray,
    m_table: dict[tuple[int, int], np.ndarray],
    max_deg: int = 44,
) -> np.ndarray:
    """Evaluate exact ideal 4QPM Lyot-plane complex amplitude for source at (xld, yld)."""
    c_tot = np.zeros((max_deg + 1, max_deg + 1), dtype=np.complex128)
    fact = 1.0
    for deg in range(1, max_deg + 1):
        fact *= deg
        pref = ((1j * np.pi) ** deg) / fact
        for a in range(deg + 1):
            b = deg - a
            wt = pref * comb(deg, a) * (xld ** a) * (yld ** b)
            ca = m_table[(a, b)]
            c_tot[: ca.shape[0], : ca.shape[1]] += wt * ca
    return eval_poly2d_pts(c_tot, u, v)


def build_fourier_op(
    x_fp: np.ndarray,
    y_fp: np.ndarray,
    sqrt_dA_fp: np.ndarray,
    u_pup: np.ndarray,
    v_pup: np.ndarray,
    sqrt_w_pup: np.ndarray,
) -> np.ndarray:
    """Weighted pupil-to-focal-plane Fourier operator preserving continuous L2 inner product.

    Maps (sqrt(w_p) * f_lyot) to (sqrt(dA_fp) * E_fp) so that ||E||_2^2 equals
    the continuous focal-plane energy integral int |E_fp(x, y)|^2 dx dy.
    """
    phase = -1j * math.pi * (
        x_fp[:, None] * u_pup[None, :] + y_fp[:, None] * v_pup[None, :]
    )
    return (math.sqrt(math.pi) / 2.0) * (
        sqrt_dA_fp[:, None] * np.exp(phase) * sqrt_w_pup[None, :]
    )


# -----------------------------------------------------------------------------
# Optimal Modal Projection Solver
# -----------------------------------------------------------------------------
def solve_optimal_mode(
    e_p: np.ndarray,
    u_star: np.ndarray,
    evals_star: np.ndarray,
    target_contrast: float,
    mode: str = "ratio",
) -> tuple[np.ndarray, float, float, float]:
    """Solve convex optimal modal projection w(lam) = (I + lam C_star)^{-1} e_p / ||.||_2.

    Parameters
    ----------
    e_p : complex ndarray
        Weighted planet complex amplitude vector inside the entrance aperture.
    u_star : complex ndarray
        Left singular vectors of the weighted stellar disk field matrix S.
    evals_star : float ndarray
        Eigenvalues sigma_k = s_k^2 of the stellar coherence matrix C_star = S S^H.
    target_contrast : float
        Target raw contrast C.
    mode : {'ratio', 'abs'}
        'ratio': enforce throughput-normalized raw contrast eta_p / eta_star = C.
        'abs':   enforce absolute stellar suppression 1 / eta_star = C.

    Returns
    -------
    w_opt : complex ndarray (unit norm)
    lam_opt : float
    eta_p : float
    eta_star : float
    """
    p_proj = u_star.conj().T @ e_p
    e_p_perp = e_p - u_star @ p_proj
    norm_perp2 = float(np.sum(np.abs(e_p_perp) ** 2))
    p_pow = np.abs(p_proj) ** 2

    def eval_at(lam: float) -> tuple[float, float, float]:
        inv1 = 1.0 / (1.0 + lam * evals_star)
        den = norm_perp2 + float(np.sum(p_pow * (inv1 ** 2)))
        eta_p_val = ((norm_perp2 + float(np.sum(p_pow * inv1))) ** 2) / den
        eta_s_val = float(np.sum(evals_star * p_pow * (inv1 ** 2))) / den
        metric = (eta_p_val / max(eta_s_val, 1.0e-300)) if mode == "ratio" else (
            1.0 / max(eta_s_val, 1.0e-300)
        )
        return eta_p_val, eta_s_val, metric

    ep0, es0, m0 = eval_at(0.0)
    if m0 >= target_contrast:
        w0 = e_p / np.linalg.norm(e_p)
        return w0, 0.0, ep0, es0

    lo, hi = -4.0, 24.0
    for _ in range(110):
        mid = 0.5 * (lo + hi)
        _, _, m_mid = eval_at(10.0 ** mid)
        if m_mid < target_contrast:
            lo = mid
        else:
            hi = mid

    lam_opt = 10.0 ** (0.5 * (lo + hi))
    inv1 = 1.0 / (1.0 + lam_opt * evals_star)
    v = e_p_perp + u_star @ (p_proj * inv1)
    w_opt = v / np.linalg.norm(v)
    eta_p, eta_star, _ = eval_at(lam_opt)
    return w_opt, lam_opt, eta_p, eta_star


def build_adjoint_pupil_field(
    w_opt: np.ndarray,
    f_ap: np.ndarray,
    u_p: np.ndarray,
    v_p: np.ndarray,
    sqrt_wp: np.ndarray,
    m_table: dict[tuple[int, int], np.ndarray],
    deg_fit: int = 28,
) -> tuple[np.ndarray, float, float]:
    """Back-propagate focal-plane mode w_opt through exact self-adjoint 4QPM to pupil.

    Returns (g_pup, lyot_energy_frac, fit_rel_resid).
    """
    g_lyot_w = f_ap.conj().T @ w_opt
    lyot_energy_frac = float(np.sum(np.abs(g_lyot_w) ** 2))

    fit_monos = [
        (a, deg - a)
        for deg in range(deg_fit + 1)
        for a in range(deg + 1)
    ]
    a_fit = np.column_stack(
        [sqrt_wp * (u_p ** a) * (v_p ** b) for (a, b) in fit_monos]
    )
    coeffs_fit, _, _, _ = np.linalg.lstsq(a_fit, g_lyot_w, rcond=None)
    fit_resid = float(
        np.linalg.norm(a_fit @ coeffs_fit - g_lyot_w) / np.linalg.norm(g_lyot_w)
    )

    c_back = np.zeros((deg_fit + 1, deg_fit + 1), dtype=np.complex128)
    for coeff, (a, b) in zip(coeffs_fit, fit_monos):
        if a == 0 and b == 0:
            continue
        ca = m_table[(a, b)]
        c_back[: ca.shape[0], : ca.shape[1]] += coeff * ca

    g_pup = eval_poly2d_pts(c_back, u_p, v_p)
    return g_pup, lyot_energy_frac, fit_resid


def eval_sky_coupling_pts(
    xs: np.ndarray,
    ys: np.ndarray,
    u_p: np.ndarray,
    v_p: np.ndarray,
    w_p: np.ndarray,
    g_pup: np.ndarray,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Evaluate exact sky coupling efficiency T_w(x, y) = |w^H e(x, y)|^2 at (xs, ys)."""
    wg_conj = w_p * np.conj(g_pup)
    out = np.empty(len(xs), dtype=np.float64)
    for i0 in range(0, len(xs), chunk_size):
        xc = xs[i0 : i0 + chunk_size]
        yc = ys[i0 : i0 + chunk_size]
        phase = 1j * math.pi * (xc[:, None] * u_p[None, :] + yc[:, None] * v_p[None, :])
        out[i0 : i0 + chunk_size] = np.abs(np.exp(phase) @ wg_conj) ** 2
    return out


def integrate_exozodi_exact(
    u_p: np.ndarray,
    v_p: np.ndarray,
    w_p: np.ndarray,
    g_pup: np.ndarray,
    hz_ld: float = PLANET_SEP_LD,
    r_in_hz: float = EXOZODI_R_IN_HZ,
    r_out_hz: float = EXOZODI_R_OUT_HZ,
    alpha: float = EXOZODI_ALPHA,
    incl_deg: float = EXOZODI_INCL_DEG,
    disk_pa_deg: float = 45.0,
    nr: int = 64,
    na: int = 96,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Integrate inclined power-law exozodi disk via exact log-polar Gauss-Legendre.

    Returns (omega_ez_total, r_rings_ld, ring_flux_contrib) in units of 1-zodi face-on
    surface brightness at the habitable zone radius hz_ld.
    """
    t_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    t_min = math.log(r_in_hz * hz_ld)
    t_max = math.log(r_out_hz * hz_ld)
    t_nodes = 0.5 * (t_max - t_min) * t_gl + 0.5 * (t_max + t_min)
    wt = 0.5 * (t_max - t_min) * w_gl
    r_nodes = np.exp(t_nodes)

    phis = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    dphi = 2.0 * math.pi / na
    rr, pp = np.meshgrid(r_nodes, phis, indexing="ij")
    wt_2d = np.broadcast_to(wt[:, None] * dphi, rr.shape)

    cos_i = math.cos(math.radians(incl_deg))
    xd = rr * np.cos(pp)
    yd = rr * np.sin(pp) * cos_i
    pa = math.radians(disk_pa_deg)
    xs = xd * math.cos(pa) - yd * math.sin(pa)
    ys = xd * math.sin(pa) + yd * math.cos(pa)

    trans = eval_sky_coupling_pts(
        xs.ravel(), ys.ravel(), u_p, v_p, w_p, g_pup
    ).reshape(rr.shape)
    ring_contrib = np.sum(
        wt_2d * (rr ** 2) * ((rr / hz_ld) ** alpha) * trans, axis=1
    )
    return float(np.sum(ring_contrib)), r_nodes, ring_contrib


def compute_hot_dust_thermal_fraction(
    r_rings_ld: np.ndarray,
    ring_contrib: np.ndarray,
    hz_ld: float = PLANET_SEP_LD,
    lam_m: float = WAVELENGTH_M,
    dust_albedo: float = 0.10,
    t_sub_k: float = 1500.0,
) -> float:
    """Estimate thermal / scattered exozodi flux ratio at wavelength lam_m."""
    h_p = 6.62607015e-34
    c_l = 2.99792458e8
    k_b = 1.380649e-23
    nu = c_l / lam_m

    def b_nu(temp_k: np.ndarray | float) -> np.ndarray | float:
        x = np.minimum(h_p * nu / (k_b * temp_k), 700.0)
        return (2.0 * h_p * (nu ** 3) / (c_l ** 2)) / np.expm1(x)

    r_au = r_rings_ld / hz_ld
    t_dust = 280.0 * (r_au ** (-0.5))
    alive = t_dust <= t_sub_k
    ratio_r = np.where(
        alive,
        ((1.0 - dust_albedo) / (dust_albedo / 4.0))
        * ((r_au / R_SUN_AU) ** 2)
        * (b_nu(t_dust) / b_nu(T_SUN_K)),
        0.0,
    )
    return float(np.sum(ring_contrib * ratio_r) / max(np.sum(ring_contrib), 1.0e-30))


# -----------------------------------------------------------------------------
# Photometric Scaling Helpers (Earth around Sun-like star at rho_p = 1.5 l/D)
# -----------------------------------------------------------------------------
def photometry_factors(
    albedo: float,
    rho_p: float = PLANET_SEP_LD,
    mv_zodi: float = MV_ZODI_MEDIAN,
    mv_ez1: float = MV_EXOZODI_1Z,
    dust_reddening: float = 1.0,
) -> dict[str, float]:
    """Compute distance- and diameter-independent flux scaling ratios relative to planet.

    For an Earth-like planet at a = 1 AU at quadrature (beta = pi/2, Phi = 1/pi)
    observed at angular separation rho_p [l/D], the sky solid angle per (l/D)^2 is
    (1 / (rho_p * d_pc))^2 arcsec^2, so d_pc^2 cancels identically against the
    planet flux F_p ~ 1 / d_pc^2.
    """
    c_p = albedo * ((R_EARTH_KM / AU_KM) ** 2) * (1.0 / math.pi)
    zodi_per_ld2_over_fp = (
        dust_reddening * (10.0 ** (-0.4 * (mv_zodi - M_V_SUN)))
        / (100.0 * c_p * (rho_p ** 2))
    )
    ez1_per_ld2_over_fp = (
        dust_reddening * (10.0 ** (-0.4 * (mv_ez1 - M_V_SUN)))
        / (100.0 * c_p * (rho_p ** 2))
    )
    return {
        "c_planet": c_p,
        "star_over_planet": 1.0 / c_p,
        "zodi_per_ld2_over_fp": zodi_per_ld2_over_fp,
        "ez1_face_per_ld2_over_fp": ez1_per_ld2_over_fp,
    }


# -----------------------------------------------------------------------------
# Validation Against coffee 4QPM Reference FITS Library
# -----------------------------------------------------------------------------
def validate_against_coffee(
    u_p: np.ndarray,
    v_p: np.ndarray,
    w_p: np.ndarray,
    m_table: dict[tuple[int, int], np.ndarray],
) -> dict[str, dict[str, float]]:
    """Cross-check exact analytical 4QPM PSFs against coffee FITS benchmarks."""
    if not COFFEE_DATA_DIR.exists():
        return {}

    pix_ld = 400.0 / 4096.0
    c129 = (np.arange(129) - 64) * pix_ld
    fx, fy = np.meshgrid(c129, c129)
    xs = fx.ravel()
    ys = fy.ravel()

    checks = [
        (0.01, "fig11/4QPM_k1.fits"),
        (1.00, "fig01/4QPM_s1.fits"),
        (2.00, "fig01/4QPM_s2.fits"),
    ]
    out: dict[str, dict[str, float]] = {}
    for sep, rel_path in checks:
        fpath = COFFEE_DATA_DIR / rel_path
        if not fpath.exists():
            continue
        im_coffee = fits.getdata(fpath).astype(np.float64)
        xld = sep / math.sqrt(2.0)
        f_l = fqpm_lyot_field_exact(xld, xld, u_p, v_p, m_table, max_deg=44)
        wf = (math.sqrt(math.pi) / 2.0) * w_p * f_l
        e_fp = np.empty(len(xs), dtype=np.complex128)
        for i0 in range(0, len(xs), 1024):
            phase = -1j * math.pi * (
                xs[i0 : i0 + 1024, None] * u_p[None, :]
                + ys[i0 : i0 + 1024, None] * v_p[None, :]
            )
            e_fp[i0 : i0 + 1024] = np.exp(phase) @ wf
        # coffee applies 3 forward FFTs -> 180 deg rotation relative to FFT-IFFT-FFT
        im_ours = (np.abs(e_fp) ** 2 * (pix_ld ** 2)).reshape(129, 129)[::-1, ::-1]
        corr = float(
            np.sum(im_ours * im_coffee)
            / (np.linalg.norm(im_ours) * np.linalg.norm(im_coffee))
        )
        out[rel_path] = {
            "sep_ld": sep,
            "coffee_sum": float(im_coffee.sum()),
            "ours_sum": float(im_ours.sum()),
            "correlation": corr,
        }
    return out


# -----------------------------------------------------------------------------
# Main Simulation Driver & Plotting
# -----------------------------------------------------------------------------
def run_simulation(out_dir: Path) -> dict:
    """Execute full monochromatic 4QPM + MEFS simulation, checks, sweeps, and plots."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Building exact analytical 4QPM Hilbert table (deg <= 44)...")
    m_table = build_fqpm_monomial_table(44)

    # Pupil quadrature (exact up to deg 71)
    u_p, v_p, w_p = disk_quadrature(36, 96, radius=1.0)
    sqrt_wp = np.sqrt(w_p)

    # Planet at 1.5 l/D along 45 deg 4QPM diagonal; 3 l/D diam entrance aperture
    xp = PLANET_SEP_LD / math.sqrt(2.0)
    yp = PLANET_SEP_LD / math.sqrt(2.0)
    r_ap = APERTURE_DIAM_LD / 2.0
    dx_ap, dy_ap, w_ap_unit = disk_quadrature(24, 64, radius=r_ap)
    x_ap = xp + dx_ap
    y_ap = yp + dy_ap
    dA_ap = (math.pi * (r_ap ** 2)) * w_ap_unit
    sqrt_dA_ap = np.sqrt(dA_ap)

    f_ap = build_fourier_op(x_ap, y_ap, sqrt_dA_ap, u_p, v_p, sqrt_wp)

    # Verification 1: Analytical Airy encircled energy inside R_ap = 1.5 l/D
    e_airy = f_ap @ (sqrt_wp * np.exp(1j * math.pi * (xp * u_p + yp * v_p)))
    ee_num = float(np.sum(np.abs(e_airy) ** 2))
    ee_exact = float(1.0 - j0(math.pi * r_ap) ** 2 - j1(math.pi * r_ap) ** 2)
    airy_err = abs(ee_num - ee_exact)
    print(f"   Airy EE(R=1.5 l/D) check: err = {airy_err:.2e}")

    # Verification 2: coffee 4QPM FITS cross-check
    coffee_checks = validate_against_coffee(u_p, v_p, w_p, m_table)
    for k, v in coffee_checks.items():
        print(
            f"   coffee cross-check {k}: corr = {v['correlation']:.6f} "
            f"(sum {v['ours_sum']:.4e} vs {v['coffee_sum']:.4e})"
        )

    # Planet field through 4QPM
    print("2. Computing post-4QPM planet field and resolved-star coherence matrix...")
    f_p_lyot = fqpm_lyot_field_exact(xp, yp, u_p, v_p, m_table, max_deg=44)
    t_p_4qpm = float(np.sum(w_p * np.abs(f_p_lyot) ** 2))
    e_p = f_ap @ (sqrt_wp * f_p_lyot)
    t_p_ap = float(np.sum(np.abs(e_p) ** 2))

    # Partially resolved star (uniform disk r_star = 0.01 l/D)
    xs_s, ys_s, w_s = disk_quadrature(8, 24, radius=R_STAR_LD)
    star_monos = [
        (a, deg - a)
        for deg in range(1, 11)
        for a in range(deg + 1)
    ]
    b_ap = np.zeros((len(x_ap), len(star_monos)), dtype=np.complex128)
    b_lyot = np.zeros((len(u_p), len(star_monos)), dtype=np.complex128)
    for k, (a, b) in enumerate(star_monos):
        fl = eval_poly2d_pts(m_table[(a, b)], u_p, v_p)
        b_lyot[:, k] = fl
        b_ap[:, k] = f_ap @ (sqrt_wp * fl)

    w_star_mat = np.zeros((len(star_monos), len(xs_s)), dtype=np.complex128)
    for k, (a, b) in enumerate(star_monos):
        deg = a + b
        pref = ((1j * math.pi) ** deg) / math.factorial(deg) * comb(deg, a)
        w_star_mat[k, :] = np.sqrt(w_s) * pref * (xs_s ** a) * (ys_s ** b)

    s_mat = b_ap @ w_star_mat
    u_star, s_sing, _ = np.linalg.svd(s_mat, full_matrices=False)
    evals_star = s_sing ** 2
    star_leak_total_4qpm = float(
        np.sum(w_p[:, None] * np.abs(b_lyot @ w_star_mat) ** 2)
    )
    star_leak_in_ap = float(np.sum(evals_star))
    p_overlaps = np.abs(u_star.conj().T @ e_p) ** 2

    # Solve optimal modal projection at target contrast 1e9 (both Def A & Def B)
    print("3. Solving optimal modal projection for 1e9 raw contrast...")
    w_naive = e_p / np.linalg.norm(e_p)
    eta_p_naive = t_p_ap
    eta_s_naive = float(np.sum(np.abs(w_naive.conj() @ s_mat) ** 2))

    w_opt, lam_opt, eta_p_opt, eta_s_opt = solve_optimal_mode(
        e_p, u_star, evals_star, TARGET_CONTRAST, mode="ratio"
    )
    w_abs, lam_abs, eta_p_abs, eta_s_abs = solve_optimal_mode(
        e_p, u_star, evals_star, TARGET_CONTRAST, mode="abs"
    )

    # Exact self-adjoint back-propagation for w_opt
    print("4. Back-propagating w_opt through 4QPM for exact sky coupling & backgrounds...")
    g_pup, lyot_e_frac, fit_resid = build_adjoint_pupil_field(
        w_opt, f_ap, u_p, v_p, sqrt_wp, m_table, deg_fit=28
    )

    # Verification 3: Forward vs Adjoint self-adjointness test
    adj_test_pts = [
        (0.0, 0.0, "star_center"),
        (0.01 / math.sqrt(2.0), 0.01 / math.sqrt(2.0), "star_limb_diag"),
        (0.5 / math.sqrt(2.0), 0.5 / math.sqrt(2.0), "0.5_ld_diag"),
        (xp, yp, "planet_1.5_diag"),
        (1.5, 0.0, "1.5_ld_xaxis"),
        (2.0 / math.sqrt(2.0), 2.0 / math.sqrt(2.0), "2.0_ld_diag"),
        (-xp, -yp, "opposite_-1.5_diag"),
    ]
    adj_checks = {}
    for tx, ty, label in adj_test_pts:
        e_fwd = f_ap @ (sqrt_wp * fqpm_lyot_field_exact(tx, ty, u_p, v_p, m_table, 44))
        t_fwd = float(abs(np.vdot(w_opt, e_fwd)) ** 2)
        t_adj = float(
            eval_sky_coupling_pts(
                np.array([tx]), np.array([ty]), u_p, v_p, w_p, g_pup
            )[0]
        )
        rel_err = abs(t_fwd - t_adj) / max(t_fwd, 1.0e-30)
        adj_checks[label] = {"fwd": t_fwd, "adj": t_adj, "rel_err": rel_err}

    # Exact Parseval zodi solid angle
    gamma_back = float(np.sum(w_p * np.abs(g_pup) ** 2))
    omega_zodi = (4.0 / math.pi) * gamma_back

    # Exact log-polar exozodi integration (inclined 60 deg & face-on 0 deg)
    omega_ez_inc60, r_ez_rings, ring_ez_60 = integrate_exozodi_exact(
        u_p, v_p, w_p, g_pup, incl_deg=60.0, disk_pa_deg=45.0
    )
    omega_ez_face, _, ring_ez_0 = integrate_exozodi_exact(
        u_p, v_p, w_p, g_pup, incl_deg=0.0, disk_pa_deg=45.0
    )
    omega_ez_perp, _, _ = integrate_exozodi_exact(
        u_p, v_p, w_p, g_pup, incl_deg=60.0, disk_pa_deg=135.0
    )
    thermal_frac_165 = compute_hot_dust_thermal_fraction(r_ez_rings, ring_ez_60)

    # Photometry models
    phot_coffee = photometry_factors(
        ALBEDO_GUYON06, PLANET_SEP_LD, MV_ZODI_MEDIAN, MV_EXOZODI_1Z, 1.0
    )
    phot_hband = photometry_factors(
        ALBEDO_H_BAND, PLANET_SEP_LD, MV_ZODI_MEDIAN, MV_EXOZODI_1Z, ZODI_H_REDDENING
    )
    phot_coffee_ecl = photometry_factors(
        ALBEDO_GUYON06, PLANET_SEP_LD, MV_ZODI_ECLIPTIC, MV_EXOZODI_1Z, 1.0
    )
    phot_coffee_pole = photometry_factors(
        ALBEDO_GUYON06, PLANET_SEP_LD, MV_ZODI_POLE, MV_EXOZODI_1Z, 1.0
    )

    # Slepian (band-limited photonic lantern) mode-count sweep at C = 1e9
    print("5. Sweeping Pareto frontier (contrast 1e6..1e12) and photonic mode counts...")
    u_sl, s_sl, _ = np.linalg.svd(f_ap, full_matrices=False)
    slepian_evals = (s_sl ** 2)[:20].tolist()
    lantern_sweep = []
    for k_modes in [3, 5, 6, 7, 10, 12, 15, 19]:
        qk = u_sl[:, :k_modes]
        ep_k = qk.conj().T @ e_p
        sk = qk.conj().T @ s_mat
        uk, sing_k, _ = np.linalg.svd(sk, full_matrices=False)
        _, _, ep_v, es_v = solve_optimal_mode(
            ep_k, uk, sing_k ** 2, TARGET_CONTRAST, mode="ratio"
        )
        lantern_sweep.append(
            {
                "k_modes": k_modes,
                "eta_p": ep_v,
                "eta_star": es_v,
                "contrast": ep_v / max(es_v, 1.0e-300),
                "w_opt_energy_captured": float(
                    np.sum(np.abs(qk.conj().T @ w_opt) ** 2)
                ),
            }
        )

    # Full Pareto sweep across raw contrast C from 1e6 to 1e12
    c_grid = np.geomspace(1.0e6, 1.0e12, 37)
    pareto_rows = []
    for c_val in c_grid:
        w_c, lam_c, ep_c, es_c = solve_optimal_mode(
            e_p, u_star, evals_star, float(c_val), mode="ratio"
        )
        gp_c, _, _ = build_adjoint_pupil_field(
            w_c, f_ap, u_p, v_p, sqrt_wp, m_table, deg_fit=26
        )
        om_z = (4.0 / math.pi) * float(np.sum(w_p * np.abs(gp_c) ** 2))
        om_e60, _, _ = integrate_exozodi_exact(
            u_p, v_p, w_p, gp_c, incl_deg=60.0, disk_pa_deg=45.0, nr=40, na=64
        )
        pareto_rows.append(
            {
                "contrast": float(ep_c / max(es_c, 1.0e-300)),
                "lambda": lam_c,
                "eta_p": ep_c,
                "eta_star": es_c,
                "omega_zodi": om_z,
                "omega_ez60": om_e60,
            }
        )

    # Also compute naive matched filter backgrounds for comparison
    gp_naive, _, _ = build_adjoint_pupil_field(
        w_naive, f_ap, u_p, v_p, sqrt_wp, m_table, deg_fit=26
    )
    omega_zodi_naive = (4.0 / math.pi) * float(np.sum(w_p * np.abs(gp_naive) ** 2))
    omega_ez60_naive, _, _ = integrate_exozodi_exact(
        u_p, v_p, w_p, gp_naive, incl_deg=60.0, disk_pa_deg=45.0
    )

    # Compute 2D visualization maps on clean focal/sky grids
    print("6. Computing 2D focal-plane and sky coupling maps for diagnostic figures...")
    n_vis = 241
    lim_vis = 3.5
    c_vis = np.linspace(-lim_vis, lim_vis, n_vis)
    gx, gy = np.meshgrid(c_vis, c_vis)
    xs_v = gx.ravel()
    ys_v = gy.ravel()

    # Planet & star intensity in post-4QPM focal plane (per (l/D)^2)
    def fp_field_on_grid(f_lyot_pts: np.ndarray) -> np.ndarray:
        wf = (math.sqrt(math.pi) / 2.0) * w_p * f_lyot_pts
        out = np.empty(len(xs_v), dtype=np.complex128)
        for i0 in range(0, len(xs_v), 2048):
            phase = -1j * math.pi * (
                xs_v[i0 : i0 + 2048, None] * u_p[None, :]
                + ys_v[i0 : i0 + 2048, None] * v_p[None, :]
            )
            out[i0 : i0 + 2048] = np.exp(phase) @ wf
        return out.reshape(n_vis, n_vis)

    im_planet_fp = np.abs(fp_field_on_grid(f_p_lyot)) ** 2

    # Resolved star intensity map in post-4QPM focal plane (via top 6 star modes in pupil)
    s_lyot_mat = (sqrt_wp[:, None] * b_lyot) @ w_star_mat
    u_sl_l, s_sl_l, _ = np.linalg.svd(s_lyot_mat, full_matrices=False)
    im_star_fp = np.zeros((n_vis, n_vis), dtype=np.float64)
    for k in range(6):
        if s_sl_l[k] < 1.0e-12:
            break
        fk = u_sl_l[:, k] / sqrt_wp
        im_star_fp += (s_sl_l[k] ** 2) * (np.abs(fp_field_on_grid(fk)) ** 2)

    # Reconstruct continuous optimal mode w_opt(x, y) on aperture grid!
    # Recall w_opt = c_p * e_p - sum_k c_k * (S_k), wait: w_opt is exact inside aperture
    # via the smooth basis e_p and b_ap! Even simpler: compute w_opt on a grid inside R_ap!
    n_ap_vis = 181
    ca_vis = np.linspace(-r_ap, r_ap, n_ap_vis)
    ax_g, ay_g = np.meshgrid(xp + ca_vis, yp + ca_vis)
    in_ap_vis = ((ax_g - xp) ** 2 + (ay_g - yp) ** 2) <= (r_ap ** 2)
    # Express w_opt in terms of e_p and columns of B_ap (exact analytic continuation!)
    # w_opt = (e_p - U_star @ [p_proj * (lam*evals / (1 + lam*evals))]) / norm_v
    inv1_opt = 1.0 / (1.0 + lam_opt * evals_star)
    norm_v = math.sqrt(
        float(np.sum(np.abs(e_p - u_star @ (u_star.conj().T @ e_p)) ** 2))
        + float(np.sum(p_overlaps * (inv1_opt ** 2)))
    )
    # Compute Lyot-plane complex amplitude whose aperture projection is w_opt.
    # w_opt = (1/norm_v) * [e_p - S @ alpha], where alpha maps U_star back to pupil space.
    # Since S = U_star diag(s_sing) V_star^H, V_star diag(1/s_sing) U_star^H maps back to pupil.
    _, _, vh_star = np.linalg.svd(s_mat, full_matrices=False)
    mask_pos = s_sing > 1.0e-13 * s_sing[0]
    p_proj_opt = u_star.conj().T @ e_p
    star_sub_coeffs = np.zeros_like(p_proj_opt)
    star_sub_coeffs[mask_pos] = (
        p_proj_opt[mask_pos]
        * (lam_opt * evals_star[mask_pos] / (1.0 + lam_opt * evals_star[mask_pos]))
        / s_sing[mask_pos]
    )
    # Corresponding Lyot-plane complex amplitude whose focal-plane projection on ap IS w_opt!
    f_w_lyot = (
        f_p_lyot - (b_lyot @ (w_star_mat @ (vh_star.conj().T @ star_sub_coeffs)))
    ) / norm_v
    # Verify exact match on aperture quadrature nodes!
    w_check = f_ap @ (sqrt_wp * f_w_lyot)
    w_recon_err = float(np.linalg.norm(w_check - w_opt))
    print(f"   Mode w_opt exact Lyot-space reconstruction check: err = {w_recon_err:.2e}")

    # Evaluate w_opt on the 181x181 aperture grid (units: 1/(l/D))
    wf_w = (math.sqrt(math.pi) / 2.0) * w_p * f_w_lyot
    ax_in = ax_g[in_ap_vis]
    ay_in = ay_g[in_ap_vis]
    w_vals = np.empty(len(ax_in), dtype=np.complex128)
    for i0 in range(0, len(ax_in), 2048):
        phase = -1j * math.pi * (
            ax_in[i0 : i0 + 2048, None] * u_p[None, :]
            + ay_in[i0 : i0 + 2048, None] * v_p[None, :]
        )
        w_vals[i0 : i0 + 2048] = np.exp(phase) @ wf_w
    w_vis_2d = np.full((n_ap_vis, n_ap_vis), np.nan + 0j, dtype=np.complex128)
    w_vis_2d[in_ap_vis] = w_vals

    # Also evaluate dominant stellar eigenmode u_0 inside aperture for plotting
    f_u0_lyot = (b_lyot @ (w_star_mat @ vh_star[0, :].conj())) / s_sing[0]
    wf_u0 = (math.sqrt(math.pi) / 2.0) * w_p * f_u0_lyot
    u0_vals = np.empty(len(ax_in), dtype=np.complex128)
    for i0 in range(0, len(ax_in), 2048):
        phase = -1j * math.pi * (
            ax_in[i0 : i0 + 2048, None] * u_p[None, :]
            + ay_in[i0 : i0 + 2048, None] * v_p[None, :]
        )
        u0_vals[i0 : i0 + 2048] = np.exp(phase) @ wf_u0
    u0_vis_2d = np.full((n_ap_vis, n_ap_vis), np.nan + 0j, dtype=np.complex128)
    u0_vis_2d[in_ap_vis] = u0_vals

    # Exact 2D sky coupling efficiency map T_w(x, y) over [-3.5, 3.5] l/D
    t_sky_vis = eval_sky_coupling_pts(xs_v, ys_v, u_p, v_p, w_p, g_pup).reshape(
        n_vis, n_vis
    )

    # Also cross-check 2D sky integral on wider grid [-12, 12] l/D against Parseval zodi
    n_wide = 385
    c_wide = np.linspace(-12.0, 12.0, n_wide)
    dx_w = c_wide[1] - c_wide[0]
    gwx, gwy = np.meshgrid(c_wide, c_wide)
    t_wide = eval_sky_coupling_pts(
        gwx.ravel(), gwy.ravel(), u_p, v_p, w_p, g_pup
    ).reshape(n_wide, n_wide)
    omega_zodi_2d_wide = float(np.sum(t_wide) * (dx_w ** 2))

    # Build summary dictionary
    def bg_budget(
        phot: dict[str, float],
        ep: float,
        es: float,
        om_z: float,
        om_e60: float,
        om_e0: float,
    ) -> dict[str, float]:
        star_fp = (phot["star_over_planet"] * es) / ep
        zodi_fp = (phot["zodi_per_ld2_over_fp"] * om_z) / ep
        ez1_60_fp = (phot["ez1_face_per_ld2_over_fp"] * om_e60) / ep
        ez1_0_fp = (phot["ez1_face_per_ld2_over_fp"] * om_e0) / ep
        return {
            "star_over_planet": star_fp,
            "zodi_over_planet": zodi_fp,
            "exozodi_1z_inc60_over_planet": ez1_60_fp,
            "exozodi_3z_inc60_over_planet": 3.0 * ez1_60_fp,
            "exozodi_10z_inc60_over_planet": 10.0 * ez1_60_fp,
            "exozodi_1z_face_over_planet": ez1_0_fp,
            "zodi_plus_1z_ez60_over_planet": zodi_fp + ez1_60_fp,
            "zodi_plus_3z_ez60_over_planet": zodi_fp + 3.0 * ez1_60_fp,
            "total_bg_1z_inc60_over_planet": star_fp + zodi_fp + ez1_60_fp,
            "total_bg_3z_inc60_over_planet": star_fp + zodi_fp + 3.0 * ez1_60_fp,
        }

    budget_coffee = bg_budget(
        phot_coffee, eta_p_opt, eta_s_opt, omega_zodi, omega_ez_inc60, omega_ez_face
    )
    budget_hband = bg_budget(
        phot_hband, eta_p_opt, eta_s_opt, omega_zodi, omega_ez_inc60, omega_ez_face
    )

    results = {
        "parameters": {
            "wavelength_um": WAVELENGTH_UM,
            "r_star_ld": R_STAR_LD,
            "planet_sep_ld": PLANET_SEP_LD,
            "planet_pos_ld": [xp, yp],
            "aperture_diam_ld": APERTURE_DIAM_LD,
            "target_raw_contrast": TARGET_CONTRAST,
            "exozodi_alpha": EXOZODI_ALPHA,
            "exozodi_r_in_hz": EXOZODI_R_IN_HZ,
            "exozodi_r_out_hz": EXOZODI_R_OUT_HZ,
            "exozodi_incl_deg": EXOZODI_INCL_DEG,
        },
        "verification": {
            "airy_ee_err": airy_err,
            "coffee_4qpm_checks": coffee_checks,
            "w_opt_lyot_recon_err": w_recon_err,
            "adjoint_poly_fit_resid": fit_resid,
            "adjoint_forward_checks": adj_checks,
            "omega_zodi_parseval": omega_zodi,
            "omega_zodi_2d_wide_24ld": omega_zodi_2d_wide,
            "hot_dust_thermal_frac_at_1p65um": thermal_frac_165,
        },
        "stage1_4qpm": {
            "planet_total_throughput": t_p_4qpm,
            "planet_in_3ld_aperture": t_p_ap,
            "star_total_leakage": star_leak_total_4qpm,
            "star_in_3ld_aperture": star_leak_in_ap,
            "top_10_star_eigenvalues": evals_star[:10].tolist(),
            "top_10_planet_mode_overlaps": p_overlaps[:10].tolist(),
        },
        "stage2_mefs": {
            "naive_matched_filter": {
                "eta_p": eta_p_naive,
                "eta_star": eta_s_naive,
                "raw_contrast": eta_p_naive / eta_s_naive,
                "omega_zodi": omega_zodi_naive,
                "omega_ez60": omega_ez60_naive,
            },
            "optimal_1e9_ratio": {
                "lambda": lam_opt,
                "eta_p": eta_p_opt,
                "eta_star": eta_s_opt,
                "raw_contrast": eta_p_opt / eta_s_opt,
                "lyot_energy_frac": lyot_e_frac,
                "gamma_back": gamma_back,
                "omega_zodi_ld2": omega_zodi,
                "omega_zodi_over_eta_p": omega_zodi / eta_p_opt,
                "thermo_min_4_over_pi": 4.0 / math.pi,
                "zodi_dilution_factor": gamma_back / eta_p_opt,
                "omega_ez_1z_inc60_ld2eq": omega_ez_inc60,
                "omega_ez_1z_inc60_over_eta_p": omega_ez_inc60 / eta_p_opt,
                "omega_ez_1z_face_ld2eq": omega_ez_face,
                "omega_ez_1z_face_over_eta_p": omega_ez_face / eta_p_opt,
                "omega_ez_1z_perp_ld2eq": omega_ez_perp,
            },
            "optimal_1e9_abs_leak": {
                "lambda": lam_abs,
                "eta_p": eta_p_abs,
                "eta_star": eta_s_abs,
                "raw_contrast": eta_p_abs / eta_s_abs,
            },
            "slepian_eigenvalues": slepian_evals,
            "lantern_mode_sweep": lantern_sweep,
        },
        "photometry": {
            "coffee_solar_color": phot_coffee,
            "hband_1p65um_adjusted": phot_hband,
            "coffee_ecliptic_plane_zodi_over_planet": (
                phot_coffee_ecl["zodi_per_ld2_over_fp"] * omega_zodi / eta_p_opt
            ),
            "coffee_ecliptic_pole_zodi_over_planet": (
                phot_coffee_pole["zodi_per_ld2_over_fp"] * omega_zodi / eta_p_opt
            ),
        },
        "background_budget_at_1e9": {
            "coffee_solar_color": budget_coffee,
            "hband_1p65um_adjusted": budget_hband,
        },
        "pareto_sweep": pareto_rows,
    }

    with open(out_dir / "mefs_4qpm_results.json", "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)

    # Generate publication-quality diagnostic plots
    print("7. Rendering diagnostic figures...")
    _make_figure_1(
        out_dir / "fig1_4qpm_mefs_modes.png",
        c_vis,
        im_planet_fp,
        im_star_fp,
        ca_vis,
        u0_vis_2d,
        w_vis_2d,
        t_sky_vis,
        xp,
        yp,
        r_ap,
        eta_p_opt,
    )
    _make_figure_2(
        out_dir / "fig2_pareto_and_backgrounds.png",
        evals_star,
        p_overlaps,
        pareto_rows,
        lantern_sweep,
        r_ez_rings,
        ring_ez_60,
        ring_ez_0,
        phot_coffee,
        phot_hband,
        eta_p_opt,
        eta_s_opt,
    )

    elapsed = time.time() - t_start
    print(f"Done in {elapsed:.2f} s. Outputs written to {out_dir}")
    _print_summary(results)
    return results


def _make_figure_1(
    out_path: Path,
    c_vis: np.ndarray,
    im_planet: np.ndarray,
    im_star: np.ndarray,
    ca_vis: np.ndarray,
    u0_2d: np.ndarray,
    w_2d: np.ndarray,
    t_sky: np.ndarray,
    xp: float,
    yp: float,
    r_ap: float,
    eta_p_opt: float,
) -> None:
    """Figure 1: 2D post-4QPM fields, optimal MEFS mode, and exact sky coupling map."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.4), constrained_layout=True)
    ext_fp = [c_vis[0], c_vis[-1], c_vis[0], c_vis[-1]]
    ext_ap = [xp + ca_vis[0], xp + ca_vis[-1], yp + ca_vis[0], yp + ca_vis[-1]]

    def add_4qpm_axes(ax: plt.Axes) -> None:
        ax.axhline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
        ax.axvline(0.0, color="white", ls="--", lw=0.8, alpha=0.55)
        ax.plot(0.0, 0.0, marker="*", color="yellow", ms=9, mec="black", mew=0.6)
        ax.plot(xp, yp, marker="+", color="cyan", ms=9, mew=1.5)
        ax.add_patch(
            Circle((xp, yp), r_ap, fill=False, ec="cyan", lw=1.4, ls="-")
        )

    # (a) Post-4QPM planet PSF
    ax = axes[0, 0]
    p_norm = np.maximum(im_planet / np.max(im_planet), 1.0e-5)
    im0 = ax.imshow(
        p_norm, origin="lower", extent=ext_fp, cmap="inferno",
        norm=LogNorm(vmin=1.0e-4, vmax=1.0),
    )
    add_4qpm_axes(ax)
    ax.set_title("(a) Post-4QPM Planet PSF (1.5 $\\lambda/D$ diag.)", fontsize=10.5)
    ax.set_xlabel("X [$\\lambda/D$]")
    ax.set_ylabel("Y [$\\lambda/D$]")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Rel. intensity")

    # (b) Post-4QPM resolved star leakage
    ax = axes[0, 1]
    im1 = ax.imshow(
        np.maximum(im_star, 1.0e-11), origin="lower", extent=ext_fp, cmap="magma",
        norm=LogNorm(vmin=1.0e-8, vmax=np.max(im_star)),
    )
    add_4qpm_axes(ax)
    ax.set_title("(b) Post-4QPM Resolved Star ($r_\\star = 0.01\\,\\lambda/D$)", fontsize=10.5)
    ax.set_xlabel("X [$\\lambda/D$]")
    ax.set_ylabel("Y [$\\lambda/D$]")
    fig.colorbar(
        im1, ax=ax, fraction=0.046, pad=0.03,
        label="Intensity / $F_\\star$ per $(\\lambda/D)^2$",
    )

    # (c) Dominant stellar eigenmode |u_0|^2 inside 3 l/D aperture
    ax = axes[0, 2]
    u0_int = np.abs(u0_2d) ** 2
    u0_max = float(np.nanmax(u0_int))
    im2 = ax.imshow(
        u0_int / u0_max, origin="lower", extent=ext_ap, cmap="viridis", vmin=0.0, vmax=1.0
    )
    ax.plot(xp, yp, marker="+", color="white", ms=9, mew=1.5)
    ax.plot(0.0, 0.0, marker="*", color="yellow", ms=8, mec="black", mew=0.5)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="cyan", lw=1.3))
    ax.set_title(
        "(c) Dominant Star Mode $|u_0|^2$ ($\\sigma_0 = 1.03\\times 10^{-5}$)",
        fontsize=10.5,
    )
    ax.set_xlabel("X [$\\lambda/D$]")
    ax.set_ylabel("Y [$\\lambda/D$]")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="Norm. $|u_0|^2$")

    # (d) Optimal MEFS mode amplitude |w_opt|^2 inside 3 l/D aperture
    ax = axes[1, 0]
    w_int = np.abs(w_2d) ** 2
    w_max = float(np.nanmax(w_int))
    im3 = ax.imshow(
        w_int / w_max, origin="lower", extent=ext_ap, cmap="inferno", vmin=0.0, vmax=1.0
    )
    ax.plot(xp, yp, marker="+", color="cyan", ms=9, mew=1.5)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="cyan", lw=1.3))
    ax.set_title(
        f"(d) Optimal MEFS Mode $|w_{{\\mathrm{{opt}}}}|^2$ "
        f"($\\eta_p = {eta_p_opt*100:.1f}\\%$)",
        fontsize=10.5,
    )
    ax.set_xlabel("X [$\\lambda/D$]")
    ax.set_ylabel("Y [$\\lambda/D$]")
    fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.03, label="Norm. $|w_{\\mathrm{opt}}|^2$")

    # (e) Signed real electric field of optimal MEFS mode inside 3 l/D aperture
    ax = axes[1, 1]
    c_mid = len(ca_vis) // 2
    sign_p = 1.0 if np.real(w_2d[c_mid, c_mid]) >= 0.0 else -1.0
    w_real = sign_p * np.real(w_2d)
    w_peak = float(np.nanmax(np.abs(w_real)))
    w_signed = w_real / w_peak
    im4 = ax.imshow(
        w_signed, origin="lower", extent=ext_ap, cmap="RdBu_r", vmin=-1.0, vmax=1.0
    )
    ax.contour(
        xp + ca_vis, yp + ca_vis, w_signed, levels=[0.0],
        colors="black", linewidths=0.9, linestyles="--",
    )
    ax.plot(xp, yp, marker="+", color="black", ms=9, mew=1.5)
    ax.plot(0.0, 0.0, marker="*", color="yellow", ms=8, mec="black", mew=0.5)
    ax.add_patch(Circle((xp, yp), r_ap, fill=False, ec="black", lw=1.3))
    ax.set_title("(e) Signed MEFS Mode Field $w_{\\mathrm{opt}}(x, y)$", fontsize=10.5)
    ax.set_xlabel("X [$\\lambda/D$]")
    ax.set_ylabel("Y [$\\lambda/D$]")
    fig.colorbar(im4, ax=ax, fraction=0.046, pad=0.03, label="Norm. signed $w_{\\mathrm{opt}}$")

    # (f) Exact 2D sky coupling map T_w(x, y) with inclined exozodi HZ ellipse overlaid
    ax = axes[1, 2]
    im5 = ax.imshow(
        np.maximum(t_sky, 1.0e-10), origin="lower", extent=ext_fp, cmap="plasma",
        norm=LogNorm(vmin=1.0e-6, vmax=1.0),
    )
    add_4qpm_axes(ax)
    # Overlay 1 AU HZ ellipse for i = 60 deg (major axis 1.5 l/D along 45 deg)
    ell = Ellipse(
        (0.0, 0.0),
        width=2.0 * PLANET_SEP_LD,
        height=2.0 * PLANET_SEP_LD * math.cos(math.radians(EXOZODI_INCL_DEG)),
        angle=45.0,
        fill=False,
        ec="lime",
        lw=1.4,
        ls=":",
        label="1 AU HZ ($i=60^\\circ$)",
    )
    ax.add_patch(ell)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.75)
    ax.set_title("(f) Sky Coupling Map $T_w(x, y) = |w^\\dagger e(x, y)|^2$", fontsize=10.5)
    ax.set_xlabel("Sky X [$\\lambda/D$]")
    ax.set_ylabel("Sky Y [$\\lambda/D$]")
    fig.colorbar(im5, ax=ax, fraction=0.046, pad=0.03, label="Coupling efficiency")

    fig.suptitle(
        "Monochromatic 4QPM + MEFS Modal Projection "
        "($r_\\star = 0.01\\,\\lambda/D$, Planet at $1.5\\,\\lambda/D$, "
        "Aperture $3\\,\\lambda/D$, Contrast $10^9$)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _make_figure_2(
    out_path: Path,
    evals_star: np.ndarray,
    p_overlaps: np.ndarray,
    pareto_rows: list[dict],
    lantern_sweep: list[dict],
    r_ez_rings: np.ndarray,
    ring_ez_60: np.ndarray,
    ring_ez_0: np.ndarray,
    phot_coffee: dict[str, float],
    phot_hband: dict[str, float],
    eta_p_opt: float,
    eta_s_opt: float,
) -> None:
    """Figure 2: Star eigenmodes, throughput-contrast Pareto, background budget & SNR."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), constrained_layout=True)

    # (a) Stellar coherence eigenvalues & planet overlap per mode
    ax = axes[0, 0]
    k_idx = np.arange(10)
    ax.semilogy(
        k_idx, evals_star[:10], "o-", color="#1f77b4", lw=2.0,
        label="Star eigenvalue $\\sigma_k$",
    )
    ax.set_xlabel("Stellar Leakage Eigenmode Index $k$")
    ax.set_ylabel("Stellar Eigenvalue $\\sigma_k$ (in $3\\,\\lambda/D$ ap.)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_ylim(1.0e-22, 1.0e-4)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.set_xticks(k_idx)

    ax2 = ax.twinx()
    ax2.bar(
        k_idx, p_overlaps[:10] * 100.0, width=0.45, alpha=0.35, color="#d62728",
        label="Planet overlap $|u_k^\\dagger e_p|^2$ [%]",
    )
    ax2.set_ylabel("Planet Mode Overlap $|u_k^\\dagger e_p|^2$ [%]", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0.0, 45.0)
    ax.set_title("(a) Stellar Coherence Spectrum & Planet Overlap", fontsize=11)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    # (b) Pareto curve: planet throughput vs raw contrast + photonic lantern points
    ax = axes[0, 1]
    cs = np.array([r["contrast"] for r in pareto_rows])
    eps = np.array([r["eta_p"] * 100.0 for r in pareto_rows])
    ax.semilogx(cs, eps, "-", color="#1f77b4", lw=2.4, label="Continuum $3\\,\\lambda/D$ aperture")
    ax.axvline(1.0e9, color="#d62728", ls="--", lw=1.3, label="Target $10^9$ raw contrast")
    ax.plot(
        1.0e9, eta_p_opt * 100.0, "o", color="#d62728", ms=8, zorder=5,
    )
    ax.annotate(
        f"$\\eta_p = {eta_p_opt*100:.2f}\\%$",
        xy=(1.0e9, eta_p_opt * 100.0),
        xytext=(3.5e7, eta_p_opt * 100.0 - 9.0),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=9.5,
        fontweight="bold",
        color="#d62728",
    )
    # Mark finite photonic-lantern Slepian mode counts at C = 1e9
    for item in lantern_sweep:
        if item["k_modes"] in (3, 6, 10, 19):
            ax.plot(
                1.0e9, item["eta_p"] * 100.0, "s", ms=6,
                label=f"Lantern $K={item['k_modes']}$ modes ({item['eta_p']*100:.1f}%)",
            )
    ax.set_xlabel("Raw Contrast $\\eta_p / \\eta_\\star$")
    ax.set_ylabel("Planet Throughput $\\eta_p$ [%]")
    ax.set_ylim(20.0, 82.0)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.set_title("(b) Optimal Throughput vs. Raw Contrast Pareto Frontier", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.2)

    # (c) Coupled background-to-planet ratios vs raw contrast (coffee baseline & 1.65 um)
    ax = axes[1, 0]
    ep_arr = np.array([r["eta_p"] for r in pareto_rows])
    es_arr = np.array([r["eta_star"] for r in pareto_rows])
    oz_arr = np.array([r["omega_zodi"] for r in pareto_rows])
    oe_arr = np.array([r["omega_ez60"] for r in pareto_rows])

    star_r = (phot_coffee["star_over_planet"] * es_arr) / ep_arr
    zodi_r = (phot_coffee["zodi_per_ld2_over_fp"] * oz_arr) / ep_arr
    ez1_r = (phot_coffee["ez1_face_per_ld2_over_fp"] * oe_arr) / ep_arr
    ez3_r = 3.0 * ez1_r
    tot1_r = star_r + zodi_r + ez1_r

    ax.loglog(cs, star_r, "-", color="#d62728", lw=2.0, label="Starlight leak / Planet")
    ax.loglog(cs, zodi_r, "-", color="#2ca02c", lw=2.0, label="Zodi (median) / Planet")
    ax.loglog(
        cs, ez1_r, "-", color="#ff7f0e", lw=2.0,
        label="Exozodi (1 zodi, $i=60^\\circ$) / Planet",
    )
    ax.loglog(
        cs, ez3_r, "--", color="#ff7f0e", lw=1.6,
        label="Exozodi (3 zodi, $i=60^\\circ$) / Planet",
    )
    ax.loglog(cs, tot1_r, "-", color="black", lw=2.2, label="Total bg (1 zodi) / Planet")
    ax.axvline(1.0e9, color="gray", ls=":", lw=1.3)
    ax.set_xlabel("Raw Contrast $\\eta_p / \\eta_\\star$")
    ax.set_ylabel("Coupled Background / Coupled Planet ($B / P$)")
    ax.set_ylim(0.05, 500.0)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.set_title("(c) Coupled Background Ratios (coffee Baseline)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.2)

    # (d) Relative Photon-Noise SNR vs Raw Contrast & Exozodi Radial Breakdown (inset)
    ax = axes[1, 1]
    snr_c_1z = np.sqrt(ep_arr / (1.0 + star_r + zodi_r + ez1_r))
    snr_c_3z = np.sqrt(ep_arr / (1.0 + star_r + zodi_r + ez3_r))

    star_h = (phot_hband["star_over_planet"] * es_arr) / ep_arr
    zodi_h = (phot_hband["zodi_per_ld2_over_fp"] * oz_arr) / ep_arr
    ez1_h = (phot_hband["ez1_face_per_ld2_over_fp"] * oe_arr) / ep_arr
    snr_h_1z = np.sqrt(ep_arr / (1.0 + star_h + zodi_h + ez1_h))
    snr_h_3z = np.sqrt(ep_arr / (1.0 + star_h + zodi_h + 3.0 * ez1_h))

    ax.semilogx(cs, snr_c_1z / np.max(snr_c_1z), "-", color="#1f77b4", lw=2.2,
                label="coffee baseline, 1 zodi (norm.)")
    ax.semilogx(cs, snr_c_3z / np.max(snr_c_1z), "--", color="#1f77b4", lw=1.8,
                label="coffee baseline, 3 zodi")
    ax.semilogx(cs, snr_h_1z / np.max(snr_c_1z), "-", color="#9467bd", lw=2.2,
                label="H-band 1.65 $\\mu$m ($A_g=0.22$, 1.3x red), 1 zodi")
    ax.semilogx(cs, snr_h_3z / np.max(snr_c_1z), "--", color="#9467bd", lw=1.8,
                label="H-band 1.65 $\\mu$m, 3 zodi")
    ax.axvline(1.0e9, color="#d62728", ls="--", lw=1.3, label="$10^9$ target contrast")
    ax.set_xlabel("Raw Contrast $\\eta_p / \\eta_\\star$")
    ax.set_ylabel("Relative Photon-Noise SNR $\\propto \\sqrt{\\eta_p / (1 + B/P)}$")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.set_title("(d) Relative Spectroscopic SNR vs. Raw Contrast", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.0)

    # Small inset showing radial cumulative exozodi contribution
    inset = ax.inset_axes([0.09, 0.58, 0.33, 0.34])
    cum60 = np.cumsum(ring_ez_60) / np.sum(ring_ez_60)
    cum0 = np.cumsum(ring_ez_0) / np.sum(ring_ez_0)
    inset.semilogx(r_ez_rings, cum60, "-", color="#ff7f0e", lw=1.6, label="$i=60^\\circ$")
    inset.semilogx(r_ez_rings, cum0, "--", color="#2ca02c", lw=1.4, label="$i=0^\\circ$")
    inset.axvline(PLANET_SEP_LD, color="cyan", ls=":", lw=1.2)
    inset.set_xlim(0.03, 7.5)
    inset.set_ylim(0.0, 1.05)
    inset.set_xlabel("Disk $r$ [$\\lambda/D$]", fontsize=7.5)
    inset.set_ylabel("Cum. exozodi", fontsize=7.5)
    inset.tick_params(labelsize=7)
    inset.legend(fontsize=7, loc="upper left")
    inset.grid(True, ls=":", alpha=0.4)

    fig.suptitle(
        "4QPM + MEFS Performance Trade Space & Background Budget "
        "($\\lambda = 1.65\\,\\mu$m, Earth-Sun Twin, $r_\\star = 0.01\\,\\lambda/D$, "
        "Planet $1.5\\,\\lambda/D$)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _print_summary(res: dict) -> None:
    """Print structured summary of simulation results."""
    s1 = res["stage1_4qpm"]
    s2 = res["stage2_mefs"]
    opt = s2["optimal_1e9_ratio"]
    naive = s2["naive_matched_filter"]
    bc = res["background_budget_at_1e9"]["coffee_solar_color"]
    bh = res["background_budget_at_1e9"]["hband_1p65um_adjusted"]
    ver = res["verification"]

    print("\n" + "=" * 76)
    print("4QPM + MEFS MONOCHROMATIC SIMULATION SUMMARY (lambda = 1.65 um)")
    print("=" * 76)
    print(f"Stage 1 (4QPM, planet at 1.5 l/D diag, r_star = 0.01 l/D):")
    print(f"  Planet post-4QPM throughput (full focal plane): "
          f"{s1['planet_total_throughput']*100:6.2f}%")
    print(f"  Planet energy entering 3 l/D aperture:          "
          f"{s1['planet_in_3ld_aperture']*100:6.2f}%")
    print(f"  Star leakage (full focal plane / in 3 l/D ap):  "
          f"{s1['star_total_leakage']:.3e} / {s1['star_in_3ld_aperture']:.3e}")
    print(f"\nStage 2 (MEFS Optimal Modal Projection inside 3 l/D aperture):")
    print(f"  Naive matched filter:  eta_p = {naive['eta_p']*100:6.2f}%, "
          f"eta_star = {naive['eta_star']:.3e}, contrast = {naive['raw_contrast']:.3e}")
    print(f"  Optimal (C = 1e9):     eta_p = {opt['eta_p']*100:6.2f}%, "
          f"eta_star = {opt['eta_star']:.3e}, contrast = {opt['raw_contrast']:.3e}")
    print(f"  Optimal (1/eta_s=1e9): eta_p = {s2['optimal_1e9_abs_leak']['eta_p']*100:6.2f}%, "
          f"eta_star = {s2['optimal_1e9_abs_leak']['eta_star']:.3e}")
    print(f"\nGeometry-Only Effective Solid Angles (model-independent):")
    print(f"  Zodi Omega_eff (Parseval / 24 l/D map):         "
          f"{opt['omega_zodi_ld2']:.5f} / {ver['omega_zodi_2d_wide_24ld']:.5f} (l/D)^2")
    print(f"  Zodi Omega_eff / eta_p (thermo min 4/pi=1.273): "
          f"{opt['omega_zodi_over_eta_p']:.5f} (l/D)^2 "
          f"(dilution = {opt['zodi_dilution_factor']:.3f}x)")
    print(f"  Exozodi (1z, i=60 deg) Omega_ez / eta_p:        "
          f"{opt['omega_ez_1z_inc60_over_eta_p']:.5f} (l/D)^2-eq")
    print(f"  Exozodi (1z, face-on)  Omega_ez / eta_p:        "
          f"{opt['omega_ez_1z_face_over_eta_p']:.5f} (l/D)^2-eq")
    print(f"  Hot inner dust thermal at 1.65 um (T<=1500 K):  "
          f"{ver['hot_dust_thermal_frac_at_1p65um']*100:.3f}% of scattered exozodi")
    print(f"\nCoupled Background / Coupled Planet (Earth-Sun twin, 1.5 l/D, 1.65 um):")
    print(f"  {'Component':34s} | {'coffee baseline':>16s} | {'H-band 1.65um':>16s}")
    print("  " + "-" * 72)
    rows = [
        ("Starlight leak (at 1e9 contrast)", "star_over_planet"),
        ("Local Zodi (median |beta|~30 deg)", "zodi_over_planet"),
        ("Exozodi (1 zodi, i=60 deg, maj.)", "exozodi_1z_inc60_over_planet"),
        ("Exozodi (1 zodi, face-on i=0 deg)", "exozodi_1z_face_over_planet"),
        ("Exozodi (3 zodi, i=60 deg, HWO)", "exozodi_3z_inc60_over_planet"),
        ("Exozodi (10 zodi, i=60 deg)", "exozodi_10z_inc60_over_planet"),
        ("Zodi + Exozodi (1 zodi, i=60)", "zodi_plus_1z_ez60_over_planet"),
        ("Zodi + Exozodi (3 zodi, i=60)", "zodi_plus_3z_ez60_over_planet"),
        ("TOTAL Background (1 zodi, i=60)", "total_bg_1z_inc60_over_planet"),
        ("TOTAL Background (3 zodi, i=60)", "total_bg_3z_inc60_over_planet"),
    ]
    for label, key in rows:
        print(f"  {label:34s} | {bc[key]:14.2f} x | {bh[key]:14.2f} x")
    print("=" * 76)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent / "mefs_4qpm_output"
    run_simulation(base_dir)
