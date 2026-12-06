"""Core optics, dual-DM Fresnel, exact 2D 4QPM, and 20-sub-band MEFS engine.

Implements the exact separable 2D Hilbert-transform ideal achromatic pi-step
4-Quadrant Phase Mask (4QPM) coupled to dual 32x32 Fresnel deformable mirrors
and a 20-sub-band polychromatic Slepian photonic lantern + chip MEFS backend.

Reuses physical constants, quadrature helpers, Planck photometry, and
polychromatic chip solvers from `simulations/hwo_broadband_3way/optics_core.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import scipy.fft

_THREEWAY_DIR = Path(__file__).resolve().parent.parent / "hwo_broadband_3way"
if str(_THREEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(_THREEWAY_DIR))

from optics_core import (  # noqa: E402
    ALBEDO_H,
    CORE_STREHL_RADIUS_LD,
    D_BEAM_MM,
    D_TEL_M,
    DARK_CURRENT_GRID,
    DEFAULT_CATALOG_PATH,
    ETA_SYS,
    EXOZODI_ALPHA,
    EXOZODI_INCL_DEG,
    EXOZODI_R_IN_HZ,
    EXOZODI_R_OUT_HZ,
    LAM_MAX_UM,
    LAM_MIN_UM,
    LAM_REF_UM,
    MEFS_APERTURE_RADIUS_LD,
    N_DM_ACT,
    N_GL_SUBBAND,
    N_SUBBANDS,
    T_SUN_K,
    broadband_target_rates,
    build_fourier_op,
    build_subbands,
    disk_quadrature,
    eval_polychromatic_mode_metrics,
    exozodi_disk_quadrature,
    exozodi_disk_quadrature_3panel,
    solve_polychromatic_mefs_fixed_contrast,
    solve_polychromatic_mefs_max_snr,
    solve_polychromatic_mefs_naive,
)

# 4QPM-specific geometry defaults: planet & exozodi major axis along 45 deg
PLANET_PA_4QPM_DEG = 45.0
EXOZODI_PA_4QPM_DEG = 45.0
R_LYOT_4QPM_DEFAULT = 1.00

__all__ = [
    "ALBEDO_H",
    "CORE_STREHL_RADIUS_LD",
    "D_BEAM_MM",
    "D_TEL_M",
    "DARK_CURRENT_GRID",
    "DEFAULT_CATALOG_PATH",
    "ETA_SYS",
    "EXOZODI_ALPHA",
    "EXOZODI_INCL_DEG",
    "EXOZODI_PA_4QPM_DEG",
    "EXOZODI_R_IN_HZ",
    "EXOZODI_R_OUT_HZ",
    "LAM_MAX_UM",
    "LAM_MIN_UM",
    "LAM_REF_UM",
    "MEFS_APERTURE_RADIUS_LD",
    "N_DM_ACT",
    "N_GL_SUBBAND",
    "N_SUBBANDS",
    "PLANET_PA_4QPM_DEG",
    "R_LYOT_4QPM_DEFAULT",
    "T_SUN_K",
    "BroadbandMefs4qpmEngine",
    "DualDm4qpmPropagator",
    "broadband_target_rates",
    "build_fourier_op",
    "build_subbands",
    "disk_quadrature",
    "eval_polychromatic_mode_metrics",
    "exozodi_disk_quadrature",
    "exozodi_disk_quadrature_3panel",
    "five_point_disk_quadrature",
    "solve_polychromatic_mefs_fixed_contrast",
    "solve_polychromatic_mefs_max_snr",
    "solve_polychromatic_mefs_naive",
]


def five_point_disk_quadrature(
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2nd-moment-matched 5-point quadrature on a uniform disk of radius R.

    Matches zeroth, first, and all second moments (<x^2> = <y^2> = R^2 / 4,
    <xy> = 0) of a uniform circular stellar disk exactly, capturing the leading
    R_star^2 finite-star 4QPM leakage with only 5 field propagations.
    """
    if radius <= 0.0:
        return (
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )
    a = float(radius) * math.sqrt(0.75)
    xs = np.array([0.0, a, -a, 0.0, 0.0], dtype=np.float64)
    ys = np.array([0.0, 0.0, 0.0, a, -a], dtype=np.float64)
    ws = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
    return xs, ys, ws


class DualDm4qpmPropagator:
    """2D angular-spectrum Fresnel + Dual 32x32 DM + Ideal Achromatic 4QPM."""

    def __init__(
        self,
        r_lyot: float = R_LYOT_4QPM_DEFAULT,
        n_grid: int = 256,
        n_pup: int = 96,
        d_beam_mm: float = D_BEAM_MM,
        n_act: int = N_DM_ACT,
        act_coupling: float = 0.20,
        n_sub_aa: int = 8,
    ) -> None:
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

        self.i_peak_lyot = (float(np.sum(self.l_stop)) * (self.dx_pup ** 2) / 2.0) ** 2
        self.i_peak_full = (float(np.sum(self.p_ent)) * (self.dx_pup ** 2) / 2.0) ** 2

        self.dx_m = (self.d_beam_mm * 1.0e-3) / self.n_pup
        f1d = scipy.fft.fftfreq(self.n_grid, d=self.dx_m)
        self.f2_grid = f1d[:, None] ** 2 + f1d[None, :] ** 2

        pitch = 2.0 / self.n_act
        act_c = (np.arange(self.n_act, dtype=np.float64) - 0.5 * (self.n_act - 1)) * pitch
        sig = pitch / math.sqrt(2.0 * math.log(1.0 / self.act_coupling))
        g_dm = np.exp(-0.5 * ((self.coords[:, None] - act_c[None, :]) / sig) ** 2)
        g_dm /= float(np.max(np.sum(g_dm, axis=1)))
        self.g_dm = g_dm

        # Exact real skew-symmetric 1D Hilbert kernel H_r (H = i H_r, H @ E @ H^T = H_r @ E @ H_r)
        idx = np.arange(self.n_grid, dtype=np.int64)
        diff = idx[:, None] - idx[None, :]
        self.h_hilb_r = np.ascontiguousarray(
            np.where(
                (diff % 2) != 0,
                2.0 / (math.pi * np.where(diff != 0, diff, 1)),
                0.0,
            ),
            dtype=np.float64,
        )

        # Unit entrance-pupil vector for exact self-adjoint Rouan (2000) nullspace
        p_norm = math.sqrt(float(np.sum(self.p_ent ** 2)))
        self.p_unit = (self.p_ent / p_norm).astype(np.float64)

        # Tight bounding box covering both ent_mask and lyot_mask for exact fast matmuls
        comb = self.ent_mask | self.lyot_mask
        nz = np.where(np.any(comb, axis=1))[0]
        self._pup_i0 = int(nz[0])
        self._pup_i1 = int(nz[-1]) + 1
        sl = slice(self._pup_i0, self._pup_i1)
        self._pup_sl = sl
        self._p_unit_sub = np.ascontiguousarray(self.p_unit[sl, sl])
        self._h_sub = np.ascontiguousarray(self.h_hilb_r[sl, sl])
        self._h_cols = np.ascontiguousarray(self.h_hilb_r[:, sl])
        self._h_rows = np.ascontiguousarray(self.h_hilb_r[sl, :])

        edge_thr = 0.90 * float(np.max(np.abs(self.coords)))
        self._wrap_mask = (np.abs(self.uu) > edge_thr) | (np.abs(self.vv) > edge_thr)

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

    def _real_sandwich(
        self, h_l: np.ndarray, arr: np.ndarray, h_r: np.ndarray
    ) -> np.ndarray:
        """Compute `h_l @ arr @ h_r` via real BLAS3 dgemm on Re/Im parts."""
        if arr.ndim == 2:
            re = (h_l @ np.ascontiguousarray(arr.real)) @ h_r
            im = (h_l @ np.ascontiguousarray(arr.imag)) @ h_r
            return re + 1j * im
        b_sz, m_in, n_in = arr.shape
        m_out = h_l.shape[0]
        n_out = h_r.shape[1]
        re_t = (np.ascontiguousarray(arr.real).reshape(-1, n_in) @ h_r).reshape(
            b_sz, m_in, n_out
        )
        im_t = (np.ascontiguousarray(arr.imag).reshape(-1, n_in) @ h_r).reshape(
            b_sz, m_in, n_out
        )
        re_o = (
            h_l @ re_t.transpose(1, 0, 2).reshape(m_in, -1)
        ).reshape(m_out, b_sz, n_out).transpose(1, 0, 2)
        im_o = (
            h_l @ im_t.transpose(1, 0, 2).reshape(m_in, -1)
        ).reshape(m_out, b_sz, n_out).transpose(1, 0, 2)
        return re_o + 1j * im_o

    def apply_4qpm_pupil(
        self,
        e_pup: np.ndarray,
        input_in_pup_box: bool = False,
        output_in_pup_box: bool = False,
    ) -> np.ndarray:
        """Apply exact wavelength-independent self-adjoint 4QPM operator in pupil plane.

        Supports both 2D `(N, N)` and batched 3D `(B, N, N)` pupil arrays.
        Enforces the continuous Rouan et al. (2000) circular-pupil nullspace
        `A(P) = 0` via exact self-adjoint projection `Pi_perp A_grid Pi_perp`
        where `Pi_perp = I - |p_unit><p_unit|`, eliminating Cartesian rim-Gibbs
        leakage while preserving exact self-adjointness (`A^H = A`) to 1e-15.
        When `input_in_pup_box` or `output_in_pup_box` is True, exploits the
        exact pupil support bounding box for up to 15x faster identical BLAS3.
        """
        sl = self._pup_sl
        if input_in_pup_box:
            e_sub = e_pup[..., sl, sl] if e_pup.shape[-1] == self.n_grid else e_pup
            if e_sub.ndim == 2:
                c1 = np.sum(self._p_unit_sub * e_sub)
                e1_sub = e_sub - c1 * self._p_unit_sub
            else:
                c1 = np.sum(self._p_unit_sub[None, :, :] * e_sub, axis=(-2, -1))
                e1_sub = e_sub - c1[:, None, None] * self._p_unit_sub[None, :, :]
            if output_in_pup_box:
                out_sub = self._real_sandwich(self._h_sub, e1_sub, self._h_sub)
                if out_sub.ndim == 2:
                    c2 = np.sum(self._p_unit_sub * out_sub)
                    return out_sub - c2 * self._p_unit_sub
                c2 = np.sum(self._p_unit_sub[None, :, :] * out_sub, axis=(-2, -1))
                return out_sub - c2[:, None, None] * self._p_unit_sub[None, :, :]
            out = self._real_sandwich(self._h_cols, e1_sub, self._h_rows)
        else:
            if e_pup.ndim == 2:
                c1 = np.sum(self._p_unit_sub * e_pup[sl, sl])
                e1 = e_pup.copy()
                e1[sl, sl] -= c1 * self._p_unit_sub
            else:
                c1 = np.sum(self._p_unit_sub[None, :, :] * e_pup[:, sl, sl], axis=(-2, -1))
                e1 = e_pup.copy()
                e1[:, sl, sl] -= c1[:, None, None] * self._p_unit_sub[None, :, :]
            if output_in_pup_box:
                out_sub = self._real_sandwich(self._h_rows, e1, self._h_cols)
                if out_sub.ndim == 2:
                    c2 = np.sum(self._p_unit_sub * out_sub)
                    return out_sub - c2 * self._p_unit_sub
                c2 = np.sum(self._p_unit_sub[None, :, :] * out_sub, axis=(-2, -1))
                return out_sub - c2[:, None, None] * self._p_unit_sub[None, :, :]
            out = self._real_sandwich(self.h_hilb_r, e1, self.h_hilb_r)

        if out.ndim == 2:
            c2 = np.sum(self._p_unit_sub * out[sl, sl])
            out[sl, sl] -= c2 * self._p_unit_sub
            return out
        c2 = np.sum(self._p_unit_sub[None, :, :] * out[:, sl, sl], axis=(-2, -1))
        out[:, sl, sl] -= c2[:, None, None] * self._p_unit_sub[None, :, :]
        return out

    def _fresnel_step(self, field: np.ndarray, z_m: float, lam_um: float) -> np.ndarray:
        """Apply angular-spectrum Fresnel propagation, bypassing identity when z==0."""
        if abs(z_m) < 1.0e-14:
            return field
        h_k = self.fresnel_kernel(z_m, lam_um)
        return scipy.fft.ifft2(
            scipy.fft.fft2(field, axes=(-2, -1)) * h_k, axes=(-2, -1)
        )

    def propagate_to_lyot(
        self,
        e_ent_2d: np.ndarray,
        lam_um: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
    ) -> tuple[np.ndarray, float]:
        """Propagate 2D entrance field through DM1, DM2, ideal 4QPM, and Lyot stop."""
        is_flat = (
            abs(z1_m) < 1.0e-14
            and abs(z2_m) < 1.0e-14
            and not np.any(a1_um)
            and not np.any(a2_um)
        )
        if is_flat:
            sl = self._pup_sl
            e_lyot = np.zeros_like(e_ent_2d, dtype=np.complex128)
            e_lyot[sl, sl] = self.l_stop[sl, sl] * self.apply_4qpm_pupil(
                e_ent_2d[sl, sl], input_in_pup_box=True, output_in_pup_box=True
            )
            return e_lyot, 0.0

        k_dm = 4.0 * math.pi / float(lam_um)
        ph1 = np.exp(1j * k_dm * self.dm_surface_um(a1_um))
        ph2 = np.exp(1j * k_dm * self.dm_surface_um(a2_um))
        e1_post = self._fresnel_step(e_ent_2d, z1_m, lam_um) * ph1
        e2_post = self._fresnel_step(e1_post, z2_m - z1_m, lam_um) * ph2
        e_pup = self._fresnel_step(e2_post, -z2_m, lam_um)

        wrap_frac = float(np.sum(np.abs(e_pup[self._wrap_mask]) ** 2)) / max(
            float(np.sum(np.abs(e_ent_2d) ** 2)), 1.0e-30
        )
        sl = self._pup_sl
        e_lyot = np.zeros_like(e_pup)
        e_lyot[sl, sl] = self.l_stop[sl, sl] * self.apply_4qpm_pupil(
            e_pup, input_in_pup_box=False, output_in_pup_box=True
        )
        return e_lyot, wrap_frac

    def propagate_to_lyot_batch(
        self,
        e_ent_batch: np.ndarray,
        lam_um: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
    ) -> tuple[np.ndarray, float]:
        """Propagate batched `(B, N, N)` entrance fields to Lyot plane."""
        is_flat = (
            abs(z1_m) < 1.0e-14
            and abs(z2_m) < 1.0e-14
            and not np.any(a1_um)
            and not np.any(a2_um)
        )
        if is_flat:
            sl = self._pup_sl
            e_lyot = np.zeros_like(e_ent_batch, dtype=np.complex128)
            e_lyot[:, sl, sl] = self.l_stop[None, sl, sl] * self.apply_4qpm_pupil(
                e_ent_batch[:, sl, sl], input_in_pup_box=True, output_in_pup_box=True
            )
            return e_lyot, 0.0

        k_dm = 4.0 * math.pi / float(lam_um)
        ph1 = np.exp(1j * k_dm * self.dm_surface_um(a1_um))
        ph2 = np.exp(1j * k_dm * self.dm_surface_um(a2_um))
        e1_post = self._fresnel_step(e_ent_batch, z1_m, lam_um) * ph1
        e2_post = self._fresnel_step(e1_post, z2_m - z1_m, lam_um) * ph2
        e_pup = self._fresnel_step(e2_post, -z2_m, lam_um)

        e_tot = np.sum(np.abs(e_ent_batch) ** 2, axis=(-2, -1))
        e_wrp = np.sum(np.abs(e_pup[:, self._wrap_mask]) ** 2, axis=-1)
        wrap_max = float(np.max(e_wrp / np.maximum(e_tot, 1.0e-30)))
        sl = self._pup_sl
        e_lyot = np.zeros_like(e_pup)
        e_lyot[:, sl, sl] = self.l_stop[None, sl, sl] * self.apply_4qpm_pupil(
            e_pup, input_in_pup_box=False, output_in_pup_box=True
        )
        return e_lyot, wrap_max

    def propagate_to_focal_grid(
        self,
        e_lyot: np.ndarray,
        x_fp_loc: np.ndarray,
        y_fp_loc: np.ndarray,
    ) -> np.ndarray:
        """Propagate 2D or batched `(B, N, N)` Lyot field to separable focal grid."""
        mx = np.exp(-1j * math.pi * np.outer(x_fp_loc, self.coords))
        my = np.exp(-1j * math.pi * np.outer(y_fp_loc, self.coords))
        return (self.dx_pup ** 2 / 2.0) * ((mx @ e_lyot) @ my.T)

    def _build_dh_ops(
        self,
        lams_um: np.ndarray,
        rho_ref: float,
        r_star_ref: float,
        z1_m: float,
        z2_m: float,
        n_dh: int,
        ap_radius: float,
        planet_pa_deg: float = PLANET_PA_4QPM_DEG,
    ) -> tuple[list[dict[str, Any]], np.ndarray, float, float]:
        """Precompute wavelength operators and 45-deg dark-hole geometry masks."""
        lams = np.asarray(lams_um, dtype=np.float64)
        dh_r = ap_radius + 0.05
        dx_dh = 2.0 * dh_r / n_dh
        xdh0 = (np.arange(n_dh, dtype=np.float64) - 0.5 * (n_dh - 1)) * dx_dh
        xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
        rr2 = xxd ** 2 + yyd ** 2
        cos_pa = math.cos(math.radians(planet_pa_deg))
        sin_pa = math.sin(math.radians(planet_pa_deg))

        ops: list[dict[str, Any]] = []
        for lam_i in lams:
            sc = LAM_REF_UM / float(lam_i)
            xp_c = rho_ref * cos_pa * sc
            yp_c = rho_ref * sin_pa * sc
            xd_i = xp_c + xdh0
            yd_i = yp_c + xdh0
            mx = np.exp(-1j * math.pi * np.outer(xd_i, self.coords))
            my = np.exp(-1j * math.pi * np.outer(yd_i, self.coords))
            e_pl0 = self.p_ent * np.exp(1j * math.pi * (xp_c * self.uu + yp_c * self.vv))

            xs_s, ys_s, ws_s = five_point_disk_quadrature(r_star_ref * sc)
            ph_s = 1j * math.pi * (
                xs_s[:, None, None] * self.uu[None, :, :]
                + ys_s[:, None, None] * self.vv[None, :, :]
            )
            e_star_b = self.p_ent[None, :, :] * np.exp(ph_s)

            ops.append(
                {
                    "lam": float(lam_i),
                    "k_dm": 4.0 * math.pi / float(lam_i),
                    "h1": self.fresnel_kernel(z1_m, float(lam_i)),
                    "h12": self.fresnel_kernel(z2_m - z1_m, float(lam_i)),
                    "h2b": self.fresnel_kernel(-z2_m, float(lam_i)),
                    "mx": mx,
                    "my": my,
                    "e_pl0": e_pl0,
                    "e_star_b": e_star_b,
                    "w_star_b": ws_s,
                }
            )
        e_pup_tot = float(np.sum(self.p_ent ** 2)) * (self.dx_pup ** 2)
        return ops, rr2, dx_dh ** 2, e_pup_tot

    def _fwd_adj_field(
        self,
        e_in: np.ndarray,
        ph1: np.ndarray,
        ph2: np.ndarray,
        op: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass (2D or batched 3D) from entrance pupil to dark-hole plane."""
        e1_pre = scipy.fft.ifft2(scipy.fft.fft2(e_in, axes=(-2, -1)) * op["h1"], axes=(-2, -1))
        e1_post = e1_pre * ph1
        e2_pre = scipy.fft.ifft2(
            scipy.fft.fft2(e1_post, axes=(-2, -1)) * op["h12"], axes=(-2, -1)
        )
        e2_post = e2_pre * ph2
        e_pup = scipy.fft.ifft2(
            scipy.fft.fft2(e2_post, axes=(-2, -1)) * op["h2b"], axes=(-2, -1)
        )
        sl = self._pup_sl
        e_lyot_sub = self.l_stop[sl, sl] * self.apply_4qpm_pupil(
            e_pup, input_in_pup_box=False, output_in_pup_box=True
        )
        e_dh = (self.dx_pup ** 2 / 2.0) * (
            (op["mx"][:, sl] @ e_lyot_sub) @ op["my"][:, sl].T
        )
        return e_dh, e1_post, e2_post

    def _backprop_dh_grad(
        self,
        adj_dh: np.ndarray,
        e1_post: np.ndarray,
        e2_post: np.ndarray,
        ph2: np.ndarray,
        op: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact reverse-mode adjoint (2D or batched 3D) to DM surfaces (s1, s2)."""
        k_dm = op["k_dm"]
        sl = self._pup_sl
        adj_lyot_sub = (self.dx_pup ** 2 / 2.0) * (
            (op["mx"][:, sl].conj().T @ adj_dh) @ op["my"][:, sl].conj()
        )
        adj_pre_sub = self.l_stop[sl, sl] * adj_lyot_sub
        adj_pup = self.apply_4qpm_pupil(
            adj_pre_sub, input_in_pup_box=True, output_in_pup_box=False
        )
        adj_e2_post = scipy.fft.ifft2(
            scipy.fft.fft2(adj_pup, axes=(-2, -1)) * np.conj(op["h2b"]),
            axes=(-2, -1),
        )
        gs2 = np.real(np.conj(adj_e2_post) * (1j * k_dm * e2_post))
        adj_e2_pre = adj_e2_post * np.conj(ph2)
        adj_e1_post = scipy.fft.ifft2(
            scipy.fft.fft2(adj_e2_pre, axes=(-2, -1)) * np.conj(op["h12"]),
            axes=(-2, -1),
        )
        gs1 = np.real(np.conj(adj_e1_post) * (1j * k_dm * e1_post))
        if gs1.ndim == 3:
            return np.sum(gs1, axis=0), np.sum(gs2, axis=0)
        return gs1, gs2

    def make_dm_bandavg_loss_fn(
        self,
        lams_um: np.ndarray,
        rho_ref: float,
        r_star_ref: float,
        z1_m: float,
        z2_m: float,
        c_bg_ref: float = 2.0e-6,
        gamma_star: float = 1.0,
        w_core: float = 0.5,
        r_core: float = CORE_STREHL_RADIUS_LD,
        reg_stroke: float = 1.0,
        n_dh: int = 44,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        planet_pa_deg: float = PLANET_PA_4QPM_DEG,
    ):
        """Build band-avg exposure-time DM loss+grad with finite-star 4QPM leakage."""
        ops, rr2, dA_dh, e_pup_tot = self._build_dh_ops(
            lams_um, rho_ref, r_star_ref, z1_m, z2_m, n_dh, ap_radius, planet_pa_deg
        )
        dh_mask = rr2 <= (ap_radius ** 2)
        core_mask = rr2 <= (r_core ** 2)
        n_dh_pts = int(np.sum(dh_mask))
        n2 = self.n_act * self.n_act

        w_core_f = float(w_core)
        core_scale = w_core_f / 0.65
        ap_scale = 1.0 - w_core_f
        p_weight = np.where(dh_mask, ap_scale, 0.0) + np.where(core_mask, core_scale, 0.0)
        bg_per_lam = np.array(
            [c_bg_ref * ((op["lam"] / LAM_REF_UM) ** 2) for op in ops], dtype=np.float64
        )
        dh_mask_f = dh_mask.astype(np.float64)

        def loss_and_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray]:
            a1 = x_vec[:n2].reshape(self.n_act, self.n_act)
            a2 = x_vec[n2:].reshape(self.n_act, self.n_act)
            s1 = self.dm_surface_um(a1)
            s2 = self.dm_surface_um(a2)

            m_lams = len(ops)
            t_tildes = np.empty(m_lams, dtype=np.float64)
            eta_effs = np.empty(m_lams, dtype=np.float64)
            eta_safes = np.empty(m_lams, dtype=np.float64)
            gs1_c_l: list[np.ndarray] = []
            gs2_c_l: list[np.ndarray] = []
            gs1_p_l: list[np.ndarray] = []
            gs2_p_l: list[np.ndarray] = []

            for il, op in enumerate(ops):
                k_dm = op["k_dm"]
                ph1 = np.exp(1j * k_dm * s1)
                ph2 = np.exp(1j * k_dm * s2)

                # Batched finite-star disk dark-hole contrast + exact adjoint
                e_dh_s, e1_s, e2_s = self._fwd_adj_field(op["e_star_b"], ph1, ph2, op)
                ws = op["w_star_b"]
                i_dh_s = np.sum(ws[:, None, None] * (np.abs(e_dh_s) ** 2), axis=0)
                c_b = float(np.mean(i_dh_s[dh_mask])) / self.i_peak_lyot
                adj_s = (
                    (2.0 / (self.i_peak_lyot * n_dh_pts))
                    * ws[:, None, None]
                    * dh_mask_f[None, :, :]
                    * e_dh_s
                )
                gs1_c, gs2_c = self._backprop_dh_grad(adj_s, e1_s, e2_s, ph2, op)

                # Planet forward (single pass for ap & core) + weighted adjoint
                e_dh_p, e1_p, e2_p = self._fwd_adj_field(op["e_pl0"], ph1, ph2, op)
                vals_p = np.abs(e_dh_p) ** 2
                eta_ap = float(np.sum(vals_p[dh_mask])) * dA_dh / e_pup_tot
                eta_core = float(np.sum(vals_p[core_mask])) * dA_dh / e_pup_tot
                eta_eff = ap_scale * eta_ap + core_scale * eta_core
                eta_safe = math.sqrt(eta_eff * eta_eff + 1.0e-8)

                adj_p = (2.0 * dA_dh / e_pup_tot) * p_weight * e_dh_p
                gs1_p, gs2_p = self._backprop_dh_grad(adj_p, e1_p, e2_p, ph2, op)

                t_tildes[il] = (bg_per_lam[il] + gamma_star * c_b) / (eta_safe ** 2)
                eta_effs[il] = eta_eff
                eta_safes[il] = eta_safe
                gs1_c_l.append(gs1_c)
                gs2_c_l.append(gs2_c)
                gs1_p_l.append(gs1_p)
                gs2_p_l.append(gs2_p)

            mean_t = max(float(np.mean(t_tildes)), 1.0e-300)
            wt_t = 1.0 / (m_lams * mean_t)
            g_s1 = np.zeros_like(s1)
            g_s2 = np.zeros_like(s2)
            for il in range(m_lams):
                es = eta_safes[il]
                w_star = wt_t * gamma_star / (es * es)
                w_eta = -2.0 * wt_t * t_tildes[il] * eta_effs[il] / (es * es)
                g_s1 += w_star * gs1_c_l[il] + w_eta * gs1_p_l[il]
                g_s2 += w_star * gs2_c_l[il] + w_eta * gs2_p_l[il]

            reg_val = reg_stroke * float(np.mean(a1 ** 2) + np.mean(a2 ** 2))
            loss = math.log(mean_t) + reg_val
            g_a1 = self.g_dm.T @ g_s1 @ self.g_dm + (2.0 * reg_stroke / n2) * a1
            g_a2 = self.g_dm.T @ g_s2 @ self.g_dm + (2.0 * reg_stroke / n2) * a2
            return float(loss), np.concatenate([g_a1.ravel(), g_a2.ravel()])

        return loss_and_grad

    def evaluate_dh_and_planet(
        self,
        lams_um: np.ndarray,
        rho_ref: float,
        r_star_ref: float,
        a1_um: np.ndarray,
        a2_um: np.ndarray,
        z1_m: float,
        z2_m: float,
        n_dh: int = 44,
        ap_radius: float = MEFS_APERTURE_RADIUS_LD,
        r_core: float = CORE_STREHL_RADIUS_LD,
        planet_pa_deg: float = PLANET_PA_4QPM_DEG,
    ) -> dict[str, Any]:
        """Evaluate finite-star dark-hole contrast, aperture/core thru, and wrap."""
        lams = np.asarray(lams_um, dtype=np.float64)
        dh_r = ap_radius + 0.05
        dx_dh = 2.0 * dh_r / n_dh
        xdh0 = (np.arange(n_dh, dtype=np.float64) - 0.5 * (n_dh - 1)) * dx_dh
        xxd, yyd = np.meshgrid(xdh0, xdh0, indexing="ij")
        rr2 = xxd ** 2 + yyd ** 2
        dh_mask = rr2 <= (ap_radius ** 2)
        core_mask = rr2 <= (r_core ** 2)
        e_pup_tot = float(np.sum(self.p_ent ** 2)) * (self.dx_pup ** 2)
        dA_dh = dx_dh ** 2
        cos_pa = math.cos(math.radians(planet_pa_deg))
        sin_pa = math.sin(math.radians(planet_pa_deg))

        mean_c = np.empty(len(lams), dtype=np.float64)
        peak_c = np.empty(len(lams), dtype=np.float64)
        eta_p_ap = np.empty(len(lams), dtype=np.float64)
        eta_p_core = np.empty(len(lams), dtype=np.float64)
        eta_p_tot = np.empty(len(lams), dtype=np.float64)
        max_wrap = 0.0

        for il, lam_i in enumerate(lams):
            sc = LAM_REF_UM / float(lam_i)
            xp_c = rho_ref * cos_pa * sc
            yp_c = rho_ref * sin_pa * sc
            xs_s, ys_s, ws_s = five_point_disk_quadrature(r_star_ref * sc)
            ph_s = 1j * math.pi * (
                xs_s[:, None, None] * self.uu[None, :, :]
                + ys_s[:, None, None] * self.vv[None, :, :]
            )
            e_s_b = self.p_ent[None, :, :] * np.exp(ph_s)
            e_ls, w1 = self.propagate_to_lyot_batch(
                e_s_b, float(lam_i), a1_um, a2_um, z1_m, z2_m
            )
            e_dh_s = self.propagate_to_focal_grid(e_ls, xp_c + xdh0, yp_c + xdh0)
            i_dh_s = np.sum(ws_s[:, None, None] * (np.abs(e_dh_s) ** 2), axis=0)
            c_dh = i_dh_s[dh_mask] / self.i_peak_lyot
            mean_c[il] = float(np.mean(c_dh))
            peak_c[il] = float(np.max(c_dh))

            e_pl0 = self.p_ent * np.exp(1j * math.pi * (xp_c * self.uu + yp_c * self.vv))
            e_lp, w2 = self.propagate_to_lyot(
                e_pl0, float(lam_i), a1_um, a2_um, z1_m, z2_m
            )
            e_dh_p = self.propagate_to_focal_grid(e_lp, xp_c + xdh0, yp_c + xdh0)
            vals_p = np.abs(e_dh_p) ** 2
            eta_p_ap[il] = float(np.sum(vals_p[dh_mask])) * dA_dh / e_pup_tot
            eta_p_core[il] = float(np.sum(vals_p[core_mask])) * dA_dh / e_pup_tot
            eta_p_tot[il] = float(np.sum(np.abs(e_lp) ** 2)) / self.sum_p_ent2
            max_wrap = max(max_wrap, w1, w2)

        return {
            "lams_um": lams,
            "mean_c_per_lam": mean_c,
            "peak_c_per_lam": peak_c,
            "eta_p_ap_per_lam": eta_p_ap,
            "eta_p_core_per_lam": eta_p_core,
            "eta_p_tot_per_lam": eta_p_tot,
            "mean_contrast": float(np.mean(mean_c)),
            "worst_peak_contrast": float(np.max(peak_c)),
            "mean_eta_p_ap": float(np.mean(eta_p_ap)),
            "min_eta_p_ap": float(np.min(eta_p_ap)),
            "mean_eta_p_core": float(np.mean(eta_p_core)),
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
        planet_pa_deg: float = PLANET_PA_4QPM_DEG,
    ) -> np.ndarray:
        """Back-propagate K Slepian aperture modes through DM+Fresnel+4QPM."""
        n_k = q_k.shape[1]
        sc_ref = LAM_REF_UM / float(lam_um)
        sc_sub = float(lam_c_um) / float(lam_um)
        cos_pa = math.cos(math.radians(planet_pa_deg))
        sin_pa = math.sin(math.radians(planet_pa_deg))
        xp_loc = rho_ref * cos_pa * sc_ref
        yp_loc = rho_ref * sin_pa * sc_ref
        x_ap = xp_loc + sc_sub * dx_ap
        y_ap = yp_loc + sc_sub * dy_ap

        wt_q = sc_sub * (math.sqrt(math.pi) / 2.0) * sqrt_dA_ap[:, None] * q_k
        g_lyot_a = np.empty((len(self.u_lyot), n_k), dtype=np.complex128)
        for i0 in range(0, len(self.u_lyot), 1024):
            uc = self.u_lyot[i0 : i0 + 1024]
            vc = self.v_lyot[i0 : i0 + 1024]
            ph = 1j * math.pi * (uc[:, None] * x_ap[None, :] + vc[:, None] * y_ap[None, :])
            g_lyot_a[i0 : i0 + 1024] = np.exp(ph) @ wt_q

        g_grid = np.zeros((n_k, self.n_grid, self.n_grid), dtype=np.complex128)
        g_grid[:, self.lyot_mask] = (
            self.w_pix * self.l_stop_vals[:, None] * g_lyot_a
        ).T

        sl = self._pup_sl
        is_flat = (
            abs(z1_m) < 1.0e-14
            and abs(z2_m) < 1.0e-14
            and not np.any(a1_um)
            and not np.any(a2_um)
        )
        if is_flat:
            adj_sub = self.apply_4qpm_pupil(
                g_grid[:, sl, sl], input_in_pup_box=True, output_in_pup_box=True
            )
            e0_sub_mask = self.ent_mask[sl, sl]
            return (1.0 / self.w_pix) * adj_sub[:, e0_sub_mask].T

        adj_pup = self.apply_4qpm_pupil(
            g_grid[:, sl, sl], input_in_pup_box=True, output_in_pup_box=False
        )

        k_dm = 4.0 * math.pi / float(lam_um)
        ph1_c = np.exp(-1j * k_dm * self.dm_surface_um(a1_um))
        ph2_c = np.exp(-1j * k_dm * self.dm_surface_um(a2_um))
        h1_c = np.conj(self.fresnel_kernel(z1_m, float(lam_um)))
        h12_c = np.conj(self.fresnel_kernel(z2_m - z1_m, float(lam_um)))
        h2b_c = np.conj(self.fresnel_kernel(-z2_m, float(lam_um)))

        if abs(z2_m) >= 1.0e-14:
            e2_post_adj = scipy.fft.ifft2(
                scipy.fft.fft2(adj_pup, axes=(-2, -1)) * h2b_c[None, :, :],
                axes=(-2, -1),
                overwrite_x=True,
            )
        else:
            e2_post_adj = adj_pup
        e2_pre_adj = e2_post_adj * ph2_c[None, :, :]
        if abs(z2_m - z1_m) >= 1.0e-14:
            e1_post_adj = scipy.fft.ifft2(
                scipy.fft.fft2(e2_pre_adj, axes=(-2, -1)) * h12_c[None, :, :],
                axes=(-2, -1),
                overwrite_x=True,
            )
        else:
            e1_post_adj = e2_pre_adj
        e1_pre_adj = e1_post_adj * ph1_c[None, :, :]
        if abs(z1_m) >= 1.0e-14:
            e0_adj = scipy.fft.ifft2(
                scipy.fft.fft2(e1_pre_adj, axes=(-2, -1)) * h1_c[None, :, :],
                axes=(-2, -1),
                overwrite_x=True,
            )
        else:
            e0_adj = e1_pre_adj
        return (1.0 / self.w_pix) * e0_adj[:, self.ent_mask].T


class BroadbandMefs4qpmEngine:
    """20-sub-band polychromatic Slepian lantern + active photonic chip for 4QPM."""

    def __init__(
        self,
        propagator: DualDm4qpmPropagator,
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
        planet_pa_deg: float = PLANET_PA_4QPM_DEG,
        disk_pa_deg: float = EXOZODI_PA_4QPM_DEG,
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
        cos_pa = math.cos(math.radians(planet_pa_deg))
        sin_pa = math.sin(math.radians(planet_pa_deg))

        e_p_list = np.empty((n_gl, self.K), dtype=np.complex128)
        c_star_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)
        c_zodi_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)
        c_ez_list = np.empty((n_gl, self.K, self.K), dtype=np.complex128)

        st_nr, st_na = (8, 24) if r_star_ref > 0.025 else (6, 16)
        xs_s0, ys_s0, w_s0 = disk_quadrature(st_nr, st_na, radius=1.0)
        sqrt_ws = np.sqrt(w_s0)

        for j, lam_j in enumerate(lam_gl):
            lam_f = float(lam_j)
            sc_ref = LAM_REF_UM / lam_f
            rho_loc = rho_ref * sc_ref
            xp_loc = rho_loc * cos_pa
            yp_loc = rho_loc * sin_pa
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
                planet_pa_deg=planet_pa_deg,
            )
            gw = g_pup.conj().T * w_e[None, :]

            e_p_list[j] = gw @ np.exp(1j * math.pi * (xp_loc * u_e + yp_loc * v_e))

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

            cz = (4.0 / math.pi) * (
                g_pup.conj().T @ (self.prop.w_ent_parseval[:, None] * g_pup)
            )
            c_zodi_list[j] = 0.5 * (cz + cz.conj().T)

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
