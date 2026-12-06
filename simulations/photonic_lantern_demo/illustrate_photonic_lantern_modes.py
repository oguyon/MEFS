#!/usr/bin/env python3
"""Illustrate modal decomposition of a complex electric field by a photonic device.

Generates a compact, publication-quality figure showing:
  - Panel A: An example input complex electric field E_in(x, y) over a circular
    input domain (r <= R), paired with enlarged Amplitude |E_in| and Phase
    arg(E_in) maps.
  - Panel B: A generic N-mode photonic device (conceptual black box) mapping
    the input field into N single-mode outputs carrying complex modal
    amplitudes c_k = |c_k| exp(i phi_k), plus uncoupled residual light E_perp.
  - Panel C: Modal power spectrum |c_k|^2, uncoupled power ||E_perp||^2, and
    cumulative coupled power.
  - Panel D: Explicit mode-by-mode complex decomposition across an example
    4-mode orthonormal spatial basis {Psi_k(x, y)}, showing basis modes,
    complex output phasors c_k, common-scale weighted terms c_k Psi_k(x, y),
    reconstructed field E_hat(x, y), and orthogonal residual E_perp(x, y).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jn_zeros, jv

# ---------------------------------------------------------------------------
# Palette & typography (consistent with MEFS / HWO figures)
# ---------------------------------------------------------------------------
HEX_NAVY = "#0F2942"
HEX_BLACKBOX = "#162235"
HEX_BLACKBOX_EDGE = "#334155"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_MUTED = "#64748B"
HEX_BORDER = "#CBD5E1"
HEX_CARD_BG = "#F8FAFC"
HEX_WHITE = "#FFFFFF"
HEX_TEAL = "#0D9488"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": HEX_SLATE_MID,
        "axes.linewidth": 0.85,
        "xtick.color": HEX_SLATE_DARK,
        "ytick.color": HEX_SLATE_DARK,
        "axes.labelcolor": HEX_SLATE_DARK,
        "figure.facecolor": HEX_WHITE,
        "axes.facecolor": HEX_WHITE,
    }
)


# ---------------------------------------------------------------------------
# Perceptually uniform isoluminant OKLCH phase-amplitude color encoding
# ---------------------------------------------------------------------------
def _oklch_to_lin_srgb(
    lightness: np.ndarray | float,
    chroma: np.ndarray | float,
    hue_rad: np.ndarray,
) -> np.ndarray:
    """Convert Oklab cylindrical (L, C, h) coordinates to linear sRGB."""
    a = chroma * np.cos(hue_rad)
    b = chroma * np.sin(hue_rad)
    l_ = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_ = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_ = lightness - 0.0894841775 * a - 1.2914855480 * b
    l3 = l_ * l_ * l_
    m3 = m_ * m_ * m_
    s3 = s_ * s_ * s_
    r = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    b_out = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
    return np.stack([r, g, b_out], axis=-1)


def _lin_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Apply sRGB transfer curve to clamped linear RGB values."""
    lin_c = np.clip(lin, 0.0, 1.0)
    return np.where(
        lin_c <= 0.0031308,
        12.92 * lin_c,
        1.055 * np.power(lin_c, 1.0 / 2.4) - 0.055,
    )


def phase_to_srgb(
    phi: np.ndarray | float,
    lightness: float = 0.72,
    chroma_cap: float = 0.165,
    hue_offset: float = 0.48,
) -> np.ndarray:
    """Map phase angle phi in [-pi, pi] to vivid constant-lightness sRGB."""
    phi_arr = np.asarray(phi, dtype=np.float64)
    h = phi_arr + hue_offset
    lo = np.zeros_like(h)
    hi = np.full_like(h, chroma_cap)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        lin = _oklch_to_lin_srgb(lightness, mid, h)
        in_gamut = np.all((lin >= 0.0) & (lin <= 1.0), axis=-1)
        lo = np.where(in_gamut, mid, lo)
        hi = np.where(in_gamut, hi, mid)
    return _lin_to_srgb(_oklch_to_lin_srgb(lightness, lo, h))


def complex_to_rgba(
    field: np.ndarray,
    mask: np.ndarray,
    amp_max: float,
    gamma: float = 0.70,
) -> np.ndarray:
    """Render a 2D complex field over a circular mask as an RGBA image."""
    amp = np.clip(np.abs(field) / max(amp_max, 1.0e-12), 0.0, 1.0)
    val = np.power(amp, gamma)
    phi = np.angle(field)
    rgb = phase_to_srgb(phi) * val[..., None]
    alpha = np.where(mask, 1.0, 0.0)
    return np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[..., None]], axis=-1)


# ---------------------------------------------------------------------------
# Generic 4-mode orthonormal spatial basis & example focal-plane input field
# ---------------------------------------------------------------------------
# Exact 4x6 orthogonal rotation matrix mapping 6 circular eigenfunctions into
# 4 generic orthonormal spatial basis modes (not tied to fiber LP modes).
GENERIC_ORTHO_MIX = np.array(
    [
        [-0.50339636, 0.16830471, 0.33667603, -0.58435547, 0.10244961, -0.50293901],
        [0.47749949, -0.15834813, -0.41980841, -0.24892368, 0.58859452, -0.40283309],
        [0.28422055, 0.35571540, -0.16703786, -0.69454300, -0.21521218, 0.48587788],
        [0.06540983, 0.90557493, -0.07036646, 0.33789896, 0.16841718, -0.16782168],
    ],
    dtype=np.float64,
)

POOL_SPECS = [
    (0, 1, "cos"),
    (1, 1, "cos"),
    (1, 1, "sin"),
    (2, 1, "cos"),
    (2, 1, "sin"),
    (0, 2, "cos"),
]


def build_generic_orthogonal_modes(
    grid_n: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct 4 generic orthonormal spatial modes strictly over r <= 1.

    Starts from smooth circular-domain Dirichlet eigenfunctions and applies an
    exact orthogonal transformation (re-orthogonalized via QR to machine
    precision) to obtain a general orthonormal spatial basis {Psi_1..Psi_4}.
    """
    coords = np.linspace(-1.0, 1.0, grid_n)
    dx = coords[1] - coords[0]
    da = dx * dx
    x_grid, y_grid = np.meshgrid(coords, coords)
    r_grid = np.hypot(x_grid, y_grid)
    th_grid = np.arctan2(y_grid, x_grid)
    mask = r_grid <= 1.0

    pool = []
    for l_idx, m_idx, trig in POOL_SPECS:
        u_lm = float(jn_zeros(l_idx, m_idx)[-1])
        radial = jv(l_idx, u_lm * r_grid)
        if l_idx == 0:
            angular = np.ones_like(th_grid)
            norm = 1.0 / (math.sqrt(math.pi) * abs(float(jv(1, u_lm))))
        elif trig == "cos":
            angular = np.cos(l_idx * th_grid)
            norm = math.sqrt(2.0) / (math.sqrt(math.pi) * abs(float(jv(l_idx + 1, u_lm))))
        else:
            angular = np.sin(l_idx * th_grid)
            norm = math.sqrt(2.0) / (math.sqrt(math.pi) * abs(float(jv(l_idx + 1, u_lm))))
        pool.append(np.where(mask, norm * radial * angular, 0.0))
    pool_arr = np.asarray(pool, dtype=np.float64)

    # Polar-reorthogonalize GENERIC_ORTHO_MIX to guarantee machine-exact Q Q^T = I
    u_svd, _, vt_svd = np.linalg.svd(GENERIC_ORTHO_MIX, full_matrices=False)
    q_exact = u_svd @ vt_svd
    modes_arr = np.einsum("ab,bjk->ajk", q_exact, pool_arr)

    gram = np.einsum("ijk,ljk->il", modes_arr, modes_arr) * da
    max_err = float(np.max(np.abs(gram - np.eye(modes_arr.shape[0]))))
    if max_err > 1.0e-5:
        raise RuntimeError(f"Basis orthonormality check failed: err={max_err:.2e}")
    return coords, mask, modes_arr, da


def build_example_input_field(
    coords: np.ndarray,
    mask: np.ndarray,
    da: float,
    r_core_ld: float = 1.9,
) -> np.ndarray:
    """Generate an aberrated focal-plane complex field over the circular domain."""
    n_pup = 128
    pu = np.linspace(-1.0, 1.0, n_pup)
    pu_x, pu_y = np.meshgrid(pu, pu)
    pr = np.hypot(pu_x, pu_y)
    pth = np.arctan2(pu_y, pu_x)
    pmask = pr <= 1.0

    zernikes = np.array(
        [
            np.ones_like(pr),
            2.0 * pr * np.cos(pth),
            2.0 * pr * np.sin(pth),
            math.sqrt(3.0) * (2.0 * pr**2 - 1.0),
            math.sqrt(6.0) * (pr**2) * np.cos(2.0 * pth),
            math.sqrt(6.0) * (pr**2) * np.sin(2.0 * pth),
            math.sqrt(8.0) * (3.0 * pr**3 - 2.0 * pr) * np.cos(pth),
            math.sqrt(8.0) * (3.0 * pr**3 - 2.0 * pr) * np.sin(pth),
            math.sqrt(8.0) * (pr**3) * np.cos(3.0 * pth),
            math.sqrt(8.0) * (pr**3) * np.sin(3.0 * pth),
            math.sqrt(5.0) * (6.0 * pr**4 - 6.0 * pr**2 + 1.0),
        ],
        dtype=np.float64,
    )
    coeffs_rad = np.array(
        [1.28, -0.21, -0.49, 0.37, 0.40, 0.33, 0.18, 0.25, 0.04, 0.37, 0.10],
        dtype=np.float64,
    )
    a_pup = np.where(pmask, np.exp(-0.4 * pr**2), 0.0)
    phi_pup = np.tensordot(coeffs_rad, zernikes, axes=1)
    e_pup = a_pup * np.exp(1j * phi_pup)

    fx = coords * r_core_ld
    fy = coords * r_core_ld
    kx = np.exp(-2j * math.pi * np.outer(fx, pu * 0.5))
    ky = np.exp(-2j * math.pi * np.outer(fy, pu * 0.5))
    e_foc = ky @ e_pup @ kx.T

    e_in = np.where(mask, e_foc, 0.0)
    norm = math.sqrt(float(np.sum(np.abs(e_in) ** 2) * da))
    return e_in / norm


# ---------------------------------------------------------------------------
# Reusable visual drawing helpers
# ---------------------------------------------------------------------------
def add_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
) -> None:
    """Draw a rounded light-slate container card with crisp header typography."""
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=HEX_CARD_BG,
        edgecolor=HEX_BORDER,
        linewidth=1.05,
        zorder=0,
    )
    fig.add_artist(patch)
    fig.text(
        x0 + 0.012,
        y0 + h - 0.012,
        title,
        fontsize=10.8,
        fontweight="bold",
        color=HEX_NAVY,
        va="top",
        ha="left",
        zorder=5,
    )
    fig.text(
        x0 + 0.012,
        y0 + h - 0.034,
        subtitle,
        fontsize=8.4,
        color=HEX_SLATE_MID,
        va="top",
        ha="left",
        zorder=5,
    )


def plot_complex_disk(
    ax: plt.Axes,
    field: np.ndarray,
    mask: np.ndarray,
    amp_max: float,
    gamma: float = 0.70,
    border_color: str = HEX_SLATE_DARK,
    border_lw: float = 1.25,
    show_crosshair: bool = True,
) -> None:
    """Plot a complex field over the unit circular domain with crisp circular rim."""
    rgba = complex_to_rgba(field, mask, amp_max=amp_max, gamma=gamma)
    ax.imshow(
        rgba,
        origin="lower",
        extent=[-1.0, 1.0, -1.0, 1.0],
        interpolation="bilinear",
        zorder=2,
    )
    if show_crosshair:
        ax.plot([-1.0, 1.0], [0.0, 0.0], color="white", lw=0.55, alpha=0.22, ls="--", zorder=3)
        ax.plot([0.0, 0.0], [-1.0, 1.0], color="white", lw=0.55, alpha=0.22, ls="--", zorder=3)
    rim = Circle((0.0, 0.0), 1.0, fill=False, ec=border_color, lw=border_lw, zorder=4)
    ax.add_patch(rim)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_phasor_dial(
    ax: plt.Axes,
    coeff: complex,
    r_max: float = 0.72,
    show_scale_label: bool = False,
) -> None:
    """Draw a clean Argand complex-plane phasor diagram for modal coefficient c_k."""
    phi = float(np.angle(coeff))
    col = tuple(float(v) for v in phase_to_srgb(phi))
    col_dark = tuple(0.74 * v for v in col)

    ax.add_patch(Circle((0.0, 0.0), r_max, facecolor=HEX_WHITE, ec=HEX_BORDER, lw=1.05, zorder=1))
    ax.add_patch(
        Circle(
            (0.0, 0.0),
            0.5 * r_max,
            fill=False,
            ec=HEX_BORDER,
            lw=0.75,
            ls="--",
            zorder=1,
        )
    )
    ax.plot([-r_max, r_max], [0.0, 0.0], color="#CBD5E1", lw=0.7, zorder=1)
    ax.plot([0.0, 0.0], [-r_max, r_max], color="#CBD5E1", lw=0.7, zorder=1)

    arc_r = min(0.28 * r_max, 0.55 * abs(coeff))
    thetas = np.linspace(0.0, phi, 40)
    ax.plot(arc_r * np.cos(thetas), arc_r * np.sin(thetas), color=col_dark, lw=1.25, zorder=3)

    arrow = FancyArrowPatch(
        (0.0, 0.0),
        (coeff.real, coeff.imag),
        arrowstyle="-|>,head_length=4.4,head_width=2.8",
        color=col_dark,
        lw=2.1,
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=4,
    )
    ax.add_patch(arrow)
    ax.scatter([0.0], [0.0], s=7, color=HEX_SLATE_MID, zorder=5)

    ax.text(r_max * 1.07, 0.0, "Re", fontsize=7.0, color=HEX_SLATE_MUTED, ha="left", va="center")
    ax.text(0.0, r_max * 1.06, "Im", fontsize=7.0, color=HEX_SLATE_MUTED, ha="center", va="bottom")
    if show_scale_label:
        ax.text(
            -r_max * 0.72,
            -r_max * 0.86,
            f"r={r_max:.2f}",
            fontsize=6.4,
            color=HEX_SLATE_MUTED,
            ha="right",
            va="top",
        )

    lim = r_max * 1.32
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.96, lim * 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_photonic_device_blackbox(
    ax: plt.Axes,
    coeffs: np.ndarray,
    p_res: float,
) -> None:
    """Draw a generic N-mode photonic device schematic as a clean black box."""
    n_modes = len(coeffs)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.2)
    ax.axis("off")

    x_box_l = 1.80
    x_box_r = 5.15
    y_mid = 3.35
    box_h = 3.40
    y_box_b = y_mid - 0.5 * box_h
    x_out_end = 6.45

    # Input beam arrow into left port of the photonic device
    ax.annotate(
        "",
        xy=(x_box_l - 0.06, y_mid),
        xytext=(0.15, y_mid),
        arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.55", color=HEX_NAVY, lw=2.3),
        zorder=4,
    )
    ax.text(
        0.95,
        y_mid + 0.36,
        r"$E_{\mathrm{in}}(x,y)$",
        fontsize=9.2,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
    )
    ax.text(
        0.95,
        y_mid - 0.36,
        "Circular\ninput",
        fontsize=7.6,
        color=HEX_SLATE_MUTED,
        ha="center",
        va="top",
    )

    # Sleek black-box photonic device body with subtle drop shadow
    shadow = FancyBboxPatch(
        (x_box_l + 0.09, y_box_b - 0.10),
        x_box_r - x_box_l,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=0.24",
        facecolor="#94A3B8",
        edgecolor="none",
        alpha=0.28,
        zorder=1,
    )
    ax.add_patch(shadow)

    box = FancyBboxPatch(
        (x_box_l, y_box_b),
        x_box_r - x_box_l,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=0.24",
        facecolor=HEX_BLACKBOX,
        edgecolor=HEX_BLACKBOX_EDGE,
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(box)

    # Subtle inner border highlight inside black box
    inner = FancyBboxPatch(
        (x_box_l + 0.14, y_box_b + 0.14),
        (x_box_r - x_box_l) - 0.28,
        box_h - 0.28,
        boxstyle="round,pad=0.0,rounding_size=0.16",
        facecolor="none",
        edgecolor="#475569",
        linewidth=0.85,
        ls="--",
        alpha=0.65,
        zorder=3,
    )
    ax.add_patch(inner)

    # Small input aperture marker on left edge of black box
    ax.scatter(
        [x_box_l],
        [y_mid],
        s=95,
        facecolor="#38BDF8",
        edgecolor=HEX_WHITE,
        linewidths=1.2,
        zorder=5,
    )

    # Centered black-box labels
    x_box_c = 0.5 * (x_box_l + x_box_r)
    ax.text(
        x_box_c,
        y_mid + 0.36,
        "Photonic\nDevice",
        fontsize=12.0,
        fontweight="bold",
        color=HEX_WHITE,
        ha="center",
        va="center",
        linespacing=1.18,
        zorder=4,
    )
    ax.text(
        x_box_c,
        y_mid - 0.62,
        "Linear modal\ndecomposition",
        fontsize=8.1,
        color="#CBD5E1",
        ha="center",
        va="center",
        linespacing=1.22,
        zorder=4,
    )

    # N clean single-mode outputs exiting the right edge of the black box
    y_ports = np.linspace(y_mid + 1.24, y_mid - 1.24, n_modes)
    ax.text(
        x_out_end + 1.25,
        y_mid + 1.88,
        f"{n_modes} Mode Outputs",
        fontsize=8.6,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
    )

    for k in range(n_modes):
        ck = coeffs[k]
        amp_k = abs(ck)
        phi_k = float(np.angle(ck))
        pwr_k = 100.0 * (amp_k**2)
        col = tuple(float(v) for v in phase_to_srgb(phi_k))
        col_dark = tuple(0.74 * v for v in col)
        yk = float(y_ports[k])

        lw_mode = 1.6 + 2.6 * amp_k
        ax.plot(
            [x_box_r, x_out_end],
            [yk, yk],
            color="#CBD5E1",
            lw=6.0,
            solid_capstyle="butt",
            zorder=3,
        )
        ax.plot(
            [x_box_r, x_out_end],
            [yk, yk],
            color=col_dark,
            lw=lw_mode,
            solid_capstyle="round",
            zorder=4,
        )

        # Output port facet (dark ring + phase-colored core scaled by |c_k|)
        ax.scatter(
            [x_out_end + 0.08],
            [yk],
            s=135,
            facecolor=HEX_SLATE_DARK,
            edgecolor=HEX_SLATE_MID,
            linewidths=0.95,
            zorder=5,
        )
        core_size = 24.0 + 78.0 * (amp_k / 0.65)
        ax.scatter(
            [x_out_end + 0.08],
            [yk],
            s=core_size,
            facecolor=col,
            edgecolor=HEX_WHITE,
            linewidths=0.5,
            zorder=6,
        )

        ax.text(
            x_out_end + 0.36,
            yk,
            rf"Mode {k + 1}   $c_{k+1}$  ({pwr_k:4.1f}%)",
            fontsize=8.4,
            color=HEX_SLATE_DARK,
            va="center",
            ha="left",
            zorder=6,
        )

    # Subtle uncoupled residual loss exit arrow from bottom of black box
    ax.annotate(
        "",
        xy=(x_box_c + 0.55, 0.62),
        xytext=(x_box_c, y_box_b - 0.05),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.28,head_length=0.42",
            color=HEX_SLATE_MUTED,
            lw=1.35,
            ls="--",
            connectionstyle="arc3,rad=0.22",
        ),
        zorder=4,
    )
    ax.text(
        x_box_c + 0.72,
        0.60,
        rf"Uncoupled $E_\perp$ ({100.0 * p_res:.1f}%)" + "\n(orthogonal higher modes)",
        fontsize=7.6,
        color=HEX_SLATE_MUTED,
        ha="left",
        va="center",
    )


def plot_power_budget(
    ax: plt.Axes,
    coeffs: np.ndarray,
    p_res: float,
) -> None:
    """Plot modal power bars |c_k|^2, uncoupled residual, and cumulative coupling."""
    n_modes = len(coeffs)
    powers = 100.0 * (np.abs(coeffs) ** 2)
    res_pct = 100.0 * p_res
    cum_pct = np.cumsum(powers)
    x_modes = np.arange(n_modes, dtype=float)
    x_res = float(n_modes) + 0.30

    for k in range(n_modes):
        col = tuple(float(v) for v in phase_to_srgb(float(np.angle(coeffs[k]))))
        edge = tuple(0.68 * v for v in col)
        ax.bar(
            x_modes[k],
            powers[k],
            width=0.62,
            color=col,
            edgecolor=edge,
            linewidth=1.15,
            zorder=3,
        )
        # Place Mode 2 label slightly right of the rising cumulative line
        x_txt = x_modes[k] + (0.14 if k == 1 else 0.0)
        lbl_txt = ax.text(
            x_txt,
            powers[k] + 1.2,
            f"{powers[k]:.1f}%",
            fontsize=8.0,
            fontweight="bold",
            color=HEX_SLATE_DARK,
            ha="center",
            va="bottom",
            zorder=7,
        )
        lbl_txt.set_path_effects(
            [patheffects.withStroke(linewidth=2.4, foreground=HEX_WHITE)]
        )

    ax.axvline(n_modes - 0.35, color=HEX_BORDER, lw=1.0, ls="--", zorder=2)
    ax.bar(
        x_res,
        res_pct,
        width=0.62,
        color="#CBD5E1",
        edgecolor=HEX_SLATE_MID,
        linewidth=1.0,
        hatch="///",
        zorder=3,
    )
    ax.text(
        x_res,
        res_pct + 1.3,
        f"{res_pct:.1f}%",
        fontsize=8.0,
        fontweight="bold",
        color=HEX_SLATE_MID,
        ha="center",
        va="bottom",
        zorder=5,
    )

    ax.set_xticks(list(x_modes) + [x_res])
    ax.set_xticklabels([f"Mode {k + 1}" for k in range(n_modes)] + [r"$E_\perp$"], fontsize=8.3)
    ax.set_ylabel("Modal Power  $|c_k|^2$  [%]", fontsize=8.6, color=HEX_SLATE_DARK)
    ax.set_ylim(0.0, 62.0)
    ax.set_xlim(-0.58, x_res + 0.62)
    ax.grid(axis="y", color="#E2E8F0", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.1)

    ax2 = ax.twinx()
    ax2.plot(
        x_modes,
        cum_pct,
        color=HEX_NAVY,
        lw=2.0,
        marker="o",
        markersize=5.2,
        markerfacecolor=HEX_WHITE,
        markeredgecolor=HEX_NAVY,
        markeredgewidth=1.6,
        zorder=6,
    )
    ax2.axhline(100.0, color=HEX_TEAL, lw=0.95, ls=":", alpha=0.8, zorder=2)
    ax2.set_ylabel("Cumulative Power  [%]", fontsize=8.6, color=HEX_NAVY)
    ax2.set_ylim(0.0, 110.0)
    ax2.tick_params(axis="y", colors=HEX_NAVY, labelsize=8.1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(HEX_NAVY)

    ax2.annotate(
        f"{n_modes}-mode total: {cum_pct[-1]:.1f}%",
        xy=(x_modes[-1], cum_pct[-1]),
        xytext=(1.35, 102.5),
        fontsize=8.0,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.26",
            facecolor="#EFF6FF",
            edgecolor="#93C5FD",
            lw=0.9,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color=HEX_NAVY,
            lw=1.05,
            shrinkB=5,
            connectionstyle="arc3,rad=-0.10",
        ),
        zorder=7,
    )


# ---------------------------------------------------------------------------
# Main figure assembly
# ---------------------------------------------------------------------------
def render_figure(out_dir: Path) -> None:
    """Compute generic 4-mode decomposition and render publication-quality outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    coords, mask, modes, da = build_generic_orthogonal_modes(grid_n=512)
    n_modes = modes.shape[0]
    e_in = build_example_input_field(coords, mask, da, r_core_ld=1.9)

    coeffs = np.einsum("ijk,jk->i", modes.conj(), e_in) * da
    e_rec = np.einsum("i,ijk->jk", coeffs, modes)
    e_res = e_in - e_rec

    p_coupled = float(np.sum(np.abs(coeffs) ** 2))
    p_res = float(np.sum(np.abs(e_res) ** 2) * da)
    ortho_err = abs(complex(np.sum(e_rec.conj() * e_res) * da))
    assert abs((p_coupled + p_res) - 1.0) < 1.0e-6, "Energy conservation violation"
    assert ortho_err < 1.0e-6, f"Orthogonality violation: {ortho_err}"

    amp_peak = float(np.max(np.abs(e_in)))
    gamma = 0.70

    # Compact, balanced aspect ratio eliminating horizontal/vertical blank space
    fig_w, fig_h = 14.6, 10.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=HEX_WHITE)

    # --- Header Banner (generic, no "Photonic Lantern" or "LP") ---
    fig.text(
        0.5,
        0.976,
        "Modal Decomposition of a Complex Electric Field",
        fontsize=17.5,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="top",
    )
    fig.text(
        0.5,
        0.943,
        r"Projection of an example complex field $E_{\mathrm{in}}(x, y)$ over a "
        r"circular input domain ($r \leq R$) onto 4 orthonormal spatial modes",
        fontsize=10.2,
        color=HEX_SLATE_MID,
        ha="center",
        va="top",
    )

    # --- TOP BAND: Cards A, B, C ---
    top_y0, top_h = 0.552, 0.366
    add_card(
        fig,
        0.014,
        top_y0,
        0.366,
        top_h,
        r"A. Input Complex Field  $E_{\mathrm{in}}(x, y)$",
        r"Circular input domain $r \leq R$,  unit power $\iint |E_{\mathrm{in}}|^2 dA = 1$",
    )
    add_card(
        fig,
        0.391,
        top_y0,
        0.305,
        top_h,
        "B. 4-Mode Photonic Device",
        "Modal decomposition into single-mode outputs",
    )
    add_card(
        fig,
        0.707,
        top_y0,
        0.279,
        top_h,
        "C. Modal Power Spectrum",
        r"Coupled power per mode ($\Sigma_{k=1}^{4}\,|c_k|^2 + \|E_\perp\|^2 = 100\%$)",
    )

    # --- Panel A: Large Input Complex Disk + Enlarged Amplitude & Phase Disks ---
    ein_w = 0.182
    ein_h = ein_w * (fig_w / fig_h)  # ~0.256 -> 2.66 in diameter
    ax_ein = fig.add_axes([0.038, 0.598, ein_w, ein_h])
    plot_complex_disk(ax_ein, e_in, mask, amp_max=amp_peak, gamma=gamma, border_lw=1.5)
    ax_ein.text(0.0, -1.10, r"$x / R$", fontsize=8.5, color=HEX_SLATE_MID, ha="center", va="top")
    ax_ein.text(
        -1.10,
        0.0,
        r"$y / R$",
        fontsize=8.5,
        color=HEX_SLATE_MID,
        ha="right",
        va="center",
        rotation=90,
    )
    ax_ein.text(
        0.0,
        -1.28,
        r"Hue = phase $\phi$,  Brightness $\propto |E|^{0.70}$",
        fontsize=7.6,
        color=HEX_SLATE_MUTED,
        ha="center",
        va="top",
    )

    # Enlarged Amplitude & Phase companion disks (no Complex Legend wheel)
    sub_w = 0.098
    sub_h = sub_w * (fig_w / fig_h)  # ~0.138 -> 1.43 in diameter (~2x area!)
    sub_x = 0.256

    ax_amp = fig.add_axes([sub_x, 0.722, sub_w, sub_h])
    amp_img = np.clip(np.abs(e_in) / amp_peak, 0.0, 1.0) ** gamma
    amp_rgba = np.stack([amp_img, amp_img, amp_img, np.where(mask, 1.0, 0.0)], axis=-1)
    ax_amp.imshow(amp_rgba, origin="lower", extent=[-1, 1, -1, 1], interpolation="bilinear")
    ax_amp.add_patch(Circle((0, 0), 1.0, fill=False, ec=HEX_SLATE_DARK, lw=1.15))
    ax_amp.set_xlim(-1.06, 1.06)
    ax_amp.set_ylim(-1.06, 1.06)
    ax_amp.set_aspect("equal")
    ax_amp.axis("off")
    ax_amp.set_title(r"Amplitude $|E_{\mathrm{in}}|$", fontsize=8.5, color=HEX_SLATE_DARK, pad=4)

    ax_phi = fig.add_axes([sub_x, 0.564, sub_w, sub_h])
    phi_rgb = phase_to_srgb(np.angle(e_in))
    phi_rgba = np.concatenate([phi_rgb, np.where(mask, 1.0, 0.0)[..., None]], axis=-1)
    ax_phi.imshow(phi_rgba, origin="lower", extent=[-1, 1, -1, 1], interpolation="bilinear")
    ax_phi.add_patch(Circle((0, 0), 1.0, fill=False, ec=HEX_SLATE_DARK, lw=1.15))
    ax_phi.set_xlim(-1.06, 1.06)
    ax_phi.set_ylim(-1.06, 1.06)
    ax_phi.set_aspect("equal")
    ax_phi.axis("off")
    ax_phi.set_title(r"Phase $\arg(E_{\mathrm{in}})$", fontsize=8.5, color=HEX_SLATE_DARK, pad=4)

    # --- Panel B: Generic Black-Box Photonic Device (no equation pill) ---
    ax_dev = fig.add_axes([0.398, 0.560, 0.291, 0.310])
    draw_photonic_device_blackbox(ax_dev, coeffs, p_res)

    # --- Panel C: Modal Power Spectrum ---
    ax_bar = fig.add_axes([0.748, 0.592, 0.188, 0.274])
    plot_power_budget(ax_bar, coeffs, p_res)

    # --- BOTTOM BAND: Card D (Tight, High-Density 4-Mode Decomposition) ---
    bot_y0, bot_h = 0.012, 0.526
    add_card(
        fig,
        0.014,
        bot_y0,
        0.972,
        bot_h,
        "D. Explicit Modal Decomposition & Coherent Reconstruction",
        r"$E_{\mathrm{in}}(x, y) = \Sigma_{k=1}^{4}\,c_k\,\Psi_k(x, y) + E_\perp(x, y)$"
        "   —   example orthonormal spatial basis, complex output phasors, "
        "and common-scale weighted terms",
    )

    # Balanced disks and crisp vertical breathing room between every row
    disk_w = 0.097
    disk_h = disk_w * (fig_w / fig_h)  # ~0.136 -> 1.42 in diameter
    dial_w = 0.065
    dial_h = dial_w * (fig_w / fig_h)  # ~0.091 -> 0.95 in diameter

    row1_yc = 0.396
    row2_yc = 0.258
    row3_yc = 0.107
    gutter_x = 0.074

    row_labels = [
        (row1_yc, "Basis Mode", r"$\Psi_k(x, y)$", "(orthonormal)"),
        (row2_yc, "Complex Output", r"$c_k = |c_k|\,e^{i\varphi_k}$", "(phasor)"),
        (row3_yc, "Weighted Term", r"$c_k\,\Psi_k(x, y)$", "(common scale)"),
    ]
    for yc, l1, l2, l3 in row_labels:
        fig.text(
            gutter_x,
            yc + 0.024,
            l1,
            fontsize=9.1,
            fontweight="bold",
            color=HEX_NAVY,
            ha="center",
            va="center",
        )
        fig.text(
            gutter_x,
            yc,
            l2,
            fontsize=9.2,
            color=HEX_SLATE_DARK,
            ha="center",
            va="center",
        )
        fig.text(
            gutter_x,
            yc - 0.023,
            l3,
            fontsize=7.8,
            color=HEX_SLATE_MUTED,
            ha="center",
            va="center",
        )

    # Tight horizontal spacing across the 4 generic mode columns + synthesis column
    col_xs = np.linspace(0.205, 0.700, n_modes)
    col_step = float(col_xs[1] - col_xs[0])  # ~0.165 -> crisp ~0.061 gap for "+"

    for k in range(n_modes):
        xc = float(col_xs[k])
        ck = complex(coeffs[k])
        amp_k = abs(ck)
        phi_deg = math.degrees(float(np.angle(ck)))
        pwr_k = 100.0 * (amp_k**2)

        # Generic column header (no LP labels)
        fig.text(
            xc,
            row1_yc + 0.5 * disk_h + 0.008,
            rf"Mode {k + 1} ($\Psi_{k+1}$)",
            fontsize=9.6,
            fontweight="bold",
            color=HEX_NAVY,
            ha="center",
            va="bottom",
        )

        # Row 1: Generic orthonormal basis mode Psi_k(x, y)
        ax_m = fig.add_axes([xc - 0.5 * disk_w, row1_yc - 0.5 * disk_h, disk_w, disk_h])
        psi_k = modes[k].astype(np.complex128)
        plot_complex_disk(
            ax_m,
            psi_k,
            mask,
            amp_max=float(np.max(np.abs(psi_k))),
            gamma=0.80,
            border_lw=1.2,
        )

        # Multiplication sign cleanly centered between Row 1 and Row 2
        fig.text(
            xc,
            0.317,
            "×",
            fontsize=11.5,
            fontweight="bold",
            color=HEX_SLATE_MUTED,
            ha="center",
            va="center",
        )

        # Row 2: Complex coefficient c_k phasor dial
        ax_d = fig.add_axes([xc - 0.5 * dial_w, row2_yc - 0.48 * dial_h, dial_w, dial_h])
        plot_phasor_dial(ax_d, ck, r_max=0.72, show_scale_label=(k == 0))

        fig.text(
            xc,
            0.212,
            rf"$|c_{k+1}|={amp_k:.2f},\ \varphi={phi_deg:+.0f}^\circ$",
            fontsize=8.0,
            color=HEX_SLATE_DARK,
            ha="center",
            va="top",
        )
        fig.text(
            xc,
            0.194,
            rf"$|c_{k+1}|^2 = {pwr_k:.1f}\%$",
            fontsize=8.3,
            fontweight="bold",
            color=HEX_NAVY,
            ha="center",
            va="top",
        )

        # Row 3: Weighted component c_k * Psi_k(x, y) on common amplitude scale
        ax_w = fig.add_axes([xc - 0.5 * disk_w, row3_yc - 0.5 * disk_h, disk_w, disk_h])
        plot_complex_disk(
            ax_w,
            ck * psi_k,
            mask,
            amp_max=amp_peak,
            gamma=gamma,
            border_lw=1.2,
        )

        if k < n_modes - 1:
            fig.text(
                xc + 0.5 * col_step,
                row3_yc,
                "+",
                fontsize=16.0,
                fontweight="bold",
                color=HEX_SLATE_MID,
                ha="center",
                va="center",
            )

    # Vertical dashed divider + bold "=" leading into Synthesis / Residual column
    div_x = 0.790
    col5_x = 0.892
    fig.add_artist(
        plt.Line2D(
            [div_x, div_x],
            [bot_y0 + 0.018, bot_y0 + bot_h - 0.056],
            transform=fig.transFigure,
            color=HEX_BORDER,
            lw=1.2,
            ls="--",
            zorder=2,
        )
    )
    fig.text(
        div_x,
        row3_yc,
        "=",
        fontsize=17.0,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="circle,pad=0.14", facecolor=HEX_CARD_BG, edgecolor="none"),
        zorder=4,
    )

    # Column 5, Row 1: Uncoupled Residual E_perp(x, y)
    fig.text(
        col5_x,
        row1_yc + 0.5 * disk_h + 0.008,
        r"Uncoupled $E_\perp = E_{\mathrm{in}} - \hat{E}$",
        fontsize=9.0,
        fontweight="bold",
        color=HEX_SLATE_MID,
        ha="center",
        va="bottom",
    )
    ax_res = fig.add_axes([col5_x - 0.5 * disk_w, row1_yc - 0.5 * disk_h, disk_w, disk_h])
    plot_complex_disk(
        ax_res,
        e_res,
        mask,
        amp_max=amp_peak,
        gamma=gamma,
        border_color=HEX_SLATE_MID,
        border_lw=1.2,
    )
    fig.text(
        col5_x,
        row1_yc - 0.5 * disk_h - 0.006,
        rf"$\|E_\perp\|^2 = {100.0 * p_res:.1f}\%$ (orthogonal)",
        fontsize=7.9,
        color=HEX_SLATE_MID,
        ha="center",
        va="top",
    )

    # Column 5, Row 2: Compact Orthogonal Decomposition Summary Box
    sum_yc = 0.256
    sum_box = FancyBboxPatch(
        (col5_x - 0.072, sum_yc - 0.038),
        0.144,
        0.076,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor="#F0FDFA",
        edgecolor="#5EEAD4",
        linewidth=1.05,
        zorder=3,
    )
    fig.add_artist(sum_box)
    fig.text(
        col5_x,
        sum_yc + 0.022,
        r"$E_{\mathrm{in}} = \hat{E} + E_\perp$",
        fontsize=9.0,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="center",
        zorder=4,
    )
    fig.text(
        col5_x,
        sum_yc,
        rf"Coupled $\eta = {100.0 * p_coupled:.1f}\%$",
        fontsize=8.4,
        fontweight="bold",
        color=HEX_TEAL,
        ha="center",
        va="center",
        zorder=4,
    )
    fig.text(
        col5_x,
        sum_yc - 0.022,
        r"$\langle \hat{E} \mid E_\perp \rangle = 0$",
        fontsize=8.1,
        color=HEX_SLATE_MID,
        ha="center",
        va="center",
        zorder=4,
    )

    # Column 5, Row 3: Coherent Sum E_hat(x, y)
    fig.text(
        col5_x,
        row3_yc + 0.5 * disk_h + 0.008,
        r"Modal Sum $\hat{E} = \Sigma_{k=1}^{4}\,c_k\Psi_k$",
        fontsize=9.0,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
    )
    ax_rec = fig.add_axes([col5_x - 0.5 * disk_w, row3_yc - 0.5 * disk_h, disk_w, disk_h])
    plot_complex_disk(
        ax_rec,
        e_rec,
        mask,
        amp_max=amp_peak,
        gamma=gamma,
        border_color=HEX_TEAL,
        border_lw=1.8,
    )
    fig.text(
        col5_x,
        row3_yc - 0.5 * disk_h - 0.006,
        rf"$\|\hat{{E}}\|^2 = {100.0 * p_coupled:.1f}\%$ (common scale)",
        fontsize=7.9,
        fontweight="bold",
        color=HEX_TEAL,
        ha="center",
        va="top",
    )

    png_path = out_dir / "photonic_lantern_modal_decomposition.png"
    pdf_path = out_dir / "photonic_lantern_modal_decomposition.pdf"
    svg_path = out_dir / "photonic_lantern_modal_decomposition.svg"
    fig.savefig(png_path, dpi=300, facecolor=HEX_WHITE)
    fig.savefig(pdf_path, facecolor=HEX_WHITE)
    fig.savefig(svg_path, facecolor=HEX_WHITE)
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")
    print(f"Coupled power: {100.0 * p_coupled:.2f}% | Residual: {100.0 * p_res:.2f}%")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    render_figure(script_dir / "output")
