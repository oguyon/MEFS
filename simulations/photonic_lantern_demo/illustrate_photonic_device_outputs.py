#!/usr/bin/env python3
"""Illustrate a 4-mode photonic device with Airy input and source histograms.

Generates a focused, presentation-grade figure showing:
  - Left: Example Airy-pattern complex amplitude field over a circular input
    domain (bright positive central core and pi-phase-shifted diffraction rings).
  - Center: A generic 4-mode "black box" photonic device receiving the input
    field and routing light into 4 single-mode outputs.
  - Right: Three stacked bar histograms showing output intensity distributions
    separately for Planet (concentrated on Output 1), Star (arbitrary
    distribution across outputs), and Background (evenly split across outputs).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1

# ---------------------------------------------------------------------------
# Palette & typography (consistent with MEFS figures)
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
HEX_FIBER_CORE = "#0284C7"
HEX_FIBER_GLOW = "#38BDF8"

# Separate, high-contrast, colorblind-friendly colors for the 3 sources
HEX_PLANET = "#0D9488"
HEX_PLANET_EDGE = "#0F766E"
HEX_PLANET_BG = "#F0FDFA"
HEX_PLANET_BDR = "#5EEAD4"

HEX_STAR = "#D97706"
HEX_STAR_EDGE = "#B45309"
HEX_STAR_BG = "#FFFBEB"
HEX_STAR_BDR = "#FCD34D"

HEX_BG_SRC = "#7C3AED"
HEX_BG_EDGE = "#5B21B6"
HEX_BG_BG = "#F5F3FF"
HEX_BG_BDR = "#C4B5FD"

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
# Perceptually uniform isoluminant OKLCH complex-amplitude rendering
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
    gamma: float = 0.44,
) -> np.ndarray:
    """Render a 2D complex amplitude field over a circular mask as RGBA."""
    amp = np.clip(np.abs(field) / max(amp_max, 1.0e-12), 0.0, 1.0)
    val = np.power(amp, gamma)
    phi = np.angle(field)
    rgb = phase_to_srgb(phi) * val[..., None]
    alpha = np.where(mask, 1.0, 0.0)
    return np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[..., None]], axis=-1)


def build_airy_complex_field(
    grid_n: int = 640,
    r_max_ld: float = 3.24,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D circular-aperture Airy complex amplitude field.

    Returns E(r) = 2 J_1(pi r) / (pi r) over r <= r_max_ld (in lambda/D,
    ending cleanly at the 3rd Airy null at 3.24 l/D), showing the positive
    central core (phi = 0), opposite-phase 1st Airy ring (phi = pi), and
    positive 2nd Airy ring (phi = 0).
    """
    coords = np.linspace(-1.0, 1.0, grid_n)
    x_grid, y_grid = np.meshgrid(coords, coords)
    r_norm = np.hypot(x_grid, y_grid)
    mask = r_norm <= 1.0

    r_ld = r_norm * r_max_ld
    arg = math.pi * r_ld
    airy_real = np.where(arg < 1.0e-8, 1.0, 2.0 * j1(arg) / np.where(arg < 1.0e-8, 1.0, arg))
    field = np.where(mask, airy_real, 0.0).astype(np.complex128)
    return field, mask


# ---------------------------------------------------------------------------
# Drawing helpers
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
    """Draw a rounded light-slate container card with clean header typography."""
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=HEX_CARD_BG,
        edgecolor=HEX_BORDER,
        linewidth=1.05,
        zorder=0,
    )
    fig.add_artist(patch)
    fig.text(
        x0 + 0.012,
        y0 + h - 0.018,
        title,
        fontsize=11.0,
        fontweight="bold",
        color=HEX_NAVY,
        va="top",
        ha="left",
        zorder=5,
    )
    fig.text(
        x0 + 0.012,
        y0 + h - 0.052,
        subtitle,
        fontsize=8.5,
        color=HEX_SLATE_MID,
        va="top",
        ha="left",
        zorder=5,
    )


def draw_photonic_device_panel(ax: plt.Axes, n_outputs: int = 4) -> None:
    """Draw the generic 4-mode black-box photonic device and its 4 outputs."""
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.2)
    ax.axis("off")

    x_box_l = 1.85
    x_box_r = 5.40
    y_mid = 3.10
    box_h = 3.90
    y_box_b = y_mid - 0.5 * box_h
    x_out_end = 7.15

    # Input arrow into the circular entrance port of the photonic device
    ax.annotate(
        "",
        xy=(x_box_l - 0.08, y_mid),
        xytext=(0.10, y_mid),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.40,head_length=0.58",
            color=HEX_NAVY,
            lw=2.5,
        ),
        zorder=4,
    )
    ax.text(
        0.98,
        y_mid + 0.36,
        r"$E_{\mathrm{in}}(x, y)$",
        fontsize=9.6,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
    )
    ax.text(
        0.98,
        y_mid - 0.36,
        "Focal-plane\nfield",
        fontsize=7.9,
        color=HEX_SLATE_MUTED,
        ha="center",
        va="top",
    )

    # Drop shadow + sleek dark-slate black box
    shadow = FancyBboxPatch(
        (x_box_l + 0.11, y_box_b - 0.12),
        x_box_r - x_box_l,
        box_h,
        boxstyle="round,pad=0.0,rounding_size=0.28",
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
        boxstyle="round,pad=0.0,rounding_size=0.28",
        facecolor=HEX_BLACKBOX,
        edgecolor=HEX_BLACKBOX_EDGE,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(box)

    inner = FancyBboxPatch(
        (x_box_l + 0.16, y_box_b + 0.16),
        (x_box_r - x_box_l) - 0.32,
        box_h - 0.32,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="none",
        edgecolor="#475569",
        linewidth=0.95,
        ls="--",
        alpha=0.70,
        zorder=3,
    )
    ax.add_patch(inner)

    # Glowing input aperture on left face of black box
    ax.scatter(
        [x_box_l],
        [y_mid],
        s=125,
        facecolor=HEX_FIBER_GLOW,
        edgecolor=HEX_WHITE,
        linewidths=1.3,
        zorder=5,
    )

    # Centered black-box typography
    x_box_c = 0.5 * (x_box_l + x_box_r)
    ax.text(
        x_box_c,
        y_mid + 0.42,
        "Photonic\nDevice",
        fontsize=13.5,
        fontweight="bold",
        color=HEX_WHITE,
        ha="center",
        va="center",
        linespacing=1.18,
        zorder=4,
    )
    ax.text(
        x_box_c,
        y_mid - 0.72,
        "Modal\ndecomposition",
        fontsize=8.8,
        color="#CBD5E1",
        ha="center",
        va="center",
        linespacing=1.24,
        zorder=4,
    )

    # 4 clean single-mode outputs exiting the right edge of the black box
    y_ports = np.linspace(y_mid + 1.38, y_mid - 1.38, n_outputs)
    ax.text(
        x_out_end + 0.85,
        y_mid + 2.08,
        "4 Single-Mode Outputs",
        fontsize=8.9,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
    )

    for k in range(n_outputs):
        yk = float(y_ports[k])

        # Neutral optical waveguide cladding + core (carries all 3 sources)
        ax.plot(
            [x_box_r, x_out_end],
            [yk, yk],
            color="#CBD5E1",
            lw=6.6,
            solid_capstyle="butt",
            zorder=3,
        )
        ax.plot(
            [x_box_r, x_out_end],
            [yk, yk],
            color=HEX_FIBER_CORE,
            lw=2.6,
            solid_capstyle="round",
            zorder=4,
        )

        # Output port circular facet
        ax.scatter(
            [x_out_end + 0.08],
            [yk],
            s=155,
            facecolor=HEX_SLATE_DARK,
            edgecolor=HEX_SLATE_MID,
            linewidths=1.0,
            zorder=5,
        )
        ax.scatter(
            [x_out_end + 0.08],
            [yk],
            s=56,
            facecolor=HEX_FIBER_GLOW,
            edgecolor=HEX_WHITE,
            linewidths=0.6,
            zorder=6,
        )

        ax.text(
            x_out_end + 0.42,
            yk,
            f"Output {k + 1}",
            fontsize=9.2,
            fontweight="bold",
            color=HEX_NAVY,
            va="center",
            ha="left",
            zorder=6,
        )


def draw_source_histogram(
    ax: plt.Axes,
    values: list[float],
    source_name: str,
    note_text: str,
    bar_color: str,
    edge_color: str,
    badge_bg: str,
    badge_border: str,
    show_xticks: bool,
    ref_level: float | None = None,
) -> None:
    """Plot one source's normalized output intensity histogram across 4 outputs."""
    xs = np.arange(len(values), dtype=float)
    bars = ax.bar(
        xs,
        values,
        width=0.58,
        color=bar_color,
        edgecolor=edge_color,
        linewidth=1.2,
        zorder=3,
    )

    if ref_level is not None:
        ax.axhline(
            ref_level,
            color=edge_color,
            lw=1.05,
            ls="--",
            alpha=0.65,
            zorder=2,
        )

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + 0.5 * bar.get_width(),
            val + 3.2,
            f"{val:.0f}%",
            fontsize=8.3,
            fontweight="bold",
            color=HEX_SLATE_DARK,
            ha="center",
            va="bottom",
            zorder=5,
        )

    # Colored source badge cleanly positioned in top-right open area
    ax.text(
        0.985,
        0.90,
        f"{source_name} — {note_text}",
        transform=ax.transAxes,
        fontsize=8.2,
        fontweight="bold",
        color=edge_color,
        ha="right",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=badge_bg,
            edgecolor=badge_border,
            lw=0.95,
        ),
        zorder=6,
    )

    ax.set_ylim(0.0, 114.0)
    ax.set_xlim(-0.55, len(values) - 0.45)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=7.8)
    ax.grid(axis="y", color="#E2E8F0", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xticks(xs)
    if show_xticks:
        ax.set_xticklabels(
            [f"Output {i + 1}" for i in range(len(values))],
            fontsize=8.8,
            fontweight="bold",
            color=HEX_NAVY,
        )
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)


# ---------------------------------------------------------------------------
# Main figure assembly
# ---------------------------------------------------------------------------
def render_figure(out_dir: Path) -> None:
    """Build and export the photonic device + output intensity histograms figure."""
    out_dir.mkdir(parents=True, exist_ok=True)

    airy_field, mask = build_airy_complex_field(grid_n=640, r_max_ld=3.24)
    gamma = 0.42

    # Example output intensity distributions (each source normalized to 100%)
    # Planet: concentrated strongly on Output 1 (matched science mode)
    planet_pct = [93.0, 3.0, 2.0, 2.0]
    # Star: arbitrary uneven distribution across the 4 outputs
    star_pct = [16.0, 43.0, 14.0, 27.0]
    # Background: evenly split across all 4 outputs
    bg_pct = [25.0, 25.0, 25.0, 25.0]

    assert abs(sum(planet_pct) - 100.0) < 1.0e-9
    assert abs(sum(star_pct) - 100.0) < 1.0e-9
    assert abs(sum(bg_pct) - 100.0) < 1.0e-9

    fig_w, fig_h = 15.2, 6.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=HEX_WHITE)

    # --- Header Banner ---
    fig.text(
        0.5,
        0.962,
        "Photonic Modal Decomposition: Input Field to Output Intensities",
        fontsize=16.8,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="top",
    )
    fig.text(
        0.5,
        0.910,
        "Coherent focal-plane field enters a 4-mode photonic device; "
        "planet, starlight, and background distribute distinctly across the 4 outputs",
        fontsize=9.9,
        color=HEX_SLATE_MID,
        ha="center",
        va="top",
    )

    # --- Three Clean Side-by-Side Cards ---
    card_y0, card_h = 0.042, 0.822
    add_card(
        fig,
        0.015,
        card_y0,
        0.258,
        card_h,
        "Input Complex Amplitude",
        r"Example Airy pattern ($r \leq 3.24\,\lambda/D$)",
    )
    add_card(
        fig,
        0.286,
        card_y0,
        0.332,
        card_h,
        "4-Mode Photonic Device",
        "Linear decomposition into 4 single-mode outputs",
    )
    add_card(
        fig,
        0.631,
        card_y0,
        0.354,
        card_h,
        "Output Intensities by Source",
        "Normalized intensity fraction across Outputs 1–4",
    )

    # --- Left Card: Airy Pattern Complex Amplitude Disk ---
    disk_w = 0.214
    disk_h = disk_w * (fig_w / fig_h)  # exact square in figure coords (~0.493 -> 3.25 in!)
    disk_xc = 0.144
    disk_yc = 0.468
    ax_airy = fig.add_axes([disk_xc - 0.5 * disk_w, disk_yc - 0.5 * disk_h, disk_w, disk_h])
    rgba = complex_to_rgba(airy_field, mask, amp_max=1.0, gamma=gamma)
    ax_airy.imshow(
        rgba,
        origin="lower",
        extent=[-1.0, 1.0, -1.0, 1.0],
        interpolation="bilinear",
        zorder=2,
    )
    ax_airy.plot([-1.0, 1.0], [0.0, 0.0], color="white", lw=0.55, alpha=0.22, ls="--", zorder=3)
    ax_airy.plot([0.0, 0.0], [-1.0, 1.0], color="white", lw=0.55, alpha=0.22, ls="--", zorder=3)
    ax_airy.add_patch(Circle((0.0, 0.0), 1.0, fill=False, ec=HEX_SLATE_DARK, lw=1.55, zorder=4))
    ax_airy.set_xlim(-1.06, 1.06)
    ax_airy.set_ylim(-1.06, 1.06)
    ax_airy.set_aspect("equal")
    ax_airy.axis("off")

    # Compact two-swatch phase key cleanly below the Airy disk
    col_pos = tuple(float(v) for v in phase_to_srgb(0.0))
    col_neg = tuple(float(v) for v in phase_to_srgb(math.pi))
    ax_leg = fig.add_axes([0.032, 0.068, 0.224, 0.125])
    ax_leg.set_xlim(0.0, 10.0)
    ax_leg.set_ylim(0.0, 2.4)
    ax_leg.axis("off")
    ax_leg.scatter([1.65], [1.62], s=78, facecolor=col_pos, edgecolor=HEX_SLATE_DARK, lw=0.8)
    ax_leg.text(2.15, 1.62, r"$\phi = 0$ ($+$)", fontsize=8.4, color=HEX_SLATE_DARK, va="center")
    ax_leg.scatter([5.75], [1.62], s=78, facecolor=col_neg, edgecolor=HEX_SLATE_DARK, lw=0.8)
    ax_leg.text(6.25, 1.62, r"$\phi = \pi$ ($-$)", fontsize=8.4, color=HEX_SLATE_DARK, va="center")
    ax_leg.text(
        5.0,
        0.58,
        r"Hue = phase $\phi$,   Brightness $\propto |E|^{0.42}$",
        fontsize=8.0,
        color=HEX_SLATE_MUTED,
        ha="center",
        va="center",
    )

    # --- Center Card: 4-Mode Black-Box Photonic Device ---
    ax_dev = fig.add_axes([0.294, 0.088, 0.316, 0.680])
    draw_photonic_device_panel(ax_dev, n_outputs=4)

    # --- Right Card: 3 Stacked Source Intensity Histograms ---
    hist_x = 0.688
    hist_w = 0.278
    hist_h = 0.194
    hist_ys = [0.562, 0.336, 0.110]

    sources = [
        (
            planet_pct,
            "Planet",
            "concentrated on Output 1",
            HEX_PLANET,
            HEX_PLANET_EDGE,
            HEX_PLANET_BG,
            HEX_PLANET_BDR,
            False,
            None,
        ),
        (
            star_pct,
            "Star",
            "arbitrary distribution",
            HEX_STAR,
            HEX_STAR_EDGE,
            HEX_STAR_BG,
            HEX_STAR_BDR,
            False,
            None,
        ),
        (
            bg_pct,
            "Background",
            "evenly split across outputs",
            HEX_BG_SRC,
            HEX_BG_EDGE,
            HEX_BG_BG,
            HEX_BG_BDR,
            True,
            25.0,
        ),
    ]

    for y0, spec in zip(hist_ys, sources):
        ax_h = fig.add_axes([hist_x, y0, hist_w, hist_h])
        draw_source_histogram(ax_h, *spec)

    # Shared vertical y-axis title on left side of the 3 stacked histograms
    fig.text(
        0.648,
        0.432,
        "Relative Output Intensity  [%]",
        fontsize=9.1,
        fontweight="bold",
        color=HEX_SLATE_DARK,
        ha="center",
        va="center",
        rotation=90,
    )

    png_path = out_dir / "photonic_device_modal_outputs.png"
    pdf_path = out_dir / "photonic_device_modal_outputs.pdf"
    svg_path = out_dir / "photonic_device_modal_outputs.svg"
    fig.savefig(png_path, dpi=300, facecolor=HEX_WHITE)
    fig.savefig(pdf_path, facecolor=HEX_WHITE)
    fig.savefig(svg_path, facecolor=HEX_WHITE)
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    render_figure(script_dir / "output")
