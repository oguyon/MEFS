#!/usr/bin/env python3
"""Build a 100% editable 16:9 slide (PPTX -> Google Slides) of the 4-mode photonic device.

Every geometric element — cards, black-box photonic device, waveguides, ports,
arrows, histogram axes, gridlines, bars, percentage labels, source badges, and
all titles/captions — is created as a native editable shape/textbox/connector.
Only the continuous 2D Airy complex-amplitude disk is embedded as a transparent
600-DPI PNG asset.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from scipy.special import j1

# ---------------------------------------------------------------------------
# Color palette & slide dimensions (16:9 widescreen matching HWO26 decks)
# ---------------------------------------------------------------------------
SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500
FONT_MAIN = "Arial"

NAVY = RGBColor(0x0F, 0x29, 0x42)
BLACKBOX = RGBColor(0x16, 0x22, 0x35)
BLACKBOX_EDGE = RGBColor(0x33, 0x41, 0x55)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MID = RGBColor(0x47, 0x55, 0x69)
SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
GRID_GRAY = RGBColor(0xE2, 0xE8, 0xF0)
SHADOW_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FIBER_CORE = RGBColor(0x02, 0x84, 0xC7)
FIBER_GLOW = RGBColor(0x38, 0xBD, 0xF8)
ACCENT_BLUE = RGBColor(0x25, 0x63, 0xEB)

PLANET_FILL = RGBColor(0x0D, 0x94, 0x88)
PLANET_EDGE = RGBColor(0x0F, 0x76, 0x6E)
PLANET_BG = RGBColor(0xF0, 0xFD, 0xFA)
PLANET_BDR = RGBColor(0x5E, 0xEA, 0xD4)

STAR_FILL = RGBColor(0xD9, 0x77, 0x06)
STAR_EDGE = RGBColor(0xB4, 0x53, 0x09)
STAR_BG = RGBColor(0xFF, 0xFB, 0xEB)
STAR_BDR = RGBColor(0xFC, 0xD3, 0x4D)

BG_FILL = RGBColor(0x7C, 0x3A, 0xED)
BG_EDGE = RGBColor(0x5B, 0x21, 0xB6)
BG_BG = RGBColor(0xF5, 0xF3, 0xFF)
BG_BDR = RGBColor(0xC4, 0xB5, 0xFD)


# ---------------------------------------------------------------------------
# Isoluminant OKLCH complex-amplitude rendering for the Airy disk PNG asset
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


def render_airy_disk_png(
    out_path: Path,
    grid_n: int = 800,
    r_max_ld: float = 3.24,
    gamma: float = 0.42,
) -> tuple[RGBColor, RGBColor]:
    """Render a transparent-background 600-DPI PNG of the Airy complex field."""
    coords = np.linspace(-1.0, 1.0, grid_n)
    x_grid, y_grid = np.meshgrid(coords, coords)
    r_norm = np.hypot(x_grid, y_grid)
    mask = r_norm <= 1.0

    arg = math.pi * r_norm * r_max_ld
    airy_real = np.where(arg < 1.0e-8, 1.0, 2.0 * j1(arg) / np.where(arg < 1.0e-8, 1.0, arg))
    field = np.where(mask, airy_real, 0.0).astype(np.complex128)

    amp = np.clip(np.abs(field), 0.0, 1.0)
    val = np.power(amp, gamma)
    rgb = phase_to_srgb(np.angle(field)) * val[..., None]
    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.where(mask, 1.0, 0.0)[..., None]], axis=-1)

    fig = plt.figure(figsize=(3.2, 3.2), dpi=600)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.patch.set_alpha(0.0)
    ax.imshow(rgba, origin="lower", extent=[-1.0, 1.0, -1.0, 1.0], interpolation="bilinear")
    ax.plot([-1.0, 1.0], [0.0, 0.0], color="white", lw=0.7, alpha=0.22, ls="--")
    ax.plot([0.0, 0.0], [-1.0, 1.0], color="white", lw=0.7, alpha=0.22, ls="--")
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, ec="#1E293B", lw=2.2))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600, transparent=True)
    plt.close(fig)

    c_pos = [int(round(255.0 * float(v))) for v in phase_to_srgb(0.0)]
    c_neg = [int(round(255.0 * float(v))) for v in phase_to_srgb(math.pi)]
    return RGBColor(*c_pos), RGBColor(*c_neg)


# ---------------------------------------------------------------------------
# Native python-pptx shape & typography helpers
# ---------------------------------------------------------------------------
def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor | None,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
    corner_adj: float = 0.05,
    dashed: bool = False,
    no_shadow: bool = True,
):
    """Add a native rectangle or rounded rectangle shape."""
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if no_shadow:
        shp.shadow.inherit = False
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = corner_adj
    if fill_color is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
        if dashed:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return shp


def add_oval(
    slide,
    cx: float,
    cy: float,
    d: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    no_shadow: bool = True,
):
    """Add a centered circular oval shape of diameter d (inches)."""
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(cx - 0.5 * d),
        Inches(cy - 0.5 * d),
        Inches(d),
        Inches(d),
    )
    if no_shadow:
        shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    return shp


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: RGBColor,
    line_pt: float = 1.0,
    dashed: bool = False,
    arrow_end: bool = False,
):
    """Add a native straight connector line with optional dash and arrowhead."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1),
        Inches(y1),
        Inches(x2),
        Inches(y2),
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(line_pt)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow_end:
        ln = conn.line._get_or_add_ln()
        tail = OxmlElement("a:tailEnd")
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
        ln.append(tail)
    return conn


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    rotation: float = 0.0,
):
    """Add a native editable text box with zero excess padding."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if rotation != 0.0:
        tb.rotation = rotation
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    if text:
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color
    return tb


def add_rich_runs(
    textbox,
    runs: list[tuple[str, float, bool, bool, RGBColor, int]],
    align: PP_ALIGN = PP_ALIGN.CENTER,
) -> None:
    """Populate a textbox paragraph with styled runs including sub/superscripts.

    Each tuple is (text, font_size_pt, bold, italic, color, baseline_offset),
    where baseline_offset is 0 for normal, +30000 for superscript, -25000 for sub.
    """
    tf = textbox.text_frame
    p = tf.paragraphs[0]
    p.alignment = align
    for text, fsize, is_bold, is_italic, col, baseline in runs:
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(fsize)
        r.font.bold = is_bold
        r.font.italic = is_italic
        r.font.color.rgb = col
        if baseline != 0:
            rPr = r._r.get_or_add_rPr()
            rPr.set("baseline", str(baseline))


def add_source_histogram(
    slide,
    plot_x: float,
    plot_y_top: float,
    plot_w: float,
    plot_h: float,
    values: list[float],
    source_name: str,
    note_text: str,
    bar_fill: RGBColor,
    bar_edge: RGBColor,
    badge_bg: RGBColor,
    badge_bdr: RGBColor,
    show_xlabels: bool,
    ref_level: float | None = None,
) -> None:
    """Draw one fully native, editable 4-bar histogram inside Card 3."""
    y_max = 114.0
    plot_y_bot = plot_y_top + plot_h

    # Clean white plot background
    add_rect(slide, plot_x, plot_y_top, plot_w, plot_h, WHITE, line_color=None)

    # Horizontal gridlines + Y ticks at 0%, 50%, 100%
    for tick_val in (0, 50, 100):
        ty = plot_y_bot - (tick_val / y_max) * plot_h
        if tick_val > 0:
            add_line(slide, plot_x, ty, plot_x + plot_w, ty, GRID_GRAY, line_pt=0.75)
        add_line(slide, plot_x - 0.04, ty, plot_x, ty, SLATE_MID, line_pt=0.85)
        add_textbox(
            slide,
            plot_x - 0.50,
            ty - 0.11,
            0.44,
            0.22,
            text=f"{tick_val}%",
            font_size=8.5,
            color=SLATE_DARK,
            align=PP_ALIGN.RIGHT,
        )

    # Optional uniform-split dashed reference line
    if ref_level is not None:
        ry = plot_y_bot - (ref_level / y_max) * plot_h
        add_line(
            slide,
            plot_x,
            ry,
            plot_x + plot_w,
            ry,
            bar_edge,
            line_pt=1.05,
            dashed=True,
        )

    # Native editable bars & percentage labels
    n_bars = len(values)
    slot_w = plot_w / n_bars
    bar_w = 0.50
    for idx, val in enumerate(values):
        xc = plot_x + (idx + 0.5) * slot_w
        bh = max((val / y_max) * plot_h, 0.025)
        by = plot_y_bot - bh
        add_rect(
            slide,
            xc - 0.5 * bar_w,
            by,
            bar_w,
            bh,
            bar_fill,
            line_color=bar_edge,
            line_pt=1.15,
        )
        tb_val = add_textbox(
            slide,
            xc - 0.24,
            by - 0.22,
            0.48,
            0.20,
            text=f"{val:.0f}%",
            font_size=9.0,
            bold=True,
            color=SLATE_DARK,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.BOTTOM,
        )
        if val >= 85.0:
            tb_val.fill.solid()
            tb_val.fill.fore_color.rgb = WHITE
        if show_xlabels:
            add_line(slide, xc, plot_y_bot, xc, plot_y_bot + 0.05, SLATE_MID, line_pt=0.85)
            add_textbox(
                slide,
                xc - 0.44,
                plot_y_bot + 0.07,
                0.88,
                0.26,
                text=f"Output {idx + 1}",
                font_size=9.5,
                bold=True,
                color=NAVY,
                align=PP_ALIGN.CENTER,
                valign=MSO_ANCHOR.TOP,
            )

    # L-shaped axes on top of bars
    add_line(slide, plot_x, plot_y_top, plot_x, plot_y_bot, SLATE_MID, line_pt=1.05)
    add_line(slide, plot_x, plot_y_bot, plot_x + plot_w, plot_y_bot, SLATE_MID, line_pt=1.05)

    # Source label pill in upper-right corner (wide enough for crisp single line)
    badge_widths = {"Planet": 2.46, "Star": 2.18, "Background": 2.86}
    badge_w = badge_widths.get(source_name, 2.40)
    badge_h = 0.26
    badge_x = plot_x + plot_w - badge_w - 0.03
    badge_y = plot_y_top + 0.04
    pill = add_rect(
        slide,
        badge_x,
        badge_y,
        badge_w,
        badge_h,
        badge_bg,
        line_color=badge_bdr,
        line_pt=1.0,
        rounded=True,
        corner_adj=0.22,
    )
    tf = pill.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"{source_name} — {note_text}"
    r.font.name = FONT_MAIN
    r.font.size = Pt(8.6)
    r.font.bold = True
    r.font.color.rgb = bar_edge


# ---------------------------------------------------------------------------
# Assemble complete native editable slide
# ---------------------------------------------------------------------------
def build_slide(out_dir: Path) -> Path:
    """Create the editable 16:9 PPTX slide and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    airy_png = out_dir / "airy_complex_disk_600dpi.png"
    col_pos, col_neg = render_airy_disk_png(airy_png, grid_n=800, r_max_ld=3.24, gamma=0.42)

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE

    # --- Top HWO26 Accent Strip & Title Header ---
    add_rect(slide, 0.0, 0.0, SLIDE_W_IN, 0.085, NAVY)
    add_textbox(
        slide,
        0.38,
        0.13,
        12.57,
        0.44,
        text="Photonic Modal Decomposition: Input Field to Output Intensities",
        font_size=22.0,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        0.38,
        0.56,
        12.57,
        0.28,
        text=(
            "Coherent focal-plane field enters a 4-mode photonic device; "
            "planet, starlight, and background distribute distinctly across the 4 outputs"
        ),
        font_size=11.0,
        color=SLATE_MID,
        align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(slide, 0.38, 0.89, 2.20, 0.032, ACCENT_BLUE)
    add_rect(slide, 2.58, 0.90, 10.37, 0.014, BORDER_GRAY)

    # --- Three Rounded Container Cards ---
    card_y = 1.08
    card_h = 6.08
    cards = [
        (0.38, 3.24, "Input Complex Amplitude", "Example Airy pattern (r ≤ 3.24 λ/D)"),
        (3.82, 4.34, "4-Mode Photonic Device", "Linear decomposition into 4 single-mode outputs"),
        (
            8.36,
            4.59,
            "Output Intensities by Source",
            "Normalized intensity fraction across Outputs 1–4",
        ),
    ]
    for cx, cw, ctitle, csub in cards:
        add_rect(
            slide,
            cx,
            card_y,
            cw,
            card_h,
            CARD_BG,
            line_color=BORDER_GRAY,
            line_pt=1.05,
            rounded=True,
            corner_adj=0.03,
        )
        add_textbox(
            slide,
            cx + 0.14,
            card_y + 0.10,
            cw - 0.28,
            0.32,
            text=ctitle,
            font_size=13.5,
            bold=True,
            color=NAVY,
            valign=MSO_ANCHOR.TOP,
        )
        add_textbox(
            slide,
            cx + 0.14,
            card_y + 0.41,
            cw - 0.28,
            0.26,
            text=csub,
            font_size=9.8,
            color=SLATE_MID,
            valign=MSO_ANCHOR.TOP,
        )

    # --- CARD 1: Airy Pattern Complex Amplitude + Editable Phase Legend ---
    airy_d = 2.86
    airy_x = 0.38 + 0.5 * (3.24 - airy_d)
    airy_y = 2.02
    slide.shapes.add_picture(
        str(airy_png), Inches(airy_x), Inches(airy_y), Inches(airy_d), Inches(airy_d)
    )

    # Editable two-swatch phase key
    leg_y = 5.44
    add_oval(slide, 0.94, leg_y, 0.19, col_pos, line_color=SLATE_DARK, line_pt=1.0)
    add_textbox(
        slide,
        1.07,
        leg_y - 0.14,
        0.92,
        0.28,
        text="φ = 0 (+)",
        font_size=10.5,
        color=SLATE_DARK,
    )
    add_oval(slide, 2.18, leg_y, 0.19, col_neg, line_color=SLATE_DARK, line_pt=1.0)
    add_textbox(
        slide,
        2.31,
        leg_y - 0.14,
        0.95,
        0.28,
        text="φ = π (−)",
        font_size=10.5,
        color=SLATE_DARK,
    )

    tb_cap = add_textbox(slide, 0.48, 5.84, 3.04, 0.32, text="")
    add_rich_runs(
        tb_cap,
        [
            ("Hue = phase φ,   Brightness ∝ |E|", 9.6, False, False, SLATE_MUTED, 0),
            ("0.42", 8.0, False, False, SLATE_MUTED, 30000),
        ],
        align=PP_ALIGN.CENTER,
    )

    # --- CARD 2: 4-Mode Black-Box Photonic Device (100% Native Editable) ---
    y_mid = 4.38
    box_x = 4.82
    box_w = 1.66
    box_h = 3.50
    box_y = y_mid - 0.5 * box_h

    # Input arrow into the black box
    add_line(slide, 3.98, y_mid, box_x - 0.08, y_mid, NAVY, line_pt=2.6, arrow_end=True)

    tb_ein = add_textbox(slide, 3.90, y_mid - 0.50, 0.88, 0.32, text="")
    add_rich_runs(
        tb_ein,
        [
            ("E", 11.5, True, True, NAVY, 0),
            ("in", 9.0, True, False, NAVY, -25000),
            ("(x, y)", 11.0, True, False, NAVY, 0),
        ],
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide,
        3.86,
        y_mid + 0.16,
        0.96,
        0.46,
        text="Focal-plane\nfield",
        font_size=9.2,
        color=SLATE_MUTED,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.TOP,
    )

    # Soft shadow + dark-slate rounded black box + dashed inner border
    add_rect(
        slide,
        box_x + 0.06,
        box_y + 0.06,
        box_w,
        box_h,
        SHADOW_GRAY,
        line_color=None,
        rounded=True,
        corner_adj=0.09,
    )
    add_rect(
        slide,
        box_x,
        box_y,
        box_w,
        box_h,
        BLACKBOX,
        line_color=BLACKBOX_EDGE,
        line_pt=1.8,
        rounded=True,
        corner_adj=0.09,
    )
    add_rect(
        slide,
        box_x + 0.10,
        box_y + 0.10,
        box_w - 0.20,
        box_h - 0.20,
        None,
        line_color=SLATE_MID,
        line_pt=1.0,
        rounded=True,
        corner_adj=0.07,
        dashed=True,
    )

    # Glowing input aperture circle on left edge of black box
    add_oval(slide, box_x, y_mid, 0.20, FIBER_GLOW, line_color=WHITE, line_pt=1.5)

    # Centered black-box labels
    add_textbox(
        slide,
        box_x + 0.10,
        y_mid - 0.92,
        box_w - 0.20,
        0.88,
        text="Photonic\nDevice",
        font_size=16.5,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        box_x + 0.10,
        y_mid + 0.14,
        box_w - 0.20,
        0.64,
        text="Modal\ndecomposition",
        font_size=10.5,
        color=BORDER_GRAY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # 4 single-mode outputs exiting right wall of black box
    out_start_x = box_x + box_w
    out_end_x = 7.12
    add_textbox(
        slide,
        6.38,
        2.22,
        1.72,
        0.30,
        text="4 Single-Mode Outputs",
        font_size=10.0,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
    )

    y_ports = [3.12, 3.96, 4.80, 5.64]
    for k, yk in enumerate(y_ports):
        wg_w = out_end_x - out_start_x
        add_rect(slide, out_start_x, yk - 0.055, wg_w, 0.11, BORDER_GRAY, line_color=None)
        add_rect(slide, out_start_x, yk - 0.022, wg_w, 0.044, FIBER_CORE, line_color=None)
        add_oval(slide, out_end_x + 0.02, yk, 0.23, SLATE_DARK, line_color=SLATE_MID, line_pt=1.0)
        add_oval(slide, out_end_x + 0.02, yk, 0.125, FIBER_GLOW, line_color=WHITE, line_pt=0.75)
        add_textbox(
            slide,
            out_end_x + 0.18,
            yk - 0.16,
            0.84,
            0.32,
            text=f"Output {k + 1}",
            font_size=10.5,
            bold=True,
            color=NAVY,
            align=PP_ALIGN.LEFT,
        )

    # --- CARD 3: 3 Stacked Native Editable Output Intensity Histograms ---
    plot_x = 9.26
    plot_w = 3.48
    plot_h = 1.24
    plot_y_tops = [2.04, 3.60, 5.16]

    sources = [
        (
            [93.0, 3.0, 2.0, 2.0],
            "Planet",
            "concentrated on Output 1",
            PLANET_FILL,
            PLANET_EDGE,
            PLANET_BG,
            PLANET_BDR,
            False,
            None,
        ),
        (
            [16.0, 43.0, 14.0, 27.0],
            "Star",
            "arbitrary distribution",
            STAR_FILL,
            STAR_EDGE,
            STAR_BG,
            STAR_BDR,
            False,
            None,
        ),
        (
            [25.0, 25.0, 25.0, 25.0],
            "Background",
            "evenly split across outputs",
            BG_FILL,
            BG_EDGE,
            BG_BG,
            BG_BDR,
            True,
            25.0,
        ),
    ]
    for y_top, spec in zip(plot_y_tops, sources):
        add_source_histogram(slide, plot_x, y_top, plot_w, plot_h, *spec)

    # Rotated vertical shared y-axis title on left side of Card 3
    add_textbox(
        slide,
        7.46,
        4.08,
        2.36,
        0.30,
        text="Relative Output Intensity [%]",
        font_size=10.2,
        bold=True,
        color=SLATE_DARK,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        rotation=-90.0,
    )

    # Speaker notes
    slide.notes_slide.notes_text_frame.text = (
        "Editable diagram of a 4-mode photonic modal decomposition device: "
        "an example Airy complex amplitude field enters the black-box photonic device "
        "and exits through 4 single-mode outputs. Planet light concentrates on Output 1, "
        "starlight distributes arbitrarily across outputs, and background splits evenly."
    )

    pptx_path = out_dir / "Photonic_Device_Modal_Outputs_Editable.pptx"
    prs.save(str(pptx_path))
    print(f"Saved editable PPTX: {pptx_path}")
    return pptx_path


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    build_slide(script_dir / "output")
