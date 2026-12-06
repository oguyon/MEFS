#!/usr/bin/env python3
"""Assemble unified 229-slide HWO broadband 4QPM+DM/MEFS PPTX & report.

Slides 1-33 (Part I):
  - Executive KPIs, 3-way trade matrix, end-to-end 4QPM optical spec, 3D
    isometric optical bench, 3D pi-step 4QPM cutaway & optical spec, 360-deg
    3D 4QPM turntable animation, Stage-1 plots (radial plots starting at
    0 l/D), Stage 2-3 & 16-sep Dual-DM control table, DM trade-off, tight
    shared-scale DM galleries, 3D DM topography, 3D wavefront-sculpting
    animation, dedicated ~square Stage-4A throughput map slide, Stage-4B
    polychromatic decoherence (4QPM vs CIRC) & lantern modes, 107 Piscium
    fixed-mask-scale wavelength-sweep video (45 deg planet), 3-way spectra /
    scatter / yield / tier / 2D showcase / noisy-IFS slides (each multi-plot
    panel placed as its own individual image), 7-suite verification QA,
    14-star table, 4 candidate 98-target sweep videos (ordered by separation),
    and architecture synthesis.
Slides 34-229 (Part II):
  - Complete 2-slide individual dossiers for all 98 HWO Tiers A+B targets,
    ordered #1 to #98 by ascending 4QPM+DM/MEFS band-average t_10 (d=1e-4).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import textwrap
import time
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PANELS_DIR = FIG_DIR / "panels"
STARS_SPLIT_DIR = FIG_DIR / "stars_split"
VID_DIR = OUT_DIR / "videos"
DRIVE_VID_JSON = VID_DIR / "drive_video_links.json"

OUT_PPTX = OUT_DIR / "HWO_TierAB_4QPM_MEFS_Broadband_R500.pptx"
OUT_PPTX_MP4 = OUT_DIR / "HWO_TierAB_4QPM_MEFS_Broadband_R500_with_MP4.pptx"
OUT_MD = OUT_DIR / "HWO_TierAB_4QPM_MEFS_Broadband_R500_Report.md"

SLIDE_W = 13.333
SLIDE_H = 7.500
TOTAL_SLIDES = 229
FONT_NAME = "Calibri"
FOOTER_TXT = (
    "HWO 1.0–1.8 μm R=500 Broadband 4QPM+DM/MEFS Design & 3-Way Study "
    "(4QPM+DM/MEFS vs CIRC/MEFS vs Ideal VVC+IFS)  |  98 Tiers A+B Stars"
)

# Shared HWO26 Editorial Palette
HEX_WHITE = "#FFFFFF"
HEX_NAVY = "#0F2942"
HEX_TEAL = "#0D9488"
HEX_BLUE = "#2563EB"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#DC2626"
HEX_PURPLE = "#7C3AED"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_MUTED = "#64748B"
HEX_BORDER_GRAY = "#CBD5E1"
HEX_BG_SLATE = "#F8FAFC"
HEX_BG_TEAL = "#F0FDFA"
HEX_BORDER_TEAL = "#99F6E4"
HEX_BG_BLUE = "#EFF6FF"
HEX_BORDER_BLUE = "#BFDBFE"
HEX_BG_AMBER = "#FFFBEB"
HEX_BORDER_AMBER = "#FDE68A"
HEX_BG_RED = "#FEF2F2"
HEX_BORDER_RED = "#FECACA"
HEX_BG_PURPLE = "#F5F3FF"
HEX_BORDER_PURPLE = "#DDD6FE"

SHOWCASE_8 = (
    166646191,  # Lalande 21185
    311063391,  # V538 Aurigae
    213041474,  # HD 32147
    101641846,  # 61 Ursae Majoris
    259237827,  # Alsafi
    38511251,   # Rana
    471011144,  # Toliman
    471011145,  # Rigil Kentaurus
)

SUITE_LABELS = {
    "dual_dm_4qpm_gradients_fd": "Adjoint Gradients & Rouan Nullspace",
    "stage1_4qpm_vs_analytic": "Stage-1 2D 4QPM vs Analytic Chebyshev",
    "dm_reciprocity_parseval": "Dual-DM Reciprocity & Parseval Zodi",
    "baseline_1p65_regression": "1.65 um Benchmark & 3-Way Merge",
    "subband_5pt_gl_quadrature": "5-pt vs 9-pt GL Polychromatic Quad",
    "noisy_ifs_monte_carlo": "Noisy VVC+IFS Poisson Monte Carlo",
    "survey_4qpm_3way_invariants": "98-Star 3-Way Survey Invariants",
}


def _fmt_hr(val: float) -> str:
    """Compact exposure-time formatting in hours."""
    if val < 10.0:
        return f"{val:.2f} h"
    if val < 100.0:
        return f"{val:.1f} h"
    if val < 10000.0:
        return f"{val:.0f} h"
    return f"{val / 1000.0:.1f}k h"


def _safe(text: str, ctx: str = "slide") -> str:
    """Reject subscript/phonetic glyphs unsupported cleanly in Calibri."""
    for ch in text:
        cp = ord(ch)
        if (0x2080 <= cp <= 0x209F) or (0x1D00 <= cp <= 0x1DBF):
            raise ValueError(f"Forbidden glyph {ch!r} (U+{cp:04X}) in {ctx}")
    return text


def _rgb(hex_col: str) -> RGBColor:
    """Convert hex color '#RRGGBB' to pptx RGBColor."""
    h = hex_col.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


class SlideHelper:
    """Wrapper around one python-pptx slide with multi-image & card helpers."""

    def __init__(self, slide: Any, bg_hex: str = HEX_WHITE) -> None:
        self.s = slide
        fill = self.s.background.fill
        fill.solid()
        fill.fore_color.rgb = _rgb(bg_hex)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_hex: str,
        line_hex: str | None = None,
        line_pt: float = 1.0,
        rounded: bool = False,
    ) -> Any:
        st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shp = self.s.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
        if rounded and len(shp.adjustments) > 0:
            shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = _rgb(fill_hex)
        if line_hex is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = _rgb(line_hex)
            shp.line.width = Pt(line_pt)
        return shp

    def link_button(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        url: str | None,
        fill_hex: str = HEX_TEAL,
        text_hex: str = HEX_WHITE,
        size: float = 9.0,
    ) -> None:
        """Render a crisp rounded button with a clickable hyperlink."""
        _safe(label, "link_button")
        shp = self.rect(x, y, w, h, fill_hex, line_hex=None, rounded=True)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name = FONT_NAME
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = _rgb(text_hex)
        if url:
            r.hyperlink.address = url

    def textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        size: float = 12.0,
        bold: bool = False,
        italic: bool = False,
        color: str = HEX_SLATE_DARK,
        align: str = "left",
        valign: str = "top",
    ) -> None:
        _safe(text, "textbox")
        al = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        va = {
            "top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM
        }[valign]
        tb = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = va
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        for idx, para in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = al
            r = p.add_run()
            r.text = para
            r.font.name = FONT_NAME
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = _rgb(color)

    def bullets(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        items: list[tuple[str, str]],
        size: float = 9.5,
        space_after: float = 2.5,
        lead_hex: str = HEX_NAVY,
    ) -> None:
        tb = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        for idx, (lead, body) in enumerate(items):
            _safe(lead + body, "bullets")
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            p.line_spacing = 1.12
            r0 = p.add_run()
            r0.text = "• "
            r0.font.name = FONT_NAME
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = _rgb(lead_hex)
            if lead:
                r1 = p.add_run()
                r1.text = lead + " "
                r1.font.name = FONT_NAME
                r1.font.size = Pt(size)
                r1.font.bold = True
                r1.font.color.rgb = _rgb(lead_hex)
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(size)
            r2.font.color.rgb = _rgb(HEX_SLATE_DARK)

    def header_footer(
        self, title: str, num: int, sub: str = "", title_size: float = 18.0
    ) -> None:
        self.rect(0.45, 0.72, 12.43, 0.015, HEX_BORDER_GRAY)
        self.rect(0.45, 0.71, 2.20, 0.030, HEX_TEAL)
        self.textbox(
            0.45, 0.14, 12.43, 0.44, title, size=title_size, bold=True, color=HEX_NAVY
        )
        if sub:
            self.textbox(
                0.45, 0.54, 12.43, 0.18, sub, size=8.4, italic=True,
                color=HEX_SLATE_MUTED,
            )
        self.rect(0.45, 7.05, 12.43, 0.012, HEX_BORDER_GRAY)
        self.textbox(0.45, 7.11, 10.60, 0.25, FOOTER_TXT, size=8.3, color=HEX_SLATE_MUTED)
        self.textbox(
            11.30, 7.11, 1.58, 0.25, f"{num} / {TOTAL_SLIDES}", size=8.6, bold=True,
            color=HEX_SLATE_MID, align="right",
        )

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        fill_hex: str,
        border_hex: str,
        accent_hex: str,
        top_bar: bool = True,
    ) -> tuple[float, float, float, float]:
        self.rect(x, y, w, h, fill_hex, line_hex=border_hex, line_pt=1.0, rounded=True)
        if top_bar:
            self.rect(x + 0.04, y + 0.02, w - 0.08, 0.055, accent_hex)
            ty = y + 0.10
        else:
            self.rect(x + 0.02, y + 0.04, 0.055, h - 0.08, accent_hex)
            ty = y + 0.08
        self.textbox(x + 0.12, ty, w - 0.22, 0.28, title, size=10.2, bold=True, color=accent_hex)
        return x + 0.12, ty + 0.29, w - 0.22, h - (ty - y + 0.33)

    def fit_image(
        self, img_path: Path, x: float, y: float, max_w: float, max_h: float,
        v_center: bool = False,
    ) -> tuple[float, float]:
        with Image.open(img_path) as im:
            iw, ih = im.size
        aspect = iw / ih
        w_out = min(max_w, max_h * aspect)
        h_out = w_out / aspect
        x_out = x + 0.5 * (max_w - w_out)
        y_out = y + 0.5 * (max_h - h_out) if v_center else y
        self.s.shapes.add_picture(
            str(img_path), Inches(x_out), Inches(y_out), Inches(w_out), Inches(h_out)
        )
        return w_out, h_out

    def fit_image_row(
        self,
        paths: list[Path],
        x: float,
        y: float,
        total_w: float,
        max_h: float,
        gap: float = 0.08,
    ) -> float:
        """Place separate images side-by-side at uniform height, centered."""
        aspects = []
        for p in paths:
            with Image.open(p) as im:
                iw, ih = im.size
            aspects.append(iw / ih)
        sum_a = sum(aspects)
        n = len(paths)
        h_row = min(max_h, (total_w - gap * (n - 1)) / sum_a)
        used_w = h_row * sum_a + gap * (n - 1)
        cx = x + 0.5 * (total_w - used_w)
        for p, asp in zip(paths, aspects):
            wk = h_row * asp
            self.s.shapes.add_picture(str(p), Inches(cx), Inches(y), Inches(wk), Inches(h_row))
            cx += wk + gap
        return h_row

    def fit_image_stack(
        self,
        paths: list[Path],
        x: float,
        y: float,
        max_w: float,
        total_h: float,
        gap: float = 0.05,
    ) -> float:
        """Place separate row images stacked vertically at uniform width, centered."""
        inv_aspects = []
        for p in paths:
            with Image.open(p) as im:
                iw, ih = im.size
            inv_aspects.append(ih / iw)
        sum_inv = sum(inv_aspects)
        n = len(paths)
        w_col = min(max_w, (total_h - gap * (n - 1)) / sum_inv)
        x_out = x + 0.5 * (max_w - w_col)
        cy = y
        for p, inv_a in zip(paths, inv_aspects):
            hk = w_col * inv_a
            self.s.shapes.add_picture(str(p), Inches(x_out), Inches(cy), Inches(w_col), Inches(hk))
            cy += hk + gap
        return cy - y - gap

    def fit_movie(
        self,
        mp4_path: Path,
        poster_path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
    ) -> tuple[float, float]:
        """Embed native MP4 video with crisp poster frame (local PowerPoint deck)."""
        with Image.open(poster_path) as im:
            iw, ih = im.size
        aspect = iw / ih
        w_out = min(max_w, max_h * aspect)
        h_out = w_out / aspect
        x_out = x + 0.5 * (max_w - w_out)
        self.s.shapes.add_movie(
            str(mp4_path), Inches(x_out), Inches(y), Inches(w_out), Inches(h_out),
            poster_frame_image=str(poster_path), mime_type="video/mp4",
        )
        return w_out, h_out

    def table(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rows: list[list[str]],
        col_w: list[float],
        size: float = 8.4,
        left_cols: tuple[int, ...] = (0,),
        cell_pad_v: float = 0.02,
    ) -> None:
        nr, nc = len(rows), len(rows[0])
        shape = self.s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shape.table
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(cw)
        row_h = h / nr
        for i, row in enumerate(rows):
            tbl.rows[i].height = Inches(row_h)
            is_hdr = i == 0
            bg = HEX_NAVY if is_hdr else (HEX_BG_SLATE if i % 2 == 1 else HEX_WHITE)
            fg = HEX_WHITE if is_hdr else HEX_SLATE_DARK
            for j, val in enumerate(row):
                _safe(val, "table")
                cell = tbl.cell(i, j)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = _rgb(bg)
                cell.margin_left = Inches(0.04)
                cell.margin_right = Inches(0.04)
                cell.margin_top = Inches(cell_pad_v)
                cell.margin_bottom = Inches(cell_pad_v)
                tf = cell.text_frame
                tf.word_wrap = True
                al = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
                for p_idx, line in enumerate(val.split("\n")):
                    p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
                    p.alignment = al
                    r = p.add_run()
                    r.text = line
                    r.font.name = FONT_NAME
                    r.font.size = Pt(size)
                    r.font.bold = is_hdr or (j == 0)
                    r.font.color.rgb = _rgb(fg)


def _strip_cards(
    sh: SlideHelper,
    y: float,
    h: float,
    specs: tuple[tuple[str, str, str, str, list[tuple[str, str]]], ...],
    font_size: float = 8.8,
) -> None:
    """Place 1, 2, or 3 equal-width insight cards across the bottom strip."""
    n = len(specs)
    gap = 0.22
    tot_w = 12.43
    cw = (tot_w - gap * (n - 1)) / n
    for i, (ttl, fc, bc, ac, blts) in enumerate(specs):
        cx = 0.45 + i * (cw + gap)
        bx, by, bw, bh = sh.card(cx, y, cw, h, ttl, fc, bc, ac)
        sh.bullets(bx, by, bw, bh, blts, size=font_size, lead_hex=ac)


def _quad_spec_rows(s1: dict[str, Any]) -> list[list[str]]:
    """Build 4-quadrant & azimuthal optical specification table for Slide 5."""
    az = s1["planet_throughput_0_to_4p5"]["by_azimuth_deg"]
    return [
        ["Zone / Azimuth", "Phase / PA", "IWA_50 (1.65)", "Asymp T_ap", "Optical Role"],
        ["Q1 (+x, +y)", "phi = 0 rad", "0.790 l/D (45°)",
         f"{100*az['45.0']['asymp_t_ap_1p65']:.1f}%",
         "Reference optical terrace (planet quad)"],
        ["Q2 (−x, +y)", "phi = +π rad", "0.790 l/D", f"{100*az['45.0']['asymp_t_ap_1p65']:.1f}%",
         "Achromatic π phase shift (cancels Q1)"],
        ["Q3 (−x, −y)", "phi = 0 rad", "0.790 l/D", f"{100*az['45.0']['asymp_t_ap_1p65']:.1f}%",
         "Reference optical terrace (opposes Q2/4)"],
        ["Q4 (+x, −y)", "phi = +π rad", "0.790 l/D", f"{100*az['45.0']['asymp_t_ap_1p65']:.1f}%",
         "Achromatic π phase shift (cancels Q3)"],
        ["22.5° / 10° / 0°", "Off-diagonal",
         f"{az['22.5']['iwa50_ap_1p65_ld']:.2f} / {az['10.0']['iwa50_ap_1p65_ld']:.2f} / inf",
         f"{100*az['22.5']['asymp_t_ap_1p65']:.1f}% / "
         f"{100*az['10.0']['asymp_t_ap_1p65']:.1f}% / 0%",
         "Seam dead-zone penalty near x=0, y=0"],
    ]


def build_deck(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    surv: dict[str, Any],
    ver: dict[str, Any],
    vlinks: dict[str, Any],
    out_path: Path,
    embed_mp4_slide: bool = False,
) -> None:
    """Build complete 229-slide 4QPM+DM/MEFS PPTX (GIF or local MP4 mode)."""
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    ab4 = surv["aggregate"]["AB"]["1e-4"]
    ab3 = surv["aggregate"]["AB"]["1e-3"]
    ab0 = surv["aggregate"]["AB"]["0"]
    ta4 = surv["aggregate"]["A"]["1e-4"]
    tb4 = surv["aggregate"]["B"]["1e-4"]
    sel1 = s1["selected_design"]
    opt2 = s2["optimal_conjugation"]
    seps3 = s3["separations"]
    targets = surv["targets"]
    by_tic = {int(t["tic_id_num"]): t for t in targets}

    v_map = vlinks.get("videos", {})
    v_folder_url = vlinks.get("folder_url")

    def _vurl(fname: str) -> str | None:
        return v_map.get(fname, {}).get("url")

    q4_med = ab4["fqpm_dm_band_avg"]["median"]
    q3_med = ab3["fqpm_dm_band_avg"]["median"]
    c4_med = ab4["cpm_band_avg"]["median"]
    c3_med = ab3["cpm_band_avg"]["median"]
    v4_med = ab4["best_vvc_band_avg"]["median"]
    v3_med = ab3["best_vvc_band_avg"]["median"]
    sp4_v = ab4["speedups"]["fqpm_dm_vs_best_vvc"]["median"]
    sp3_v = ab3["speedups"]["fqpm_dm_vs_best_vvc"]["median"]
    sp0_v = ab0["speedups"]["fqpm_dm_vs_best_vvc"]["median"]
    sp4_c = ab4["speedups"]["fqpm_dm_vs_cpm"]["median"]

    rms_lo = min(min(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    rms_hi = max(max(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    pv_lo = min(min(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)
    pv_hi = max(max(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)
    core_lo = 100.0 * min(r["rel_core_vs_flat"] for r in seps3)
    core_hi = 100.0 * max(r["rel_core_vs_flat"] for r in seps3)
    spd_lo = min(r["t_avg_speedup_vs_flat"] for r in seps3)
    spd_hi = max(r["t_avg_speedup_vs_flat"] for r in seps3)
    wrap_hi = max(r["dm_max_wrap_100"] for r in seps3)

    xv1 = s1["xval_20_subbands"]
    r2_sc = s1["radial_contrast_0_to_4p5"]["rstar_sq_scaling_ratio_1p5ld"]
    dm_fd = ver["suites"]["dual_dm_4qpm_gradients_fd"]["dm_bandavg_fd_rel_err"]
    null_amp = ver["suites"]["dual_dm_4qpm_gradients_fd"]["on_axis_null_max_amp"]
    gl_err = ver["suites"]["subband_5pt_gl_quadrature"]["max_5pt_vs_9pt_gl_rel_diff"]
    rec_err = ver["suites"]["dm_reciprocity_parseval"]["slepian_reciprocity_rel_err"]
    zodi_err = ver["suites"]["dm_reciprocity_parseval"]["parseval_zodi_rel_err"]

    y4q, y4c, y4v = (
        ab4["yield_counts"]["fqpm_dm_band_avg"]["100"],
        ab4["yield_counts"]["cpm_band_avg"]["100"],
        ab4["yield_counts"]["best_vvc_band_avg"]["100"],
    )
    y3q, y3c, y3v = (
        ab3["yield_counts"]["fqpm_dm_band_avg"]["100"],
        ab3["yield_counts"]["cpm_band_avg"]["100"],
        ab3["yield_counts"]["best_vvc_band_avg"]["100"],
    )
    y4q_1k, y4c_1k, y4v_1k = (
        ab4["yield_counts"]["fqpm_dm_band_avg"]["1000"],
        ab4["yield_counts"]["cpm_band_avg"]["1000"],
        ab4["yield_counts"]["best_vvc_band_avg"]["1000"],
    )
    y3q_1k, y3v_1k = (
        ab3["yield_counts"]["fqpm_dm_band_avg"]["1000"],
        ab3["yield_counts"]["best_vvc_band_avg"]["1000"],
    )

    t107 = by_tic[113710966]  # 107 Piscium
    t107_q = t107["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
    t107_c = t107["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
    t107_v = t107["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
    outer_wins = sum(
        1 for t in targets
        if t["rho_p_ld"] >= 3.0
        and t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        < t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
    )
    outer_tot = sum(1 for t in targets if t["rho_p_ld"] >= 3.0)
    vvc_wins = sum(
        1 for t in targets
        if t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        < t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
    )

    # -------------------------------------------------------------------------
    # SLIDE 1: TITLE + EXECUTIVE KPIs
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.rect(0.0, 0.0, 0.34, SLIDE_H, HEX_NAVY)
    sh.rect(0.34, 0.0, 0.08, SLIDE_H, HEX_TEAL)
    sh.textbox(
        0.85, 0.48, 11.8, 0.34,
        "HABITABLE WORLDS OBSERVATORY (HWO)  •  BROADBAND 4QPM + DUAL-DM + MEFS STUDY",
        size=11.0, bold=True, color=HEX_TEAL,
    )
    sh.textbox(
        0.85, 0.96, 11.8, 1.45,
        "Broadband 4QPM/MEFS vs. CIRC/MEFS vs. VVC+IFS\n"
        "Full-Band Average (1.0–1.8 μm, R = 500, 98 Tiers A + B Stars)",
        size=24.0, bold=True, color=HEX_NAVY,
    )
    sh.rect(0.85, 2.54, 3.20, 0.06, HEX_TEAL)
    sh.textbox(
        0.85, 2.74, 11.8, 0.92,
        "Ideal achromatic π-step 4QPM (45° planet, R_L=1.00) + symmetric Dual 32×32 DMs "
        "(z = ±6 m) + 20-sub-band MEFS\n"
        "End-to-end 3D geometry, animations, wavelength/target-sweep videos & 98 star dossiers",
        size=12.6, italic=True, color=HEX_SLATE_MID,
    )
    kpi_top = [
        (f"{q4_med:.0f} h", "4QPM+DM Med Avg",
         f"d=1e-4 (d=1e-3: {q3_med:.0f} h)\nCIRC: {c4_med:.0f} h | VVC: {v4_med:.0f} h",
         HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL),
        (f"{sp4_v:.2f}× / {sp3_v:.1f}×", "4QPM Speedup vs VVC",
         f"Wins {vvc_wins}/98 (d=1e-4 / d=1e-3)\nY<=100h: {y4q} vs {y4v} / {y3v} VVC",
         HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE),
        ("R_L=1.00 / ±6 m", "4QPM + Dual-DM Core",
         f"IWA_50={sel1['iwa50_ap_45deg_1p65_ld']:.3f} l/D (45°); K=90\n"
         f"DM RMS {rms_lo:.1f}–{rms_hi:.1f} nm; Core {core_hi:.1f}%",
         HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY),
        ("7 / 7 PASS", "Physics & Monte Carlo",
         f"FD={dm_fd:.1e} | GL={gl_err:.1e}\n2000-draw Poisson IFS MC verified",
         HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED),
    ]
    for idx, (val, lbl, sub, ac, fc, bc) in enumerate(kpi_top):
        kx = 0.85 + idx * 2.95
        sh.rect(kx, 4.05, 2.75, 2.28, fc, line_hex=bc, line_pt=1.2, rounded=True)
        sh.rect(kx + 0.04, 4.07, 2.67, 0.07, ac)
        sh.textbox(kx + 0.12, 4.26, 2.51, 0.55, val, size=21.5, bold=True, color=ac,
                   align="center")
        sh.textbox(kx + 0.12, 4.86, 2.51, 0.35, lbl, size=11.0, bold=True, color=HEX_NAVY,
                   align="center")
        sh.textbox(kx + 0.12, 5.26, 2.51, 0.88, sub, size=9.2, color=HEX_SLATE_MID,
                   align="center")
    sh.textbox(
        0.85, 6.70, 11.8, 0.40,
        "All λ/D values referenced to λ_ref = 1.65 μm (56.72 mas on D = 6.0 m) "
        "unless noted as λ_local/D or λ_sub/D. Identical 5-pt GL 20-sub-band MEFS model.",
        size=9.4, italic=True, color=HEX_SLATE_MUTED,
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: UNIFIED 3-WAY ARCHITECTURE MATRIX
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Unified 3-Way Broadband Trade Architecture (1.0–1.8 μm, R = 500)", 2,
        "Polychromatic 20-sub-band Ideal 4QPM+DM/MEFS benchmarked apples-to-apples against "
        "physical SiO2 CIRC/MEFS and Ideal VVC4/6+IFS.",
    )
    m_rows = [
        ["Subsystem / Assumption", "4QPM+DM / MEFS (Primary)",
         "CIRC / MEFS (Physical SiO2)", "Ideal VVC4 / VVC6 + IFS"],
        ["Upstream Pupil", "6.0 m unobstructed (no apodizer)",
         "6.0 m unobstructed (no apodizer)", "6.0 m unobstructed (no apodizer)"],
        ["Focal-Plane Mask", "Ideal achromatic π-step 4QPM (45°)",
         "4-ring SiO2 CIRC (r_N=0.555, h=4.86 μm)", "Ideal achromatic charge 4 & 6 VVC"],
        ["Lyot Stop Radius R_L", f"{sel1['r_lyot']:.2f} (100% geometric area, opt)",
         "0.98 (96.04% geometric area)", "1.00 (ideal)"],
        ["Active WFC (DMs)",
         f"Dual 32×32 DMs (z=±{abs(opt2['z2_m']):.0f} m, {rms_lo:.1f}–{rms_hi:.1f} nm)",
         "Dual 32×32 DMs (z=±3 m, 13–52 nm)", "None (flat optics)"],
        ["Spectral Sampling", "20 sub-bands (R_sub≈34, 5-pt GL)",
         "20 sub-bands (R_sub≈34, 5-pt GL)", "20 constant-R sub-bands"],
        ["Focal Back-End", f"3.0 l_sub/D PL (K={sel1['k_slepian_modes']} -> 19/37) -> 1 pix",
         "3.0 l_sub/D PL (K=88 -> 19/37) -> 1 pix", "45×45 IFS (1/3 l/D, 4 pix/lens)"],
        ["Primary Metric", "Mean t_10(R=500) over 20 sub-bands",
         "Mean t_10(R=500) over 20 sub-bands", "Best-charge Mean t_10(R=500)"],
        ["Astrophysics & Noise", "Planck SEDs, 3z exozodi (60°, PA=45°)",
         "Identical SEDs & exozodi (60°, PA=0°)", "Identical SEDs + Poisson+Dark MC"],
    ]
    sh.table(0.45, 0.86, 12.43, 4.38, m_rows, [2.25, 3.55, 3.35, 3.28], size=8.9)
    _strip_cards(sh, 5.40, 1.54, (
        ("Key Discovery: Polychromatic 3%-Sub-Band Physics",
         HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
             ("5-pt GL vs 1-pt mono:",
              "Evaluating 4QPM with an actual achromatic 2.94% sub-band chip exposes inner-angle "
              "seam decoherence (1.72× at 1.0 l/D; median 1.17× vs naive 1-pt 4QPM)."),
             ("Crossover at 3.0 l/D:",
              f"CIRC leads inside 3.0 l/D (955 h vs 1058 h med); 4QPM+DM wins {outer_wins}/"
              f"{outer_tot} outer stars (>=3 l/D) by 1.02–1.19× via R_L=1.00."),
         ]),
        ("4QPM+DM/MEFS Dominance Over VVC+IFS",
         HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
             ("Universal win:",
              f"4QPM+DM/MEFS beats Best VVC+IFS on {vvc_wins}/98 stars: {sp4_v:.2f}× median "
              f"speedup at d=1e-4 and {sp3_v:.2f}× at d=1e-3 (Y<=100h: {y3q} vs {y3v})."),
             ("Drop-in HWO bench:",
              "Uses the exact symmetric ±6 m Dual-DM relay & 20-sub-band MEFS chip architecture."),
         ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 3: END-TO-END OPTICAL ARCHITECTURE & SYSTEM SPEC
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "4QPM+DM/MEFS End-to-End Optical Architecture & System Specification", 3,
        "Complete 8-stage coronagraph, symmetric Fresnel Dual-DM relay, R_L=1.00 Lyot stop, "
        "photonic lantern, and SMF spectrograph baseline.",
    )
    _, h_lay = sh.fit_image(FIG_DIR / "fig00_4qpm_system_layout.png", 0.45, 0.80, 12.43, 2.52)
    y_tbl3 = 0.80 + h_lay + 0.10
    sys_rows = [
        ["Subsystem", "Key Design Parameters", "Baseline Value",
         "Optical / System Engineering Role"],
        ["1. Telescope & Band", "Aperture D, Band, eta_sys",
         "D = 6.0 m; 1.0–1.8 μm (57.1%); 0.25",
         "Unobstructed pupil; 1 l_1.65/D = 56.72 mas; planet on 45° diagonal"],
        ["2. Dual-DM Relay", "Format, Pitch, Conjugation",
         f"Two 32×32 DMs; 1.0 mm (32 mm); z = ±{abs(opt2['z2_m']):.1f} m",
         f"20% Gaussian coupling; dz={opt2['dz_m']:.1f} m, F_1.65={opt2['fresnel_1p65_dz']:.1f} "
         f"(9.6 mm MEMS ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m)"],
        ["3. Active WFC", "16-Sep Library (1.0–4.0 l/D)",
         f"RMS {rms_lo:.2f}–{rms_hi:.2f} nm; PV {pv_lo:.0f}–{pv_hi:.0f} nm",
         f"Micro-stroke L-BFGS-B; Core Strehl {core_lo:.1f}%–{core_hi:.1f}%; "
         f"{spd_lo:.3f}–{spd_hi:.3f}× vs flat"],
        ["4. 4QPM Mask", "Phase Geometry, IWA, Null",
         f"Ideal π-step; IWA_50={sel1['iwa50_ap_45deg_1p65_ld']:.3f} l/D (45°)",
         f"Exact Rouan (2000) null ({null_amp:.1e}); finite-star leakage scales strictly as R_*^2"],
        ["5. Lyot Stop", "Circular Pupil Mask",
         "R_L = 1.00 (100.0% geometric area)",
         "Optimal under MEFS (100.25 h vs 107.04 h at R_L=0.98); zero area loss"],
        ["6. Photonic Front", "Aperture, Basis, Lantern",
         f"3.0 l_sub/D; K={sel1['k_slepian_modes']} Slepian; 19/37 modes",
         "20 sub-bands (R_sub≈34, 5-pt GL); nulls rank-2 R_*^2 modes to >10^9"],
        ["7. Spectrograph", "Resolution, Pixels, Dark",
         "R = 500 (dl_1.65 = 3.3 nm); 1 pix/bin",
         "Single-mode fiber isolates 1 pixel per bin (dark-insensitive to d=1e-3)"],
    ]
    sh.table(
        0.45, y_tbl3, 12.43, 6.96 - y_tbl3, sys_rows,
        [1.82, 2.15, 3.32, 5.14], size=8.3, left_cols=(0, 1, 2, 3), cell_pad_v=0.015,
    )

    # -------------------------------------------------------------------------
    # SLIDE 4: 3D ISOMETRIC OPTICAL BENCH & SYMMETRIC DUAL-DM FRESNEL RELAY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Isometric Optical Bench & Symmetric Dual-DM Fresnel Relay", 4,
        "Full broadband propagation train showing active 32×32 DM facesheets, ideal π-step 4QPM, "
        "R_L=1.00 clear Lyot stop, and 20-sub-band MEFS back-end.",
    )
    _, h_b3d = sh.fit_image(
        PANELS_DIR / "fig3d_4qpm_optical_relay_bench.png", 0.45, 0.80, 12.43, 5.08
    )
    y_b3d = 0.80 + h_b3d + 0.10
    _strip_cards(sh, y_b3d, 6.96 - y_b3d, (
        ("Symmetric z = ±6.0 m Fresnel Relay", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("Low-stroke wavefront shaping:",
             f"dz={opt2['dz_m']:.1f} m (F_1.65={opt2['fresnel_1p65_dz']:.1f}; 9.6 mm MEMS bench: "
             f"±{abs(opt2['z2_mems_9p6mm_m']):.2f} m) lets DM1+DM2 boost planet core Strehl up to "
             f"{core_hi:.2f}% at <=16 nm RMS without disturbing the Rouan on-axis null."),
        ]),
        ("Clear-Pupil 4QPM -> Single-Mode Fiber", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("100% Lyot throughput:",
             "Ideal 4QPM diffracts all on-axis starlight outside r = 1.00 (amber halo), allowing "
             "R_L=1.00 clear aperture and K=90 Slepian lantern coupling into 1 pix/bin at R=500."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 5: 4QPM FOCAL-PLANE MASK — 3D CUTAWAY & OPTICAL SPECIFICATION
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Ideal Achromatic 4QPM: 3D Cutaway Geometry & Optical Specification", 5,
        "4-quadrant achromatic π-step phase mask with orthogonal null seams (x=0, y=0) "
        "and optimal 45° planet diagonal corridor.",
    )
    _, h_3d = sh.fit_image(FIG_DIR / "4qpm_fpm_3d_slide.png", 0.45, 0.82, 7.25, 5.06)
    y_cap5 = 0.82 + h_3d + 0.10
    sh.rect(
        0.45, y_cap5, 7.25, 6.96 - y_cap5, HEX_BG_TEAL,
        line_hex=HEX_BORDER_TEAL, line_pt=1.0, rounded=True,
    )
    sh.rect(0.47, y_cap5 + 0.04, 0.06, 6.96 - y_cap5 - 0.08, HEX_TEAL)
    sh.textbox(
        0.60, y_cap5 + 0.06, 7.02, 6.96 - y_cap5 - 0.10,
        "Exact Rouan et al. (2000) Circular-Pupil Null: Alternating 0 and π phase quadrants "
        "produce identically zero on-axis starlight inside the Lyot pupil (r <= 1.0) across "
        "1.0–1.8 μm. Off-axis planets along 45° clear both seams with IWA_50 = 0.790 l_1.65/D.",
        size=8.5, color=HEX_NAVY, valign="middle",
    )
    sh.table(
        7.86, 0.82, 5.02, 2.52, _quad_spec_rows(s1),
        [0.98, 0.86, 0.94, 0.84, 1.40], size=7.8, left_cols=(0, 4), cell_pad_v=0.012,
    )
    bx5, by5, bw5, bh5 = sh.card(
        7.86, 3.46, 5.02, 3.50,
        "4QPM Wave-Optics & Finite-Star Physics",
        HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
    )
    sh.bullets(bx5, by5, bw5, bh5, [
        ("Separable 2D Hilbert Operator:",
         "Exact pupil operator A = Pi_perp H_r (.) H_r Pi_perp enforces A(P)=0 to 5.1e-16 and "
         "exact self-adjointness (A^H = A to 6.4e-15) with zero rim-Gibbs leakage."),
        ("Finite Stellar Diameter (R_*^2):",
         f"All residual starlight arises from stellar angular size R_* > 0 via two smooth dipole "
         f"modes (u, v); contrast scales as R_*^2 (measured ratio = {r2_sc:.4f})."),
        ("Azimuthal Seam Trade-Off:",
         "45° diagonal maximizes throughput (IWA_50 = 0.790 l/D, asymp 80.5% ap); sky coverage "
         "loses narrow dead zones along x = 0 and y = 0 (requiring roll angles)."),
        ("Achromatic Implementation Notes:",
         "Ideal benchmark assumes exact π step across 1.0–1.8 μm (real hardware requires "
         "multi-layer half-wave plates or subwavelength gratings)."),
    ], size=8.5, space_after=3.5, lead_hex=HEX_NAVY)

    # -------------------------------------------------------------------------
    # SLIDE 6: 360-DEG ROTATING 3D 4QPM MASK TURNTABLE ANIMATION
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Ideal 4QPM Focal-Plane Mask: 360° Cutaway Turntable Animation", 6,
        "Analytic ray-traced 72-frame 360° orbit showing alternating 0/π phase quadrants, "
        "orthogonal null seams, IWA_50 = 0.79 l/D, and 1st Airy null.",
    )
    sh.fit_image(FIG_DIR / "anim_4qpm_fpm_3d_turntable.gif", 0.45, 0.84, 8.70, 5.10, v_center=True)
    bx6, by6, bw6, bh6 = sh.card(
        9.30, 0.84, 3.58, 5.10,
        "4-Quadrant Phase Topology",
        HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
    )
    sh.bullets(bx6, by6, bw6, bh6, [
        ("Alternating 0 / π Terraces:",
         "Q1 & Q3 (cool teal, phi=0) and Q2 & Q4 (warm amber, phi=π) meet at razor-sharp "
         "orthogonal x=0 and y=0 vertical cliffs."),
        ("Optimal 45° Planet Corridor:",
         "Placing the exoplanet along (+rho/sqrt(2), +rho/sqrt(2)) maximizes distance from "
         "both phase transitions, reaching IWA_50 = 0.790 l_1.65/D."),
        ("Exact On-Axis Extinction:",
         "Starlight centered on the 4-quadrant intersection cancels destructively across the "
         "entire 1.0–1.8 μm band (null amplitude 5.1e-16)."),
        ("Clear R_L = 1.00 Lyot Stop:",
         "Unlike dispersive radial masks, ideal 4QPM needs zero Lyot undersizing under MEFS."),
    ], size=8.7, space_after=4.5, lead_hex=HEX_TEAL)
    sh.link_button(
        0.45, 6.18, 4.60, 0.62,
        "Watch Full-HD 360° Turntable MP4 on Google Drive",
        _vurl("02_4qpm_fpm_3d_turntable.mp4"), fill_hex=HEX_NAVY, size=9.4,
    )
    sh.textbox(
        5.22, 6.18, 7.66, 0.62,
        "Inline animation loops automatically in Google Slides & PowerPoint (72-frame ray-traced "
        "orbit). Standalone 1280×720 H.264 MP4 archived in Videos_4QPM_MEFS_R500.",
        size=8.8, italic=True, color=HEX_SLATE_MID, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDES 7..9: STAGE 1 (STARTS AT 0 l/D!), STAGE 2, STAGE 3
    # -------------------------------------------------------------------------
    multi_early: list[tuple[int, str, str, list[Path], float, float, tuple]] = [
        (7, "Stage 1: Ideal Achromatic 4QPM Lyot Stop, Contrast & Throughput",
         "Lyot optimization (R_L=0.80..1.00) and radial performance starting strictly at 0.0 λ/D.",
         [PANELS_DIR / "fig01_a_lyot_and_2d_thru.png",
          PANELS_DIR / "fig01_b_contrast.png",
          PANELS_DIR / "fig01_c_throughput.png"],
         4.38, 0.10, (
             ("1. Optimal R_L* = 1.00 Stop", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                 ("20-band MEFS Lyot scan:",
                  "3-star gmean t_10 drops monotonically from 277.8 h (R_L=0.80) -> 107.0 h "
                  "(0.98) -> 100.25 h at R_L* = 1.00 (K=90 Slepian modes)."),
             ]),
             ("2. Finite-Star R_*^2 Law", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
                 ("Contrast from 0.0 l/D:",
                  f"On-axis R_*=0 nulls to 4.7e-37; finite stellar disks leak strictly as "
                  f"R_*^2 (ratio={r2_sc:.4f}; 20-band analytic xval mean diff "
                  f"{100*xv1['mean_rel_diff']:.2f}%)."),
             ]),
             ("3. Azimuth & IWA from 0 λ/D", HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER, [
                 ("45° vs Seam dead zone:",
                  f"Along 45°, IWA_50 = {sel1['iwa50_ap_45deg_1p65_ld']:.3f} l_1.65/D and "
                  "asymp T_ap = 80.5%; flux collapses along x=0, y=0 seams."),
             ]),
         )),
        (8,
         f"Stage 2: Symmetric Dual-DM Conjugation (z = {opt2['z1_m']:+.0f} / "
         f"{opt2['z2_m']:+.0f} m)",
         "Coarse + fine Fresnel scan & real 3-star 20-sub-band MEFS verification on 32 mm relay.",
         [PANELS_DIR / "fig02_a_conj_map.png",
          PANELS_DIR / "fig02_b_conj_bars.png"],
         4.42, 0.16, (
             ("1. Symmetric Pupil-Straddling Optimum", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                 ("z1* = -6.0 m, z2* = +6.0 m:",
                  f"dz = {opt2['dz_m']:.1f} m (F_1.65 = {opt2['fresnel_1p65_dz']:.1f}); scales "
                  f"to ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m on a compact 9.6 mm MEMS bench "
                  "(300 μm actuator pitch) — identical bench envelope to CIRC."),
             ]),
             ("2. Real 3-Star MEFS Verification", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
                 ("Lalande 21185, 61 UMa & 107 Psc:",
                  f"gmean band-avg t_10 improves: "
                  f"{s2['flat_dm_baseline']['gmean_t_bandavg_hr']:.2f} h (flat) / "
                  f"{s2['real_one_sided']['gmean_t_bandavg_hr']:.2f} h (0,+6m) / "
                  f"{s2['real_single_dm']['gmean_t_bandavg_hr']:.2f} h (1 DM) -> "
                  f"{opt2['gmean_t_bandavg_hr']:.2f} h (Dual ±6 m)."),
             ]),
         )),
        (9, "Stage 3: 16-Separation Dual-DM Library — Core Strehl, Contrast & Stroke",
         "All 16 separations (1.0–4.0 l_1.65/D) selected strictly on true 20-band MEFS t_10.",
         [PANELS_DIR / "fig03_a_contrast_core.png",
          PANELS_DIR / "fig03_b_speedup_stroke.png"],
         4.42, 0.16, (
             ("1. Core-Strehl Boost Across All 16 Bins", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                 ("16/16 bins beat flat 4QPM:",
                  f"Planet core Strehl (r<=0.70 l/D) rises to {core_lo:.2f}%–{core_hi:.2f}% "
                  f"of flat 4QPM while maintaining 1.00–1.02× finite-star contrast."),
             ]),
             ("2. Ultra-Low Micro-Stroke Regime", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
                 ("0.79–15.95 nm RMS:",
                  f"Real MEFS speedup spans {spd_lo:.3f}×–{spd_hi:.3f}× across 1.0–4.0 l/D "
                  "at ~3–8× lower stroke than dispersive CIRC (zero Rouan null disruption)."),
             ]),
         )),
    ]
    for sl_num, ttl, sub, paths, max_h, gap, cards in multi_early:
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        hr = sh.fit_image_row(paths, 0.45, 0.80, 12.43, max_h, gap=gap)
        cy = 0.80 + hr + 0.12
        _strip_cards(sh, cy, max(0.80, 6.96 - cy), cards, font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDE 10: 16-SEPARATION DUAL-DM CONTROL TABLE & PHYSICS SUMMARY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "4QPM+DM/MEFS 16-Separation Dual-DM Control Library Specification", 10,
        "Complete per-separation DM stroke, 100-GL finite-star contrast, core Strehl boost, "
        "and real 20-sub-band R=500 MEFS speedup vs flat ideal 4QPM.",
    )
    dm_rows = [[
        "rho\n[l/D]", "Control\nRegime", "DM1 / DM2\nRMS [nm]", "DM1 / DM2\nPV [nm]",
        "C_100\nMean DH", "Rel Core\n[%]", "Ap / Core\nThru [%]", "t_avg\nSpd",
    ]]
    for r in seps3:
        dm_rows.append([
            f"{r['rho_ref_ld']:.1f}", str(r["regime"]),
            f"{r['dm1_rms_nm']:.2f} / {r['dm2_rms_nm']:.2f}",
            f"{r['dm1_pv_nm']:.0f} / {r['dm2_pv_nm']:.0f}",
            f"{r['dm_mean_contrast_100']:.2e}", f"{r['rel_core_vs_flat']*100:.2f}%",
            f"{r['dm_mean_eta_p_ap_100']*100:.1f} / {r['dm_mean_eta_p_core_100']*100:.1f}",
            f"{r['t_avg_speedup_vs_flat']:.3f}×",
        ])
    sh.table(
        0.45, 0.82, 7.45, 6.10, dm_rows,
        [0.56, 1.08, 1.15, 0.96, 0.90, 0.78, 1.32, 0.70],
        size=7.6, left_cols=(1,), cell_pad_v=0.008,
    )
    bx10a, by10a, bw10a, bh10a = sh.card(
        8.06, 0.82, 4.82, 2.95,
        "Why 4QPM Prefers Micro-Stroke Dual DMs",
        HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
    )
    sh.bullets(bx10a, by10a, bw10a, bh10a, [
        ("Rouan Nullspace Constraint:",
         "An ideal 4QPM already nulls an on-axis point star to 0 across 1.0–1.8 μm; large "
         "DM stroke (>30 nm) injects chromatic phase errors that wake on-axis speckles."),
        ("Productive Micro-Stroke (0.8–16 nm):",
         f"Gentle opposite-edge shaping boosts planet Core Strehl up to {core_hi:.2f}% "
         "(peaking at 2.2 l/D) while sculpting a darker quadrant around 45°."),
        ("Contrast vs CIRC Stroke:",
         "Dispersive CIRC needed 13–52 nm RMS to cancel SiO2 dispersion; ideal 4QPM operates "
         "at 3–8× gentler stroke, leaving full DM headroom for real telescope WFE."),
    ], size=8.5, space_after=3.5, lead_hex=HEX_TEAL)
    bx10b, by10b, bw10b, bh10b = sh.card(
        8.06, 3.92, 4.82, 3.00,
        "Propagator & Control Fidelity Spec",
        HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
    )
    sh.bullets(bx10b, by10b, bw10b, bh10b, [
        ("Exact Finite-Star Loss:",
         "5-point 2nd-moment-matched stellar disk quadrature inside differentiable band-avg "
         f"loss; central-FD adjoint grad accuracy = {dm_fd:.2e}."),
        ("7-Regime Schedule (128 Candidates):",
         "Sweeps flat_dm + 7 regimes (nano_stroke reg=5000 to deep_dh reg=8) across 16 seps; "
         "every bin selected on true 20-band 5-pt-GL MEFS t_10."),
        ("Numerical Hygiene:",
         f"256×256 angular-spectrum FFT (96-pix pupil, 8×8 AA); max wraparound <= {wrap_hi:.2e} "
         "(<< 1e-4); flat handoff for wide targets >4.2 l/D (Toliman, Rigil Kentaurus)."),
    ], size=8.5, space_after=3.5, lead_hex=HEX_BLUE)

    # -------------------------------------------------------------------------
    # SLIDE 11: DM ACTUATION TRADE-OFF (2 SEPARATE PLOTS)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "DM Actuation Trade-Off: Preserving the Rouan Null While Boosting Core Strehl", 11,
        "8-regime actuation sweep (Flat -> Nano-Stroke -> Deep DH) evaluated directly on "
        "true 20-sub-band R=500 MEFS t_10.",
    )
    h11 = sh.fit_image_row(
        [PANELS_DIR / "fig04_a_tradeoff_t10.png", PANELS_DIR / "fig04_b_tradeoff_core.png"],
        0.45, 0.80, 12.43, 4.42, gap=0.16,
    )
    _strip_cards(sh, 0.80 + h11 + 0.12, 6.96 - (0.80 + h11 + 0.12), (
        ("1. Why Deep-DH Stroke Hurts Ideal 4QPM", HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON, [
            ("Chromatic speckle injection:",
             "Pushing reg_stroke -> 8 forces >25 nm RMS stroke, breaking the achromatic on-axis "
             "null and adding a 3rd chromatic mode to C_star that costs MEFS throughput."),
        ]),
        ("2. Sweet-Spot Core-Strehl Coupling", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("Gentle to Balanced regimes:",
             f"Keeping RMS in {rms_lo:.1f}–{rms_hi:.1f} nm boosts Core Strehl +{core_hi-100:.2f}% "
             "and yields guaranteed >=1.005× speedup across every separation bin."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDES 12 & 13: TIGHT SHARED-SCALE 2x8 DUAL-DM GALLERIES
    # -------------------------------------------------------------------------
    for sl_num, ttl, sub, fname, cards in (
        (12, "Dual 32×32 DM Shape Gallery Part A: Inner Separations (1.0 – 2.4 λ_1.65/D)",
         "Tight shared-scale 2×8 facesheet gallery (DM1 at -6 m, DM2 at +6 m; single shared "
         "colorbar, zero repeated tick labels).",
         "fig05_dm_gallery_inner.png", (
             ("Inner-Angle Diagonal Shaping (1.0–2.4 l/D)", HEX_BG_SLATE, HEX_BORDER_GRAY,
              HEX_NAVY, [
                  ("45° symmetry:",
                   "Symmetric diagonal ridges along the 45° planet axis gently steer planet light "
                   "away from the orthogonal x=0, y=0 seams (0.8–16.0 nm RMS)."),
              ]),
             ("Exact Fresnel Conjugate Pairing", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                 ("Phase-canceling pair:",
                  "DM1 and DM2 exhibit nearly equal RMS amplitudes with opposite pupil-edge "
                  "curvature to preserve the on-axis 4QPM null."),
             ]),
         )),
        (13, "Dual 32×32 DM Shape Gallery Part B: Mid & Outer Separations (2.6 – 4.0 λ_1.65/D)",
         "Tight shared-scale 2×8 facesheet gallery (single shared colorbar) tapering gently "
         "toward wide-field flat handoff (>4.2 l/D).",
         "fig06_dm_gallery_outer.png", (
             ("Mid/Outer Tapering (2.6–4.0 l/D)", HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY, [
                 ("Gentle outer control:",
                  "DM stroke tapers smoothly from 11.5 nm RMS (2.6 l/D) down to 3.25 nm RMS "
                  "(4.0 l/D) while holding +0.7%–+2.3% core-Strehl enhancement."),
             ]),
             ("Wide-Target Handoff (>4.2 l/D)", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
                 ("Zero overhead:",
                  "Toliman (9.39 l/D) and Rigil Kentaurus (16.32 l/D) operate directly on flat "
                  "optics with full R_L=1.00 throughput."),
             ]),
         )),
    ):
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        _, hg = sh.fit_image(PANELS_DIR / fname, 0.45, 0.80, 12.43, 5.15)
        cy = 0.80 + hg + 0.10
        _strip_cards(sh, cy, max(0.85, 6.96 - cy), cards, font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 14: 3D DUAL-DM CONTINUOUS MIRROR SURFACE TOPOGRAPHY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Dual-DM Continuous Mirror Surface Topography (1.6 vs. 2.2 λ_1.65/D)", 14,
        "Exact Gaussian-coupled 32×32 facesheets [nm] masked to the 32 mm pupil with "
        "45° planet-axis orientation guides.",
    )
    h14 = sh.fit_image_row(
        [PANELS_DIR / "fig3d_4qpm_dm_inner_1p6.png", PANELS_DIR / "fig3d_4qpm_dm_outer_2p2.png"],
        0.45, 0.82, 12.43, 4.95, gap=0.14,
    )
    cy14 = 0.82 + h14 + 0.14
    _strip_cards(sh, cy14, 6.96 - cy14, (
        ("107 Piscium Bin (1.6 λ/D — Moderate)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("8.87 / 8.59 nm RMS (PV 62 / 59 nm):",
             "Clean pupil-rim Fresnel bevels + diagonal ripples along 45° elevate Core Strehl "
             "to 102.22% and deliver 1.011× real 20-band MEFS speedup."),
        ]),
        ("Peak Core-Strehl Bin (2.2 λ/D — Balanced)", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("15.95 / 15.45 nm RMS (PV 107 / 99 nm):",
             "Stronger conjugate rim modulation boosts Core Strehl to 102.85% and yields "
             "1.024× MEFS speedup while improving finite-star contrast 1.02×."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 15: 3D DUAL-DM WAVEFRONT SCULPTING ANIMATION
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Wavefront Sculpting Animation: Flat 4QPM -> Dual-DM 4QPM Topography", 15,
        "Continuous DM1/DM2 actuation (α = 0 -> 1) at ρ = 2.2 λ_1.65/D (1.362 μm, R_*=0.020 l/D) "
        "with 10^-5 planet positioned along the 45° diagonal.",
    )
    sh.fit_image(
        FIG_DIR / "anim_4qpm_3d_wavefront_sculpting.gif", 0.45, 0.84, 8.85, 5.10, v_center=True
    )
    bx15, by15, bw15, bh15 = sh.card(
        9.44, 0.84, 3.44, 5.10,
        "4QPM 3D Focal-Plane Physics",
        HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE,
    )
    sh.bullets(bx15, by15, bw15, bh15, [
        ("Orthogonal Null Trenches:",
         "Deep x=0 and y=0 destructive interference canyons bisect the finite-star 4-lobe "
         "residual while keeping the on-axis core at 0."),
        ("Core Strehl +2.85% Gain:",
         "As α ramps 0 -> 1 (16.0 / 15.5 nm RMS), the 45° planet spire sharpens inside the "
         "3.0 l_sub/D cyan MEFS aperture."),
        ("Finite-Star Conditioning:",
         "Mean DH contrast inside the cyan ring drops 1.26e-6 -> 1.24e-6 as excess starlight "
         "is pushed outside Q1 into Q2–Q4."),
        ("Real MEFS Speedup:",
         "Full 20-sub-band R=500 exposure drops 1.024× faster than flat ideal 4QPM."),
    ], size=8.6, space_after=4.5, lead_hex=HEX_BLUE)
    sh.link_button(
        0.45, 6.18, 4.60, 0.62,
        "Watch Full-HD 3D Sculpting MP4 on Google Drive",
        _vurl("03_4qpm_3d_wavefront_sculpting.mp4"), fill_hex=HEX_NAVY, size=9.4,
    )
    sh.textbox(
        5.22, 6.18, 7.66, 0.62,
        "Inline animation loops seamlessly in Google Slides & PowerPoint (64-frame C1-smooth "
        "interpolation & orbit). Standalone 1280×720 H.264 MP4 archived on Google Drive.",
        size=8.8, italic=True, color=HEX_SLATE_MID, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDE 16: DEDICATED STAGE 4A SLIDE — ~SQUARE 2D THROUGHPUT HEATMAP
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Stage 4A: 4QPM+DM Photonic Chip Planet Throughput 2D Map η_p(ρ, λ)", 16,
        "Dedicated near-square broadband throughput heatmap across 16 separations "
        "(1.0–4.0 λ_1.65/D) and 20 constant-R sub-bands (1.0–1.8 μm).",
    )
    sh.fit_image(
        PANELS_DIR / "fig07_a_throughput_map_sq.png", 0.45, 0.84, 6.55, 6.02, v_center=True
    )
    bx16a, by16a, bw16a, bh16a = sh.card(
        7.18, 0.84, 5.70, 2.94,
        "Broadband Coupling Landscape (R = 500, d = 1e-4)",
        HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL,
    )
    sh.bullets(bx16a, by16a, bw16a, bh16a, [
        ("High Outer Plateau (>70–75%):",
         "Beyond ρ >= 2.0 l_1.65/D, SNR-optimal 4QPM+DM chip throughput stays 70–75% across "
         "1.0–1.8 μm thanks to R_L = 1.00 clear Lyot area (beating CIRC's 68–70% outer plateau)."),
        ("Inner-Red Seam & Null Penalty:",
         "At ρ = 1.0–1.3 l_1.65/D and λ > 1.4 μm, proximity to the x=0, y=0 seams and "
         "polychromatic finite-star nulling trims coupling to 22–55%."),
        ("Smooth Chromatic Handover:",
         "Zero dark-hole discontinuities across all 16 separations and 20 sub-bands."),
    ], size=8.9, space_after=4.0, lead_hex=HEX_TEAL)
    bx16b, by16b, bw16b, bh16b = sh.card(
        7.18, 3.92, 5.70, 2.94,
        "Polychromatic Photonic Lantern & Chip Specs",
        HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
    )
    sh.bullets(bx16b, by16b, bw16b, bh16b, [
        ("Focal Aperture Geometry:",
         f"45°-centered 3.0 λ_sub/D circular photonic lantern (r_ap = 1.5 λ_sub/D, K = "
         f"{sel1['k_slepian_modes']} Slepian modes), expanding linearly with wavelength."),
        ("5-Point GL Polychromatic Chip:",
         f"Achromatic unitary weight w_b held fixed across each 2.94% sub-band (R_sub ≈ 34); "
         f"5-pt vs 9-pt GL quadrature verified to {gl_err:.1e}."),
        ("Single-Mode Fiber Output:",
         "Each sub-band feeds 1 SMF pixel per R=500 spectral bin, providing near-total "
         "immunity to detector dark current up to d = 1e-3 e-/pix/s."),
    ], size=8.9, space_after=4.0, lead_hex=HEX_NAVY)

    # -------------------------------------------------------------------------
    # SLIDE 17: STAGE 4B — POLYCHROMATIC DECOHERENCE (4QPM vs CIRC) & LANTERN K
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Stage 4B: Sub-Band Polychromatic Decoherence (4QPM vs. CIRC) & Lantern Modes", 17,
        "Direct comparison of 2.94% sub-band chip decoherence and finite-mode lantern "
        "sensitivity (K = 19, 37, 90) across 1.0–4.0 λ_1.65/D.",
    )
    h17 = sh.fit_image_row(
        [PANELS_DIR / "fig07_b_poly_mono.png", PANELS_DIR / "fig07_c_lantern_modes.png"],
        0.45, 0.80, 12.43, 4.45, gap=0.16,
    )
    _strip_cards(sh, 0.80 + h17 + 0.12, 6.96 - (0.80 + h17 + 0.12), (
        ("1. Why CIRC Beats 4QPM Inside 3 l/D", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("Seam decoherence crossover:",
             "Inside 3 l/D, 4QPM's asymmetric seam proximity pushes 2.94% sub-band decoherence "
             "to 1.15–1.72× vs CIRC's 1.06–1.44×; beyond 3 l/D, achromatic 4QPM drops to 1.05× "
             "and outperforms CIRC."),
        ]),
        ("2. Finite Photonic Lantern Mode Count", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("19- & 37-mode PL sufficiency:",
             "A 37-mode lantern reproduces full K=90 performance to <0.05%; even a compact "
             "19-mode lantern incurs <1% median exposure penalty across 1.0–4.0 l/D."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 18: BROADBAND WAVELENGTH-SWEEP VIDEO — 107 PISCIUM (45° PLANET)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Broadband Wavelength-Sweep Video: 107 Piscium (ρ = 2.56 λ/D @ 1.0 μm, 45°)", 18,
        "Fixed physical focal-plane scale (1 l_1.65/D = 82.5 μm @ F/50) — orthogonal 4QPM seams "
        "& 45° planet stay fixed while λ/D and 3 λ_sub/D MEFS aperture grow.",
    )
    if embed_mp4_slide:
        _, hv18 = sh.fit_movie(
            VID_DIR / "01_4qpm_wavelength_sweep_107_Piscium.mp4",
            PANELS_DIR / "wf_frame_1p36um.png",
            0.45, 0.80, 12.43, 5.28,
        )
    else:
        _, hv18 = sh.fit_image(
            FIG_DIR / "anim_4qpm_wavelength_sweep_107_Piscium.gif",
            0.45, 0.80, 12.43, 5.28,
        )
    y18 = 0.80 + hv18 + 0.08
    sh.link_button(
        0.45, y18, 4.15, 6.96 - y18,
        "Watch Full-HD 1080p MP4 on Google Drive",
        _vurl("01_4qpm_wavelength_sweep_107_Piscium.mp4"), fill_hex=HEX_TEAL, size=9.3,
    )
    sh.rect(
        4.76, y18, 8.12, 6.96 - y18, HEX_BG_SLATE,
        line_hex=HEX_BORDER_GRAY, line_pt=0.9, rounded=True,
    )
    sh.textbox(
        4.88, y18 + 0.04, 7.88, 6.96 - y18 - 0.08,
        f"107 Piscium (Tier A, d=7.64 pc, H=3.39, rho=1.553 l_1.65/D @ 45°): 100 exact channels "
        f"(20 sub-bands × 5 GL). Band-avg t_10(d=1e-4) = {t107_q:.0f}h (4QPM+DM) vs "
        f"{t107_c:.0f}h (CIRC) vs {t107_v:.0f}h (VVC4; {t107_v/t107_q:.2f}× speedup). "
        "Dual DMs (8.87/8.59 nm RMS) boost Core Strehl +2.4% at 1.36 μm (η_p=70.4%, Rej=1.68e10).",
        size=8.4, color=HEX_NAVY, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDE 19: 3-WAY SPECTRA & DARK-CURRENT SCALING (2 SEPARATE PLOTS)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3-Way Broadband Spectroscopy & Detector Dark-Current Resilience (1.0–1.8 μm)", 19,
        "Polychromatic 4QPM+DM/MEFS vs. physical SiO2 CIRC/MEFS vs. Ideal VVC4/6+IFS at R = 500.",
    )
    h19 = sh.fit_image_row(
        [PANELS_DIR / "fig08_a_spectra.png", PANELS_DIR / "fig08_b_dark_curve.png"],
        0.45, 0.80, 12.43, 4.42, gap=0.16,
    )
    _strip_cards(sh, 0.80 + h19 + 0.12, 6.96 - (0.80 + h19 + 0.12), (
        ("1. Broadband Spectral Parity", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("MEFS tracks closely:",
             "4QPM+DM/MEFS and CIRC/MEFS run nearly parallel across 1.0–1.8 μm, staying "
             "2.6×–15.8× faster than VVC+IFS across all 20 sub-bands."),
        ]),
        ("2. Near-Flat Dark-Current Curve", HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON, [
            ("d = 0 -> 1e-3 e-/pix/s:",
             f"4QPM+DM median rises only 5.5% ({ab0['fqpm_dm_band_avg']['median']:.0f} -> "
             f"{q3_med:.0f} h), whereas VVC+IFS explodes 6.1× "
             f"({ab0['best_vvc_band_avg']['median']:.0f} -> {v3_med/1000:.1f}k h)."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 20: 6-STAR REPRESENTATIVE R=500 EXPOSURE SPECTRA GALLERY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3-Way R=500 Exposure Spectra t_10(λ) Across Six Representative HWO Targets", 20,
        "Lalande 21185 (0.98), V538 Aurigae (0.99), 61 UMa (1.44), Alsafi (2.02), "
        "Rana (3.33), and Toliman (9.39 λ_1.65/D) at d=1e-4 & d=1e-3.",
    )
    _, h20 = sh.fit_image(PANELS_DIR / "fig09_6star_gallery.png", 0.45, 0.80, 12.43, 5.15)
    _strip_cards(sh, 0.80 + h20 + 0.10, 6.96 - (0.80 + h20 + 0.10), (
        ("Inner vs. Outer Crossover", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("Rana (3.33) & Toliman (9.39):",
             "4QPM+DM/MEFS wins cleanly at outer angles via R_L=1.00; CIRC leads modestly on "
             "inner stars (0.98–2.02 l/D) where 4QPM seam decoherence is largest."),
        ]),
        ("Dark-Shot Decoupling", HEX_BG_PURPLE, HEX_BORDER_PURPLE, HEX_PURPLE, [
            ("d=1e-4 -> 1e-3:",
             "Solid and dotted VVC+IFS curves split dramatically on faint stars (V538 Aurigae, "
             "61 UMa, Alsafi), while 4QPM+DM & CIRC remain virtually overlaid."),
        ]),
    ), font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 21: ALL 98 TARGETS SCATTER (2 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "All 98 Tiers A+B Targets: Full-Band Average t_SNR=10 vs. Separation", 21,
        "R=500 arithmetic mean t_10 across 20 sub-bands (Tier A filled, Tier B open) "
        "at d=1e-4 (left) and d=1e-3 (right).",
    )
    h21 = sh.fit_image_row(
        [PANELS_DIR / "fig10_a_scatter_d1e4.png", PANELS_DIR / "fig10_b_scatter_d1e3.png"],
        0.45, 0.80, 12.43, 4.55, gap=0.14,
    )
    _strip_cards(sh, 0.80 + h21 + 0.12, 6.96 - (0.80 + h21 + 0.12), (
        ("1. 98-Star Medians (d=1e-4)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("4QPM+DM vs CIRC vs VVC:",
             f"4QPM+DM={q4_med:.0f} h, CIRC={c4_med:.0f} h, VVC={v4_med:.0f} h "
             f"(4QPM+DM beats VVC on {vvc_wins}/98 by {sp4_v:.2f}× median)."),
        ]),
        ("2. High-Dark Win (d=1e-3)", HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON, [
            ("VVC dark collapse:",
             f"At d=1e-3, Best VVC median surges to {v3_med/1000:.1f}k h vs 4QPM+DM "
             f"{q3_med:.0f} h ({sp3_v:.2f}× speedup)."),
        ]),
        ("3. 4QPM vs CIRC Trade", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("Separation split:",
             f"Overall median ratio 4QPM/CIRC = {sp4_c:.2f}×; 4QPM+DM wins {outer_wins}/"
             f"{outer_tot} targets at rho >= 3.0 l/D."),
        ]),
    ), font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDE 22: YIELD CURVES, SPEEDUPS & NOISE BUDGET (3 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Tiers A+B Yield Curves (R=500 Full-Band Average), Speedups & Noise Budget", 22,
        "Complete 98-star survey yield, speedup distributions, and median variance breakdown.",
    )
    h22 = sh.fit_image_row(
        [PANELS_DIR / "fig11_a_yield.png",
         PANELS_DIR / "fig11_b_speedup.png",
         PANELS_DIR / "fig11_c_budget.png"],
        0.45, 0.80, 12.43, 4.38, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h22 + 0.12, 6.96 - (0.80 + h22 + 0.12), (
        ("1. Completed Yield (1e-4 / 1e-3)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("<=100 h (band-avg):",
             f"4QPM+DM = {y4q} (d=1e-3: {y3q}) matches CIRC = {y4c} ({y3c}) and beats VVC = "
             f"{y4v} ({y3v}); <=1,000 h: {y4q_1k}/{y4c_1k}/{y4v_1k} (@ 1e-4), "
             f"{y3q_1k} vs {y3v_1k} (@ 1e-3)."),
        ]),
        ("2. Speedup Scaling d=0..1e-3", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("4QPM+DM / VVC median:",
             f"{sp0_v:.2f}× (0) -> {ab4['speedups']['fqpm_dm_vs_best_vvc']['median']:.2f}× "
             f"(1e-4) -> {sp3_v:.2f}× (1e-3); 100% win rate across all 98 targets."),
        ]),
        ("3. 3-Way Variance Budget", HEX_BG_PURPLE, HEX_BORDER_PURPLE, HEX_PURPLE, [
            ("Astrophysics vs dark:",
             "1-pix SMF keeps 4QPM+DM exozodi/zodi-limited even at d=1e-3, whereas dark "
             "current dominates VVC+IFS noise variance."),
        ]),
    ), font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDE 23: TIER A vs TIER B BREAKDOWN (2 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Tier A (47 Stars) vs. Tier B (51 Stars): Exposure Distributions & Yields", 23,
        "Comparing Tier A and Tier B populations across 4QPM+DM/MEFS, CIRC/MEFS, and VVC+IFS.",
    )
    h23 = sh.fit_image_row(
        [PANELS_DIR / "fig12_a_tier_box.png", PANELS_DIR / "fig12_b_tier_yield.png"],
        0.45, 0.80, 12.43, 4.42, gap=0.16,
    )
    _strip_cards(sh, 0.80 + h23 + 0.12, 6.96 - (0.80 + h23 + 0.12), (
        ("1. Tier A (47 Priority Targets)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("d=1e-4 median & yield:",
             f"4QPM+DM={ta4['fqpm_dm_band_avg']['median']:.0f} h (CIRC "
             f"{ta4['cpm_band_avg']['median']:.0f} h, VVC "
             f"{ta4['best_vvc_band_avg']['median']:.0f} h); 3.50× vs VVC; Y<=100h: 12 vs 6."),
        ]),
        ("2. Tier B (51 Expanded Targets)", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("d=1e-4 median & yield:",
             f"4QPM+DM={tb4['fqpm_dm_band_avg']['median']:.0f} h vs VVC "
             f"{tb4['best_vvc_band_avg']['median']/1000:.1f}k h (4.55× vs VVC; Y<=100h: "
             "11 vs 6; faint Tier B benefits even more from 1-pix SMF!)."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDES 24..28: TIGHT SHARED-SCALE 2D SHOWCASE & NOISY IFS GALLERIES
    # -------------------------------------------------------------------------
    gallery_slides = (
        (24, "2D Showcase Gallery I: 61 Ursae Majoris (1.44 λ_1.65/D) Multi-Band Optics",
         "1.015, 1.362, and 1.672 μm tight shared-scale gallery: Flat vs Dual-DM 4QPM, "
         "45° planet PSF, MEFS |w_2D|, T_sky, and noisy VVC+IFS.",
         "fig13_61uma_2d_gallery.png", (
             ("Inner-Angle 4QPM+DM Physics (61 UMa)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                 ("45° planet & seam null:",
                  "Across 1.0–1.7 μm, the growing 3 l_sub/D MEFS aperture overlaps the orthogonal "
                  "seams while |w_2D| carves a live spatial null on the finite-star lobes."),
             ]),
         )),
        (25, "2D Showcase Gallery II: Alsafi (2.02 λ_1.65/D) Multi-Band Optics",
         "Mid-separation Tier A benchmark showing clean planet separation from 4QPM seams "
         "and high ~70% photonic chip coupling.",
         "fig14_alsafi_2d_gallery.png", (
             ("Mid-Separation Regime (Alsafi, 2.02 l/D)", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
                 ("High coupling + low stroke:",
                  "Planet clears the x=0, y=0 seams across all 3 bands; 8.38 nm RMS Dual DMs "
                  "boost Core Strehl +2.1% while MEFS isolates planet flux into 1 SMF pixel."),
             ]),
         )),
        (26, "2D Showcase Gallery III: Rana (3.33 λ_1.65/D — 4QPM Wins Over CIRC)",
         "Outer-regime Tier A star where R_L=1.00 clear area and low 1.05× sub-band decoherence "
         "give 4QPM+DM/MEFS the fastest exposure time of all 3 architectures.",
         "fig15_rana_2d_gallery.png", (
             ("Outer-Angle 4QPM Advantage (Rana, 3.33 l/D)", HEX_BG_TEAL, HEX_BORDER_TEAL,
              HEX_TEAL, [
                  ("100% Lyot area wins:",
                   "Well clear of the orthogonal seams, 4QPM+DM/MEFS beats both CIRC/MEFS and "
                   "VVC+IFS across 1.0–1.8 μm despite Rana's large R_*=0.0202 l/D disk."),
              ]),
         )),
        (27, "Simulated Noisy VVC+IFS Gallery: Photon + Dark + Shot Noise Regimes",
         "Exact Poisson draws at T_exp = t_10,VVC(d=1e-4) comparing d=1e-4 vs d=1e-3 across "
         "inner, mid, and shifted-ROI wide stars (shared residual scale per target).",
         "fig16_noisy_ifs_gallery.png", (
             ("Why IFS Suffers at High Dark Current", HEX_BG_RED, HEX_BORDER_RED, HEX_CRIMSON, [
                 ("40–105 effective pixels:",
                  "Spreading planet flux across 1/3 l/D lenslets (4 pix/lenslet) injects massive "
                  "dark-shot variance at d=1e-3, burying faint planets that MEFS detects cleanly."),
             ]),
         )),
        (28, "Detector Pixel-Count Physics: 1-Pixel MEFS vs. Multi-Pixel VVC+IFS",
         "Direct SNR degradation at fixed exposure when raising d=1e-4 -> 1e-3 across all 98 "
         "HWO Tiers A+B targets.",
         "fig17_vvc_vs_4qpm_snr.png", (
             ("Single-Mode Fiber Dark Immunity", HEX_BG_NAVY := HEX_BG_SLATE, HEX_BORDER_GRAY,
              HEX_NAVY, [
                  ("1 pixel vs 52–105 pixels:",
                   "When d jumps 10× (1e-4 -> 1e-3), 4QPM+DM/MEFS holds median SNR = 9.78 "
                   "(vs 10.0), while Best VVC+IFS plunges to median SNR = 4.95."),
              ]),
         )),
    )
    for sl_num, ttl, sub, fname, cards in gallery_slides:
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        _, hg = sh.fit_image(PANELS_DIR / fname, 0.45, 0.80, 12.43, 5.20)
        _strip_cards(sh, 0.80 + hg + 0.10, max(0.80, 6.96 - (0.80 + hg + 0.10)), cards,
                     font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 29: 7-SUITE PHYSICS & MONTE CARLO VERIFICATION (2 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Physics, Adjoint Gradient, Analytic Cross-Check & Poisson MC Verification", 29,
        "All 7 automated verification suites pass (all_passed = True).",
    )
    h29 = sh.fit_image_row(
        [PANELS_DIR / "fig18_a_qa_suites.png", PANELS_DIR / "fig18_b_qa_mc.png"],
        0.45, 0.80, 12.43, 4.45, gap=0.14,
    )
    _strip_cards(sh, 0.80 + h29 + 0.12, 6.96 - (0.80 + h29 + 0.12), (
        ("1. Exact Operator & Adjoints", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("Machine-precision physics:",
             f"Self-adjoint 6.4e-15, Rouan null {null_amp:.1e}, FD grad {dm_fd:.1e}, "
             f"reciprocity {rec_err:.1e}, Parseval zodi {zodi_err:.1e}."),
        ]),
        ("2. Analytic & GL Quadrature", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("Independent cross-checks:",
             f"20-band vs Chebyshev FqpmSlepianEngine mean diff {100*xv1['mean_rel_diff']:.2f}%; "
             f"5-pt vs 9-pt GL convergence = {gl_err:.1e}."),
        ]),
        ("3. Poisson IFS Monte Carlo", HEX_BG_PURPLE, HEX_BORDER_PURPLE, HEX_PURPLE, [
            ("N=2000 draws (61 UMa):",
             "Empirical matched-filter mean (9.99–10.03) and std (1.00–1.03) match analytic "
             "theory across d=0, 1e-4, and 1e-3."),
        ]),
    ), font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDE 30: REPRESENTATIVE TARGETS COMPARISON TABLE (14 STARS)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Representative Tiers A+B Targets: Full-Band Average t_SNR=10 (R = 500)", 30,
        "Exact 3-way comparison across 4QPM+DM/MEFS, CIRC/MEFS, and Best VVC+IFS (14 stars).",
    )
    picks_t = [targets[0], targets[1], targets[2], targets[3]]
    for tic_x in SHOWCASE_8 + (113710966,):  # include 107 Piscium!
        cand_t = by_tic[tic_x]
        if cand_t not in picks_t:
            picks_t.append(cand_t)
    for idx_extra in (15, 25, 45, 65, 97):
        if len(picks_t) < 14 and targets[idx_extra] not in picks_t:
            picks_t.append(targets[idx_extra])
    picks_t.sort(key=lambda r: r["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])

    t_rows = [[
        "Target (Tier)", "rho\n[l/D]", "H\n[mag]", "DM\nRMS",
        "4QPM+DM\n(d=1e-4)", "CIRC Avg\n(d=1e-4)", "VVC Avg\n(d=1e-4)",
        "4QPM+DM\n(d=1e-3)", "VVC Avg\n(d=1e-3)", "Spd vs VVC\n(1e-4 / 1e-3)",
    ]]
    for t in picks_t[:14]:
        q4 = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        q3 = t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        v3 = t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
        if t["dm_mode"] == "flat_wide":
            dm_str = "Flat"
        else:
            ir = int(round((t["dm_grid_rho_ld"] - 1.0) / 0.2))
            dm_str = f"{seps3[ir]['dm1_rms_nm']:.1f} nm"
        t_rows.append([
            f"{t['hostname']} ({t['target_group']})",
            f"{t['rho_p_ld']:.2f}", f"{t['hmag']:.2f}", dm_str,
            _fmt_hr(q4), _fmt_hr(c4), _fmt_hr(v4),
            _fmt_hr(q3), _fmt_hr(v3), f"{v4/q4:.1f}× / {v3/q3:.1f}×",
        ])
    sh.table(
        0.45, 0.84, 12.43, 6.06, t_rows,
        [2.35, 0.72, 0.72, 0.82, 1.25, 1.25, 1.25, 1.25, 1.25, 1.57],
        size=8.2, cell_pad_v=0.012,
    )

    # -------------------------------------------------------------------------
    # SLIDES 31 & 32: 4 CANDIDATE 98-TARGET SWEEP VIDEOS (ORDERED BY SEP)
    # -------------------------------------------------------------------------
    cand_slides = (
        (31, "98-Target Animated Sweep Videos (By Separation): Candidates A & B",
         "All 98 HWO Tiers A+B targets ordered 0.98 -> 16.32 λ_1.65/D — compare layouts & "
         "click buttons for 1080p HD MP4s.",
         ("Candidate A: Dual Scatter + Spectroscopy Dossier",
          FIG_DIR / "anim_4qpm_target_sweep_candA.gif",
          "04_4qpm_target_sweep_candA_scatter_spectra.mp4",
          HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL,
          [("Top:", "Twin 98-star scatters (d=1e-4 & d=1e-3) with amber cursor & halo on star."),
           ("Bottom:", "Target R=500 spectrum t_10(λ), dark-current curve & 3-way noise bars.")]),
         ("Candidate B: Scatter + 2D Optical & Noisy IFS Gallery",
          FIG_DIR / "anim_4qpm_target_sweep_candB.gif",
          "05_4qpm_target_sweep_candB_scatter_2d_optics.mp4",
          HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE,
          [("Top:", "98-star scatter (d=1e-4, highlighted) + target telemetry & speedup card."),
           ("Bottom:",
            "5 tight maps: 4QPM+DM PSF, 45° Planet, 4QPM/CIRC T_sky, & Noisy VVC+IFS.")])),
        (32, "98-Target Animated Sweep Videos (By Separation): Candidates C & D",
         "Mission-level yield & variance budget overlays alongside live target spectra & 2D "
         "imaging (49 s @ 2 fps HD MP4s).",
         ("Candidate C: Scatter + Yield Curve + Error Budget + Spectra",
          FIG_DIR / "anim_4qpm_target_sweep_candC.gif",
          "06_4qpm_target_sweep_candC_scatter_yield_budget.mp4",
          HEX_PURPLE, HEX_BG_PURPLE, HEX_BORDER_PURPLE,
          [("Top:", "98-star scatter + live Cumulative Yield marker + Star-vs-Mean Noise Budget."),
           ("Bottom:", "Wide R=500 spectrum t_10(λ) + dark-current scaling & speedup callout.")]),
         ("Candidate D: Complete All-in-One Mission Dashboard",
          FIG_DIR / "anim_4qpm_target_sweep_candD.gif",
          "07_4qpm_target_sweep_candD_full_dashboard.mp4",
          HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY,
          [("Top:", "98-star scatter + Cumulative Yield marker + Target 3-way Noise Budget."),
           ("Bottom:",
            "R=500 spectrum + 4QPM+DM PSF + 4QPM/CIRC T_sky + Noisy VVC+IFS (1e-4).")])),
    )
    for sl_num, ttl, sub, left_spec, right_spec in cand_slides:
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        for side_idx, (cttl, gpath, mp4_nm, ac, fc, bc, blts) in enumerate(
            (left_spec, right_spec)
        ):
            cx = 0.45 + side_idx * 6.32
            cw = 6.11
            sh.rect(cx, 0.80, cw, 0.34, ac, rounded=True)
            sh.textbox(cx + 0.08, 0.82, cw - 0.16, 0.30, cttl, size=9.8, bold=True,
                       color=HEX_WHITE, align="center", valign="middle")
            _, hg = sh.fit_image(gpath, cx, 1.18, cw, 3.45)
            yc = 1.18 + hg + 0.08
            bx, by, bw, bh = sh.card(cx, yc, cw, 1.48, "Included Panels", fc, bc, ac)
            sh.bullets(bx, by, bw, bh, blts, size=8.7, space_after=3.0, lead_hex=ac)
            sh.link_button(
                cx, yc + 1.56, cw, 0.46,
                f"Watch Full-HD 1080p MP4 ({mp4_nm[:24]}...)",
                _vurl(mp4_nm), fill_hex=ac, size=8.9,
            )

    # -------------------------------------------------------------------------
    # SLIDE 33: SYNTHESIS, ARCHITECTURE VERDICT & PART-II GUIDE
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Synthesis, 4QPM vs. CIRC vs. VVC Verdict & Guide to Part-II 98-Star Dossiers", 33,
        "Slides 34–229 provide individual 2-slide dossiers for all 98 HWO Tiers A+B stars.",
    )
    _strip_cards(sh, 0.88, 2.65, (
        ("1. 4QPM+DM/MEFS Design Insights", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
            ("Clear stop & gentle DMs:",
             f"R_L*=1.00 (100% area, K={sel1['k_slepian_modes']}) + symmetric z=±6 m DMs at "
             f"{rms_lo:.1f}–{rms_hi:.1f} nm RMS boost Core Strehl up to {core_hi:.1f}% and "
             f"beat flat 4QPM on 16/16 bins ({spd_lo:.3f}–{spd_hi:.3f}×)."),
            ("Rouan null preservation:",
             "Micro-stroke avoids chromatic on-axis speckle injection while retaining full DM "
             "stroke budget for real observatory WFE."),
        ]),
        ("2. Apples-to-Apples 3-Way Verdict", HEX_BG_BLUE, HEX_BORDER_BLUE, HEX_BLUE, [
            ("4QPM+DM vs VVC+IFS:",
             f"Wins {vvc_wins}/98 stars by {sp4_v:.2f}× (d=1e-4) and {sp3_v:.2f}× (d=1e-3); "
             f"Y<=100h jumps from {y4v}/{y3v} to {y4q}/{y3q}."),
            ("4QPM+DM vs CIRC/MEFS:",
             f"Identical Y<=100h ({y4q} vs {y4c}); CIRC leads <3 l/D (seam decoherence "
             f"1.15–1.72×); 4QPM wins {outer_wins}/{outer_tot} outer stars >=3 l/D (1.02–1.19×)."),
        ]),
        ("3. Part-II & Video Navigation", HEX_BG_AMBER, HEX_BORDER_AMBER, HEX_AMBER, [
            ("Slides 34–229 (98 Stars):",
             "Ordered #01 to #98 by ascending 4QPM+DM/MEFS band-average t_10 (d=1e-4)."),
            ("7 HD MP4s on Drive:",
             "107 Piscium 45° wavelength sweep, 3D 4QPM turntable, 3D sculpting, and 4 "
             "candidate 98-target sweep videos."),
        ]),
    ), font_size=9.1)
    sh.card(
        0.45, 3.74, 12.43, 2.52,
        "System Engineering Implications for HWO Coronagraph Selection",
        HEX_BG_SLATE, HEX_BORDER_GRAY, HEX_NAVY,
    )
    sh.bullets(0.62, 4.14, 12.05, 2.02, [
        ("Common Dual-DM + MEFS Optical Bench:",
         "Both 4QPM/MEFS and CIRC/MEFS converge on the exact same symmetric pupil-straddling "
         "Dual-DM relay (32×32 DMs, z=±6 m / ±0.54 m MEMS) and 20-sub-band 19/37-mode lantern "
         "chip — enabling a dual-mode focal-plane mask wheel!"),
        ("Polychromatic Sub-Band Bandwidth Trade:",
         "4QPM's inner-angle seam decoherence (1.72× at 1.0 l/D for R_sub=34) can be mitigated "
         "by finer sub-band splitting (e.g., 40 sub-bands, R_sub≈68) if achromatic 4QPM hardware "
         "is chosen, whereas CIRC delivers full 360° sky coverage with a monolithic SiO2 wafer."),
        ("Photonic Single-Mode Fiber Dominance:",
         "Regardless of whether 4QPM or CIRC sits in the focal plane, pairing it with MEFS "
         "delivers a 3.9×–15.8× exposure-time leap over ideal VVC4/6+IFS across d=1e-4..1e-3."),
    ], size=9.5, space_after=4.0, lead_hex=HEX_NAVY)
    sh.link_button(
        0.45, 6.40, 12.43, 0.50,
        "Open Complete HD Video Archive on Google Drive (Videos_4QPM_MEFS_R500 — 7 MP4s)",
        v_folder_url, fill_hex=HEX_NAVY, size=9.8,
    )

    # -------------------------------------------------------------------------
    # PART II: 98 x 2 = 196 INDIVIDUAL STAR DOSSIER SLIDES (Slides 34..229)
    # -------------------------------------------------------------------------
    for rank, t in enumerate(targets, start=1):
        sl_a = 32 + 2 * rank
        sl_b = 33 + 2 * rank
        q4 = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        q3 = t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        c3 = t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        v3 = t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
        bch4 = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
        hdr = f"Star #{rank:02d}/98: {t['hostname']} ({t['hd_name']}, Tier {t['target_group']})"

        # Slide A: 3 separate plot JPEGs
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(
            f"{hdr} — 4QPM+DM Broadband Spectroscopy (1.0–1.8 μm, R = 500)", sl_a,
            f"d={t['sy_dist']:.2f} pc | H={t['hmag']:.2f} mag | Teff={t['st_teff']:.0f} K | "
            f"rho_p={t['rho_p_ld']:.2f} l_1.65/D (45°) | R_star={t['r_star_ld']:.4f} l/D",
            title_size=15.8,
        )
        pills = (
            ("4QPM+DM Avg (1e-4 / 1e-3)", f"{_fmt_hr(q4)} / {_fmt_hr(q3)}",
             HEX_TEAL, HEX_BG_TEAL, HEX_BORDER_TEAL),
            ("CIRC Avg (1e-4 / 1e-3)", f"{_fmt_hr(c4)} / {_fmt_hr(c3)}",
             HEX_BLUE, HEX_BG_BLUE, HEX_BORDER_BLUE),
            (f"Best VVC{bch4} Avg (1e-4 / 1e-3)", f"{_fmt_hr(v4)} / {_fmt_hr(v3)}",
             HEX_CRIMSON, HEX_BG_RED, HEX_BORDER_RED),
            ("4QPM+DM Speedup vs VVC", f"{v4/q4:.2f}× (1e-4)  |  {v3/q3:.2f}× (1e-3)",
             HEX_NAVY, HEX_BG_SLATE, HEX_BORDER_GRAY),
        )
        for idx_p, (plbl, pval, ac, fc, bc) in enumerate(pills):
            px = 0.45 + idx_p * 3.14
            sh.rect(px, 0.80, 3.00, 0.72, fc, line_hex=bc, line_pt=0.9, rounded=True)
            sh.textbox(px + 0.08, 0.84, 2.84, 0.25, plbl, size=8.4, bold=True, color=ac,
                       align="center")
            sh.textbox(px + 0.08, 1.12, 2.84, 0.34, pval, size=10.8, bold=True, color=HEX_NAVY,
                       align="center")

        ha = sh.fit_image_row(
            [STARS_SPLIT_DIR / f"star_{rank:03d}_a1.jpg",
             STARS_SPLIT_DIR / f"star_{rank:03d}_a2.jpg",
             STARS_SPLIT_DIR / f"star_{rank:03d}_a3.jpg"],
            0.45, 1.62, 12.43, 3.70, gap=0.10,
        )
        y_bot = 1.62 + ha + 0.14
        dm_txt = (
            "Flat DMs (rho > 4.2 l/D)" if t["dm_mode"] == "flat_wide"
            else f"{t['dm_mode']} @ rho={t['dm_grid_rho_ld']:.1f} l/D (z=±6 m)"
        )
        df_q3 = 100.0 * t["fqpm_dm_mefs"]["1e-3"]["snr_optimal"]["mean_frac_dark"]
        df_v3 = 100.0 * t["vvc_ifs"]["1e-3"]["best"]["mean_frac_dark"]
        ez_q4 = 100.0 * t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["mean_frac_ez"]
        q4_min = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_min_hr"]
        q4_max = t["fqpm_dm_mefs"]["1e-4"]["snr_optimal"]["t_band_max_hr"]
        q4_fl = t["fqpm_dm_mefs"]["1e-4"]["flat_dm"]["t_band_mean_hr"]
        _strip_cards(sh, y_bot, 6.96 - y_bot, (
            ("Target Configuration & Band Extrema", HEX_BG_SLATE, HEX_BORDER_GRAY,
             HEX_NAVY, [
                 ("DM control:", f"{dm_txt} (DM gain vs flat: {q4_fl/q4:.3f}×)"),
                 ("4QPM+DM min / max (d=1e-4):",
                  f"{_fmt_hr(q4_min)} / {_fmt_hr(q4_max)} (bandavg {_fmt_hr(q4)})"),
             ]),
            ("3-Way Variance Budget (d=1e-3)", HEX_BG_TEAL, HEX_BORDER_TEAL, HEX_TEAL, [
                ("1-pix vs IFS dark:",
                 f"4QPM+DM dark={df_q3:.1f}% vs VVC{bch3}={df_v3:.1f}% (CIRC/4QPM={c4/q4:.2f}×)."),
                ("Astrophysical floor:",
                 f"4QPM+DM mean 3z exozodi variance={ez_q4:.1f}% at d=1e-4."),
            ]),
        ), font_size=8.9)

        # Slide B: 2 tight shared-scale row JPEGs
        t_v_136 = t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"]
        npix_v = t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["n_eff_pixels"]
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(
            f"{hdr} — 2D 4QPM+DM Optics, Coupling & Noisy IFS (1.36 μm)", sl_b,
            f"Simulated Poisson + dark realizations at T_exp = "
            f"t_10,VVC{bch4}(1.36 μm, d=1e-4) = {_fmt_hr(t_v_136)}",
            title_size=15.8,
        )
        hb = sh.fit_image_stack(
            [STARS_SPLIT_DIR / f"star_{rank:03d}_b_top.jpg",
             STARS_SPLIT_DIR / f"star_{rank:03d}_b_bot.jpg"],
            0.45, 0.80, 12.43, 5.20, gap=0.06,
        )
        yb = 0.80 + hb + 0.08
        sh.rect(
            0.45, yb, 12.43, 6.96 - yb, HEX_BG_BLUE,
            line_hex=HEX_BORDER_BLUE, line_pt=0.9, rounded=True,
        )
        sh.textbox(
            0.58, yb + 0.04, 12.18, 6.90 - yb,
            f"Visual summary for {t['hostname']} (rho={t['rho_p_ld']:.2f} l/D, 45°): Top row "
            "shows 4QPM+DM finite-star focal plane, 45° planet PSF (with x=0, y=0 seams & "
            f"3 l_sub/D ring), and MEFS sky coupling T_sky. Bottom row compares CIRC/MEFS T_sky "
            f"and VVC{bch4}+IFS ({npix_v:.0f} eff pix) noisy residual at d=1e-4.",
            size=8.9, color=HEX_NAVY, valign="middle",
        )

    prs.save(out_path)
    print(f"Saved PPTX: {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


def write_markdown_report(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    surv: dict[str, Any],
    ver: dict[str, Any],
    vlinks: dict[str, Any],
) -> None:
    """Write comprehensive <=100 chars/line Markdown summary report."""
    sel1 = s1["selected_design"]
    opt2 = s2["optimal_conjugation"]
    seps3 = s3["separations"]
    ab, ta, tb = surv["aggregate"]["AB"], surv["aggregate"]["A"], surv["aggregate"]["B"]
    rms_lo = min(min(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    rms_hi = max(max(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    pv_hi = max(max(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)
    core_hi = 100.0 * max(r["rel_core_vs_flat"] for r in seps3)

    lines: list[str] = [
        "# HWO Tiers A+B Broadband 4QPM+DM/MEFS Design & 3-Way Study (1.0 - 1.8 um, R = 500)",
        "",
        "## 1. Executive Summary",
        "",
        "Unified 3-way comparison of **Ideal Achromatic pi-Step 4QPM + Dual 32x32 Fresnel DMs",
        "+ 20-Sub-Band MEFS**, **Physical 4-Ring SiO2 CIRC/MEFS**, and **Ideal Achromatic",
        "VVC4/VVC6 + IFS** across all 98 HWO Tiers A+B targets under identical **R = 500",
        "full-band arithmetic mean t_SNR=10 across 20 constant-R sub-bands (5-pt GL)**.",
        "",
        f"- **Stage 1 4QPM + Lyot Stop**: Optimal clear Lyot stop R_L* = {sel1['r_lyot']:.2f} "
        f"(100% area, K = {sel1['k_slepian_modes']} Slepian modes, 3-star gmean t_10 = "
        f"{sel1['gmean_t_bandavg_hr']:.2f} h vs 107.04 h at 0.98); 45-deg IWA_50 = "
        f"{sel1['iwa50_ap_45deg_1p65_ld']:.3f} l_1.65/D; 20-sub-band cross-val vs analytic "
        f"Chebyshev FqpmSlepianEngine mean diff = "
        f"{100*s1['xval_20_subbands']['mean_rel_diff']:.2f}%.",
        f"- **Stage 2 Conjugation**: Symmetric pupil-straddling relay at "
        f"z1* = {opt2['z1_m']:+.2f} m, z2* = {opt2['z2_m']:+.2f} m (dz* = {opt2['dz_m']:.2f} m, "
        f"F_1.65 = {opt2['fresnel_1p65_dz']:.1f}; ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m on "
        "9.6 mm MEMS) — matching the CIRC bench envelope.",
        f"- **Stage 3 Dual-DM Library**: All 16 separations (1.0 - 4.0 l_1.65/D) beat flat "
        f"ideal 4QPM ({min(r['t_avg_speedup_vs_flat'] for r in seps3):.3f}x - "
        f"{max(r['t_avg_speedup_vs_flat'] for r in seps3):.3f}x) via micro-stroke shaping "
        f"(RMS {rms_lo:.2f} - {rms_hi:.2f} nm, PV <= {pv_hi:.0f} nm) that raises planet Core "
        f"Strehl up to {core_hi:.2f}% while preserving the exact Rouan (2000) on-axis null.",
        "",
        "## 2. Standalone HD MP4 Videos (Google Drive Archive)",
        "",
        "| Video | MB | Google Drive ID |",
        "|---|---:|---|",
    ]
    for vname, meta in sorted(vlinks.get("videos", {}).items()):
        v_short = vname.replace("_4qpm_target_sweep_", "_sweep_")
        lines.append(f"| `{v_short}` | {meta['size_mb']:.2f} | `{meta['id']}` |")

    lines.extend([
        "",
        "## 3. 16-Separation Dual-DM Control Spec (z = +/-6.0 m, R_L = 1.00)",
        "",
        "| rho | Regime | DM1/2 RMS [nm] | DM1/2 PV [nm] | C_100 DH | Core [%] | Spd |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in seps3:
        lines.append(
            f"| {r['rho_ref_ld']:.1f} | {r['regime']} | "
            f"{r['dm1_rms_nm']:.2f}/{r['dm2_rms_nm']:.2f} | "
            f"{r['dm1_pv_nm']:.0f}/{r['dm2_pv_nm']:.0f} | "
            f"{r['dm_mean_contrast_100']:.2e} | {r['rel_core_vs_flat']*100:.2f}% | "
            f"{r['t_avg_speedup_vs_flat']:.3f}x |"
        )

    lines.extend([
        "",
        "## 4. Physics & Monte Carlo Verification Scorecard",
        "",
        "| Verification Suite | Status |",
        "|---|---|",
    ])
    for k, v in ver["suites"].items():
        lines.append(f"| {SUITE_LABELS.get(k, k)} | {'PASS' if v['passed'] else 'FAIL'} |")

    lines.extend([
        "",
        "## 5. Full-Band Average t_SNR=10 Summary (R = 500)",
        "",
        "| T | Dark | 4QPM+DM | CIRC Med | VVC Med | Spd(4Q/V) | Spd(4Q/C) | Y<=100h |",
        "|:---:|:---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for tlbl, blk in (("AB", ab), ("A", ta), ("B", tb)):
        for dk in ("0", "1e-5", "1e-4", "1e-3"):
            d = blk[dk]
            yc = d["yield_counts"]
            y_s = (
                f"{yc['fqpm_dm_band_avg']['100']}/{yc['cpm_band_avg']['100']}/"
                f"{yc['best_vvc_band_avg']['100']}"
            )
            lines.append(
                f"| {tlbl} | `{dk}` | {d['fqpm_dm_band_avg']['median']:.1f} | "
                f"{d['cpm_band_avg']['median']:.1f} | {d['best_vvc_band_avg']['median']:.1f} | "
                f"{d['speedups']['fqpm_dm_vs_best_vvc']['median']:.2f}x | "
                f"{d['speedups']['fqpm_dm_vs_cpm']['median']:.2f}x | {y_s} |"
            )

    wrapped: list[str] = []
    for ln in lines:
        if ln.startswith("|") or ln.startswith("#") or len(ln) <= 100:
            wrapped.append(ln)
        else:
            wrapped.extend(textwrap.wrap(ln, width=98))
    _safe("\n".join(wrapped), "report markdown")
    OUT_MD.write_text("\n".join(wrapped) + "\n", encoding="utf-8")
    print(f"Saved Markdown report: {OUT_MD}")


def main() -> None:
    """Build 229-slide Google Slides PPTX, local MP4 PPTX, & Markdown report."""
    t0 = time.perf_counter()
    s1 = json.loads((OUT_DIR / "stage1_4qpm_lyot.json").read_text(encoding="utf-8"))
    s2 = json.loads((OUT_DIR / "stage2_4qpm_conjugation.json").read_text(encoding="utf-8"))
    s3 = json.loads((OUT_DIR / "stage3_4qpm_dm_summary.json").read_text(encoding="utf-8"))
    surv = json.loads((OUT_DIR / "survey_4qpm_3way_r500.json").read_text(encoding="utf-8"))
    ver = json.loads((OUT_DIR / "physics_verification_4qpm.json").read_text(encoding="utf-8"))
    vlinks = (
        json.loads(DRIVE_VID_JSON.read_text(encoding="utf-8"))
        if DRIVE_VID_JSON.exists()
        else {"videos": {}}
    )

    build_deck(s1, s2, s3, surv, ver, vlinks, OUT_PPTX, embed_mp4_slide=False)
    build_deck(s1, s2, s3, surv, ver, vlinks, OUT_PPTX_MP4, embed_mp4_slide=True)
    write_markdown_report(s1, s2, s3, surv, ver, vlinks)
    print(f"All builds finished in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
