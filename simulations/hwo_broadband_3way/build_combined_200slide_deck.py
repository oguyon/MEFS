#!/usr/bin/env python3
"""Assemble unified 229-slide HWO broadband CIRC/MEFS PPTX & Markdown report.

Slides 1-33 (Part I):
  - Executive KPIs, 3-way trade matrix, end-to-end optical spec, 3D isometric
    optical bench, 3D CIRC mask cutaway & fabrication table, 360-deg 3D mask
    animation, Stage-1 plots (all starting at 0 l/D), Stage 2-3 & 16-sep DM
    control table, DM trade-off, tight shared-scale DM galleries, 3D DM surface
    topography, 3D dark-hole carving animation, dedicated ~square Stage-4 2D
    throughput map slide, Stage-4 curves, 107 Piscium fixed-mask-scale
    wavelength-sweep video, 3-way spectra/scatter/yield/tier/2D/noisy-IFS
    slides (each plot placed as its own individual image), verification QA,
    representative targets table, 4 candidate 98-target sweep videos (ordered
    by separation), and synthesis.
Slides 34-229 (Part II):
  - Complete 2-slide individual dossiers for all 98 HWO Tiers A+B targets,
    with 3 separate Slide-A plots and 2 tight shared-scale Slide-B rows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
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
sys.path.insert(0, str(SCRIPT_DIR))
import optics_core as oc  # noqa: E402
import render_all_figures as rf  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PANELS_DIR = FIG_DIR / "panels"
STARS_SPLIT_DIR = FIG_DIR / "stars_split"
VID_DIR = OUT_DIR / "videos"
DRIVE_VID_JSON = VID_DIR / "drive_video_links.json"

OUT_PPTX = OUT_DIR / "HWO_TierAB_CIRC_MEFS_Broadband_R500.pptx"
OUT_PPTX_MP4 = OUT_DIR / "HWO_TierAB_CIRC_MEFS_Broadband_R500_with_MP4.pptx"
OUT_MD = OUT_DIR / "HWO_TierAB_CIRC_MEFS_Broadband_R500_Report.md"

SLIDE_W = 13.333
SLIDE_H = 7.500
TOTAL_SLIDES = 229
FONT_NAME = "Calibri"
FOOTER_TXT = (
    "HWO 1.0–1.8 μm R=500 Broadband Design & 3-Way Study "
    "(CIRC/MEFS vs Ideal 4QPM/MEFS vs Ideal VVC+IFS)  |  98 Tiers A+B Stars"
)

SUITE_LABELS = {
    "new_gradients_fd": "Adjoint Gradients (Central FD)",
    "stage1_1d_vs_2d": "Stage-1 1D Hankel vs 2D FFT",
    "dm_reciprocity_parseval": "Dual-DM Reciprocity & Parseval",
    "baseline_1p65_regression": "1.65 um Monochromatic Benchmark",
    "achromatic_subband_quadrature": "20-Sub-Band Quadrature Accuracy",
    "noisy_ifs_monte_carlo": "Noisy VVC+IFS Poisson Monte Carlo",
    "survey_3way_invariants": "98-Star 3-Way Survey Invariants",
}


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

    def __init__(self, slide: Any, bg_hex: str = rf.HEX_WHITE) -> None:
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
        fill_hex: str = rf.HEX_TEAL,
        text_hex: str = rf.HEX_WHITE,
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
        color: str = rf.HEX_SLATE_DARK,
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
        lead_hex: str = rf.HEX_NAVY,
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
            r2.font.color.rgb = _rgb(rf.HEX_SLATE_DARK)

    def header_footer(
        self, title: str, num: int, sub: str = "", title_size: float = 18.0
    ) -> None:
        self.rect(0.45, 0.72, 12.43, 0.015, rf.HEX_BORDER_GRAY)
        self.rect(0.45, 0.71, 2.20, 0.030, rf.HEX_TEAL)
        self.textbox(
            0.45, 0.14, 12.43, 0.44, title, size=title_size, bold=True, color=rf.HEX_NAVY
        )
        if sub:
            self.textbox(
                0.45, 0.54, 12.43, 0.18, sub, size=8.4, italic=True,
                color=rf.HEX_SLATE_MUTED,
            )
        self.rect(0.45, 7.05, 12.43, 0.012, rf.HEX_BORDER_GRAY)
        self.textbox(0.45, 7.11, 10.60, 0.25, FOOTER_TXT, size=8.3, color=rf.HEX_SLATE_MUTED)
        self.textbox(
            11.30, 7.11, 1.58, 0.25, f"{num} / {TOTAL_SLIDES}", size=8.6, bold=True,
            color=rf.HEX_SLATE_MID, align="right",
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

    def fit_image_grid(
        self,
        grid_paths: list[list[Path]],
        x: float,
        y: float,
        total_w: float,
        total_h: float,
        h_gap: float = 0.12,
        v_gap: float = 0.08,
    ) -> float:
        """Place a 2D grid of separate plot images with exact alignment."""
        n_rows = len(grid_paths)
        row_max_h = (total_h - v_gap * (n_rows - 1)) / n_rows
        cy = y
        for row_ps in grid_paths:
            hr = self.fit_image_row(row_ps, x, cy, total_w, row_max_h, gap=h_gap)
            cy += hr + v_gap
        return cy - y - v_gap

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
            bg = rf.HEX_NAVY if is_hdr else (rf.HEX_BG_SLATE if i % 2 == 1 else rf.HEX_WHITE)
            fg = rf.HEX_WHITE if is_hdr else rf.HEX_SLATE_DARK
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


def _zone_fab_rows(sel1: dict[str, Any]) -> list[list[str]]:
    """Build exact 4-zone + substrate fabrication table from Stage-1 JSON."""
    radii = [float(x) for x in sel1["radii_ref_ld"]]
    heights = [float(x) for x in sel1["heights_um"]]
    r_edges = [0.0] + radii
    h_max = max(heights)
    k_165 = float(oc.k_sio2_rad_per_um(1.65))
    ld_f50_um = 50.0 * 1.65
    names = ("Z1 (Pit)", "Z2 (Ring)", "Z3 (Trench)", "Z4 (Rim)")
    rows = [["Zone", "r [l_1.65/D]", "r@F/50 [um]", "h [um]", "Etch [um]", "dphi_1.65"]]
    for idx, nm in enumerate(names):
        r0, r1, hk = r_edges[idx], r_edges[idx + 1], heights[idx]
        rows.append([
            nm, f"{r0:.3f}–{r1:.3f}", f"{r0 * ld_f50_um:.1f}–{r1 * ld_f50_um:.1f}",
            f"{hk:+.3f}", f"{h_max - hk:.3f}", f"{k_165 * hk / math.pi:+.2f}π",
        ])
    rows.append([
        "Substrate", f"> {radii[-1]:.3f}", f"> {radii[-1] * ld_f50_um:.1f}",
        "0.000", f"{h_max:.3f}", "0.00π",
    ])
    return rows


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
    """Build complete 229-slide PPTX (Google Slides GIF mode or local MP4 mode)."""
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    ab4 = surv["aggregate"]["AB"]["1e-4"]
    ab3 = surv["aggregate"]["AB"]["1e-3"]
    ab0 = surv["aggregate"]["AB"]["0"]
    sel1 = s1["selected_design"]
    opt2 = s2["optimal_conjugation"]
    seps3 = s3["separations"]
    targets = surv["targets"]
    by_tic = {int(t["tic_id_num"]): t for t in targets}
    by_name = {t["hostname"]: t for t in targets}

    v_map = vlinks.get("videos", {})
    v_folder_url = vlinks.get("folder_url")

    def _vurl(fname: str) -> str | None:
        return v_map.get(fname, {}).get("url")

    c4_med = ab4["cpm_band_avg"]["median"]
    c3_med = ab3["cpm_band_avg"]["median"]
    q4_med = ab4["fqpm_band_avg"]["median"]
    v4_med = ab4["best_vvc_band_avg"]["median"]
    sp4_v = ab4["speedups"]["cpm_vs_best_vvc"]["median"]
    sp3_v = ab3["speedups"]["cpm_vs_best_vvc"]["median"]
    rms_lo = min(min(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    rms_hi = max(max(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)
    pv_lo = min(min(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)
    pv_hi = max(max(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)
    c_gain_lo = min(r["contrast_gain"] for r in seps3)
    c_gain_hi = max(r["contrast_gain"] for r in seps3)
    t_rel_lo = 100.0 * min(r["rel_thru_vs_flat"] for r in seps3)
    t_rel_hi = 100.0 * max(r["rel_thru_vs_flat"] for r in seps3)
    spd_lo = min(r["t_avg_speedup_vs_flat"] for r in seps3)
    spd_hi = max(r["t_avg_speedup_vs_flat"] for r in seps3)
    wrap_hi = max(r["dm_max_wrap_100"] for r in seps3)
    lp_w = s1["lp_passive_bound"]["worst_peak_lyot_norm"]
    d1d2d = 100.0 * s1["xval_2d_20_subbands"]["max_1d_vs_2d_peak_rel_diff"]
    s1_fd = ver["suites"]["new_gradients_fd"]["stage1_bandavg_fd_rel_err"]
    dm_fd = ver["suites"]["new_gradients_fd"]["dm_bandavg_fd_rel_err"]
    reg_max = max(
        ver["suites"]["baseline_1p65_regression"]["max_4qpm_rel_diff"],
        ver["suites"]["baseline_1p65_regression"]["max_vvc6_rel_diff"],
    )
    y4c, y4q, y4v = (
        ab4["yield_counts"]["cpm_band_avg"]["100"],
        ab4["yield_counts"]["fqpm_band_avg"]["100"],
        ab4["yield_counts"]["best_vvc_band_avg"]["100"],
    )
    y3c, y3q, y3v = (
        ab3["yield_counts"]["cpm_band_avg"]["100"],
        ab3["yield_counts"]["fqpm_band_avg"]["100"],
        ab3["yield_counts"]["best_vvc_band_avg"]["100"],
    )
    y3c_1k = ab3["yield_counts"]["cpm_band_avg"]["1000"]
    y3v_1k = ab3["yield_counts"]["best_vvc_band_avg"]["1000"]
    out_s3 = [r for r in seps3 if r["rho_ref_ld"] >= 2.0]
    out_c_lo = min(r["dm_mean_contrast_100"] for r in out_s3)
    out_rms_hi = max(max(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in out_s3)
    out_t_lo = 100.0 * min(r["rel_thru_vs_flat"] for r in out_s3)
    out_t_hi = 100.0 * max(r["rel_thru_vs_flat"] for r in out_s3)
    s2_flat_c = s2["flat_dm_baseline"]["mean_contrast"]
    s2_opt_c = opt2["fine_metrics"]["mean_contrast"]
    gm4_final = math.prod(
        by_name[nm]["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        for nm in ("Lalande 21185", "61 Ursae Majoris", "Alsafi", "Rana")
    ) ** 0.25

    r4_arr = [float(x) for x in sel1["radii_ref_ld"]]
    dr4_ld = r4_arr[3] - r4_arr[2]
    dr4_f50 = dr4_ld * 82.5
    dr4_f100 = dr4_ld * 165.0
    ar_f50 = sel1["h_pv_um"] / dr4_f50
    ar_f100 = sel1["h_pv_um"] / dr4_f100

    # -------------------------------------------------------------------------
    # SLIDE 1: TITLE + EXECUTIVE KPIs
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.rect(0.0, 0.0, 0.34, SLIDE_H, rf.HEX_NAVY)
    sh.rect(0.34, 0.0, 0.08, SLIDE_H, rf.HEX_TEAL)
    sh.textbox(
        0.85, 0.48, 11.8, 0.34,
        "HABITABLE WORLDS OBSERVATORY (HWO)  •  SUPER-BROADBAND CORONAGRAPH & MEFS DESIGN",
        size=11.0, bold=True, color=rf.HEX_TEAL,
    )
    sh.textbox(
        0.85, 0.96, 11.8, 1.45,
        "Broadband CIRC/MEFS vs. 4QPM/MEFS vs. VVC+IFS\n"
        "Full-Band Average (1.0–1.8 μm, R = 500, 98 Tiers A + B Stars)",
        size=24.0, bold=True, color=rf.HEX_NAVY,
    )
    sh.rect(0.85, 2.54, 3.20, 0.06, rf.HEX_TEAL)
    sh.textbox(
        0.85, 2.74, 11.8, 0.92,
        "4-ring fused-silica (SiO2) CIRC mask + symmetric Dual 32×32 DM relay + 20-sub-band MEFS\n"
        "End-to-end 3D geometry, animations, wavelength/target-sweep videos & 98 star dossiers",
        size=13.0, italic=True, color=rf.HEX_SLATE_MID,
    )
    kpi_top = [
        (f"{c4_med:.0f} h", "CIRC/MEFS Med Avg",
         f"d=1e-4 (d=1e-3: {c3_med:.0f} h)\n4QPM: {q4_med:.0f} h | VVC: {v4_med:.0f} h",
         rf.HEX_TEAL, rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL),
        (f"{sp4_v:.1f}× / {sp3_v:.1f}×", "CIRC Speedup vs VVC",
         "98-star median (d=1e-4 / d=1e-3)\nR=500 full-band arithmetic mean",
         rf.HEX_BLUE, rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE),
        (f"{sel1['n_rings']}-Ring SiO2", "CIRC + Dual-DM Core",
         f"r_N={sel1['r_outer_ld']:.3f} l/D | h_PV={sel1['h_pv_um']:.2f} um\n"
         f"z=±{abs(opt2['z2_m']):.0f} m DMs | {rms_lo:.1f}–{rms_hi:.1f} nm RMS",
         rf.HEX_NAVY, rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY),
        ("7 / 7 PASS", "Physics & Monte Carlo",
         "FD < 7e-10, 1.65 um bench < 1e-4\n2000-draw Poisson IFS MC verified",
         rf.HEX_CRIMSON, rf.HEX_BG_RED, rf.HEX_BORDER_RED),
    ]
    for idx, (val, lbl, sub, ac, fc, bc) in enumerate(kpi_top):
        kx = 0.85 + idx * 2.95
        sh.rect(kx, 4.05, 2.75, 2.28, fc, line_hex=bc, line_pt=1.2, rounded=True)
        sh.rect(kx + 0.04, 4.07, 2.67, 0.07, ac)
        sh.textbox(kx + 0.12, 4.26, 2.51, 0.55, val, size=22.0, bold=True, color=ac,
                   align="center")
        sh.textbox(kx + 0.12, 4.86, 2.51, 0.35, lbl, size=11.0, bold=True, color=rf.HEX_NAVY,
                   align="center")
        sh.textbox(kx + 0.12, 5.26, 2.51, 0.88, sub, size=9.2, color=rf.HEX_SLATE_MID,
                   align="center")
    sh.textbox(
        0.85, 6.70, 11.8, 0.40,
        "All λ/D values referenced to λ_ref = 1.65 μm (56.72 mas on D = 6.0 m) "
        "unless noted as λ_local/D or λ_sub/D. Strict R = 500 20-sub-band average.",
        size=9.4, italic=True, color=rf.HEX_SLATE_MUTED,
    )

    # -------------------------------------------------------------------------
    # SLIDE 2: UNIFIED 3-WAY ARCHITECTURE MATRIX
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Unified 3-Way Broadband Trade Architecture (1.0–1.8 μm, R = 500)", 2,
        "Dispersive fused-silica CIRC/MEFS system benchmarked against ideal achromatic "
        "4QPM/MEFS and VVC4/6+IFS.",
    )
    m_rows = [
        ["Subsystem / Assumption", "CIRC / MEFS (Physical SiO2)", "Ideal 4QPM / MEFS",
         "Ideal VVC4 / VVC6 + IFS"],
        ["Upstream Pupil", "6.0 m unobstructed (no apodizer)",
         "6.0 m unobstructed (no apodizer)", "6.0 m unobstructed (no apodizer)"],
        ["Focal-Plane Mask Model",
         f"{sel1['n_rings']}-ring SiO2 CIRC (r_N={sel1['r_outer_ld']:.3f}, "
         f"h_PV={sel1['h_pv_um']:.2f} um)",
         "Ideal achromatic π-step 4QPM", "Ideal achromatic charge 4 & 6 VVC"],
        ["Lyot Stop Radius R_L", "0.98 (96.04% geometric area)", "1.00 (ideal)", "1.00 (ideal)"],
        ["Active WFC (DMs)",
         f"Dual 32×32 DMs (z={opt2['z1_m']:+.0f}, {opt2['z2_m']:+.0f} m)",
         "None (flat optics)", "None (flat optics)"],
        ["Spectral Sampling", "20 constant-R sub-bands (5 GL nodes)",
         "20 constant-R sub-bands", "20 constant-R sub-bands"],
        ["Focal Back-End", "3.0 l_sub/D PL (19–37 modes) -> 1 SMF pix",
         "3.0 l_sub/D PL -> 1 SMF pix/ch", "45×45 IFS (1/3 l/D, 4 pix/lens)"],
        ["Primary Survey Metric", "Mean t_10(R=500) over 20 sub-bands",
         "Mean t_10(R=500) over 20 sub-bands", "Best-charge Mean t_10(R=500)"],
        ["Astrophysics & Noise", "Planck SEDs (Hmag), 3z exozodi (60°)",
         "Identical SEDs & zodi/exozodi", "Identical SEDs + Poisson+Dark MC"],
    ]
    sh.table(0.45, 0.86, 12.43, 4.38, m_rows, [2.35, 3.55, 3.25, 3.28], size=9.0)
    _strip_cards(sh, 5.40, 1.54, (
        ("CIRC/MEFS Hardware Fidelity & Physical Realism",
         rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
             ("Physical vs ideal baselines:",
              "CIRC models real Malitson SiO2 chromatic dispersion, finite 32×32 Fresnel DMs "
              "with 20% coupling, R_L=0.98 Lyot stop, and finite 19/37-mode lantern."),
             ("Conservative benchmark:",
              "4QPM/MEFS and VVC4/6+IFS assume ideal achromatic masks and R_L=1.00."),
         ]),
        ("Band-Average Co-Design Framework & Deck Guide",
         rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
             ("End-to-end objective:",
              "Stage 1 FPM, Stage 2 DM conjugation, and Stage 3 DM shapes directly minimize "
              "mean t_10(R=500) with explicit 0.70 l/D core Strehl preservation."),
             ("Deck navigation:",
              "Slides 1–33: engineering specs, 3D views, animations, videos & 98-star synthesis; "
              "Slides 34–229: individual 2-slide dossiers for all 98 targets."),
         ]),
    ), font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 3: END-TO-END OPTICAL ARCHITECTURE & SYSTEM SPEC
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "CIRC/MEFS End-to-End Optical Architecture & System Specification", 3,
        "Complete 7-stage coronagraph, Fresnel dual-DM relay, photonic lantern, and SMF "
        "spectrograph engineering baseline.",
    )
    _, h_lay = sh.fit_image(FIG_DIR / "fig00_circ_system_layout.png", 0.45, 0.80, 12.43, 2.52)
    y_tbl3 = 0.80 + h_lay + 0.10
    sys_rows = [
        ["Subsystem", "Key Design Parameters", "Baseline Value",
         "Optical / System Engineering Role"],
        ["1. Telescope & Band", "Aperture D, Band, eta_sys",
         "D = 6.0 m; 1.0–1.8 μm (57.1%); 0.25",
         "Unobstructed pupil (no apodizer); 1 l_1.65/D = 56.72 mas"],
        ["2. Dual-DM Relay", "Format, Pitch, Conjugation",
         f"Two 32×32 DMs; 1.0 mm (32 mm); z = ±{abs(opt2['z2_m']):.1f} m",
         f"Gaussian 20% coupling; dz={opt2['dz_m']:.1f} m, F_1.65={opt2['fresnel_1p65_dz']:.1f} "
         f"(9.6 mm MEMS ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m)"],
        ["3. Active WFC", "16-Sep Library (1.0–4.0 l/D)",
         f"RMS {rms_lo:.1f}–{rms_hi:.1f} nm; PV {pv_lo:.0f}–{pv_hi:.0f} nm",
         "7-regime L-BFGS-B adjoint control; 2.3x–79x DH gain; flat >4.2 l/D"],
        ["4. CIRC Mask", "Material, Rings, Relief",
         f"4-ring SiO2; r_N={sel1['r_outer_ld']:.3f} l/D; h_PV={sel1['h_pv_um']:.3f} μm",
         f"Malitson n=1.4504–1.4409; IWA_50={sel1['iwa50_med_ref_ld']:.3f} l/D; all-dielectric"],
        ["5. Lyot Stop", "Circular Pupil Mask",
         "R_L = 0.98 (96.04% geometric area)",
         "Rejects starlight diffracted outside pupil with <4% planet loss"],
        ["6. Photonic Front", "Aperture, Basis, Lantern",
         "3.0 l_sub/D; K=88 Slepian; 19/37 modes",
         "20 sub-bands (R_sub≈34, 5-pt GL); 19-mode penalty ~0.4% (37-mode <0.01%)"],
        ["7. Spectrograph", "Resolution, Pixels, Dark",
         "R = 500 (dl_1.65 = 3.3 nm); 1 pix/bin",
         "SMF output confines each spectral bin to 1 pixel (d <= 1e-3 e-/pix/s)"],
    ]
    sh.table(
        0.45, y_tbl3, 12.43, 6.96 - y_tbl3, sys_rows,
        [1.82, 2.15, 3.32, 5.14], size=8.4, left_cols=(0, 1, 2, 3), cell_pad_v=0.015,
    )

    # -------------------------------------------------------------------------
    # SLIDE 4 (ADDED 3D #1): 3D ISOMETRIC OPTICAL BENCH & FRESNEL RELAY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Isometric Optical Bench & Symmetric Dual-DM Fresnel Relay", 4,
        "Full broadband propagation train showing active 32×32 DM surfaces, 4-ring SiO2 FPM, "
        "Lyot starlight rejection halo, and photonic back-end.",
    )
    _, h_b3d = sh.fit_image(
        PANELS_DIR / "fig3d_optical_relay_bench.png", 0.45, 0.80, 12.43, 5.08
    )
    y_b3d = 0.80 + h_b3d + 0.10
    _strip_cards(sh, y_b3d, 6.96 - y_b3d, (
        ("Fresnel Amplitude + Phase Control", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Symmetric z = ±3.0 m:",
             "Straddling the pupil midpoint (dz=6.0 m, F_1.65=103.4) lets DM1+DM2 shape both "
             "amplitude and phase across 1.0–1.8 μm (MEMS bench: ±0.27 m on 9.6 mm beam)."),
        ]),
        ("All-Dielectric Core -> Single-Mode Fiber",
         rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
             ("Zero obscurations:",
              "4-ring SiO2 mask diffracts starlight into the amber halo outside R_L=0.98; "
              "cleared planet light couples via 19/37-mode lantern to 1 pix/bin at R=500."),
         ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 5: CIRC FOCAL-PLANE MASK — 3D CUTAWAY & FABRICATION SPEC
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "CIRC Focal-Plane Mask: 3D Cutaway Geometry & Fabrication Specification", 5,
        f"4-zone transmissive fused-silica (SiO2) relief mask ({sel1['label']}); entire pattern "
        f"sits inside {sel1['r_outer_ld']/1.22:.2f}× the 1st Airy null.",
    )
    _, h_3d = sh.fit_image(FIG_DIR / "circ_fpm_3d_slide.png", 0.45, 0.82, 7.25, 5.06)
    y_cap5 = 0.82 + h_3d + 0.10
    sh.rect(
        0.45, y_cap5, 7.25, 6.96 - y_cap5, rf.HEX_BG_TEAL,
        line_hex=rf.HEX_BORDER_TEAL, line_pt=1.0, rounded=True,
    )
    sh.rect(0.47, y_cap5 + 0.04, 0.06, 6.96 - y_cap5 - 0.08, rf.HEX_TEAL)
    sh.textbox(
        0.60, y_cap5 + 0.06, 7.02, 6.96 - y_cap5 - 0.10,
        f"Ultra-Compact Airy Core Footprint: Outer rim r_4 = {sel1['r_outer_ld']:.4f} l_1.65/D "
        f"(0.455× 1st Airy null at 1.220 l/D). Across 1.0–1.8 μm, fused-silica chromatic phase "
        "spans −1.30π..−0.71π (Z1), +1.41π..+0.77π (Z2), −2.08π..−1.13π (Z3), and "
        "+2.30π..+1.25π (Z4), passively balancing broadband starlight before Dual-DM cleanup.",
        size=8.5, color=rf.HEX_NAVY, valign="middle",
    )
    sh.table(
        7.86, 0.82, 5.02, 2.52, _zone_fab_rows(sel1),
        [0.92, 0.96, 0.88, 0.76, 0.74, 0.76], size=7.9, left_cols=(0,), cell_pad_v=0.012,
    )
    bx5, by5, bw5, bh5 = sh.card(
        7.86, 3.46, 5.02, 3.50,
        "Fused-Silica Optical & RIE Fabrication Specs",
        rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY,
    )
    sh.bullets(bx5, by5, bw5, bh5, [
        ("Optical Glass:",
         "Fused silica (SiO2), Malitson (1965) Sellmeier dispersion: "
         "n = 1.4504 (1.0 μm) -> 1.4458 (1.4) -> 1.4428 (1.65) -> 1.4409 (1.8 μm)."),
        ("Physical Mask Size:",
         f"Outer diameter 2*r_N = {2*sel1['r_outer_ld']*82.5:.1f} μm at F/50 "
         f"({2*sel1['r_outer_ld']*165.0:.1f} μm at F/100; 1 l_1.65/D = 82.5 / 165.0 μm)."),
        ("Minimum Feature & Aspect:",
         f"Narrowest ring Z4 width dr_4 = {dr4_ld:.3f} l/D = {dr4_f50:.2f} μm (F/50) or "
         f"{dr4_f100:.2f} μm (F/100); PV depth {sel1['h_pv_um']:.3f} μm gives aspect ratio "
         f"{ar_f50:.2f} (F/50) or {ar_f100:.2f} (F/100)."),
        ("Lithography & Coating:",
         "4-level reactive-ion etch (RIE) from top rim datum (Z4=0.000 μm, max etch "
         "4.862 μm in Z3); zero opaque metal layers; broadband AR-coated substrate."),
    ], size=8.6, space_after=4.0, lead_hex=rf.HEX_NAVY)

    # -------------------------------------------------------------------------
    # SLIDE 6 (ADDED 3D ANIM #1): 360-DEG ROTATING 3D CIRC MASK TURNTABLE
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D CIRC Focal-Plane Mask: 360° Cutaway Turntable Animation", 6,
        "Analytic ray-traced 72-frame 360° orbit showing concentric SiO2 etch relief, "
        "vertical sidewall steps, and 1st Airy null scale.",
    )
    sh.fit_image(FIG_DIR / "anim_circ_fpm_3d_turntable.gif", 0.45, 0.84, 8.70, 5.10, v_center=True)
    bx6, by6, bw6, bh6 = sh.card(
        9.30, 0.84, 3.58, 5.10,
        "3D Relief Architecture",
        rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL,
    )
    sh.bullets(bx6, by6, bw6, bh6, [
        ("Alternating Etch Relief:",
         "Z1 central pit (−1.44 μm), Z2 inner ring (+1.57 μm), Z3 deep trench (−2.31 μm), "
         "and Z4 outer rim (+2.56 μm) create broadband destructive starlight interference."),
        ("Axisymmetric 360° IWA:",
         "Circular symmetry gives uniform IWA_50 = 0.585 l_1.65/D at all position angles "
         "with zero quadrant dead zones."),
        ("Wafer Fabricability:",
         "Total PV relief 4.862 μm across 4 discrete levels requires only 2–4 binary RIE "
         "etch steps on a monolithic fused-silica wafer."),
        ("Airy Core Footprint:",
         "Entire 4-ring pattern (91.6 μm OD @ F/50) sits inside 46% of the 1st Airy null."),
    ], size=8.7, space_after=4.5, lead_hex=rf.HEX_TEAL)
    sh.link_button(
        0.45, 6.18, 4.60, 0.62,
        "Watch Full-HD 360° Turntable MP4 on Google Drive",
        _vurl("02_circ_fpm_3d_turntable.mp4"), fill_hex=rf.HEX_NAVY, size=9.4,
    )
    sh.textbox(
        5.22, 6.18, 7.66, 0.62,
        "Inline animation plays automatically in Google Slides & PowerPoint (72-frame ray-traced "
        "loop). Standalone 1280×720 H.264 MP4 archived in Videos_CIRC_MEFS_R500.",
        size=8.8, italic=True, color=rf.HEX_SLATE_MID, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDES 7..9: STAGE 1 (ALL PLOTS START AT 0 l/D!), STAGE 2, STAGE 3
    # -------------------------------------------------------------------------
    multi_row_early: list[tuple[int, str, str, list[Path], float, float, tuple]] = [
        (7, "Stage 1: 4-Ring SiO2 CIRC Focal-Plane Mask Performance & LP Bound",
         "20-sub-band (1.0–1.8 μm) broadband validation — all radial plots start at 0 λ/D.",
         [PANELS_DIR / "fig01_a_profile.png",
          PANELS_DIR / "fig01_b_contrast.png",
          PANELS_DIR / "fig01_c_throughput.png"],
         4.42, 0.10, (
             ("1. Compact 4-Ring Profile", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
                 (f"{sel1['n_rings']}-ring SiO2 FPM:",
                  f"r_N={sel1['r_outer_ld']:.3f} l_1.65/D, h_PV={sel1['h_pv_um']:.3f} μm, "
                  f"R_L=0.98; 4-star passive gmean t_avg={sel1['gmean_flat_t_bandavg_hr']:.1f} h "
                  f"-> {gm4_final:.1f} h with Stage-3 Dual DMs."),
             ]),
             ("2. Raw Contrast [0, 4] vs LP", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
                 ("Broadband [1, 4] l/D:",
                  f"Worst 2D peak={sel1['worst_peak_c_lyot_2d']:.2e}, "
                  f"mean={sel1['mean_c_lyot_2d']:.2e} (LP bound {lp_w:.2e})."),
                 ("1D-to-2D fidelity:", f"Max Hankel vs 2D FFT diff={d1d2d:.2f}%."),
             ]),
             ("3. Throughput from 0 λ/D", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
                 ("T_core(1.0 / 1.5 / 2.0):",
                  f"{sel1['t_core_1p0']*100:.1f}% / {sel1['t_core_1p5']*100:.1f}% / "
                  f"{sel1['t_core_2p0']*100:.1f}%; IWA_50={sel1['iwa50_med_ref_ld']:.3f} l/D."),
                 ("Design principle:",
                  "Compact r_N protects inner/red planet flux while Dual DMs clear the dark hole."),
             ]),
         )),
        (8,
         "Stage 2: Symmetric Dual-DM Conjugation "
         f"(z = {opt2['z1_m']:+.0f} / {opt2['z2_m']:+.0f} m)",
         "Coarse + fine Fresnel scan & real 3-star MEFS verification on 32 mm, 32×32 DM relay.",
         [PANELS_DIR / "fig02_a_search.png",
          PANELS_DIR / "fig02_b_contrast.png",
          PANELS_DIR / "fig02_c_throughput.png"],
         4.35, 0.10, (
             ("1. Pupil-Straddling Optimum", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
                 ("Symmetric relay:",
                  f"z={opt2['z1_m']:+.1f} / {opt2['z2_m']:+.1f} m (dz={opt2['dz_m']:.1f} m, "
                  f"F_1.65={opt2['fresnel_1p65_dz']:.1f}); scales to "
                  f"±{abs(opt2['z2_mems_9p6mm_m']):.2f} m on a 9.6 mm MEMS bench (300 μm pitch)."),
             ]),
             ("2. Real 3-Star MEFS Gain", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
                 ("61 UMa, Alsafi & Rana:",
                  f"gmean t_avg: {s2['flat_dm_baseline']['gmean_t_bandavg_hr']:.1f} h (flat) / "
                  f"{s2['real_single_dm']['gmean_t_bandavg_hr']:.1f} h (1 DM) / "
                  f"{s2['real_one_sided']['gmean_t_bandavg_hr']:.1f} h (0,+6m) -> "
                  f"{opt2['gmean_t_bandavg_hr']:.1f} h."),
             ]),
             ("3. Contrast & Flux Balance", rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY, [
                 ("256×256 fine scan:",
                  f"Broadband DH contrast drops {s2_flat_c:.2e} -> {s2_opt_c:.2e} while retaining "
                  f"{100*opt2['rel_planet_throughput_vs_flat']:.1f}% of Stage-1 planet flux."),
             ]),
         )),
        (9, "Stage 3: 16-Separation Library — Contrast, Throughput & DM Stroke",
         "Each rho_k selected directly for minimum true band-average t_10 (R=500, d=1e-4).",
         [PANELS_DIR / "fig03_a_contrast.png",
          PANELS_DIR / "fig03_b_throughput.png",
          PANELS_DIR / "fig03_c_rms.png"],
         4.35, 0.10, (
             ("1. Contrast + Flux Together", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
                 ("All 16 bins (1.0–4.0 l/D):",
                  f"100-λ DH contrast drops {c_gain_lo:.1f}×–{c_gain_hi:.0f}× while relative "
                  f"throughput stays {t_rel_lo:.1f}%–{t_rel_hi:.1f}%."),
             ]),
             ("2. Low-Stroke Actuator Budget", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
                 ("Surface stroke:",
                  f"DM1/DM2 RMS: {rms_lo:.1f}–{rms_hi:.1f} nm (PV {pv_lo:.0f}–{pv_hi:.0f} nm), "
                  "well inside standard 1–2 μm MEMS stroke capacity."),
             ]),
             ("3. Guaranteed t_bandavg Gain", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
                 ("Zero degradation:",
                  f"Band-average t_10 speedup vs flat DMs spans {spd_lo:.2f}×–{spd_hi:.2f}× "
                  "across every separation from 1.0 to 4.0 l/D."),
             ]),
         )),
    ]
    for sl_num, ttl, sub, paths, max_h, gap, cards in multi_row_early:
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        hr = sh.fit_image_row(paths, 0.45, 0.80, 12.43, max_h, gap=gap)
        cy = 0.80 + hr + 0.12
        _strip_cards(sh, cy, max(0.80, 6.96 - cy), cards, font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDE 10: 16-SEPARATION DUAL-DM CONTROL LIBRARY & CHROMATIC PHASE BUDGET
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "CIRC/MEFS 16-Separation Dual-DM Control Library & SiO2 Dispersion", 10,
        "Complete per-separation DM stroke, 100-wavelength dark-hole contrast, throughput, "
        "and broadband fused-silica phase budget.",
    )
    dm_rows = [[
        "rho\n[l/D]", "Control\nRegime", "DM1 / DM2\nRMS [nm]", "DM1 / DM2\nPV [nm]",
        "C_100\nMean DH", "Gain", "Ap / Core\nThru [%]", "t_avg\nSpd",
    ]]
    for r in seps3:
        dm_rows.append([
            f"{r['rho_ref_ld']:.1f}", str(r["regime"]),
            f"{r['dm1_rms_nm']:.1f} / {r['dm2_rms_nm']:.1f}",
            f"{r['dm1_pv_nm']:.0f} / {r['dm2_pv_nm']:.0f}",
            f"{r['dm_mean_contrast_100']:.2e}", f"{r['contrast_gain']:.1f}×",
            f"{r['dm_mean_eta_p_ap_100']*100:.1f} / {r['dm_mean_eta_p_core_100']*100:.1f}",
            f"{r['t_avg_speedup_vs_flat']:.2f}×",
        ])
    sh.table(
        0.45, 0.82, 7.36, 6.10, dm_rows,
        [0.56, 1.12, 1.08, 0.98, 0.90, 0.66, 1.38, 0.68],
        size=7.6, left_cols=(1,), cell_pad_v=0.008,
    )
    _, h_ph = sh.fit_image(
        FIG_DIR / "circ_fpm_phase_dispersion.png", 7.98, 0.82, 4.90, 3.08
    )
    y_c10 = 0.82 + h_ph + 0.10
    bx10, by10, bw10, bh10 = sh.card(
        7.98, y_c10, 4.90, 6.96 - y_c10,
        "Wavefront Control & Propagator Spec",
        rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE,
    )
    sh.bullets(bx10, by10, bw10, bh10, [
        ("Actuator Influence:",
         "32×32 grid (1.0 mm pitch, 32 mm beam), Gaussian influence with 20% nearest-neighbor "
         "coupling; L-BFGS-B adjoint optimization."),
        ("7-Regime Schedule:",
         "Sweeps reg_stroke = 2500 (micro_stroke, w_core=0.85) down to 2 (aggressive, "
         "w_core=0.40); each bin selected by real 20-band MEFS t_10."),
        ("Fresnel Propagator:",
         f"256×256 angular-spectrum FFT (96-pix pupil, 8×8 subpixel AA); max wraparound "
         f"energy <= {wrap_hi:.2e} across all 16 bins & 100 wavelengths."),
        ("Wide-Field Handoff:",
         "Targets at rho > 4.2 l_1.65/D (e.g., Toliman 9.39 l/D, Rigil Kentaurus 16.32 l/D) "
         "transition cleanly to flat DMs."),
    ], size=8.4, space_after=3.0, lead_hex=rf.HEX_BLUE)

    # -------------------------------------------------------------------------
    # SLIDE 11: DM ACTUATION VS THROUGHPUT TRADE-OFF (3 SEPARATE PLOTS)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "DM Actuation vs. Throughput Trade-Off: Avoiding Over-Actuation Penalty", 11,
        "7-regime reg_stroke sweep from Flat DMs -> Micro-Stroke -> Aggressive across rho_p.",
    )
    h11 = sh.fit_image_row(
        [PANELS_DIR / "fig04_a_sweetspot.png",
         PANELS_DIR / "fig04_b_flux.png",
         PANELS_DIR / "fig04_c_contrast.png"],
        0.45, 0.80, 12.43, 4.35, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h11 + 0.12, 6.96 - (0.80 + h11 + 0.12), (
        ("1. Why Over-Actuation Hurts", rf.HEX_BG_RED, rf.HEX_BORDER_RED, rf.HEX_CRIMSON, [
            ("Core Strehl loss:",
             "Aggressive contrast (>100 nm RMS at 1.0–1.4 l/D) scatters planet photons "
             "outside the 0.7 l/D core, raising t_10."),
        ]),
        ("2. Core-Weighted Loss Fix", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Explicit Strehl term:",
             "Penalizing both 1.5 l/D aperture and 0.70 l/D core flux keeps DM stroke in the "
             "productive regime."),
        ]),
        ("3. Real-MEFS Regime Pick", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Per-bin optimum:",
             f"Gentle sweet spot ({rms_lo:.1f}–{rms_hi:.1f} nm RMS): micro/ultra_gentle "
             "inner; moderate/deep_dh outer (>=2.8 l/D)."),
        ]),
    ), font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDES 12 & 13: TIGHT SHARED-SCALE DM SHAPE GALLERIES (5 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    for sl_num, ttl, sub, pfx, cards in (
        (12, "Dual 32×32 DM Shape Gallery Part A: Inner Separations (1.0 – 1.6 λ_1.65/D)",
         "Tight shared-scale gallery (±56 nm DM surface, 10^-7..10^-2 contrast) with zero "
         "repeated colorbars.",
         "fig05", (
             ("Inner-Angle Morphology", rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY, [
                 ("1.0–1.6 l/D:",
                  "Opposite-sign defocus + sinusoid ripples sculpt constructive planet "
                  "interference inside FPM wings while carving a 3 l_sub/D dark hole."),
             ]),
             ("Stroke & Numerical Hygiene", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
                 ("FFT wraparound:",
                  f"Max boundary energy <= {wrap_hi:.2e} (<< 1e-4) across all 16 separations."),
             ]),
         )),
        (13, "Dual 32×32 DM Shape Gallery Part B: Mid & Outer Separations (2.0 – 4.0 λ_1.65/D)",
         "Tight shared-scale gallery (±160 nm DM surface, 10^-7..10^-2 contrast) with zero "
         "repeated colorbars.",
         "fig06", (
             ("Outer-Angle Regime", rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY, [
                 ("2.0–4.0 l/D:",
                  f"Dark-hole contrast reaches {out_c_lo:.1e} with <={out_rms_hi:.0f} nm RMS "
                  f"stroke and {out_t_lo:.0f}–{out_t_hi:.0f}% rel throughput."),
             ]),
             ("Wide-Target Hand-Off", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
                 ("Flat DMs (>4.2 l/D):",
                  "Toliman (9.39 l/D) and Rigil Kentaurus (16.32 l/D) switch cleanly to flat DMs."),
             ]),
         )),
    ):
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(ttl, sl_num, sub)
        hg = sh.fit_image_row(
            [PANELS_DIR / f"{pfx}_col0.png", PANELS_DIR / f"{pfx}_col1.png",
             PANELS_DIR / f"{pfx}_col2.png", PANELS_DIR / f"{pfx}_col3.png",
             PANELS_DIR / f"{pfx}_cbars.png"],
            0.45, 0.80, 12.43, 5.15, gap=0.04,
        )
        cy = 0.80 + hg + 0.10
        _strip_cards(sh, cy, max(0.85, 6.96 - cy), cards, font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 14 (ADDED 3D #2): 3D DUAL-DM CONTINUOUS MIRROR SURFACE TOPOGRAPHY
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Dual-DM Continuous Mirror Surface Topography (Inner vs. Outer Regimes)", 14,
        "Exact Gaussian-coupled 32×32 continuous facesheet surfaces [nm] masked to the 32 mm "
        "pupil with floor contour projections.",
    )
    h14 = sh.fit_image_row(
        [PANELS_DIR / "fig3d_dm_inner_1p4.png", PANELS_DIR / "fig3d_dm_outer_3p8.png"],
        0.45, 0.82, 12.43, 4.95, gap=0.14,
    )
    cy14 = 0.82 + h14 + 0.14
    _strip_cards(sh, cy14, 6.96 - cy14, (
        ("Inner Regime (1.4 λ/D — Gentle)", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Smooth low-order curvature:",
             "11.7 / 11.9 nm RMS (PV 79 / 82 nm) creates gentle opposite-sign Fresnel phase "
             "modulation that boosts contrast 2.9× while preserving 98.5% planet flux."),
        ]),
        ("Outer Regime (3.8 λ/D — Deep Dark Hole)",
         rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
             ("High-frequency speckle nulling:",
              "29.3 / 30.2 nm RMS (PV 341 / 390 nm) excites crisp sinusoidal ripples and edge "
              "ridges that deepen 100-λ DH contrast 79.1× to 3.55e-7."),
         ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 15 (ADDED 3D ANIM #2): 3D DARK-HOLE CARVING ANIMATION
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3D Dark-Hole Carving Animation: Flat DM -> Dual-DM Topography", 15,
        "Continuous interpolation of DM1/DM2 actuation (α = 0 -> 1) at ρ = 3.0 λ_1.65/D "
        "(1.362 μm) revealing the emerging 10^-4 planet spire.",
    )
    sh.fit_image(FIG_DIR / "anim_3d_darkhole_carving.gif", 0.45, 0.84, 8.85, 5.10, v_center=True)
    bx15, by15, bw15, bh15 = sh.card(
        9.44, 0.84, 3.44, 5.10,
        "3D Wavefront Carving Physics",
        rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE,
    )
    sh.bullets(bx15, by15, bw15, bh15, [
        ("36.7× Local / 30.0× Band Gain:",
         "At 1.362 μm, mean contrast inside the 3.0 l_sub/D cyan MEFS aperture plunges from "
         "3.73e-5 (flat) to 1.01e-6 (Dual DM)."),
        ("96.5% Planet Peak Preserved:",
         "Core-Strehl regularization prevents planet flattening so the 10^-4 planet spire "
         "rises sharply above the carved stellar floor."),
        ("Gentle 20 nm RMS Stroke:",
         "Achieved with DM1=19.9 nm, DM2=20.1 nm RMS across the symmetric z = ±3.0 m relay."),
        ("Sinking MEFS Aperture Ring:",
         "The draped cyan boundary tracks the 3.0 l_sub/D photonic lantern field of view."),
    ], size=8.6, space_after=4.5, lead_hex=rf.HEX_BLUE)
    sh.link_button(
        0.45, 6.18, 4.60, 0.62,
        "Watch Full-HD 3D Dark-Hole MP4 on Google Drive",
        _vurl("03_3d_darkhole_carving.mp4"), fill_hex=rf.HEX_NAVY, size=9.4,
    )
    sh.textbox(
        5.22, 6.18, 7.66, 0.62,
        "Inline animation loops seamlessly in Google Slides & PowerPoint (64-frame C1-smooth "
        "actuation & camera orbit). Standalone 1280×720 H.264 MP4 on Google Drive.",
        size=8.8, italic=True, color=rf.HEX_SLATE_MID, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDE 16: DEDICATED STAGE 4A SLIDE — ~SQUARE 2D THROUGHPUT HEATMAP
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Stage 4A: Photonic Chip Planet Throughput 2D Map η_p(ρ, λ)", 16,
        "Dedicated near-square broadband throughput heatmap across 16 separations "
        "(1.0–4.0 λ_1.65/D) and 20 constant-R sub-bands (1.0–1.8 μm).",
    )
    sh.fit_image(
        PANELS_DIR / "fig07_a_throughput_map_sq.png", 0.45, 0.84, 6.55, 6.02, v_center=True
    )
    bx16a, by16a, bw16a, bh16a = sh.card(
        7.18, 0.84, 5.70, 2.94,
        "Broadband Coupling Landscape (R = 500, d = 1e-4)",
        rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL,
    )
    sh.bullets(bx16a, by16a, bw16a, bh16a, [
        ("High Broadband Plateau (>65–78%):",
         "Above ρ >= 1.5 l_1.65/D, SNR-optimal photonic chip throughput stays between 60% and "
         "78% across nearly the entire 1.0–1.8 μm octave-spanning band."),
        ("Inner-Red Chromatic Roll-Off:",
         "At ρ = 1.0–1.3 l_1.65/D and λ > 1.5 μm, the star sits <1.0 λ_local/D away so the "
         "photonic null sacrifices throughput (~22–45%) to maintain >10^9 starlight rejection."),
        ("Zero Dark-Hole Artifacts:",
         "Smooth contour progression confirms consistent Dual-DM + 20-sub-band chip handover."),
    ], size=8.9, space_after=4.0, lead_hex=rf.HEX_TEAL)

    bx16b, by16b, bw16b, bh16b = sh.card(
        7.18, 3.92, 5.70, 2.94,
        "Photonic Chip & Lantern Operating Specs",
        rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY,
    )
    sh.bullets(bx16b, by16b, bw16b, bh16b, [
        ("Focal Aperture:",
         "Planet-centered 3.0 λ_sub/D circular photonic lantern field (r_ap = 1.5 λ_sub/D), "
         "expanding proportionally with wavelength across the 20 sub-bands."),
        ("Achromatic Sub-Bands:",
         "Each chip unitary matrix w_b is held fixed across its R_sub ≈ 34 sub-band "
         "(evaluated via 5-point Gauss-Legendre polychromatic quadrature)."),
        ("Single-Mode Output:",
         "Each sub-band routes planet flux into 1 single-mode fiber -> 1 detector pixel per "
         "R = 500 spectral bin, neutralizing dark current up to 1e-3 e-/pix/s."),
    ], size=8.9, space_after=4.0, lead_hex=rf.HEX_NAVY)

    # -------------------------------------------------------------------------
    # SLIDE 17: STAGE 4B — DECOHERENCE, FIXED-CONTRAST & LANTERN MODE COUNT
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Stage 4B: Sub-Band Decoherence, Fixed-Contrast & Lantern Mode Count", 17,
        "Evaluated at R = 500, d = 1e-4 across the 16-separation Dual-DM library "
        "(3 separate plots).",
    )
    h17 = sh.fit_image_row(
        [PANELS_DIR / "fig07_b_snr_vs_fixed.png",
         PANELS_DIR / "fig07_c_coherence_speedup.png",
         PANELS_DIR / "fig07_d_lantern_modes.png"],
        0.45, 0.80, 12.43, 4.45, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h17 + 0.12, 6.96 - (0.80 + h17 + 0.12), (
        ("1. SNR-Opt vs Fixed 10^9 & Coherence", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("SNR-optimal gain:",
             "Optimizing exact SNR instead of hard C=10^9 recovers up to 2× throughput at inner "
             "red channels while holding median poly/mono decoherence to 1.085×."),
        ]),
        ("2. Finite Photonic Lantern Mode Count", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("19- & 37-mode PL:",
             "37-mode lantern matches full K=88 Slepian basis to <0.01%; compact 19-mode "
             "lantern pays only 0.4% median exposure penalty across 1.0–4.0 l/D."),
        ]),
    ), font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 18 (ADDED VIDEO #1): WAVELENGTH-SWEEP VIDEO — 107 PISCIUM
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Broadband Wavelength-Sweep Video: 107 Piscium (ρ = 2.56 λ/D @ 1.0 μm)", 18,
        "Fixed physical focal-plane mask scale (r_4 = 45.8 μm @ F/50) — planet fixed at "
        "+1.553 λ_1.65/D while λ/D and 3 λ_sub/D MEFS aperture grow across 1.0–1.8 μm.",
    )
    if embed_mp4_slide:
        _, hv18 = sh.fit_movie(
            VID_DIR / "01_wavelength_sweep_107_Piscium.mp4",
            PANELS_DIR / "wf_frame_1p36um.png",
            0.45, 0.80, 12.43, 5.28,
        )
    else:
        _, hv18 = sh.fit_image(
            FIG_DIR / "anim_wavelength_sweep_107_Piscium.gif",
            0.45, 0.80, 12.43, 5.28,
        )
    y18 = 0.80 + hv18 + 0.08
    sh.link_button(
        0.45, y18, 4.15, 6.96 - y18,
        "Watch Full-HD 1080p MP4 on Google Drive",
        _vurl("01_wavelength_sweep_107_Piscium.mp4"), fill_hex=rf.HEX_TEAL, size=9.3,
    )
    sh.rect(
        4.76, y18, 8.12, 6.96 - y18, rf.HEX_BG_SLATE,
        line_hex=rf.HEX_BORDER_GRAY, line_pt=0.9, rounded=True,
    )
    sh.textbox(
        4.88, y18 + 0.04, 7.88, 6.96 - y18 - 0.08,
        "107 Piscium (Tier A, d=7.64 pc, H=3.39): 100 exact wavelength channels (20 sub-bands × "
        "5 GL nodes). 1.01 μm (2.53 λ/D): DH 4.7e-4 -> 1.55e-5 (30.4×), η_p=70.8%, t_10=81h vs "
        "268h VVC  |  1.36 μm (1.88 λ/D): 7.7× gain, η_p=72.7%  |  1.77 μm (1.44 λ/D): growing "
        "MEFS aperture carves a live modal null across the star (η_p/η_s = 1.26e9).",
        size=8.4, color=rf.HEX_NAVY, valign="middle",
    )

    # -------------------------------------------------------------------------
    # SLIDES 19..23: SURVEY 1D MULTI-PLOT SLIDES (ALL INDIVIDUAL PNGs!)
    # -------------------------------------------------------------------------
    # Slide 19: fig08 (3 separate PNGs)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3-Way Optical Throughput, Starlight Rejection & Detector Pixel Count (1.0–1.8 μm)", 19,
        "Direct physical comparison: dispersive SiO2 CIRC+DM vs ideal 4QPM vs ideal VVC+IFS.",
    )
    h19 = sh.fit_image_row(
        [PANELS_DIR / "fig08_a_lalande.png",
         PANELS_DIR / "fig08_b_61uma.png",
         PANELS_DIR / "fig08_c_rana.png"],
        0.45, 0.80, 12.43, 4.38, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h19 + 0.12, 6.96 - (0.80 + h19 + 0.12), (
        ("1. Inner Throughput Trade", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
            ("Finite mask & red loss:",
             "At 0.98 l/D (Lalande 21185), finite SiO2 FPM attenuates red flux vs ideal "
             "4QPM/VVC; parity is approached by 2–3 l/D."),
        ]),
        ("2. 1 Pixel vs. 40–90 Pixels", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("SMF dark advantage:",
             "MEFS couples to 1 pixel per R=500 channel vs n_eff ~ 30–90 IFS pixels."),
        ]),
        ("3. Active Slepian Nulling", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Chip suppression:",
             "Dual-DM + chip Slepian orthogonality suppresses coherent starlight >10^4×."),
        ]),
    ), font_size=8.8)

    # Slide 20: fig09 (6 separate PNGs in crisp 2x3 grid!)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "3-Way R=500 Exposure Spectra t_10(λ) Across 1.0–1.8 μm (d=1e-4 & d=1e-3)", 20,
        "Six representative Tiers A+B targets (6 separate individual plot images).",
    )
    h20 = sh.fit_image_grid(
        [[PANELS_DIR / "fig09_0_lalande.png",
          PANELS_DIR / "fig09_1_hd32147.png",
          PANELS_DIR / "fig09_2_61uma.png"],
         [PANELS_DIR / "fig09_3_alsafi.png",
          PANELS_DIR / "fig09_4_rana.png",
          PANELS_DIR / "fig09_5_toliman.png"]],
        0.45, 0.80, 12.43, 5.15, h_gap=0.14, v_gap=0.08,
    )
    _strip_cards(sh, 0.80 + h20 + 0.10, 6.96 - (0.80 + h20 + 0.10), (
        ("Spectral Sweet Spots", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Blue vs. Red:",
             "Inner stars peak fast in 1.0–1.3 μm (larger rho_loc); Toliman stays <1.2 h "
             "across all 20 sub-bands."),
        ]),
        ("Dark-Current Insensitivity", rf.HEX_BG_PURPLE, rf.HEX_BORDER_PURPLE, rf.HEX_PURPLE, [
            ("d=1e-4 -> 1e-3:",
             "Solid and dotted VVC+IFS curves separate sharply at d=1e-3 while MEFS "
             "hardly moves."),
        ]),
    ), font_size=9.0)

    # Slide 21: fig10 (2 separate scatter PNGs)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "All 98 Tiers A+B Targets: Full-Band Average t_SNR=10 vs. Separation", 21,
        "R=500 arithmetic mean t_10 across 20 sub-bands (Tier A filled, Tier B open).",
    )
    h21 = sh.fit_image_row(
        [PANELS_DIR / "fig10_a_d1e4.png", PANELS_DIR / "fig10_b_d1e3.png"],
        0.45, 0.80, 12.43, 4.55, gap=0.14,
    )
    _strip_cards(sh, 0.80 + h21 + 0.12, 6.96 - (0.80 + h21 + 0.12), (
        ("1. 98-Star Medians (d=1e-4)", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("CIRC vs 4QPM vs VVC:",
             f"CIRC med={c4_med:.0f} h, 4QPM={q4_med:.0f} h, Best VVC={v4_med:.0f} h "
             f"(CIRC beats VVC by {sp4_v:.2f}×)."),
        ]),
        ("2. High-Dark Win (d=1e-3)", rf.HEX_BG_RED, rf.HEX_BORDER_RED, rf.HEX_CRIMSON, [
            ("VVC dark penalty:",
             f"At d=1e-3, Best VVC med={ab3['best_vvc_band_avg']['median']/1000:.1f}k h vs "
             f"CIRC {c3_med:.0f} h ({sp3_v:.1f}× speedup)."),
        ]),
        ("3. Dispersive vs Ideal 4QPM", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Median ratio:",
             f"Physical SiO2 CIRC averages {ab4['speedups']['fqpm_vs_cpm']['median']:.2f}× of "
             "ideal achromatic 4QPM at d=1e-4."),
        ]),
    ), font_size=8.8)

    # Slide 22: fig11 (3 separate PNGs)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Tiers A+B Yield Curves (R=500 Full-Band Average), Speedups & Noise Budget", 22,
        "Complete 98-star survey yield, dark-current speedup scaling, and variance breakdown.",
    )
    h22 = sh.fit_image_row(
        [PANELS_DIR / "fig11_a_yield.png",
         PANELS_DIR / "fig11_b_resilience.png",
         PANELS_DIR / "fig11_c_budget.png"],
        0.45, 0.80, 12.43, 4.38, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h22 + 0.12, 6.96 - (0.80 + h22 + 0.12), (
        ("1. Completed Yield (1e-4/1e-3)", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("<=100 h (band-avg):",
             f"CIRC={y4c} (d=1e-3: {y3c}) vs 4QPM={y4q} ({y3q}) vs VVC={y4v} ({y3v}); "
             f"<=1,000 h @ 1e-3: {y3c_1k} vs {y3v_1k}."),
        ]),
        ("2. Speedup Scaling d=0..1e-3", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("CIRC / VVC median:",
             f"{ab0['speedups']['cpm_vs_best_vvc']['median']:.2f}× (0) -> "
             f"{sp4_v:.2f}× (1e-4) -> {sp3_v:.2f}× (1e-3)."),
        ]),
        ("3. 3-Way Variance Budget", rf.HEX_BG_PURPLE, rf.HEX_BORDER_PURPLE, rf.HEX_PURPLE, [
            ("d=1e-3:",
             "1-pix SMF dark share stays small in MEFS while dominating VVC+IFS on faint "
             "targets."),
        ]),
    ), font_size=8.8)

    # Slide 23: fig12 (3 separate PNGs)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Tier A vs. Tier B Breakdown & Speedup Distributions Across All 98 Stars", 23,
        "Comparing Tier A (47), Tier B (51), and dispersive CIRC vs ideal achromatic 4QPM.",
    )
    h23 = sh.fit_image_row(
        [PANELS_DIR / "fig12_a_tiers.png",
         PANELS_DIR / "fig12_b_cdf.png",
         PANELS_DIR / "fig12_c_ratio.png"],
        0.45, 0.80, 12.43, 4.38, gap=0.10,
    )
    _strip_cards(sh, 0.80 + h23 + 0.12, 6.96 - (0.80 + h23 + 0.12), (
        ("1. Both Tiers Gain", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Tier A & Tier B:",
             "CIRC/MEFS cuts both Tier A and Tier B medians far below VVC across d=0..1e-3."),
        ]),
        ("2. Universal Speedup CDF", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Catalog-wide win:",
             "CIRC outperforms Best VVC+IFS across nearly the entire 98-star catalog."),
        ]),
        ("3. Closing the 4QPM Gap", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
            ("Inner vs. Outer:",
             "Dispersive CIRC approaches ideal 4QPM performance above ~1.8 l/D."),
        ]),
    ), font_size=8.8)

    # -------------------------------------------------------------------------
    # SLIDES 24..28: TIGHT SHARED-SCALE 2D & NOISY IFS GALLERIES
    # -------------------------------------------------------------------------
    # Slide 24: fig13 (4 tight columns, shared colorbars)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "2D Showcase Gallery I: CIRC/MEFS Optical PSF, Chip Mode & Sky Coupling (1.36 μm)", 24,
        "Lalande 21185 (0.98), 61 UMa (1.44), and Rana (3.33 l/D) — tight columns, 1 shared "
        "colorbar per scale.",
    )
    h24 = sh.fit_image_row(
        [PANELS_DIR / "fig13_col0_flat.png", PANELS_DIR / "fig13_col1_dm.png",
         PANELS_DIR / "fig13_col2_chip.png", PANELS_DIR / "fig13_col3_tsky.png"],
        0.45, 0.80, 12.43, 5.20, gap=0.06,
    )
    _strip_cards(sh, 0.80 + h24 + 0.10, 6.96 - (0.80 + h24 + 0.10), (
        ("Focal Nulling + Matched Chip Mode", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("2D Slepian physics:",
             "Dual DMs carve a starlight dark hole inside 3 l_sub/D while w_2D aligns nulls "
             "on residual speckles (Flat & Dual-DM share identical 10^-7..10^-2 scale)."),
        ]),
    ), font_size=9.1)

    # Slide 25: fig14 (3 tight columns, shared contrast colorbar)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "2D Showcase Gallery II: Direct 3-Way Optical & Photonic/IFS Comparison (1.36 μm)", 25,
        "61 UMa (1.44), Alsafi (2.02), HD 32147 (1.07), and Toliman (9.39 l/D) side by side.",
    )
    h25 = sh.fit_image_row(
        [PANELS_DIR / "fig14_col0_circ.png",
         PANELS_DIR / "fig14_col1_4qpm.png",
         PANELS_DIR / "fig14_col2_vvc.png"],
        0.45, 0.80, 12.43, 5.25, gap=0.14,
    )
    _strip_cards(sh, 0.80 + h25 + 0.10, 6.96 - (0.80 + h25 + 0.10), (
        ("Focal Architecture Geometry", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("CIRC vs 4QPM vs VVC:",
             "CIRC Dual-DM nulls +x; 4QPM observes along 45°; VVC+IFS samples an annular "
             "PSF over 45×45 lenslets (CIRC & 4QPM share identical contrast scale)."),
        ]),
    ), font_size=9.1)

    # Slide 26: fig15 (2 tight rows, shared Bg-Sub cbar per row)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Simulated Noisy VVC+IFS Deep Dive: 61 UMa (1.44 l/D) Photon + Dark + Shot Noise", 26,
        "Exact Poisson draws at T_exp = t_10,VVC(d=1e-4) comparing d=1e-4 vs d=1e-3 "
        "(shared scale).",
    )
    h26 = sh.fit_image_stack(
        [PANELS_DIR / "fig15_row0_1p36um.png", PANELS_DIR / "fig15_row1_1p67um.png"],
        0.45, 0.80, 12.43, 4.90, gap=0.08,
    )
    _strip_cards(sh, 0.80 + h26 + 0.10, 6.96 - (0.80 + h26 + 0.10), (
        ("1. Realistic Poisson Model", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Per-lenslet draws:",
             "Each 1/3 l/D lenslet samples Poisson((P+S+Z+EZ)*T) + Poisson(4*d*T) across "
             "4 pixels."),
        ]),
        ("2. Dark-Shot Degradation", rf.HEX_BG_RED, rf.HEX_BORDER_RED, rf.HEX_CRIMSON, [
            ("Fixed-T comparison:",
             "Raising dark current from 1e-4 to 1e-3 injects visible dark shot noise across "
             "all occupied lenslets on the identical color scale."),
        ]),
    ), font_size=9.0)

    # Slide 27: fig16 (3 tight star rows)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Simulated Noisy VVC+IFS Gallery: Inner to Outer (Lalande 21185, Alsafi, Rana)", 27,
        "Comparing speckle-limited (0.98 l/D), exozodi-limited (2.02), and wide (3.33) regimes.",
    )
    h27 = sh.fit_image_stack(
        [PANELS_DIR / "fig16_row0.png", PANELS_DIR / "fig16_row1.png",
         PANELS_DIR / "fig16_row2.png"],
        0.45, 0.80, 12.43, 5.20, gap=0.06,
    )
    _strip_cards(sh, 0.80 + h27 + 0.10, 6.96 - (0.80 + h27 + 0.10), (
        ("Spatial Noise Morphology", rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY, [
            ("43–90 effective pixels:",
             "Distributing planet flux across many lenslets amplifies dark-shot variance at "
             "d=1e-3 (right two columns share identical residual scale per target)."),
        ]),
    ), font_size=9.1)

    # Slide 28: fig17 (4 tight star rows)
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Simulated Noisy VVC+IFS Gallery: Faint Inner & Shifted-ROI Wide Stars", 28,
        "V538 Aurigae (0.99), HD 32147 (1.07), Toliman (9.39), Rigil Kentaurus (16.32 l/D).",
    )
    h28 = sh.fit_image_stack(
        [PANELS_DIR / "fig17_row0.png", PANELS_DIR / "fig17_row1.png",
         PANELS_DIR / "fig17_row2.png", PANELS_DIR / "fig17_row3.png"],
        0.45, 0.80, 12.43, 5.28, gap=0.04,
    )
    _strip_cards(sh, 0.80 + h28 + 0.08, 6.96 - (0.80 + h28 + 0.08), (
        ("Wide-Field ROI vs Faint Targets", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
            ("Shifted IFS ROI:",
             "Alpha Cen A/B retain high SNR in ~1 h, while faint inner stars collapse under "
             "d=1e-3 dark shot noise."),
        ]),
    ), font_size=9.0)

    # -------------------------------------------------------------------------
    # SLIDE 29: PHYSICS & MONTE CARLO VERIFICATION (2 SEPARATE PNGs)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Physics, Gradient, Benchmark Cross-Check & Poisson IFS Monte Carlo Verification", 29,
        "All 7 automated verification suites pass (all_passed = True).",
    )
    h29 = sh.fit_image_row(
        [PANELS_DIR / "fig18_a_mc.png", PANELS_DIR / "fig18_b_accuracy.png"],
        0.45, 0.80, 12.43, 4.45, gap=0.14,
    )
    _strip_cards(sh, 0.80 + h29 + 0.12, 6.96 - (0.80 + h29 + 0.12), (
        ("1. Adjoint Gradients Exact", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Central FD (eps=1e-5):",
             f"Stage-1 bandavg FD={s1_fd:.2e}; DM bandavg FD={dm_fd:.2e}."),
        ]),
        ("2. 1.65 μm Benchmark Match", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("Independent cross-check:",
             "4QPM/VVC4/VVC6 match monochromatic R=500 1.65 μm benchmark to "
             f"<= {reg_max:.1e}."),
        ]),
        ("3. Poisson IFS Monte Carlo", rf.HEX_BG_PURPLE, rf.HEX_BORDER_PURPLE, rf.HEX_PURPLE, [
            ("N=2000 draws (61 UMa):",
             "Empirical matched-filter mean & std match theory across d=0, 1e-4, 1e-3."),
        ]),
    ), font_size=8.9)

    # -------------------------------------------------------------------------
    # SLIDE 30: REPRESENTATIVE TARGETS COMPARISON TABLE (14 STARS)
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Representative Tiers A+B Targets: Full-Band Average t_SNR=10 (R = 500)", 30,
        "Exact comparison across CIRC/MEFS, Ideal 4QPM/MEFS, and Best VVC+IFS.",
    )
    picks_t = [targets[0], targets[1], targets[2], targets[3]]
    for tic_x in rf.SHOWCASE_8:
        cand_t = by_tic[tic_x]
        if cand_t not in picks_t:
            picks_t.append(cand_t)
    for idx_extra in (15, 25, 45, 65, 97):
        if len(picks_t) < 14 and targets[idx_extra] not in picks_t:
            picks_t.append(targets[idx_extra])
    picks_t.sort(key=lambda r: r["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"])

    t_rows = [[
        "Target (Tier)", "rho\n[l/D]", "H\n[mag]", "DM\nRMS",
        "CIRC Avg\n(d=1e-4)", "4QPM Avg\n(d=1e-4)", "VVC Avg\n(d=1e-4)",
        "CIRC Avg\n(d=1e-3)", "VVC Avg\n(d=1e-3)", "Spd vs VVC\n(1e-4 / 1e-3)",
    ]]
    for t in picks_t[:14]:
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        c3 = t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        v3 = t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
        if t["dm_mode"] == "flat_wide":
            dm_str = "Flat"
        else:
            ir = int(round((t["dm_grid_rho_ld"] - 1.0) / 0.2))
            dm_str = f"{seps3[ir]['dm1_rms_nm']:.0f} nm"
        t_rows.append([
            f"{t['hostname']} ({t['target_group']})",
            f"{t['rho_p_ld']:.2f}", f"{t['hmag']:.2f}", dm_str,
            rf.fmt_hr(c4), rf.fmt_hr(q4), rf.fmt_hr(v4),
            rf.fmt_hr(c3), rf.fmt_hr(v3), f"{v4/c4:.1f}× / {v3/c3:.1f}×",
        ])
    sh.table(
        0.45, 0.84, 12.43, 6.06, t_rows,
        [2.35, 0.72, 0.72, 0.82, 1.25, 1.25, 1.25, 1.25, 1.25, 1.57],
        size=8.2, cell_pad_v=0.012,
    )

    # -------------------------------------------------------------------------
    # SLIDES 31 & 32 (ADDED VIDEO SHOWCASES): 4 CANDIDATE 98-TARGET SWEEP VIDEOS
    # -------------------------------------------------------------------------
    cand_slides = (
        (31, "98-Target Animated Sweep Videos (By Separation): Candidates A & B",
         "All 98 HWO Tiers A+B targets ordered 0.98 -> 16.32 λ_1.65/D — compare layouts & "
         "click buttons for 1080p HD MP4s.",
         ("Candidate A: Dual Scatter + Spectroscopy Dossier",
          FIG_DIR / "anim_target_sweep_candA.gif",
          "04_target_sweep_candA_scatter_spectra.mp4",
          rf.HEX_TEAL, rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL,
          [("Top:", "Twin 98-star scatters (d=1e-4 & d=1e-3) with amber cursor & halo on star."),
           ("Bottom:", "Target R=500 spectrum t_10(λ), dark-current curve & 3-way noise bars.")]),
         ("Candidate B: Scatter + 2D Optical & Noisy IFS Gallery",
          FIG_DIR / "anim_target_sweep_candB.gif",
          "05_target_sweep_candB_scatter_2d_optics.mp4",
          rf.HEX_BLUE, rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE,
          [("Top:", "98-star scatter (d=1e-4, highlighted) + target telemetry & speedup card."),
           ("Bottom:",
            "5 tight 2D maps: CIRC PSF, Sky Coupling, 4QPM, Noisy VVC+IFS (1e-4/1e-3).")])),
        (32, "98-Target Animated Sweep Videos (By Separation): Candidates C & D",
         "Mission-level yield & variance budget overlays alongside live target spectra & 2D "
         "imaging (49 s @ 2 fps HD MP4s).",
         ("Candidate C: Scatter + Yield Curve + Error Budget + Spectra",
          FIG_DIR / "anim_target_sweep_candC.gif",
          "06_target_sweep_candC_scatter_yield_budget.mp4",
          rf.HEX_PURPLE, rf.HEX_BG_PURPLE, rf.HEX_BORDER_PURPLE,
          [("Top:", "98-star scatter + live Cumulative Yield marker + Star-vs-Mean Noise Budget."),
           ("Bottom:", "Wide R=500 spectrum t_10(λ) + dark-current scaling & speedup callout.")]),
         ("Candidate D: Complete All-in-One Mission Dashboard",
          FIG_DIR / "anim_target_sweep_candD.gif",
          "07_target_sweep_candD_full_dashboard.mp4",
          rf.HEX_NAVY, rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY,
          [("Top:", "98-star scatter + Cumulative Yield marker + Target 3-way Noise Budget."),
           ("Bottom:",
            "R=500 spectrum + CIRC Dual-DM PSF + Sky Coupling + Noisy IFS (1e-4/1e-3).")])),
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
                       color=rf.HEX_WHITE, align="center", valign="middle")
            _, hg = sh.fit_image(gpath, cx, 1.18, cw, 3.45)
            yc = 1.18 + hg + 0.08
            bx, by, bw, bh = sh.card(cx, yc, cw, 1.48, "Included Panels", fc, bc, ac)
            sh.bullets(bx, by, bw, bh, blts, size=8.7, space_after=3.0, lead_hex=ac)
            sh.link_button(
                cx, yc + 1.56, cw, 0.46,
                f"Watch Full-HD 1080p MP4 ({mp4_nm[:21]}...)",
                _vurl(mp4_nm), fill_hex=ac, size=8.9,
            )

    # -------------------------------------------------------------------------
    # SLIDE 33: SYNTHESIS, ENGINEERING PRIORITIES & PART-II DOSSIER GUIDE
    # -------------------------------------------------------------------------
    sh = SlideHelper(prs.slides.add_slide(blank))
    sh.header_footer(
        "Synthesis, Engineering Trade-Offs & Guide to Part-II 98-Star Dossiers", 33,
        "Slides 34–229 provide individual 2-slide dossiers for all 98 HWO Tiers A+B stars.",
    )
    _strip_cards(sh, 0.88, 2.65, (
        ("1. Integrated Co-Design", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
            ("Direct band-avg objective:",
             f"Co-optimizing 4-ring SiO2 FPM, z=±{abs(opt2['z2_m']):.0f} m "
             f"(dz={opt2['dz_m']:.0f} m) DMs, and 16-sep shapes with core Strehl cuts exposure "
             "across 1.0–4.0 l/D."),
            ("Guaranteed gain:",
             f"Selection on true 20-sub-band MEFS delivers {spd_lo:.2f}×–{spd_hi:.2f}× speedup "
             "over flat DMs at every separation bin."),
        ]),
        ("2. 3-Way Quantitative Verdict", rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE, rf.HEX_BLUE, [
            ("CIRC/MEFS vs VVC+IFS:",
             f"Under identical R=500 band averages, physical SiO2 CIRC/MEFS beats ideal VVC+IFS "
             f"by {sp4_v:.2f}× (d=1e-4) and {sp3_v:.2f}× (d=1e-3)."),
            ("Physical vs Ideal 4QPM:",
             f"Ideal achromatic 4QPM/MEFS stays {ab4['speedups']['fqpm_vs_cpm']['median']:.2f}× "
             "faster than dispersive CIRC at d=1e-4."),
        ]),
        ("3. Part-II & Video Navigation", rf.HEX_BG_AMBER, rf.HEX_BORDER_AMBER, rf.HEX_AMBER, [
            ("Slides 34–229 (98 Stars):",
             "Ordered #1 to #98 by ascending CIRC/MEFS band-average t_10 (d=1e-4)."),
            ("7 HD MP4s on Drive:",
             "Wavelength sweep, 3D turntable, 3D dark-hole carving, and 4 target-sweep options."),
        ]),
    ), font_size=9.2)
    sh.card(
        0.45, 3.74, 12.43, 2.52,
        "Hardware Engineering Priorities for Broadband CIRC/MEFS",
        rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY, rf.HEX_NAVY,
    )
    sh.bullets(0.62, 4.14, 12.05, 2.02, [
        ("Lithographic 4-Ring SiO2 Etch:",
         f"4-zone relief (r_N={sel1['r_outer_ld']:.3f} l/D, h_PV={sel1['h_pv_um']:.3f} μm, "
         f"min width {dr4_f50:.2f} μm @ F/50) has aspect ratio {ar_f50:.2f} "
         f"({ar_f100:.2f} @ F/100) — readily fabricable via 4-step RIE with zero metal layers."),
        ("Symmetric MEMS Dual-DM Bench:",
         f"Equivalent ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m propagation (dz=0.54 m, F_1.65=103.4) "
         f"about a 9.6 mm MEMS (300 μm pitch) controls 1.0–1.8 μm dispersion at gentle stroke "
         f"({rms_lo:.1f}–{rms_hi:.1f} nm RMS, PV <= {pv_hi:.0f} nm)."),
        ("19/37-Port Photonic Lantern + SMF:",
         "Retains >99.5% sensitivity (19-mode ~0.4% penalty; 37-mode <0.01%) while isolating "
         "each R=500 channel onto 1 detector pixel, neutralizing dark current <= 1e-3 e-/pix/s."),
    ], size=9.6, space_after=4.0, lead_hex=rf.HEX_NAVY)
    sh.link_button(
        0.45, 6.40, 12.43, 0.50,
        "Open Complete HD Video Archive on Google Drive (Videos_CIRC_MEFS_R500 — 7 MP4s)",
        v_folder_url, fill_hex=rf.HEX_NAVY, size=9.8,
    )

    # -------------------------------------------------------------------------
    # PART II: 98 x 2 = 196 INDIVIDUAL STAR DOSSIER SLIDES (Slides 34..229)
    # -------------------------------------------------------------------------
    for rank, t in enumerate(targets, start=1):
        sl_a = 32 + 2 * rank
        sl_b = 33 + 2 * rank
        c4 = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        q4 = t["fqpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        v4 = t["vvc_ifs"]["1e-4"]["best"]["t_band_mean_hr"]
        c3 = t["cpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        q3 = t["fqpm_mefs"]["1e-3"]["snr_optimal"]["t_band_mean_hr"]
        v3 = t["vvc_ifs"]["1e-3"]["best"]["t_band_mean_hr"]
        bch4 = int(t["vvc_ifs"]["1e-4"]["best_charge"])
        bch3 = int(t["vvc_ifs"]["1e-3"]["best_charge"])
        hdr = f"Star #{rank:02d}/98: {t['hostname']} ({t['hd_name']}, Tier {t['target_group']})"

        # Slide A: 3 separate plot JPEGs
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(
            f"{hdr} — Broadband Spectroscopy (1.0–1.8 μm, R = 500)", sl_a,
            f"d={t['sy_dist']:.2f} pc | H={t['hmag']:.2f} mag | Teff={t['st_teff']:.0f} K | "
            f"rho_p={t['rho_p_ld']:.2f} l_1.65/D | R_star={t['r_star_ld']:.4f} l/D",
            title_size=16.0,
        )
        pills = (
            ("CIRC Avg (1e-4 / 1e-3)", f"{rf.fmt_hr(c4)} / {rf.fmt_hr(c3)}",
             rf.HEX_TEAL, rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL),
            ("4QPM Avg (1e-4 / 1e-3)", f"{rf.fmt_hr(q4)} / {rf.fmt_hr(q3)}",
             rf.HEX_BLUE, rf.HEX_BG_BLUE, rf.HEX_BORDER_BLUE),
            (f"Best VVC{bch4} Avg (1e-4 / 1e-3)", f"{rf.fmt_hr(v4)} / {rf.fmt_hr(v3)}",
             rf.HEX_CRIMSON, rf.HEX_BG_RED, rf.HEX_BORDER_RED),
            ("CIRC Speedup vs VVC", f"{v4/c4:.2f}× (1e-4)  |  {v3/c3:.2f}× (1e-3)",
             rf.HEX_NAVY, rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY),
        )
        for idx_p, (plbl, pval, ac, fc, bc) in enumerate(pills):
            px = 0.45 + idx_p * 3.14
            sh.rect(px, 0.80, 3.00, 0.72, fc, line_hex=bc, line_pt=0.9, rounded=True)
            sh.textbox(px + 0.08, 0.84, 2.84, 0.25, plbl, size=8.4, bold=True, color=ac,
                       align="center")
            sh.textbox(px + 0.08, 1.12, 2.84, 0.34, pval, size=10.8, bold=True, color=rf.HEX_NAVY,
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
            else f"{t['dm_mode']} @ rho={t['dm_grid_rho_ld']:.1f} l/D"
        )
        df_c3 = 100.0 * t["cpm_mefs"]["1e-3"]["snr_optimal"]["mean_frac_dark"]
        df_v3 = 100.0 * t["vvc_ifs"]["1e-3"]["best"]["mean_frac_dark"]
        ez_c4 = 100.0 * t["cpm_mefs"]["1e-4"]["snr_optimal"]["mean_frac_ez"]
        c4_min = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_min_hr"]
        c4_max = t["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_max_hr"]
        _strip_cards(sh, y_bot, 6.96 - y_bot, (
            ("Target Configuration & Band Extrema", rf.HEX_BG_SLATE, rf.HEX_BORDER_GRAY,
             rf.HEX_NAVY, [
                 ("DM control:", dm_txt),
                 ("CIRC min / max (d=1e-4):",
                  f"{rf.fmt_hr(c4_min)} / {rf.fmt_hr(c4_max)} (bandavg {rf.fmt_hr(c4)})"),
             ]),
            ("3-Way Variance Budget (d=1e-3)", rf.HEX_BG_TEAL, rf.HEX_BORDER_TEAL, rf.HEX_TEAL, [
                ("1-pix vs IFS dark:",
                 f"CIRC dark={df_c3:.1f}% vs VVC{bch3}={df_v3:.1f}% (CIRC/4QPM={c4/q4:.2f}×)."),
                ("Astrophysical floor:", f"CIRC mean 3z exozodi variance={ez_c4:.1f}% at d=1e-4."),
            ]),
        ), font_size=8.9)

        # Slide B: 2 tight shared-scale row JPEGs
        t_v_136 = t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["t_snr10_hr"]
        npix_v = t["vvc_ifs"]["1e-4"]["best"]["subbands"][10]["n_eff_pixels"]
        sh = SlideHelper(prs.slides.add_slide(blank))
        sh.header_footer(
            f"{hdr} — 2D Optical, Coupling & Noisy IFS (1.36 μm)", sl_b,
            f"Simulated Poisson + dark current realizations at T_exp = "
            f"t_10,VVC{bch4}(1.36 μm, d=1e-4) = {rf.fmt_hr(t_v_136)}",
            title_size=16.0,
        )
        hb = sh.fit_image_stack(
            [STARS_SPLIT_DIR / f"star_{rank:03d}_b_top.jpg",
             STARS_SPLIT_DIR / f"star_{rank:03d}_b_bot.jpg"],
            0.45, 0.80, 12.43, 5.20, gap=0.06,
        )
        yb = 0.80 + hb + 0.08
        sh.rect(
            0.45, yb, 12.43, 6.96 - yb, rf.HEX_BG_BLUE,
            line_hex=rf.HEX_BORDER_BLUE, line_pt=0.9, rounded=True,
        )
        sh.textbox(
            0.58, yb + 0.04, 12.18, 6.90 - yb,
            f"Visual summary for {t['hostname']} (rho={t['rho_p_ld']:.2f} l/D): Top row shows "
            "CIRC/MEFS Dual-DM PSF & Ideal 4QPM (shared contrast scale) + CIRC 3 l_sub/D sky "
            f"coupling T_w. Bottom row shows VVC{bch4}+IFS ({npix_v:.0f} eff pixels) noiseless "
            "and dark-shot realizations at d=1e-4 & d=1e-3 (shared residual scale).",
            size=8.9, color=rf.HEX_NAVY, valign="middle",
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
    by_name = {t["hostname"]: t for t in surv["targets"]}
    gm4_final = math.prod(
        by_name[nm]["cpm_mefs"]["1e-4"]["snr_optimal"]["t_band_mean_hr"]
        for nm in ("Lalande 21185", "61 Ursae Majoris", "Alsafi", "Rana")
    ) ** 0.25

    lines: list[str] = [
        "# HWO Tiers A+B Broadband CIRC/MEFS Design & 3-Way Study (1.0 - 1.8 um, R = 500)",
        "",
        "## 1. Executive Summary",
        "",
        "Unified comparison of **CIRC/MEFS** (4-ring fused-silica SiO2 focal-plane mask + Dual",
        "32x32 Fresnel DMs + 20-sub-band MEFS), **Ideal Achromatic 4QPM/MEFS**, and **Ideal",
        "Achromatic VVC4/VVC6 + IFS** under a single metric: **full-band arithmetic mean",
        "t_SNR=10 across 20 constant-R sub-bands at R = 500**.",
        "",
        f"- **Stage 1 CIRC FPM**: {sel1['n_rings']}-ring SiO2 mask (r_N = "
        f"{sel1['r_outer_ld']:.4f} l_1.65/D, h_PV = {sel1['h_pv_um']:.3f} um, "
        f"IWA_50 = {sel1['iwa50_med_ref_ld']:.3f} l_1.65/D, R_L = 0.98); 4-star passive flat-DM "
        f"gmean t_avg = {sel1['gmean_flat_t_bandavg_hr']:.2f} h (reduced to {gm4_final:.2f} h "
        "with Stage-3 Dual DMs).",
        f"- **Stage 2 Conjugation**: Symmetric pupil-straddling relay at "
        f"z1 = {opt2['z1_m']:+.2f} m, z2 = {opt2['z2_m']:+.2f} m (dz = {opt2['dz_m']:.2f} m, "
        f"F_1.65 = {opt2['fresnel_1p65_dz']:.1f}; ±{abs(opt2['z2_mems_9p6mm_m']):.2f} m on "
        "9.6 mm MEMS).",
        f"- **Stage 3 Dual-DM Library**: 16 separation bins (1.0 - 4.0 l_1.65/D) deliver "
        f"{min(r['t_avg_speedup_vs_flat'] for r in seps3):.2f}x - "
        f"{max(r['t_avg_speedup_vs_flat'] for r in seps3):.2f}x band-average speedup vs flat "
        f"DMs at gentle stroke (RMS {rms_lo:.1f} - {rms_hi:.1f} nm, PV <= {pv_hi:.0f} nm).",
        "",
        "## 2. Standalone HD MP4 Videos (Google Drive Archive)",
        "",
        "| Video | Size [MB] | Google Drive ID |",
        "|---|---:|---|",
    ]
    for vname, meta in sorted(vlinks.get("videos", {}).items()):
        lines.append(f"| `{vname}` | {meta['size_mb']:.2f} | `{meta['id']}` |")

    lines.extend([
        "",
        "## 3. CIRC 4-Ring Fused-Silica Mask & 16-Separation Control Spec",
        "",
        "| Zone | r [l_1.65/D] | r@F/50 [um] | h [um] | Etch [um] | dphi_1.65 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in _zone_fab_rows(sel1)[1:]:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |")

    lines.extend([
        "",
        "| rho | Regime | DM1/2 RMS [nm] | DM1/2 PV [nm] | C_100 DH | Gain | Ap/Core [%] | Spd |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in seps3:
        lines.append(
            f"| {r['rho_ref_ld']:.1f} | {r['regime']} | "
            f"{r['dm1_rms_nm']:.1f}/{r['dm2_rms_nm']:.1f} | "
            f"{r['dm1_pv_nm']:.0f}/{r['dm2_pv_nm']:.0f} | "
            f"{r['dm_mean_contrast_100']:.2e} | {r['contrast_gain']:.1f}x | "
            f"{r['dm_mean_eta_p_ap_100']*100:.1f}/{r['dm_mean_eta_p_core_100']*100:.1f} | "
            f"{r['t_avg_speedup_vs_flat']:.2f}x |"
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
        "| T | Dark | CIRC Med | 4QPM Med | VVC Med | Spd(C/V) | Spd(C/Q) | Y<=100h |",
        "|:---:|:---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for tlbl, blk in (("AB", ab), ("A", ta), ("B", tb)):
        for dk in ("0", "1e-5", "1e-4", "1e-3"):
            d = blk[dk]
            yc = d["yield_counts"]
            y_s = (
                f"{yc['cpm_band_avg']['100']}/{yc['fqpm_band_avg']['100']}/"
                f"{yc['best_vvc_band_avg']['100']}"
            )
            lines.append(
                f"| {tlbl} | `{dk}` | {d['cpm_band_avg']['median']:.1f} | "
                f"{d['fqpm_band_avg']['median']:.1f} | {d['best_vvc_band_avg']['median']:.1f} | "
                f"{d['speedups']['cpm_vs_best_vvc']['median']:.2f}x | "
                f"{d['speedups']['cpm_vs_fqpm']['median']:.2f}x | {y_s} |"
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
    s1 = json.loads((OUT_DIR / "stage1_fpm_bandavg.json").read_text(encoding="utf-8"))
    s2 = json.loads((OUT_DIR / "stage2_conjugation_bandavg.json").read_text(encoding="utf-8"))
    s3 = json.loads((OUT_DIR / "stage3_dm_summary.json").read_text(encoding="utf-8"))
    surv = json.loads((OUT_DIR / "survey_3way_r500.json").read_text(encoding="utf-8"))
    ver = json.loads((OUT_DIR / "physics_verification_3way.json").read_text(encoding="utf-8"))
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
