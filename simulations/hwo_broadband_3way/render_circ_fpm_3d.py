#!/usr/bin/env python3
"""Render exact analytic ray-traced 3D views and schematics for the CIRC/MEFS design.

Reads the Stage-1 4-ring SiO2 focal-plane mask, Stage-2 dual-DM conjugation, and
Stage-3 16-separation DM library directly from `output/*.json` and generates:
  1. `output/figures/circ_fpm_3d_hero.png`: Standalone titled 3D cutaway render.
  2. `output/figures/circ_fpm_3d_slide.png`: Borderless slide-ready 3D cutaway render.
  3. `output/figures/circ_fpm_3d_engineering_sheet.png`: 3-panel engineering sheet.
  4. `output/figures/fig00_circ_system_layout.png`: End-to-end CIRC/MEFS optical train.
  5. `output/figures/circ_fpm_phase_dispersion.png`: Broadband SiO2 phase curves.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.special import j1

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import optics_core as oc  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
STAGE1_JSON = OUT_DIR / "stage1_fpm_bandavg.json"
STAGE2_JSON = OUT_DIR / "stage2_conjugation_bandavg.json"
STAGE3_JSON = OUT_DIR / "stage3_dm_summary.json"
FIG_DIR = OUT_DIR / "figures"

OUT_HERO_PNG = FIG_DIR / "circ_fpm_3d_hero.png"
OUT_SLIDE_PNG = FIG_DIR / "circ_fpm_3d_slide.png"
OUT_SHEET_PNG = FIG_DIR / "circ_fpm_3d_engineering_sheet.png"
OUT_LAYOUT_PNG = FIG_DIR / "fig00_circ_system_layout.png"
OUT_PHASE_PNG = FIG_DIR / "circ_fpm_phase_dispersion.png"

# HWO26 visual palette
HEX_NAVY = "#1B365D"
HEX_BLUE = "#2563EB"
HEX_TEAL = "#0F766E"
HEX_CYAN = "#0284C7"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#C83E2B"
HEX_PURPLE = "#7C3AED"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_BORDER = "#CBD5E1"

# 3D scene geometry constants (lateral units: lambda_1.65 / D)
R_SUBSTRATE_LD = 1.42
Z_SCALE_LD_PER_UM = 0.115
Z_BOTTOM_LD = -0.46
PHI_CUT_MIN = math.radians(-114.0)
PHI_CUT_MAX = math.radians(-12.0)
FLOOR_Z_LD = Z_BOTTOM_LD - 0.008

# Zone material colors in linear RGB: raised (+h) in crisp optical teal/blue,
# etched (-h) in warm amber/copper, flat substrate (h=0) in cool silica ice.
ZONE_RGB = {
    0: np.array([0.88, 0.56, 0.22]),   # Zone 1: -1.439 um (inner pit)
    1: np.array([0.16, 0.68, 0.74]),   # Zone 2: +1.569 um (inner raised ring)
    2: np.array([0.82, 0.34, 0.18]),   # Zone 3: -2.307 um (deep trench)
    3: np.array([0.10, 0.50, 0.86]),   # Zone 4: +2.555 um (tall outer rim)
    4: np.array([0.74, 0.84, 0.92]),   # Outer flat SiO2 substrate (h = 0)
}
ZONE_HEX = ("#D97706", "#0D9488", "#C83E2B", "#2563EB")


def load_circ_design() -> dict[str, Any]:
    """Load CIRC Stage 1, 2, and 3 design specifications from JSON."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE2_JSON.open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    sel = s1["selected_design"]
    opt2 = s2["optimal_conjugation"]
    seps3 = s3["separations"]
    return {
        "lam_ref_um": float(s1["lam_ref_um"]),
        "r_lyot": float(s1["r_lyot"]),
        "label": str(sel["label"]),
        "n_rings": int(sel["n_rings"]),
        "radii_ld": np.asarray(sel["radii_ref_ld"], dtype=np.float64),
        "heights_um": np.asarray(sel["heights_um"], dtype=np.float64),
        "h_pv_um": float(sel["h_pv_um"]),
        "r_outer_ld": float(sel["r_outer_ld"]),
        "t_core_1p0": float(sel["t_core_1p0"]),
        "t_core_1p5": float(sel["t_core_1p5"]),
        "t_core_2p0": float(sel["t_core_2p0"]),
        "iwa50_ld": float(sel["iwa50_med_ref_ld"]),
        "worst_peak_c": float(sel["worst_peak_c_lyot_2d"]),
        "mean_c": float(sel["mean_c_lyot_2d"]),
        "z1_m": float(opt2["z1_m"]),
        "z2_m": float(opt2["z2_m"]),
        "dz_m": float(opt2["dz_m"]),
        "fresnel_dz": float(opt2["fresnel_1p65_dz"]),
        "z_mems_m": float(abs(opt2["z2_mems_9p6mm_m"])),
        "dm_rms_min": float(min(min(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)),
        "dm_rms_max": float(max(max(r["dm1_rms_nm"], r["dm2_rms_nm"]) for r in seps3)),
        "dm_pv_max": float(max(max(r["dm1_pv_nm"], r["dm2_pv_nm"]) for r in seps3)),
    }


def _in_cutaway(phi: np.ndarray) -> np.ndarray:
    """Return True where azimuth angle phi [rad in -pi..pi] is inside cutaway."""
    return (phi > PHI_CUT_MIN) & (phi < PHI_CUT_MAX)


def _zone_height_z(
    r: np.ndarray,
    r_edges: np.ndarray,
    z_levels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top surface z [l/D] and zone index [0..4] for radial array r."""
    z_top = np.zeros_like(r)
    z_idx = np.full(r.shape, len(z_levels) - 1, dtype=np.int32)
    for k in range(len(z_levels) - 1, -1, -1):
        mask = r <= r_edges[k + 1]
        z_top = np.where(mask, z_levels[k], z_top)
        z_idx = np.where(mask, k, z_idx)
    return z_top, z_idx


class Camera3D:
    """Pinhole perspective camera supporting exact ray generation & projection."""

    def __init__(
        self,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        up: tuple[float, float, float] = (0.0, 0.0, 1.0),
        fov_y_deg: float = 32.0,
        width: int = 1600,
        height: int = 1120,
    ) -> None:
        self.eye = np.asarray(eye, dtype=np.float64)
        self.target = np.asarray(target, dtype=np.float64)
        self.width = int(width)
        self.height = int(height)
        self.aspect = float(width) / float(height)
        self.tan_half = math.tan(0.5 * math.radians(fov_y_deg))

        fwd = self.target - self.eye
        self.fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(self.fwd, np.asarray(up, dtype=np.float64))
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.fwd)

    def project(self, pt: tuple[float, float, float]) -> tuple[float, float]:
        """Project 3D world coordinate to pixel (col_x, row_y) in image frame."""
        rel = np.asarray(pt, dtype=np.float64) - self.eye
        z_cam = float(np.dot(rel, self.fwd))
        x_cam = float(np.dot(rel, self.right))
        y_cam = float(np.dot(rel, self.up))
        ndc_x = x_cam / (z_cam * self.tan_half * self.aspect)
        ndc_y = y_cam / (z_cam * self.tan_half)
        px = 0.5 * (ndc_x + 1.0) * self.width
        py = 0.5 * (1.0 - ndc_y) * self.height
        return px, py


def _intersect_solid(
    o: np.ndarray,
    d: np.ndarray,
    r_edges: np.ndarray,
    z_levels: np.ndarray,
    t_min: float = 1.0e-5,
) -> dict[str, np.ndarray]:
    """Analytically intersect rays (o, d) with stepped SiO2 wafer + cutaway."""
    n_rays = len(d)
    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    best_n = np.zeros((n_rays, 3), dtype=np.float64)
    best_kind = np.zeros(n_rays, dtype=np.int32)
    best_zone = np.full(n_rays, -1, dtype=np.int32)

    ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    dz_safe = np.where(np.abs(dz) > 1.0e-12, dz, 1.0e-12)

    # 1) Top horizontal annuli (zones 0..3 and flat outer substrate zone 4)
    for k in range(len(z_levels)):
        zk = float(z_levels[k])
        r_lo = float(r_edges[k])
        r_hi = float(r_edges[k + 1])
        t = (zk - oz) / dz_safe
        valid = (np.abs(dz) > 1.0e-12) & (t > t_min) & (t < best_t)
        if not np.any(valid):
            continue
        hx = ox[valid] + t[valid] * dx[valid]
        hy = oy[valid] + t[valid] * dy[valid]
        rr = np.hypot(hx, hy)
        phi = np.arctan2(hy, hx)
        hit = (rr >= r_lo - 1.0e-9) & (rr <= r_hi + 1.0e-9) & (~_in_cutaway(phi))
        if np.any(hit):
            idx = np.flatnonzero(valid)[hit]
            best_t[idx] = t[idx]
            best_n[idx] = (0.0, 0.0, 1.0)
            best_kind[idx] = 1
            best_zone[idx] = k

    # 2) Bottom horizontal disk (z = Z_BOTTOM_LD)
    t_b = (Z_BOTTOM_LD - oz) / dz_safe
    valid_b = (np.abs(dz) > 1.0e-12) & (t_b > t_min) & (t_b < best_t)
    if np.any(valid_b):
        hx = ox[valid_b] + t_b[valid_b] * dx[valid_b]
        hy = oy[valid_b] + t_b[valid_b] * dy[valid_b]
        rr = np.hypot(hx, hy)
        phi = np.arctan2(hy, hx)
        hit = (rr <= R_SUBSTRATE_LD + 1.0e-9) & (~_in_cutaway(phi))
        if np.any(hit):
            idx = np.flatnonzero(valid_b)[hit]
            best_t[idx] = t_b[idx]
            best_n[idx] = (0.0, 0.0, -1.0)
            best_kind[idx] = 4
            best_zone[idx] = 4

    # 3) Vertical cylindrical sidewalls at r_edges[1..5]
    a_q = dx * dx + dy * dy
    b_q = ox * dx + oy * dy
    c_base = ox * ox + oy * oy
    a_safe = np.where(a_q > 1.0e-12, a_q, 1.0e-12)

    cyl_specs: list[tuple[float, float, float, float, int]] = []
    for k in range(len(z_levels) - 1):
        rk = float(r_edges[k + 1])
        z_in = float(z_levels[k])
        z_out = float(z_levels[k + 1])
        if z_in > z_out:
            cyl_specs.append((rk, z_out, z_in, +1.0, k))
        else:
            cyl_specs.append((rk, z_in, z_out, -1.0, k + 1))
    cyl_specs.append((R_SUBSTRATE_LD, Z_BOTTOM_LD, 0.0, +1.0, 4))

    for rk, zlo, zhi, n_sgn, z_own in cyl_specs:
        disc = b_q * b_q - a_q * (c_base - rk * rk)
        ok_d = (a_q > 1.0e-12) & (disc >= 0.0)
        if not np.any(ok_d):
            continue
        sq = np.sqrt(np.maximum(disc[ok_d], 0.0))
        i_ok = np.flatnonzero(ok_d)
        inv_a = 1.0 / a_safe[i_ok]
        for s_root in (-1.0, +1.0):
            t = (-b_q[i_ok] + s_root * sq) * inv_a
            m_t = (t > t_min) & (t < best_t[i_ok])
            if not np.any(m_t):
                continue
            ii = i_ok[m_t]
            tt = t[m_t]
            hx = ox[ii] + tt * dx[ii]
            hy = oy[ii] + tt * dy[ii]
            hz = oz[ii] + tt * dz[ii]
            phi = np.arctan2(hy, hx)
            hit = (hz >= zlo - 1.0e-9) & (hz <= zhi + 1.0e-9) & (~_in_cutaway(phi))
            if np.any(hit):
                ih = ii[hit]
                inv_r = n_sgn / rk
                best_t[ih] = tt[hit]
                best_n[ih, 0] = hx[hit] * inv_r
                best_n[ih, 1] = hy[hit] * inv_r
                best_n[ih, 2] = 0.0
                best_kind[ih] = 2
                best_zone[ih] = z_own

    # 4) Two vertical cutaway cross-section planes at PHI_CUT_MIN and PHI_CUT_MAX
    cut_specs = (
        (PHI_CUT_MIN, -math.sin(PHI_CUT_MIN), math.cos(PHI_CUT_MIN)),
        (PHI_CUT_MAX, math.sin(PHI_CUT_MAX), -math.cos(PHI_CUT_MAX)),
    )
    for phi_c, nx, ny in cut_specs:
        erx, ery = math.cos(phi_c), math.sin(phi_c)
        denom = dx * nx + dy * ny
        num = -(ox * nx + oy * ny)
        valid = np.abs(denom) > 1.0e-12
        t = np.where(valid, num / np.where(valid, denom, 1.0), -1.0)
        cand = valid & (t > t_min) & (t < best_t)
        if not np.any(cand):
            continue
        ii = np.flatnonzero(cand)
        tt = t[ii]
        hx = ox[ii] + tt * dx[ii]
        hy = oy[ii] + tt * dy[ii]
        hz = oz[ii] + tt * dz[ii]
        r_proj = hx * erx + hy * ery
        m_r = (r_proj >= 0.0) & (r_proj <= R_SUBSTRATE_LD + 1.0e-9)
        if not np.any(m_r):
            continue
        ii = ii[m_r]
        tt = tt[m_r]
        hz = hz[m_r]
        r_p = r_proj[m_r]
        z_top, z_id = _zone_height_z(r_p, r_edges, z_levels)
        hit = (hz >= Z_BOTTOM_LD - 1.0e-9) & (hz <= z_top + 1.0e-9)
        if np.any(hit):
            ih = ii[hit]
            best_t[ih] = tt[hit]
            best_n[ih, 0] = nx
            best_n[ih, 1] = ny
            best_n[ih, 2] = 0.0
            best_kind[ih] = 3
            best_zone[ih] = z_id[hit]

    hit_p = o + best_t[:, None] * d
    return {
        "t": best_t,
        "pos": hit_p,
        "normal": best_n,
        "kind": best_kind,
        "zone": best_zone,
    }


def _shade_chunk(
    o: np.ndarray,
    d: np.ndarray,
    r_edges: np.ndarray,
    z_levels: np.ndarray,
) -> np.ndarray:
    """Compute physically inspired fused-silica optical shading for ray chunk."""
    hit = _intersect_solid(o, d, r_edges, z_levels)
    kind = hit["kind"]
    pos = hit["pos"]
    nrm = hit["normal"]
    zone = hit["zone"]

    # Clean bright studio gradient background
    bg_t = np.clip(0.5 * (d[:, 2] + 0.55), 0.0, 1.0)
    rgb = (1.0 - bg_t[:, None]) * np.array([0.94, 0.96, 0.985]) + bg_t[:, None] * np.array(
        [0.99, 0.995, 1.0]
    )

    # Studio floor plane (z = FLOOR_Z_LD) for soft wafer cast shadow
    miss = kind == 0
    if np.any(miss):
        dm = d[miss]
        om = o[miss]
        dz_m = dm[:, 2]
        m_fl = dz_m < -1.0e-6
        if np.any(m_fl):
            i_fl = np.flatnonzero(miss)[m_fl]
            t_fl = (FLOOR_Z_LD - om[m_fl, 2]) / dz_m[m_fl]
            ok_fl = t_fl > 0.0
            if np.any(ok_fl):
                i_fl = i_fl[ok_fl]
                t_fl = t_fl[ok_fl]
                pf = o[i_fl] + t_fl[:, None] * d[i_fl]
                rf = np.hypot(pf[:, 0], pf[:, 1])
                fade = np.exp(-0.22 * (rf ** 2))
                fl_col = 0.985 - 0.055 * (1.0 - fade[:, None])

                l_key = np.array([0.52, -0.34, 0.78])
                l_key /= np.linalg.norm(l_key)
                sh_hit = _intersect_solid(
                    pf + 1.0e-4 * np.array([0.0, 0.0, 1.0]),
                    np.broadcast_to(l_key, pf.shape),
                    r_edges,
                    z_levels,
                )
                in_sh = sh_hit["kind"] > 0
                sh_tint = np.where(
                    in_sh[:, None],
                    np.array([0.80, 0.86, 0.93]),
                    np.array([1.0, 1.0, 1.0]),
                )
                ao_c = 1.0 - 0.24 * np.exp(-((rf - R_SUBSTRATE_LD) / 0.14) ** 2) * (
                    ~_in_cutaway(np.arctan2(pf[:, 1], pf[:, 0]))
                )
                rgb[i_fl] = np.clip(fl_col * sh_tint * ao_c[:, None], 0.0, 1.0)

    # Shade solid fused-silica hits
    m_hit = kind > 0
    if not np.any(m_hit):
        return rgb

    ih = np.flatnonzero(m_hit)
    ph = pos[ih]
    nh = nrm[ih]
    kh = kind[ih]
    zh = zone[ih]
    vh = -d[ih]

    ndotv = np.sum(nh * vh, axis=1)
    nh = np.where(ndotv[:, None] < 0.0, -nh, nh)
    ndotv = np.abs(ndotv)

    l1 = np.array([0.52, -0.34, 0.78])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.74, -0.45, 0.50])
    l2 /= np.linalg.norm(l2)
    l3 = np.array([-0.22, 0.78, 0.58])
    l3 /= np.linalg.norm(l3)

    sh_o = ph + 2.5e-4 * nh
    sh_d = np.broadcast_to(l1, ph.shape)
    sh_res = _intersect_solid(sh_o, sh_d, r_edges, z_levels, t_min=1.0e-4)
    vis1 = np.where(sh_res["kind"] > 0, 0.34, 1.0)

    base = np.empty((len(ih), 3), dtype=np.float64)
    for z_id, col in ZONE_RGB.items():
        mz = zh == z_id
        if np.any(mz):
            base[mz] = col

    rr = np.hypot(ph[:, 0], ph[:, 1])
    pz = ph[:, 2]

    # Cutaway face: frosted crystalline fused-silica glass + h=0 datum
    is_cut = kh == 3
    if np.any(is_cut):
        depth_t = np.clip((pz[is_cut] - Z_BOTTOM_LD) / (0.34 - Z_BOTTOM_LD), 0.0, 1.0)
        bulk_col = (1.0 - depth_t[:, None]) * np.array([0.46, 0.62, 0.78]) + depth_t[
            :, None
        ] * np.array([0.78, 0.89, 0.96])
        z_top_c, _ = _zone_height_z(rr[is_cut], r_edges, z_levels)
        near_top = np.clip(1.0 - (z_top_c - pz[is_cut]) / 0.055, 0.0, 1.0)
        cut_col = (1.0 - 0.55 * near_top[:, None]) * bulk_col + (
            0.55 * near_top[:, None]
        ) * base[is_cut]
        hatch = np.sin(46.0 * (rr[is_cut] + pz[is_cut])) > 0.94
        cut_col = np.where(hatch[:, None], cut_col * 0.91, cut_col)
        on_datum = (np.abs(pz[is_cut]) < 0.0055) & (np.sin(52.0 * rr[is_cut]) > -0.15)
        cut_col = np.where(on_datum[:, None], np.array([0.11, 0.21, 0.36]), cut_col)
        on_zline = np.zeros(int(np.sum(is_cut)), dtype=bool)
        for rk in r_edges[1:5]:
            on_zline |= np.abs(rr[is_cut] - rk) < 0.0038
        cut_col = np.where(
            on_zline[:, None],
            0.68 * cut_col + 0.32 * np.array([0.15, 0.28, 0.45]),
            cut_col,
        )
        base[is_cut] = cut_col

    # Reference rings on flat outer SiO2 wafer (r = 1.00 and 1.220 l_1.65/D)
    is_sub_top = (kh == 1) & (zh == 4)
    if np.any(is_sub_top):
        r_st = rr[is_sub_top]
        z_airy = math.pi * r_st
        airy_i = (2.0 * j1(z_airy) / np.maximum(z_airy, 1.0e-12)) ** 2
        sub_col = base[is_sub_top] + 0.14 * airy_i[:, None] * np.array([0.45, 0.72, 1.0])
        phi_st = np.arctan2(ph[is_sub_top, 1], ph[is_sub_top, 0])
        ring_airy = (np.abs(r_st - 1.220) < 0.0075) & (np.sin(24.0 * phi_st) > -0.15)
        sub_col = np.where(ring_airy[:, None], np.array([0.14, 0.33, 0.62]), sub_col)
        ring_1 = (np.abs(r_st - 1.000) < 0.0055) & (np.sin(32.0 * phi_st) > 0.25)
        sub_col = np.where(ring_1[:, None], np.array([0.36, 0.48, 0.60]), sub_col)
        base[is_sub_top] = np.clip(sub_col, 0.0, 1.0)

    is_wall = kh == 2
    if np.any(is_wall):
        base[is_wall] = base[is_wall] * 0.84 + np.array([0.05, 0.08, 0.12])

    ao = np.ones(len(ih), dtype=np.float64)
    for k_trench in (0, 2):
        mt = (kh == 1) & (zh == k_trench)
        if np.any(mt):
            d_edge = np.minimum(
                np.abs(rr[mt] - r_edges[k_trench + 1]),
                np.abs(rr[mt] - r_edges[k_trench]) if k_trench > 0 else 9.0,
            )
            ao[mt] = 0.76 + 0.24 * (1.0 - np.exp(-d_edge / 0.065))

    edge_dist = np.min(np.abs(rr[:, None] - r_edges[1:5][None, :]), axis=1)
    rim_glint = np.where(kh == 1, np.exp(-((edge_dist / 0.0075) ** 2)), 0.0)

    diff1 = np.maximum(np.sum(nh * l1[None, :], axis=1), 0.0) * vis1
    diff2 = np.maximum(np.sum(nh * l2[None, :], axis=1), 0.0)
    diff3 = np.maximum(np.sum(nh * l3[None, :], axis=1), 0.0)

    h1 = l1[None, :] + vh
    h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
    h2 = l2[None, :] + vh
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
    h3 = l3[None, :] + vh
    h3 /= np.linalg.norm(h3, axis=1, keepdims=True)

    spec1 = (np.maximum(np.sum(nh * h1, axis=1), 0.0) ** 72.0) * vis1
    spec2 = np.maximum(np.sum(nh * h2, axis=1), 0.0) ** 48.0
    spec3 = np.maximum(np.sum(nh * h3, axis=1), 0.0) ** 36.0

    f0 = 0.033
    fresnel = f0 + (1.0 - f0) * ((1.0 - np.clip(ndotv, 0.0, 1.0)) ** 4.2)

    lit = (
        base
        * (
            0.34 * ao[:, None]
            + 0.56 * diff1[:, None] * np.array([1.00, 0.99, 0.97])
            + 0.24 * diff2[:, None] * np.array([0.84, 0.92, 1.00])
            + 0.16 * diff3[:, None] * np.array([0.92, 0.96, 1.00])
        )
        + 0.42 * spec1[:, None] * np.array([1.00, 0.99, 0.97])
        + 0.18 * spec2[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.22 * spec3[:, None] * np.array([0.90, 0.96, 1.00])
        + 0.34 * fresnel[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.20 * rim_glint[:, None] * np.array([0.95, 0.98, 1.00])
    )
    rgb[ih] = np.clip(lit, 0.0, 1.0)
    return rgb


def render_3d_scene(
    design: dict[str, Any],
    cam: Camera3D,
    ssaa: int = 2,
) -> np.ndarray:
    """Render supersampled ray-traced RGB image (H, W, 3) in float [0, 1]."""
    r_edges = np.concatenate([[0.0], design["radii_ld"], [R_SUBSTRATE_LD]])
    z_levels = np.concatenate([design["heights_um"] * Z_SCALE_LD_PER_UM, [0.0]])

    w_hi = cam.width * ssaa
    h_hi = cam.height * ssaa
    u = ((np.arange(w_hi, dtype=np.float64) + 0.5) / w_hi) * 2.0 - 1.0
    v = 1.0 - ((np.arange(h_hi, dtype=np.float64) + 0.5) / h_hi) * 2.0
    uu, vv = np.meshgrid(u, v, indexing="xy")

    sx = (uu * (cam.tan_half * cam.aspect)).ravel()
    sy = (vv * cam.tan_half).ravel()
    n_tot = len(sx)
    out = np.empty((n_tot, 3), dtype=np.float64)

    chunk = 450_000
    for i0 in range(0, n_tot, chunk):
        i1 = min(i0 + chunk, n_tot)
        dirs = (
            cam.fwd[None, :]
            + sx[i0:i1, None] * cam.right[None, :]
            + sy[i0:i1, None] * cam.up[None, :]
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        orig = np.broadcast_to(cam.eye, dirs.shape)
        out[i0:i1] = _shade_chunk(orig, dirs, r_edges, z_levels)

    img_hi = out.reshape(h_hi, w_hi, 3)
    img = img_hi.reshape(cam.height, ssaa, cam.width, ssaa, 3).mean(axis=(1, 3))
    return np.clip(img ** (1.0 / 1.12), 0.0, 1.0)


def _add_callout(
    ax: Any,
    cam: Camera3D,
    pt3d: tuple[float, float, float],
    text_xy_frac: tuple[float, float],
    label: str,
    color: str,
    ha: str = "left",
    fontsize: float = 9.0,
) -> None:
    """Draw a crisp 3D-projected vector callout leader onto the rendered image."""
    px, py = cam.project(pt3d)
    tx = text_xy_frac[0] * cam.width
    ty = text_xy_frac[1] * cam.height
    ax.scatter(
        [px], [py], s=32, color=color, edgecolors="white", linewidths=1.2, zorder=8
    )
    ax.annotate(
        label,
        xy=(px, py),
        xytext=(tx, ty),
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=HEX_SLATE_DARK,
        bbox={
            "boxstyle": "round,pad=0.30",
            "fc": "white",
            "ec": color,
            "lw": 1.3,
            "alpha": 0.94,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "lw": 1.45,
            "shrinkA": 2,
            "shrinkB": 4,
            "connectionstyle": "arc3,rad=0.06",
        },
        zorder=9,
    )


def _annotate_3d_axis(
    ax: Any,
    cam: Camera3D,
    design: dict[str, Any],
    fontsize: float = 8.8,
) -> None:
    """Place exact 3D-projected callouts for all 4 zones, datum, and Airy ring."""
    r = design["radii_ld"]
    h = design["heights_um"]
    z = h * Z_SCALE_LD_PER_UM

    def pt_cyl(rad: float, deg: float, zv: float) -> tuple[float, float, float]:
        ang = math.radians(deg)
        return (rad * math.cos(ang), rad * math.sin(ang), zv)

    _add_callout(
        ax,
        cam,
        pt_cyl(0.11, -135.0, z[0]),
        (0.025, 0.23),
        f"Zone 1 (Central Pit)\nr = 0.000–{r[0]:.3f} λ/D\nh₁ = {h[0]:+.3f} μm  (−0.77π)",
        ZONE_HEX[0],
        ha="left",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.5 * (r[0] + r[1]), 145.0, z[1]),
        (0.025, 0.075),
        f"Zone 2 (Inner Ring)\nr = {r[0]:.3f}–{r[1]:.3f} λ/D\nh₂ = {h[1]:+.3f} μm  (+0.84π)",
        ZONE_HEX[1],
        ha="left",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.5 * (r[1] + r[2]), -9.0, z[2]),
        (0.975, 0.80),
        f"Zone 3 (Deep Trench)\nr = {r[1]:.3f}–{r[2]:.3f} λ/D\nh₃ = {h[2]:+.3f} μm  (−1.24π)",
        ZONE_HEX[2],
        ha="right",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.5 * (r[2] + r[3]), 28.0, z[3]),
        (0.975, 0.13),
        f"Zone 4 (Outer Tall Rim)\nr = {r[2]:.3f}–{r[3]:.3f} λ/D\nh₄ = {h[3]:+.3f} μm  (+1.37π)",
        ZONE_HEX[3],
        ha="right",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.92, -114.0, 0.0),
        (0.025, 0.81),
        "Fused-Silica Wafer (SiO₂)\nh = 0.000 μm datum  |  102° cutaway\n"
        f"Peak-to-valley relief h_PV = {design['h_pv_um']:.2f} μm",
        HEX_NAVY,
        ha="left",
        fontsize=fontsize * 0.94,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(1.220, 42.0, 0.0),
        (0.975, 0.34),
        "1st Airy Null (1.220 λ₁.₆₅/D)\nEntire 4-ring mask sits inside\n"
        f"0.46× Airy core (r₄ = {r[3]:.3f} λ/D)",
        HEX_SLATE_MID,
        ha="right",
        fontsize=fontsize * 0.92,
    )
    ax.text(
        0.025,
        0.026,
        "Vertical etch relief exaggerated for clarity  •  "
        "Warm amber/red: etched pits (h < 0)  •  Cool teal/blue: raised rings (h > 0)",
        transform=ax.transAxes,
        fontsize=fontsize * 0.87,
        color=HEX_SLATE_MID,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": HEX_BORDER, "alpha": 0.90},
        zorder=10,
    )


def save_hero_and_slide_views(
    img: np.ndarray,
    cam: Camera3D,
    design: dict[str, Any],
) -> None:
    """Save titled standalone hero view and borderless slide-embedded 3D view."""
    # 1) Standalone titled hero view
    fig, ax = plt.subplots(figsize=(12.8, 8.6), dpi=260)
    fig.patch.set_facecolor("white")
    ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(0, cam.width)
    ax.set_ylim(cam.height, 0)
    ax.axis("off")
    _annotate_3d_axis(ax, cam, design, fontsize=9.0)
    fig.suptitle(
        "4-Ring Fused-Silica (SiO₂) CIRC Focal Plane Mask — 3D Cutaway View",
        fontsize=15.0,
        fontweight="bold",
        color=HEX_NAVY,
        y=0.972,
    )
    ax.set_title(
        f"Design {design['label']}  |  λ = 1.0–1.8 μm (λ_ref = 1.65 μm)  |  "
        f"r_outer = {design['r_outer_ld']:.3f} λ₁.₆₅/D  |  h_PV = {design['h_pv_um']:.2f} μm  |  "
        f"IWA₅₀ = {design['iwa50_ld']:.3f} λ₁.₆₅/D  |  R_L = {design['r_lyot']:.2f}",
        fontsize=9.6,
        color=HEX_SLATE_MID,
        pad=8,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.015)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_HERO_PNG, dpi=260, facecolor="white")
    plt.close(fig)

    # 2) Clean borderless slide-ready view (no duplicate suptitle)
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=250)
    fig.patch.set_facecolor("white")
    ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(0, cam.width)
    ax.set_ylim(cam.height, 0)
    ax.axis("off")
    _annotate_3d_axis(ax, cam, design, fontsize=8.4)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(OUT_SLIDE_PNG, dpi=250, facecolor="white")
    plt.close(fig)


def save_phase_dispersion_plot(design: dict[str, Any]) -> None:
    """Save standalone broadband SiO2 chromatic phase dispersion figure."""
    r = design["radii_ld"]
    h = design["heights_um"]
    r_edges = np.concatenate([[0.0], r])

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=240)
    fig.patch.set_facecolor("white")
    lams = np.linspace(1.0, 1.8, 161)
    k_sio2 = oc.k_sio2_rad_per_um(lams)

    for k in range(len(h)):
        phi_pi = (k_sio2 * h[k]) / math.pi
        ax.plot(
            lams,
            phi_pi,
            color=ZONE_HEX[k],
            lw=2.2,
            label=f"Z{k+1}: r=[{r_edges[k]:.3f}, {r_edges[k+1]:.3f}] λ/D, h={h[k]:+.3f} μm",
        )
    ax.axhline(0.0, color=HEX_SLATE_MID, lw=0.95)
    for m_pi in (-2.0, -1.0, 1.0, 2.0):
        ax.axhline(m_pi, color=HEX_BORDER, lw=0.85, ls="--")
    ax.axvline(1.65, color=HEX_NAVY, lw=1.05, ls=":")
    ax.text(1.658, 2.38, "λ_ref=1.65 μm", fontsize=7.8, color=HEX_NAVY, fontweight="bold")
    ax.set_xlim(1.0, 1.8)
    ax.set_ylim(-2.55, 2.65)
    ax.set_xlabel("Wavelength λ [μm]  (Malitson 1965 Fused Silica)", fontsize=8.8)
    ax.set_ylabel("Optical Phase Shift Δφ(λ) / π", fontsize=8.8)
    ax.tick_params(labelsize=8.2)
    ax.grid(True, ls=":", color=HEX_BORDER, alpha=0.8)
    ax.set_title(
        "CIRC 4-Ring SiO₂ Broadband Chromatic Phase Shift (1.0–1.8 μm)",
        fontsize=10.2,
        fontweight="bold",
        color=HEX_NAVY,
        pad=8,
    )
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.4, framealpha=0.95)
    ax.text(
        0.985,
        0.04,
        "n_SiO2: 1.4504 (1.0) → 1.4458 (1.4) → 1.4428 (1.65) → 1.4409 (1.8 μm)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.22", "fc": "#F0FDFA", "ec": HEX_TEAL, "alpha": 0.94},
    )
    fig.tight_layout()
    fig.savefig(OUT_PHASE_PNG, dpi=240, facecolor="white")
    plt.close(fig)


def save_system_layout_schematic(design: dict[str, Any]) -> None:
    """Save clean end-to-end CIRC/MEFS optical train schematic for Slide 3."""
    fig, ax = plt.subplots(figsize=(13.2, 2.75), dpi=240)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 13.2)
    ax.set_ylim(0.0, 2.75)
    ax.axis("off")

    # Subtle optical beam envelope running behind component blocks
    beam_y = 1.48
    ax.plot([0.35, 12.85], [beam_y, beam_y], color="#BAE6FD", lw=14.0, alpha=0.45, zorder=1)
    ax.plot([0.35, 12.85], [beam_y, beam_y], color=HEX_CYAN, lw=1.4, ls="--", alpha=0.65, zorder=1)

    z1_str = f"−{abs(design['z1_m']):.1f}" if design["z1_m"] < 0 else f"+{design['z1_m']:.1f}"
    dm1_txt = (
        f"z₁ = {z1_str} m\n"
        "32 mm beam\n"
        "1 mm pitch\n"
        f"(MEMS −{design['z_mems_m']:.2f} m)"
    )
    dm2_txt = (
        f"z₂ = +{design['z2_m']:.1f} m\n"
        f"Δz = {design['dz_m']:.1f} m\n"
        f"F₁.₆₅ = {design['fresnel_dz']:.1f}\n"
        f"RMS {design['dm_rms_min']:.0f}–{design['dm_rms_max']:.0f} nm"
    )
    fpm_txt = (
        "4 concentric rings\n"
        f"r_N = {design['r_outer_ld']:.3f} λ/D\n"
        f"h_PV = {design['h_pv_um']:.2f} μm\n"
        f"IWA₅₀ = {design['iwa50_ld']:.3f} λ/D"
    )

    stages = [
        (
            0.22, 1.50, HEX_NAVY, "#EFF6FF",
            "1. Entrance Pupil",
            "D = 6.0 m\nUnobstructed\nNo apodizer\n1.0–1.8 μm",
        ),
        (2.02, 1.58, HEX_BLUE, "#EFF6FF", "2. DM1 (32×32)", dm1_txt),
        (3.90, 1.58, HEX_BLUE, "#EFF6FF", "3. DM2 (32×32)", dm2_txt),
        (5.78, 1.72, HEX_TEAL, "#F0FDFA", "4. CIRC SiO₂ FPM", fpm_txt),
        (
            7.80, 1.42, HEX_AMBER, "#FFFBEB",
            "5. Lyot Stop",
            f"Circular\nR_L = {design['r_lyot']:.2f}\n96.0% area\nZero obsc.",
        ),
        (
            9.52, 1.66, HEX_PURPLE, "#F5F3FF",
            "6. MEFS Lantern",
            "3.0 λ_sub/D ap.\n19–37 PL modes\n20 sub-bands\n(R_sub ≈ 34)",
        ),
        (
            11.48, 1.50, HEX_CRIMSON, "#FEF2F2",
            "7. SMF Spec.",
            "R = 500\n1 pix / λ bin\nη_sys = 0.25\nd ≤ 10⁻³ e⁻/s",
        ),
    ]

    for idx, (x0, bw, ac, fc, hdr, body) in enumerate(stages):
        y0, bh = 0.42, 2.04
        box = FancyBboxPatch(
            (x0, y0), bw, bh, boxstyle="round,pad=0.04,rounding_size=0.10",
            fc=fc, ec=ac, lw=1.6, zorder=3,
        )
        ax.add_patch(box)
        # Header band
        hband = FancyBboxPatch(
            (x0 + 0.02, y0 + bh - 0.44), bw - 0.04, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=ac, ec="none", zorder=4,
        )
        ax.add_patch(hband)
        ax.text(
            x0 + 0.5 * bw, y0 + bh - 0.23, hdr,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=5,
        )
        ax.text(
            x0 + 0.5 * bw, y0 + 0.80, body,
            ha="center", va="center", fontsize=8.2, color=HEX_SLATE_DARK,
            linespacing=1.35, zorder=5,
        )
        # Connecting arrow to next block
        if idx < len(stages) - 1:
            x_next = stages[idx + 1][0]
            arr = FancyArrowPatch(
                (x0 + bw + 0.04, beam_y), (x_next - 0.04, beam_y),
                arrowstyle="-|>,head_length=5.5,head_width=3.8",
                color=HEX_NAVY, lw=1.6, zorder=6,
            )
            ax.add_patch(arr)

    # Bottom domain bracket labels
    for x_a, x_b, lbl, col in (
        (0.22, 5.48, "Pupil / Fresnel Dual-DM Active Wavefront Control Relay", HEX_BLUE),
        (5.78, 9.22, "Broadband Coronagraph Core", HEX_TEAL),
        (9.52, 12.98, "Modal Photonic Back-End", HEX_PURPLE),
    ):
        ax.plot([x_a, x_b], [0.22, 0.22], color=col, lw=2.0)
        ax.plot([x_a, x_a], [0.22, 0.30], color=col, lw=1.6)
        ax.plot([x_b, x_b], [0.22, 0.30], color=col, lw=1.6)
        ax.text(
            0.5 * (x_a + x_b), 0.05, lbl,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col,
        )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    fig.savefig(OUT_LAYOUT_PNG, dpi=240, facecolor="white")
    plt.close(fig)


def save_engineering_sheet(
    img: np.ndarray,
    cam: Camera3D,
    design: dict[str, Any],
) -> None:
    """Save 3-panel engineering sheet for the 4-ring CIRC design only."""
    fig = plt.figure(figsize=(16.5, 9.4), dpi=260)
    fig.patch.set_facecolor("white")
    gs = GridSpec(
        2, 2, width_ratios=[1.50, 1.0], height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.33
    )

    # Panel (a): 3D Cutaway Perspective Render
    ax3d = fig.add_subplot(gs[:, 0])
    ax3d.imshow(img, interpolation="lanczos")
    ax3d.set_xlim(0, cam.width)
    ax3d.set_ylim(cam.height, 0)
    ax3d.axis("off")
    _annotate_3d_axis(ax3d, cam, design, fontsize=8.0)
    ax3d.set_title(
        "(a) Analytic Ray-Traced 3D Cutaway View (102° Wedge Removed)",
        fontsize=11.0,
        fontweight="bold",
        color=HEX_NAVY,
        pad=10,
    )

    # Panel (b): Radial Etch Profile h(r) + 1.65 um Airy Core Overlay
    ax_p = fig.add_subplot(gs[0, 1])
    r = design["radii_ld"]
    h = design["heights_um"]
    r_edges = np.concatenate([[0.0], r, [1.45]])
    h_vals = np.concatenate([h, [0.0]])

    for k in range(len(h)):
        ax_p.fill_between(
            [r_edges[k], r_edges[k + 1]], 0.0, h[k], color=ZONE_HEX[k], alpha=0.22, zorder=2
        )
    xs_s, ys_s = [0.0], [h[0]]
    for k in range(len(h)):
        xs_s.extend([r[k], r[k]])
        ys_s.extend([h[k], h_vals[k + 1]])
    xs_s.append(1.45)
    ys_s.append(0.0)
    ax_p.plot(xs_s, ys_s, color=HEX_NAVY, lw=2.3, zorder=4, label="4-ring CIRC SiO₂ profile")

    ax_p.axhline(0.0, color=HEX_SLATE_MID, lw=0.9, ls="-", zorder=1)
    ax_p.axvline(1.220, color=HEX_BLUE, lw=1.1, ls=":", zorder=2)
    ax_p.text(
        1.235, 1.85, "1st Airy Null\n(1.22 λ/D)",
        fontsize=7.6, color=HEX_BLUE, fontweight="bold", va="top",
    )

    lbl_pos = ((-0.28, "top"), (0.16, "bottom"), (-0.28, "top"), (0.16, "bottom"))
    for k, (dy_off, va) in enumerate(lbl_pos):
        rm = 0.5 * (r_edges[k] + r_edges[k + 1])
        ax_p.text(
            rm, h[k] + dy_off, f"Z{k+1}\n{h[k]:+.2f}",
            ha="center", va=va, fontsize=7.4, fontweight="bold", color=ZONE_HEX[k],
        )

    ax_a = ax_p.twinx()
    r_airy = np.linspace(0.0, 1.45, 300)
    z_a = math.pi * r_airy
    airy_i = np.where(z_a > 1.0e-10, (2.0 * j1(z_a) / np.maximum(z_a, 1.0e-30)) ** 2, 1.0)
    ax_a.fill_between(r_airy, 0.0, airy_i, color="#60A5FA", alpha=0.14, zorder=0)
    ax_a.plot(
        r_airy, airy_i, color=HEX_BLUE, lw=1.35, ls="-.", alpha=0.75, label="Airy PSF (1.65 μm)"
    )
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_ylabel("Norm. Airy PSF Intensity", fontsize=8.5, color=HEX_BLUE)
    ax_a.tick_params(axis="y", colors=HEX_BLUE, labelsize=8.0)

    ax_top = ax_p.secondary_xaxis("top", functions=(lambda x: x * 82.5, lambda x: x / 82.5))
    ax_top.set_xlabel(
        "Physical Radius at F/50 [μm]  (1 λ₁.₆₅/D = 82.5 μm)",
        fontsize=8.2, color=HEX_SLATE_MID,
    )
    ax_top.tick_params(labelsize=7.8, colors=HEX_SLATE_MID)

    ax_p.set_xlim(0.0, 1.45)
    ax_p.set_ylim(-3.15, 3.35)
    ax_p.set_xlabel("Mask Radius r [λ₁.₆₅ / D]", fontsize=8.8)
    ax_p.set_ylabel("SiO₂ Step Height h(r) [μm]", fontsize=8.8)
    ax_p.tick_params(labelsize=8.2)
    ax_p.grid(True, ls=":", color=HEX_BORDER, alpha=0.8)
    ax_p.set_title(
        "(b) Dimensioned Radial Etch Profile & On-Axis Airy Core",
        fontsize=10.5, fontweight="bold", color=HEX_NAVY, pad=26,
    )
    h1_l, l1_l = ax_p.get_legend_handles_labels()
    h2_l, l2_l = ax_a.get_legend_handles_labels()
    ax_p.legend(h1_l + h2_l, l1_l + l2_l, loc="lower right", fontsize=7.5, framealpha=0.93)

    # Panel (c): Broadband SiO2 Phase Dispersion (1.0 - 1.8 um)
    ax_ph = fig.add_subplot(gs[1, 1])
    lams = np.linspace(1.0, 1.8, 161)
    k_sio2 = oc.k_sio2_rad_per_um(lams)
    for k in range(len(h)):
        phi_pi = (k_sio2 * h[k]) / math.pi
        ax_ph.plot(
            lams, phi_pi, color=ZONE_HEX[k], lw=2.1,
            label=f"Z{k+1}: r=[{r_edges[k]:.3f}, {r_edges[k+1]:.3f}], h={h[k]:+.3f} μm",
        )
    ax_ph.axhline(0.0, color=HEX_SLATE_MID, lw=0.9)
    for m_pi in (-2.0, -1.0, 1.0, 2.0):
        ax_ph.axhline(m_pi, color=HEX_BORDER, lw=0.8, ls="--")
    ax_ph.axvline(1.65, color=HEX_NAVY, lw=1.0, ls=":")
    ax_ph.text(1.658, 2.38, "λ_ref=1.65 μm", fontsize=7.5, color=HEX_NAVY, fontweight="bold")
    ax_ph.set_xlim(1.0, 1.8)
    ax_ph.set_ylim(-2.55, 2.65)
    ax_ph.set_xlabel("Wavelength λ [μm]  (Malitson 1965 Fused Silica)", fontsize=8.8)
    ax_ph.set_ylabel("Optical Phase Shift Δφ(λ) / π", fontsize=8.8)
    ax_ph.tick_params(labelsize=8.2)
    ax_ph.grid(True, ls=":", color=HEX_BORDER, alpha=0.8)
    ax_ph.set_title(
        "(c) Broadband SiO₂ Chromatic Phase Shift (1.0–1.8 μm)",
        fontsize=10.5, fontweight="bold", color=HEX_NAVY, pad=8,
    )
    ax_ph.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.4, framealpha=0.94)
    ax_ph.text(
        0.985, 0.04,
        f"T_core(1.0/1.5/2.0 λ/D): {100*design['t_core_1p0']:.1f}% / "
        f"{100*design['t_core_1p5']:.1f}% / {100*design['t_core_2p0']:.1f}%\n"
        f"Stage-1 Mean C_Lyot [1,4]: {design['mean_c']:.2e}  |  R_L = {design['r_lyot']:.2f}",
        transform=ax_ph.transAxes, ha="right", va="bottom", fontsize=7.3, color=HEX_NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F0FDFA", "ec": HEX_TEAL, "alpha": 0.94},
    )

    fig.suptitle(
        "Broadband 4-Ring Fused-Silica (SiO₂) CIRC Focal Plane Mask — 3D Geometry & Optics",
        fontsize=15.0, fontweight="bold", color=HEX_NAVY, y=0.976,
    )
    fig.subplots_adjust(left=0.02, right=0.955, top=0.848, bottom=0.062)
    fig.savefig(OUT_SHEET_PNG, dpi=260, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Render all CIRC 3D views, phase dispersion plot, and system schematic."""
    t0 = time.perf_counter()
    design = load_circ_design()

    az = math.radians(-63.0)
    el = math.radians(36.5)
    dist = 4.60
    eye = (
        dist * math.cos(el) * math.cos(az),
        dist * math.cos(el) * math.sin(az),
        dist * math.sin(el) - 0.04,
    )
    cam = Camera3D(
        eye=eye, target=(0.0, 0.0, -0.05), fov_y_deg=32.0, width=1600, height=1120
    )
    print(f"Rendering 2x2 SSAA analytic ray-traced 3D view ({cam.width}x{cam.height})...")
    img = render_3d_scene(design, cam, ssaa=2)
    print(f"  Ray tracing complete in {time.perf_counter() - t0:.2f} s")

    save_hero_and_slide_views(img, cam, design)
    save_engineering_sheet(img, cam, design)
    save_phase_dispersion_plot(design)
    save_system_layout_schematic(design)
    for p in (OUT_HERO_PNG, OUT_SLIDE_PNG, OUT_SHEET_PNG, OUT_LAYOUT_PNG, OUT_PHASE_PNG):
        print(f"Wrote {p}")
    print(f"Total runtime: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
