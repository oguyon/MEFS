#!/usr/bin/env python3
"""Render 3D visualizations and animations for the 4-ring SiO2 CIRC/MEFS system.

Generates:
  1. 3D Rotating CIRC Focal-Plane Mask Cutaway Turntable:
     - output/videos/02_circ_fpm_3d_turntable.mp4 (1280x720, 18 fps, 72 frames)
     - output/figures/anim_circ_fpm_3d_turntable.gif (720x405, 15 fps)
     - output/figures/panels/verify_turntable_f0.png, verify_turntable_f24.png
  2. Static High-Res 3D Panels (output/figures/panels/):
     - fig3d_dm_inner_1p4.png (Dual-DM 3D relief at rho = 1.4 l_1.65/D)
     - fig3d_dm_outer_3p8.png (Dual-DM 3D relief at rho = 3.8 l_1.65/D)
     - fig3d_optical_relay_bench.png (3D isometric Fresnel optical-bench layout)
  3. 3D Animated Dark-Hole Carving Movie (Flat DM -> Dual DM, log10 PSF):
     - output/videos/03_3d_darkhole_carving.mp4 (1280x720, 16 fps, 64 frames)
     - output/figures/anim_3d_darkhole_carving.gif (720x405, 12 fps)
     - output/figures/panels/verify_dh3d_flat.png, verify_dh3d_dual.png
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Wedge
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.special import j1

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import optics_core as oc  # noqa: E402
import render_circ_fpm_3d as r3d  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PANEL_DIR = FIG_DIR / "panels"
VIDEO_DIR = OUT_DIR / "videos"

STAGE1_JSON = OUT_DIR / "stage1_fpm_bandavg.json"
STAGE3_JSON = OUT_DIR / "stage3_dm_summary.json"
STAGE3_NPZ = OUT_DIR / "stage3_dm_shapes.npz"

# HWO26 editorial palette
HEX_NAVY = "#0F2942"
HEX_NAVY_MID = "#1B365D"
HEX_BLUE = "#2563EB"
HEX_TEAL = "#0D9488"
HEX_CYAN = "#06B6D4"
HEX_CYAN_BRIGHT = "#22D3EE"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#C83E2B"
HEX_PURPLE = "#7C3AED"
HEX_EMERALD = "#10B981"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_SLATE_LIGHT = "#F1F5F9"
HEX_BORDER = "#CBD5E1"

# Turntable geometry & reference lighting
TURNTABLE_W = 1280
TURNTABLE_H = 720
TURNTABLE_N = 72
TURNTABLE_FPS = 18
TURNTABLE_GIF_FPS = 15
TURNTABLE_ELEV_DEG = 29.0
TURNTABLE_DIST = 5.22
TURNTABLE_AZ_START_DEG = -63.0

# Dark-hole carving animation constants
DH_W = 1280
DH_H = 720
DH_N = 64
DH_FPS = 16
DH_GIF_FPS = 12
DH_IRHO = 10  # rho = 3.0 l_1.65/D (30.0x full-band, 36.6x at 1.362 um)
DH_ZMIN = -7.0
DH_ZMAX = -2.0

# Worker globals for fast ProcessPoolExecutor execution
_TURN_STATE: dict[str, Any] = {}
_DH_STATE: dict[str, Any] = {}


# -----------------------------------------------------------------------------
# Shared Encoding & Geometry Helpers
# -----------------------------------------------------------------------------
def _rot_z(vec: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate 3-vector around world Z-axis by angle_rad."""
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    return np.array(
        [
            ca * vec[0] - sa * vec[1],
            sa * vec[0] + ca * vec[1],
            vec[2],
        ],
        dtype=np.float64,
    )


def _fig_to_rgb(fig: Figure) -> np.ndarray:
    """Render Agg Matplotlib Figure directly to contiguous (H, W, 3) uint8 RGB."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    return np.ascontiguousarray(buf[:, :, :3])


def _encode_mp4_from_frames(
    frames: list[np.ndarray],
    out_mp4: Path,
    fps: int,
    crf: int = 18,
) -> None:
    """Encode list of (H, W, 3) uint8 RGB frames into faststart H.264 MP4."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    h, w, _ = frames[0].shape
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encoding failed (rc={rc}) for {out_mp4}")


def _encode_gif_target_mb(
    src_mp4: Path,
    out_gif: Path,
    width: int,
    height: int,
    fps: int,
    min_mb: float = 2.0,
    max_mb: float = 3.5,
) -> float:
    """Encode 2-pass palettegen/paletteuse GIF tuned into [min_mb, max_mb]."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    # Candidate quality ladder: (stats_mode, max_col, dither, bscale, diff_mode, extra_flags)
    profiles = (
        ("full", 256, "floyd_steinberg", None, "none", ("-gifflags", "-transdiff")),
        ("full", 256, "sierra2_4a", None, "none", ("-gifflags", "-transdiff")),
        ("full", 256, "floyd_steinberg", None, "none", ()),
        ("full", 256, "sierra2_4a", None, "rectangle", ()),
        ("diff", 256, "bayer", 2, "rectangle", ()),
        ("diff", 256, "bayer", 3, "rectangle", ()),
        ("diff", 224, "bayer", 3, "rectangle", ()),
        ("diff", 192, "bayer", 4, "rectangle", ()),
        ("diff", 160, "bayer", 4, "rectangle", ()),
        ("diff", 128, "bayer", 5, "rectangle", ()),
    )

    def run_pass(
        stats_mode: str,
        max_col: int,
        dither: str,
        bscale: int | None,
        diff_mode: str,
        extra_flags: tuple[str, ...],
    ) -> float:
        with tempfile.TemporaryDirectory() as tmpd:
            pal = Path(tmpd) / "pal.png"
            vf1 = (
                f"fps={fps},scale={width}:{height}:flags=lanczos,"
                f"palettegen=max_colors={max_col}:stats_mode={stats_mode}"
            )
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(src_mp4), "-vf", vf1, str(pal)],
                check=True,
            )
            if dither == "bayer" and bscale is not None:
                duse = f"dither=bayer:bayer_scale={bscale}:diff_mode={diff_mode}"
            else:
                duse = f"dither={dither}:diff_mode={diff_mode}"
            vf2 = (
                f"fps={fps},scale={width}:{height}:flags=lanczos[x];"
                f"[x][1:v]paletteuse={duse}"
            )
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src_mp4),
                    "-i",
                    str(pal),
                    "-lavfi",
                    vf2,
                    *extra_flags,
                    "-loop",
                    "0",
                    str(out_gif),
                ],
                check=True,
            )
        return out_gif.stat().st_size / (1024.0 * 1024.0)

    # Start with balanced crisp bayer_scale=3, then adapt smoothly into [min_mb, max_mb]
    best_profile = profiles[5]
    size_mb = run_pass(*best_profile)
    if min_mb <= size_mb <= max_mb:
        return size_mb

    if size_mb > max_mb:
        for prof in profiles[6:]:
            size_mb = run_pass(*prof)
            if size_mb <= max_mb:
                return size_mb
        return size_mb

    # Below min_mb: step up to richer full-palette dithering until within [min_mb, max_mb]
    for prof in (profiles[4], profiles[3], profiles[2], profiles[1], profiles[0]):
        cand_mb = run_pass(*prof)
        if min_mb <= cand_mb <= max_mb:
            return cand_mb
        if cand_mb <= max_mb:
            size_mb = cand_mb
            best_profile = prof
    run_pass(*best_profile)
    return out_gif.stat().st_size / (1024.0 * 1024.0)


# -----------------------------------------------------------------------------
# Deliverable 1: 3D Rotating CIRC Focal-Plane Mask Cutaway Turntable
# -----------------------------------------------------------------------------
def _shade_chunk_turntable(
    o: np.ndarray,
    d: np.ndarray,
    r_edges: np.ndarray,
    z_levels: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    l3: np.ndarray,
) -> np.ndarray:
    """Compute fused-silica optical shading with camera-rigged 3-point lights."""
    hit = r3d._intersect_solid(o, d, r_edges, z_levels)
    kind = hit["kind"]
    pos = hit["pos"]
    nrm = hit["normal"]
    zone = hit["zone"]

    # Bright studio gradient backdrop
    bg_t = np.clip(0.5 * (d[:, 2] + 0.55), 0.0, 1.0)
    rgb = (1.0 - bg_t[:, None]) * np.array([0.935, 0.958, 0.985]) + bg_t[:, None] * np.array(
        [0.992, 0.996, 1.0]
    )

    # Studio floor plane with soft cast shadow & contact occlusion
    miss = kind == 0
    if np.any(miss):
        dm = d[miss]
        om = o[miss]
        dz_m = dm[:, 2]
        m_fl = dz_m < -1.0e-6
        if np.any(m_fl):
            i_fl = np.flatnonzero(miss)[m_fl]
            t_fl = (r3d.FLOOR_Z_LD - om[m_fl, 2]) / dz_m[m_fl]
            ok_fl = t_fl > 0.0
            if np.any(ok_fl):
                i_fl = i_fl[ok_fl]
                t_fl = t_fl[ok_fl]
                pf = o[i_fl] + t_fl[:, None] * d[i_fl]
                rf = np.hypot(pf[:, 0], pf[:, 1])
                fade = np.exp(-0.22 * (rf ** 2))
                fl_col = 0.985 - 0.055 * (1.0 - fade[:, None])

                sh_hit = r3d._intersect_solid(
                    pf + 1.0e-4 * np.array([0.0, 0.0, 1.0]),
                    np.broadcast_to(l1, pf.shape),
                    r_edges,
                    z_levels,
                )
                in_sh = sh_hit["kind"] > 0
                sh_tint = np.where(
                    in_sh[:, None],
                    np.array([0.81, 0.87, 0.93]),
                    np.array([1.0, 1.0, 1.0]),
                )
                ao_c = 1.0 - 0.24 * np.exp(-((rf - r3d.R_SUBSTRATE_LD) / 0.14) ** 2) * (
                    ~r3d._in_cutaway(np.arctan2(pf[:, 1], pf[:, 0]))
                )
                rgb[i_fl] = np.clip(fl_col * sh_tint * ao_c[:, None], 0.0, 1.0)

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

    sh_o = ph + 2.5e-4 * nh
    sh_d = np.broadcast_to(l1, ph.shape)
    sh_res = r3d._intersect_solid(sh_o, sh_d, r_edges, z_levels, t_min=1.0e-4)
    vis1 = np.where(sh_res["kind"] > 0, 0.36, 1.0)

    base = np.empty((len(ih), 3), dtype=np.float64)
    for z_id, col in r3d.ZONE_RGB.items():
        mz = zh == z_id
        if np.any(mz):
            base[mz] = col

    rr = np.hypot(ph[:, 0], ph[:, 1])
    pz = ph[:, 2]

    # Cutaway cross-section face with h=0 datum and zone boundaries
    is_cut = kh == 3
    if np.any(is_cut):
        depth_t = np.clip((pz[is_cut] - r3d.Z_BOTTOM_LD) / (0.34 - r3d.Z_BOTTOM_LD), 0.0, 1.0)
        bulk_col = (1.0 - depth_t[:, None]) * np.array([0.46, 0.62, 0.78]) + depth_t[
            :, None
        ] * np.array([0.78, 0.89, 0.96])
        z_top_c, _ = r3d._zone_height_z(rr[is_cut], r_edges, z_levels)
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

    # Airy-null reference rings on outer flat SiO2 wafer
    is_sub_top = (kh == 1) & (zh == 4)
    if np.any(is_sub_top):
        r_st = rr[is_sub_top]
        z_airy = math.pi * r_st
        airy_i = (2.0 * j1(z_airy) / np.maximum(z_airy, 1.0e-12)) ** 2
        sub_col = base[is_sub_top] + 0.14 * airy_i[:, None] * np.array([0.45, 0.72, 1.0])
        phi_st = np.arctan2(ph[is_sub_top, 1], ph[is_sub_top, 0])
        ring_airy = (np.abs(r_st - 1.220) < 0.0078) & (np.sin(24.0 * phi_st) > -0.15)
        sub_col = np.where(ring_airy[:, None], np.array([0.14, 0.33, 0.62]), sub_col)
        ring_1 = (np.abs(r_st - 1.000) < 0.0055) & (np.sin(32.0 * phi_st) > 0.25)
        sub_col = np.where(ring_1[:, None], np.array([0.36, 0.48, 0.60]), sub_col)
        base[is_sub_top] = np.clip(sub_col, 0.0, 1.0)

    is_wall = kh == 2
    if np.any(is_wall):
        base[is_wall] = base[is_wall] * 0.84 + np.array([0.05, 0.08, 0.12])

    ao = np.ones(len(ih), dtype=np.float64)
    for k_tr in (0, 2):
        mt = (kh == 1) & (zh == k_tr)
        if np.any(mt):
            d_edge = np.minimum(
                np.abs(rr[mt] - r_edges[k_tr + 1]),
                np.abs(rr[mt] - r_edges[k_tr]) if k_tr > 0 else 9.0,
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
            0.35 * ao[:, None]
            + 0.55 * diff1[:, None] * np.array([1.00, 0.99, 0.97])
            + 0.24 * diff2[:, None] * np.array([0.84, 0.92, 1.00])
            + 0.17 * diff3[:, None] * np.array([0.92, 0.96, 1.00])
        )
        + 0.42 * spec1[:, None] * np.array([1.00, 0.99, 0.97])
        + 0.18 * spec2[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.22 * spec3[:, None] * np.array([0.90, 0.96, 1.00])
        + 0.34 * fresnel[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.20 * rim_glint[:, None] * np.array([0.95, 0.98, 1.00])
    )
    rgb[ih] = np.clip(lit, 0.0, 1.0)
    return rgb


def _render_turntable_raytrace(
    r_edges: np.ndarray,
    z_levels: np.ndarray,
    cam: r3d.Camera3D,
    orbit_rad: float,
    ssaa: int = 2,
) -> np.ndarray:
    """Ray-trace single turntable frame with studio lights rotating in camera frame."""
    l1_0 = np.array([0.52, -0.34, 0.78], dtype=np.float64)
    l1_0 /= np.linalg.norm(l1_0)
    l2_0 = np.array([-0.74, -0.45, 0.50], dtype=np.float64)
    l2_0 /= np.linalg.norm(l2_0)
    l3_0 = np.array([-0.22, 0.78, 0.58], dtype=np.float64)
    l3_0 /= np.linalg.norm(l3_0)

    l1 = _rot_z(l1_0, orbit_rad)
    l2 = _rot_z(l2_0, orbit_rad)
    l3 = _rot_z(l3_0, orbit_rad)

    w_hi = cam.width * ssaa
    h_hi = cam.height * ssaa
    u = ((np.arange(w_hi, dtype=np.float64) + 0.5) / w_hi) * 2.0 - 1.0
    v = 1.0 - ((np.arange(h_hi, dtype=np.float64) + 0.5) / h_hi) * 2.0
    uu, vv = np.meshgrid(u, v, indexing="xy")

    sx = (uu * (cam.tan_half * cam.aspect)).ravel()
    sy = (vv * cam.tan_half).ravel()
    n_tot = len(sx)
    out = np.empty((n_tot, 3), dtype=np.float64)

    chunk = 460_800
    for i0 in range(0, n_tot, chunk):
        i1 = min(i0 + chunk, n_tot)
        dirs = (
            cam.fwd[None, :]
            + sx[i0:i1, None] * cam.right[None, :]
            + sy[i0:i1, None] * cam.up[None, :]
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        orig = np.broadcast_to(cam.eye, dirs.shape)
        out[i0:i1] = _shade_chunk_turntable(orig, dirs, r_edges, z_levels, l1, l2, l3)

    img_hi = out.reshape(h_hi, w_hi, 3)
    img = img_hi.reshape(cam.height, ssaa, cam.width, ssaa, 3).mean(axis=(1, 3))
    return np.clip(img ** (1.0 / 1.12), 0.0, 1.0)


def _init_turntable_worker(design: dict[str, Any]) -> None:
    """Initialize turntable worker state once per process."""
    _TURN_STATE["design"] = design
    _TURN_STATE["r_edges"] = np.concatenate([[0.0], design["radii_ld"], [r3d.R_SUBSTRATE_LD]])
    _TURN_STATE["z_levels"] = np.concatenate(
        [design["heights_um"] * r3d.Z_SCALE_LD_PER_UM, [0.0]]
    )


def _render_turntable_frame(frame_idx: int) -> tuple[int, np.ndarray]:
    """Render one 1280x720 turntable frame with clean HUD header & azimuth gauge."""
    design = _TURN_STATE["design"]
    r_edges = _TURN_STATE["r_edges"]
    z_levels = _TURN_STATE["z_levels"]

    orbit_deg = (360.0 * frame_idx) / TURNTABLE_N
    orbit_rad = math.radians(orbit_deg)
    az_rad = math.radians(TURNTABLE_AZ_START_DEG) + orbit_rad
    el_rad = math.radians(TURNTABLE_ELEV_DEG)

    eye = (
        TURNTABLE_DIST * math.cos(el_rad) * math.cos(az_rad),
        TURNTABLE_DIST * math.cos(el_rad) * math.sin(az_rad),
        TURNTABLE_DIST * math.sin(el_rad) - 0.14,
    )
    cam = r3d.Camera3D(
        eye=eye,
        target=(0.0, 0.0, -0.10),
        fov_y_deg=31.0,
        width=TURNTABLE_W,
        height=TURNTABLE_H,
    )
    img = _render_turntable_raytrace(r_edges, z_levels, cam, orbit_rad, ssaa=2)

    fig = Figure(figsize=(TURNTABLE_W / 100.0, TURNTABLE_H / 100.0), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(img, interpolation="nearest")
    ax.set_xlim(0, TURNTABLE_W)
    ax.set_ylim(TURNTABLE_H, 0)
    ax.axis("off")

    # Top minimal translucent studio header bar
    hdr = FancyBboxPatch(
        (20, 14),
        TURNTABLE_W - 40,
        74,
        boxstyle="round,pad=0.0,rounding_size=10",
        fc=(1.0, 1.0, 1.0, 0.90),
        ec=HEX_BORDER,
        lw=1.3,
        zorder=5,
    )
    ax.add_patch(hdr)
    ax.text(
        40,
        41,
        "4-Ring Fused-Silica (SiO₂) CIRC Focal-Plane Mask — 360° Cutaway Turntable",
        fontsize=15.0,
        fontweight="bold",
        color=HEX_NAVY,
        va="center",
        ha="left",
        zorder=6,
    )
    ax.text(
        40,
        69,
        f"r₄ = {design['r_outer_ld']:.3f} λ₁.₆₅/D   |   "
        f"h_PV = {design['h_pv_um']:.3f} μm   |   "
        f"IWA₅₀ = {design['iwa50_ld']:.3f} λ/D   |   "
        f"R_L = {design['r_lyot']:.2f}   |   102° Cutaway (Elev {TURNTABLE_ELEV_DEG:.0f}°)",
        fontsize=10.3,
        color=HEX_SLATE_MID,
        va="center",
        ha="left",
        zorder=6,
    )

    # Live rotating azimuth dial + monospace angle pill (top-right inside header)
    dial_x, dial_y, dial_r = TURNTABLE_W - 208, 51, 21
    ax.add_patch(
        Circle(
            (dial_x, dial_y),
            dial_r,
            fc="#EFF6FF",
            ec=HEX_NAVY_MID,
            lw=1.5,
            zorder=6,
        )
    )
    # Show 102-deg cutaway wedge rotating smoothly on mini top-down compass
    w_start = -114.0 - orbit_deg
    w_end = -12.0 - orbit_deg
    ax.add_patch(
        Wedge(
            (dial_x, dial_y),
            dial_r - 2.0,
            w_end,
            w_start + 360.0,
            fc="#93C5FD",
            ec="none",
            alpha=0.85,
            zorder=7,
        )
    )
    ax.add_patch(Circle((dial_x, dial_y), 7.0, fc=HEX_TEAL, ec="white", lw=0.8, zorder=8))
    ax.text(
        dial_x + 32,
        40,
        "AZIMUTH",
        fontsize=8.2,
        fontweight="bold",
        color=HEX_SLATE_MID,
        va="center",
        ha="left",
        zorder=7,
    )
    ax.text(
        dial_x + 32,
        62,
        f"{orbit_deg:05.1f}°",
        fontsize=13.5,
        fontweight="bold",
        family="monospace",
        color=HEX_NAVY,
        va="center",
        ha="left",
        zorder=7,
    )

    # Compact bottom legend bar for all 4 zones + Airy-null ring
    leg_box = FancyBboxPatch(
        (20, TURNTABLE_H - 54),
        TURNTABLE_W - 40,
        38,
        boxstyle="round,pad=0.0,rounding_size=8",
        fc=(1.0, 1.0, 1.0, 0.90),
        ec=HEX_BORDER,
        lw=1.1,
        zorder=5,
    )
    ax.add_patch(leg_box)
    h_um = design["heights_um"]
    leg_items = (
        (r3d.ZONE_HEX[0], f"Z1 Pit ({h_um[0]:+.3f} μm)"),
        (r3d.ZONE_HEX[1], f"Z2 Ring ({h_um[1]:+.3f} μm)"),
        (r3d.ZONE_HEX[2], f"Z3 Trench ({h_um[2]:+.3f} μm)"),
        (r3d.ZONE_HEX[3], f"Z4 Rim ({h_um[3]:+.3f} μm)"),
        (HEX_NAVY_MID, "Dashed: 1st Airy Null (1.220 λ/D)"),
    )
    xs_leg = (44, 266, 496, 744, 976)
    for x_it, (col_it, txt_it) in zip(xs_leg, leg_items):
        ax.add_patch(
            FancyBboxPatch(
                (x_it, TURNTABLE_H - 42),
                14,
                14,
                boxstyle="round,pad=0.0,rounding_size=3",
                fc=col_it,
                ec="white",
                lw=0.8,
                zorder=6,
            )
        )
        ax.text(
            x_it + 21,
            TURNTABLE_H - 35,
            txt_it,
            fontsize=9.6,
            fontweight="bold",
            color=HEX_SLATE_DARK,
            va="center",
            ha="left",
            zorder=6,
        )

    return frame_idx, _fig_to_rgb(fig)


def render_circ_turntable_animation() -> dict[str, Any]:
    """Render 72-frame 360-deg CIRC FPM cutaway turntable MP4, GIF, and verify PNGs."""
    t0 = time.perf_counter()
    design = r3d.load_circ_design()
    frames: list[np.ndarray | None] = [None] * TURNTABLE_N

    with ProcessPoolExecutor(
        max_workers=36,
        initializer=_init_turntable_worker,
        initargs=(design,),
    ) as pool:
        for idx, rgb in pool.map(_render_turntable_frame, range(TURNTABLE_N)):
            frames[idx] = rgb

    rgb_list = [f for f in frames if f is not None]
    assert len(rgb_list) == TURNTABLE_N

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    v0 = PANEL_DIR / "verify_turntable_f0.png"
    v24 = PANEL_DIR / "verify_turntable_f24.png"
    Image.fromarray(rgb_list[0]).save(v0)
    Image.fromarray(rgb_list[24]).save(v24)

    out_mp4 = VIDEO_DIR / "02_circ_fpm_3d_turntable.mp4"
    out_gif = FIG_DIR / "anim_circ_fpm_3d_turntable.gif"
    _encode_mp4_from_frames(rgb_list, out_mp4, fps=TURNTABLE_FPS, crf=18)
    gif_mb = _encode_gif_target_mb(
        out_mp4, out_gif, width=720, height=405, fps=TURNTABLE_GIF_FPS
    )
    dt = time.perf_counter() - t0
    print(
        f"[1/3] Turntable done in {dt:.1f}s | MP4={out_mp4.stat().st_size/1e6:.2f} MB | "
        f"GIF={gif_mb:.2f} MB"
    )
    return {
        "mp4": out_mp4,
        "gif": out_gif,
        "verify": [v0, v24],
        "n_frames": TURNTABLE_N,
        "gif_mb": gif_mb,
    }


# -----------------------------------------------------------------------------
# Deliverable 2: Static 3D Dual-DM Relief Panels & 3D Optical Relay Bench
# -----------------------------------------------------------------------------
def _eval_dm_polar_and_grad(
    prop: oc.DualDmCpmPropagator,
    act_um: np.ndarray,
    nr: int = 84,
    nphi: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Gaussian-coupled DM surface [nm] & (dz/dx, dz/dy) on r <= 16 mm."""
    pitch = 2.0 / prop.n_act
    act_c = (np.arange(prop.n_act, dtype=np.float64) - 0.5 * (prop.n_act - 1)) * pitch
    sig = pitch / math.sqrt(2.0 * math.log(1.0 / prop.act_coupling))
    # Exact normalization matching DualDmCpmPropagator.g_dm
    g_ref = np.exp(-0.5 * ((prop.coords[:, None] - act_c[None, :]) / sig) ** 2)
    norm_g = float(np.max(np.sum(g_ref, axis=1)))

    r_norm = np.linspace(0.0, 1.0, nr)
    phi = np.linspace(0.0, 2.0 * math.pi, nphi)
    rr, pp = np.meshgrid(r_norm, phi, indexing="ij")
    uu = (rr * np.cos(pp)).ravel()
    vv = (rr * np.sin(pp)).ravel()

    du = uu[:, None] - act_c[None, :]
    dv = vv[:, None] - act_c[None, :]
    gu = np.exp(-0.5 * (du / sig) ** 2) / norm_g
    gv = np.exp(-0.5 * (dv / sig) ** 2) / norm_g
    dgu = -(du / (sig * sig)) * gu
    dgv = -(dv / (sig * sig)) * gv

    # Surface z [nm] and spatial gradients dz/dx_mm, dz/dy_mm [nm/mm]
    act_nm = act_um * 1.0e3
    gv_a = gv @ act_nm.T  # shape (N_pts, n_act)
    z_nm = np.sum(gu * gv_a, axis=1).reshape(nr, nphi)
    dz_du = np.sum(dgu * gv_a, axis=1).reshape(nr, nphi)
    gu_a = gu @ act_nm  # shape (N_pts, n_act)
    dz_dv = np.sum(dgv * gu_a, axis=1).reshape(nr, nphi)

    x_mm = rr * 16.0 * np.cos(pp)
    y_mm = rr * 16.0 * np.sin(pp)
    return x_mm, y_mm, z_nm, dz_du / 16.0, dz_dv / 16.0


def _shade_polar_surface(
    z_nm: np.ndarray,
    dz_dx: np.ndarray,
    dz_dy: np.ndarray,
    cmap: Any,
    vmin: float,
    vmax: float,
    vert_exag: float,
    azdeg: float = 315.0,
    altdeg: float = 42.0,
) -> np.ndarray:
    """Apply crisp LightSource shading using exact Cartesian normals on polar mesh."""
    nx = -dz_dx * vert_exag
    ny = -dz_dy * vert_exag
    nz = np.ones_like(z_nm)
    inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_n
    ny *= inv_n
    nz *= inv_n

    az = math.radians(azdeg)
    al = math.radians(altdeg)
    lx = math.cos(al) * math.cos(az)
    ly = math.cos(al) * math.sin(az)
    lz = math.sin(al)

    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    # Soft studio fill + subtle specular sheen
    hx, hy, hz = lx, ly, lz + 1.0
    h_inv = 1.0 / math.sqrt(hx * hx + hy * hy + hz * hz)
    spec = np.clip(nx * hx * h_inv + ny * hy * h_inv + nz * hz * h_inv, 0.0, 1.0) ** 28.0

    norm_z = np.clip((z_nm - vmin) / max(vmax - vmin, 1.0e-9), 0.0, 1.0)
    rgba = cmap(norm_z)
    rgb = rgba[:, :, :3]
    shade = 0.56 + 0.50 * ndotl
    lit = np.clip(rgb * shade[:, :, None] + 0.16 * spec[:, :, None], 0.0, 1.0)
    out = np.ones_like(rgba)
    out[:, :, :3] = lit
    return out


def _render_dm_3d_pair_panel(
    prop: oc.DualDmCpmPropagator,
    a1_um: np.ndarray,
    a2_um: np.ndarray,
    meta: dict[str, Any],
    out_png: Path,
    c_vmax: float,
    z_lim: tuple[float, float],
    vert_exag: float,
    subtitle_extra: str,
) -> None:
    """Render side-by-side 3D shaded DM1 & DM2 mirror relief PNG with floor contours."""
    fig = Figure(figsize=(14.4, 7.2), dpi=220)
    fig.patch.set_facecolor("white")

    cmap = matplotlib.colormaps["RdBu_r"]
    z_lo, z_hi = z_lim
    z_floor = z_lo

    # Cartesian masked grid strictly for clean base-floor contourf projection
    in_pup = (np.abs(prop.coords) <= 1.05)
    c_idx = np.flatnonzero(in_pup)
    c_mm = prop.coords[c_idx] * 16.0
    xx_c, yy_c = np.meshgrid(c_mm, c_mm, indexing="ij")
    rr_c = np.hypot(xx_c, yy_c)

    dm_specs = (
        (
            0,
            a1_um,
            f"DM1  (z₁ = −3.0 m)  •  RMS {meta['dm1_rms_nm']:.1f} nm  |  "
            f"PV {meta['dm1_pv_nm']:.0f} nm",
            HEX_BLUE,
        ),
        (
            1,
            a2_um,
            f"DM2  (z₂ = +3.0 m)  •  RMS {meta['dm2_rms_nm']:.1f} nm  |  "
            f"PV {meta['dm2_pv_nm']:.0f} nm",
            HEX_TEAL,
        ),
    )

    axes = []
    for col, a_um, title_txt, rim_col in dm_specs:
        left = 0.025 if col == 0 else 0.470
        ax = fig.add_axes([left, 0.055, 0.435, 0.77], projection="3d")
        axes.append(ax)
        ax.set_facecolor("white")

        x_p, y_p, z_p, dzdx, dzdy = _eval_dm_polar_and_grad(prop, a_um)
        fc = _shade_polar_surface(
            z_p, dzdx, dzdy, cmap, -c_vmax, c_vmax, vert_exag=vert_exag
        )
        ax.plot_surface(
            x_p,
            y_p,
            z_p,
            facecolors=fc,
            rstride=1,
            cstride=1,
            linewidth=0.0,
            antialiased=True,
            shade=False,
            zorder=4,
        )

        # Clean pupil-rim trace along r = 16 mm on mirror edge
        ax.plot(
            x_p[-1, :],
            y_p[-1, :],
            z_p[-1, :],
            color=HEX_NAVY,
            lw=1.35,
            alpha=0.85,
            zorder=6,
        )

        # Base-floor filled contour projection masked strictly to 32 mm pupil
        s_full = prop.dm_surface_um(a_um) * 1.0e3
        s_sub = s_full[np.ix_(c_idx, c_idx)].copy()
        s_sub = np.where(rr_c <= 16.05, np.clip(s_sub, -c_vmax, c_vmax), np.nan)
        lvls = np.linspace(-c_vmax, c_vmax, 25)
        ax.contourf(
            xx_c,
            yy_c,
            s_sub,
            levels=lvls,
            zdir="z",
            offset=z_floor,
            cmap=cmap,
            vmin=-c_vmax,
            vmax=c_vmax,
            alpha=0.62,
            zorder=1,
        )
        ax.contour(
            xx_c,
            yy_c,
            s_sub,
            levels=np.linspace(-c_vmax, c_vmax, 9),
            zdir="z",
            offset=z_floor,
            colors=HEX_SLATE_DARK,
            linewidths=0.45,
            alpha=0.45,
            zorder=2,
        )
        # Circular 32 mm pupil boundary on base floor + planet-axis (+x) indicator
        th = np.linspace(0.0, 2.0 * math.pi, 180)
        ax.plot(
            16.0 * np.cos(th),
            16.0 * np.sin(th),
            np.full_like(th, z_floor),
            color=rim_col,
            lw=1.6,
            ls="--",
            alpha=0.90,
            zorder=3,
        )
        ax.plot(
            [0.0, 15.6],
            [0.0, 0.0],
            [z_floor, z_floor],
            color=HEX_NAVY,
            lw=1.6,
            alpha=0.92,
            zorder=8,
        )
        ax.scatter(
            [15.6], [0.0], [z_floor], s=28, marker=">", color=HEX_NAVY, zorder=9
        )
        ax.text(
            13.2,
            -14.0,
            z_floor,
            "+x (Planet)",
            fontsize=8.3,
            fontweight="bold",
            color=HEX_NAVY,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.20",
                "fc": "white",
                "ec": HEX_NAVY,
                "lw": 0.9,
                "alpha": 0.96,
            },
            zorder=15,
        )

        ax.set_xlim(-17.8, 17.8)
        ax.set_ylim(-17.8, 17.8)
        ax.set_zlim(z_lo, z_hi)
        ax.set_box_aspect((1.0, 1.0, 0.62))
        ax.view_init(elev=30.0, azim=-56.0)

        ax.set_xlabel("x [mm]", fontsize=9.8, fontweight="bold", labelpad=8)
        ax.set_ylabel("y [mm]", fontsize=9.8, fontweight="bold", labelpad=8)
        ax.set_zlabel("Surface Height [nm]", fontsize=9.6, fontweight="bold", labelpad=8)
        ax.set_xticks([-16, -8, 0, 8, 16])
        ax.set_yticks([-16, -8, 0, 8, 16])
        ax.tick_params(labelsize=8.4, pad=2)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.965, 0.975, 0.99, 0.78))
            pane.set_edgecolor(HEX_BORDER)
        ax.grid(True, linestyle=":", color=HEX_BORDER, alpha=0.8)
        ax.set_title(title_txt, fontsize=11.4, fontweight="bold", color=HEX_NAVY, pad=6)

    # Shared symmetric vertical colorbar on the right
    cax = fig.add_axes([0.922, 0.16, 0.018, 0.62])
    sm = ScalarMappable(norm=Normalize(vmin=-c_vmax, vmax=c_vmax), cmap=cmap)
    sm.set_array([])
    ext = "both" if z_hi > c_vmax * 1.25 else "neither"
    cb = fig.colorbar(sm, cax=cax, extend=ext)
    cb.set_label("Continuous DM Surface Height [nm]", fontsize=10.2, fontweight="bold")
    cb.ax.tick_params(labelsize=9.0)

    # Editorial title & subtitle
    rho_ld = float(meta["rho_ref_ld"])
    c_gain = float(meta["flat_mean_contrast_100"]) / float(meta["dm_mean_contrast_100"])
    fig.suptitle(
        f"Dual 32×32 DM Continuous Mirror Topography — ρ = {rho_ld:.1f} λ₁.₆₅/D "
        f"({meta['regime']})",
        fontsize=15.0,
        fontweight="bold",
        color=HEX_NAVY,
        y=0.962,
    )
    fig.text(
        0.50,
        0.908,
        f"Gaussian-Coupled Facesheet (20% Coupling, 32 mm Pupil, Δz = 6.0 m Fresnel Relay)  |  "
        f"100-λ Mean DH Contrast Gain: {c_gain:.1f}×  |  {subtitle_extra}",
        ha="center",
        va="center",
        fontsize=10.0,
        color=HEX_SLATE_MID,
    )
    fig.text(
        0.50,
        0.018,
        "Surface shaded via exact Gaussian-derivative normals  •  "
        "Floor projection shows height contours clipped cleanly to the 32 mm circular beam",
        ha="center",
        va="center",
        fontsize=8.8,
        color=HEX_SLATE_MID,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor="white")


def _draw_disk_face(
    ax: Any,
    x0: float,
    radius: float,
    fc: Any,
    ec: str,
    lw: float = 1.2,
    alpha: float = 0.85,
    n_pts: int = 72,
    zorder: int = 5,
) -> None:
    """Draw a circular optical face in plane x = x0 centered at (y=0, z=0)."""
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    verts = [(x0, radius * math.cos(t), radius * math.sin(t)) for t in th]
    poly = Poly3DCollection(
        [verts], facecolors=[fc], edgecolors=[ec], linewidths=lw, alpha=alpha, zorder=zorder
    )
    ax.add_collection3d(poly)


def _draw_beam_frustum(
    ax: Any,
    x_a: float,
    r_a: float,
    x_b: float,
    r_b: float,
    color: str,
    alpha: float = 0.22,
    n_seg: int = 36,
    ray_color: str | None = None,
) -> None:
    """Draw translucent 3D optical beam cone/cylinder between x_a and x_b."""
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    xx = np.vstack([np.full(n_seg + 1, x_a), np.full(n_seg + 1, x_b)])
    yy = np.vstack([r_a * np.cos(th), r_b * np.cos(th)])
    zz = np.vstack([r_a * np.sin(th), r_b * np.sin(th)])
    ax.plot_surface(
        xx, yy, zz, color=color, alpha=alpha, linewidth=0.0, shade=False, antialiased=True
    )
    if ray_color is not None:
        for deg in (0.0, 90.0, 180.0, 270.0):
            rad = math.radians(deg)
            ax.plot(
                [x_a, x_b],
                [r_a * math.cos(rad), r_b * math.cos(rad)],
                [r_a * math.sin(rad), r_b * math.sin(rad)],
                color=ray_color,
                lw=0.85,
                alpha=0.55,
            )


def _draw_dm_mirror_3d(
    ax: Any,
    x0: float,
    radius: float,
    prop: oc.DualDmCpmPropagator,
    act_um: np.ndarray,
    c_vmax: float,
    z_bench: float,
    frame_col: str,
) -> None:
    """Draw a circular DM optic on a mechanical mount with vibrant 3D surface tint."""
    # Optical post mount down to breadboard + anodized outer bezel ring (no solid back occluder)
    ax.plot([x0, x0], [0.0, 0.0], [z_bench, -radius * 1.12], color="#475569", lw=4.8)
    ax.plot(
        [x0, x0], [-0.24, 0.24], [z_bench + 0.02, z_bench + 0.02], color="#1E293B", lw=5.5
    )
    n_seg = 60
    th_b = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    r_out = radius * 1.14
    bezel = []
    for i in range(n_seg):
        t0, t1 = th_b[i], th_b[i + 1]
        bezel.append(
            [
                (x0, radius * math.cos(t0), radius * math.sin(t0)),
                (x0, r_out * math.cos(t0), r_out * math.sin(t0)),
                (x0, r_out * math.cos(t1), r_out * math.sin(t1)),
                (x0, radius * math.cos(t1), radius * math.sin(t1)),
            ]
        )
    ax.add_collection3d(
        Poly3DCollection(
            bezel, facecolors="#334155", edgecolors="#1E293B", linewidths=0.3, alpha=0.95
        )
    )

    # Map actual DM continuous mirror topography onto circular mirror face
    x_mm, y_mm, z_nm, _, _ = _eval_dm_polar_and_grad(prop, act_um, nr=32, nphi=64)
    cmap = matplotlib.colormaps["RdBu_r"]
    norm_z = np.clip((z_nm + c_vmax) / (2.0 * c_vmax), 0.0, 1.0)
    fc = cmap(norm_z)
    yy = (x_mm / 16.0) * radius
    zz = (y_mm / 16.0) * radius
    xx = x0 + 0.11 * np.clip(z_nm / c_vmax, -1.0, 1.0)
    ax.plot_surface(
        xx,
        yy,
        zz,
        facecolors=fc,
        rstride=1,
        cstride=1,
        linewidth=0.0,
        shade=False,
        antialiased=False,
        zorder=10,
    )
    ax.plot(
        np.full_like(th_b, x0 + 0.03),
        radius * np.cos(th_b),
        radius * np.sin(th_b),
        color=frame_col,
        lw=2.2,
        zorder=11,
    )


def _draw_circ_fpm_optic(
    ax: Any,
    x0: float,
    r_wafer: float,
    design: dict[str, Any],
    z_bench: float,
) -> None:
    """Draw translucent 4-ring SiO2 CIRC FPM wafer with color-coded zones."""
    ax.plot([x0, x0], [0.0, 0.0], [z_bench, -r_wafer * 1.12], color="#475569", lw=4.0)
    _draw_disk_face(ax, x0, r_wafer * 1.10, "#E0F2FE", HEX_TEAL, lw=1.6, alpha=0.45)
    radii = design["radii_ld"] / float(design["radii_ld"][-1])
    for k in range(3, -1, -1):
        rk = r_wafer * 0.72 * float(radii[k])
        _draw_disk_face(
            ax,
            x0 + 0.015 * (4 - k),
            rk,
            r3d.ZONE_HEX[k],
            "white",
            lw=0.7,
            alpha=0.92,
        )


def _draw_annular_lyot_stop(
    ax: Any,
    x0: float,
    r_inner: float,
    r_outer: float,
    z_bench: float,
) -> None:
    """Draw metallic circular Lyot stop baffle ring with clear 96% aperture."""
    ax.plot([x0, x0], [0.0, 0.0], [z_bench, -r_outer], color="#475569", lw=4.2)
    n_seg = 64
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    quads = []
    for i in range(n_seg):
        t0, t1 = th[i], th[i + 1]
        quads.append(
            [
                (x0, r_inner * math.cos(t0), r_inner * math.sin(t0)),
                (x0, r_outer * math.cos(t0), r_outer * math.sin(t0)),
                (x0, r_outer * math.cos(t1), r_outer * math.sin(t1)),
                (x0, r_inner * math.cos(t1), r_inner * math.sin(t1)),
            ]
        )
    ring = Poly3DCollection(
        quads, facecolors="#1E293B", edgecolors="#334155", linewidths=0.35, alpha=0.92
    )
    ax.add_collection3d(ring)
    ax.plot(
        np.full_like(th, x0 + 0.02),
        r_inner * np.cos(th),
        r_inner * np.sin(th),
        color=HEX_AMBER,
        lw=2.1,
    )


def _draw_lantern_and_spectrograph(
    ax: Any,
    x_pl: float,
    x_spec: float,
    z_bench: float,
) -> None:
    """Draw 3D MEFS photonic lantern waveguide fan-out into SMF R=500 spectrograph."""
    # Photonic lantern focal-plane capture aperture & tapered glass housing
    ax.plot([x_pl, x_pl], [0.0, 0.0], [z_bench, -0.50], color="#475569", lw=3.8)
    _draw_disk_face(ax, x_pl, 0.44, "#EDE9FE", HEX_PURPLE, lw=1.8, alpha=0.80)
    _draw_disk_face(ax, x_pl + 0.02, 0.24, "#C4B5FD", HEX_CYAN, lw=1.5, alpha=0.92)

    # Fanned 3D single-mode photonic lantern fibers (7 visible glowing strands)
    t_fib = np.linspace(0.0, 1.0, 36)
    s_curve = 0.5 * (1.0 - np.cos(math.pi * t_fib))
    xs = x_pl + (x_spec - x_pl - 0.15) * t_fib
    fib_cols = ("#7C3AED", "#6366F1", "#2563EB", "#06B6D4", "#10B981", "#F59E0B", "#DC2626")
    for k, col in enumerate(fib_cols):
        ang = 2.0 * math.pi * k / len(fib_cols)
        y0, z0 = 0.16 * math.cos(ang), 0.16 * math.sin(ang)
        z_end = -0.66 + 0.22 * k
        y_end = 0.0
        ys = y0 * (1.0 - s_curve) + y_end * s_curve
        zs = z0 * (1.0 - s_curve) + z_end * s_curve
        ax.plot(xs, ys, zs, color=col, lw=2.0, alpha=0.92)

    # SMF R=500 Spectrograph housing box + dispersed rainbow spectrum strip
    x0, x1 = x_spec - 0.15, x_spec + 1.05
    y0, y1 = -0.58, 0.58
    z0, z1 = -0.88, 0.88
    ax.plot(
        [0.5 * (x0 + x1), 0.5 * (x0 + x1)],
        [0.0, 0.0],
        [z_bench, z0],
        color="#475569",
        lw=4.5,
    )
    # Draw 5 structural housing walls (leaving front y=y0 open for glowing spectrum window)
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    box = Poly3DCollection(
        faces,
        facecolors="#1E293B",
        edgecolors="#64748B",
        linewidths=1.0,
        alpha=0.92,
    )
    ax.add_collection3d(box)

    # Front bezel frame + vibrant dispersed R=500 rainbow spectrum bands on y=y0 face
    ax.plot(
        [x0, x1, x1, x0, x0],
        [y0, y0, y0, y0, y0],
        [z0, z0, z1, z1, z0],
        color="#94A3B8",
        lw=1.4,
    )
    spec_cols = ("#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#DC2626")
    for k, scol in enumerate(spec_cols):
        za = -0.66 + k * 0.22
        zb = za + 0.17
        strip = Poly3DCollection(
            [[(x0 + 0.12, y0 - 0.04, za), (x1 - 0.12, y0 - 0.04, za),
              (x1 - 0.12, y0 - 0.04, zb), (x0 + 0.12, y0 - 0.04, zb)]],
            facecolors=[scol],
            edgecolors="white",
            linewidths=0.45,
            alpha=0.98,
        )
        ax.add_collection3d(strip)


def render_optical_relay_bench(
    design: dict[str, Any],
    prop: oc.DualDmCpmPropagator,
    a1_um: np.ndarray,
    a2_um: np.ndarray,
    out_png: Path,
) -> None:
    """Render clean 3D isometric optical-bench layout of full CIRC/MEFS Fresnel relay."""
    fig = Figure(figsize=(15.0, 7.8), dpi=220)
    fig.patch.set_facecolor("white")
    # Oversize mplot3d axes slightly to eliminate empty margin so bench fills ~80% width
    ax = fig.add_axes([-0.14, -0.06, 1.28, 1.00], projection="3d")
    ax.set_facecolor("white")

    z_bench = -1.55
    r_beam = 0.90

    # Optical breadboard table surface + subtle mounting hole grid
    xb0, xb1 = -0.8, 14.8
    yb0, yb1 = -1.48, 1.48
    bench_top = Poly3DCollection(
        [[(xb0, yb0, z_bench), (xb1, yb0, z_bench),
          (xb1, yb1, z_bench), (xb0, yb1, z_bench)]],
        facecolors="#F1F5F9",
        edgecolors="#94A3B8",
        linewidths=1.2,
        alpha=0.95,
    )
    bench_front = Poly3DCollection(
        [[(xb0, yb0, z_bench), (xb1, yb0, z_bench),
          (xb1, yb0, z_bench - 0.22), (xb0, yb0, z_bench - 0.22)]],
        facecolors="#CBD5E1",
        edgecolors="#64748B",
        linewidths=0.9,
        alpha=0.95,
    )
    bench_side = Poly3DCollection(
        [[(xb1, yb0, z_bench), (xb1, yb1, z_bench),
          (xb1, yb1, z_bench - 0.22), (xb1, yb0, z_bench - 0.22)]],
        facecolors="#94A3B8",
        edgecolors="#64748B",
        linewidths=0.9,
        alpha=0.95,
    )
    ax.add_collection3d(bench_top)
    ax.add_collection3d(bench_front)
    ax.add_collection3d(bench_side)
    for xg in np.arange(0.0, 14.5, 1.0):
        ax.plot([xg, xg], [yb0 + 0.12, yb1 - 0.12], [z_bench + 0.005, z_bench + 0.005],
                color="#CBD5E1", lw=0.55, alpha=0.8)
    for yg in (-1.0, -0.5, 0.0, 0.5, 1.0):
        ax.plot([xb0 + 0.15, xb1 - 0.15], [yg, yg], [z_bench + 0.005, z_bench + 0.005],
                color="#CBD5E1", lw=0.55, alpha=0.8)

    # Optical plane axial coordinates along bench X
    x_ent = 0.0
    x_dm1 = 2.05
    x_pup = 3.70
    x_dm2 = 5.35
    x_l1 = 6.50
    x_fpm = 7.95
    x_l2 = 9.40
    x_lyot = 10.35
    x_pl = 12.10
    x_spec = 13.55

    # Optical axis dashed centerline
    ax.plot([-0.7, x_pl], [0.0, 0.0], [0.0, 0.0], color=HEX_NAVY, lw=0.9, ls=":", alpha=0.6)

    # 1. Entrance Pupil (D=6.0 m -> 32 mm beam)
    ax.plot([x_ent, x_ent], [0.0, 0.0], [z_bench, -r_beam * 1.10], color="#475569", lw=4.2)
    _draw_disk_face(ax, x_ent, r_beam * 1.08, "#DBEAFE", HEX_NAVY, lw=2.2, alpha=0.42)
    _draw_beam_frustum(
        ax, -0.65, r_beam, x_ent - 0.05, r_beam, "#60A5FA", alpha=0.16, ray_color=HEX_BLUE
    )

    # Collimated Fresnel beam stopped cleanly shy of DM faces so RdBu_r surface tint pops
    _draw_beam_frustum(
        ax, x_ent + 0.05, r_beam, x_dm1 - 0.12, r_beam, "#3B82F6", alpha=0.15, ray_color=HEX_BLUE
    )
    _draw_beam_frustum(
        ax, x_dm1 + 0.14, r_beam, x_pup - 0.05, r_beam, "#0EA5E9", alpha=0.15, ray_color=HEX_CYAN
    )
    _draw_beam_frustum(
        ax, x_pup + 0.05, r_beam, x_dm2 - 0.12, r_beam, "#0EA5E9", alpha=0.15, ray_color=HEX_CYAN
    )
    _draw_beam_frustum(
        ax, x_dm2 + 0.14, r_beam, x_l1 - 0.05, r_beam, "#06B6D4", alpha=0.16, ray_color=HEX_TEAL
    )

    # 2. DM1 (z1 = -3.0 m) with vibrant real 3D topography tint
    _draw_dm_mirror_3d(ax, x_dm1, r_beam * 1.02, prop, a1_um, 62.0, z_bench, HEX_BLUE)

    # 3. Virtual Pupil Conjugate Plane (z = 0.0 m)
    th = np.linspace(0.0, 2.0 * math.pi, 72)
    ax.plot(
        np.full_like(th, x_pup),
        r_beam * 1.06 * np.cos(th),
        r_beam * 1.06 * np.sin(th),
        color=HEX_NAVY_MID,
        lw=2.0,
        ls="--",
    )
    _draw_disk_face(ax, x_pup, r_beam * 1.04, "#E0F2FE", HEX_NAVY_MID, lw=0.8, alpha=0.18)

    # 4. DM2 (z2 = +3.0 m) with vibrant real 3D topography tint
    _draw_dm_mirror_3d(ax, x_dm2, r_beam * 1.02, prop, a2_um, 62.0, z_bench, HEX_TEAL)

    # Focusing optic -> converging beam cone -> 4-Ring SiO2 CIRC FPM
    _draw_disk_face(ax, x_l1, r_beam * 1.05, "#CFFAFE", "#0284C7", lw=1.3, alpha=0.30)
    _draw_beam_frustum(
        ax, x_l1 + 0.05, r_beam, x_fpm - 0.08, 0.14, "#06B6D4", alpha=0.24, ray_color=HEX_TEAL
    )

    # 5. 4-Ring SiO2 CIRC Focal-Plane Mask at focal waist
    _draw_circ_fpm_optic(ax, x_fpm, 0.76, design, z_bench)

    # Diverging diffracted starlight halo (warm amber) + inner planet cone (teal) -> Collimator
    _draw_beam_frustum(ax, x_fpm + 0.09, 0.18, x_l2 - 0.04, r_beam * 1.18, "#F59E0B", alpha=0.15)
    _draw_beam_frustum(
        ax, x_fpm + 0.09, 0.11, x_l2 - 0.04, r_beam * 0.94, "#14B8A6", alpha=0.22,
        ray_color=HEX_TEAL,
    )
    _draw_disk_face(ax, x_l2, r_beam * 1.14, "#CFFAFE", "#0284C7", lw=1.3, alpha=0.28)
    _draw_beam_frustum(ax, x_l2 + 0.04, r_beam * 1.15, x_lyot - 0.05, r_beam * 1.15, "#F59E0B",
                       alpha=0.14)
    _draw_beam_frustum(ax, x_l2 + 0.04, r_beam * 0.94, x_lyot - 0.05, r_beam * 0.94, "#10B981",
                       alpha=0.22)

    # 6. Lyot Stop (R_L = 0.98) blocking diffracted stellar ring
    _draw_annular_lyot_stop(ax, x_lyot, r_beam * 0.90, r_beam * 1.24, z_bench)

    # Final converging planet beam -> MEFS 3 l_sub/D Photonic Lantern -> SMF R=500 Spectrograph
    _draw_beam_frustum(
        ax, x_lyot + 0.06, r_beam * 0.90, x_pl - 0.06, 0.22, "#10B981", alpha=0.28,
        ray_color=HEX_EMERALD,
    )
    _draw_lantern_and_spectrograph(ax, x_pl, x_spec, z_bench)

    # Highlight symmetric Fresnel propagation span on the optical bench floor
    ax.plot([x_dm1, x_dm2], [-1.26, -1.26], [z_bench + 0.03, z_bench + 0.03],
            color=HEX_BLUE, lw=3.0)
    for xm in (x_dm1, x_pup, x_dm2):
        ax.plot([xm, xm], [-1.34, -1.18], [z_bench + 0.03, z_bench + 0.03],
                color=HEX_BLUE, lw=2.4)

    ax.set_xlim(-0.9, 14.9)
    ax.set_ylim(-1.75, 1.75)
    ax.set_zlim(-1.90, 1.65)
    ax.set_box_aspect((15.8, 3.6, 3.6))
    ax.view_init(elev=21.0, azim=-58.0)
    ax.set_axis_off()

    # Render once to lock 3D projection matrix, then add razor-sharp 2D vector callouts
    fig.canvas = FigureCanvasAgg(fig)
    fig.canvas.draw()

    def proj2d(x: float, y: float, z: float) -> tuple[float, float]:
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        return float(x2), float(y2)

    ax_ov = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_ov.set_xlim(0.0, 1.0)
    ax_ov.set_ylim(0.0, 1.0)
    ax_ov.axis("off")

    def world_to_fig(x: float, y: float, z: float) -> tuple[float, float]:
        x2, y2 = proj2d(x, y, z)
        disp = ax.transData.transform((x2, y2))
        fx, fy = fig.transFigure.inverted().transform(disp)
        return float(fx), float(fy)

    callouts = (
        # Top row callouts neatly aligned above optical train
        (
            (x_ent, 0.0, r_beam * 1.08),
            (0.105, 0.805),
            "1. Entrance Pupil\nD = 6.0 m Unobstructed\n32 mm Collimated Beam",
            HEX_NAVY,
        ),
        (
            (x_pup, 0.0, r_beam * 1.06),
            (0.350, 0.815),
            "3. Pupil Plane (z = 0)\nSymmetric Fresnel Midpoint\nΔz = 6.0 m  (F₁.₆₅ = 103.4)",
            HEX_NAVY_MID,
        ),
        (
            (x_fpm, 0.0, 0.76),
            (0.595, 0.815),
            "5. 4-Ring SiO₂ CIRC FPM\nr₄ = 0.555 λ/D  |  h_PV = 4.86 μm\nIWA₅₀ = 0.585 λ₁.₆₅/D",
            HEX_TEAL,
        ),
        (
            (x_pl, 0.0, 0.44),
            (0.835, 0.805),
            "7. MEFS Photonic Lantern\n3.0 λ_sub/D Aperture\n19–37 Modes × 20 Sub-Bands",
            HEX_PURPLE,
        ),
        # Bottom row callouts neatly aligned below bench
        (
            (x_dm1, 0.0, -r_beam * 1.05),
            (0.185, 0.145),
            "2. DM1  (z₁ = −3.0 m)\n32×32 Continuous Facesheet\nActual 3D Surface Relief Tint",
            HEX_BLUE,
        ),
        (
            (x_dm2, 0.0, -r_beam * 1.05),
            (0.415, 0.145),
            "4. DM2  (z₂ = +3.0 m)\n32×32 Conjugate Pair\nRMS 5–30 nm Stroke",
            HEX_TEAL,
        ),
        (
            (x_lyot, 0.0, -r_beam * 1.24),
            (0.655, 0.145),
            "6. Circular Lyot Stop\nR_L = 0.98 (96.0% Area)\nBlocks Diffracted Star Ring",
            HEX_AMBER,
        ),
        (
            (x_spec + 0.45, 0.0, -0.88),
            (0.885, 0.145),
            "8. SMF Spectrograph\nR = 500  (1.0–1.8 μm)\n1 pix/λ bin, η_sys = 0.25",
            HEX_CRIMSON,
        ),
    )

    for pt3, txt_xy, label, col in callouts:
        fx, fy = world_to_fig(*pt3)
        ax_ov.scatter(
            [fx], [fy], s=40, color=col, edgecolors="white", linewidths=1.3, zorder=8
        )
        ax_ov.annotate(
            label,
            xy=(fx, fy),
            xytext=txt_xy,
            ha="center",
            va="center",
            fontsize=8.7,
            fontweight="bold",
            color=HEX_SLATE_DARK,
            bbox={
                "boxstyle": "round,pad=0.36",
                "fc": "white",
                "ec": col,
                "lw": 1.6,
                "alpha": 0.97,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": col,
                "lw": 1.65,
                "shrinkA": 2,
                "shrinkB": 4,
            },
            zorder=9,
        )

    # Crisp label on the Fresnel relay bracket along bench edge (clear of DM2 leader)
    bx, by = world_to_fig(x_pup - 0.55, -1.36, z_bench + 0.02)
    ax_ov.text(
        bx,
        by - 0.026,
        "Fresnel Relay  Δz = 6.0 m",
        fontsize=8.3,
        fontweight="bold",
        color=HEX_BLUE,
        ha="center",
        va="top",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": HEX_BLUE, "alpha": 0.96},
        zorder=10,
    )

    fig.suptitle(
        "HWO CIRC / MEFS End-to-End 3D Optical Bench & Symmetric Dual-DM Fresnel Relay",
        fontsize=15.0,
        fontweight="bold",
        color=HEX_NAVY,
        y=0.962,
    )
    fig.text(
        0.50,
        0.914,
        "Full Broadband Optical Train (1.0–1.8 μm): Unobstructed 6 m Pupil → "
        "Symmetric Dual-DM Relay (±3.0 m) → 4-Ring SiO₂ FPM → Lyot Stop → "
        "MEFS Photonic Lantern → R = 500 SMF Spectrograph",
        ha="center",
        va="center",
        fontsize=9.6,
        color=HEX_SLATE_MID,
    )
    fig.text(
        0.50,
        0.024,
        "Blue/Cyan: Collimated & converging star+planet beam  •  "
        "Amber halo: Starlight rejected outside Lyot stop R_L = 0.98  •  "
        "Green: Cleared planet light entering MEFS lantern",
        ha="center",
        va="center",
        fontsize=8.7,
        color=HEX_SLATE_MID,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor="white")


def render_static_3d_panels() -> dict[str, Path]:
    """Generate the 3 standalone static high-res 3D PNG panels."""
    t0 = time.perf_counter()
    design = r3d.load_circ_design()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    d3 = np.load(STAGE3_NPZ)

    sel = s1["selected_design"]
    prop = oc.DualDmCpmPropagator(
        np.asarray(sel["radii_ref_ld"], dtype=np.float64),
        np.asarray(sel["heights_um"], dtype=np.float64),
        r_lyot=oc.R_LYOT_DEFAULT,
        n_grid=256,
        n_pup=96,
    )

    p_inner = PANEL_DIR / "fig3d_dm_inner_1p4.png"
    p_outer = PANEL_DIR / "fig3d_dm_outer_3p8.png"
    p_bench = PANEL_DIR / "fig3d_optical_relay_bench.png"

    # 1. Inner separation 1.4 l_1.65/D (ir=2, gentle)
    ir_in = 2
    _render_dm_3d_pair_panel(
        prop=prop,
        a1_um=d3["a1_all_um"][ir_in],
        a2_um=d3["a2_all_um"][ir_in],
        meta=s3["separations"][ir_in],
        out_png=p_inner,
        c_vmax=45.0,
        z_lim=(-62.0, 52.0),
        vert_exag=0.52,
        subtitle_extra="Low-order gentle actuation preserving 98% planet core Strehl",
    )

    # 2. Outer separation 3.8 l_1.65/D (ir=14, deep_dh)
    ir_out = 14
    _render_dm_3d_pair_panel(
        prop=prop,
        a1_um=d3["a1_all_um"][ir_out],
        a2_um=d3["a2_all_um"][ir_out],
        meta=s3["separations"][ir_out],
        out_png=p_outer,
        c_vmax=125.0,
        z_lim=(-205.0, 205.0),
        vert_exag=0.19,
        subtitle_extra="Deep dark-hole actuation with crisp Fresnel edge ridges",
    )

    # 3. 3D Isometric Optical Relay Bench (using deep_dh DM shapes for rich surface tint)
    render_optical_relay_bench(
        design=design,
        prop=prop,
        a1_um=d3["a1_all_um"][ir_out],
        a2_um=d3["a2_all_um"][ir_out],
        out_png=p_bench,
    )

    dt = time.perf_counter() - t0
    print(f"[2/3] Static 3D panels done in {dt:.1f}s")
    return {"inner": p_inner, "outer": p_outer, "bench": p_bench}


# -----------------------------------------------------------------------------
# Deliverable 3: 3D Animated Dark-Hole Carving Movie (Flat DM -> Dual DM)
# -----------------------------------------------------------------------------
def _dh_schedule(frame_idx: int) -> tuple[float, float, str]:
    """Return seamless (alpha, azim_deg, phase_label) for 64-frame 4.0s loop."""
    # Seamless azimuth oscillation: -55 -> -25 -> -55 deg
    az_deg = -40.0 - 15.0 * math.cos(2.0 * math.pi * frame_idx / DH_N)

    # Smooth symmetric hold + cosine ramp schedule:
    # 0..7: hold Flat (alpha=0); 8..27: ease 0->1; 28..43: hold Dual (alpha=1);
    # 44..59: ease 1->0; 60..63: settle Flat (alpha=0)
    if frame_idx <= 7:
        return 0.0, az_deg, "FLAT DM BASELINE"
    if frame_idx <= 27:
        u = (frame_idx - 7) / 20.0
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        return alpha, az_deg, "CARVING DARK HOLE"
    if frame_idx <= 43:
        return 1.0, az_deg, "FULL DUAL-DM WFC"
    if frame_idx <= 59:
        u = (frame_idx - 43) / 16.0
        alpha = 0.5 * (1.0 + math.cos(math.pi * u))
        return alpha, az_deg, "RETURNING TO FLAT"
    return 0.0, az_deg, "FLAT DM BASELINE"


def _init_dh_worker(state: dict[str, Any]) -> None:
    """Initialize DualDmCpmPropagator and precomputed base maps inside worker."""
    prop = oc.DualDmCpmPropagator(
        state["radii_ref"],
        state["heights_um"],
        r_lyot=oc.R_LYOT_DEFAULT,
        n_grid=256,
        n_pup=96,
    )
    _DH_STATE.clear()
    _DH_STATE.update(state)
    _DH_STATE["prop"] = prop
    _DH_STATE["e_star0"] = prop.p_ent.astype(np.complex128)
    xc = state["rho_ref"] * state["sc"]
    _DH_STATE["e_pl0"] = prop.p_ent * np.exp(1j * math.pi * xc * prop.uu)

    # Precompute smooth circular-masked DM thumbnails for live sidebar readout
    in_pup = np.abs(prop.coords) <= 1.02
    c_idx = np.flatnonzero(in_pup)
    c_mm = prop.coords[c_idx] * 16.0
    xx_c, yy_c = np.meshgrid(c_mm, c_mm, indexing="ij")
    rr_c = np.hypot(xx_c, yy_c)
    s1 = prop.dm_surface_um(state["a1_um"])[np.ix_(c_idx, c_idx)] * 1.0e3
    s2 = prop.dm_surface_um(state["a2_um"])[np.ix_(c_idx, c_idx)] * 1.0e3
    _DH_STATE["s1_thumb"] = np.where(rr_c <= 16.0, s1, np.nan)
    _DH_STATE["s2_thumb"] = np.where(rr_c <= 16.0, s2, np.nan)


def _render_dh_frame(frame_idx: int) -> tuple[int, np.ndarray]:
    """Render one 1280x720 3D log10(PSF) dark-hole carving frame."""
    st = _DH_STATE
    prop: oc.DualDmCpmPropagator = st["prop"]
    alpha, az_deg, phase_lbl = _dh_schedule(frame_idx)

    a1 = alpha * st["a1_um"]
    a2 = alpha * st["a2_um"]
    lam_c = st["lam_c"]
    sc = st["sc"]
    cx = st["cx"]
    cy = st["cy"]
    xx = st["xx"]
    yy = st["yy"]
    rho_r = st["rho_ref"]
    r_ap = st["r_ap_ref"]

    # Propagate starlight and 1e-4 off-axis planet through exact Dual-DM + CIRC FPM
    el_s, _ = prop.propagate_to_lyot(st["e_star0"], lam_c, a1, a2, st["z1_m"], st["z2_m"])
    ef_s = prop.propagate_to_focal_grid(el_s, cx * sc, cy * sc)
    i_star = (np.abs(ef_s) ** 2) / prop.i_peak_lyot

    el_p, _ = prop.propagate_to_lyot(st["e_pl0"], lam_c, a1, a2, st["z1_m"], st["z2_m"])
    ef_p = prop.propagate_to_focal_grid(el_p, cx * sc, cy * sc)
    i_planet = (np.abs(ef_p) ** 2) / prop.i_peak_lyot

    dh_mask = ((xx - rho_r) ** 2 + yy ** 2) <= (r_ap ** 2)
    mean_c = float(np.mean(i_star[dh_mask]))
    c_gain = st["flat_mean_c"] / max(mean_c, 1.0e-12)
    pl_peak = float(np.max(i_planet))
    pl_rel_pct = 100.0 * pl_peak / st["flat_pl_peak"]

    z_tot = np.log10(np.maximum(i_star + 1.0e-4 * i_planet, 1.0e-9))
    z_surf = np.clip(z_tot, DH_ZMIN, DH_ZMAX)

    # Crisp shaded inferno 3D topography
    cmap = matplotlib.colormaps["inferno"]
    ls = LightSource(azdeg=315.0, altdeg=46.0)
    rgb_sh = ls.shade(
        z_surf,
        cmap=cmap,
        vert_exag=0.38,
        blend_mode="soft",
        vmin=DH_ZMIN,
        vmax=DH_ZMAX,
    )

    fig = Figure(figsize=(DH_W / 100.0, DH_H / 100.0), dpi=100)
    fig.patch.set_facecolor("white")

    # Main 3D PSF topography axis (left 67% of canvas)
    ax = fig.add_axes([0.005, 0.035, 0.660, 0.845], projection="3d")
    ax.set_facecolor("white")
    ax.plot_surface(
        xx,
        yy,
        z_surf,
        facecolors=rgb_sh,
        rstride=1,
        cstride=1,
        linewidth=0.0,
        antialiased=False,
        shade=False,
        zorder=3,
    )

    # Glowing cyan wireframe ring for the 3.0 l_sub/D MEFS aperture
    th = np.linspace(0.0, 2.0 * math.pi, 144)
    rx = rho_r + r_ap * np.cos(th)
    ry = r_ap * np.sin(th)
    # Bilinear lookup of surface height along the MEFS perimeter so ring sinks live
    ix_f = np.clip((rx - cx[0]) / (cx[1] - cx[0]), 0.0, len(cx) - 1.001)
    iy_f = np.clip((ry - cy[0]) / (cy[1] - cy[0]), 0.0, len(cy) - 1.001)
    i0 = ix_f.astype(np.int32)
    j0 = iy_f.astype(np.int32)
    wx = ix_f - i0
    wy = iy_f - j0
    z_ring = (
        (1.0 - wx) * (1.0 - wy) * z_surf[i0, j0]
        + wx * (1.0 - wy) * z_surf[i0 + 1, j0]
        + (1.0 - wx) * wy * z_surf[i0, j0 + 1]
        + wx * wy * z_surf[i0 + 1, j0 + 1]
    )
    # Upper fixed rim + live surface-draped cyan ring + floor footprint + 8 guide posts
    ax.plot(rx, ry, np.full_like(th, -2.08), color=HEX_CYAN_BRIGHT, lw=4.0, alpha=0.30, zorder=9)
    ax.plot(rx, ry, np.full_like(th, -2.08), color="#0891B2", lw=2.0, alpha=0.98, zorder=10)
    ax.plot(rx, ry, z_ring + 0.06, color=HEX_CYAN_BRIGHT, lw=2.1, alpha=0.95, zorder=10)
    ax.plot(rx, ry, np.full_like(th, DH_ZMIN + 0.03), color=HEX_CYAN_BRIGHT, lw=1.4,
            ls="--", alpha=0.72, zorder=6)
    for k_post in range(8):
        ang = 2.0 * math.pi * k_post / 8.0
        px = rho_r + r_ap * math.cos(ang)
        py = r_ap * math.sin(ang)
        ax.plot([px, px], [py, py], [DH_ZMIN + 0.03, -2.08],
                color=HEX_CYAN_BRIGHT, lw=0.95, ls=":", alpha=0.50, zorder=8)

    # Planet peak beacon pin at (rho_r, 0) & Star axis pin at (0, 0) with crisp pill labels
    ix_p = int(np.argmin(np.abs(cx - rho_r)))
    iy_0 = int(np.argmin(np.abs(cy)))
    z_pl_tip = float(z_surf[ix_p, iy_0])
    ax.plot(
        [rho_r, rho_r],
        [0.0, 0.0],
        [z_pl_tip + 0.05, -2.42],
        color="#10B981",
        lw=2.0,
        alpha=0.96,
        zorder=11,
    )
    ax.scatter(
        [rho_r], [0.0], [z_pl_tip + 0.05], s=46, color="#34D399",
        edgecolors="white", linewidths=1.1, zorder=12,
    )
    ax.text(
        rho_r,
        0.0,
        -2.26,
        "10⁻⁴ Planet",
        fontsize=9.2,
        fontweight="bold",
        color="#047857",
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": HEX_EMERALD, "alpha": 0.94},
        zorder=14,
    )
    ax.plot([0.0, 0.0], [0.0, 0.0], [DH_ZMIN, -2.18], color="#64748B", lw=1.1, ls=":", zorder=7)
    ax.text(
        0.0,
        0.0,
        -2.05,
        "Star",
        fontsize=8.8,
        fontweight="bold",
        color=HEX_NAVY,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": HEX_NAVY, "alpha": 0.92},
        zorder=13,
    )

    ax.set_xlim(float(cx[0]), float(cx[-1]))
    ax.set_ylim(float(cy[0]), float(cy[-1]))
    ax.set_zlim(DH_ZMIN, DH_ZMAX)
    ax.set_box_aspect((1.28, 1.00, 0.72))
    ax.view_init(elev=31.0, azim=az_deg)

    ax.set_xlabel("x [λ₁.₆₅ / D]", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("y [λ₁.₆₅ / D]", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_zlabel("log₁₀(I / I_peak)", fontsize=9.6, fontweight="bold", labelpad=7)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_zticks([-7, -6, -5, -4, -3, -2])
    ax.tick_params(labelsize=8.5, pad=2)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.965, 0.975, 0.99, 0.80))
        pane.set_edgecolor(HEX_BORDER)
    ax.grid(True, linestyle=":", color=HEX_BORDER, alpha=0.8)

    # Vertical inferno colorbar between 3D plot and telemetry sidebar
    cax = fig.add_axes([0.678, 0.14, 0.016, 0.64])
    sm = ScalarMappable(norm=Normalize(vmin=DH_ZMIN, vmax=DH_ZMAX), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("log₁₀(I_star + 10⁻⁴ I_planet)", fontsize=9.2, fontweight="bold")
    cb.ax.tick_params(labelsize=8.4)

    # Right telemetry dashboard sidebar (x in [0.755, 0.982])
    ax_hud = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_hud.set_xlim(0.0, 1.0)
    ax_hud.set_ylim(0.0, 1.0)
    ax_hud.axis("off")

    # Top title banner
    ax_hud.text(
        0.025,
        0.958,
        "Dual-DM Broadband Dark-Hole Carving — 3D Log₁₀(PSF) Topography",
        fontsize=15.0,
        fontweight="bold",
        color=HEX_NAVY,
        va="center",
        ha="left",
    )
    ax_hud.text(
        0.025,
        0.918,
        f"ρ = {rho_r:.1f} λ₁.₆₅/D  |  λ = {lam_c:.3f} μm  |  "
        "Cyan Ring: 3.0 λ_sub/D MEFS Aperture  |  "
        "Injected Planet: 10⁻⁴ Contrast  |  Symmetric Relay (±3.0 m)",
        fontsize=9.8,
        color=HEX_SLATE_MID,
        va="center",
        ha="left",
    )

    # Card 1: State badge & actuation alpha progress bar
    sb_x, sb_w = 0.758, 0.224
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.725),
            sb_w,
            0.155,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC",
            ec=HEX_BORDER,
            lw=1.3,
        )
    )
    pill_col = (
        HEX_SLATE_MID if alpha < 0.02 else (HEX_TEAL if alpha > 0.98 else HEX_BLUE)
    )
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x + 0.014, 0.822),
            sb_w - 0.028,
            0.042,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            fc=pill_col,
            ec="none",
        )
    )
    ax_hud.text(
        sb_x + 0.5 * sb_w,
        0.843,
        phase_lbl,
        fontsize=9.2,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
    )
    ax_hud.text(
        sb_x + 0.016,
        0.788,
        f"DM Actuation  α = {alpha:4.2f}",
        fontsize=10.2,
        fontweight="bold",
        family="monospace",
        color=HEX_NAVY,
        ha="left",
        va="center",
    )
    # Progress track + filled bar
    bar_x, bar_y, bar_w, bar_h = sb_x + 0.016, 0.744, sb_w - 0.032, 0.024
    ax_hud.add_patch(
        FancyBboxPatch(
            (bar_x, bar_y),
            bar_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            fc="#E2E8F0",
            ec=HEX_BORDER,
            lw=0.8,
        )
    )
    if alpha > 0.005:
        ax_hud.add_patch(
            FancyBboxPatch(
                (bar_x, bar_y),
                max(bar_w * alpha, 0.008),
                bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.006",
                fc=pill_col,
                ec="none",
            )
        )

    # Card 2: Live optical metrics readout
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.385),
            sb_w,
            0.318,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC",
            ec=HEX_BORDER,
            lw=1.3,
        )
    )
    ax_hud.text(
        sb_x + 0.016,
        0.678,
        "LIVE WFC METRICS",
        fontsize=9.0,
        fontweight="bold",
        color=HEX_SLATE_MID,
        ha="left",
        va="center",
    )
    dm1_rms_live = alpha * st["dm1_rms_nm"]
    dm2_rms_live = alpha * st["dm2_rms_nm"]
    rows = (
        ("DM1 RMS:", f"{dm1_rms_live:5.1f} nm", HEX_BLUE),
        ("DM2 RMS:", f"{dm2_rms_live:5.1f} nm", HEX_TEAL),
        ("Mean DH C:", f"{mean_c:8.2e}", HEX_NAVY),
        ("Contrast Gain:", f"{c_gain:5.1f}×", HEX_CRIMSON if c_gain > 10.0 else HEX_NAVY),
        ("Planet Peak:", f"{pl_rel_pct:5.1f}%", HEX_EMERALD),
        ("Camera Azim:", f"{az_deg:+5.1f}°", HEX_SLATE_MID),
    )
    for k, (lbl, val, vcol) in enumerate(rows):
        yk = 0.630 - k * 0.044
        ax_hud.text(
            sb_x + 0.016, yk, lbl, fontsize=9.2, color=HEX_SLATE_DARK, ha="left", va="center"
        )
        ax_hud.text(
            sb_x + sb_w - 0.016,
            yk,
            val,
            fontsize=10.0,
            fontweight="bold",
            family="monospace",
            color=vcol,
            ha="right",
            va="center",
        )

    # Card 3: Live DM1 & DM2 circular thumbnails scaling with alpha
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.070),
            sb_w,
            0.292,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC",
            ec=HEX_BORDER,
            lw=1.3,
        )
    )
    ax_hud.text(
        sb_x + 0.5 * sb_w,
        0.338,
        "ACTIVE DUAL-DM SURFACES",
        fontsize=8.6,
        fontweight="bold",
        color=HEX_SLATE_MID,
        ha="center",
        va="center",
    )
    dm_vmax = 85.0
    for idx_m, (x_ax, key_s, lbl_m, ec_m) in enumerate(
        (
            (sb_x + 0.010, "s1_thumb", "DM1 (−3 m)", HEX_BLUE),
            (sb_x + 0.114, "s2_thumb", "DM2 (+3 m)", HEX_TEAL),
        )
    ):
        ax_dm = fig.add_axes([x_ax, 0.105, 0.098, 0.195])
        ax_dm.set_facecolor("#F8FAFC")
        im_arr = (alpha * st[key_s]).T
        ax_dm.imshow(
            im_arr,
            origin="lower",
            extent=(-16.0, 16.0, -16.0, 16.0),
            cmap="RdBu_r",
            vmin=-dm_vmax,
            vmax=dm_vmax,
            interpolation="bilinear",
        )
        ax_dm.add_patch(Circle((0.0, 0.0), 16.0, fill=False, ec=ec_m, lw=1.4))
        ax_dm.set_xlim(-17.0, 17.0)
        ax_dm.set_ylim(-17.0, 17.0)
        ax_dm.set_aspect("equal")
        ax_dm.axis("off")
        ax_hud.text(
            x_ax + 0.049,
            0.092,
            lbl_m,
            fontsize=8.5,
            fontweight="bold",
            color=ec_m,
            ha="center",
            va="center",
        )

    ax_hud.text(
        0.34,
        0.018,
        f"Full-band (1.0–1.8 μm) mean DH gain: 30.0×  •  "
        f"1.362 μm slice gain: {st['dual_gain_136']:.1f}×  •  "
        "10⁻⁴ planet spire emerges cleanly as stellar floor drops",
        fontsize=8.9,
        color=HEX_SLATE_MID,
        ha="center",
        va="center",
    )

    return frame_idx, _fig_to_rgb(fig)


def render_darkhole_carving_animation() -> dict[str, Any]:
    """Render 64-frame 3D dark-hole carving MP4, GIF, and Flat/Dual verify PNGs."""
    t0 = time.perf_counter()
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)
    d3 = np.load(STAGE3_NPZ)

    sel = s1["selected_design"]
    radii = np.asarray(sel["radii_ref_ld"], dtype=np.float64)
    heights = np.asarray(sel["heights_um"], dtype=np.float64)
    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])
    rho_r = float(d3["rhos_ref_ld"][DH_IRHO])
    a1_um = np.asarray(d3["a1_all_um"][DH_IRHO], dtype=np.float64)
    a2_um = np.asarray(d3["a2_all_um"][DH_IRHO], dtype=np.float64)
    meta = s3["separations"][DH_IRHO]

    lam_c = float(oc.build_subbands()[10]["lam_c"])  # 1.362 um center
    sc = oc.LAM_REF_UM / lam_c
    r_ap_ref = oc.MEFS_APERTURE_RADIUS_LD / sc

    cx = np.linspace(-0.55, 5.15, 136)
    cy = np.linspace(-2.25, 2.25, 108)
    xx, yy = np.meshgrid(cx, cy, indexing="ij")

    # Compute Flat-DM & Full-Dual baselines once for live contrast-gain normalization
    prop = oc.DualDmCpmPropagator(radii, heights, r_lyot=oc.R_LYOT_DEFAULT, n_grid=256, n_pup=96)
    e_star0 = prop.p_ent.astype(np.complex128)
    e_pl0 = prop.p_ent * np.exp(1j * math.pi * (rho_r * sc) * prop.uu)
    zeros = np.zeros_like(a1_um)
    dh_mask = ((xx - rho_r) ** 2 + yy ** 2) <= (r_ap_ref ** 2)

    el_s0, _ = prop.propagate_to_lyot(e_star0, lam_c, zeros, zeros, z1_m, z2_m)
    i_s0 = (np.abs(prop.propagate_to_focal_grid(el_s0, cx * sc, cy * sc)) ** 2) / prop.i_peak_lyot
    flat_mean_c = float(np.mean(i_s0[dh_mask]))

    el_s1, _ = prop.propagate_to_lyot(e_star0, lam_c, a1_um, a2_um, z1_m, z2_m)
    i_s1 = (np.abs(prop.propagate_to_focal_grid(el_s1, cx * sc, cy * sc)) ** 2) / prop.i_peak_lyot
    dual_mean_c = float(np.mean(i_s1[dh_mask]))

    el_p0, _ = prop.propagate_to_lyot(e_pl0, lam_c, zeros, zeros, z1_m, z2_m)
    i_p0 = (np.abs(prop.propagate_to_focal_grid(el_p0, cx * sc, cy * sc)) ** 2) / prop.i_peak_lyot
    flat_pl_peak = float(np.max(i_p0))

    state = {
        "radii_ref": radii,
        "heights_um": heights,
        "z1_m": z1_m,
        "z2_m": z2_m,
        "rho_ref": rho_r,
        "a1_um": a1_um,
        "a2_um": a2_um,
        "dm1_rms_nm": float(meta["dm1_rms_nm"]),
        "dm2_rms_nm": float(meta["dm2_rms_nm"]),
        "lam_c": lam_c,
        "sc": sc,
        "r_ap_ref": r_ap_ref,
        "cx": cx,
        "cy": cy,
        "xx": xx,
        "yy": yy,
        "flat_mean_c": flat_mean_c,
        "dual_gain_136": flat_mean_c / max(dual_mean_c, 1.0e-12),
        "flat_pl_peak": flat_pl_peak,
    }

    frames: list[np.ndarray | None] = [None] * DH_N
    with ProcessPoolExecutor(
        max_workers=36,
        initializer=_init_dh_worker,
        initargs=(state,),
    ) as pool:
        for idx, rgb in pool.map(_render_dh_frame, range(DH_N)):
            frames[idx] = rgb

    rgb_list = [f for f in frames if f is not None]
    assert len(rgb_list) == DH_N

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    v_flat = PANEL_DIR / "verify_dh3d_flat.png"
    v_dual = PANEL_DIR / "verify_dh3d_dual.png"
    Image.fromarray(rgb_list[0]).save(v_flat)
    Image.fromarray(rgb_list[32]).save(v_dual)

    out_mp4 = VIDEO_DIR / "03_3d_darkhole_carving.mp4"
    out_gif = FIG_DIR / "anim_3d_darkhole_carving.gif"
    _encode_mp4_from_frames(rgb_list, out_mp4, fps=DH_FPS, crf=18)
    gif_mb = _encode_gif_target_mb(
        out_mp4, out_gif, width=720, height=405, fps=DH_GIF_FPS
    )
    dt = time.perf_counter() - t0
    print(
        f"[3/3] Dark-hole 3D movie done in {dt:.1f}s | "
        f"MP4={out_mp4.stat().st_size/1e6:.2f} MB | GIF={gif_mb:.2f} MB"
    )
    return {
        "mp4": out_mp4,
        "gif": out_gif,
        "verify": [v_flat, v_dual],
        "n_frames": DH_N,
        "gif_mb": gif_mb,
    }


def main() -> None:
    """Build all 3D static panels and 3D animations for the CIRC/MEFS system."""
    t_start = time.perf_counter()
    res_turn = render_circ_turntable_animation()
    res_panels = render_static_3d_panels()
    res_dh = render_darkhole_carving_animation()

    print("\n=== ALL 3D VISUALIZATIONS & ANIMATIONS COMPLETE ===")
    all_paths = [
        res_turn["mp4"],
        res_turn["gif"],
        *res_turn["verify"],
        res_panels["inner"],
        res_panels["outer"],
        res_panels["bench"],
        res_dh["mp4"],
        res_dh["gif"],
        *res_dh["verify"],
    ]
    for p in all_paths:
        sz = p.stat().st_size / (1024.0 * 1024.0)
        print(f"  {p}  ({sz:.2f} MB)")
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
