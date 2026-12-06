#!/usr/bin/env python3
"""Render complete 3D visualizations & animations for the HWO 4QPM/MEFS study.

Reads Stage 1-3 data from `output/*.json` and `output/*.npz` and generates:
  1. Analytic Ray-Traced 3D Ideal Achromatic pi-Step 4QPM Cutaway:
     - output/figures/4qpm_fpm_3d_slide.png (borderless slide-ready render)
     - output/figures/4qpm_fpm_3d_hero.png (standalone titled hero render)
  2. End-to-End 4QPM/MEFS System Layout Schematic:
     - output/figures/fig00_4qpm_system_layout.png
  3. 360-deg 3D 4QPM Mask Cutaway Turntable Animation:
     - output/videos/02_4qpm_fpm_3d_turntable.mp4 (1280x720, 18 fps, 72 frames)
     - output/figures/anim_4qpm_fpm_3d_turntable.gif (720x405, 15 fps, < 6 MB)
     - output/figures/panels/verify_turntable_f0.png, verify_turntable_f24.png
  4. Static High-Res 3D Panels (output/figures/panels/):
     - fig3d_4qpm_optical_relay_bench.png
     - fig3d_4qpm_dm_inner_1p6.png (rho = 1.6 l_1.65/D, 107 Piscium bin)
     - fig3d_4qpm_dm_outer_2p2.png (rho = 2.2 l_1.65/D, peak core-Strehl bin)
  5. 3D Animated Dual-DM Wavefront Sculpting & 4QPM Focal-Plane Movie:
     - output/videos/03_4qpm_3d_wavefront_sculpting.mp4 (1280x720, 16 fps, 64f)
     - output/figures/anim_4qpm_3d_wavefront_sculpting.gif (720x405, 12 fps)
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.special import j1

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import optics_4qpm_core as oc4  # noqa: E402

OUT_DIR = SCRIPT_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
PANEL_DIR = FIG_DIR / "panels"
VIDEO_DIR = OUT_DIR / "videos"

STAGE1_JSON = OUT_DIR / "stage1_4qpm_lyot.json"
STAGE2_JSON = OUT_DIR / "stage2_4qpm_conjugation.json"
STAGE3_JSON = OUT_DIR / "stage3_4qpm_dm_summary.json"
STAGE3_NPZ = OUT_DIR / "stage3_4qpm_dm_shapes.npz"

OUT_HERO_PNG = FIG_DIR / "4qpm_fpm_3d_hero.png"
OUT_SLIDE_PNG = FIG_DIR / "4qpm_fpm_3d_slide.png"
OUT_LAYOUT_PNG = FIG_DIR / "fig00_4qpm_system_layout.png"

# HWO26 editorial color palette
HEX_NAVY = "#0F2942"
HEX_NAVY_MID = "#1B365D"
HEX_BLUE = "#2563EB"
HEX_TEAL = "#0D9488"
HEX_CYAN = "#0284C7"
HEX_CYAN_BRIGHT = "#22D3EE"
HEX_AMBER = "#D97706"
HEX_COPPER = "#C2591A"
HEX_CRIMSON = "#C83E2B"
HEX_PURPLE = "#7C3AED"
HEX_EMERALD = "#059669"
HEX_EMERALD_BRIGHT = "#10B981"
HEX_SLATE_DARK = "#1E293B"
HEX_SLATE_MID = "#475569"
HEX_BORDER = "#CBD5E1"

# 4QPM analytic 3D solid geometry (lateral units: lambda_1.65 / D)
R_SUB_LD = 1.48
Z_LOW_LD = 0.00
Z_HIGH_LD = 0.25
Z_BOT_LD = -0.42
FLOOR_Z_LD = Z_BOT_LD - 0.008
PHI_CUT_MIN = math.radians(-122.0)
PHI_CUT_MAX = math.radians(-30.0)
R_IWA50_LD = 0.790
R_AIRY_NULL_LD = 1.220

# Linear RGB quadrant optical materials
RGB_PHASE0 = np.array([0.14, 0.60, 0.76], dtype=np.float64)  # Cool optical teal/blue
RGB_PHASEPI = np.array([0.88, 0.50, 0.19], dtype=np.float64)  # Warm amber/copper
RGB_CLIFF = np.array([0.78, 0.42, 0.16], dtype=np.float64)    # Vertical pi-step cliff

# Animation parameters
MAX_WORKERS = 48
TURN_W = 1280
TURN_H = 720
TURN_N = 72
TURN_FPS = 18
TURN_GIF_FPS = 15
TURN_ELEV_DEG = 29.0
TURN_DIST = 5.48
TURN_AZ_START_DEG = -68.0

SCULPT_W = 1280
SCULPT_H = 720
SCULPT_N = 64
SCULPT_FPS = 16
SCULPT_GIF_FPS = 12
SCULPT_IRHO = 6  # rho = 2.2 l_1.65/D (peak core-Strehl boost 102.85%)
SCULPT_RSTAR_LD = 0.020
SCULPT_PL_CONTRAST = 1.0e-5
SCULPT_ZMIN = -7.4
SCULPT_ZMAX = -3.0

# Worker globals for ProcessPoolExecutor
_TURN_STATE: dict[str, Any] = {}
_SCULPT_STATE: dict[str, Any] = {}


# -----------------------------------------------------------------------------
# Shared Data Loading, Geometry, and Video/GIF Encoding Helpers
# -----------------------------------------------------------------------------
def load_4qpm_design() -> dict[str, Any]:
    """Load verified Stage 1-3 4QPM/MEFS parameters from output JSONs."""
    with STAGE1_JSON.open("r", encoding="utf-8") as fp:
        s1 = json.load(fp)
    with STAGE2_JSON.open("r", encoding="utf-8") as fp:
        s2 = json.load(fp)
    with STAGE3_JSON.open("r", encoding="utf-8") as fp:
        s3 = json.load(fp)

    sel = s1["selected_design"]
    opt2 = s2["optimal_conjugation"]
    seps3 = s3["separations"]
    rms_all = [r["dm1_rms_nm"] for r in seps3] + [r["dm2_rms_nm"] for r in seps3]
    pv_all = [r["dm1_pv_nm"] for r in seps3] + [r["dm2_pv_nm"] for r in seps3]
    return {
        "r_lyot": float(sel["r_lyot"]),
        "lyot_area_pct": 100.0 * float(sel["lyot_area_frac"]),
        "k_slepian": int(sel["k_slepian_modes"]),
        "on_axis_null": float(sel["on_axis_null_contrast"]),
        "iwa50_ld": float(sel["iwa50_ap_45deg_1p65_ld"]),
        "asymp_t_ap": float(sel["asymp_t_ap_45deg_1p65"]),
        "z1_m": float(opt2["z1_m"]),
        "z2_m": float(opt2["z2_m"]),
        "dz_m": float(opt2["dz_m"]),
        "fresnel_dz": float(opt2["fresnel_1p65_dz"]),
        "z_mems_m": float(abs(opt2["z2_mems_9p6mm_m"])),
        "dm_rms_min": float(min(rms_all)),
        "dm_rms_max": float(max(rms_all)),
        "dm_pv_max": float(max(pv_all)),
        "s1": s1,
        "s2": s2,
        "s3": s3,
    }


def _rot_z(vec: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate 3-vector around world Z-axis by angle_rad."""
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    return np.array(
        [ca * vec[0] - sa * vec[1], sa * vec[0] + ca * vec[1], vec[2]],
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
    max_mb: float = 4.2,
) -> float:
    """Encode 2-pass palettegen/paletteuse GIF tuned into [min_mb, max_mb]."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_gif.parent.mkdir(parents=True, exist_ok=True)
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
# Deliverable 1: Analytic Ray-Traced 3D Ideal Achromatic pi-Step 4QPM Cutaway
# -----------------------------------------------------------------------------
class Camera3D:
    """Pinhole perspective camera supporting exact ray generation & projection."""

    def __init__(
        self,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        up: tuple[float, float, float] = (0.0, 0.0, 1.0),
        fov_y_deg: float = 31.5,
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


def _in_cutaway(phi: np.ndarray) -> np.ndarray:
    """Return True where azimuth angle phi [rad in -pi..pi] lies in cutaway."""
    return (phi > PHI_CUT_MIN) & (phi < PHI_CUT_MAX)


def _intersect_4qpm_solid(
    o: np.ndarray,
    d: np.ndarray,
    t_min: float = 1.0e-5,
) -> dict[str, np.ndarray]:
    """Analytically intersect rays (o, d) with watertight pi-step 4QPM wafer."""
    n_rays = len(d)
    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    best_n = np.zeros((n_rays, 3), dtype=np.float64)
    best_kind = np.zeros(n_rays, dtype=np.int32)
    best_zone = np.full(n_rays, -1, dtype=np.int32)

    ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    dz_safe = np.where(np.abs(dz) > 1.0e-12, dz, 1.0e-12)

    # 1) Top horizontal quadrants: Q1 & Q3 at Z_LOW_LD, Q2 & Q4 at Z_HIGH_LD
    top_specs = (
        (Z_LOW_LD, False),
        (Z_HIGH_LD, True),
    )
    for z_plane, is_high in top_specs:
        t = (z_plane - oz) / dz_safe
        valid = (np.abs(dz) > 1.0e-12) & (t > t_min) & (t < best_t)
        if not np.any(valid):
            continue
        hx = ox[valid] + t[valid] * dx[valid]
        hy = oy[valid] + t[valid] * dy[valid]
        rr = np.hypot(hx, hy)
        phi = np.arctan2(hy, hx)
        q_ok = (hx * hy <= 1.0e-12) if is_high else (hx * hy >= -1.0e-12)
        hit = (rr <= R_SUB_LD + 1.0e-9) & (~_in_cutaway(phi)) & q_ok
        if np.any(hit):
            idx = np.flatnonzero(valid)[hit]
            hxh = hx[hit]
            best_t[idx] = t[idx]
            best_n[idx] = (0.0, 0.0, 1.0)
            best_kind[idx] = 1
            if is_high:
                best_zone[idx] = np.where(hxh < 0.0, 1, 3)
            else:
                best_zone[idx] = np.where(hxh >= 0.0, 0, 2)

    # 2) Bottom wafer face (z = Z_BOT_LD)
    t_b = (Z_BOT_LD - oz) / dz_safe
    valid_b = (np.abs(dz) > 1.0e-12) & (t_b > t_min) & (t_b < best_t)
    if np.any(valid_b):
        hx = ox[valid_b] + t_b[valid_b] * dx[valid_b]
        hy = oy[valid_b] + t_b[valid_b] * dy[valid_b]
        rr = np.hypot(hx, hy)
        phi = np.arctan2(hy, hx)
        hit = (rr <= R_SUB_LD + 1.0e-9) & (~_in_cutaway(phi))
        if np.any(hit):
            idx = np.flatnonzero(valid_b)[hit]
            best_t[idx] = t_b[idx]
            best_n[idx] = (0.0, 0.0, -1.0)
            best_kind[idx] = 4
            best_zone[idx] = 4

    # 3) Outer cylindrical wafer rim (r = R_SUB_LD)
    a_q = dx * dx + dy * dy
    b_q = ox * dx + oy * dy
    c_base = ox * ox + oy * oy - R_SUB_LD * R_SUB_LD
    a_safe = np.where(a_q > 1.0e-12, a_q, 1.0e-12)
    disc = b_q * b_q - a_q * c_base
    ok_d = (a_q > 1.0e-12) & (disc >= 0.0)
    if np.any(ok_d):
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
            is_hi = (hx * hy) < 0.0
            z_top = np.where(is_hi, Z_HIGH_LD, Z_LOW_LD)
            hit = (hz >= Z_BOT_LD - 1.0e-9) & (hz <= z_top + 1.0e-9) & (~_in_cutaway(phi))
            if np.any(hit):
                ih = ii[hit]
                inv_r = 1.0 / R_SUB_LD
                best_t[ih] = tt[hit]
                best_n[ih, 0] = hx[hit] * inv_r
                best_n[ih, 1] = hy[hit] * inv_r
                best_n[ih, 2] = 0.0
                best_kind[ih] = 2
                best_zone[ih] = np.where(is_hi[hit], 1, 0)

    # 4) Internal vertical pi-step cliff walls along orthogonal seams (x=0, y=0)
    # Wall A: x=0, y in [0, R_SUB] (Q2 high -> Q1 low, normal +x)
    valid_x = np.abs(dx) > 1.0e-12
    tx = np.where(valid_x, -ox / np.where(valid_x, dx, 1.0), -1.0)
    cand_x = valid_x & (tx > t_min) & (tx < best_t)
    if np.any(cand_x):
        ii = np.flatnonzero(cand_x)
        tt = tx[ii]
        hy = oy[ii] + tt * dy[ii]
        hz = oz[ii] + tt * dz[ii]
        hit = (
            (hy >= -1.0e-9)
            & (hy <= R_SUB_LD + 1.0e-9)
            & (hz >= Z_LOW_LD - 1.0e-9)
            & (hz <= Z_HIGH_LD + 1.0e-9)
        )
        if np.any(hit):
            ih = ii[hit]
            best_t[ih] = tt[hit]
            best_n[ih] = (1.0, 0.0, 0.0)
            best_kind[ih] = 5
            best_zone[ih] = 1

    # Wall B (y=0, x in [0, R], norm +y) & Wall C (y=0, x in [-R, 0], norm -y)
    valid_y = np.abs(dy) > 1.0e-12
    ty = np.where(valid_y, -oy / np.where(valid_y, dy, 1.0), -1.0)
    cand_y = valid_y & (ty > t_min) & (ty < best_t)
    if np.any(cand_y):
        ii = np.flatnonzero(cand_y)
        tt = ty[ii]
        hx = ox[ii] + tt * dx[ii]
        hz = oz[ii] + tt * dz[ii]
        hit = (
            (np.abs(hx) <= R_SUB_LD + 1.0e-9)
            & (hz >= Z_LOW_LD - 1.0e-9)
            & (hz <= Z_HIGH_LD + 1.0e-9)
        )
        if np.any(hit):
            ih = ii[hit]
            hxh = hx[hit]
            best_t[ih] = tt[hit]
            best_n[ih, 0] = 0.0
            best_n[ih, 1] = np.where(hxh >= 0.0, 1.0, -1.0)
            best_n[ih, 2] = 0.0
            best_kind[ih] = 5
            best_zone[ih] = np.where(hxh >= 0.0, 3, 1)

    # 5) Two cutaway cross-section walls: PHI_CUT_MIN (Q3 low) & PHI_CUT_MAX (Q4 high)
    cut_specs = (
        (PHI_CUT_MIN, -math.sin(PHI_CUT_MIN), math.cos(PHI_CUT_MIN), Z_LOW_LD, 2),
        (PHI_CUT_MAX, math.sin(PHI_CUT_MAX), -math.cos(PHI_CUT_MAX), Z_HIGH_LD, 3),
    )
    for phi_c, nx, ny, z_top_c, z_id in cut_specs:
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
        hit = (
            (r_proj >= -1.0e-9)
            & (r_proj <= R_SUB_LD + 1.0e-9)
            & (hz >= Z_BOT_LD - 1.0e-9)
            & (hz <= z_top_c + 1.0e-9)
        )
        if np.any(hit):
            ih = ii[hit]
            best_t[ih] = tt[hit]
            best_n[ih, 0] = nx
            best_n[ih, 1] = ny
            best_n[ih, 2] = 0.0
            best_kind[ih] = 3
            best_zone[ih] = z_id

    hit_p = o + best_t[:, None] * d
    return {
        "t": best_t,
        "pos": hit_p,
        "normal": best_n,
        "kind": best_kind,
        "zone": best_zone,
    }


def _shade_4qpm_chunk(
    o: np.ndarray,
    d: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    l3: np.ndarray,
) -> np.ndarray:
    """Compute crisp studio optical shading for 4QPM cutaway ray chunk."""
    hit = _intersect_4qpm_solid(o, d)
    kind = hit["kind"]
    pos = hit["pos"]
    nrm = hit["normal"]
    zone = hit["zone"]

    # Clean bright studio gradient backdrop
    bg_t = np.clip(0.5 * (d[:, 2] + 0.55), 0.0, 1.0)
    rgb = (1.0 - bg_t[:, None]) * np.array([0.935, 0.958, 0.985]) + bg_t[:, None] * np.array(
        [0.992, 0.996, 1.0]
    )

    # Studio floor plane with soft wafer cast shadow & contact occlusion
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
                fade = np.exp(-0.21 * (rf ** 2))
                fl_col = 0.985 - 0.055 * (1.0 - fade[:, None])

                sh_hit = _intersect_4qpm_solid(
                    pf + 1.0e-4 * np.array([0.0, 0.0, 1.0]),
                    np.broadcast_to(l1, pf.shape),
                )
                in_sh = sh_hit["kind"] > 0
                sh_tint = np.where(
                    in_sh[:, None],
                    np.array([0.80, 0.86, 0.93]),
                    np.array([1.0, 1.0, 1.0]),
                )
                ao_c = 1.0 - 0.24 * np.exp(-((rf - R_SUB_LD) / 0.14) ** 2) * (
                    ~_in_cutaway(np.arctan2(pf[:, 1], pf[:, 0]))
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
    sh_res = _intersect_4qpm_solid(sh_o, sh_d, t_min=1.0e-4)
    vis1 = np.where(sh_res["kind"] > 0, 0.36, 1.0)

    px, py, pz = ph[:, 0], ph[:, 1], ph[:, 2]
    rr = np.hypot(px, py)
    phi = np.arctan2(py, px)

    # Base quadrant materials
    is_hi_q = (zh == 1) | (zh == 3)
    base = np.where(is_hi_q[:, None], RGB_PHASEPI[None, :], RGB_PHASE0[None, :])

    # Top optical faces: Airy core glow, 45 deg corridor, IWA_50 & Airy rings, seams
    is_top = kh == 1
    if np.any(is_top):
        tx = px[is_top]
        ty = py[is_top]
        tr = rr[is_top]
        tphi = phi[is_top]
        tcol = base[is_top].copy()

        # Subtle radial glassy gradient + Airy core glow around center
        rad_t = np.clip(tr / R_SUB_LD, 0.0, 1.0)
        tcol = tcol * (0.94 + 0.12 * rad_t[:, None])
        z_airy = math.pi * tr
        airy_i = np.where(
            z_airy > 1.0e-8,
            (2.0 * j1(z_airy) / np.maximum(z_airy, 1.0e-12)) ** 2,
            1.0,
        )
        tcol += 0.20 * airy_i[:, None] * np.array([0.88, 0.96, 1.00])

        # Bright 45-deg optimal planet corridor in Q1 (and soft mirror in Q3)
        d_diag = np.abs(tx - ty) / math.sqrt(2.0)
        in_q1 = (tx > 0.02) & (ty > 0.02) & (tr > 0.16) & (tr < R_SUB_LD - 0.04)
        corr_g = np.where(in_q1, np.exp(-((d_diag / 0.13) ** 2)), 0.0)
        tcol = (1.0 - 0.56 * corr_g[:, None]) * tcol + (0.56 * corr_g[:, None]) * np.array(
            [0.24, 0.96, 0.72]
        )
        # Crisp bright emerald centerline along 45 deg in Q1
        on_diag_q1 = in_q1 & (d_diag < 0.013) & (np.sin(24.0 * tr) > -0.45)
        tcol = np.where(on_diag_q1[:, None], np.array([0.92, 1.00, 0.96]), tcol)
        # Soft secondary symmetry trace along -135 deg in Q3
        in_q3 = (tx < -0.02) & (ty < -0.02) & (tr > 0.25) & (tr < R_SUB_LD - 0.05)
        on_diag_q3 = in_q3 & (d_diag < 0.010) & (np.sin(24.0 * tr) > 0.25)
        tcol = np.where(
            on_diag_q3[:, None],
            0.55 * tcol + 0.45 * np.array([0.75, 0.98, 0.90]),
            tcol,
        )

        # Crisp dashed IWA_50 = 0.790 l/D ring (bright white-mint contrast)
        ring_iwa = (np.abs(tr - R_IWA50_LD) < 0.010) & (np.sin(28.0 * tphi) > -0.15)
        tcol = np.where(ring_iwa[:, None], np.array([0.95, 1.00, 0.98]), tcol)

        # Crisp dashed 1st Airy null = 1.220 l/D ring (deep navy)
        ring_airy = (np.abs(tr - R_AIRY_NULL_LD) < 0.010) & (np.sin(24.0 * tphi) > -0.15)
        tcol = np.where(ring_airy[:, None], np.array([0.08, 0.20, 0.42]), tcol)

        # Razor-sharp orthogonal x=0 & y=0 dark seam edge accent
        d_seam = np.minimum(np.abs(tx), np.abs(ty))
        on_seam = d_seam < 0.0085
        tcol = np.where(on_seam[:, None], np.array([0.09, 0.16, 0.28]), tcol)
        base[is_top] = np.clip(tcol, 0.0, 1.0)

    # Cutaway cross-section faces: frosted substrate + z=0 datum + amber pi-step cap
    is_cut = kh == 3
    if np.any(is_cut):
        rc = rr[is_cut]
        zc = pz[is_cut]
        depth_t = np.clip((zc - Z_BOT_LD) / (Z_LOW_LD - Z_BOT_LD), 0.0, 1.0)
        bulk = (1.0 - depth_t[:, None]) * np.array([0.46, 0.62, 0.78]) + depth_t[
            :, None
        ] * np.array([0.76, 0.88, 0.96])
        # Above z=0 on Q4 cutaway wall: glowing warm amber pi-step slab
        in_step = zc > Z_LOW_LD
        step_t = np.clip((zc - Z_LOW_LD) / max(Z_HIGH_LD - Z_LOW_LD, 1.0e-6), 0.0, 1.0)
        step_col = (1.0 - step_t[:, None]) * np.array([0.82, 0.44, 0.16]) + step_t[
            :, None
        ] * np.array([0.96, 0.62, 0.26])
        cut_col = np.where(in_step[:, None], step_col, bulk)
        # Subtle top color bleed on Q3 low face just under z=0
        near_q3 = (zh[is_cut] == 2) & (zc > Z_LOW_LD - 0.048)
        cut_col = np.where(
            near_q3[:, None],
            0.55 * cut_col + 0.45 * RGB_PHASE0[None, :],
            cut_col,
        )
        # Fine architectural 45-deg cross-section hatching
        hatch = np.sin(44.0 * (rc + zc)) > 0.94
        cut_col = np.where(hatch[:, None], cut_col * 0.91, cut_col)
        # Crisp dashed phi=0 datum line across the Q4 cutaway wall
        on_datum = (
            (zh[is_cut] == 3)
            & (np.abs(zc - Z_LOW_LD) < 0.0065)
            & (np.sin(50.0 * rc) > -0.20)
        )
        cut_col = np.where(on_datum[:, None], np.array([0.08, 0.18, 0.34]), cut_col)
        base[is_cut] = np.clip(cut_col, 0.0, 1.0)

    # Vertical pi-step cliff walls along x=0 & y=0
    is_cliff = kh == 5
    if np.any(is_cliff):
        zc = pz[is_cliff]
        ct = np.clip((zc - Z_LOW_LD) / max(Z_HIGH_LD - Z_LOW_LD, 1.0e-6), 0.0, 1.0)
        cliff_col = (1.0 - ct[:, None]) * np.array([0.62, 0.31, 0.12]) + ct[
            :, None
        ] * np.array([0.94, 0.62, 0.28])
        # Subtle luminous highlight along upper & lower cliff creases
        edge_hi = np.exp(-(((zc - Z_HIGH_LD) / 0.014) ** 2))
        cliff_col += 0.22 * edge_hi[:, None] * np.array([1.00, 0.96, 0.88])
        base[is_cliff] = np.clip(cliff_col, 0.0, 1.0)

    # Outer cylindrical rim: cool optical silica rim + upper quadrant rim tint
    is_rim = kh == 2
    if np.any(is_rim):
        zc = pz[is_rim]
        in_step = zc > Z_LOW_LD
        rim_bulk = np.array([0.58, 0.72, 0.84])
        rim_step = RGB_PHASEPI * 0.88 + np.array([0.06, 0.04, 0.02])
        base[is_rim] = np.where(in_step[:, None], rim_step[None, :], rim_bulk[None, :])

    # Contact ambient occlusion on lower Q1 & Q3 terraces next to vertical pi-cliffs
    ao = np.ones(len(ih), dtype=np.float64)
    is_low_top = (kh == 1) & ((zh == 0) | (zh == 2))
    if np.any(is_low_top):
        d_cliff = np.minimum(np.abs(px[is_low_top]), np.abs(py[is_low_top]))
        ao[is_low_top] = 0.72 + 0.28 * (1.0 - np.exp(-d_cliff / 0.075))

    # Crisp specular rim glint along upper step edges and outer bevel
    d_seam_all = np.minimum(np.abs(px), np.abs(py))
    d_rim = np.abs(rr - R_SUB_LD)
    rim_glint = np.where(
        kh == 1,
        np.maximum(
            np.exp(-((d_seam_all / 0.012) ** 2)) * np.where(is_hi_q, 1.0, 0.35),
            0.7 * np.exp(-((d_rim / 0.014) ** 2)),
        ),
        0.0,
    )

    diff1 = np.maximum(np.sum(nh * l1[None, :], axis=1), 0.0) * vis1
    diff2 = np.maximum(np.sum(nh * l2[None, :], axis=1), 0.0)
    diff3 = np.maximum(np.sum(nh * l3[None, :], axis=1), 0.0)

    h1 = l1[None, :] + vh
    h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
    h2 = l2[None, :] + vh
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
    h3 = l3[None, :] + vh
    h3 /= np.linalg.norm(h3, axis=1, keepdims=True)

    spec1 = (np.maximum(np.sum(nh * h1, axis=1), 0.0) ** 68.0) * vis1
    spec2 = np.maximum(np.sum(nh * h2, axis=1), 0.0) ** 44.0
    spec3 = np.maximum(np.sum(nh * h3, axis=1), 0.0) ** 34.0

    f0 = 0.036
    fresnel = f0 + (1.0 - f0) * ((1.0 - np.clip(ndotv, 0.0, 1.0)) ** 4.0)

    lit = (
        base
        * (
            0.35 * ao[:, None]
            + 0.56 * diff1[:, None] * np.array([1.00, 0.99, 0.97])
            + 0.24 * diff2[:, None] * np.array([0.85, 0.93, 1.00])
            + 0.16 * diff3[:, None] * np.array([0.92, 0.96, 1.00])
        )
        + 0.42 * spec1[:, None] * np.array([1.00, 0.99, 0.97])
        + 0.18 * spec2[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.22 * spec3[:, None] * np.array([0.90, 0.96, 1.00])
        + 0.34 * fresnel[:, None] * np.array([0.86, 0.94, 1.00])
        + 0.24 * rim_glint[:, None] * np.array([0.97, 0.99, 1.00])
    )
    rgb[ih] = np.clip(lit, 0.0, 1.0)
    return rgb


def render_4qpm_raytrace(
    cam: Camera3D,
    orbit_rad: float = 0.0,
    ssaa: int = 2,
) -> np.ndarray:
    """Render supersampled analytic ray-traced 4QPM RGB image (H, W, 3)."""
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
        out[i0:i1] = _shade_4qpm_chunk(orig, dirs, l1, l2, l3)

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
    fontsize: float = 8.8,
) -> None:
    """Draw a crisp 3D-projected vector callout leader onto the rendered image."""
    px, py = cam.project(pt3d)
    tx = text_xy_frac[0] * cam.width
    ty = text_xy_frac[1] * cam.height
    ax.scatter(
        [px], [py], s=36, color=color, edgecolors="white", linewidths=1.3, zorder=8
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
            "lw": 1.35,
            "alpha": 0.95,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "lw": 1.5,
            "shrinkA": 2,
            "shrinkB": 4,
            "connectionstyle": "arc3,rad=0.05",
        },
        zorder=9,
    )


def _annotate_4qpm_3d_axis(
    ax: Any,
    cam: Camera3D,
    design: dict[str, Any],
    fontsize: float = 8.6,
) -> None:
    """Place exact 3D-projected callouts for quadrants, seams, corridor & rings."""
    def pt_cyl(rad: float, deg: float, zv: float) -> tuple[float, float, float]:
        ang = math.radians(deg)
        return (rad * math.cos(ang), rad * math.sin(ang), zv)

    _add_callout(
        ax,
        cam,
        pt_cyl(0.86, 134.0, Z_HIGH_LD),
        (0.022, 0.105),
        "Q2 & Q4  (Phase π)\nExact Achromatic π Step (1.0–1.8 μm)\nNulls On-Axis Star to 4.7×10⁻³⁷",
        HEX_COPPER,
        ha="left",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.55, 180.0, 0.5 * (Z_LOW_LD + Z_HIGH_LD)),
        (0.022, 0.305),
        "Orthogonal Null Seams (x = 0, y = 0)\n"
        "Razor-Sharp Vertical π-Step Cliffs\nDestructive Interference Axes",
        HEX_CRIMSON,
        ha="left",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.96, -152.0, Z_LOW_LD),
        (0.022, 0.535),
        "Q1 & Q3  (Phase 0)\nReference Optical Terrace (φ = 0)\nCool Teal Achromatic Zones",
        HEX_CYAN,
        ha="left",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.82, -122.0, -0.18),
        (0.022, 0.815),
        "Optical Substrate  (92° Cutaway)\n"
        "Exposes Vertical π Cliff & φ = 0 Datum\nR_L = 1.00 Clear Lyot Stop (100% Area)",
        HEX_NAVY,
        ha="left",
        fontsize=fontsize * 0.94,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(R_IWA50_LD, 66.0, Z_LOW_LD),
        (0.978, 0.115),
        f"IWA₅₀ = {design['iwa50_ld']:.2f} λ₁.₆₅/D Ring\n"
        "50% Planet Throughput Contour\nAlong 45° Optimal Diagonal",
        HEX_TEAL,
        ha="right",
        fontsize=fontsize * 0.95,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(1.00, 45.0, Z_LOW_LD),
        (0.978, 0.335),
        "45° Optimal Planet Corridor\nPeak Throughput T_ap = 80.5%\n"
        "Maximally Far from x=0, y=0 Seams",
        HEX_EMERALD,
        ha="right",
        fontsize=fontsize,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(R_AIRY_NULL_LD, 14.0, Z_LOW_LD),
        (0.978, 0.560),
        "1st Airy Null (1.220 λ₁.₆₅/D)\nOn-Axis Star Core Centered on\n"
        "4-Quadrant Intersection (0, 0)",
        HEX_SLATE_MID,
        ha="right",
        fontsize=fontsize * 0.94,
    )
    _add_callout(
        ax,
        cam,
        pt_cyl(0.68, -30.0, 0.5 * Z_HIGH_LD),
        (0.978, 0.820),
        "Vertical π Phase-Step Cliff\nCutaway Wall Shows Elevated π Layer\n"
        "Above Dashed φ = 0 Reference Datum",
        HEX_AMBER,
        ha="right",
        fontsize=fontsize * 0.94,
    )

    ax.text(
        0.50,
        0.024,
        "Vertical π-step height exaggerated for clarity  •  "
        "Cool teal/blue: φ = 0 quadrants (Q1, Q3)  •  "
        "Warm amber/copper: φ = π quadrants (Q2, Q4)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fontsize * 0.86,
        color=HEX_SLATE_MID,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": HEX_BORDER, "alpha": 0.92},
        zorder=10,
    )


def render_4qpm_hero_and_slide(design: dict[str, Any]) -> dict[str, Path]:
    """Render static 3D cutaway hero and slide PNGs of the Ideal 4QPM."""
    t0 = time.perf_counter()
    az = math.radians(-68.0)
    el = math.radians(36.0)
    dist = 5.34
    eye = (
        dist * math.cos(el) * math.cos(az),
        dist * math.cos(el) * math.sin(az),
        dist * math.sin(el) - 0.04,
    )
    cam = Camera3D(
        eye=eye, target=(0.0, 0.0, -0.05), fov_y_deg=32.0, width=1600, height=1120
    )
    img = render_4qpm_raytrace(cam, orbit_rad=0.0, ssaa=2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1) Standalone titled hero render
    fig, ax = plt.subplots(figsize=(12.8, 8.6), dpi=260)
    fig.patch.set_facecolor("white")
    ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(0, cam.width)
    ax.set_ylim(cam.height, 0)
    ax.axis("off")
    _annotate_4qpm_3d_axis(ax, cam, design, fontsize=8.5)
    fig.suptitle(
        "Ideal Achromatic π-Step 4-Quadrant Phase Mask (4QPM) — 3D Cutaway View",
        fontsize=14.8,
        fontweight="bold",
        color=HEX_NAVY,
        y=0.972,
    )
    ax.set_title(
        f"λ = 1.0–1.8 μm (λ_ref = 1.65 μm)  |  Δφ = π (Exact Achromatic)  |  "
        f"IWA₅₀ = {design['iwa50_ld']:.2f} λ₁.₆₅/D (45° PA)  |  "
        f"R_L = {design['r_lyot']:.2f} (100% Pupil)  |  Null = 4.7×10⁻³⁷",
        fontsize=9.5,
        color=HEX_SLATE_MID,
        pad=8,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.015)
    fig.savefig(OUT_HERO_PNG, dpi=260, facecolor="white")
    plt.close(fig)

    # 2) Clean borderless slide-ready render
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=250)
    fig.patch.set_facecolor("white")
    ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(0, cam.width)
    ax.set_ylim(cam.height, 0)
    ax.axis("off")
    _annotate_4qpm_3d_axis(ax, cam, design, fontsize=7.5)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    fig.savefig(OUT_SLIDE_PNG, dpi=250, facecolor="white")
    plt.close(fig)

    dt = time.perf_counter() - t0
    print(f"[1/5] 4QPM 3D hero & slide renders done in {dt:.1f}s")
    return {"hero": OUT_HERO_PNG, "slide": OUT_SLIDE_PNG}


# -----------------------------------------------------------------------------
# Deliverable 2: End-to-End 4QPM/MEFS System Layout Schematic
# -----------------------------------------------------------------------------
def save_4qpm_system_layout_schematic(design: dict[str, Any]) -> Path:
    """Save clean 8-stage end-to-end 4QPM/MEFS optical train schematic."""
    t0 = time.perf_counter()
    fig, ax = plt.subplots(figsize=(14.4, 2.90), dpi=240)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 2.90)
    ax.axis("off")

    beam_y = 1.54
    ax.plot([0.28, 14.12], [beam_y, beam_y], color="#BAE6FD", lw=14.0, alpha=0.45, zorder=1)
    ax.plot(
        [0.28, 14.12], [beam_y, beam_y], color=HEX_CYAN, lw=1.4, ls="--", alpha=0.65, zorder=1
    )

    stages = [
        (
            0.16, 1.52, HEX_NAVY, "#EFF6FF",
            "1. HWO Aperture",
            "D = 6.0 m\nUnobstructed\n32 mm beam\n1.0–1.8 μm",
        ),
        (
            1.94, 1.52, HEX_BLUE, "#EFF6FF",
            "2. DM1 (32×32)",
            f"z₁ = −{abs(design['z1_m']):.1f} m\n1 mm pitch\n20% coupling\n"
            f"(MEMS −{design['z_mems_m']:.2f} m)",
        ),
        (
            3.72, 1.54, HEX_BLUE, "#EFF6FF",
            "3. DM2 (32×32)",
            f"z₂ = +{design['z2_m']:.1f} m\nΔz = {design['dz_m']:.1f} m\n"
            f"F₁.₆₅ = {design['fresnel_dz']:.1f}\n"
            f"RMS {design['dm_rms_min']:.1f}–{design['dm_rms_max']:.0f} nm",
        ),
        (
            5.52, 1.62, HEX_TEAL, "#F0FDFA",
            "4. Ideal 4QPM",
            f"Achromatic π-step\nx=0, y=0 seams\n45° planet PA\n"
            f"IWA₅₀ = {design['iwa50_ld']:.2f} λ/D",
        ),
        (
            7.40, 1.48, HEX_AMBER, "#FFFBEB",
            "5. Lyot Stop",
            f"Clear Circular\nR_L = {design['r_lyot']:.2f}\n100% area\nNull 4.7×10⁻³⁷",
        ),
        (
            9.14, 1.56, HEX_PURPLE, "#F5F3FF",
            "6. Phot. Lantern",
            f"3.0 λ_sub/D ap.\nK = {design['k_slepian']} Slepian\n"
            "19–37 PL modes\nFull-field cap.",
        ),
        (
            10.96, 1.54, HEX_CYAN, "#ECFEFF",
            "7. MEFS Chip",
            "20 sub-bands\nR_sub ≈ 34\nActive MZI sort\nPolychromatic",
        ),
        (
            12.76, 1.48, HEX_CRIMSON, "#FEF2F2",
            "8. SMF Spec.",
            "R = 500\n1 pix / λ bin\nη_sys = 0.25\nd ≤ 10⁻³ e⁻/s",
        ),
    ]

    for idx, (x0, bw, ac, fc, hdr, body) in enumerate(stages):
        y0, bh = 0.44, 2.10
        box = FancyBboxPatch(
            (x0, y0), bw, bh, boxstyle="round,pad=0.04,rounding_size=0.10",
            fc=fc, ec=ac, lw=1.6, zorder=3,
        )
        ax.add_patch(box)
        hband = FancyBboxPatch(
            (x0 + 0.02, y0 + bh - 0.44), bw - 0.04, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=ac, ec="none", zorder=4,
        )
        ax.add_patch(hband)
        ax.text(
            x0 + 0.5 * bw, y0 + bh - 0.23, hdr,
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="white", zorder=5,
        )
        ax.text(
            x0 + 0.5 * bw, y0 + 0.82, body,
            ha="center", va="center", fontsize=7.9, color=HEX_SLATE_DARK,
            linespacing=1.35, zorder=5,
        )
        if idx < len(stages) - 1:
            x_next = stages[idx + 1][0]
            arr = FancyArrowPatch(
                (x0 + bw + 0.04, beam_y), (x_next - 0.04, beam_y),
                arrowstyle="-|>,head_length=5.2,head_width=3.6",
                color=HEX_NAVY, lw=1.55, zorder=6,
            )
            ax.add_patch(arr)

    # Bottom architectural domain brackets
    for x_a, x_b, lbl, col in (
        (0.16, 5.26, "Pupil / Symmetric Dual-DM Fresnel Relay (Δz = 12.0 m)", HEX_BLUE),
        (5.52, 8.88, "Achromatic 4QPM Coronagraph Core", HEX_TEAL),
        (9.14, 14.24, "20-Sub-Band Active Modal Photonic Back-End", HEX_PURPLE),
    ):
        ax.plot([x_a, x_b], [0.23, 0.23], color=col, lw=2.0)
        ax.plot([x_a, x_a], [0.23, 0.31], color=col, lw=1.6)
        ax.plot([x_b, x_b], [0.23, 0.31], color=col, lw=1.6)
        ax.text(
            0.5 * (x_a + x_b), 0.04, lbl,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col,
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.98, bottom=0.02)
    fig.savefig(OUT_LAYOUT_PNG, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"[2/5] System layout schematic done in {time.perf_counter() - t0:.1f}s")
    return OUT_LAYOUT_PNG


# -----------------------------------------------------------------------------
# Deliverable 3: 360-deg 3D 4QPM Mask Cutaway Turntable Animation
# -----------------------------------------------------------------------------
def _init_turntable_worker(design: dict[str, Any]) -> None:
    """Initialize 4QPM turntable worker state once per process."""
    _TURN_STATE.clear()
    _TURN_STATE["iwa50_ld"] = design["iwa50_ld"]
    _TURN_STATE["r_lyot"] = design["r_lyot"]


def _render_turntable_frame(frame_idx: int) -> tuple[int, np.ndarray]:
    """Render one 1280x720 4QPM cutaway turntable frame with HUD & azimuth dial."""
    iwa50 = _TURN_STATE["iwa50_ld"]
    r_lyot = _TURN_STATE["r_lyot"]

    orbit_deg = (360.0 * frame_idx) / TURN_N
    orbit_rad = math.radians(orbit_deg)
    az_rad = math.radians(TURN_AZ_START_DEG) + orbit_rad
    el_rad = math.radians(TURN_ELEV_DEG)

    eye = (
        TURN_DIST * math.cos(el_rad) * math.cos(az_rad),
        TURN_DIST * math.cos(el_rad) * math.sin(az_rad),
        TURN_DIST * math.sin(el_rad) - 0.14,
    )
    cam = Camera3D(
        eye=eye,
        target=(0.0, 0.0, -0.09),
        fov_y_deg=31.0,
        width=TURN_W,
        height=TURN_H,
    )
    img = render_4qpm_raytrace(cam, orbit_rad=orbit_rad, ssaa=2)

    fig = Figure(figsize=(TURN_W / 100.0, TURN_H / 100.0), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(img, interpolation="nearest")
    ax.set_xlim(0, TURN_W)
    ax.set_ylim(TURN_H, 0)
    ax.axis("off")

    # Top translucent studio header bar
    hdr = FancyBboxPatch(
        (20, 14), TURN_W - 40, 74,
        boxstyle="round,pad=0.0,rounding_size=10",
        fc=(1.0, 1.0, 1.0, 0.91), ec=HEX_BORDER, lw=1.3, zorder=5,
    )
    ax.add_patch(hdr)
    ax.text(
        40, 41,
        "Ideal Achromatic π-Step 4QPM Focal-Plane Mask — 360° Cutaway Turntable",
        fontsize=15.0, fontweight="bold", color=HEX_NAVY, va="center", ha="left", zorder=6,
    )
    ax.text(
        40, 69,
        f"Δφ = π (1.0–1.8 μm)   |   IWA₅₀ = {iwa50:.2f} λ₁.₆₅/D (45° PA)   |   "
        f"R_L = {r_lyot:.2f} (100% Pupil)   |   Null = 4.7×10⁻³⁷   |   "
        f"92° Cutaway (Elev {TURN_ELEV_DEG:.0f}°)",
        fontsize=10.1, color=HEX_SLATE_MID, va="center", ha="left", zorder=6,
    )

    # Rotating 4-quadrant azimuth compass dial + monospace readout
    dial_x, dial_y, dial_r = TURN_W - 210, 51, 21
    ax.add_patch(
        Circle((dial_x, dial_y), dial_r, fc="#F8FAFC", ec=HEX_NAVY_MID, lw=1.5, zorder=6)
    )
    # Four rotating quadrant wedges (omitting cutaway arc [-122, -30])
    q_arcs = (
        (0.0, 90.0, "#1D99B5"),    # Q1 Phase 0
        (90.0, 180.0, "#D97706"),  # Q2 Phase pi
        (180.0, 238.0, "#1D99B5"), # Q3 Phase 0 intact
        (330.0, 360.0, "#D97706"), # Q4 Phase pi intact
    )
    for a0, a1, qcol in q_arcs:
        ax.add_patch(
            Wedge(
                (dial_x, dial_y), dial_r - 2.0,
                a0 - orbit_deg, a1 - orbit_deg,
                fc=qcol, ec="white", lw=0.5, alpha=0.90, zorder=7,
            )
        )
    ax.add_patch(Circle((dial_x, dial_y), 3.6, fc="white", ec=HEX_NAVY, lw=0.8, zorder=8))
    ax.text(
        dial_x + 32, 40, "AZIMUTH",
        fontsize=8.2, fontweight="bold", color=HEX_SLATE_MID, va="center", ha="left", zorder=7,
    )
    ax.text(
        dial_x + 32, 62, f"{orbit_deg:05.1f}°",
        fontsize=13.5, fontweight="bold", family="monospace", color=HEX_NAVY,
        va="center", ha="left", zorder=7,
    )

    # Compact bottom legend bar
    leg_box = FancyBboxPatch(
        (20, TURN_H - 54), TURN_W - 40, 38,
        boxstyle="round,pad=0.0,rounding_size=8",
        fc=(1.0, 1.0, 1.0, 0.91), ec=HEX_BORDER, lw=1.1, zorder=5,
    )
    ax.add_patch(leg_box)
    leg_items = (
        ("#1D99B5", "Q1 & Q3 (φ = 0)"),
        ("#D97706", "Q2 & Q4 (φ = π)"),
        (HEX_EMERALD_BRIGHT, "45° Optimal Planet Corridor"),
        (HEX_TEAL, f"White Dash: IWA₅₀ ({iwa50:.2f} λ/D)"),
        (HEX_NAVY_MID, "Navy Dash: Airy Null (1.22 λ/D)"),
    )
    xs_leg = (34, 224, 420, 710, 974)
    for x_it, (col_it, txt_it) in zip(xs_leg, leg_items):
        ax.add_patch(
            FancyBboxPatch(
                (x_it, TURN_H - 42), 14, 14,
                boxstyle="round,pad=0.0,rounding_size=3",
                fc=col_it, ec="white", lw=0.8, zorder=6,
            )
        )
        ax.text(
            x_it + 21, TURN_H - 35, txt_it,
            fontsize=9.4, fontweight="bold", color=HEX_SLATE_DARK,
            va="center", ha="left", zorder=6,
        )

    return frame_idx, _fig_to_rgb(fig)


def render_4qpm_turntable_animation(design: dict[str, Any]) -> dict[str, Any]:
    """Render 72-frame 360-deg 4QPM cutaway turntable MP4, GIF, and keyframes."""
    t0 = time.perf_counter()
    frames: list[np.ndarray | None] = [None] * TURN_N
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_turntable_worker,
        initargs=(design,),
    ) as pool:
        for idx, rgb in pool.map(_render_turntable_frame, range(TURN_N)):
            frames[idx] = rgb

    rgb_list = [f for f in frames if f is not None]
    assert len(rgb_list) == TURN_N

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    v0 = PANEL_DIR / "verify_turntable_f0.png"
    v24 = PANEL_DIR / "verify_turntable_f24.png"
    Image.fromarray(rgb_list[0]).save(v0)
    Image.fromarray(rgb_list[24]).save(v24)

    out_mp4 = VIDEO_DIR / "02_4qpm_fpm_3d_turntable.mp4"
    out_gif = FIG_DIR / "anim_4qpm_fpm_3d_turntable.gif"
    _encode_mp4_from_frames(rgb_list, out_mp4, fps=TURN_FPS, crf=18)
    gif_mb = _encode_gif_target_mb(
        out_mp4, out_gif, width=720, height=405, fps=TURN_GIF_FPS
    )
    dt = time.perf_counter() - t0
    print(
        f"[3/5] 4QPM Turntable done in {dt:.1f}s | "
        f"MP4={out_mp4.stat().st_size / 1e6:.2f} MB | GIF={gif_mb:.2f} MB"
    )
    return {
        "mp4": out_mp4,
        "gif": out_gif,
        "verify": [v0, v24],
        "n_frames": TURN_N,
        "gif_mb": gif_mb,
    }


# -----------------------------------------------------------------------------
# Deliverable 4: Static High-Res 3D Panels (DM Reliefs + 3D Optical Relay Bench)
# -----------------------------------------------------------------------------
def _eval_dm_polar_and_grad(
    prop: oc4.DualDm4qpmPropagator,
    act_um: np.ndarray,
    nr: int = 84,
    nphi: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Gaussian-coupled DM surface [nm] & gradient on r <= 16 mm."""
    pitch = 2.0 / prop.n_act
    act_c = (np.arange(prop.n_act, dtype=np.float64) - 0.5 * (prop.n_act - 1)) * pitch
    sig = pitch / math.sqrt(2.0 * math.log(1.0 / prop.act_coupling))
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

    act_nm = act_um * 1.0e3
    gv_a = gv @ act_nm.T
    z_nm = np.sum(gu * gv_a, axis=1).reshape(nr, nphi)
    dz_du = np.sum(dgu * gv_a, axis=1).reshape(nr, nphi)
    gu_a = gu @ act_nm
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
    """Apply crisp studio shading using exact Cartesian normals on polar mesh."""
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


def _render_4qpm_dm_3d_pair_panel(
    prop: oc4.DualDm4qpmPropagator,
    a1_um: np.ndarray,
    a2_um: np.ndarray,
    meta: dict[str, Any],
    out_png: Path,
    c_vmax: float,
    z_lim: tuple[float, float],
    vert_exag: float,
    bin_tag: str,
    subtitle_extra: str,
) -> None:
    """Render side-by-side 3D shaded DM1 & DM2 mirror relief PNG with floor contours."""
    fig = Figure(figsize=(14.4, 7.2), dpi=220)
    fig.patch.set_facecolor("white")

    cmap = matplotlib.colormaps["RdBu_r"]
    z_lo, z_hi = z_lim
    z_floor = z_lo

    in_pup = np.abs(prop.coords) <= 1.05
    c_idx = np.flatnonzero(in_pup)
    c_mm = prop.coords[c_idx] * 16.0
    xx_c, yy_c = np.meshgrid(c_mm, c_mm, indexing="ij")
    rr_c = np.hypot(xx_c, yy_c)

    dm_specs = (
        (
            0,
            a1_um,
            f"DM1  (z₁ = −6.0 m)  •  RMS {meta['dm1_rms_nm']:.1f} nm  |  "
            f"PV {meta['dm1_pv_nm']:.0f} nm",
            HEX_BLUE,
        ),
        (
            1,
            a2_um,
            f"DM2  (z₂ = +6.0 m)  •  RMS {meta['dm2_rms_nm']:.1f} nm  |  "
            f"PV {meta['dm2_pv_nm']:.0f} nm",
            HEX_TEAL,
        ),
    )

    c45 = math.cos(math.radians(45.0))
    for col, a_um, title_txt, rim_col in dm_specs:
        left = 0.025 if col == 0 else 0.470
        ax = fig.add_axes([left, 0.055, 0.435, 0.77], projection="3d")
        ax.set_facecolor("white")

        x_p, y_p, z_p, dzdx, dzdy = _eval_dm_polar_and_grad(prop, a_um)
        fc = _shade_polar_surface(
            z_p, dzdx, dzdy, cmap, -c_vmax, c_vmax, vert_exag=vert_exag
        )
        ax.plot_surface(
            x_p, y_p, z_p, facecolors=fc, rstride=1, cstride=1,
            linewidth=0.0, antialiased=True, shade=False, zorder=4,
        )
        ax.plot(
            x_p[-1, :], y_p[-1, :], z_p[-1, :],
            color=HEX_NAVY, lw=1.35, alpha=0.85, zorder=6,
        )

        # Base-floor filled contour projection masked strictly to 32 mm pupil
        s_full = prop.dm_surface_um(a_um) * 1.0e3
        s_sub = s_full[np.ix_(c_idx, c_idx)].copy()
        s_sub = np.where(rr_c <= 16.05, np.clip(s_sub, -c_vmax, c_vmax), np.nan)
        lvls = np.linspace(-c_vmax, c_vmax, 25)
        ax.contourf(
            xx_c, yy_c, s_sub, levels=lvls, zdir="z", offset=z_floor,
            cmap=cmap, vmin=-c_vmax, vmax=c_vmax, alpha=0.62, zorder=1,
        )
        ax.contour(
            xx_c, yy_c, s_sub, levels=np.linspace(-c_vmax, c_vmax, 9),
            zdir="z", offset=z_floor, colors=HEX_SLATE_DARK,
            linewidths=0.45, alpha=0.45, zorder=2,
        )

        # 32 mm pupil rim + 45-deg optimal 4QPM planet diagonal indicator on floor
        th = np.linspace(0.0, 2.0 * math.pi, 180)
        ax.plot(
            16.0 * np.cos(th), 16.0 * np.sin(th), np.full_like(th, z_floor),
            color=rim_col, lw=1.6, ls="--", alpha=0.90, zorder=3,
        )
        p_tip = 15.6 * c45
        ax.plot(
            [0.0, p_tip], [0.0, p_tip], [z_floor, z_floor],
            color=HEX_EMERALD, lw=2.0, alpha=0.92, zorder=2,
        )
        ax.scatter([p_tip], [p_tip], [z_floor], s=34, color=HEX_EMERALD, zorder=3)
        ax.text(
            13.2, 13.8, z_floor,
            "45° Planet PA",
            fontsize=8.3, fontweight="bold", color=HEX_EMERALD,
            ha="center", va="center",
            bbox={
                "boxstyle": "round,pad=0.20",
                "fc": "white",
                "ec": HEX_EMERALD,
                "lw": 1.0,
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

    cax = fig.add_axes([0.922, 0.16, 0.018, 0.62])
    sm = ScalarMappable(norm=Normalize(vmin=-c_vmax, vmax=c_vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Continuous DM Surface Height [nm]", fontsize=10.2, fontweight="bold")
    cb.ax.tick_params(labelsize=9.0)

    rho_ld = float(meta["rho_ref_ld"])
    core_pct = 100.0 * float(meta["rel_core_vs_flat"])
    fig.suptitle(
        f"4QPM Dual 32×32 DM Mirror Topography — ρ = {rho_ld:.1f} λ₁.₆₅/D ({bin_tag})",
        fontsize=15.0, fontweight="bold", color=HEX_NAVY, y=0.962,
    )
    fig.text(
        0.50, 0.908,
        f"Gaussian Facesheet (20% Coupling, 32 mm Beam, Δz = 12.0 m Relay)  |  "
        f"Core Strehl: {core_pct:.2f}%  |  {subtitle_extra}",
        ha="center", va="center", fontsize=9.9, color=HEX_SLATE_MID,
    )
    fig.text(
        0.50, 0.018,
        "Shaded via exact Gaussian-derivative normals  •  "
        "Floor projection shows continuous surface height clipped to 32 mm pupil & 45° planet PA",
        ha="center", va="center", fontsize=8.8, color=HEX_SLATE_MID,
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
                color=ray_color, lw=0.85, alpha=0.55,
            )


def _draw_dm_mirror_3d(
    ax: Any,
    x0: float,
    radius: float,
    prop: oc4.DualDm4qpmPropagator,
    act_um: np.ndarray,
    c_vmax: float,
    z_bench: float,
    frame_col: str,
) -> None:
    """Draw circular DM optic on optical post mount with real 3D surface tint."""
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

    x_mm, y_mm, z_nm, _, _ = _eval_dm_polar_and_grad(prop, act_um, nr=32, nphi=64)
    cmap = matplotlib.colormaps["RdBu_r"]
    norm_z = np.clip((z_nm + c_vmax) / (2.0 * c_vmax), 0.0, 1.0)
    fc = cmap(norm_z)
    yy = (x_mm / 16.0) * radius
    zz = (y_mm / 16.0) * radius
    xx = x0 + 0.10 * np.clip(z_nm / c_vmax, -1.0, 1.0)
    ax.plot_surface(
        xx, yy, zz, facecolors=fc, rstride=1, cstride=1,
        linewidth=0.0, shade=False, antialiased=False, zorder=10,
    )
    ax.plot(
        np.full_like(th_b, x0 + 0.03),
        radius * np.cos(th_b),
        radius * np.sin(th_b),
        color=frame_col, lw=2.2, zorder=11,
    )


def _draw_4qpm_fpm_optic(
    ax: Any,
    x0: float,
    r_wafer: float,
    z_bench: float,
) -> None:
    """Draw 3D Ideal Achromatic pi-step 4QPM disk with orthogonal seams."""
    ax.plot([x0, x0], [0.0, 0.0], [z_bench, -r_wafer * 1.12], color="#475569", lw=4.0)
    _draw_disk_face(ax, x0 - 0.02, r_wafer * 1.08, "#E0F2FE", HEX_NAVY_MID, lw=1.6, alpha=0.45)

    # Four distinct alternating phase quadrants (teal=0, amber=pi)
    q_specs = (
        (0.0, 0.5 * math.pi, "#14B8A6", 0.01),
        (0.5 * math.pi, math.pi, "#D97706", 0.05),
        (math.pi, 1.5 * math.pi, "#14B8A6", 0.01),
        (1.5 * math.pi, 2.0 * math.pi, "#D97706", 0.05),
    )
    for t_a, t_b, qcol, dx_step in q_specs:
        th = np.linspace(t_a, t_b, 22)
        verts = [(x0 + dx_step, 0.0, 0.0)] + [
            (x0 + dx_step, r_wafer * 0.94 * math.cos(t), r_wafer * 0.94 * math.sin(t))
            for t in th
        ]
        poly = Poly3DCollection(
            [verts], facecolors=[qcol], edgecolors="#0F2942", linewidths=0.9, alpha=0.92
        )
        ax.add_collection3d(poly)

    # Razor-sharp orthogonal x=0 & y=0 seams + 45-deg emerald diagonal indicator
    r_s = r_wafer * 0.96
    ax.plot([x0 + 0.06, x0 + 0.06], [-r_s, r_s], [0.0, 0.0], color=HEX_NAVY, lw=2.0, zorder=12)
    ax.plot([x0 + 0.06, x0 + 0.06], [0.0, 0.0], [-r_s, r_s], color=HEX_NAVY, lw=2.0, zorder=12)
    d45 = r_s * math.cos(math.radians(45.0))
    ax.plot(
        [x0 + 0.065, x0 + 0.065], [0.0, d45], [0.0, d45],
        color="#34D399", lw=2.2, ls="--", zorder=13,
    )


def _draw_clear_lyot_stop(
    ax: Any,
    x0: float,
    r_inner: float,
    r_outer: float,
    z_bench: float,
) -> None:
    """Draw metallic circular Lyot stop baffle ring (R_L = 1.00, 100% area)."""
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
        color=HEX_AMBER, lw=2.2,
    )


def _draw_lantern_chip_and_spec(
    ax: Any,
    x_pl: float,
    x_chip: float,
    x_spec: float,
    z_bench: float,
) -> None:
    """Draw 3D MEFS photonic lantern, 20-sub-band photonic chip & spectrograph."""
    # Photonic lantern input aperture
    ax.plot([x_pl, x_pl], [0.0, 0.0], [z_bench, -0.48], color="#475569", lw=3.6)
    _draw_disk_face(ax, x_pl, 0.44, "#EDE9FE", HEX_PURPLE, lw=1.8, alpha=0.82)
    _draw_disk_face(ax, x_pl + 0.02, 0.24, "#C4B5FD", HEX_CYAN, lw=1.5, alpha=0.92)

    # Photonic lantern waveguides fanning into active photonic chip
    t_f = np.linspace(0.0, 1.0, 28)
    s_c = 0.5 * (1.0 - np.cos(math.pi * t_f))
    xs1 = x_pl + (x_chip - x_pl - 0.32) * t_f
    fib_cols = ("#7C3AED", "#6366F1", "#2563EB", "#06B6D4", "#10B981", "#F59E0B", "#DC2626")
    for k, col in enumerate(fib_cols):
        ang = 2.0 * math.pi * k / len(fib_cols)
        y0, z0 = 0.16 * math.cos(ang), 0.16 * math.sin(ang)
        z_end = -0.42 + 0.14 * k
        ax.plot(xs1, y0 * (1.0 - s_c), z0 * (1.0 - s_c) + z_end * s_c, color=col, lw=1.8)

    # 20-Sub-Band Active Photonic Chip slab (compact silicon/SiN waveguide PIC)
    cx0, cx1 = x_chip - 0.32, x_chip + 0.42
    cy0, cy1 = -0.46, 0.46
    cz0, cz1 = -0.56, 0.56
    ax.plot(
        [0.5 * (cx0 + cx1), 0.5 * (cx0 + cx1)], [0.0, 0.0], [z_bench, cz0],
        color="#475569", lw=3.8,
    )
    chip_faces = [
        [(cx0, cy0, cz0), (cx1, cy0, cz0), (cx1, cy1, cz0), (cx0, cy1, cz0)],
        [(cx0, cy0, cz1), (cx1, cy0, cz1), (cx1, cy1, cz1), (cx0, cy1, cz1)],
        [(cx0, cy1, cz0), (cx1, cy1, cz0), (cx1, cy1, cz1), (cx0, cy1, cz1)],
        [(cx0, cy0, cz0), (cx0, cy1, cz0), (cx0, cy1, cz1), (cx0, cy0, cz1)],
        [(cx1, cy0, cz0), (cx1, cy1, cz0), (cx1, cy1, cz1), (cx1, cy0, cz1)],
    ]
    ax.add_collection3d(
        Poly3DCollection(
            chip_faces, facecolors="#0F3A52", edgecolors=HEX_CYAN_BRIGHT,
            linewidths=0.95, alpha=0.90,
        )
    )
    # Glowing MZI waveguide channels across front face of chip
    for k in range(5):
        zk = -0.36 + 0.18 * k
        ax.plot(
            [cx0 + 0.06, cx1 - 0.06], [cy0 - 0.02, cy0 - 0.02], [zk, zk],
            color=HEX_CYAN_BRIGHT, lw=1.6, alpha=0.95,
        )

    # Output SMF ribbon -> R=500 Spectrograph
    xs2 = np.linspace(cx1, x_spec - 0.15, 20)
    for k, col in enumerate(fib_cols):
        z_a = -0.42 + 0.14 * k
        z_b = -0.66 + 0.22 * k
        ax.plot(xs2, np.zeros_like(xs2), np.linspace(z_a, z_b, 20), color=col, lw=1.7)

    # SMF R=500 Spectrograph housing + rainbow dispersed spectrum
    x0, x1 = x_spec - 0.15, x_spec + 0.95
    y0, y1 = -0.56, 0.56
    z0, z1 = -0.88, 0.88
    ax.plot(
        [0.5 * (x0 + x1), 0.5 * (x0 + x1)], [0.0, 0.0], [z_bench, z0],
        color="#475569", lw=4.5,
    )
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    ax.add_collection3d(
        Poly3DCollection(
            faces, facecolors="#1E293B", edgecolors="#64748B", linewidths=1.0, alpha=0.92
        )
    )
    ax.plot(
        [x0, x1, x1, x0, x0], [y0, y0, y0, y0, y0], [z0, z0, z1, z1, z0],
        color="#94A3B8", lw=1.4,
    )
    spec_cols = ("#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#DC2626")
    for k, scol in enumerate(spec_cols):
        za = -0.66 + k * 0.22
        zb = za + 0.17
        strip = Poly3DCollection(
            [[(x0 + 0.12, y0 - 0.04, za), (x1 - 0.12, y0 - 0.04, za),
              (x1 - 0.12, y0 - 0.04, zb), (x0 + 0.12, y0 - 0.04, zb)]],
            facecolors=[scol], edgecolors="white", linewidths=0.45, alpha=0.98,
        )
        ax.add_collection3d(strip)


def render_4qpm_optical_relay_bench(
    design: dict[str, Any],
    prop: oc4.DualDm4qpmPropagator,
    a1_um: np.ndarray,
    a2_um: np.ndarray,
    out_png: Path,
) -> None:
    """Render clean 3D isometric optical-bench layout of the 4QPM/MEFS relay."""
    fig = Figure(figsize=(15.0, 7.8), dpi=220)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([-0.14, -0.06, 1.28, 1.00], projection="3d")
    ax.set_facecolor("white")

    z_bench = -1.55
    r_beam = 0.88

    # Optical breadboard table + hole grid
    xb0, xb1 = -0.8, 15.6
    yb0, yb1 = -1.48, 1.48
    bench_top = Poly3DCollection(
        [[(xb0, yb0, z_bench), (xb1, yb0, z_bench),
          (xb1, yb1, z_bench), (xb0, yb1, z_bench)]],
        facecolors="#F1F5F9", edgecolors="#94A3B8", linewidths=1.2, alpha=0.95,
    )
    bench_front = Poly3DCollection(
        [[(xb0, yb0, z_bench), (xb1, yb0, z_bench),
          (xb1, yb0, z_bench - 0.22), (xb0, yb0, z_bench - 0.22)]],
        facecolors="#CBD5E1", edgecolors="#64748B", linewidths=0.9, alpha=0.95,
    )
    bench_side = Poly3DCollection(
        [[(xb1, yb0, z_bench), (xb1, yb1, z_bench),
          (xb1, yb1, z_bench - 0.22), (xb1, yb0, z_bench - 0.22)]],
        facecolors="#94A3B8", edgecolors="#64748B", linewidths=0.9, alpha=0.95,
    )
    ax.add_collection3d(bench_top)
    ax.add_collection3d(bench_front)
    ax.add_collection3d(bench_side)
    for xg in np.arange(0.0, 15.5, 1.0):
        ax.plot(
            [xg, xg], [yb0 + 0.12, yb1 - 0.12], [z_bench + 0.005, z_bench + 0.005],
            color="#CBD5E1", lw=0.55, alpha=0.8,
        )
    for yg in (-1.0, -0.5, 0.0, 0.5, 1.0):
        ax.plot(
            [xb0 + 0.15, xb1 - 0.15], [yg, yg], [z_bench + 0.005, z_bench + 0.005],
            color="#CBD5E1", lw=0.55, alpha=0.8,
        )

    # Axial plane coordinates along optical bench X
    x_ent = 0.0
    x_dm1 = 1.95
    x_pup = 3.55
    x_dm2 = 5.15
    x_l1 = 6.25
    x_fpm = 7.65
    x_l2 = 9.05
    x_lyot = 9.95
    x_pl = 11.45
    x_chip = 12.80
    x_spec = 14.35

    ax.plot([-0.7, x_pl], [0.0, 0.0], [0.0, 0.0], color=HEX_NAVY, lw=0.9, ls=":", alpha=0.6)

    # 1. Entrance Pupil
    ax.plot([x_ent, x_ent], [0.0, 0.0], [z_bench, -r_beam * 1.10], color="#475569", lw=4.2)
    _draw_disk_face(ax, x_ent, r_beam * 1.08, "#DBEAFE", HEX_NAVY, lw=2.2, alpha=0.42)
    _draw_beam_frustum(
        ax, -0.65, r_beam, x_ent - 0.05, r_beam, "#60A5FA", alpha=0.16, ray_color=HEX_BLUE
    )

    # Collimated Fresnel relay beam sections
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

    # 2. DM1 (-6.0 m) with real 3D topography tint
    _draw_dm_mirror_3d(ax, x_dm1, r_beam * 1.02, prop, a1_um, 50.0, z_bench, HEX_BLUE)

    # 3. Virtual Pupil Conjugate Plane (z = 0.0 m)
    th = np.linspace(0.0, 2.0 * math.pi, 72)
    ax.plot(
        np.full_like(th, x_pup),
        r_beam * 1.06 * np.cos(th),
        r_beam * 1.06 * np.sin(th),
        color=HEX_NAVY_MID, lw=2.0, ls="--",
    )
    _draw_disk_face(ax, x_pup, r_beam * 1.04, "#E0F2FE", HEX_NAVY_MID, lw=0.8, alpha=0.18)

    # 4. DM2 (+6.0 m) with real 3D topography tint
    _draw_dm_mirror_3d(ax, x_dm2, r_beam * 1.02, prop, a2_um, 50.0, z_bench, HEX_TEAL)

    # Focusing optic -> Ideal Achromatic pi-step 4QPM at focal waist
    _draw_disk_face(ax, x_l1, r_beam * 1.05, "#CFFAFE", "#0284C7", lw=1.3, alpha=0.30)
    _draw_beam_frustum(
        ax, x_l1 + 0.05, r_beam, x_fpm - 0.08, 0.14, "#06B6D4", alpha=0.24, ray_color=HEX_TEAL
    )
    _draw_4qpm_fpm_optic(ax, x_fpm, 0.78, z_bench)

    # Diffracted starlight pushed outside R_L = 1.00 (amber) + planet beam (teal/green)
    _draw_beam_frustum(ax, x_fpm + 0.09, 0.18, x_l2 - 0.04, r_beam * 1.24, "#F59E0B", alpha=0.15)
    _draw_beam_frustum(
        ax, x_fpm + 0.09, 0.11, x_l2 - 0.04, r_beam * 0.96, "#14B8A6", alpha=0.22,
        ray_color=HEX_TEAL,
    )
    _draw_disk_face(ax, x_l2, r_beam * 1.18, "#CFFAFE", "#0284C7", lw=1.3, alpha=0.28)
    _draw_beam_frustum(
        ax, x_l2 + 0.04, r_beam * 1.20, x_lyot - 0.05, r_beam * 1.20, "#F59E0B", alpha=0.14
    )
    _draw_beam_frustum(
        ax, x_l2 + 0.04, r_beam * 0.96, x_lyot - 0.05, r_beam * 0.96, "#10B981", alpha=0.22
    )

    # 6. Clear Circular Lyot Stop (R_L = 1.00, 100% Pupil Area)
    _draw_clear_lyot_stop(ax, x_lyot, r_beam * 0.96, r_beam * 1.28, z_bench)

    # Final converging planet beam -> MEFS Photonic Lantern -> Active Chip -> Spectrograph
    _draw_beam_frustum(
        ax, x_lyot + 0.06, r_beam * 0.96, x_pl - 0.06, 0.22, "#10B981", alpha=0.28,
        ray_color=HEX_EMERALD_BRIGHT,
    )
    _draw_lantern_chip_and_spec(ax, x_pl, x_chip, x_spec, z_bench)

    # Fresnel relay span bracket on bench floor
    ax.plot(
        [x_dm1, x_dm2], [-1.26, -1.26], [z_bench + 0.03, z_bench + 0.03],
        color=HEX_BLUE, lw=3.0,
    )
    for xm in (x_dm1, x_pup, x_dm2):
        ax.plot(
            [xm, xm], [-1.34, -1.18], [z_bench + 0.03, z_bench + 0.03],
            color=HEX_BLUE, lw=2.4,
        )

    ax.set_xlim(-0.9, 15.7)
    ax.set_ylim(-1.75, 1.75)
    ax.set_zlim(-1.90, 1.65)
    ax.set_box_aspect((16.6, 3.6, 3.6))
    ax.view_init(elev=21.0, azim=-58.0)
    ax.set_axis_off()

    fig.canvas = FigureCanvasAgg(fig)
    fig.canvas.draw()

    def world_to_fig(x: float, y: float, z: float) -> tuple[float, float]:
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        disp = ax.transData.transform((float(x2), float(y2)))
        fx, fy = fig.transFigure.inverted().transform(disp)
        return float(fx), float(fy)

    ax_ov = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_ov.set_xlim(0.0, 1.0)
    ax_ov.set_ylim(0.0, 1.0)
    ax_ov.axis("off")

    callouts = (
        (
            (x_ent, 0.0, r_beam * 1.08), (0.098, 0.805),
            "1. Entrance Pupil\nD = 6.0 m Unobstructed\n32 mm Collimated Beam",
            HEX_NAVY,
        ),
        (
            (x_pup, 0.0, r_beam * 1.06), (0.335, 0.815),
            "3. Pupil Plane (z = 0)\nSymmetric Fresnel Midpoint\n"
            f"Δz = {design['dz_m']:.1f} m  (F₁.₆₅ = {design['fresnel_dz']:.1f})",
            HEX_NAVY_MID,
        ),
        (
            (x_fpm, 0.0, 0.78), (0.578, 0.815),
            "5. Ideal Achromatic 4QPM\nExact π-Step  |  x=0, y=0 Seams\n"
            f"IWA₅₀ = {design['iwa50_ld']:.2f} λ/D  (45° Planet)",
            HEX_TEAL,
        ),
        (
            (x_chip + 0.05, 0.0, 0.56), (0.832, 0.805),
            "7. MEFS Lantern + Active Chip\n3.0 λ_sub/D Ap.  |  K = 90 Slepian\n"
            "20-Sub-Band Polychromatic PIC",
            HEX_PURPLE,
        ),
        (
            (x_dm1, 0.0, -r_beam * 1.05), (0.175, 0.145),
            "2. DM1  (z₁ = −6.0 m)\n32×32 Continuous Facesheet\nActual 3D Surface Relief Tint",
            HEX_BLUE,
        ),
        (
            (x_dm2, 0.0, -r_beam * 1.05), (0.405, 0.145),
            "4. DM2  (z₂ = +6.0 m)\n32×32 Conjugate Pair\n"
            f"RMS {design['dm_rms_min']:.1f}–{design['dm_rms_max']:.0f} nm Stroke",
            HEX_TEAL,
        ),
        (
            (x_lyot, 0.0, -r_beam * 1.28), (0.648, 0.145),
            "6. Clear Lyot Stop\nR_L = 1.00 (100% Pupil Area)\nBlocks Outer Diffracted Starlight",
            HEX_AMBER,
        ),
        (
            (x_spec + 0.42, 0.0, -0.88), (0.885, 0.145),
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
            label, xy=(fx, fy), xytext=txt_xy, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=HEX_SLATE_DARK,
            bbox={
                "boxstyle": "round,pad=0.35", "fc": "white", "ec": col, "lw": 1.6, "alpha": 0.97
            },
            arrowprops={"arrowstyle": "-", "color": col, "lw": 1.65, "shrinkA": 2, "shrinkB": 4},
            zorder=9,
        )

    bx, by = world_to_fig(x_pup - 0.55, -1.36, z_bench + 0.02)
    ax_ov.text(
        bx, by - 0.026,
        f"Fresnel Relay  Δz = {design['dz_m']:.1f} m",
        fontsize=8.3, fontweight="bold", color=HEX_BLUE, ha="center", va="top",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": HEX_BLUE, "alpha": 0.96},
        zorder=10,
    )

    fig.suptitle(
        "HWO 4QPM / MEFS End-to-End 3D Optical Bench & Symmetric Dual-DM Fresnel Relay",
        fontsize=15.0, fontweight="bold", color=HEX_NAVY, y=0.962,
    )
    fig.text(
        0.50, 0.914,
        "Full Broadband Optical Train (1.0–1.8 μm): Unobstructed 6 m Pupil → "
        "Symmetric Dual-DM Relay (±6.0 m) → Ideal π-Step 4QPM → R_L = 1.00 Lyot Stop → "
        "20-Sub-Band MEFS Chip → R = 500 Spec.",
        ha="center", va="center", fontsize=9.4, color=HEX_SLATE_MID,
    )
    fig.text(
        0.50, 0.024,
        "Blue/Cyan: Collimated & converging beam  •  "
        "Amber halo: On-axis starlight diffracted outside R_L = 1.00  •  "
        "Green: Cleared 45° planet beam entering MEFS lantern & PIC",
        ha="center", va="center", fontsize=8.6, color=HEX_SLATE_MID,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor="white")


def render_static_3d_panels(design: dict[str, Any]) -> dict[str, Path]:
    """Generate the 3 standalone high-res 3D panels for the 4QPM/MEFS study."""
    t0 = time.perf_counter()
    s3 = design["s3"]
    d3 = np.load(STAGE3_NPZ)
    prop = oc4.DualDm4qpmPropagator(r_lyot=design["r_lyot"], n_grid=256, n_pup=96)

    p_inner = PANEL_DIR / "fig3d_4qpm_dm_inner_1p6.png"
    p_outer = PANEL_DIR / "fig3d_4qpm_dm_outer_2p2.png"
    p_bench = PANEL_DIR / "fig3d_4qpm_optical_relay_bench.png"

    # 1. Inner separation rho = 1.6 l_1.65/D (irho = 3, 107 Piscium bin)
    ir_in = 3
    _render_4qpm_dm_3d_pair_panel(
        prop=prop,
        a1_um=d3["a1_all_um"][ir_in],
        a2_um=d3["a2_all_um"][ir_in],
        meta=s3["separations"][ir_in],
        out_png=p_inner,
        c_vmax=30.0,
        z_lim=(-38.0, 38.0),
        vert_exag=0.72,
        bin_tag="107 Piscium Bin, moderate",
        subtitle_extra="Low-order 45° wavefront sculpting (+1.20% ap. thru, +2.22% core)",
    )

    # 2. Peak core-Strehl boost bin rho = 2.2 l_1.65/D (irho = 6, balanced)
    ir_out = 6
    _render_4qpm_dm_3d_pair_panel(
        prop=prop,
        a1_um=d3["a1_all_um"][ir_out],
        a2_um=d3["a2_all_um"][ir_out],
        meta=s3["separations"][ir_out],
        out_png=p_outer,
        c_vmax=56.0,
        z_lim=(-70.0, 70.0),
        vert_exag=0.42,
        bin_tag="Peak Core-Strehl Boost Bin, balanced",
        subtitle_extra="Peak core-Strehl gain (102.85%) + 1.025× finite-star DH suppression",
    )

    # 3. 3D Isometric Fresnel Optical Relay Bench (using irho = 6 DM topography)
    render_4qpm_optical_relay_bench(
        design=design,
        prop=prop,
        a1_um=d3["a1_all_um"][ir_out],
        a2_um=d3["a2_all_um"][ir_out],
        out_png=p_bench,
    )

    print(f"[4/5] Static 3D panels done in {time.perf_counter() - t0:.1f}s")
    return {"inner": p_inner, "outer": p_outer, "bench": p_bench}


# -----------------------------------------------------------------------------
# Deliverable 5: 3D Animated Dual-DM Wavefront Sculpting & 4QPM Focal-Plane Movie
# -----------------------------------------------------------------------------
def _sculpt_schedule(frame_idx: int) -> tuple[float, float, str]:
    """Return seamless (alpha, azim_deg, phase_label) for 64-frame 4.0s loop."""
    # Gentle seamless azimuth sway centered around Q1 45-deg viewing sector
    az_deg = -50.0 - 15.0 * math.cos(2.0 * math.pi * frame_idx / SCULPT_N)

    if frame_idx <= 7:
        return 0.0, az_deg, "FLAT 4QPM BASELINE"
    if frame_idx <= 27:
        u = (frame_idx - 7) / 20.0
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        return alpha, az_deg, "SCULPTING WAVEFRONT"
    if frame_idx <= 43:
        return 1.0, az_deg, "STAGE-3 DUAL-DM 4QPM"
    if frame_idx <= 59:
        u = (frame_idx - 43) / 16.0
        alpha = 0.5 * (1.0 + math.cos(math.pi * u))
        return alpha, az_deg, "RETURNING TO FLAT"
    return 0.0, az_deg, "FLAT 4QPM BASELINE"


def _init_sculpt_worker(state: dict[str, Any]) -> None:
    """Initialize DualDm4qpmPropagator & finite-star/planet inputs per worker."""
    prop = oc4.DualDm4qpmPropagator(r_lyot=state["r_lyot"], n_grid=256, n_pup=96)
    _SCULPT_STATE.clear()
    _SCULPT_STATE.update(state)
    _SCULPT_STATE["prop"] = prop

    # Finite stellar disk (R_star = 0.020 l/D at lam_c) via exact 5-pt quadrature
    xs_s, ys_s, ws_s = oc4.five_point_disk_quadrature(SCULPT_RSTAR_LD)
    ph_s = 1j * math.pi * (
        xs_s[:, None, None] * prop.uu[None, :, :]
        + ys_s[:, None, None] * prop.vv[None, :, :]
    )
    _SCULPT_STATE["e_star_b"] = prop.p_ent[None, :, :] * np.exp(ph_s)
    _SCULPT_STATE["w_star_b"] = ws_s

    # Off-axis planet at 45 deg: (rho / sqrt(2), rho / sqrt(2))
    xp_loc = state["xp_ref"] * state["sc"]
    yp_loc = state["yp_ref"] * state["sc"]
    _SCULPT_STATE["e_pl0"] = prop.p_ent * np.exp(
        1j * math.pi * (xp_loc * prop.uu + yp_loc * prop.vv)
    )

    # Smooth circular-masked DM thumbnails for live sidebar readout
    in_pup = np.abs(prop.coords) <= 1.02
    c_idx = np.flatnonzero(in_pup)
    c_mm = prop.coords[c_idx] * 16.0
    xx_c, yy_c = np.meshgrid(c_mm, c_mm, indexing="ij")
    rr_c = np.hypot(xx_c, yy_c)
    s1 = prop.dm_surface_um(state["a1_um"])[np.ix_(c_idx, c_idx)] * 1.0e3
    s2 = prop.dm_surface_um(state["a2_um"])[np.ix_(c_idx, c_idx)] * 1.0e3
    _SCULPT_STATE["s1_thumb"] = np.where(rr_c <= 16.0, s1, np.nan)
    _SCULPT_STATE["s2_thumb"] = np.where(rr_c <= 16.0, s2, np.nan)


def _render_sculpt_frame(frame_idx: int) -> tuple[int, np.ndarray]:
    """Render one 1280x720 3D log10 focal-plane sculpting frame for 4QPM."""
    st = _SCULPT_STATE
    prop: oc4.DualDm4qpmPropagator = st["prop"]
    alpha, az_deg, phase_lbl = _sculpt_schedule(frame_idx)

    a1 = alpha * st["a1_um"]
    a2 = alpha * st["a2_um"]
    lam_c = st["lam_c"]
    sc = st["sc"]
    cx = st["cx"]
    cy = st["cy"]
    xx = st["xx"]
    yy = st["yy"]
    xp_r = st["xp_ref"]
    yp_r = st["yp_ref"]
    r_ap = st["r_ap_ref"]

    # Propagate finite stellar disk (R_star = 0.020 l/D) + 1e-5 planet at 45 deg
    el_s, _ = prop.propagate_to_lyot_batch(
        st["e_star_b"], lam_c, a1, a2, st["z1_m"], st["z2_m"]
    )
    ef_s = prop.propagate_to_focal_grid(el_s, cx * sc, cy * sc)
    ws = st["w_star_b"]
    i_star = np.sum(ws[:, None, None] * (np.abs(ef_s) ** 2), axis=0) / prop.i_peak_lyot

    el_p, _ = prop.propagate_to_lyot(st["e_pl0"], lam_c, a1, a2, st["z1_m"], st["z2_m"])
    ef_p = prop.propagate_to_focal_grid(el_p, cx * sc, cy * sc)
    i_planet = (np.abs(ef_p) ** 2) / prop.i_peak_lyot

    dh_mask = ((xx - xp_r) ** 2 + (yy - yp_r) ** 2) <= (r_ap ** 2)
    core_mask = ((xx - xp_r) ** 2 + (yy - yp_r) ** 2) <= (st["r_core_ref"] ** 2)
    mean_c = float(np.mean(i_star[dh_mask]))
    core_sum = float(np.sum(i_planet[core_mask]))
    core_prog = (core_sum - st["flat_core_sum"]) / max(
        st["dual_core_sum"] - st["flat_core_sum"], 1.0e-12
    )
    core_prog = float(np.clip(core_prog, 0.0, 1.0))
    core_strehl_pct = 100.0 + (st["band_core_pct"] - 100.0) * core_prog
    t10_speedup = 1.0 + (st["band_t10_speedup"] - 1.0) * core_prog

    z_tot = np.log10(np.maximum(i_star + SCULPT_PL_CONTRAST * i_planet, 1.0e-10))
    z_surf = np.clip(z_tot, SCULPT_ZMIN, SCULPT_ZMAX)

    cmap = matplotlib.colormaps["inferno"]
    ls = LightSource(azdeg=315.0, altdeg=46.0)
    rgb_sh = ls.shade(
        z_surf, cmap=cmap, vert_exag=0.36, blend_mode="soft",
        vmin=SCULPT_ZMIN, vmax=SCULPT_ZMAX,
    )

    fig = Figure(figsize=(SCULPT_W / 100.0, SCULPT_H / 100.0), dpi=100)
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.005, 0.035, 0.658, 0.845], projection="3d")
    ax.set_facecolor("white")
    ax.plot_surface(
        xx, yy, z_surf, facecolors=rgb_sh, rstride=1, cstride=1,
        linewidth=0.0, antialiased=False, shade=False, zorder=3,
    )

    # Orthogonal 4QPM null-seam lines (x = 0 and y = 0) on base floor (underneath PSF)
    ax.plot(
        [0.0, 0.0], [float(cy[0]), float(cy[-1])], [SCULPT_ZMIN + 0.02, SCULPT_ZMIN + 0.02],
        color="#64748B", lw=1.35, ls="--", alpha=0.82, zorder=1,
    )
    ax.plot(
        [float(cx[0]), float(cx[-1])], [0.0, 0.0], [SCULPT_ZMIN + 0.02, SCULPT_ZMIN + 0.02],
        color="#64748B", lw=1.35, ls="--", alpha=0.82, zorder=1,
    )
    # 45-deg optimal planet corridor floor ray
    ax.plot(
        [0.0, float(cx[-1]) - 0.1], [0.0, float(cy[-1]) - 0.1],
        [SCULPT_ZMIN + 0.02, SCULPT_ZMIN + 0.02],
        color=HEX_EMERALD_BRIGHT, lw=1.35, ls=":", alpha=0.85, zorder=1,
    )

    # Glowing cyan 3.0 l_sub/D MEFS aperture ring centered at 45 deg (xp_r, yp_r)
    th = np.linspace(0.0, 2.0 * math.pi, 144)
    rx = xp_r + r_ap * np.cos(th)
    ry = yp_r + r_ap * np.sin(th)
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
    z_top_rim = -3.12
    ax.plot(
        rx, ry, np.full_like(th, z_top_rim),
        color=HEX_CYAN_BRIGHT, lw=4.0, alpha=0.28, zorder=9,
    )
    ax.plot(rx, ry, np.full_like(th, z_top_rim), color="#0891B2", lw=2.0, alpha=0.98, zorder=10)
    ax.plot(rx, ry, z_ring + 0.06, color=HEX_CYAN_BRIGHT, lw=2.1, alpha=0.95, zorder=10)
    ax.plot(
        rx, ry, np.full_like(th, SCULPT_ZMIN + 0.03),
        color=HEX_CYAN_BRIGHT, lw=1.4, ls="--", alpha=0.72, zorder=2,
    )
    for k_post in range(8):
        ang = 2.0 * math.pi * k_post / 8.0
        px = xp_r + r_ap * math.cos(ang)
        py = yp_r + r_ap * math.sin(ang)
        ax.plot(
            [px, px], [py, py], [SCULPT_ZMIN + 0.04, z_top_rim],
            color=HEX_CYAN_BRIGHT, lw=0.90, ls=":", alpha=0.48, zorder=8,
        )

    # Planet peak beacon at 45 deg (xp_r, yp_r) & Star null center pin at (0, 0)
    ix_p = int(np.argmin(np.abs(cx - xp_r)))
    iy_p = int(np.argmin(np.abs(cy - yp_r)))
    z_pl_tip = float(z_surf[ix_p, iy_p])
    ax.plot(
        [xp_r, xp_r], [yp_r, yp_r], [z_pl_tip + 0.06, -3.52],
        color=HEX_EMERALD_BRIGHT, lw=2.0, alpha=0.96, zorder=11,
    )
    ax.scatter(
        [xp_r], [yp_r], [z_pl_tip + 0.06], s=48, color="#34D399",
        edgecolors="white", linewidths=1.1, zorder=12,
    )
    ax.text(
        xp_r, yp_r, -3.35, "10⁻⁵ Planet (45°)",
        fontsize=9.0, fontweight="bold", color="#047857", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": HEX_EMERALD_BRIGHT, "alpha": 0.95},
        zorder=14,
    )
    ax.plot(
        [0.0, 0.0], [0.0, 0.0], [SCULPT_ZMIN, -3.14],
        color="#64748B", lw=1.15, ls=":", zorder=7,
    )
    ax.text(
        0.0, 0.0, -3.02, "Star (R*=0.02 λ/D)",
        fontsize=8.3, fontweight="bold", color=HEX_NAVY, ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": HEX_NAVY, "alpha": 0.94},
        zorder=13,
    )

    ax.set_xlim(float(cx[0]), float(cx[-1]))
    ax.set_ylim(float(cy[0]), float(cy[-1]))
    ax.set_zlim(SCULPT_ZMIN, SCULPT_ZMAX)
    ax.set_box_aspect((1.05, 1.05, 0.72))
    ax.view_init(elev=31.5, azim=az_deg)

    ax.set_xlabel("x [λ₁.₆₅ / D]", fontsize=9.6, fontweight="bold", labelpad=8)
    ax.set_ylabel("y [λ₁.₆₅ / D]", fontsize=9.6, fontweight="bold", labelpad=8)
    ax.set_zlabel("log₁₀(I / I_peak)", fontsize=9.5, fontweight="bold", labelpad=7)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.set_yticks([-2, -1, 0, 1, 2, 3])
    ax.set_zticks([-7, -6, -5, -4, -3])
    ax.tick_params(labelsize=8.4, pad=2)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.965, 0.975, 0.99, 0.80))
        pane.set_edgecolor(HEX_BORDER)
    ax.grid(True, linestyle=":", color=HEX_BORDER, alpha=0.8)

    # Vertical inferno colorbar between 3D surface and telemetry sidebar
    cax = fig.add_axes([0.678, 0.14, 0.016, 0.64])
    sm = ScalarMappable(norm=Normalize(vmin=SCULPT_ZMIN, vmax=SCULPT_ZMAX), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("log₁₀(I_star + 10⁻⁵ I_planet)", fontsize=9.1, fontweight="bold")
    cb.ax.tick_params(labelsize=8.3)

    # Full-canvas 2D HUD overlay
    ax_hud = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_hud.set_xlim(0.0, 1.0)
    ax_hud.set_ylim(0.0, 1.0)
    ax_hud.axis("off")

    ax_hud.text(
        0.024, 0.958,
        "4QPM Dual-DM Wavefront Sculpting — 3D Log₁₀(Focal Plane) Topography",
        fontsize=14.8, fontweight="bold", color=HEX_NAVY, va="center", ha="left",
    )
    ax_hud.text(
        0.024, 0.918,
        f"ρ = {st['rho_ref']:.1f} λ₁.₆₅/D (45° PA)  |  λ = {lam_c:.3f} μm  |  "
        f"Finite Star R* = {SCULPT_RSTAR_LD:.3f} λ/D  |  Cyan: 3.0 λ_sub/D MEFS Ap.  |  "
        "Relay ±6.0 m",
        fontsize=9.6, color=HEX_SLATE_MID, va="center", ha="left",
    )

    # Card 1: Phase badge & alpha actuation progress bar
    sb_x, sb_w = 0.754, 0.228
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.725), sb_w, 0.155,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC", ec=HEX_BORDER, lw=1.3,
        )
    )
    pill_col = (
        HEX_SLATE_MID if alpha < 0.02 else (HEX_TEAL if alpha > 0.98 else HEX_BLUE)
    )
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x + 0.014, 0.822), sb_w - 0.028, 0.042,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            fc=pill_col, ec="none",
        )
    )
    ax_hud.text(
        sb_x + 0.5 * sb_w, 0.843, phase_lbl,
        fontsize=9.0, fontweight="bold", color="white", ha="center", va="center",
    )
    ax_hud.text(
        sb_x + 0.016, 0.788, f"DM Actuation  α = {alpha:4.2f}",
        fontsize=10.0, fontweight="bold", family="monospace", color=HEX_NAVY,
        ha="left", va="center",
    )
    bar_x, bar_y, bar_w, bar_h = sb_x + 0.016, 0.744, sb_w - 0.032, 0.024
    ax_hud.add_patch(
        FancyBboxPatch(
            (bar_x, bar_y), bar_w, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            fc="#E2E8F0", ec=HEX_BORDER, lw=0.8,
        )
    )
    if alpha > 0.005:
        ax_hud.add_patch(
            FancyBboxPatch(
                (bar_x, bar_y), max(bar_w * alpha, 0.008), bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.006",
                fc=pill_col, ec="none",
            )
        )

    # Card 2: Live 4QPM WFC metrics
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.382), sb_w, 0.322,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC", ec=HEX_BORDER, lw=1.3,
        )
    )
    ax_hud.text(
        sb_x + 0.016, 0.680, "LIVE 4QPM TELEMETRY",
        fontsize=8.9, fontweight="bold", color=HEX_SLATE_MID, ha="left", va="center",
    )
    dm1_rms_live = alpha * st["dm1_rms_nm"]
    dm2_rms_live = alpha * st["dm2_rms_nm"]
    rows = (
        ("DM1 RMS:", f"{dm1_rms_live:5.1f} nm", HEX_BLUE),
        ("DM2 RMS:", f"{dm2_rms_live:5.1f} nm", HEX_TEAL),
        ("Core Strehl:", f"{core_strehl_pct:6.2f}%", HEX_EMERALD),
        ("Finite-Star C:", f"{mean_c:8.2e}", HEX_NAVY),
        ("MEFS t₁₀ Gain:", f"{t10_speedup:5.3f}×", HEX_CRIMSON if alpha > 0.5 else HEX_NAVY),
        ("Camera Azim:", f"{az_deg:+5.1f}°", HEX_SLATE_MID),
    )
    for k, (lbl, val, vcol) in enumerate(rows):
        yk = 0.632 - k * 0.044
        ax_hud.text(
            sb_x + 0.016, yk, lbl, fontsize=9.0, color=HEX_SLATE_DARK, ha="left", va="center"
        )
        ax_hud.text(
            sb_x + sb_w - 0.016, yk, val,
            fontsize=9.8, fontweight="bold", family="monospace", color=vcol,
            ha="right", va="center",
        )

    # Card 3: Live DM1 & DM2 circular thumbnails scaling with alpha
    ax_hud.add_patch(
        FancyBboxPatch(
            (sb_x, 0.068), sb_w, 0.294,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#F8FAFC", ec=HEX_BORDER, lw=1.3,
        )
    )
    ax_hud.text(
        sb_x + 0.5 * sb_w, 0.338, "ACTIVE DUAL-DM SURFACES",
        fontsize=8.5, fontweight="bold", color=HEX_SLATE_MID, ha="center", va="center",
    )
    dm_vmax = 56.0
    for x_ax, key_s, lbl_m, ec_m in (
        (sb_x + 0.010, "s1_thumb", "DM1 (−6 m)", HEX_BLUE),
        (sb_x + 0.116, "s2_thumb", "DM2 (+6 m)", HEX_TEAL),
    ):
        ax_dm = fig.add_axes([x_ax, 0.105, 0.100, 0.195])
        ax_dm.set_facecolor("#F8FAFC")
        im_arr = (alpha * st[key_s]).T
        ax_dm.imshow(
            im_arr, origin="lower", extent=(-16.0, 16.0, -16.0, 16.0),
            cmap="RdBu_r", vmin=-dm_vmax, vmax=dm_vmax, interpolation="bilinear",
        )
        ax_dm.add_patch(Circle((0.0, 0.0), 16.0, fill=False, ec=ec_m, lw=1.4))
        ax_dm.plot([0.0, 10.5], [0.0, 10.5], color=HEX_EMERALD, lw=1.1, ls="--", alpha=0.85)
        ax_dm.set_xlim(-17.0, 17.0)
        ax_dm.set_ylim(-17.0, 17.0)
        ax_dm.set_aspect("equal")
        ax_dm.axis("off")
        ax_hud.text(
            x_ax + 0.050, 0.090, lbl_m,
            fontsize=8.5, fontweight="bold", color=ec_m, ha="center", va="center",
        )

    ax_hud.text(
        0.024, 0.018,
        "Dual-DM diffracts starlight into unused Q2/Q4 wings while boosting 45° planet "
        f"core Strehl (100% → {st['band_core_pct']:.2f}%) & "
        f"MEFS R=500 t₁₀ ({st['band_t10_speedup']:.3f}× vs flat)",
        fontsize=8.6, color=HEX_SLATE_MID, ha="left", va="center",
    )

    return frame_idx, _fig_to_rgb(fig)


def render_4qpm_wavefront_sculpting_animation(design: dict[str, Any]) -> dict[str, Any]:
    """Render 64-frame 3D Dual-DM wavefront sculpting MP4, GIF & keyframes."""
    t0 = time.perf_counter()
    s3 = design["s3"]
    d3 = np.load(STAGE3_NPZ)

    z1_m, z2_m = float(d3["z1_m"]), float(d3["z2_m"])
    rho_r = float(d3["rhos_ref_ld"][SCULPT_IRHO])
    a1_um = np.asarray(d3["a1_all_um"][SCULPT_IRHO], dtype=np.float64)
    a2_um = np.asarray(d3["a2_all_um"][SCULPT_IRHO], dtype=np.float64)
    meta = s3["separations"][SCULPT_IRHO]

    lam_c = float(oc4.build_subbands()[10]["lam_c"])  # 1.362 um center
    sc = oc4.LAM_REF_UM / lam_c
    r_ap_ref = oc4.MEFS_APERTURE_RADIUS_LD / sc
    r_core_ref = oc4.CORE_STREHL_RADIUS_LD / sc
    xp_ref = rho_r / math.sqrt(2.0)
    yp_ref = rho_r / math.sqrt(2.0)

    cx = np.linspace(-2.05, 3.35, 132)
    cy = np.linspace(-2.05, 3.35, 132)
    xx, yy = np.meshgrid(cx, cy, indexing="ij")
    core_mask = ((xx - xp_ref) ** 2 + (yy - yp_ref) ** 2) <= (r_core_ref ** 2)

    # Precompute Flat and Full-Dual planet core sums for exact live scaling
    prop = oc4.DualDm4qpmPropagator(r_lyot=design["r_lyot"], n_grid=256, n_pup=96)
    e_pl0 = prop.p_ent * np.exp(
        1j * math.pi * (xp_ref * sc * prop.uu + yp_ref * sc * prop.vv)
    )
    zeros = np.zeros_like(a1_um)
    el_p0, _ = prop.propagate_to_lyot(e_pl0, lam_c, zeros, zeros, z1_m, z2_m)
    i_p0 = (np.abs(prop.propagate_to_focal_grid(el_p0, cx * sc, cy * sc)) ** 2) / prop.i_peak_lyot
    el_p1, _ = prop.propagate_to_lyot(e_pl0, lam_c, a1_um, a2_um, z1_m, z2_m)
    i_p1 = (np.abs(prop.propagate_to_focal_grid(el_p1, cx * sc, cy * sc)) ** 2) / prop.i_peak_lyot

    state = {
        "r_lyot": design["r_lyot"],
        "z1_m": z1_m,
        "z2_m": z2_m,
        "rho_ref": rho_r,
        "xp_ref": xp_ref,
        "yp_ref": yp_ref,
        "a1_um": a1_um,
        "a2_um": a2_um,
        "dm1_rms_nm": float(meta["dm1_rms_nm"]),
        "dm2_rms_nm": float(meta["dm2_rms_nm"]),
        "band_core_pct": 100.0 * float(meta["rel_core_vs_flat"]),
        "band_t10_speedup": float(meta["t_avg_speedup_vs_flat"]),
        "lam_c": lam_c,
        "sc": sc,
        "r_ap_ref": r_ap_ref,
        "r_core_ref": r_core_ref,
        "cx": cx,
        "cy": cy,
        "xx": xx,
        "yy": yy,
        "flat_core_sum": float(np.sum(i_p0[core_mask])),
        "dual_core_sum": float(np.sum(i_p1[core_mask])),
    }

    frames: list[np.ndarray | None] = [None] * SCULPT_N
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_sculpt_worker,
        initargs=(state,),
    ) as pool:
        for idx, rgb in pool.map(_render_sculpt_frame, range(SCULPT_N)):
            frames[idx] = rgb

    rgb_list = [f for f in frames if f is not None]
    assert len(rgb_list) == SCULPT_N

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    v_flat = PANEL_DIR / "verify_dh3d_flat.png"
    v_dual = PANEL_DIR / "verify_dh3d_dual.png"
    Image.fromarray(rgb_list[0]).save(v_flat)
    Image.fromarray(rgb_list[32]).save(v_dual)

    out_mp4 = VIDEO_DIR / "03_4qpm_3d_wavefront_sculpting.mp4"
    out_gif = FIG_DIR / "anim_4qpm_3d_wavefront_sculpting.gif"
    _encode_mp4_from_frames(rgb_list, out_mp4, fps=SCULPT_FPS, crf=18)
    gif_mb = _encode_gif_target_mb(
        out_mp4, out_gif, width=720, height=405, fps=SCULPT_GIF_FPS
    )
    dt = time.perf_counter() - t0
    print(
        f"[5/5] 4QPM 3D sculpting movie done in {dt:.1f}s | "
        f"MP4={out_mp4.stat().st_size / 1e6:.2f} MB | GIF={gif_mb:.2f} MB"
    )
    return {
        "mp4": out_mp4,
        "gif": out_gif,
        "verify": [v_flat, v_dual],
        "n_frames": SCULPT_N,
        "gif_mb": gif_mb,
    }


def main() -> None:
    """Execute full 3D visualization and animation pipeline for 4QPM/MEFS."""
    t_start = time.perf_counter()
    design = load_4qpm_design()

    res_hero = render_4qpm_hero_and_slide(design)
    p_layout = save_4qpm_system_layout_schematic(design)
    res_turn = render_4qpm_turntable_animation(design)
    res_panels = render_static_3d_panels(design)
    res_sculpt = render_4qpm_wavefront_sculpting_animation(design)

    print("\n=== ALL 4QPM/MEFS 3D VISUALIZATIONS & ANIMATIONS COMPLETE ===")
    all_paths = [
        res_hero["hero"],
        res_hero["slide"],
        p_layout,
        res_turn["mp4"],
        res_turn["gif"],
        *res_turn["verify"],
        res_panels["bench"],
        res_panels["inner"],
        res_panels["outer"],
        res_sculpt["mp4"],
        res_sculpt["gif"],
        *res_sculpt["verify"],
    ]
    for p in all_paths:
        sz = p.stat().st_size / (1024.0 * 1024.0)
        print(f"  {p}  ({sz:.2f} MB)")
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
