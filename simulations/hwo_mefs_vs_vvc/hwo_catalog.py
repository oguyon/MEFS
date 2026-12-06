#!/usr/bin/env python3
"""Build the HWO target catalog for MEFS vs. VVC coronagraph comparisons.

Fetches specified target tiers (e.g., Tier A or Tiers A+B) from the NASA Exoplanet
Archive ExEP Mission Star List (`di_stars_exep`), cross-matches 2MASS H-band
photometry via MAST TICv8, validates against the Pecaut & Mamajek (2013 / EEM
2022.04.16) main-sequence (V - H)(Teff) relation with NASA Exoplanet Archive
`stellarhosts` fallback, and computes H-band (1.65 um, D=6 m, configurable R)
photometric and astrophysical quantities.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any
import urllib.parse
import urllib.request

import numpy as np

# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
NEA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST_API_URL = "https://mast.stsci.edu/api/v0/invoke"

EXEP_COLUMNS = (
    "tic_id,hip_name,hd_name,hr_name,gj_name,hostname,sy_dist,ra,dec,"
    "sy_vmag,sy_bvmag,st_spectype,st_teff,st_lum,st_rad,st_diam,"
    "st_eei_orbsep,st_eei_angsep,st_etwin_bratio,target_group"
)

# -----------------------------------------------------------------------------
# Physical, Telescope, and Astrophysical Constants
# -----------------------------------------------------------------------------
D_TEL_M = 6.0
LAMBDA_UM = 1.65
LAMBDA_M = LAMBDA_UM * 1.0e-6
R_SPEC = 100.0
DLAM_UM = LAMBDA_UM / R_SPEC  # 0.0165 um
ETA_SYS = 0.25
A_TEL_M2 = math.pi * (0.5 * D_TEL_M) ** 2

RAD_TO_ARCSEC = 206264.80624709636
LD_AS = (LAMBDA_M / D_TEL_M) * RAD_TO_ARCSEC
OMEGA_LD_AS2 = LD_AS ** 2

# 2MASS H-band zero-magnitude flux density (Cohen et al. 2003): 1.133e-9 W/m^2/um
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
F_LAMBDA_0_H = 1.133e-9
E_PHOTON_H = H_PLANCK * C_LIGHT / LAMBDA_M
PHI_0 = (F_LAMBDA_0_H * DLAM_UM) / E_PHOTON_H  # [ph / s / m^2]

ALBEDO_H = 0.22
R_EARTH_KM = 6378.137
AU_KM = 1.495978707e8
ZODI_H_RED = 1.30
V_MINUS_H_SUN = 1.49
M_H_SUN = 3.34
MU_V_EZ1_SUN = 22.53
MU_H_EZ1_SUN = MU_V_EZ1_SUN - V_MINUS_H_SUN - 2.5 * math.log10(ZODI_H_RED)

OBLIQUITY_DEG = 23.4392911
OBLIQUITY_RAD = math.radians(OBLIQUITY_DEG)

# Levasseur-Regourd & Dumont (1980) minimum zodiacal light m_V / arcsec^2 vs |beta|
LRD80_B_GRID_DEG = np.array([0.0, 10.0, 20.0, 29.0, 45.0, 60.0, 75.0, 90.0])
LRD80_MV_GRID = np.array([22.24, 22.48, 22.75, 22.95, 23.13, 23.22, 23.26, 23.28])

VH_RESIDUAL_MAX_MAG = 0.45

# Pecaut & Mamajek (2013, ApJS 208, 9; Mamajek EEM table 2022.04.16) main-sequence
# relation covering Teff in [3270, 7020] K (strictly spans [3601, 6745] K).
# Columns: (SpT, Teff [K], B-V [mag], V-H = (V-Ks) - (H-Ks) [mag])
MAMAJEK_MS_TABLE: tuple[tuple[str, float, float, float], ...] = (
    ("M3.5V", 3270.0, 1.600, 4.731),
    ("M3V",   3430.0, 1.530, 4.348),
    ("M2.5V", 3470.0, 1.522, 4.186),
    ("M2V",   3560.0, 1.505, 3.996),
    ("M1.5V", 3620.0, 1.495, 3.873),
    ("M1V",   3660.0, 1.485, 3.778),
    ("M0.5V", 3770.0, 1.445, 3.632),
    ("M0V",   3850.0, 1.420, 3.460),
    ("K9V",   3930.0, 1.400, 3.370),
    ("K8V",   3990.0, 1.363, 3.309),
    ("K7V",   4100.0, 1.340, 3.186),
    ("K6V",   4300.0, 1.240, 2.932),
    ("K5V",   4440.0, 1.150, 2.748),
    ("K4V",   4600.0, 1.090, 2.577),
    ("K3V",   4830.0, 0.990, 2.291),
    ("K2V",   5100.0, 0.884, 2.032),
    ("K1V",   5170.0, 0.857, 1.966),
    ("K0V",   5270.0, 0.816, 1.862),
    ("G9V",   5380.0, 0.775, 1.770),
    ("G8V",   5480.0, 0.730, 1.686),
    ("G7V",   5550.0, 0.710, 1.625),
    ("G6V",   5600.0, 0.700, 1.612),
    ("G5V",   5660.0, 0.680, 1.559),
    ("G4V",   5680.0, 0.670, 1.536),
    ("G3V",   5720.0, 0.660, 1.514),
    ("G2V",   5770.0, 0.650, 1.491),
    ("G1V",   5860.0, 0.622, 1.430),
    ("G0V",   5930.0, 0.595, 1.370),
    ("F9.5V", 5990.0, 0.580, 1.338),
    ("F9V",   6050.0, 0.560, 1.272),
    ("F8V",   6180.0, 0.530, 1.229),
    ("F7V",   6280.0, 0.500, 1.161),
    ("F6V",   6350.0, 0.486, 1.133),
    ("F5V",   6550.0, 0.440, 1.025),
    ("F4V",   6670.0, 0.410, 0.960),
    ("F3V",   6750.0, 0.390, 0.913),
    ("F2V",   6820.0, 0.370, 0.875),
    ("F1V",   7020.0, 0.330, 0.772),
)

_MAMAJEK_TEFF = np.array([row[1] for row in MAMAJEK_MS_TABLE], dtype=np.float64)
_MAMAJEK_VH = np.array([row[3] for row in MAMAJEK_MS_TABLE], dtype=np.float64)
_MAMAJEK_BV_REV = np.array([row[2] for row in reversed(MAMAJEK_MS_TABLE)], dtype=np.float64)
_MAMAJEK_VH_REV = np.array([row[3] for row in reversed(MAMAJEK_MS_TABLE)], dtype=np.float64)

EXPECTED_TIER_COUNTS: dict[str, int] = {"A": 47, "B": 51}

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUT_CSV = OUTPUT_DIR / "hwo_tier_a_catalog.csv"
OUT_JSON = OUTPUT_DIR / "hwo_tier_a_catalog.json"

CSV_COLUMNS = [
    "tic_id",
    "tic_id_num",
    "hip_name",
    "hd_name",
    "hr_name",
    "gj_name",
    "hostname",
    "target_group",
    "sy_dist",
    "ra",
    "dec",
    "sy_vmag",
    "sy_bvmag",
    "st_spectype",
    "st_teff",
    "st_lum",
    "st_rad",
    "st_diam",
    "st_eei_orbsep",
    "st_eei_angsep",
    "st_etwin_bratio",
    "hmag",
    "hmag_source",
    "hmag_tic",
    "e_hmag_tic",
    "vh_obs",
    "vh_mamajek",
    "vh_mamajek_bv",
    "vh_residual",
    "abs_ecl_lat_deg",
    "mu_v_zodi",
    "mu_h_zodi",
    "rho_p_ld",
    "r_star_ld",
    "c_planet",
    "m_h_abs",
    "f_star_eps",
    "f_planet_eps",
    "i_zodi_ld2_eps",
    "i_ez3z_ld2_eps",
]


def parse_tic_id_num(tic_id_raw: str) -> int:
    """Extract numeric TIC ID from raw ExEP string (which may wrap an HTML link)."""
    match = re.search(r"TIC\s+(\d+)", tic_id_raw)
    if not match:
        raise ValueError(f"Could not parse numeric TIC ID from: {tic_id_raw!r}")
    return int(match.group(1))


def _to_optional_float(val: Any) -> float | None:
    """Convert numeric value or empty string/None to finite float or None."""
    if val is None:
        return None
    if isinstance(val, str):
        val = val.strip()
        if not val:
            return None
    num = float(val)
    if not math.isfinite(num):
        return None
    return num


def mamajek_vh_from_teff(teff_k: float) -> float:
    """Interpolate Pecaut & Mamajek (2013) main-sequence (V - H) from Teff [K]."""
    return float(np.interp(teff_k, _MAMAJEK_TEFF, _MAMAJEK_VH))


def mamajek_vh_from_bv(b_minus_v: float) -> float:
    """Interpolate Pecaut & Mamajek (2013) main-sequence (V - H) from (B - V) [mag]."""
    return float(np.interp(b_minus_v, _MAMAJEK_BV_REV, _MAMAJEK_VH_REV))


def ecliptic_lat_abs_deg(ra_deg: float, dec_deg: float) -> float:
    """Compute |ecliptic latitude| [deg] from J2000 equatorial (ra, dec) [deg]."""
    ra_rad = math.radians(ra_deg)
    dec_rad = math.radians(dec_deg)
    sin_b = (
        math.sin(dec_rad) * math.cos(OBLIQUITY_RAD)
        - math.cos(dec_rad) * math.sin(OBLIQUITY_RAD) * math.sin(ra_rad)
    )
    sin_b_clamped = max(-1.0, min(1.0, sin_b))
    return abs(math.degrees(math.asin(sin_b_clamped)))


def zodi_surface_brightness_h(abs_ecl_lat_deg: float) -> tuple[float, float]:
    """Return (mu_v_zodi, mu_h_zodi) [mag/arcsec^2] from Levasseur-Regourd (1980)."""
    mu_v = float(np.interp(abs_ecl_lat_deg, LRD80_B_GRID_DEG, LRD80_MV_GRID))
    mu_h = mu_v - V_MINUS_H_SUN - 2.5 * math.log10(ZODI_H_RED)
    return mu_v, mu_h


def compute_phi_0(r_spec: float = R_SPEC) -> tuple[float, float]:
    """Return (dlam_um, phi_0 [ph/s/m^2]) for spectral resolution R."""
    if not math.isfinite(r_spec) or r_spec <= 0.0:
        raise ValueError(f"Spectral resolution r_spec must be finite and > 0, got {r_spec!r}")
    dlam_um = LAMBDA_UM / r_spec
    phi_0 = (F_LAMBDA_0_H * dlam_um) / E_PHOTON_H
    return dlam_um, phi_0


def parse_tiers(tiers_arg: str | Sequence[str]) -> tuple[str, ...]:
    """Parse comma-separated or sequence tier labels into validated unique tuples."""
    if isinstance(tiers_arg, str):
        raw_items = [item.strip().upper() for item in tiers_arg.split(",") if item.strip()]
    else:
        raw_items = [str(item).strip().upper() for item in tiers_arg if str(item).strip()]
    if not raw_items:
        raise ValueError("At least one target_group tier must be specified")
    tiers: list[str] = []
    for tier in raw_items:
        if not re.fullmatch(r"[A-Z0-9_]+", tier):
            raise ValueError(f"Invalid target_group tier label: {tier!r}")
        if tier not in tiers:
            tiers.append(tier)
    return tuple(tiers)


def _normalize_hd(hd_name: str) -> str:
    """Collapse whitespace and strip trailing binary component suffix from an HD name."""
    collapsed = re.sub(r"\s+", " ", hd_name.strip())
    return re.sub(r"\s+[A-Z]+$", "", collapsed)


def _extract_hd_component(hd_name: str) -> str:
    """Return trailing binary component suffix (e.g. 'A', 'B') or empty string."""
    match = re.search(r"\s+([A-Z]+)$", hd_name.strip())
    return match.group(1) if match else ""


def fetch_exep_targets(
    tiers: Sequence[str] = ("A",),
    timeout_s: int = 30,
) -> list[dict[str, Any]]:
    """Fetch targets for requested `target_group` tiers from NASA ExEP `di_stars_exep`."""
    norm_tiers = parse_tiers(tiers)
    if len(norm_tiers) == 1:
        where_clause = f"target_group='{norm_tiers[0]}'"
    else:
        groups_sql = ",".join(f"'{t}'" for t in norm_tiers)
        where_clause = f"target_group in ({groups_sql})"

    query = (
        f"select {EXEP_COLUMNS} from di_stars_exep "
        f"where {where_clause} order by st_eei_angsep desc"
    )
    data = urllib.parse.urlencode({"query": query, "format": "csv"}).encode("utf-8")
    req = urllib.request.Request(NEA_TAP_URL, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        text = resp.read().decode("utf-8")

    raw_rows = list(csv.DictReader(io.StringIO(text)))
    targets: list[dict[str, Any]] = []
    seen_tics: set[int] = set()
    seen_hds: set[str] = set()

    float_fields = (
        "sy_dist",
        "ra",
        "dec",
        "sy_vmag",
        "sy_bvmag",
        "st_teff",
        "st_lum",
        "st_rad",
        "st_diam",
        "st_eei_orbsep",
        "st_eei_angsep",
        "st_etwin_bratio",
    )

    for row in raw_rows:
        tic_num = parse_tic_id_num(row["tic_id"])
        hd_name = row["hd_name"].strip()
        if tic_num in seen_tics:
            raise ValueError(f"Duplicate TIC ID in ExEP response: {tic_num}")
        if hd_name in seen_hds:
            raise ValueError(f"Duplicate HD name in ExEP response: {hd_name}")
        seen_tics.add(tic_num)
        seen_hds.add(hd_name)

        entry: dict[str, Any] = {
            "tic_id": f"TIC {tic_num}",
            "tic_id_num": tic_num,
            "hip_name": row["hip_name"].strip(),
            "hd_name": hd_name,
            "hr_name": row["hr_name"].strip(),
            "gj_name": row["gj_name"].strip(),
            "hostname": row["hostname"].strip(),
            "target_group": row["target_group"].strip(),
            "st_spectype": row["st_spectype"].strip(),
        }
        for field in float_fields:
            val = _to_optional_float(row[field])
            if val is None:
                raise ValueError(f"Missing required numeric field {field} for {hd_name}")
            entry[field] = val
        targets.append(entry)

    return targets


def fetch_exep_tier_a(timeout_s: int = 30) -> list[dict[str, Any]]:
    """Fetch all 47 Tier A targets from NASA ExEP `di_stars_exep` via TAP."""
    return fetch_exep_targets(("A",), timeout_s=timeout_s)


def fetch_mast_tic_batch(
    tic_ids: list[int],
    timeout_s: int = 60,
) -> dict[int, dict[str, Any]]:
    """Query MAST TICv8 API in batch for Hmag, e_Hmag, and cross-check photometry."""
    payload = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,Hmag,e_Hmag,Jmag,Kmag,Vmag,Teff,TWOMASS",
            "filters": [{"paramName": "ID", "values": [str(tid) for tid in tic_ids]}],
        },
    }
    encoded = urllib.parse.urlencode({"request": json.dumps(payload)}).encode("utf-8")
    req = urllib.request.Request(MAST_API_URL, data=encoded, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    if result.get("status") != "COMPLETE":
        raise RuntimeError(f"MAST TICv8 query failed with status={result.get('status')!r}")

    by_id: dict[int, dict[str, Any]] = {}
    for row in result.get("data", []):
        by_id[int(row["ID"])] = row

    missing = [tid for tid in tic_ids if tid not in by_id]
    if missing:
        raise RuntimeError(f"MAST TICv8 missing {len(missing)} TIC IDs: {missing}")
    return by_id


def fetch_nea_stellarhosts(
    targets: list[dict[str, Any]],
    timeout_s: int = 30,
) -> dict[str, list[dict[str, Any]]]:
    """Query NASA Exoplanet Archive `stellarhosts` for fallback `sy_hmag` values."""
    tics = [f"TIC {t['tic_id_num']}" for t in targets]
    hips = [t["hip_name"] for t in targets if t["hip_name"]]
    hosts = [t["hostname"] for t in targets if t["hostname"]]
    hds: set[str] = set()
    for t in targets:
        hd = t["hd_name"]
        if hd:
            hds.add(hd)
            hds.add(_normalize_hd(hd))

    def _sql_in(values: list[str] | set[str]) -> str:
        """Format SQL IN list of escaped single-quoted strings."""
        return ",".join("'" + v.replace("'", "''") + "'" for v in sorted(set(values)))

    query = (
        "select distinct hostname,hd_name,hip_name,tic_id,sy_vmag,sy_hmag,sy_hmagerr1 "
        "from stellarhosts "
        f"where tic_id in ({_sql_in(tics)}) "
        f"or hip_name in ({_sql_in(hips)}) "
        f"or hd_name in ({_sql_in(hds)}) "
        f"or hostname in ({_sql_in(hosts)})"
    )
    data = urllib.parse.urlencode({"query": query, "format": "csv"}).encode("utf-8")
    req = urllib.request.Request(NEA_TAP_URL, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))

    lookup: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sy_hmag = _to_optional_float(row.get("sy_hmag"))
        if sy_hmag is None:
            continue
        nea_hd = re.sub(r"\s+", " ", (row.get("hd_name") or "").strip())
        nea_tic = (row.get("tic_id") or "").strip()
        nea_hip = (row.get("hip_name") or "").strip()
        nea_host = (row.get("hostname") or "").strip()
        rec: dict[str, Any] = {
            "sy_hmag": sy_hmag,
            "sy_hmagerr1": _to_optional_float(row.get("sy_hmagerr1")),
            "tic_id": nea_tic,
            "hd_name": nea_hd,
            "hip_name": nea_hip,
            "hostname": nea_host,
        }
        key_pairs = (
            ("tic_id", nea_tic),
            ("hd_name", nea_hd),
            ("hd_base", _normalize_hd(nea_hd) if nea_hd else ""),
            ("hostname", nea_host),
            ("hip_name", nea_hip),
        )
        for prefix, val in key_pairs:
            if val:
                lookup.setdefault(f"{prefix}:{val}", []).append(rec)
    return lookup


def _nea_record_matches_star(
    star: dict[str, Any],
    rec: dict[str, Any],
    strict_component: bool,
) -> bool:
    """Return True if an NEA `stellarhosts` record does not conflict with `star`."""
    rec_tic = rec.get("tic_id", "")
    if rec_tic and rec_tic != star["tic_id"]:
        return False
    if strict_component:
        star_comp = _extract_hd_component(star["hd_name"])
        rec_comp = _extract_hd_component(rec.get("hd_name", ""))
        if star_comp and rec_comp and star_comp != rec_comp:
            return False
    return True


def _lookup_nea_hmag(
    star: dict[str, Any],
    nea_lookup: dict[str, list[dict[str, Any]]],
) -> float | None:
    """Look up `sy_hmag` in `stellarhosts` by TIC, HD, normalized HD, hostname, or HIP."""
    hd_norm = re.sub(r"\s+", " ", star["hd_name"].strip())
    hd_base = _normalize_hd(hd_norm)
    candidates = [
        (f"tic_id:{star['tic_id']}", False),
        (f"hd_name:{hd_norm}", True),
        (f"hd_base:{hd_base}", True),
        (f"hostname:{star['hostname']}", True),
        (f"hip_name:{star['hip_name']}", True),
    ]
    for key, strict_comp in candidates:
        for rec in nea_lookup.get(key, ()):
            if _nea_record_matches_star(star, rec, strict_comp):
                return float(rec["sy_hmag"])
    return None


def resolve_hmag(
    star: dict[str, Any],
    mast_row: dict[str, Any],
    nea_lookup: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Select validated Hmag with Pecaut & Mamajek (2013) cross-check and fallback."""
    vmag = star["sy_vmag"]
    vh_mamajek = mamajek_vh_from_teff(star["st_teff"])
    vh_mamajek_bv = mamajek_vh_from_bv(star["sy_bvmag"])

    hmag_tic = _to_optional_float(mast_row.get("Hmag"))
    e_hmag_tic = _to_optional_float(mast_row.get("e_Hmag"))

    if hmag_tic is not None:
        vh_obs: float | None = vmag - hmag_tic
        vh_residual: float | None = vh_obs - vh_mamajek
    else:
        vh_obs = None
        vh_residual = None

    needs_fallback = (
        hmag_tic is None
        or vh_residual is None
        or abs(vh_residual) > VH_RESIDUAL_MAX_MAG
    )

    if not needs_fallback:
        assert hmag_tic is not None
        hmag = hmag_tic
        hmag_source = "TIC_2MASS"
    else:
        nea_hmag = _lookup_nea_hmag(star, nea_lookup)
        if (
            nea_hmag is not None
            and abs((vmag - nea_hmag) - vh_mamajek) <= VH_RESIDUAL_MAX_MAG
        ):
            hmag = nea_hmag
            hmag_source = "NEA"
        else:
            hmag = vmag - vh_mamajek
            hmag_source = "Mamajek_VH"

    return {
        "hmag": hmag,
        "hmag_source": hmag_source,
        "hmag_tic": hmag_tic,
        "e_hmag_tic": e_hmag_tic,
        "vh_obs": vh_obs,
        "vh_mamajek": vh_mamajek,
        "vh_mamajek_bv": vh_mamajek_bv,
        "vh_residual": vh_residual,
    }


def compute_derived_params(
    star: dict[str, Any],
    r_spec: float = R_SPEC,
) -> dict[str, Any]:
    """Compute H-band (D=6 m, 1.65 um, configurable R, eta=0.25) physical parameters."""
    _, phi_0 = compute_phi_0(r_spec)
    abs_beta = ecliptic_lat_abs_deg(star["ra"], star["dec"])
    mu_v_zodi, mu_h_zodi = zodi_surface_brightness_h(abs_beta)

    rho_p_ld = (star["st_eei_angsep"] * 1.0e-3) / LD_AS
    r_star_ld = (0.5 * star["st_diam"] * 1.0e-3) / LD_AS

    orb_sep_au = star["st_eei_orbsep"]
    c_planet = ALBEDO_H * (R_EARTH_KM / (orb_sep_au * AU_KM)) ** 2 / math.pi
    m_h_abs = star["hmag"] - 5.0 * math.log10(star["sy_dist"] / 10.0)

    f_star_eps = ETA_SYS * A_TEL_M2 * phi_0 * (10.0 ** (-0.4 * star["hmag"]))
    f_planet_eps = c_planet * f_star_eps

    i_zodi_ld2_eps = (
        ETA_SYS * A_TEL_M2 * phi_0 * OMEGA_LD_AS2 * (10.0 ** (-0.4 * mu_h_zodi))
    )
    i_ez3z_ld2_eps = (
        3.0
        * ETA_SYS
        * A_TEL_M2
        * phi_0
        * OMEGA_LD_AS2
        * (10.0 ** (-0.4 * MU_H_EZ1_SUN))
        * (10.0 ** (-0.4 * (m_h_abs - M_H_SUN)))
        / (orb_sep_au ** 2)
    )

    return {
        "abs_ecl_lat_deg": abs_beta,
        "mu_v_zodi": mu_v_zodi,
        "mu_h_zodi": mu_h_zodi,
        "rho_p_ld": rho_p_ld,
        "r_star_ld": r_star_ld,
        "c_planet": c_planet,
        "m_h_abs": m_h_abs,
        "f_star_eps": f_star_eps,
        "f_planet_eps": f_planet_eps,
        "i_zodi_ld2_eps": i_zodi_ld2_eps,
        "i_ez3z_ld2_eps": i_ez3z_ld2_eps,
    }


def build_constants_metadata(
    n_targets: int,
    tiers: Sequence[str] = ("A",),
    r_spec: float = R_SPEC,
    tier_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build constants and provenance metadata dictionary for JSON export."""
    norm_tiers = parse_tiers(tiers)
    dlam_um, phi_0 = compute_phi_0(r_spec)
    if len(norm_tiers) == 1:
        exep_filter = f"target_group='{norm_tiers[0]}'"
    else:
        groups_sql = ",".join(f"'{t}'" for t in norm_tiers)
        exep_filter = f"target_group IN ({groups_sql})"

    return {
        "d_tel_m": D_TEL_M,
        "lambda_um": LAMBDA_UM,
        "lambda_m": LAMBDA_M,
        "spectral_resolution_r": float(r_spec),
        "dlam_um": dlam_um,
        "eta_sys": ETA_SYS,
        "a_tel_m2": A_TEL_M2,
        "rad_to_arcsec": RAD_TO_ARCSEC,
        "ld_as": LD_AS,
        "ld_mas": LD_AS * 1.0e3,
        "omega_ld_as2": OMEGA_LD_AS2,
        "f_lambda_0_h_w_m2_um": F_LAMBDA_0_H,
        "phi_0_ph_s_m2": phi_0,
        "albedo_h": ALBEDO_H,
        "r_earth_km": R_EARTH_KM,
        "au_km": AU_KM,
        "zodi_h_red": ZODI_H_RED,
        "v_minus_h_sun": V_MINUS_H_SUN,
        "m_h_sun": M_H_SUN,
        "mu_v_ez1_sun": MU_V_EZ1_SUN,
        "mu_h_ez1_sun": MU_H_EZ1_SUN,
        "obliquity_j2000_deg": OBLIQUITY_DEG,
        "lrd80_b_grid_deg": LRD80_B_GRID_DEG.tolist(),
        "lrd80_mv_grid": LRD80_MV_GRID.tolist(),
        "vh_residual_threshold_mag": VH_RESIDUAL_MAX_MAG,
        "n_targets": n_targets,
        "tiers": list(norm_tiers),
        "n_targets_by_tier": tier_counts if tier_counts is not None else {},
        "sources": {
            "exep_table": f"NASA Exoplanet Archive di_stars_exep ({exep_filter})",
            "photometry_tic": "MAST TICv8 (Mast.Catalogs.Filtered.Tic)",
            "photometry_nea": "NASA Exoplanet Archive stellarhosts",
            "color_teff_relation": (
                "Pecaut & Mamajek (2013, ApJS 208, 9; Mamajek EEM 2022.04.16)"
            ),
            "zodi_curve": "Levasseur-Regourd & Dumont (1980)",
        },
    }


def validate_catalog(
    targets: list[dict[str, Any]],
    expected_tiers: Sequence[str] = ("A",),
) -> None:
    """Validate target counts, uniqueness, sort order, and zero-NaN invariants."""
    norm_tiers = parse_tiers(expected_tiers)
    tier_set = set(norm_tiers)
    if not targets:
        raise AssertionError("Catalog contains zero targets")

    actual_tiers = {t["target_group"] for t in targets}
    if not actual_tiers.issubset(tier_set):
        raise AssertionError(f"Unexpected target_group values: {actual_tiers - tier_set}")

    if tier_set.issubset(EXPECTED_TIER_COUNTS):
        expected_total = sum(EXPECTED_TIER_COUNTS[t] for t in tier_set)
        if len(targets) != expected_total:
            raise AssertionError(
                f"Expected {expected_total} targets for tiers {norm_tiers}, found {len(targets)}"
            )
        for tier in norm_tiers:
            count = sum(1 for t in targets if t["target_group"] == tier)
            if count != EXPECTED_TIER_COUNTS[tier]:
                raise AssertionError(
                    f"Expected {EXPECTED_TIER_COUNTS[tier]} Tier {tier} targets, found {count}"
                )

    tic_nums = [t["tic_id_num"] for t in targets]
    hd_names = [t["hd_name"] for t in targets]
    if len(set(tic_nums)) != len(targets):
        raise AssertionError("tic_id_num values are not unique")
    if len(set(hd_names)) != len(targets):
        raise AssertionError("hd_name values are not unique")

    angseps = [t["st_eei_angsep"] for t in targets]
    if angseps != sorted(angseps, reverse=True):
        raise AssertionError("Targets are not sorted by descending st_eei_angsep")

    optional_fields = {"hr_name", "hmag_tic", "e_hmag_tic", "vh_obs", "vh_residual"}
    for idx, row in enumerate(targets):
        for col in CSV_COLUMNS:
            val = row.get(col)
            if isinstance(val, float) and not math.isfinite(val):
                raise AssertionError(
                    f"Non-finite float in row {idx} ({row['hostname']}) col {col}: {val}"
                )
            if col not in optional_fields and (val is None or val == ""):
                raise AssertionError(
                    f"Missing required value in row {idx} ({row['hostname']}) col {col}"
                )


def write_outputs(
    targets: list[dict[str, Any]],
    constants: dict[str, Any],
    out_csv: Path = OUT_CSV,
    out_json: Path = OUT_JSON,
) -> None:
    """Write validated catalog to CSV and JSON files."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in targets:
            csv_row = {col: ("" if row[col] is None else row[col]) for col in CSV_COLUMNS}
            writer.writerow(csv_row)

    payload = {"constants": constants, "targets": targets}
    with out_json.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
        fp.write("\n")


def _print_metric_quantiles(title: str, targets: list[dict[str, Any]]) -> None:
    """Print min / q25 / median / q75 / max summary statistics for a target subset."""
    metrics = [
        ("sy_dist [pc]", "sy_dist"),
        ("sy_vmag [mag]", "sy_vmag"),
        ("hmag [mag]", "hmag"),
        ("st_teff [K]", "st_teff"),
        ("rho_p_ld [l/D]", "rho_p_ld"),
        ("r_star_ld [l/D]", "r_star_ld"),
        ("c_planet", "c_planet"),
        ("f_star_eps [e-/s]", "f_star_eps"),
        ("f_planet_eps [e-/s]", "f_planet_eps"),
        ("i_zodi_ld2_eps", "i_zodi_ld2_eps"),
        ("i_ez3z_ld2_eps", "i_ez3z_ld2_eps"),
    ]
    print(f"\n{title} (n={len(targets)}, min / q25 / median / q75 / max):")
    for label, key in metrics:
        arr = np.array([t[key] for t in targets], dtype=np.float64)
        fmt = ".3e" if np.max(np.abs(arr)) < 0.05 or np.max(np.abs(arr)) > 1e4 else ".4f"
        q0, q25, q50, q75, q100 = np.quantile(arr, [0.0, 0.25, 0.50, 0.75, 1.0])
        print(
            f"  {label:20s}: {q0:{fmt}} / {q25:{fmt}} / {q50:{fmt}} / "
            f"{q75:{fmt}} / {q100:{fmt}}"
        )


def print_summary(targets: list[dict[str, Any]], constants: dict[str, Any]) -> None:
    """Print catalog statistics, quantiles, fallback stars, and flagged Hmag entries."""
    sources: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    for t in targets:
        src = t["hmag_source"]
        sources[src] = sources.get(src, 0) + 1
        grp = t["target_group"]
        tier_counts[grp] = tier_counts.get(grp, 0) + 1

    tier_label = "+".join(sorted(tier_counts))
    r_val = constants["spectral_resolution_r"]
    print(f"HWO Tier {tier_label} Catalog (R={r_val:g}): {len(targets)} unique stars {tier_counts}")
    print(
        f"  LD_AS = {constants['ld_mas']:.5f} mas, "
        f"OMEGA_LD = {constants['omega_ld_as2']:.6e} as^2, "
        f"Phi_0 = {constants['phi_0_ph_s_m2']:.6e} ph/s/m^2"
    )
    print(f"  Hmag sources: {sources}")

    if len(tier_counts) > 1:
        for grp in sorted(tier_counts):
            subset = [t for t in targets if t["target_group"] == grp]
            _print_metric_quantiles(f"Tier {grp} quantiles", subset)
        _print_metric_quantiles(f"Combined {tier_label} quantiles", targets)
    else:
        _print_metric_quantiles(f"Tier {tier_label} quantiles", targets)

    fallbacks = [t for t in targets if t["hmag_source"] != "TIC_2MASS"]
    print(f"\nFallback Hmag stars (n={len(fallbacks)}):")
    for t in fallbacks:
        res = t["vh_residual"]
        res_s = "None" if res is None else f"{res:+.3f}"
        h_tic_s = "None" if t["hmag_tic"] is None else f"{t['hmag_tic']:.3f}"
        print(
            f"  [{t['target_group']}] {t['hostname']:18s} ({t['hd_name']:11s}): "
            f"hmag={t['hmag']:.3f} src={t['hmag_source']:10s} "
            f"vh_mam={t['vh_mamajek']:.3f} res={res_s:>6s} H_TIC={h_tic_s:>6s}"
        )

    print("\nFlagged / fallback / notable Hmag diagnostics:")
    for t in targets:
        res = t["vh_residual"]
        eh = t["e_hmag_tic"]
        is_fallback = t["hmag_source"] != "TIC_2MASS"
        high_err = eh is None or eh > 0.30
        large_res = res is not None and abs(res) > 0.25
        subgiant = "IV" in t["st_spectype"]
        if is_fallback or high_err or large_res or subgiant:
            h_tic_s = "None" if t["hmag_tic"] is None else f"{t['hmag_tic']:.3f}"
            eh_s = "None" if eh is None else f"{eh:.3f}"
            res_s = "None" if res is None else f"{res:+.3f}"
            print(
                f"  [{t['target_group']}] {t['hostname']:18s} ({t['hd_name']:11s}, "
                f"{t['st_spectype']:15s}): src={t['hmag_source']:10s} H={t['hmag']:.3f} "
                f"H_TIC={h_tic_s:>6s} e_H={eh_s:>5s} VH_mam={t['vh_mamajek']:.3f} "
                f"VH_bv={t['vh_mamajek_bv']:.3f} res={res_s:>6s}"
            )


def build_catalog(
    tiers: Sequence[str] = ("A",),
    r_spec: float = R_SPEC,
    out_csv: Path = OUT_CSV,
    out_json: Path = OUT_JSON,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full catalog build pipeline and write CSV/JSON outputs."""
    norm_tiers = parse_tiers(tiers)
    compute_phi_0(r_spec)

    targets = fetch_exep_targets(norm_tiers)
    tic_ids = [t["tic_id_num"] for t in targets]
    mast_by_id = fetch_mast_tic_batch(tic_ids)
    nea_lookup = fetch_nea_stellarhosts(targets)

    enriched: list[dict[str, Any]] = []
    for star in targets:
        mast_row = mast_by_id[star["tic_id_num"]]
        h_info = resolve_hmag(star, mast_row, nea_lookup)
        merged = {**star, **h_info}
        derived = compute_derived_params(merged, r_spec=r_spec)
        merged.update(derived)
        enriched.append(merged)

    validate_catalog(enriched, expected_tiers=norm_tiers)
    tier_counts = {
        tier: sum(1 for t in enriched if t["target_group"] == tier)
        for tier in norm_tiers
    }
    constants = build_constants_metadata(
        len(enriched),
        tiers=norm_tiers,
        r_spec=r_spec,
        tier_counts=tier_counts,
    )
    write_outputs(enriched, constants, out_csv=out_csv, out_json=out_json)
    return enriched, constants


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for HWO catalog generation."""
    parser = argparse.ArgumentParser(
        description="Build HWO target catalog from NASA ExEP, MAST TICv8, and NEA.",
    )
    parser.add_argument(
        "--tiers",
        type=str,
        default="A",
        help="Comma-separated ExEP target_group tiers to include (default: A).",
    )
    parser.add_argument(
        "--r-spec",
        type=float,
        default=R_SPEC,
        help="Spectral resolution R = lambda / dlam (default: 100.0).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=OUT_CSV,
        help=f"Output CSV path (default: {OUT_CSV}).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=OUT_JSON,
        help=f"Output JSON path (default: {OUT_JSON}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for CLI execution."""
    args = parse_args(argv)
    tiers = parse_tiers(args.tiers)
    targets, constants = build_catalog(
        tiers=tiers,
        r_spec=args.r_spec,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )
    print_summary(targets, constants)
    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
