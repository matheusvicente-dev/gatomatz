"""Unified anatomical Signed Distance Field (SDF) + narrow-band Surface Nets cat skin builder.

Iteration 2 upgrades:
- Continuous 3D ellipsoidal limb segment SDF (zero end-cap steps at joints)
- C1 Catmull-Rom upsampled cross-section lofts (zero vertical station creases)
- Smooth C1 Catmull-Rom tail spline
- Zero hard-mask seams around head/neck or ears
- Broad expressive feline / Maine Coon face (W > U, recessed expressive almond eyes,
  concave nasal stop, plump whisker pads, square chin, smooth cupped ears)
"""

from __future__ import annotations

import math
import time

import bpy
import bmesh
import numpy as np
from mathutils import Vector

import cat_anatomy as A


# ---------------------------------------------------------------------------
# Vectorized NumPy SDF Primitives (input pts: (N, 3))
# ---------------------------------------------------------------------------

def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 1e-7:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 1e-7:
        return np.maximum(a, b)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h + k * h * (1.0 - h)


def _ssub(base: np.ndarray, tool: np.ndarray, k: float) -> np.ndarray:
    return _smax(base, -tool, k)


def _sd_sphere(p: np.ndarray, c: tuple[float, float, float], r: float) -> np.ndarray:
    dx = p[:, 0] - c[0]
    dy = p[:, 1] - c[1]
    dz = p[:, 2] - c[2]
    return np.sqrt(dx * dx + dy * dy + dz * dz) - r


def _sd_ellipsoid(
    p: np.ndarray,
    c: tuple[float, float, float],
    r: tuple[float, float, float],
) -> np.ndarray:
    qx = (p[:, 0] - c[0]) / r[0]
    qy = (p[:, 1] - c[1]) / r[1]
    qz = (p[:, 2] - c[2]) / r[2]
    k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
    gx = qx / r[0]
    gy = qy / r[1]
    gz = qz / r[2]
    k1 = np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-8)
    inside_min = -min(r[0], r[1], r[2])
    return np.where(k0 > 1e-6, k0 * (k0 - 1.0) / k1, inside_min)


def _sd_round_box(
    p: np.ndarray,
    c: tuple[float, float, float],
    b: tuple[float, float, float],
    r: float,
) -> np.ndarray:
    """Exact SDF of an axis-aligned box centered at c with half-extents b and bevel radius r."""
    dx = np.abs(p[:, 0] - c[0]) - (b[0] - r)
    dy = np.abs(p[:, 1] - c[1]) - (b[1] - r)
    dz = np.abs(p[:, 2] - c[2]) - (b[2] - r)
    ox = np.maximum(dx, 0.0)
    oy = np.maximum(dy, 0.0)
    oz = np.maximum(dz, 0.0)
    return np.sqrt(ox * ox + oy * oy + oz * oz) + np.minimum(np.maximum(dx, np.maximum(dy, dz)), 0.0) - r


def _sd_capsule_tapered(
    p: np.ndarray,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    ra: float,
    rb: float,
) -> np.ndarray:
    ax, ay, az = a
    abx, aby, abz = b[0] - ax, b[1] - ay, b[2] - az
    len2 = abx * abx + aby * aby + abz * abz
    px, py, pz = p[:, 0] - ax, p[:, 1] - ay, p[:, 2] - az
    t = np.clip((px * abx + py * aby + pz * abz) / max(len2, 1e-10), 0.0, 1.0)
    dx = px - abx * t
    dy = py - aby * t
    dz = pz - abz * t
    return np.sqrt(dx * dx + dy * dy + dz * dz) - (ra + (rb - ra) * t)


def _sd_aniso_limb_seg(
    p: np.ndarray,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    rx_fn,
    ry_fn,
) -> np.ndarray:
    """Continuous 3D tapered elliptical capsule SDF with zero end-cap discontinuities."""
    ax, ay, az = a
    abx, aby, abz = b[0] - ax, b[1] - ay, b[2] - az
    len2 = abx * abx + aby * aby + abz * abz
    ab_len = math.sqrt(max(len2, 1e-10))
    ux, uy, uz = abx / ab_len, aby / ab_len, abz / ab_len

    # Sagittal normal perpendicular to bone axis in XZ plane
    sag_x, sag_z = -uz, ux
    sag_len = math.hypot(sag_x, sag_z)
    if sag_len > 1e-6:
        sag_x /= sag_len
        sag_z /= sag_len
    else:
        sag_x, sag_z = 1.0, 0.0

    # Lateral axis = u x sag
    lat_x = uy * sag_z
    lat_y = uz * sag_x - ux * sag_z
    lat_z = -uy * sag_x
    lat_len = math.sqrt(lat_x * lat_x + lat_y * lat_y + lat_z * lat_z) + 1e-8
    lat_x, lat_y, lat_z = lat_x / lat_len, lat_y / lat_len, lat_z / lat_len

    px, py, pz = p[:, 0] - ax, p[:, 1] - ay, p[:, 2] - az
    proj = px * ux + py * uy + pz * uz
    t = np.clip(proj / ab_len, 0.0, 1.0)

    # Vector from closest point on segment [a, b]
    vx = px - abx * t
    vy = py - aby * t
    vz = pz - abz * t

    c_ax = vx * ux + vy * uy + vz * uz
    c_sag = vx * sag_x + vz * sag_z
    c_lat = vx * lat_x + vy * lat_y + vz * lat_z

    rx = rx_fn(t)
    ry = ry_fn(t)
    r_ax = 0.5 * (rx + ry)

    nx = c_ax / r_ax
    ns = c_sag / rx
    nl = c_lat / ry
    k0 = np.sqrt(nx * nx + ns * ns + nl * nl)
    gx = nx / r_ax
    gs = ns / rx
    gl = nl / ry
    k1 = np.maximum(np.sqrt(gx * gx + gs * gs + gl * gl), 1e-8)
    return np.where(k0 > 1e-5, k0 * (k0 - 1.0) / k1, -np.minimum(rx, ry))


def _catmull_upsample_stations(stations: tuple[tuple[float, ...], ...], n_out: int = 128) -> np.ndarray:
    """Resample station table onto a fine C1 Catmull-Rom grid along column 0 (x)."""
    arr = np.asarray(stations, dtype=np.float64)
    n_s = len(arr)
    xs_in = arr[:, 0]
    xs_out = np.linspace(xs_in[0], xs_in[-1], n_out)
    out = np.empty((n_out, arr.shape[1]), dtype=np.float64)
    out[:, 0] = xs_out
    for col in range(1, arr.shape[1]):
        vals = arr[:, col]
        # Finite-difference Catmull-Rom tangents wrt nonuniform x
        tang = np.zeros(n_s, dtype=np.float64)
        tang[0] = (vals[1] - vals[0]) / max(xs_in[1] - xs_in[0], 1e-6)
        tang[-1] = (vals[-1] - vals[-2]) / max(xs_in[-1] - xs_in[-2], 1e-6)
        for i in range(1, n_s - 1):
            tang[i] = (vals[i + 1] - vals[i - 1]) / max(xs_in[i + 1] - xs_in[i - 1], 1e-6)
        idx = np.clip(np.searchsorted(xs_in, xs_out, side="right") - 1, 0, n_s - 2)
        h = np.maximum(xs_in[idx + 1] - xs_in[idx], 1e-6)
        u = np.clip((xs_out - xs_in[idx]) / h, 0.0, 1.0)
        u2, u3 = u * u, u * u * u
        h00 = 2 * u3 - 3 * u2 + 1
        h10 = u3 - 2 * u2 + u
        h01 = -2 * u3 + 3 * u2
        h11 = u3 - u2
        out[:, col] = h00 * vals[idx] + h10 * h * tang[idx] + h01 * vals[idx + 1] + h11 * h * tang[idx + 1]
    return out


def _catmull_upsample_points(pts: tuple[tuple[float, float, float, float], ...], n_out: int = 18):
    """Upsample 4D spline (x, y, z, radius) via smooth Catmull-Rom parameterization."""
    arr = np.asarray(pts, dtype=np.float64)
    n_s = len(arr)
    t_in = np.linspace(0.0, 1.0, n_s)
    t_out = np.linspace(0.0, 1.0, n_out)
    out = np.empty((n_out, 4), dtype=np.float64)
    for col in range(4):
        vals = arr[:, col]
        tang = np.zeros(n_s, dtype=np.float64)
        tang[0] = (vals[1] - vals[0]) * (n_s - 1)
        tang[-1] = (vals[-1] - vals[-2]) * (n_s - 1)
        for i in range(1, n_s - 1):
            tang[i] = 0.5 * (vals[i + 1] - vals[i - 1]) * (n_s - 1)
        idx = np.clip(np.searchsorted(t_in, t_out, side="right") - 1, 0, n_s - 2)
        h = 1.0 / (n_s - 1)
        u = np.clip((t_out - t_in[idx]) / h, 0.0, 1.0)
        u2, u3 = u * u, u * u * u
        out[:, col] = (
            (2 * u3 - 3 * u2 + 1) * vals[idx]
            + (u3 - 2 * u2 + u) * h * tang[idx]
            + (-2 * u3 + 3 * u2) * vals[idx + 1]
            + (u3 - u2) * h * tang[idx + 1]
        )
    return [(float(r[0]), float(r[1]), float(r[2])) for r in out], [float(r[3]) for r in out]


_TORSO_C1 = _catmull_upsample_stations(A.TORSO_STATIONS, 128)
_HEAD_C1 = _catmull_upsample_stations(A.HEAD_STATIONS, 128)
_TAIL_PTS_C1, _TAIL_RAD_C1 = _catmull_upsample_points(A.TAIL_PTS, 18)


def _sd_loft_stations(
    x: np.ndarray,
    y_abs: np.ndarray,
    z: np.ndarray,
    arr: np.ndarray,
    x_pad_cap: float = 0.012,
) -> np.ndarray:
    """Distance to an X-extruded superellipse loft with smooth C1 station table."""
    xs = arr[:, 0]
    xq = np.clip(x, xs[0], xs[-1])

    zt = np.interp(xq, xs, arr[:, 1])
    zb = np.interp(xq, xs, arr[:, 2])
    hw = np.maximum(np.interp(xq, xs, arr[:, 3]), 0.002)
    zw = np.interp(xq, xs, arr[:, 4])
    pn = np.interp(xq, xs, arr[:, 5])

    dz = z - zw
    rz = np.maximum(np.where(dz >= 0.0, zt - zw, zw - zb), 0.002)

    uy = np.maximum(y_abs, 1e-7) / hw
    uz = np.maximum(np.abs(dz), 1e-7) / rz

    r_p = np.power(uy, pn) + np.power(uz, pn)
    r_norm = np.power(np.maximum(r_p, 1e-14), 1.0 / pn)

    inv_r = np.power(np.maximum(r_p, 1e-14), (1.0 / pn) - 1.0)
    gy = inv_r * np.power(uy, pn - 1.0) / hw
    gz = inv_r * np.power(uz, pn - 1.0) / rz
    gnorm = np.maximum(np.sqrt(gy * gy + gz * gz), 1.0 / np.maximum(hw, rz))
    d_yz = (r_norm - 1.0) / gnorm

    dx = np.where(x < xs[0], xs[0] - x, np.where(x > xs[-1], x - xs[-1], 0.0))
    d = np.where(
        dx > 0.0,
        np.sqrt(np.maximum(d_yz, 0.0) ** 2 + dx * dx) - 0.002 * np.exp(-dx / x_pad_cap),
        d_yz,
    )
    d_end = np.minimum(x - xs[0], xs[-1] - x)
    d = np.where((dx <= 0.0) & (d_yz < 0.0), np.maximum(d_yz, -np.maximum(d_end, 0.0) - 0.003), d)
    return d


def _sd_spline_capsules(
    p: np.ndarray,
    pts: list[tuple[float, float, float]],
    radii: list[float],
    k_join: float = 0.005,
) -> np.ndarray:
    d = _sd_capsule_tapered(p, pts[0], pts[1], radii[0], radii[1])
    for i in range(1, len(pts) - 1):
        d = _smin(d, _sd_capsule_tapered(p, pts[i], pts[i + 1], radii[i], radii[i + 1]), k_join)
    return d


# ---------------------------------------------------------------------------
# Precomputed Head / Eye / Ear Geometry Constants
# ---------------------------------------------------------------------------

def _eye_basis_left():
    g = A.eye_gaze(1)
    h0 = Vector((0.0, 0.0, 1.0)).cross(g).normalized()
    up = g.cross(h0).normalized()
    ang = math.radians(A.EYE_SLANT_DEG)
    ax = (h0 * math.cos(ang) + up * math.sin(ang)).normalized()
    ay = (up * math.cos(ang) - h0 * math.sin(ang)).normalized()
    return (
        np.array([A.EYE_L.x, A.EYE_L.y, A.EYE_L.z], dtype=np.float64),
        np.array([g.x, g.y, g.z], dtype=np.float64),
        np.array([ax.x, ax.y, ax.z], dtype=np.float64),
        np.array([ay.x, ay.y, ay.z], dtype=np.float64),
    )


def _ear_basis_left():
    b_in = A.EAR_BASE_INNER_L
    b_out = A.EAR_BASE_OUTER_L
    tip = A.EAR_TIP_L
    b_mid = (b_in + b_out) * 0.5
    u_dir = b_out - b_in
    width = u_dir.length
    u_ax = u_dir.normalized()
    h_vec = tip - b_mid
    h_ax = h_vec.normalized()
    n_fwd = u_ax.cross(h_ax).normalized()
    if n_fwd.x < 0.0:
        n_fwd = -n_fwd
    v_ax = n_fwd.cross(u_ax).normalized()
    if v_ax.dot(h_ax) < 0.0:
        v_ax = -v_ax
    tip_u = (tip - b_mid).dot(u_ax)
    tip_v = (tip - b_mid).dot(v_ax)
    return (
        np.array([b_mid.x, b_mid.y, b_mid.z], dtype=np.float64),
        np.array([u_ax.x, u_ax.y, u_ax.z], dtype=np.float64),
        np.array([v_ax.x, v_ax.y, v_ax.z], dtype=np.float64),
        np.array([n_fwd.x, n_fwd.y, n_fwd.z], dtype=np.float64),
        width * 0.5,
        tip_u,
        tip_v,
    )


_EYE_C, _EYE_G, _EYE_AX, _EYE_AY = _eye_basis_left()
_EAR_O, _EAR_U, _EAR_V, _EAR_N, _EAR_HW, _EAR_TIP_U, _EAR_TIP_V = _ear_basis_left()

def eval_eye_aperture_norm(p_sym: np.ndarray):
    """Asymmetric Maine Coon almond (+e_u=lateral/up, -e_u=medial/down tear duct, +e_v=hooded upper lid)."""
    s = A.HEAD_UNIT_SCALE
    e_off = p_sym - _EYE_C[None, :]
    e_fwd = e_off @ _EYE_G
    e_u = e_off @ _EYE_AX
    e_v = e_off @ _EYE_AY
    r_eye = np.sqrt(e_fwd * e_fwd + e_u * e_u + e_v * e_v)

    t_pos = np.maximum(e_fwd, 0.0)
    flare = 1.0 + 0.22 * np.clip((t_pos - A.EYE_R * 0.72) / (0.009 * s), 0.0, 1.0)
    hw_eye = np.minimum(np.maximum(t_pos, 0.003) * math.tan(A.EYE_OPEN[0]), A.EYE_R * math.sin(A.EYE_OPEN[0])) * flare
    hh_eye = np.minimum(np.maximum(t_pos, 0.003) * math.tan(A.EYE_OPEN[1]), A.EYE_R * math.sin(A.EYE_OPEN[1])) * flare

    u_s = np.clip(e_u / np.maximum(hw_eye, 1e-5), -1.0, 1.0)
    u_med = np.maximum(-u_s, 0.0)
    u_lat = np.maximum(u_s, 0.0)
    # Crisp downward-dipping medial canthus tear duct (-0.25*hh) + slight lateral lift (+0.06*hh)
    v_mid = hh_eye * (-0.25 * (u_med ** 2.2) + 0.06 * (u_lat ** 2.0))
    e_v_c = e_v - v_mid

    # Smooth C-inf upper/lower asymmetry: hooded calm upper lid (0.70->0.64 lat), full rounded lower bowl (1.06)
    w_up = 0.5 + 0.5 * np.tanh(e_v_c / np.maximum(0.24 * hh_eye, 1e-4))
    hh_up = hh_eye * (0.70 - 0.06 * np.clip(u_s, -0.3, 1.0))
    hh_lo = hh_eye * (1.06 + 0.04 * np.clip(u_s, -0.5, 0.5))
    hh_side = hh_lo * (1.0 - w_up) + hh_up * w_up

    hh_almond = hh_side * np.maximum(1.0 - 0.22 * (np.abs(u_s) ** 1.75), 0.24)
    e_norm = np.sqrt((e_u / np.maximum(hw_eye, 1e-5)) ** 2 + (e_v_c / np.maximum(hh_almond, 1e-5)) ** 2)
    return e_fwd, e_u, e_v, r_eye, u_s, e_norm, hw_eye, hh_almond


def ear_local_coords(p_sym: np.ndarray):
    """Exact cupped Maine Coon pinna coordinates on symmetrized points (y >= 0).
    Returns (eu, ev, ew, vt, u_ctr, half_w_in, half_w_out, u_rel, cup_w, ew_rel).
    ew_rel > 0 is the inner/front concha face; ew_rel < 0 is the outer/dorsal ear back.
    """
    ear_off = p_sym - _EAR_O[None, :]
    eu = ear_off @ _EAR_U
    ev = ear_off @ _EAR_V
    ew = ear_off @ _EAR_N
    vt = np.clip(ev / _EAR_TIP_V, 0.0, 1.0)

    # Gentle convex lateral/posterior sweep of pinna midline peaking at lower-mid ear
    u_ctr = _EAR_TIP_U * vt + 0.0038 * np.sin(math.pi * np.power(vt, 0.85))

    # Wide Maine Coon base tapering gracefully to a round apex
    taper = np.sqrt(np.maximum(1.0 - np.power(vt, 1.6), 0.004))
    half_w_in = _EAR_HW * taper * (1.0 - 0.04 * np.sin(math.pi * vt))
    half_w_out = _EAR_HW * taper * (1.0 + 0.11 * np.sin(math.pi * np.power(vt, 0.82)))
    # Subtle anatomical Henry's pocket recess on lower outer margin (vt ~ 0.13)
    henry_notch = 0.0022 * np.exp(-(((vt - 0.13) / 0.065) ** 2))
    half_w_out = np.maximum(half_w_out - henry_notch, 0.0010)

    du = eu - u_ctr
    half_w_side = np.where(du >= 0.0, half_w_out, half_w_in)
    u_rel = np.clip(du / np.maximum(half_w_side, 1e-4), -1.0, 1.0)

    # Deep lower-mid auricular funnel cup (~12.5-13.5 mm at vt=0.35), flattening smoothly to the tip
    v_cup = np.sin(math.pi * np.power(np.minimum(vt, 0.99), 0.70))
    cup_w = -0.0135 * (1.0 - u_rel * u_rel) * (0.22 * (1.0 - vt) + 0.78 * v_cup)
    ew_rel = ew - cup_w
    return eu, ev, ew, vt, u_ctr, half_w_in, half_w_out, u_rel, cup_w, ew_rel


def on_ear_mask(p_sym: np.ndarray, pad: float = 0.007) -> np.ndarray:
    """True on the pinna itself (front, rim and back), `pad` metres of slack around its outline."""
    eu, ev, _ew, _vt, u_ctr, hw_in, hw_out, _ur, _cup, ew_rel = ear_local_coords(p_sym)
    v, du = ev / _EAR_TIP_V, eu - u_ctr
    return (v > 0.02) & (v < 1.14) & (du >= -(hw_in + pad)) & (du <= hw_out + pad) & (np.abs(ew_rel) < 0.013)


_FL = A.front_leg(1)
_HL = A.hind_leg(1)

_SHD = (_FL[0].x, _FL[0].y, _FL[0].z)
_ELB = (_FL[1].x, _FL[1].y, _FL[1].z)
_WRS = (_FL[2].x, _FL[2].y, _FL[2].z)
_MCP = (_FL[3].x, _FL[3].y, _FL[3].z)
_OLE = (_FL[1].x + A.FRONT_OLECRANON_REL_ELBOW.x, _FL[1].y, _FL[1].z + A.FRONT_OLECRANON_REL_ELBOW.z)
_PIS = (_FL[2].x + A.FRONT_PISIFORM_REL_WRIST.x, _FL[2].y, _FL[2].z + A.FRONT_PISIFORM_REL_WRIST.z)
_FPAW = (_MCP[0] + A.FRONT_PAW_CENTER_OFFSET.x, _MCP[1], _MCP[2] + A.FRONT_PAW_CENTER_OFFSET.z)

_HIP = (_HL[0].x, _HL[0].y, _HL[0].z)
_KNE = (_HL[1].x, _HL[1].y, _HL[1].z)
_HCK = (_HL[2].x, _HL[2].y, _HL[2].z)
_MTP = (_HL[3].x, _HL[3].y, _HL[3].z)
_PAT = (_HL[1].x + A.HIND_PATELLA_REL_KNEE.x, _HL[1].y, _HL[1].z + A.HIND_PATELLA_REL_KNEE.z)
_CAL = (_HL[2].x + A.HIND_CALCANEUS_REL_HOCK.x, _HL[2].y, _HL[2].z + A.HIND_CALCANEUS_REL_HOCK.z)
_HPAW = (_MTP[0] + A.HIND_PAW_CENTER_OFFSET.x, _MTP[1], _MTP[2] + A.HIND_PAW_CENTER_OFFSET.z)


# ---------------------------------------------------------------------------
# Head, Face, Eyes, Muzzle & Cupped Ear SDF
# ---------------------------------------------------------------------------

def _eval_head_ears_sdf(p_sym: np.ndarray) -> np.ndarray:
    """Evaluate seamless head + facial anatomy + cupped ears SDF (on y_abs >= 0)."""
    qx = p_sym[:, 0] - A.E0.x
    qy = p_sym[:, 1]
    qz = p_sym[:, 2] - A.E0.z
    q = np.column_stack((qx, qy, qz))
    s = A.HEAD_UNIT_SCALE

    # 1. Cranium + smooth sloped forehead stop + broad square muzzle loft
    d = _sd_loft_stations(qx, qy, qz, _HEAD_C1, x_pad_cap=0.008 * s)

    def u(x, y, z):
        return (x * s, y * s, z * s)

    # 2. High cheekbones beside the eyes + conchal root that seats the ear on the temple
    d = _smin(d, _sd_ellipsoid(q, u(-0.006, 0.0300, -0.0070), u(0.019, 0.0110, 0.0120)), 0.0100 * s)
    d = _smin(d, _sd_ellipsoid(q, u(-0.0290, 0.0310, 0.0090), u(0.0130, 0.0100, 0.0170)), 0.0100 * s)
    # Nuchal slope: the back of the ear runs down into the nape instead of standing on the skull
    d = _smin(d, _sd_capsule_tapered(q, u(-0.0400, 0.0310, 0.0260), u(-0.0600, 0.0170, 0.0020), 0.0070 * s, 0.0150 * s), 0.0150 * s)

    # 2b. Gentle brow: gives the upper lid its thickness
    d = _smin(d, _sd_ellipsoid(q, u(0.0105, 0.0200, 0.0075), u(0.0095, 0.0115, 0.0070)), 0.0060 * s)

    # 3. Broad straight nasal bridge + shallow groove from the inner eye corner down its side
    d = _ssub(d, _sd_capsule_tapered(q, u(0.0222, 0.0120, -0.0010), u(0.0285, 0.0138, -0.0165), 0.0036 * s, 0.0022 * s), 0.0060 * s)
    d = _smin(d, _sd_capsule_tapered(q, u(0.0176, 0.0, -0.0080), u(0.0298, 0.0, -0.0243), 0.0082 * s, 0.0074 * s), 0.0050 * s)

    # 4. Plump, slightly squared whisker pads (the Maine Coon muzzle box)
    d = _smin(d, _sd_round_box(q, tuple(A.WHISKER_PAD_CENTER_L), tuple(A.WHISKER_PAD_RADII), 0.0076 * s), 0.0050 * s)

    # 5. Mandible + firm square chin, just behind the lip
    d = _smin(d, _sd_capsule_tapered(q, u(0.0190, 0.0085, -0.0400), u(-0.0080, 0.0250, -0.0330), 0.0074 * s, 0.0120 * s), 0.0060 * s)
    d = _smin(d, _sd_round_box(q, u(0.0225, 0.0, -0.0420), u(0.0104, 0.0122, 0.0076), 0.0074 * s), 0.0045 * s)

    # 6. Nose leather with comma nostrils, philtrum and inverted-Y mouth seam
    d = _smin(d, _sd_ellipsoid(q, u(0.0334, 0.0, -0.0252), u(0.0052, 0.0076, 0.0050)), 0.0030 * s)
    d = _ssub(d, _sd_capsule_tapered(q, u(0.0388, 0.0034, -0.0258), u(0.0358, 0.0070, -0.0264), 0.0006 * s, 0.0009 * s), 0.0008 * s)
    d = _ssub(d, _sd_capsule_tapered(q, u(0.0385, 0.0, -0.0295), u(0.0372, 0.0, -0.0378), 0.0008 * s, 0.0010 * s), 0.0016 * s)
    seam = np.minimum(
        _sd_capsule_tapered(q, u(0.0368, 0.0, -0.0382), u(0.0340, 0.0105, -0.0402), 0.0006 * s, 0.0006 * s),
        _sd_capsule_tapered(q, u(0.0340, 0.0105, -0.0402), u(0.0200, 0.0245, -0.0392), 0.0006 * s, 0.0005 * s),
    )
    d = _ssub(d, seam, 0.0016 * s)

    # 7. Orbital socket + smooth integral eyelids carved into solid skin (zero floating rim)
    e_fwd, _eu, _ev, r_eye, _us, e_norm, hw_eye, hh_almond = eval_eye_aperture_norm(p_sym)
    near_eye = r_eye < 0.050 * s
    if np.any(near_eye):
        socket = r_eye - (A.EYE_R - 0.0001)
        tube_r = (e_norm - 1.0) * np.minimum(hw_eye, hh_almond)
        tube = np.maximum(tube_r, np.maximum(-e_fwd + 0.001, e_fwd - (A.EYE_R + 0.020 * s)))
        d_cut = _ssub(d, np.minimum(socket, tube), 0.0020)
        d = np.where(near_eye, d_cut, d)

    # 8. Broad gently-convex Cupped Maine Coon Ears (seamless temporal root, raised helix rim, round apex)
    eu, ev, ew, vt, u_ctr, half_w_in, half_w_out, u_rel, cup_w, _ew_rel = ear_local_coords(p_sym)
    near_ear = (ev > -0.035) & (ev < _EAR_TIP_V + 0.035) & (np.abs(eu) < _EAR_HW + 0.038) & (np.abs(ew) < 0.042)
    if np.any(near_ear):
        ev_cl = np.clip(ev, -0.007, _EAR_TIP_V)
        du_cl = np.clip(eu - u_ctr, -half_w_in, half_w_out)

        dist_sheet = np.sqrt((eu - (u_ctr + du_cl)) ** 2 + (ev - ev_cl) ** 2 + (ew - cup_w) ** 2)
        # Raised helix rim (+0.45 mm) along edges, tapering to 1.95 mm half-thickness at apex (>= 2.5 voxels)
        rim_bump = 0.00045 * (u_rel ** 4) * (1.0 - 0.55 * vt)
        wall_r = (0.00255 - 0.00060 * vt) + rim_bump
        d_ear = dist_sheet - wall_r

        # Smooth ovoid forward-facing concha hollow framed inside raised helix rim (min wall ~3.16 mm = 2.04 voxels)
        half_w_avg = 0.5 * (half_w_in + half_w_out)
        u_h = (eu - u_ctr) / np.maximum(half_w_avg * 0.68, 1e-4)
        v_h = (ev - 0.30 * _EAR_TIP_V) / (0.42 * _EAR_TIP_V)
        w_h = (ew - (cup_w + 0.0044)) / 0.0036
        k0_h = np.sqrt(u_h * u_h + v_h * v_h + w_h * w_h)
        d_concha = (k0_h - 1.0) * 0.0038
        d_ear = _ssub(d_ear, d_concha, 0.0024)

        d_merged = _smin(d, d_ear, 0.0110)
        d = np.where(near_ear, d_merged, d)

    return d


# ---------------------------------------------------------------------------
# Full Unified Cat SDF
# ---------------------------------------------------------------------------

def eval_cat_sdf(pts: np.ndarray) -> np.ndarray:
    """Evaluate exact analytical SDF for the bare-skin Maine Coon cat at points (N, 3)."""
    p = np.asarray(pts, dtype=np.float64)
    p_sym = np.column_stack((p[:, 0], np.abs(p[:, 1]), p[:, 2]))
    x, y_abs, z = p_sym[:, 0], p_sym[:, 1], p_sym[:, 2]

    # 1. Smooth C1 Torso loft
    d = _sd_loft_stations(x, y_abs, z, _TORSO_C1, x_pad_cap=0.015)

    # 2. Paired dorsal scapular blades flanking T1-T5 withers (sleek athletic slope)
    scap = _sd_aniso_limb_seg(
        p_sym,
        (A.SCAPULA_SHOULDER_XZ[0], A.SCAPULA_Y_SHOULDER, A.SCAPULA_SHOULDER_XZ[1]),
        (A.SCAPULA_TOP_XZ[0], A.SCAPULA_Y_DORSAL, A.SCAPULA_TOP_XZ[1]),
        lambda t: 0.026 - 0.008 * t,
        lambda t: 0.014 - 0.004 * t,
    )
    d = _smin(d, scap, 0.018)

    # 3. Tapered elliptical neck rising smoothly from chest/withers into skull base C1
    neck_pts = [(s[0], 0.0, s[1]) for s in A.NECK_STATIONS]
    neck_d = _sd_aniso_limb_seg(
        p_sym,
        neck_pts[0],
        neck_pts[-1],
        lambda t: 0.056 - 0.017 * t,
        lambda t: 0.046 - 0.010 * t,
    )
    d = _smin(d, neck_d, 0.018)

    # 4. Smooth C1 Catmull-Rom Tail Core (no protruding inguinal web tube)
    d = _smin(d, _sd_spline_capsules(p_sym, _TAIL_PTS_C1, _TAIL_RAD_C1, k_join=0.005), 0.012)

    # 6. Forelimb
    d_humerus = _sd_aniso_limb_seg(
        p_sym, _SHD, _ELB,
        lambda t: 0.032 - 0.0125 * t,
        lambda t: 0.022 - 0.0080 * t,
    )
    d_ole = _sd_sphere(p_sym, _OLE, 0.0090)
    d_humerus = _smin(d_humerus, d_ole, 0.009)

    d_forearm = _sd_aniso_limb_seg(
        p_sym, _ELB, _WRS,
        lambda t: 0.0185 + 0.0025 * np.sin(math.pi * np.clip(t * 2.2, 0.0, 1.0)) * (1.0 - t) - 0.0075 * t,
        lambda t: 0.0160 - 0.0032 * t,
    )
    d_pis = _sd_sphere(p_sym, _PIS, 0.0062)
    d_forearm = _smin(d_forearm, d_pis, 0.007)

    d_pastern = _sd_aniso_limb_seg(
        p_sym, _WRS, _MCP,
        lambda t: 0.0110 - 0.0008 * t,
        lambda t: 0.0128 + 0.0008 * t,
    )
    d_fl = _smin(d_humerus, d_forearm, 0.009)
    d_fl = _smin(d_fl, d_pastern, 0.007)

    d_fpaw = _sd_ellipsoid(p_sym, (_FPAW[0] - 0.004, _FPAW[1], 0.0085), (0.0175, 0.0182, 0.0102))
    for dx, dy, dz, tr in A.FRONT_TOES_REL_PAW:
        tc = (_FPAW[0] + dx, _FPAW[1] + dy, dz + 0.001)
        d_fpaw = _smin(d_fpaw, _sd_ellipsoid(p_sym, tc, (tr * 1.45, tr * 0.95, tr)), 0.0032)
    d_fpaw = _smax(d_fpaw, -z, 0.0015)
    d_fl = _smin(d_fl, d_fpaw, 0.005)
    d = _smin(d, d_fl, 0.016)

    # 7. Hindlimb (trimmed stifle taper + fuller lower paw)
    d_thigh = _sd_aniso_limb_seg(
        p_sym, _HIP, _KNE,
        lambda t: 0.046 - 0.023 * t,
        lambda t: 0.036 - 0.016 * t,
    )
    d_ham = _sd_ellipsoid(p_sym, (-0.184, 0.035, 0.182), (0.040, 0.025, 0.060))
    d_pat = _sd_sphere(p_sym, _PAT, 0.0075)
    d_thigh = _smin(d_thigh, d_ham, 0.015)
    d_thigh = _smin(d_thigh, d_pat, 0.009)

    d_tibia = _sd_aniso_limb_seg(
        p_sym, _KNE, _HCK,
        lambda t: 0.025 + 0.005 * np.exp(-((t - 0.18) / 0.16) ** 2) - 0.014 * t,
        lambda t: 0.022 - 0.012 * t,
    )
    # Achilles tendon rooted cleanly inside upper calf muscle belly tapering to calcaneus
    ach_top = (
        _KNE[0] * 0.65 + _HCK[0] * 0.35 - 0.018,
        _KNE[1] * 0.65 + _HCK[1] * 0.35,
        _KNE[2] * 0.65 + _HCK[2] * 0.35,
    )
    d_ach = _sd_capsule_tapered(p_sym, ach_top, _CAL, 0.0190, 0.0075)
    d_cal = _sd_sphere(p_sym, _CAL, 0.0085)
    d_ach = _smin(d_ach, d_cal, 0.008)
    d_calf = _smin(d_tibia, d_ach, 0.012)

    d_meta = _sd_aniso_limb_seg(
        p_sym, _HCK, _MTP,
        lambda t: 0.0118 - 0.0018 * t,
        lambda t: 0.0110 - 0.0012 * t,
    )
    d_hl = _smin(d_thigh, d_calf, 0.011)
    d_hl = _smin(d_hl, d_meta, 0.0065)

    d_hpaw = _sd_ellipsoid(p_sym, (_HPAW[0] - 0.003, _HPAW[1], 0.0080), (0.0162, 0.0150, 0.0096))
    for dx, dy, dz, tr in A.HIND_TOES_REL_PAW:
        tc = (_HPAW[0] + dx, _HPAW[1] + dy, dz + 0.001)
        d_hpaw = _smin(d_hpaw, _sd_ellipsoid(p_sym, tc, (tr * 1.45, tr * 0.95, tr)), 0.0030)
    d_hpaw = _smax(d_hpaw, -z, 0.0015)
    d_hl = _smin(d_hl, d_hpaw, 0.005)
    d = _smin(d, d_hl, 0.022)

    # 8. Head, Face & Ears with generous margin (zero mask boundary notch!)
    near_head = (x > 0.11) & (z > 0.19)
    if np.any(near_head):
        d_head = _eval_head_ears_sdf(p_sym[near_head])
        d[near_head] = _smin(d[near_head], d_head, 0.016)

    return d


# ---------------------------------------------------------------------------
# Narrow-Band Surface Nets + Newton Isosurface Projection
# ---------------------------------------------------------------------------

def _eval_sdf_chunked(pts: np.ndarray, chunk_size: int = 120_000) -> np.ndarray:
    n = len(pts)
    out = np.empty(n, dtype=np.float64)
    for i in range(0, n, chunk_size):
        out[i:i + chunk_size] = eval_cat_sdf(pts[i:i + chunk_size])
    return out


def _eval_grad(pts: np.ndarray, eps: float = 0.0004) -> np.ndarray:
    n = len(pts)
    grad = np.empty((n, 3), dtype=np.float64)
    for ax in range(3):
        off = np.zeros(3, dtype=np.float64)
        off[ax] = eps
        fp = _eval_sdf_chunked(pts + off)
        fm = _eval_sdf_chunked(pts - off)
        grad[:, ax] = (fp - fm) / (2.0 * eps)
    return grad


def extract_surface_nets(voxel_size: float = 0.00155) -> tuple[np.ndarray, np.ndarray]:
    """2-level narrow-band Surface Nets returning (verts (V,3), quads (Q,4))."""
    bmin = np.array([-0.55, -0.095, -0.015], dtype=np.float64)
    bmax = np.array([0.33, 0.095, 0.455], dtype=np.float64)

    block = 8
    step_coarse = voxel_size * block
    nc = np.ceil((bmax - bmin) / step_coarse).astype(int) + 1
    gx = bmin[0] + np.arange(nc[0]) * step_coarse
    gy = bmin[1] + np.arange(nc[1]) * step_coarse
    gz = bmin[2] + np.arange(nc[2]) * step_coarse
    cx, cy, cz = np.meshgrid(gx, gy, gz, indexing="ij")
    c_pts = np.column_stack((cx.ravel(), cy.ravel(), cz.ravel()))
    c_val = _eval_sdf_chunked(c_pts).reshape(nc)

    c_min = np.minimum.reduce([
        c_val[:-1, :-1, :-1], c_val[1:, :-1, :-1], c_val[:-1, 1:, :-1], c_val[1:, 1:, :-1],
        c_val[:-1, :-1, 1:], c_val[1:, :-1, 1:], c_val[:-1, 1:, 1:], c_val[1:, 1:, 1:],
    ])
    c_max = np.maximum.reduce([
        c_val[:-1, :-1, :-1], c_val[1:, :-1, :-1], c_val[:-1, 1:, :-1], c_val[1:, 1:, :-1],
        c_val[:-1, :-1, 1:], c_val[1:, :-1, 1:], c_val[:-1, 1:, 1:], c_val[1:, 1:, 1:],
    ])
    active_blocks = (c_min <= step_coarse * 1.35) & (c_max >= -step_coarse * 1.35)
    pad = np.zeros_like(active_blocks)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                sx = slice(max(0, dx), active_blocks.shape[0] + min(0, dx))
                sy = slice(max(0, dy), active_blocks.shape[1] + min(0, dy))
                sz = slice(max(0, dz), active_blocks.shape[2] + min(0, dz))
                tx = slice(max(0, -dx), active_blocks.shape[0] + min(0, -dx))
                ty = slice(max(0, -dy), active_blocks.shape[1] + min(0, -dy))
                tz = slice(max(0, -dz), active_blocks.shape[2] + min(0, -dz))
                pad[tx, ty, tz] |= active_blocks[sx, sy, sz]
    active_blocks = pad

    bx, by, bz = np.nonzero(active_blocks)
    ny_f, nz_f = (nc[1] - 1) * block + 1, (nc[2] - 1) * block + 1

    loc = np.arange(block + 1)
    lx, ly, lz = np.meshgrid(loc, loc, loc, indexing="ij")
    lx, ly, lz = lx.ravel(), ly.ravel(), lz.ravel()
    fi = (bx[:, None] * block + lx[None, :]).ravel()
    fj = (by[:, None] * block + ly[None, :]).ravel()
    fk = (bz[:, None] * block + lz[None, :]).ravel()
    stride_j = nz_f
    stride_i = ny_f * nz_f
    flat_corners = fi * stride_i + fj * stride_j + fk
    uniq_corners = np.unique(flat_corners)

    ui = uniq_corners // stride_i
    rem = uniq_corners % stride_i
    uj = rem // stride_j
    uk = rem % stride_j
    fine_pts = np.column_stack((
        bmin[0] + ui * voxel_size,
        bmin[1] + uj * voxel_size,
        bmin[2] + uk * voxel_size,
    ))
    fine_vals = _eval_sdf_chunked(fine_pts)

    cloc = np.arange(block)
    clx, cly, clz = np.meshgrid(cloc, cloc, cloc, indexing="ij")
    clx, cly, clz = clx.ravel(), cly.ravel(), clz.ravel()
    ci = (bx[:, None] * block + clx[None, :]).ravel()
    cj = (by[:, None] * block + cly[None, :]).ravel()
    ck = (bz[:, None] * block + clz[None, :]).ravel()
    cell_flat = ci * stride_i + cj * stride_j + ck

    offsets = np.array([
        0,
        stride_i,
        stride_j,
        stride_i + stride_j,
        1,
        stride_i + 1,
        stride_j + 1,
        stride_i + stride_j + 1,
    ], dtype=np.int64)
    c8_flat = cell_flat[:, None] + offsets[None, :]
    c8_idx = np.searchsorted(uniq_corners, c8_flat)
    v8 = fine_vals[c8_idx]

    inside = v8 < 0.0
    n_in = inside.sum(axis=1)
    surf_mask = (n_in > 0) & (n_in < 8)
    s_cell_flat = cell_flat[surf_mask]
    s_v8 = v8[surf_mask]
    s_ci, s_cj, s_ck = ci[surf_mask], cj[surf_mask], ck[surf_mask]

    corner_coords = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float64)
    edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    sum_pos = np.zeros((len(s_cell_flat), 3), dtype=np.float64)
    cnt = np.zeros(len(s_cell_flat), dtype=np.float64)
    for ca, cb in edges:
        va, vb = s_v8[:, ca], s_v8[:, cb]
        cross = (va < 0.0) != (vb < 0.0)
        if np.any(cross):
            t = np.clip(va[cross] / (va[cross] - vb[cross]), 0.0, 1.0)
            p_edge = corner_coords[ca][None, :] + t[:, None] * (corner_coords[cb] - corner_coords[ca])[None, :]
            sum_pos[cross] += p_edge
            cnt[cross] += 1.0
    local_pos = sum_pos / np.maximum(cnt[:, None], 1.0)
    verts = np.column_stack((
        bmin[0] + (s_ci + local_pos[:, 0]) * voxel_size,
        bmin[1] + (s_cj + local_pos[:, 1]) * voxel_size,
        bmin[2] + (s_ck + local_pos[:, 2]) * voxel_size,
    ))

    order = np.argsort(s_cell_flat)
    s_cell_sorted = s_cell_flat[order]

    def _lookup_cells(flat_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.searchsorted(s_cell_sorted, flat_ids)
        pos_c = np.minimum(pos, len(s_cell_sorted) - 1)
        valid = (pos < len(s_cell_sorted)) & (s_cell_sorted[pos_c] == flat_ids)
        return valid, order[pos_c]

    quads_list = []
    edge_configs = (
        (0, stride_i, (0, -stride_j, -stride_j - 1, -1)),
        (0, stride_j, (0, -1, -stride_i - 1, -stride_i)),
        (0, 1,        (0, -stride_i, -stride_i - stride_j, -stride_j)),
    )
    for _, db, nb_offs in edge_configs:
        pa_flat = uniq_corners
        pb_flat = uniq_corners + db
        pos_b = np.searchsorted(uniq_corners, pb_flat)
        pos_bc = np.minimum(pos_b, len(uniq_corners) - 1)
        has_b = (pos_b < len(uniq_corners)) & (uniq_corners[pos_bc] == pb_flat)
        va = fine_vals[has_b]
        vb = fine_vals[pos_bc[has_b]]
        cross = (va < 0.0) != (vb < 0.0)
        if not np.any(cross):
            continue
        e_flat = pa_flat[has_b][cross]
        flip = va[cross] >= 0.0

        nb_idx = np.empty((len(e_flat), 4), dtype=np.int64)
        all_ok = np.ones(len(e_flat), dtype=bool)
        for k, off in enumerate(nb_offs):
            ok, vid = _lookup_cells(e_flat + off)
            all_ok &= ok
            nb_idx[:, k] = vid
        nb_idx = nb_idx[all_ok]
        flip = flip[all_ok]
        q = np.where(flip[:, None], nb_idx[:, [0, 3, 2, 1]], nb_idx)
        quads_list.append(q)

    quads = np.vstack(quads_list) if quads_list else np.zeros((0, 4), dtype=np.int64)
    return verts, quads


def _project_and_smooth(verts: np.ndarray, quads: np.ndarray, voxel_size: float) -> np.ndarray:
    """Gentle Taubin smooth + damped Newton projection onto exact f(p) = 0 surface."""
    v = verts.copy()
    n_v = len(v)

    e0 = quads[:, [0, 1, 2, 3]].ravel()
    e1 = quads[:, [1, 2, 3, 0]].ravel()
    adj_sum = np.zeros_like(v)
    adj_cnt = np.zeros((n_v, 1), dtype=np.float64)

    def _taubin_step(pts: np.ndarray, lam: float) -> np.ndarray:
        adj_sum.fill(0.0)
        adj_cnt.fill(0.0)
        np.add.at(adj_sum, e0, pts[e1])
        np.add.at(adj_sum, e1, pts[e0])
        np.add.at(adj_cnt, e0, 1.0)
        np.add.at(adj_cnt, e1, 1.0)
        avg = adj_sum / np.maximum(adj_cnt, 1.0)
        return pts + lam * (avg - pts)

    for _ in range(3):
        v = _taubin_step(v, 0.35)
        v = _taubin_step(v, -0.365)

    max_step = voxel_size * 0.45
    for _ in range(2):
        f = _eval_sdf_chunked(v)
        g = _eval_grad(v, eps=0.00035)
        g2 = np.sum(g * g, axis=1, keepdims=True)
        delta = (f[:, None] * g) / np.maximum(g2, 1e-6)
        norm_d = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_step / np.maximum(norm_d, 1e-12))
        v -= delta * scale

    return v


# ---------------------------------------------------------------------------
# Blender Mesh Construction
# ---------------------------------------------------------------------------

def build_unified_cat_mesh(voxel_size: float = 0.00155) -> bpy.types.Object:
    """Build the unified bare-skin Maine Coon mesh with `surface_uv` and `rest_position`."""
    t0 = time.time()
    verts, quads = extract_surface_nets(voxel_size=voxel_size)
    verts = _project_and_smooth(verts, quads, voxel_size=voxel_size)

    me = bpy.data.meshes.new("cat_skin")
    me.from_pydata(verts.tolist(), [], quads.tolist())
    me.update()

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    visited = set()
    islands = []
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        visited.add(v.index)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in visited:
                    visited.add(nb.index)
                    stack.append(nb)
        islands.append(comp)

    if len(islands) > 1:
        islands.sort(key=len, reverse=True)
        for comp in islands[1:]:
            for v in comp:
                if v.is_valid:
                    bm.verts.remove(v)
        print(f"[cat_sdf] pruned {len(islands)-1} tiny island(s), kept {len(islands[0])} verts", flush=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()

    for poly in me.polygons:
        poly.use_smooth = True

    n_faces = len(me.polygons)
    grid_n = math.ceil(math.sqrt(n_faces))
    uv_layer = me.uv_layers.new(name="surface_uv")
    uv_data = np.zeros(len(me.loops) * 2, dtype=np.float32)

    f_idx = np.arange(n_faces, dtype=np.float64)
    gx = (f_idx % grid_n) / grid_n
    gy = (f_idx // grid_n) / grid_n
    cell = 1.0 / grid_n
    pad = cell * 0.08
    span = cell - 2.0 * pad

    loop_starts = np.empty(n_faces, dtype=np.int64)
    loop_totals = np.empty(n_faces, dtype=np.int64)
    me.polygons.foreach_get("loop_start", loop_starts)
    me.polygons.foreach_get("loop_total", loop_totals)
    if np.all(loop_totals == 4):
        l_idx = (loop_starts[:, None] + np.arange(4)[None, :]).ravel()
        c_u = np.stack([gx + pad, gx + pad + span, gx + pad + span, gx + pad], axis=1).ravel()
        c_v = np.stack([gy + pad, gy + pad, gy + pad + span, gy + pad + span], axis=1).ravel()
        uv_data[0::2][l_idx] = c_u.astype(np.float32)
        uv_data[1::2][l_idx] = c_v.astype(np.float32)
    else:
        for i, p in enumerate(me.polygons):
            u0, v0 = gx[i] + pad, gy[i] + pad
            for k in range(p.loop_total):
                a = 2.0 * math.pi * k / p.loop_total
                li = p.loop_start + k
                uv_data[2 * li] = u0 + span * (0.5 + 0.45 * math.cos(a))
                uv_data[2 * li + 1] = v0 + span * (0.5 + 0.45 * math.sin(a))
    uv_layer.data.foreach_set("uv", uv_data)

    rp = me.attributes.new(name="rest_position", type="FLOAT_VECTOR", domain="POINT")
    v_coords = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", v_coords)
    rp.data.foreach_set("vector", v_coords)

    ob = bpy.data.objects.new("cat_skin", me)
    bpy.context.scene.collection.objects.link(ob)

    co = v_coords.reshape(-1, 3)
    print(
        f"[cat_sdf] built unified cat_skin in {time.time() - t0:.2f}s | "
        f"verts={len(me.vertices)} faces={n_faces} | "
        f"z=[{co[:,2].min():.4f}, {co[:,2].max():.4f}] "
        f"x=[{co[:,0].min():.4f}, {co[:,0].max():.4f}] "
        f"y=[{co[:,1].min():.4f}, {co[:,1].max():.4f}]",
        flush=True,
    )
    return ob
