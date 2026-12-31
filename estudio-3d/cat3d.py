"""Realistic 3D Maine Coon for the desktop pet, built from scratch in Blender (run headless).

    blender -b --factory-startup -P estudio-3d/cat3d.py -- still OUT.png

Architecture:
- `cat_anatomy.py`: reconciled morphometric proportions & joint skeleton
- `cat_sdf.py`: unified watertight bare-skin quad mesh via narrow-band Surface Nets + Newton projection
- `rig.py`: sagittal FK spine/head/ears/tail + 4 IK legs + 2-step cage skinning
- `cat_fur.py`: groomed Blender 5.3 `hair_curves` bound via `GeometryNodeDeformCurvesOnSurface`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Iterable

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cat_anatomy as A
import cat_sdf as SDF

CLAY = bool(os.environ.get("CAT_CLAY"))


def _smooth_np(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pseudo_noise_3d(pts: np.ndarray, scale: float) -> np.ndarray:
    """Fast vectorized deterministic 3D gradient-like multi-frequency value noise in [-1, 1]."""
    p = pts * scale
    n1 = np.sin(p[:, 0] * 1.31 + np.cos(p[:, 1] * 1.73 + p[:, 2] * 0.91))
    n2 = np.cos(p[:, 1] * 2.11 - np.sin(p[:, 2] * 1.57 + p[:, 0] * 1.13))
    n3 = np.sin(p[:, 2] * 1.93 + np.sin(p[:, 0] * 1.49 - p[:, 1] * 1.27))
    return (n1 + n2 + n3) * (1.0 / 3.0)


def limb_side(x: np.ndarray, ay: np.ndarray) -> np.ndarray:
    """1 on the outer side of the knee and elbow, which share the height of the belly but not its pale fringe."""
    knee = _smooth_np(-0.080, -0.102, x) * _smooth_np(0.028, 0.040, ay)
    elbow = _smooth_np(0.066, 0.084, x) * _smooth_np(0.032, 0.041, ay)
    return np.maximum(knee, elbow)


def head_weight(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """1 on the face and cheeks, fading to 0 over 4 cm of nape, ruff and throat."""
    return _smooth_np(-0.068, -0.029, (x - A.E0.x) * 0.72 + (z - A.E0.z) * 0.69)


# ---------------------------------------------------------------------------
# Vectorized Anatomical Brown Classic Tabby Coat Pattern (3D rest-pose coords)
# ---------------------------------------------------------------------------

def coat_pattern_at_pts(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgba (N,4) linear AgX, bare_mask bool, region_dark, region_cream, inner_ear), each (N,), for 3D rest points."""
    p = np.asarray(pts, dtype=np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ay = np.abs(y)

    n1 = _pseudo_noise_3d(p, 24.0)
    n2 = _pseudo_noise_3d(p, 68.0)

    # Head-local coordinates relative to E0
    qx = x - A.E0.x
    qz = z - A.E0.z
    s = A.HEAD_UNIT_SCALE

    head_w = head_weight(x, z)
    in_head = head_w > 0.0
    in_tail = (x < -0.232) & (z > 0.18)
    in_leg = (z < 0.165) & (~in_tail) & (~in_head)

    dark = np.zeros(len(p), dtype=np.float64)
    cream = np.zeros(len(p), dtype=np.float64)
    bridge_warm = np.zeros(len(p), dtype=np.float64)
    nose = np.zeros(len(p), dtype=np.float64)
    bare_liner = np.zeros(len(p), dtype=bool)
    inner_ear = np.zeros(len(p), dtype=np.float64)
    ear_canal = np.zeros(len(p), dtype=np.float64)
    face = np.zeros(len(p), dtype=np.float64)

    # --- Torso / Neck base pattern: rich dorsal spine band, nape stripes & swirling classic tabby flank ---
    q0 = np.column_stack((x, ay, z * 0.35))  # noise stretched along the drape of the hair
    w1, w2, w3 = _pseudo_noise_3d(q0, 38.0), _pseudo_noise_3d(q0 + 0.07, 95.0), _pseudo_noise_3d(q0 + 0.13, 260.0)
    saddle = 0.95 * _smooth_np(-0.013, 0.013, z - (0.276 + 0.016 * w1 + 0.010 * w2 + 0.010 * w3))
    ph = (x + 0.016 * w1 + 0.007 * w2 - 0.22 * (z - 0.24)) / 0.041 + 0.35 * np.sin(31.0 * x + 1.0)  # unevenly spaced bars
    bar_w = 0.17 + 0.07 * _pseudo_noise_3d(p + 0.21, 55.0)
    broken = _smooth_np(-0.45, 0.15, _pseudo_noise_3d(np.column_stack((1.6 * x, ay, z)) + 0.31, 60.0))
    f = np.abs(ph - np.round(ph))
    bars = 0.88 * _smooth_np(0.0, 1.0, (bar_w + 0.10 - f) / 0.15) * (0.45 + 0.55 * broken)
    blot = 0.90 * _smooth_np(1.15, 0.55, np.hypot((x + 0.045 + 0.012 * w1) / 0.050, (z - 0.238 - 0.010 * w2) / 0.022))
    flank = np.maximum(bars, blot) * _smooth_np(0.172, 0.212, z + 0.010 * w3 + 0.050 * limb_side(x, ay)) * _smooth_np(0.150, 0.110, x)
    limb_bars = 0.75 * _smooth_np(-0.25, 0.65, np.sin((z - 0.35 * x) * 190.0 + 1.6 * w1)) * (0.5 + 0.5 * broken) * limb_side(x, ay) * _smooth_np(0.215, 0.185, z)
    flank = np.maximum(flank, limb_bars)
    on_neck = _smooth_np(-0.230, -0.100, qx * 0.72 + qz * 0.69) * _smooth_np(0.11, 0.17, x)
    # Shoulder & chest tabby necklaces + dorsal neck/nape tabby stripes
    neck_ring = _smooth_np(0.32, 0.88, np.sin((x - 0.14) * 95.0 - (z - 0.27) * 55.0 + n1 * 1.4)) * _smooth_np(0.11, 0.17, x) * _smooth_np(0.18, 0.26, z)
    nape_stripes = (
        _smooth_np(0.20, 0.85, np.cos(y * 230.0 + n1 * 0.9 + (x - 0.19) * 35.0))
        * _smooth_np(0.135, 0.165, x)
        * _smooth_np(0.235, 0.205, x)
        * _smooth_np(0.280, 0.305, z)
        * _smooth_np(0.036, 0.012, ay)
    )
    dark_body = np.maximum.reduce([saddle * _smooth_np(0.260, 0.135, x + 0.9 * ay), flank, neck_ring * (0.70 - 0.35 * on_neck) * (0.5 + 0.5 * broken), nape_stripes * 0.90]) + 0.14 * w3

    # Warm cream belly, pectoral bib, and paws
    belly_cream = _smooth_np(0.205, 0.165, z) * (0.30 + 0.50 * _smooth_np(0.048, 0.016, ay)) * _smooth_np(-0.17, -0.12, x) * (1.0 - limb_side(x, ay))
    bib_cream = _smooth_np(0.145, 0.195, x) * _smooth_np(0.315, 0.245, z) * _smooth_np(0.042, 0.014, ay - 0.006 * _smooth_np(0.235, 0.265, z)) * 0.92
    cream_body = np.maximum(belly_cream, bib_cream)
    dark_body *= (1.0 - 0.85 * cream_body)

    # Behind the ear: the ear back and the nape share one dark patch, so neither reads as stuck on
    behind_ear = 0.75 * _smooth_np(-0.024, -0.038, qx / s) * _smooth_np(-0.078, -0.052, qx / s) * _smooth_np(-0.026, 0.004, qz / s) * _smooth_np(0.006, 0.020, ay / s)
    dark[:] = np.maximum(dark_body, behind_ear)  # runs on over the nape into the head coat
    cream[:] = cream_body

    # --- Tail rings ---
    if np.any(in_tail):
        tx = x[in_tail]
        tz = z[in_tail]
        td = _smooth_np(0.0, 0.8, np.sin((-tx - 0.23) * 105.0 + n1[in_tail] * 1.6)) * 0.85
        tip_dark = _smooth_np(-0.41, -0.46, tx) * 0.92
        dark[in_tail] = np.maximum(td, tip_dark)
        cream[in_tail] = _smooth_np(0.225, 0.205, tz) * 0.25

    # --- Leg tabby bracelets & warm cream paws ---
    if np.any(in_leg):
        lz = z[in_leg] + 0.005 * w1[in_leg] + 0.10 * (ay[in_leg] - 0.04)
        ld = np.zeros(len(lz))
        for centre, half in ((0.050, 0.0035), (0.071, 0.0045), (0.094, 0.0040), (0.119, 0.0055), (0.146, 0.0055)):  # uneven bracelets
            ld = np.maximum(ld, np.exp(-(((lz - centre) / half) ** 4)))
        ld *= 0.95 * (0.65 + 0.35 * broken[in_leg])
        lc = _smooth_np(0.046, 0.015, z[in_leg]) * 0.38
        fade = _smooth_np(0.168, 0.140, z[in_leg])  # the brisket and thigh keep the torso pattern
        dark[in_leg] = dark[in_leg] * (1.0 - fade) + ld * (1.0 - lc) * fade
        cream[in_leg] = cream[in_leg] * (1.0 - fade) + lc * fade

    # --- Head: classic tabby face, laid out on the front and profile photos (unit coords rel E0) ---
    if np.any(in_head):
        hx, hy, hz = qx[in_head] / s, ay[in_head] / s, qz[in_head] / s
        S = _smooth_np

        def line(v, centre, width):
            return np.exp(-(((v - centre) / width) ** 2))

        # Forehead "M": thin centre bar, inner pillars, bold blots above the inner eye, outer bar, dark crown
        up = np.maximum(hz - 0.006, 0.0)
        hp = p[in_head]
        wander = 0.6 * _pseudo_noise_3d(hp, 210.0) + 0.4 * _pseudo_noise_3d(hp, 430.0)  # no ruler-straight marking: bars drift, swell and break up
        patchy = np.clip(0.82 + 0.42 * _pseudo_noise_3d(hp + 0.031, 190.0), 0.55, 1.0)
        mottle = 0.5 * _pseudo_noise_3d(hp + 0.017, 380.0) + 0.5 * _pseudo_noise_3d(hp + 0.053, 720.0)  # small ticked tufts
        my = np.abs(hy + 0.0021 * wander)
        m_stripes = (
            np.maximum.reduce([
                0.75 * line(my, 0.0, 0.0026),
                1.00 * line(my, 0.0068 + 0.07 * up, 0.0030),
                1.15 * line(my, 0.0142 + 0.12 * up, 0.0040),
                0.75 * line(my, 0.0232 + 0.12 * up, 0.0036) * S(0.008, 0.018, hz),
            ])
            * S(0.0020, 0.0110, hz)
            * S(-0.066, -0.030, hx)
        )
        crown = 0.50 * S(0.028, 0.042, hz) * S(0.020, 0.004, hy) * S(-0.056, -0.028, hx)

        m_hi = 0.24 * np.maximum(line(my, 0.0104 + 0.095 * up, 0.0018), line(my, 0.0190 + 0.12 * up, 0.0022)) * S(0.0020, 0.0110, hz) * S(-0.050, -0.020, hx)  # pale gaps that keep the bars apart

        # Tear line from the inner eye corner, framing a russet bridge
        tear = 0.85 * line(hy, 0.0112, 0.0028) * S(-0.0210, -0.0120, hz) * S(-0.0015, -0.0050, hz) * S(0.012, 0.017, hx)
        bridge_warm[in_head] = 0.80 * S(0.0140, 0.0040, hy) * S(-0.0270, -0.0200, hz) * S(0.0060, -0.0120, hz) * S(0.010, 0.022, hx)

        # Three cheek lines sweeping back and down from the outer eye corner, pale corridor between
        cz = hz + 0.0024 * wander
        z1 = 0.0012 - 0.28 * (0.015 - hx)
        z2 = -0.0125 - 0.22 * (0.015 - hx)
        z3 = -0.0240 - 0.14 * (0.015 - hx)
        on_cheek = S(0.0170, 0.0100, hx) * S(-0.050, -0.018, hx) * S(0.016, 0.026, hy)
        taper = S(0.013, -0.006, hx)  # the two lower lines fade in from the muzzle
        cheek_lines = np.maximum.reduce([1.10 * line(cz, z1, 0.0034), 1.00 * taper * line(cz, z2, 0.0040), 0.85 * taper * line(cz, z3, 0.0046)]) * on_cheek
        cheek_hi = 0.16 * line(cz, 0.5 * (z1 + z2), 0.0040) * on_cheek

        # Black eyeliner with tear duct + cream spectacles, strongest below and beside the nose
        hp_sym = np.column_stack((x[in_head], ay[in_head], z[in_head]))
        fwd_e, eu, ev, dist_e, u_s, e_norm, _hw, _hh = SDF.eval_eye_aperture_norm(hp_sym)
        near_eye = (fwd_e > 0.0) & (dist_e < A.EYE_R + 0.018 * s)
        liner_lim = 1.15 + 0.08 * S(-0.35, -0.95, u_s) + 0.05 * S(0.45, 0.95, u_s)
        liner = near_eye & (e_norm < liner_lim) & (dist_e < A.EYE_R + 0.0042 * s)
        spec_w = 0.12 + 0.88 * np.maximum(S(0.001, -0.005, ev / s), S(-0.002, -0.007, eu / s))
        spec_cream = np.where(near_eye, S(2.15, 1.05, e_norm) * 0.50 * spec_w, 0.0)

        # Pale whisker pads, white chin
        pad_cream = 0.48 * S(0.008, 0.026, hx) * S(-0.0200, -0.0350, hz) * S(0.0300, 0.0130, hy)
        chin_cream = 0.80 * S(-0.006, 0.022, hx) * S(-0.0340, -0.0430, hz) * S(0.0220, 0.0040, hy)
        throat_cream = 0.80 * S(-0.0360, -0.0460, hz) * S(0.022, 0.006, hx) * S(0.0300, 0.0100, hy)  # the chin runs on into the bib
        hc = np.maximum.reduce([pad_cream, chin_cream, throat_cream, spec_cream, cheek_hi, m_hi, 0.30 * np.maximum(-mottle, 0.0) * S(-0.060, -0.020, hx) * S(0.0, 0.012, np.hypot(hy, hz + 0.018))])

        # Marks drawn over the cream: follicle spots, philtrum and lip line
        spots = np.zeros_like(hx)
        for _row, _col, fy, fz in A.WHISKER_ROOTS:
            spots = np.maximum(spots, np.exp(-((hy - fy) ** 2 + (hz - fz) ** 2) / 0.0014 ** 2))
        spots *= 0.75 * S(0.012, 0.018, hx)
        philtrum = 0.88 * line(hy, 0.0, 0.0010) * S(-0.0395, -0.0380, hz) * S(-0.0295, -0.0310, hz) * S(0.030, 0.034, hx)
        lip_z = np.interp(hy, (0.0, 0.0105, 0.0245), (-0.0382, -0.0402, -0.0392))
        lip = 0.55 * line(hz, lip_z, 0.0010) * S(0.0180, 0.0060, hy) * S(0.014, 0.020, hx)
        pad_marks = np.maximum.reduce([spots, philtrum, lip])

        # Ears: smoky back, tan rim, black apex, pale pink concha, shaded canal
        _eu, ear_ev, _ew, _vt, _uc, _hi, _ho, ear_u_rel, _cup, ear_ew_rel = SDF.ear_local_coords(hp_sym)
        ear_v = ear_ev / SDF._EAR_TIP_V
        on_ear = SDF.on_ear_mask(hp_sym)
        ear_tip_dark = S(0.86, 1.04, ear_v) * 0.65
        ear_rim_dark = S(0.78, 0.96, np.abs(ear_u_rel)) * S(0.14, 0.35, ear_v) * 0.25
        ear_back_dark = S(0.0002, -0.0012, ear_ew_rel) * (0.55 + 0.15 * S(0.05, 0.80, ear_v))
        ear_dark = np.where(on_ear, np.maximum.reduce([ear_tip_dark, ear_rim_dark, ear_back_dark]), 0.0)
        ear_pink = np.where(
            on_ear, S(-0.0002, 0.0010, ear_ew_rel) * S(0.06, 0.22, ear_v) * S(1.04, 0.92, ear_v) * S(0.98, 0.74, np.abs(ear_u_rel)), 0.0
        )
        ear_canal[in_head] = np.where(on_ear, S(0.32, 0.12, ear_v) * S(0.55, 0.18, np.abs(ear_u_rel)) * 0.65, 0.0)

        marks = np.maximum.reduce([m_stripes, crown, tear, cheek_lines])
        ticked = 0.30 * np.maximum(mottle, 0.0) * S(-0.060, -0.020, hx)
        hd = np.maximum(np.where(on_ear, 0.0, np.maximum(S(0.18, 0.80, marks) * patchy, dark[in_head] * S(-0.026, -0.052, hx)) + ticked), ear_dark)
        hd *= (1.0 - 0.85 * hc) * (1.0 - 0.92 * ear_pink)
        hd = np.maximum(hd, pad_marks)
        hc = hc * (1.0 - 0.85 * pad_marks)

        # Brick-red nose leather: wide flat top narrowing into the philtrum, black rim
        nose_w = np.interp(hz, (-0.0325, -0.0300, -0.0268, -0.0240, -0.0220), (0.0008, 0.0026, 0.0070, 0.0080, 0.0064))
        nose_in = np.minimum.reduce([nose_w - hy, hz + 0.0325, -0.0218 - hz])  # > 0 inside the leather
        nose_mask = S(-0.0007, 0.0007, nose_in) * S(0.0300, 0.0315, hx)
        nose_rim = 0.95 * S(-0.0020, -0.0007, nose_in) * (1.0 - nose_mask) * S(-0.0222, -0.0240, hz) * S(0.0290, 0.0305, hx)
        hd = np.maximum(hd, nose_rim)

        # Comma nostrils, painted along the carved slits
        along = np.clip((hy - 0.0034) / 0.0036, 0.0, 1.0)
        nostril = (nose_mask > 0.5) & (np.hypot(hy - (0.0034 + 0.0036 * along), hz + 0.0260 + 0.0006 * along) < 0.0010)

        solid = liner | nostril
        w = head_w[in_head]
        dark[in_head] = np.where(solid, 1.0, hd) * w + dark[in_head] * (1.0 - w)
        cream[in_head] = np.where(solid, 0.0, hc) * w + cream[in_head] * (1.0 - w)
        nose[in_head] = nose_mask
        bare_liner[in_head] = liner | nostril
        inner_ear[in_head] = ear_pink
        face[in_head] = S(-0.030, 0.004, hx) * np.where(on_ear, 0.0, 1.0)

    dark = np.clip(dark + n2 * (0.08 - 0.05 * head_w), 0.0, 1.0)
    cream = np.clip(cream, 0.0, 1.0)

    # Linear-space AgX colors: rich dark classic brown tabby base, deep espresso markings, warm cream
    body_col = np.array([0.150, 0.102, 0.055, 1.0])  # warm tawny ground of the long coat
    ruff_col = np.array([0.168, 0.133, 0.098, 1.0])  # ruff and throat: paler and greyer than the cheeks, as the duller body strands render warmer
    nape_col = np.array([0.084, 0.062, 0.041, 1.0])  # shaded top of the neck, between the dark crown and the dark withers
    dark_col = np.array([0.004, 0.003, 0.0025, 1.0])
    cream_col = np.array([0.420, 0.330, 0.220, 1.0])
    # Face only: greyer ground, whiter cream (faded in from the cheeks so it meets the body coat)
    face_base_col = np.array([0.126, 0.092, 0.060, 1.0])
    face_cream_col = np.array([0.540, 0.455, 0.345, 1.0])
    nose_col = np.array([0.215, 0.078, 0.056, 1.0])
    ear_skin_col = np.array([0.330, 0.225, 0.200, 1.0])
    ear_canal_col = np.array([0.055, 0.036, 0.032, 1.0])
    bridge_col = np.array([0.170, 0.090, 0.040, 1.0])

    def mix(a, b, w):
        return a * (1.0 - w[:, None]) + b * w[:, None]

    ground = mix(mix(body_col, np.array([0.190, 0.112, 0.050, 1.0]), 0.35 * np.clip(n1, 0.0, 1.0)), mix(ruff_col, nape_col, _smooth_np(0.275, 0.315, z)), on_neck)
    rgb = mix(mix(ground, face_base_col, face), bridge_col, bridge_warm)
    rgb = mix(rgb, dark_col, dark)
    rgb = mix(rgb, mix(cream_col, face_cream_col, face), cream)
    rgb = mix(rgb, mix(ear_skin_col, ear_canal_col, ear_canal), inner_ear * 0.90)
    rgb = mix(rgb, nose_col, nose)
    rgb[bare_liner] = np.array([0.003, 0.0025, 0.0025, 1.0])

    bare_mask = (nose > 0.5) | bare_liner
    return rgb.astype(np.float32), bare_mask, dark, cream, inner_ear


def paint_skin_attributes(skin_ob: bpy.types.Object) -> None:
    """Write `coat_col` (FLOAT_COLOR, POINT) and `skin_dim` onto the unified cat_skin mesh."""
    me = skin_ob.data
    n_v = len(me.vertices)
    coords = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", coords)
    pts = coords.reshape(-1, 3)

    rgba, bare_mask, _d, _c, inner_ear = coat_pattern_at_pts(pts)
    # Darken skin under dense fur so gaps between locks read as root shadow; hairless ear skin stays bright
    dim = np.where(bare_mask, 1.0, 0.62 + 0.38 * inner_ear)[:, None]
    skin_rgba = rgba.copy()
    skin_rgba[:, :3] *= dim

    col_attr = me.attributes.new(name="coat_col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", skin_rgba.ravel())


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

def make_simple_material(name, color, rough=0.5, metallic=0.0, coat=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.02
    b.inputs["Alpha"].default_value = alpha
    return mat


def make_skin_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("cat_skin_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "coat_col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_eye_material(clay: bool = False) -> bpy.types.Material:
    """Fibrous green-gold iris, dark limbal ring and slit pupil (object space: +Z gaze, +Y up)."""
    mat = bpy.data.materials.new("eye")
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.40
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    X, Y = sep.outputs["X"], sep.outputs["Y"]

    def put(v, sock):
        if isinstance(v, (int, float)):
            sock.default_value = v
        else:
            nt.links.new(v, sock)

    def math_node(op, a, bval=None):
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = op
        for idx, v in enumerate((a, bval)):
            if v is not None:
                put(v, m.inputs[idx])
        return m.outputs[0]

    def remap(v, a, b_, c, d):
        m = nt.nodes.new("ShaderNodeMapRange")
        for name, val in (("Value", v), ("From Min", a), ("From Max", b_), ("To Min", c), ("To Max", d)):
            put(val, m.inputs[name])
        return m.outputs["Result"]

    def mix_rgb(fac, a, b_, blend="MIX"):
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type, m.blend_type = "RGBA", blend
        put(fac, next(i for i in m.inputs if i.name == "Factor" and i.type == "VALUE"))
        for sock, v in zip([i for i in m.inputs if i.type == "RGBA"], (a, b_)):
            if isinstance(v, tuple):
                sock.default_value = v
            else:
                nt.links.new(v, sock)
        return next(o for o in m.outputs if o.type == "RGBA")

    r = math_node("SQRT", math_node("ADD", math_node("POWER", X, 2.0), math_node("POWER", Y, 2.0)))
    r_safe = math_node("MAXIMUM", r, 0.06)
    ray = nt.nodes.new("ShaderNodeCombineXYZ")  # constant along a radius, so the noise draws radial fibres
    for i, v in enumerate((math_node("MULTIPLY", math_node("DIVIDE", X, r_safe), 6.5), math_node("MULTIPLY", math_node("DIVIDE", Y, r_safe), 6.5), r)):
        put(v, ray.inputs[i])
    fibre = nt.nodes.new("ShaderNodeTexNoise")
    fibre.inputs["Scale"].default_value = 3.2
    fibre.inputs["Detail"].default_value = 9.0
    nt.links.new(ray.outputs[0], fibre.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    stops = (
        ((0.0, (0.28, 0.27, 0.26, 1)), (0.80, (0.10, 0.09, 0.09, 1)))
        if clay
        else (
            (0.16, (0.74, 0.50, 0.08, 1)),
            (0.36, (0.60, 0.55, 0.12, 1)),
            (0.58, (0.43, 0.43, 0.095, 1)),
            (0.70, (0.15, 0.18, 0.035, 1)),
            (0.77, (0.014, 0.018, 0.007, 1)),
        )
    )
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = stops[0]
    els[1].position, els[1].color = stops[-1]
    for pos, col in stops[1:-1]:
        els.new(pos).color = col
    nt.links.new(math_node("ADD", r, math_node("MULTIPLY", math_node("SUBTRACT", fibre.outputs["Fac"], 0.5), 0.16)), ramp.inputs[0])

    # Pointed vertical pupil that stops inside the iris
    q = math_node("ADD", math_node("POWER", math_node("DIVIDE", math_node("ABSOLUTE", X), 0.23), 1.6), math_node("POWER", math_node("DIVIDE", Y, 0.47), 2.0))
    pupil = remap(q, 0.92, 1.08, 1.0, 0.0)
    lid_shade = remap(Y, 0.55, 0.10, 0.50, 1.0)  # shadow the upper lid casts on the iris
    shade = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(lid_shade, shade.inputs[i])
    iris = mix_rgb(1.0, ramp.outputs["Color"], shade.outputs[0], "MULTIPLY")
    nt.links.new(mix_rgb(pupil, iris, (0.001, 0.001, 0.001, 1.0)), b.inputs["Base Color"])
    if not clay:
        # Light the cornea focuses on the lower iris: what makes cat eyes glow in daylight
        glow = math_node("MULTIPLY", math_node("SUBTRACT", 1.0, pupil), math_node("MULTIPLY", remap(r, 0.60, 0.72, 1.0, 0.0), remap(Y, 0.45, -0.35, 0.06, 0.24)))
        nt.links.new(ramp.outputs["Color"], b.inputs["Emission Color"])
        nt.links.new(glow, b.inputs["Emission Strength"])
    return mat


def make_lid_material() -> bpy.types.Material:
    """Closed eyelid: warm velvety lit brow-matched fur + crisp downward-curved shut lash slit."""
    mat = make_simple_material("lid", (0, 0, 0, 1), rough=0.94, coat=0.0)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])

    # Downward-smiling peaceful lash arc: Y = -0.22 + 0.32 * X^2 (meets both corners cleanly)
    sq = nt.nodes.new("ShaderNodeMath")
    sq.operation = "MULTIPLY"
    nt.links.new(sep.outputs["X"], sq.inputs[0])
    nt.links.new(sep.outputs["X"], sq.inputs[1])

    arc = nt.nodes.new("ShaderNodeMath")
    arc.operation = "MULTIPLY_ADD"
    nt.links.new(sq.outputs[0], arc.inputs[0])
    arc.inputs[1].default_value = -0.32
    nt.links.new(sep.outputs["Y"], arc.inputs[2])

    pos = nt.nodes.new("ShaderNodeMapRange")
    pos.inputs["From Min"].default_value, pos.inputs["From Max"].default_value = -1.0, 1.0
    nt.links.new(arc.outputs[0], pos.inputs["Value"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    black = (0.002, 0.0018, 0.0018, 1.0)
    lower = (0.165, 0.125, 0.084, 1.0)     # warm cream-tan lower eye rim
    upper = (0.145, 0.104, 0.066, 1.0)     # warm velvety golden-brown upper lid matching lit brow fur
    brow_sh = (0.095, 0.068, 0.042, 1.0)   # gentle upper brow shading
    els[0].position, els[0].color = 0.00, lower
    els[1].position, els[1].color = 0.76, brow_sh
    for p, c in (
        (0.335, (0.070, 0.050, 0.032, 1.0)),
        (0.365, black),   # crisp ~1.3 mm curved smiling lash slit
        (0.415, black),
        (0.445, (0.068, 0.048, 0.030, 1.0)),
        (0.500, upper),
    ):
        els.new(p).color = c
    nt.links.new(pos.outputs["Result"], ramp.inputs[0])

    # Fine velvet short-fur grain (breaks smooth-sphere cue close-up)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 2.2, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 30.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    grain = nt.nodes.new("ShaderNodeMapRange")
    grain.inputs["From Min"].default_value, grain.inputs["From Max"].default_value = 0.25, 0.75
    grain.inputs["To Min"].default_value, grain.inputs["To Max"].default_value = 0.86, 1.14
    nt.links.new(noise.outputs["Fac"], grain.inputs["Value"])

    tint = nt.nodes.new("ShaderNodeMix")
    tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
    next(i for i in tint.inputs if i.name == "Factor" and i.type == "VALUE").default_value = 1.0
    rgba_in = [i for i in tint.inputs if i.type == "RGBA"]
    nt.links.new(ramp.outputs["Color"], rgba_in[0])
    nt.links.new(grain.outputs["Result"], rgba_in[1])
    nt.links.new(next(o for o in tint.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.0004
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_mouth_material() -> bpy.types.Material:
    """Dark oral cavity above + warm rose-pink tongue crescent below (object space)."""
    mat = make_simple_material("mouth", (0.018, 0.004, 0.005, 1.0), rough=0.38)
    nt = mat.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    tongue = nt.nodes.new("ShaderNodeMapRange")
    tongue.inputs["From Min"].default_value, tongue.inputs["From Max"].default_value = -0.05, -0.45
    nt.links.new(sep.outputs["Z"], tongue.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(tongue.outputs["Result"], next(i for i in mix.inputs if i.name == "Factor" and i.type == "VALUE"))
    rgba_in = [i for i in mix.inputs if i.type == "RGBA"]
    rgba_in[0].default_value = (0.018, 0.004, 0.005, 1.0)
    rgba_in[1].default_value = (0.340, 0.085, 0.080, 1.0)
    nt.links.new(next(o for o in mix.outputs if o.type == "RGBA"), nt.nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def make_cornea_material() -> bpy.types.Material:
    """Clear wet shell: mirror highlights only, and no shadow on the iris behind it."""
    mat = bpy.data.materials.new("cornea")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.02
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.38
    path = nt.nodes.new("ShaderNodeLightPath")
    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation = "MULTIPLY"
    lit = nt.nodes.new("ShaderNodeMath")
    lit.operation = "SUBTRACT"
    lit.inputs[0].default_value = 1.0
    nt.links.new(path.outputs["Is Shadow Ray"], lit.inputs[1])
    nt.links.new(fres.outputs[0], fac.inputs[0])
    nt.links.new(lit.outputs[0], fac.inputs[1])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fac.outputs[0], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(gloss.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Head Accessories & Props
# ---------------------------------------------------------------------------

def add_mesh_obj(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def _eye_ball(name: str, s: int, radius: float, mat) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=1.0)
    ob = bpy.context.active_object
    ob.name = f"{name}_{'L' if s > 0 else 'R'}"
    ob.location = Vector((A.EYE_L.x, A.EYE_L.y * s, A.EYE_L.z))
    ob.scale = (radius,) * 3
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = A.eye_gaze(s).to_track_quat("Z", "Y")
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def build_eyes(mat, cornea_mat=None) -> list[bpy.types.Object]:
    """Iris globes with a flattened iris disc, each under a clear cornea when `cornea_mat` is given."""
    eyes = []
    for s in (-1, 1):
        ob = _eye_ball("eye", s, A.EYE_R + (0.0003 if cornea_mat is None else 0.0), mat)
        eyes.append(ob)
        if cornea_mat is None:
            continue
        for v in ob.data.vertices:
            if v.co.z > 0.55:
                t = float(_smooth_np(0.78, 0.56, np.array(math.hypot(v.co.x, v.co.y))))
                v.co.z += (min(0.78, v.co.z) - v.co.z) * t
        eyes.append(_eye_ball("cornea", s, A.EYE_R + 0.0003, cornea_mat))
        link_lamp(eyes[-1], "eye_glint")
    return eyes


def link_lamp(ob: bpy.types.Object, lamp: str) -> None:
    """Let a restricted lamp ("eye_glint" or "face_fill") reach this object."""
    coll = bpy.data.collections.get(lamp + "_receivers")
    if coll is not None:
        coll.objects.link(ob)


def build_lids(mat) -> list[bpy.types.Object]:
    """Recessed closed eyelids aligned to EYE_SLANT_DEG with physical lash-crease furrow."""
    lids = []
    for s in (-1, 1):
        ob = _eye_ball("lid", s, A.EYE_R + 0.0002, mat)
        ob.rotation_quaternion = ob.rotation_quaternion @ Quaternion((0.0, 0.0, 1.0), math.radians(s * A.EYE_SLANT_DEG))
        for v in ob.data.vertices:
            if v.co.z > 0.40:
                w_front = float(_smooth_np(0.42, 0.72, np.array(v.co.z)))
                w_mid = float(_smooth_np(0.84, 0.42, np.array(abs(v.co.x))))
                arc = v.co.y - 0.32 * v.co.x * v.co.x + 0.22
                furrow = 0.045 * math.exp(-((arc / 0.10) ** 2)) * w_mid
                # Gently flatten spherical bulge + shallow shut-lash crease without dark socket cave
                v.co.z -= (0.025 * w_mid + furrow) * w_front
        ob.data.update()
        lids.append(ob)
    return lids


def build_mouth(mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1.0)
    ob = bpy.context.active_object
    ob.name = "mouth"
    ob.location = A.E0 + Vector((0.0360, 0.0, -0.0410)) * A.HEAD_UNIT_SCALE  # cleanly clears lip + muzzle fur when open
    ob["base"] = (0.0075, 0.0115, 0.0095)
    ob.scale = ob["base"]
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def _skin_x_raycast(skin, y: float, z: float, fallback_x: float) -> float:
    hit, loc, _n, _i = skin.ray_cast(Vector((0.5, y, z)), Vector((-1.0, 0.0, 0.0)))
    return loc.x if hit else fallback_x


def _whisker(name, pts, radius, mat) -> bpy.types.Object:
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS")
    sp.points.add(3)
    for p, co, r in zip(sp.points, pts, (1.0, 0.70, 0.36, 0.08)):
        p.co = (*co, 1.0)
        p.radius = r
    sp.use_endpoint_u = True
    sp.order_u = 4
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def build_whiskers(mat, skin) -> list[bpy.types.Object]:
    """Long drooping whiskers rooted on the painted follicles + short brow whiskers arching forward."""
    out = []
    sc = A.HEAD_UNIT_SCALE
    rng = np.random.default_rng(108)
    ts = (0.0, 0.33, 0.68, 1.0)
    for s in (-1, 1):
        for row, col, y, z in A.WHISKER_ROOTS:
            ry, rz = y * s * sc, A.E0.z + z * sc
            root = Vector((_skin_x_raycast(skin, ry, rz, A.E0.x + 0.030 * sc) - 0.001, ry, rz))
            ln = (0.060 + 0.013 * col) * (0.80, 1.02, 1.0, 0.76)[row] * sc * rng.uniform(0.94, 1.06)
            d = Vector((
                0.30 - 0.13 * col + rng.uniform(-0.05, 0.05),
                (0.92 + 0.05 * col) * s,
                0.06 - 0.12 * row + rng.uniform(-0.05, 0.05),
            )).normalized()
            droop = (0.018 + 0.008 * row + 0.004 * col) * sc
            back = -(0.006 + 0.004 * col) * sc
            pts = [root + d * (ln * t) + Vector((back * t ** 1.8, 0.0, -droop * t * t)) for t in ts]
            out.append(_whisker(f"wh_{s}_{row}_{col}", pts, 0.00019 if row in (1, 2) else 0.00016, mat))
        for b in range(4):
            ry = (0.0150 + 0.0022 * b) * s * sc
            rz = A.E0.z + (0.0125 + 0.0012 * (b % 2)) * sc
            root = Vector((_skin_x_raycast(skin, ry, rz, A.E0.x + 0.015 * sc) - 0.001, ry, rz))
            ln = (0.030 + 0.004 * b) * sc * rng.uniform(0.92, 1.08)
            d = Vector((0.42 - 0.07 * b, (0.50 + 0.08 * b) * s, 0.72)).normalized()
            pts = [root + d * (ln * t) + Vector((0.004 * t, 0.004 * s * t, -0.016 * t * t)) * sc for t in ts]
            out.append(_whisker(f"brow_wh_{s}_{b}", pts, 0.00011, mat))
    return out


def build_crucifix(mat) -> list[bpy.types.Object]:
    """Silver cross pendant on a chain fitted snugly around the reconstructed neck/chest."""
    objs = []
    c = Vector((0.217, 0.0, 0.204))  # rests on top of the bib, not buried in it
    for name, size, off in (
        ("cross_v", (0.0042, 0.0055, 0.042), (0, 0, 0)),
        ("cross_h", (0.0042, 0.026, 0.0055), (0, 0, 0.008)),
    ):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        ob = bpy.context.active_object
        ob.name = name
        ob.scale = size
        ob.location = c + Vector(off)
        bev = ob.modifiers.new("bev", "BEVEL")
        bev.width = 0.001
        bev.segments = 3
        ob.data.materials.append(mat)
        objs.append(ob)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0032, minor_radius=0.00075,
        location=c + Vector((0, 0, 0.025)), rotation=(0, math.radians(90), 0),
    )
    ring = bpy.context.active_object
    ring.data.materials.append(mat)
    objs.append(ring)

    cu = bpy.data.curves.new("chain", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.00085
    sp = cu.splines.new("NURBS")
    pts = []
    for i in range(16):
        a = i / 16 * 2 * math.pi
        # Tilted ellipse around slender neck
        x = 0.1785 + 0.0385 * math.cos(a)
        y = 0.044 * math.sin(a)
        z = 0.256 - 0.036 * math.cos(a)
        pts.append(Vector((x, y, z)))
    sp.points.add(len(pts) - 1)
    for p, co in zip(sp.points, pts):
        p.co = (*co, 1.0)
    sp.use_cyclic_u = True
    sp.order_u = 3
    chain = bpy.data.objects.new("chain", cu)
    chain.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(chain)
    objs.append(chain)
    for ob in objs:
        ob.rotation_mode = "XYZ"
    for ob in objs[:3]:
        ob.rotation_euler.z += math.radians(-28)
    return objs


def make_cardboard_materials() -> tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material]:
    """Warm kraft brown corrugated cardboard Cycles materials (outer, inner, cut edge, packing tape)."""
    def _kraft(name: str, col_a, col_b, rough_mid: float, bump_str: float, ao_dist: float):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.24
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.08

        tc = nt.nodes.new("ShaderNodeTexCoord")

        # Broad kraft paper tonal mottle + fine fibrous grain
        n_broad = nt.nodes.new("ShaderNodeTexNoise")
        n_broad.inputs["Scale"].default_value = 22.0
        n_broad.inputs["Detail"].default_value = 4.0
        n_broad.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n_broad.inputs["Vector"])

        n_fine = nt.nodes.new("ShaderNodeTexNoise")
        n_fine.inputs["Scale"].default_value = 185.0
        n_fine.inputs["Detail"].default_value = 8.0
        n_fine.inputs["Roughness"].default_value = 0.72
        nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])

        # Subtle vertical corrugated flute ribs
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"
        wave.bands_direction = "X"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = 46.0
        wave.inputs["Distortion"].default_value = 0.35
        wave.inputs["Detail"].default_value = 2.0
        nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])

        # Combine tonal mottle + slight flute tint
        tone_fac = nt.nodes.new("ShaderNodeMath")
        tone_fac.operation = "MULTIPLY_ADD"
        nt.links.new(n_broad.outputs["Fac"], tone_fac.inputs[0])
        tone_fac.inputs[1].default_value = 0.80
        nt.links.new(wave.outputs["Fac"], tone_fac.inputs[2])  # will rescale below
        tone_map = nt.nodes.new("ShaderNodeMapRange")
        tone_map.inputs["From Min"].default_value, tone_map.inputs["From Max"].default_value = 0.25, 1.45
        nt.links.new(tone_fac.outputs[0], tone_map.inputs["Value"])

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        nt.links.new(tone_map.outputs["Result"], next(i for i in mix_col.inputs if i.name == "Factor" and i.type == "VALUE"))
        rgba_in = [i for i in mix_col.inputs if i.type == "RGBA"]
        rgba_in[0].default_value = col_a
        rgba_in[1].default_value = col_b
        base_col = next(o for o in mix_col.outputs if o.type == "RGBA")

        # Crease AO + subtle bottom-edge wear darkening
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.only_local = True
        ao.inputs["Distance"].default_value = ao_dist

        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        z_wear = nt.nodes.new("ShaderNodeMapRange")
        z_wear.inputs["From Min"].default_value, z_wear.inputs["From Max"].default_value = 0.0, 0.032
        z_wear.inputs["To Min"].default_value, z_wear.inputs["To Max"].default_value = 0.84, 1.0
        nt.links.new(sep.outputs["Z"], z_wear.inputs["Value"])

        ao_map = nt.nodes.new("ShaderNodeMapRange")
        ao_map.inputs["From Min"].default_value, ao_map.inputs["From Max"].default_value = 0.0, 1.0
        ao_map.inputs["To Min"].default_value, ao_map.inputs["To Max"].default_value = 0.68, 1.0
        nt.links.new(ao.outputs["AO"], ao_map.inputs["Value"])

        wear_mul = nt.nodes.new("ShaderNodeMath")
        wear_mul.operation = "MULTIPLY"
        nt.links.new(ao_map.outputs["Result"], wear_mul.inputs[0])
        nt.links.new(z_wear.outputs["Result"], wear_mul.inputs[1])

        shade_col = nt.nodes.new("ShaderNodeMix")
        shade_col.data_type, shade_col.blend_type = "RGBA", "MULTIPLY"
        next(i for i in shade_col.inputs if i.name == "Factor" and i.type == "VALUE").default_value = 1.0
        s_in = [i for i in shade_col.inputs if i.type == "RGBA"]
        nt.links.new(base_col, s_in[0])
        nt.links.new(wear_mul.outputs[0], s_in[1])
        nt.links.new(next(o for o in shade_col.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])

        # Matte paper roughness modulated slightly by fiber noise
        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.inputs["From Min"].default_value, r_map.inputs["From Max"].default_value = 0.25, 0.75
        r_map.inputs["To Min"].default_value, r_map.inputs["To Max"].default_value = rough_mid - 0.05, rough_mid + 0.06
        nt.links.new(n_fine.outputs["Fac"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

        # Bump: subtle corrugated ridges + fine kraft fibers
        bump_h = nt.nodes.new("ShaderNodeMath")
        bump_h.operation = "MULTIPLY_ADD"
        nt.links.new(wave.outputs["Fac"], bump_h.inputs[0])
        bump_h.inputs[1].default_value = 0.38
        nt.links.new(n_fine.outputs["Fac"], bump_h.inputs[2])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_str
        bump.inputs["Distance"].default_value = 0.0012
        nt.links.new(bump_h.outputs[0], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return mat

    outer = _kraft("box_outer", (0.245, 0.148, 0.070, 1.0), (0.345, 0.218, 0.108, 1.0), 0.82, 0.16, 0.050)
    inner = _kraft("box_inner", (0.125, 0.072, 0.034, 1.0), (0.175, 0.105, 0.050, 1.0), 0.86, 0.14, 0.075)
    edge = _kraft("box_edge", (0.155, 0.090, 0.042, 1.0), (0.215, 0.128, 0.060, 1.0), 0.90, 0.26, 0.035)
    tape = make_simple_material("box_tape", (0.375, 0.260, 0.138, 1.0), rough=0.42)
    tape_bsdf = tape.node_tree.nodes["Principled BSDF"]
    if "Specular IOR Level" in tape_bsdf.inputs:
        tape_bsdf.inputs["Specular IOR Level"].default_value = 0.45
    return outer, inner, edge, tape


BOX_LEN = 0.440
BOX_WID = 0.330
BOX_H = 0.282
BOX_WALL = 0.005


def _build_cardboard_box() -> bpy.types.Object:
    """Open-top corrugated cardboard box with 4 asymmetric folded flaps; origin at bottom-center (z=0)."""
    mats = make_cardboard_materials()
    hx, hy, H, T = BOX_LEN * 0.5, BOX_WID * 0.5, BOX_H, BOX_WALL
    ix, iy = hx - T, hy - T

    bm = bmesh.new()

    def _add_face(verts, mat_idx):
        f = bm.faces.new(verts)
        f.material_index = mat_idx
        f.smooth = False
        return f

    # 16-vertex watertight shell: z=0 bottom face, z=T inner floor, z=H top rim (zero overlapping faces)
    vo_b = [bm.verts.new(c) for c in ((-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0))]
    vo_t = [bm.verts.new(c) for c in ((-hx, -hy, H), (hx, -hy, H), (hx, hy, H), (-hx, hy, H))]
    vi_b = [bm.verts.new(c) for c in ((-ix, -iy, T), (ix, -iy, T), (ix, iy, T), (-ix, iy, T))]
    vi_t = [bm.verts.new(c) for c in ((-ix, -iy, H), (ix, -iy, H), (ix, iy, H), (-ix, iy, H))]

    _add_face((vo_b[3], vo_b[2], vo_b[1], vo_b[0]), 0)  # bottom outer (-Z)
    _add_face((vi_b[0], vi_b[1], vi_b[2], vi_b[3]), 1)  # floor inner (+Z)
    for k in range(4):
        kn = (k + 1) % 4
        _add_face((vo_b[k], vo_b[kn], vo_t[kn], vo_t[k]), 0)   # outer wall
        _add_face((vi_b[kn], vi_b[k], vi_t[k], vi_t[kn]), 1)   # inner wall
        _add_face((vo_t[k], vo_t[kn], vi_t[kn], vi_t[k]), 2)   # top cut rim

    # 4 distinct solid flaps hinged cleanly around the outer top rim (subtle asymmetry & organic bow)
    flap_specs = (
        # outward_dir, span_dir, half_w, r0, flap_len, fold_deg, bow_m, twist_deg
        ((1.0, 0.0), (0.0, 1.0), hy - 0.004, hx, 0.095, 155.0, 0.003, 2.5),    # +X front
        ((-1.0, 0.0), (0.0, -1.0), hy - 0.004, hx, 0.095, 158.0, 0.002, -2.0),  # -X hop entry/exit
        ((0.0, 1.0), (-1.0, 0.0), hx - 0.004, hy, 0.102, 158.0, 0.003, -2.5),  # +Y far side
        ((0.0, -1.0), (1.0, 0.0), hx - 0.004, hy, 0.102, 153.0, 0.004, 3.0),   # -Y near side
    )
    for out_d, span_d, half_w, r0, flen, fold_deg, bow_m, twist_deg in flap_specs:
        ox, oy = out_d
        sx, sy = span_d
        fold_rad = math.radians(fold_deg)
        twist_rad = math.radians(twist_deg)
        # Profile points (r, z, is_inner_corner): 3 crease arc steps + 3 lengthwise panel steps
        rings = []
        crease_angs = (0.0, 0.5 * fold_rad, fold_rad)
        for idx, a in enumerate(crease_angs):
            r_out = r0 + 0.0004 * idx
            z_out = H + 0.0002
            r_in = r0 - T * math.cos(a)
            z_in = H + T * math.sin(a)
            rings.append((r_out, z_out, r_in, z_in))
        ux, uz = math.sin(fold_rad), math.cos(fold_rad)
        nx_in, nz_in = -math.cos(fold_rad), math.sin(fold_rad)
        for frac in (0.33, 0.67, 1.0):
            s_len = flen * frac
            bow = bow_m * math.sin(math.pi * frac)
            r_out = r0 + 0.0008 + ux * s_len + nx_in * bow
            z_out = H + 0.0002 + uz * s_len + nz_in * bow
            r_in = r_out + nx_in * T
            z_in = z_out + nz_in * T
            rings.append((r_out, z_out, r_in, z_in))

        # Build left & right span strips along the flap so subtle corner twist reads naturally
        cols = (-1.0, 1.0)
        grid = []  # [ring_idx][col_idx] = (v_out, v_in)
        for r_idx, (ro, zo, ri, zi) in enumerate(rings):
            row = []
            tw = twist_rad * max(0.0, (r_idx - 2) / 3.0)
            for c_sgn in cols:
                w = c_sgn * half_w
                dz_tw = c_sgn * half_w * math.sin(tw) * 0.45
                vo = bm.verts.new((ox * ro + sx * w, oy * ro + sy * w, zo + dz_tw))
                vi = bm.verts.new((ox * ri + sx * w, oy * ri + sy * w, zi + dz_tw))
                row.append((vo, vi))
            grid.append(row)

        for r_idx in range(len(rings) - 1):
            vo00, vi00 = grid[r_idx][0]
            vo01, vi01 = grid[r_idx][1]
            vo10, vi10 = grid[r_idx + 1][0]
            vo11, vi11 = grid[r_idx + 1][1]
            _add_face((vo00, vo10, vo11, vo01), 0)  # outer / underside
            _add_face((vi01, vi11, vi10, vi00), 1)  # inner / top face
            _add_face((vo00, vi00, vi10, vo10), 2)  # side cut edge
            _add_face((vi01, vo01, vo11, vi11), 2)  # opposite cut edge
        # Root & tip cut edges
        _add_face((grid[0][1][0], grid[0][0][0], grid[0][0][1], grid[0][1][1]), 2)
        _add_face((grid[-1][0][0], grid[-1][1][0], grid[-1][1][1], grid[-1][0][1]), 2)

    # Subtle kraft packing-tape strips on front (+X) and near (-Y) walls
    tape_specs = (
        ((hx, hx + 0.0005), (-0.017, 0.017), (0.004, 0.145), "X"),
        ((-0.017, 0.017), (-hy - 0.0005, -hy), (0.004, 0.135), "Y"),
    )
    for (x0, x1), (y0, y1), (z0, z1), axis in tape_specs:
        tv = [
            bm.verts.new((x0, y0, z0)), bm.verts.new((x1, y0, z0)),
            bm.verts.new((x1, y1, z0)), bm.verts.new((x0, y1, z0)),
            bm.verts.new((x0, y0, z1)), bm.verts.new((x1, y0, z1)),
            bm.verts.new((x1, y1, z1)), bm.verts.new((x0, y1, z1)),
        ]
        for fverts in (
            (tv[0], tv[1], tv[5], tv[4]),
            (tv[1], tv[2], tv[6], tv[5]),
            (tv[2], tv[3], tv[7], tv[6]),
            (tv[3], tv[0], tv[4], tv[7]),
            (tv[4], tv[5], tv[6], tv[7]),
            (tv[3], tv[2], tv[1], tv[0]),
        ):
            _add_face(fverts, 3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("box")
    bm.to_mesh(me)
    bm.free()

    for m in mats:
        me.materials.append(m)
    me.update()

    ob = bpy.data.objects.new("box", me)
    ob.rotation_mode = "XYZ"
    bpy.context.scene.collection.objects.link(ob)
    return ob


def build_props() -> dict:
    props = {}
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.032)
    yarn = bpy.context.active_object
    yarn.name = "yarn"
    tex = yarn.modifiers.new("wobble", "DISPLACE")
    t = bpy.data.textures.new("yarn_tex", "STUCCI")
    t.noise_scale = 0.08
    tex.texture = t
    tex.strength = 0.004
    yarn.data.materials.append(make_simple_material("yarn", (0.45, 0.03, 0.03, 1), rough=0.9))
    for p in yarn.data.polygons:
        p.use_smooth = True
    props["yarn"] = yarn

    fore = [(0.002, 0.0), (0.016, 0.009), (0.023, 0.022), (0.018, 0.032), (0.004, 0.027)]
    hind = [(0.002, 0.0), (0.002, 0.024), (-0.009, 0.027), (-0.019, 0.018), (-0.013, 0.004)]
    body = [(0.014, 0.0015), (-0.014, 0.0015), (-0.014, -0.0015), (0.014, -0.0015)]
    verts = [(x, y * side, 0.0) for wing in (fore, hind) for side in (1, -1) for x, y in wing] + [(x, y, 0.0015) for x, y in body]
    faces = [tuple(range(k, k + 5)) for k in (0, 5, 10, 15)] + [(20, 21, 22, 23)]
    bf = add_mesh_obj("butterfly", verts, faces, None)
    for name, rgb, polys in (("wing_gold", (1.0, 0.42, 0.01, 1), (0, 1)), ("wing_sky", (0.06, 0.34, 1.0, 1), (2, 3)), ("bug_body", (0.02, 0.015, 0.01, 1), (4,))):
        mat = make_simple_material(name, rgb, rough=0.6)
        if polys != (4,):  # lit from within, or the colours turn grey at sprite size
            bsdf = mat.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Emission Color"].default_value = rgb
            bsdf.inputs["Emission Strength"].default_value = 0.8
        bf.data.materials.append(mat)
        for k in polys:
            bf.data.polygons[k].material_index = len(bf.data.materials) - 1
            bf.data.polygons[k].use_smooth = False
    props["butterfly"] = bf

    bpy.ops.mesh.primitive_torus_add(major_radius=0.042, minor_radius=0.0046)
    halo = bpy.context.active_object
    halo.name = "halo"
    hm = make_simple_material("halo", (1.0, 0.82, 0.35, 1), rough=0.2, metallic=1.0)
    b = hm.node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (1.0, 0.62, 0.08, 1)
    b.inputs["Emission Strength"].default_value = 3.2
    halo.data.materials.append(hm)
    props["halo"] = halo
    props["box"] = _build_cardboard_box()
    for ob in props.values():
        ob.hide_render = True
    return props


# ---------------------------------------------------------------------------
# Scene & Camera
# ---------------------------------------------------------------------------

def setup_render(res: int = 512, samples: int = 64) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "HIP"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "HIP"
        sc.cycles.device = "GPU"
    except Exception:
        sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "AgX"
    looks = [i.identifier for i in sc.view_settings.bl_rna.properties["look"].enum_items]
    sc.view_settings.look = "AgX - Medium High Contrast" if "AgX - Medium High Contrast" in looks else "None"

    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.44, 0.48, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.32
    sc.world = world

    def area(name, loc, energy, size, color, target_pt=(-0.04, 0.0, 0.22)):
        lt = bpy.data.lights.new(name, "AREA")
        lt.energy = energy
        lt.size = size
        lt.color = color
        ob = bpy.data.objects.new(name, lt)
        ob.location = loc
        sc.collection.objects.link(ob)
        d = Vector(target_pt) - Vector(loc)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return ob

    area("key", (0.9, -1.1, 1.2), 32.0, 1.2, (1.0, 0.94, 0.86))
    # Faint on purpose: any stronger, the fur edge glows and the small sprite gets a white outline on dark wallpapers
    area("rim", (-0.7, 0.9, 0.95), 3.0, 1.4, (1.0, 0.90, 0.78))
    area("fill", (-0.3, -1.4, 0.25), 6.0, 1.5, (0.82, 0.88, 1.0))
    # Head coat only: keeps the key light from drawing a hard shadow edge down the face
    fill = area("face_fill", (1.3, 0.75, 0.55), 6.5, 1.8, (1.0, 0.96, 0.92))
    fill.light_linking.receiver_collection = bpy.data.collections.new("face_fill_receivers")
    area("catchlight", (0.55, -1.25, 0.72), 14.0, 0.35, (1.0, 0.98, 0.95), tuple(A.E0))
    # Crisp catchlight on the corneas only: light linking keeps it off the fur
    glint = area("eye_glint", (1.30, -0.55, 0.95), 60.0, 0.16, (1.0, 1.0, 1.0), tuple(A.E0))
    glint.light_linking.receiver_collection = bpy.data.collections.new("eye_glint_receivers")

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "ground"
    ground.is_shadow_catcher = True

    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = A.ORTHO_SCALE
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    place_camera(38.0)


def place_camera(az_deg: float, el_deg: float | None = None) -> None:
    """Orbit the ortho camera; ground z=0 sits at 95% of frame height (app GROUND_Y_RATIO).

    Level by default: any tilt puts the far paws a few pixels above the near ones, and the cat floats."""
    if el_deg is None:
        el_deg = float(os.environ.get("CAT_EL", "0.0"))
    cam = bpy.context.scene.camera
    az, el = math.radians(az_deg), math.radians(el_deg)
    to_cam = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    rot = (-to_cam).to_track_quat("-Z", "Y")
    up = rot @ Vector((0, 1, 0))
    target = Vector((-0.07, 0.0, 0.0)) + up * (0.45 * cam.data.ortho_scale)
    cam.location = target + to_cam * 3.0
    cam.rotation_euler = rot.to_euler()


def build_cat(rigged: bool = True) -> dict:
    """Build unified anatomical cat skin, eyes, whiskers, accessories, rig, and optionally hair curves."""
    t0 = time.time()
    skin = SDF.build_unified_cat_mesh()
    paint_skin_attributes(skin)

    if CLAY:
        skin_mat = make_simple_material("clay", (0.45, 0.43, 0.41, 1), rough=0.52)
    else:
        skin_mat = make_skin_material()
    skin.data.materials.append(skin_mat)

    parts = {
        "skin": skin,
        "eyes": build_eyes(make_eye_material(clay=CLAY), None if CLAY else make_cornea_material()),
        "lids": build_lids(make_lid_material()),
        "mouth": build_mouth(make_mouth_material()),
        "whiskers": build_whiskers(make_simple_material("whisker", (0.92, 0.90, 0.86, 1), rough=0.25), skin),
        "cross": build_crucifix(make_simple_material("silver", (0.92, 0.93, 0.95, 1), rough=0.12, metallic=1.0)),
        "props": build_props(),
    }

    if rigged:
        import rig as R

        parts["rig"] = R.build_rig(parts)
        print(f"[cat3d] rig {time.time() - t0:.1f}s", flush=True)

    if CLAY or os.environ.get("CAT_NOFUR"):
        return parts

    # Directional groomed Blender 5.3 curves fur
    import cat_fur as F

    parts["fur"] = F.build_fur(skin)
    for lid in parts["lids"]:
        link_lamp(lid, "face_fill")
    for ob in parts["fur"]:
        if ob.name.endswith("_head") or ob.name.startswith(("cat_ear", "cat_lynx")):
            link_lamp(ob, "face_fill")
    print(f"[cat3d] fur built {time.time() - t0:.1f}s", flush=True)
    return parts


def render_poses(parts: dict, jobs: Iterable[tuple[str, dict]]) -> None:
    import rig as R

    sc = bpy.context.scene
    views = [float(v) for v in os.environ.get("CAT_VIEWS", "").split(",") if v]
    if views:
        jobs = [(p.replace(".png", f"_{int(round(v)):+04d}.png".replace("+", "")), pose, v) for p, pose in jobs for v in views]
    else:
        jobs = ((p, pose, None) for p, pose in jobs)  # lazy: other processes may render some of them meanwhile

    for ob in parts.get("fur", []):
        ob.hide_viewport = True  # still renders; spares a second fur evaluation per frame for a viewport nobody sees

    for path, pose, view in jobs:
        if view is not None:
            place_camera(view)
        R.apply_pose(parts["rig"], parts, pose)
        if float(os.environ.get("CAT_EL", "0.0")) == 0.0:
            # Seen edge-on the floor shows no shadow, but its bounce light must not switch off for a cat in the air
            bpy.data.objects["ground"].hide_render = False
        if os.environ.get("CAT_FACE"):
            bpy.context.view_layer.update()
            from bpy_extras.object_utils import world_to_camera_view

            rig = parts["rig"]
            hb = rig.pose.bones["head"]
            posed = rig.matrix_world @ hb.matrix @ hb.bone.matrix_local.inverted()
            cam = sc.camera
            cam.data.ortho_scale = 0.21
            to_cam = (cam.matrix_world.to_quaternion() @ Vector((0, 0, 1))).normalized()
            cam.location = posed @ (A.E0 + Vector((-0.014, 0, 0.015))) + to_cam * 2.0
            bpy.context.view_layer.update()
            res = sc.render.resolution_x
            marks = {
                "eyeL": Vector((A.EYE_L.x, A.EYE_L.y, A.EYE_L.z)) + A.eye_gaze(1) * A.EYE_R,
                "eyeR": Vector((A.EYE_L.x, -A.EYE_L.y, A.EYE_L.z)) + A.eye_gaze(-1) * A.EYE_R,
                "nose": A.NOSE,
                "E0": A.E0,
                "crown": A.E0 + Vector((-0.018, 0.0, 0.038)) * A.HEAD_UNIT_SCALE,
                "chin": A.CHIN_POS,
            }
            with open(path.replace(".png", ".json"), "w") as fh:
                json.dump(
                    {
                        k: (
                            world_to_camera_view(sc, cam, posed @ p).x * res,
                            (1.0 - world_to_camera_view(sc, cam, posed @ p).y) * res,
                        )
                        for k, p in marks.items()
                    },
                    fh,
                )
        sc.render.filepath = path
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[cat3d] wrote {path} in {time.time() - t:.1f}s", flush=True)


def main(argv: list[str]) -> None:
    """Modes: still OUT | face OUT | poses OUTDIR name,name | anims OUTDIR [name,...] ; then [res] [samples]."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mode = argv[0] if argv else "still"
    nums = [int(a) for a in argv[1:] if a.isdigit()]
    setup_render(nums[0] if nums else 512, nums[1] if len(nums) > 1 else 64)
    parts = build_cat(rigged=mode in ("poses", "anims"))
    if mode == "face":
        cam = bpy.context.scene.camera
        cam.data.ortho_scale = 0.22
        d = Vector((0.75, -0.6, 0.08)).normalized()
        cam.location = A.HEAD + d * 2.0
        cam.rotation_euler = (A.HEAD - cam.location).to_track_quat("-Z", "Y").to_euler()
        mode = "still"
    if mode == "still":
        bpy.context.scene.render.filepath = argv[1]
        bpy.ops.render.render(write_still=True)
    elif mode == "save":
        bpy.ops.wm.save_as_mainfile(filepath=argv[1])
    elif mode in ("poses", "anims"):
        import anims

        outdir = argv[1]
        names = argv[2].split(",") if len(argv) > 2 and not argv[2].isdigit() else None
        jobs = anims.jobs(outdir, names, mode == "poses")
        render_poses(parts, jobs)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
