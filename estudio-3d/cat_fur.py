"""Groomed directional Maine Coon fur using Blender 5.3 `bpy.data.hair_curves`.

Architecture:
- Samples area-weighted root positions directly on `cat_skin` quads (`surface_uv` exact bilinear lookup)
- Generates two curve systems:
  1. `cat_undercoat`: dense short downy coat (coverage + root volume)
  2. `cat_guard_fur`: long guard locks that converge to a point, laid out region by region:
     mane, bib, belly fringe, hind britches, and flowing tail plume
  3. Extra fine, dense passes of both on the head only, plus `cat_ear_furnishings` and `cat_lynx_tips`
- Binds both curve objects to `cat_skin` via `GeometryNodeDeformCurvesOnSurface`
  (`surface_uv` + `rest_position`), deforming cleanly with the rig across all poses.
"""

from __future__ import annotations

import math
import time

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import cat_anatomy as A
import cat_sdf as SDF
import cat3d as C3


def _smooth(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-8)


# ---------------------------------------------------------------------------
# Mesh Quad Sampler & Exact `surface_uv` Lookup
# ---------------------------------------------------------------------------

def _extract_mesh_arrays(skin_ob: bpy.types.Object):
    """Extract vertex coords, smooth vertex normals, quad vertex indices (Q,4), quad UV corners (Q,4,2), areas, normals."""
    me = skin_ob.data
    n_v = len(me.vertices)
    n_f = len(me.polygons)

    v_co = np.empty(n_v * 3, dtype=np.float64)
    me.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape(-1, 3)

    v_nrm = np.empty(n_v * 3, dtype=np.float64)
    me.vertices.foreach_get("normal", v_nrm)
    v_nrm = v_nrm.reshape(-1, 3)

    loop_verts = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)

    uv_all = np.empty(len(me.loops) * 2, dtype=np.float64)
    me.uv_layers["surface_uv"].data.foreach_get("uv", uv_all)
    uv_all = uv_all.reshape(-1, 2)

    loop_starts = np.empty(n_f, dtype=np.int32)
    loop_totals = np.empty(n_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", loop_starts)
    me.polygons.foreach_get("loop_total", loop_totals)

    # All Surface Nets faces are quads (fallback gracefully if any non-quad exists)
    quad_mask = loop_totals == 4
    q_starts = loop_starts[quad_mask]
    q_lidx = q_starts[:, None] + np.arange(4)[None, :]
    q_vi = loop_verts[q_lidx]                  # (Q, 4)
    q_pts = v_co[q_vi]                         # (Q, 4, 3)
    q_uvs = uv_all[q_lidx]                     # (Q, 4, 2)

    # Quad normal and area from diagonals (v2-v0) x (v3-v1)
    d1 = q_pts[:, 2] - q_pts[:, 0]
    d2 = q_pts[:, 3] - q_pts[:, 1]
    cross = np.cross(d1, d2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(2.0 * areas[:, None], 1e-10)
    return v_co, v_nrm, q_vi, q_pts, q_uvs, areas, normals, np.nonzero(quad_mask)[0]


def _quad_pos_uv(q_pts: np.ndarray, q_uvs: np.ndarray, f_idx: np.ndarray, s: np.ndarray, t: np.ndarray):
    """Evaluate bilinear positions and `surface_uv` inside quad indices `f_idx`."""
    w0 = ((1.0 - s) * (1.0 - t))[:, None]
    w1 = (s * (1.0 - t))[:, None]
    w2 = (s * t)[:, None]
    w3 = ((1.0 - s) * t)[:, None]
    pts = w0 * q_pts[f_idx, 0] + w1 * q_pts[f_idx, 1] + w2 * q_pts[f_idx, 2] + w3 * q_pts[f_idx, 3]
    uvs = w0 * q_uvs[f_idx, 0] + w1 * q_uvs[f_idx, 1] + w2 * q_uvs[f_idx, 2] + w3 * q_uvs[f_idx, 3]
    return pts, uvs


def _snap_points_to_uv(
    pts: np.ndarray,
    bvh: BVHTree,
    q_pts: np.ndarray,
    q_uvs: np.ndarray,
    poly_to_q: dict[int, int],
    fallback_fi: np.ndarray,
    fallback_uvs: np.ndarray,
    fallback_nrm: np.ndarray,
):
    """Snap jittered 3D root offsets onto cat_skin via BVHTree and compute exact surface_uv."""
    n = len(pts)
    out_pts = np.empty((n, 3), dtype=np.float64)
    out_nrm = np.empty((n, 3), dtype=np.float64)
    out_uv = np.empty((n, 2), dtype=np.float64)
    find = bvh.find_nearest

    for i in range(n):
        loc, nrm, idx, _dist = find(tuple(pts[i]))
        qi = poly_to_q.get(idx, -1) if idx is not None else -1
        if qi < 0:
            out_pts[i] = pts[i]
            out_uv[i] = fallback_uvs[i]
            out_nrm[i] = fallback_nrm[i]
            continue
        p0, p1, _, p3 = q_pts[qi]
        u0 = p1 - p0
        v0 = p3 - p0
        rel = np.array(loc, dtype=np.float64) - p0
        u_len2 = max(float(np.dot(u0, u0)), 1e-12)
        v_len2 = max(float(np.dot(v0, v0)), 1e-12)
        s = float(np.clip(np.dot(rel, u0) / u_len2, 0.05, 0.95))
        t = float(np.clip(np.dot(rel, v0) / v_len2, 0.05, 0.95))
        w0 = (1.0 - s) * (1.0 - t)
        w1 = s * (1.0 - t)
        w2 = s * t
        w3 = (1.0 - s) * t
        out_pts[i] = loc
        out_nrm[i] = nrm
        out_uv[i] = w0 * q_uvs[qi, 0] + w1 * q_uvs[qi, 1] + w2 * q_uvs[qi, 2] + w3 * q_uvs[qi, 3]
    return out_pts, out_nrm, out_uv


# ---------------------------------------------------------------------------
# Anatomical Fur Length, Density Mask, Tangent Flow & Gravity Field
# ---------------------------------------------------------------------------

def _fur_fields(pts: np.ndarray, nrms: np.ndarray):
    """Compute keep_mask, guard_len, under_len, comb_dir, gravity, clump_amt, rgba, cream, radius_scale."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ay = np.abs(y)
    sy = np.where(y >= 0.0, 1.0, -1.0)

    rgba, bare_mask, _dark, cream, _inner = C3.coat_pattern_at_pts(pts)

    # Exclude paw ground soles and inside-eye geometry
    paw_sole = (z < 0.0035) & (nrms[:, 2] < -0.35)

    # Head-local coordinates
    qx = x - A.E0.x
    qz = z - A.E0.z
    sc = A.HEAD_UNIT_SCALE
    head_w = C3.head_weight(x, z)
    in_head = head_w > 0.0
    # Eye avoidance coordinates (deflect facial hair cleanly away from eye openings!)
    p_sym = np.column_stack((x, ay, z))
    fwd_e, _eu, _ev, dist_e, _us, e_norm, _hw, _hh = SDF.eval_eye_aperture_norm(p_sym)
    inside_eye_opening = (fwd_e > 0.0) & (dist_e < A.EYE_R + 0.0075 * sc) & (e_norm < 1.13)

    # Ears: the concha and the apex stay free of coat; `_build_ear_tufts` grows their own hair
    _u, ear_ev, _ew, ear_vt, _uc, _hi, _ho, ear_u_rel, _cup, ear_ew_rel = SDF.ear_local_coords(p_sym)
    ear_v = ear_ev / SDF._EAR_TIP_V
    on_ear = in_head & SDF.on_ear_mask(p_sym, 0.008)
    faces_front = np.column_stack((nrms[:, 0], nrms[:, 1] * sy, nrms[:, 2])) @ SDF._EAR_N
    concha = on_ear & ((faces_front > 0.18) | (ear_ew_rel > 0.0005)) & (ear_v > 0.06) & (np.abs(ear_u_rel) < 0.88)

    keep = (~bare_mask) & (~paw_sole) & (~inside_eye_opening) & (~concha) & ~(on_ear & (ear_v >= 0.96))
    r_scale = np.ones(len(pts), dtype=np.float64)

    # --- Body coat, region by region (lengths and lie measured on standing Maine Coons) ---
    n = len(pts)
    S, nx = _smooth, nrms[:, 0]
    length, under_len, lift, grav, clump = (np.empty(n) for _ in range(5))
    flow = np.empty((n, 3))

    def region(w, ln, lie, li, gr, cl, under):
        """Blend a region over what is already there; `lie` is (x, outward, z)."""
        for arr, val in ((length, ln), (lift, li), (grav, gr), (clump, cl), (under_len, under)):
            arr[:] = arr * (1.0 - w) + val * w
        f = np.column_stack([np.broadcast_to(c, n) for c in (lie[0], lie[1] * sy, lie[2])])
        flow[:] = flow * (1.0 - w[:, None]) + f * w[:, None]

    for arr in (length, under_len, lift, grav, clump, flow):
        arr[:] = 0.0
    drape = S(0.285, 0.195, z)  # combed back along the spine, hanging at the lower flank
    region(np.ones(n), 0.032 + 0.016 * drape, (-0.95 + 0.72 * drape, 0.08, -0.25 - 0.72 * drape), 0.14, 0.35, 0.70, 0.014)
    region(S(0.272, 0.294, z), 0.027 + 0.007 * S(0.12, -0.20, x), (-0.97, 0.05, -0.22), 0.07, 0.10, 0.45, 0.012)
    region(S(0.03, 0.07, x) * S(0.18, 0.21, z) * 0.8, 0.027, (-0.75, 0.05, -0.65), 0.10, 0.20, 0.55, 0.011)
    region(S(-0.14, -0.19, x) * S(0.19, 0.23, z), 0.041, (-0.80, 0.12, -0.60), 0.16, 0.30, 0.65, 0.015)
    legs = S(0.158, 0.136, z) * S(-0.236, -0.232, x)
    region(legs, 0.0175 + 0.013 * S(0.070, 0.140, z), (-0.25, 0.06, -0.96), 0.27, 0.10, 0.50, 0.009)
    region(legs * S(0.092, 0.115, z) * S(-0.05, -0.40, nx) * S(0.03, 0.06, x), 0.031, (-0.55, 0.10, -0.83), 0.22, 0.50, 0.75, 0.010)
    belly = S(0.205, 0.185, z) * S(-0.135, -0.105, x) * S(0.135, 0.105, x) * (1.0 - legs) * (1.0 - C3.limb_side(x, ay))
    region(belly, 0.056, (-0.15, 0.10, -0.98), 0.20, 0.60, 0.80, 0.016)
    region(belly * S(0.026, 0.012, ay), 0.038, (-0.45, 0.05, -0.89), 0.12, 0.45, 0.70, 0.014)
    region(S(-0.145, -0.180, x) * S(0.098, 0.130, z) * S(0.255, 0.225, z) * S(-0.05, -0.40, nx), 0.058, (-0.62, 0.15, -0.77), 0.42, 0.50, 0.80, 0.018)
    region(S(-0.150, -0.190, x) * S(0.052, 0.066, z) * S(0.112, 0.095, z) * S(-0.10, -0.50, nx), 0.019, (-0.35, 0.06, -0.93), 0.15, 0.50, 0.65, 0.010)

    # Mane: nape -> broad arched side ruff -> lateral bib (zero neck/shoulder pinch, zero bristle frizz)
    region(S(0.105, 0.145, x) * S(0.280, 0.300, z), 0.045, (-0.78, 0.26, -0.57), 0.22, 0.28, 0.68, 0.017)
    region(S(0.105, 0.148, x) * S(0.175, 0.220, z) * S(0.322, 0.292, z), 0.072, (-0.20, 0.44, -0.87), 0.35, 0.62, 0.82, 0.024)
    region(S(0.135, 0.165, x) * S(0.162, 0.188, z) * S(0.276, 0.248, z) * S(0.062, 0.038, ay), 0.068, (0.12, 0.34, -0.93), 0.30, 0.58, 0.84, 0.022)
    # Parted around the crucifix, so no lock falls across it
    cross = S(0.032, 0.017, ay) * S(0.155, 0.175, x) * S(0.278, 0.256, z)
    region(cross * S(0.212, 0.228, z), 0.018, (0.0, 0.90, -0.44), 0.04, 0.10, 0.55, 0.011)
    region(cross * S(0.155, 0.175, z) * S(0.226, 0.212, z), 0.011, (0.0, 0.48, -0.88), 0.03, 0.10, 0.55, 0.009)

    # Paws: toe tufts forward
    paw = S(0.030, 0.020, z)
    region(paw, 0.0095, (0.20, 0.12, -0.60), 0.12, 0.10, 0.45, 0.007)
    region(paw * S(0.15, 0.50, nx), 0.0125, (0.85, 0.12, -0.35), 0.15, 0.10, 0.60, 0.007)

    # Tail plume, combed along the local tail line; longest on the underside, feathered tapered dark tip
    tail_p = np.array(A.TAIL)
    tx = -x
    seg = np.clip(np.searchsorted(-tail_p[:, 0], tx) - 1, 0, len(tail_p) - 2)
    tan = _normalize(tail_p[seg + 1] - tail_p[seg])
    tail = S(0.236, 0.252, tx)
    tip_t = S(0.40, 0.515, tx)  # distal 11.5 cm taper to soft paintbrush tip
    out = (0.30 + 0.16 * S(0.28, 0.36, tx)) * (1.0 - 0.92 * tip_t)
    t_len = (
        0.044
        + 0.018 * S(0.27, 0.36, tx) * (1.0 - 0.55 * tip_t)
        - 0.016 * tip_t
        + 0.014 * S(0.2, -0.8, nrms[:, 2]) * S(0.28, 0.34, tx) * (1.0 - 0.78 * tip_t)
    )
    t_lift = 0.30 - 0.24 * S(0.38, 0.49, tx)
    t_grav = 0.26 - 0.06 * tip_t
    t_clump = 0.62 + 0.26 * S(0.39, 0.50, tx)
    t_under = 0.020 - 0.011 * tip_t
    region(tail, t_len, (tan[:, 0] + out * nx, out * np.abs(nrms[:, 1]), tan[:, 2] + out * nrms[:, 2]), t_lift, t_grav, t_clump, t_under)

    # Colour streaks: each body hair takes its colour from a spot along its own lie
    rng = np.random.default_rng(3)
    body = np.nonzero(head_w < 1.0)[0]
    far = 0.16 + 0.14 * S(0.11, 0.16, x[body]) * S(0.20, 0.24, z[body])  # longer on the neck, where cheek, nape and mane mix
    spot = pts[body] + _normalize(flow[body]) * (rng.normal(0.0, 1.0, len(body)) * far * length[body])[:, None]
    rgba_b, bare_b, _d, cream_b, _i = C3.coat_pattern_at_pts(spot)
    idx = body[~bare_b]
    rgba[idx], cream[idx] = rgba_b[~bare_b], cream_b[~bare_b]

    # --- Head, Face, Cheeks & Ears ---
    if np.any(in_head):
        hqx, hqy, hqz = qx[in_head], ay[in_head], qz[in_head]
        hsy = sy[in_head]
        hpts = pts[in_head]

        # Velvet muzzle and bridge (3-4 mm) -> forehead (8 mm) -> crown (15 mm)
        front = _smooth(-0.022 * sc, 0.020 * sc, hqx)
        face_l = 0.015 - 0.0113 * front
        # Cheek ruff from the outer ear base down to the jaw, joining nape and throat into the collar
        cheek_ruff = _smooth(0.023 * sc, 0.037 * sc, hqy) * _smooth(0.012 * sc, -0.010 * sc, hqx) * _smooth(0.030 * sc, 0.000 * sc, hqz)
        nape_m = _smooth(-0.020 * sc, -0.050 * sc, hqx) * _smooth(0.028 * sc, -0.018 * sc, hqz)
        throat_m = _smooth(-0.032 * sc, -0.044 * sc, hqz) * _smooth(0.010 * sc, -0.012 * sc, hqx)
        face_l = np.maximum.reduce([face_l, (0.052 + 0.020 * _smooth(-0.020 * sc, -0.048 * sc, hqx)) * cheek_ruff, (0.042 + 0.022 * _smooth(0.012, -0.016, hqz)) * nape_m, 0.042 * throat_m])
        velvet = _smooth(1.80, 1.25, e_norm[in_head]) * (fwd_e[in_head] > 0.0) * _smooth(A.EYE_R + 0.022 * sc, A.EYE_R + 0.008 * sc, dist_e[in_head])
        face_l = face_l * (1.0 - velvet) + 0.0032 * velvet

        # Radial sweep away from nose tip
        nose_v = np.array([A.NOSE.x, 0.0, A.NOSE.z])
        rad_f = _normalize(hpts - nose_v[None, :])
        # Blend backward & downward on cheek ruff
        rad_f[:, 0] = rad_f[:, 0] * (1.0 - 0.55 * cheek_ruff) - 0.50 * cheek_ruff
        rad_f[:, 1] += 0.42 * hsy * cheek_ruff
        rad_f[:, 2] = rad_f[:, 2] * (1.0 - 0.60 * cheek_ruff) - 0.70 * cheek_ruff
        # Smooth downward sweep on occiput/nape & under-jaw throat into collar
        blend_neck = np.maximum(nape_m, throat_m)
        back = nape_m * (1.0 - throat_m)  # the nape and the back of the cheeks sweep over the root of the mane
        rad_f[:, 0] = rad_f[:, 0] * (1.0 - 0.65 * blend_neck) - 0.45 * blend_neck - 0.50 * back
        rad_f[:, 1] = rad_f[:, 1] * (1.0 - 0.45 * blend_neck) + 0.20 * hsy * blend_neck
        rad_f[:, 2] = rad_f[:, 2] * (1.0 - 0.72 * blend_neck) - 0.86 * blend_neck + 0.40 * back

        # The neck is narrower than the shoulders: its sides stand out and fall over the root of the mane, closing the crease
        w = head_w[in_head]
        ring = 4.0 * w * (1.0 - w) * _smooth(0.018, 0.034, hqy) * _smooth(0.012, -0.016, hqz)
        face_l = face_l + 0.032 * ring
        rad_f += ring[:, None] * np.column_stack((np.full(len(w), -0.80), 0.50 * hsy, np.full(len(w), 0.25)))

        # Deflect strands smoothly around eyeballs so zero hairs cross eye aperture
        eye_c_side = np.column_stack((
            np.full(in_head.sum(), A.EYE_L.x),
            A.EYE_L.y * hsy,
            np.full(in_head.sum(), A.EYE_L.z),
        ))
        from_eye = hpts - eye_c_side
        d_ey = np.linalg.norm(from_eye, axis=1)
        near_ey = (d_ey < 0.028 * sc) & (hqx > -0.01 * sc)
        if np.any(near_ey):
            away = _normalize(from_eye[near_ey])
            w_away = _smooth(0.028 * sc, 0.014 * sc, d_ey[near_ey])[:, None]
            rad_f[near_ey] = _normalize(rad_f[near_ey] * (1.0 - 0.85 * w_away) + away * (0.85 * w_away))

        long_fur = np.maximum(cheek_ruff, blend_neck)
        for arr, val in (
            (length, face_l),
            (under_len, np.minimum(0.012, face_l * 0.72)),
            (lift, 0.05 + 0.09 * long_fur + 0.07 * cheek_ruff + 0.12 * nape_m + 0.20 * ring),
            (grav, 0.05 + 0.40 * cheek_ruff + 0.20 * nape_m + 0.45 * throat_m),
            (clump, 0.20 + 0.52 * long_fur),  # loose on the face, so pale hairs do not smear the stripes
            # Finer hair toward the nose; full body thickness again at the ruff and behind the crown
            (r_scale, 0.45 + 0.55 * np.maximum(long_fur, _smooth(0.015 * sc, -0.045 * sc, hqx))),
        ):
            arr[in_head] = arr[in_head] * (1.0 - w) + val * w
        flow[in_head] = _normalize(flow[in_head] * (1.0 - w[:, None]) + _normalize(rad_f) * w[:, None])
        # Each hair takes its colour from a spot further along its own lie, so markings feather out in streaks
        # strand by strand instead of ending at an edge (less near the nose, where the marks are small)
        rng = np.random.default_rng(5)
        n_h = int(in_head.sum())
        reach = 1.0 - 0.75 * _smooth(0.004 * sc, 0.026 * sc, hqx)[:, None]
        spot = hpts + reach * (flow[in_head] * rng.normal(0.0, 0.0042, (n_h, 1)) + rng.normal(0.0, 0.0008, (n_h, 3)))
        ear_h = on_ear[in_head]  # ear coat takes the colour of the ear back, never the pink skin inside
        spot[ear_h] = hpts[ear_h] - 0.004 * np.column_stack((np.full(ear_h.sum(), SDF._EAR_N[0]), SDF._EAR_N[1] * hsy[ear_h], np.full(ear_h.sum(), SDF._EAR_N[2])))
        rgba_j, bare_j, _d, cream_j, _i = C3.coat_pattern_at_pts(spot)
        ok = ~bare_j & (rng.random(n_h) < w)  # strand by strand, the ruff mixes both reaches
        idx = np.nonzero(in_head)[0][ok]
        rgba[idx], cream[idx] = rgba_j[ok], cream_j[ok]
        # Ticked (agouti) look: black-tipped hairs scattered among the pale ones
        rng = np.random.default_rng(7)
        tick = np.where(rng.random(n_h) < 0.34, rng.uniform(0.15, 0.45, n_h), rng.uniform(0.95, 1.65, n_h))
        rgba[in_head, :3] *= (1.0 + (tick - 1.0) * front * (1.0 - cream[in_head]))[:, None]

    # Ear backs: plush near the tip, growing long and sweeping back into the nape toward the base
    if np.any(on_ear):
        up = _normalize((0.86 * SDF._EAR_V + 0.16 * SDF._EAR_U)[None, :])[0]
        base = _smooth(0.88, 0.15, ear_v[on_ear]) * _smooth(0.30, -0.25, faces_front[on_ear])
        length[on_ear] = 0.0050 - 0.0018 * ear_vt[on_ear] + 0.0220 * base
        under_len[on_ear] = 0.0032 - 0.0012 * ear_vt[on_ear] + 0.0090 * base
        to_tip = np.column_stack((np.full(on_ear.sum(), up[0]), up[1] * sy[on_ear], np.full(on_ear.sum(), up[2])))
        to_nape = np.column_stack((np.full(on_ear.sum(), -0.86), 0.06 * sy[on_ear], np.full(on_ear.sum(), -0.06)))
        w_base = _smooth(0.0, 0.55, base)[:, None]
        flow[on_ear] = to_tip * (1.0 - w_base) + to_nape * w_base
        lift[on_ear] = 0.04 + 0.18 * base
        grav[on_ear] = 0.03 + 0.15 * base
        clump[on_ear] = 0.30 + 0.10 * base
        r_scale[on_ear] = 0.48 + 0.40 * base

    # Project flow tangent to surface normal and mix with lift
    dot = np.sum(flow * nrms, axis=1, keepdims=True)
    tang = _normalize(flow - dot * nrms)
    # Neighbouring locks drift to the same side: natural partings instead of a combed sheet
    swing = ((1.0 - head_w) * C3._pseudo_noise_3d(pts, 75.0) * (0.14 + 0.22 * S(0.030, 0.050, length)))[:, None]
    swing *= (1.0 - 0.82 * tail * S(0.39, 0.49, tx))[:, None]
    tang = tang * np.cos(swing) + np.cross(nrms, tang) * np.sin(swing)
    comb_dir = _normalize(tang * (1.0 - lift[:, None]) + nrms * lift[:, None])
    # Hemispherical tail apex: comb straight along `tan` instead of radiating perpendicular to dome
    cap_w = tail * S(0.475, 0.518, tx) * S(0.05, 0.55, np.sum(tan * nrms, axis=1))
    if np.any(cap_w > 0.0):
        comb_dir = _normalize(comb_dir * (1.0 - 0.88 * cap_w[:, None]) + tan * (0.88 * cap_w[:, None]))

    return keep, length, under_len, comb_dir, grav, clump, rgba, cream, r_scale


# ---------------------------------------------------------------------------
# Strand Trajectory Synthesis & Blender Curves Object Creation
# ---------------------------------------------------------------------------

def _build_curve_positions(
    roots: np.ndarray,
    comb_dir: np.ndarray,
    lengths: np.ndarray,
    grav: np.ndarray,
    n_pts: int,
    rng: np.random.Generator,
    guide_pos: np.ndarray | None = None,
    clump: np.ndarray | None = None,
    converge: np.ndarray | None = None,
) -> np.ndarray:
    """Compute smooth curved (N, n_pts, 3) hair strand trajectories."""
    n = len(roots)
    ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[None, :, None]  # (1, K, 1)

    # Subtle per-strand angular jitter & organic curl
    jitter = rng.normal(0.0, 0.055, size=(n, 3))
    d = _normalize(comb_dir + jitter)
    curl_wobble = rng.normal(0.0, 0.048, size=(n, 3))

    # Parabolic gravity droop along -Z proportional to strand length
    droop = np.zeros((n, 1, 3), dtype=np.float64)
    droop[:, 0, 2] = -grav * lengths * 0.55

    # Straight + gentle curl + gravity bend
    pts = (
        roots[:, None, :]
        + d[:, None, :] * (lengths[:, None, None] * ts)
        + curl_wobble[:, None, :] * (lengths[:, None, None] * (ts ** 1.6) * 0.35)
        + droop * (ts ** 2)
    )

    # Lock clumping toward parent guide trajectory (maintaining exact root position at t=0!)
    if guide_pos is not None and clump is not None:
        # Offset guide trajectory so it starts near child root while tips converge
        g_delta = guide_pos - guide_pos[:, :1, :]
        g_shifted = pts[:, :1, :] + g_delta
        w_clump = (clump[:, None, None]) * (ts ** 1.15)
        pts = pts * (1.0 - w_clump) + g_shifted * w_clump
        if converge is not None:  # pull the tips together into a pointed lock
            pts = pts - (pts[:, :1, :] - guide_pos[:, :1, :]) * converge[:, None, None] * ts ** 1.3

    return pts.astype(np.float32)


def _lay_down(trajs: np.ndarray, comb_dir: np.ndarray, nrms: np.ndarray, lengths: np.ndarray, bvh) -> np.ndarray:
    """Bend each lock back along the body: keep distal tail sides tucked and grant lateral collar volume."""
    r0 = trajs[:, 0]
    loft_base = lengths * np.maximum(np.sum(comb_dir * nrms, axis=1), 0.05)
    flat = trajs[:, 1:].reshape(-1, 3)
    hits = [bvh.find_nearest(p)[:2] for p in flat.tolist()]
    near, nn = (np.array([h[i] for h in hits]).reshape(len(trajs), -1, 3) for i in (0, 1))
    h = np.sum((trajs[:, 1:] - near) * nn, axis=2)
    under_free = _smooth(-0.2, -0.7, nn[:, :, 2]).mean(axis=1)[:, None]
    past_tail_tip = _smooth(-0.495, -0.516, near[:, :, 0]) * _smooth(-0.35, -0.75, nn[:, :, 0])
    free = np.maximum(under_free, past_tail_tip)
    mane_loft = (
        _smooth(0.105, 0.145, r0[:, 0])
        * _smooth(0.175, 0.215, r0[:, 2])
        * _smooth(0.325, 0.295, r0[:, 2])
        * _smooth(0.018, 0.032, np.abs(r0[:, 1]))
    )[:, None]
    tail_tuck = _smooth(-0.39, -0.49, r0[:, 0])[:, None] * (1.0 - past_tail_tip)
    loft = np.maximum(loft_base[:, None] * (1.0 + 3.0 * free + 0.55 * mane_loft) * (1.0 - 0.35 * tail_tuck), 0.003)
    trajs[:, 1:] += nn * (loft * np.tanh(np.maximum(h, 0.0) / loft) - h)[:, :, None]
    for _ in range(3):  # no kinks where the nearest skin jumps from one limb to another
        trajs[:, 1:-1] = 0.5 * trajs[:, 1:-1] + 0.25 * (trajs[:, :-2] + trajs[:, 2:])
    return trajs


def _compute_tail_follow_attrs(
    pts: np.ndarray,
    bvh: BVHTree,
    q_pts: np.ndarray,
    q_uvs: np.ndarray,
    q_vi: np.ndarray,
    v_nrm: np.ndarray,
    poly_to_q: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-control-point tail UV, loft height and follow weight so hairs bend smoothly with tail curvature."""
    n_c, k_pts, _ = pts.shape
    tail_uv = np.full((n_c, k_pts, 2), -1.0, dtype=np.float32)
    tail_h = np.zeros((n_c, k_pts), dtype=np.float32)
    tail_w = np.zeros((n_c, k_pts), dtype=np.float32)
    tail_ids = np.nonzero(pts[:, 0, 0] < -0.250)[0]
    find = bvh.find_nearest

    for i in tail_ids:
        w_root = float(_smooth(-0.255, -0.295, float(pts[i, 0, 0])))
        if w_root <= 1e-4:
            continue
        for k in range(1, k_pts):
            pt = pts[i, k]
            loc, nrm, idx, _dist = find(tuple(pt))
            qi = poly_to_q.get(idx, -1) if idx is not None else -1
            if qi < 0:
                continue
            p0, p1, _p2, p3 = q_pts[qi]
            u0 = p1 - p0
            v0 = p3 - p0
            rel = np.array(loc, dtype=np.float64) - p0
            u_len2 = max(float(np.dot(u0, u0)), 1e-12)
            v_len2 = max(float(np.dot(v0, v0)), 1e-12)
            s = float(np.clip(np.dot(rel, u0) / u_len2, 0.01, 0.99))
            t = float(np.clip(np.dot(rel, v0) / v_len2, 0.01, 0.99))
            w0 = (1.0 - s) * (1.0 - t)
            w1 = s * (1.0 - t)
            w2 = s * t
            w3 = (1.0 - s) * t
            tail_uv[i, k] = w0 * q_uvs[qi, 0] + w1 * q_uvs[qi, 1] + w2 * q_uvs[qi, 2] + w3 * q_uvs[qi, 3]
            vn = w0 * v_nrm[q_vi[qi, 0]] + w1 * v_nrm[q_vi[qi, 1]] + w2 * v_nrm[q_vi[qi, 2]] + w3 * v_nrm[q_vi[qi, 3]]
            vn_norm = float(np.linalg.norm(vn))
            n_sm = vn / vn_norm if vn_norm > 1e-8 else np.array(nrm, dtype=np.float64)
            tail_h[i, k] = max(float(np.dot(pt - np.array(loc, dtype=np.float64), n_sm)), 0.0)
            tk = k / max(1, k_pts - 1)
            w_loc = float(_smooth(-0.250, -0.285, float(loc[0])))
            tail_w[i, k] = 0.92 * w_root * w_loc * (2.0 * tk - tk * tk)
    return tail_uv, tail_h, tail_w


def _create_hair_curves_object(
    name: str,
    skin_ob: bpy.types.Object,
    pts: np.ndarray,       # (N, K, 3)
    uvs: np.ndarray,       # (N, 2)
    rgba: np.ndarray,      # (N, 4)
    cream_mask: np.ndarray, # (N,) float in [0,1]
    r_root: float,
    r_tip: float,
    mat: bpy.types.Material,
    r_scale: np.ndarray | float = 1.0,  # (N,) per-curve thickness factor
    grav: np.ndarray | float = 0.0,  # (N,) how much the hair hangs: heavy hair falls straight again in any pose
    enable_drape: bool = False,
    roll_weight: np.ndarray | None = None,
    part_dir: np.ndarray | None = None,
    lag_scale: np.ndarray | None = None,
    tail_attrs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    upright_hang: bool = True,
) -> bpy.types.Object:
    n_curves, k_pts, _ = pts.shape
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([k_pts] * n_curves)

    cu.points.foreach_set("position", pts.ravel())

    # Tapered radius per point
    t_rad = np.linspace(0.0, 1.0, k_pts, dtype=np.float32)
    rad_prof = r_root * (1.0 - 0.85 * (t_rad ** 1.4)) + r_tip * (t_rad ** 1.4)
    rad_all = (np.broadcast_to(r_scale, n_curves)[:, None] * rad_prof[None, :]).astype(np.float32).ravel()
    rad_attr = cu.attributes.new("radius", "FLOAT", "POINT")
    rad_attr.data.foreach_set("value", rad_all)

    # Bind surface & surface_uv_coordinate for GeometryNodeDeformCurvesOnSurface
    cu.surface = skin_ob
    cu.surface_uv_map = "surface_uv"
    uv_attr = cu.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    uv_attr.data.foreach_set("vector", uvs.astype(np.float32).ravel())

    # Store coat color & cream factor on CURVE domain (verified in Cycles HIP)
    col_attr = cu.attributes.new("coat_col", "FLOAT_COLOR", "CURVE")
    col_attr.data.foreach_set("color", rgba.astype(np.float32).ravel())
    crm_attr = cu.attributes.new("is_cream", "FLOAT", "CURVE")
    crm_attr.data.foreach_set("value", cream_mask.astype(np.float32).ravel())

    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = skin_ob

    # Attach GeometryNodeDeformCurvesOnSurface modifier (+ TailFollow + WorldGravityDrape when enabled)
    mod = ob.modifiers.new("DeformOnSurface", "NODES")
    ng = bpy.data.node_groups.new(f"Deform_{name}", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    if enable_drape:
        wd = ng.interface.new_socket("WorldDown", in_out="INPUT", socket_type="NodeSocketVector")
        wd.default_value = (0.0, 0.0, -1.0)
        fo = ng.interface.new_socket("FloorOffset", in_out="INPUT", socket_type="NodeSocketFloat")
        fo.default_value = 0.0
        ml = ng.interface.new_socket("MotionLag", in_out="INPUT", socket_type="NodeSocketVector")
        ml.default_value = (0.0, 0.0, 0.0)
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ni = ng.nodes.new("NodeGroupInput")
    no = ng.nodes.new("NodeGroupOutput")
    nd = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    ng.links.new(ni.outputs[0], nd.inputs[0])
    mod.node_group = ng

    if not enable_drape:
        ng.links.new(nd.outputs[0], no.inputs[0])
        return ob

    def _in(node, sname: str):
        return next(s for s in node.inputs if s.name == sname and s.enabled)

    def _out(node, sname: str):
        return next(s for s in node.outputs if s.name == sname and s.enabled)

    def named(attr: str, kind: str):
        node = ng.nodes.new("GeometryNodeInputNamedAttribute")
        node.data_type = kind
        node.inputs[0].default_value = attr
        return node.outputs[0]

    def vmath(op: str, a, b=None):
        n = ng.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        for idx, val in enumerate((a, b)):
            if val is not None:
                if isinstance(val, tuple):
                    n.inputs[idx].default_value = val
                else:
                    ng.links.new(val, n.inputs[idx])
        return _out(n, "Vector")

    def vdot(a, b):
        n = ng.nodes.new("ShaderNodeVectorMath")
        n.operation = "DOT_PRODUCT"
        for idx, val in enumerate((a, b)):
            if isinstance(val, tuple):
                n.inputs[idx].default_value = val
            else:
                ng.links.new(val, n.inputs[idx])
        return _out(n, "Value")

    def vscale(vec, s):
        n = ng.nodes.new("ShaderNodeVectorMath")
        n.operation = "SCALE"
        if isinstance(vec, tuple):
            n.inputs[0].default_value = vec
        else:
            ng.links.new(vec, n.inputs[0])
        sc_in = _in(n, "Scale")
        if isinstance(s, (int, float)):
            sc_in.default_value = float(s)
        else:
            ng.links.new(s, sc_in)
        return _out(n, "Vector")

    def fmath(op: str, a, b=None):
        n = ng.nodes.new("ShaderNodeMath")
        n.operation = op
        for idx, val in enumerate((a, b)):
            if val is not None:
                if isinstance(val, (int, float)):
                    n.inputs[idx].default_value = float(val)
                else:
                    ng.links.new(val, n.inputs[idx])
        return _out(n, "Value")

    obj_info = ng.nodes.new("GeometryNodeObjectInfo")
    obj_info.transform_space = "RELATIVE"
    obj_info.inputs["Object"].default_value = skin_ob
    skin_geo = obj_info.outputs["Geometry"]
    suv_attr = named("surface_uv", "FLOAT_VECTOR")
    cur_geo = nd.outputs[0]

    # Stage 2: Curvature-following tail bend (eliminates rigid outer-curve tangent shoot-off)
    if tail_attrs is not None:
        t_uv, t_h, t_w = tail_attrs
        for attr, kind, prop, val in (
            ("tail_uv", "FLOAT2", "vector", t_uv),
            ("tail_h", "FLOAT", "value", t_h),
            ("tail_w", "FLOAT", "value", t_w),
        ):
            cu.attributes.new(attr, kind, "POINT").data.foreach_set(prop, val.astype(np.float32).ravel())

        sp_q = ng.nodes.new("GeometryNodeSampleUVSurface")
        sp_q.data_type = "FLOAT_VECTOR"
        pos_s2 = ng.nodes.new("GeometryNodeInputPosition")
        tuv_attr = named("tail_uv", "FLOAT_VECTOR")
        ng.links.new(skin_geo, _in(sp_q, "Mesh"))
        ng.links.new(pos_s2.outputs[0], _in(sp_q, "Value"))
        ng.links.new(suv_attr, _in(sp_q, "UV Map"))
        ng.links.new(tuv_attr, _in(sp_q, "Sample UV"))

        sn_q = ng.nodes.new("GeometryNodeSampleUVSurface")
        sn_q.data_type = "FLOAT_VECTOR"
        nrm_s2 = ng.nodes.new("GeometryNodeInputNormal")
        ng.links.new(skin_geo, _in(sn_q, "Mesh"))
        ng.links.new(nrm_s2.outputs[0], _in(sn_q, "Value"))
        ng.links.new(suv_attr, _in(sn_q, "UV Map"))
        ng.links.new(tuv_attr, _in(sn_q, "Sample UV"))

        p_follow = vmath("ADD", _out(sp_q, "Value"), vscale(vmath("NORMALIZE", _out(sn_q, "Value")), named("tail_h", "FLOAT")))
        pos_cur2 = ng.nodes.new("GeometryNodeInputPosition")
        off2 = vscale(vmath("SUBTRACT", p_follow, pos_cur2.outputs[0]), fmath("MULTIPLY", named("tail_w", "FLOAT"), _out(sp_q, "Is Valid")))
        put2 = ng.nodes.new("GeometryNodeSetPosition")
        ng.links.new(cur_geo, _in(put2, "Geometry"))
        ng.links.new(off2, _in(put2, "Offset"))
        cur_geo = _out(put2, "Geometry")

    # Stage 3: Surface-aware world-gravity drape (upright hang + upside-down belly-roll drape + lag + floor clamp)
    hang = pts - pts[:, :1]
    hang_len = np.linalg.norm(hang, axis=2)
    if upright_hang:
        hang_w = 0.90 * _smooth(0.30, 0.50, np.broadcast_to(grav, n_curves))[:, None] * (t_rad ** 1.35)[None, :]
    else:
        hang_w = np.zeros((n_curves, k_pts), dtype=np.float32)
    roll_w = np.zeros((n_curves, k_pts), dtype=np.float32) if roll_weight is None else roll_weight
    lag_s = np.zeros((n_curves, k_pts), dtype=np.float32) if lag_scale is None else lag_scale
    p_dir = np.tile([0.0, 1.0, 0.0], (n_curves, 1)) if part_dir is None else part_dir

    for attr, kind, dom, prop, val in (
        ("hang", "FLOAT_VECTOR", "POINT", "vector", hang),
        ("hang_len", "FLOAT", "POINT", "value", hang_len),
        ("hang_weight", "FLOAT", "POINT", "value", hang_w),
        ("roll_weight", "FLOAT", "POINT", "value", roll_w),
        ("lag_scale", "FLOAT", "POINT", "value", lag_s),
        ("root_index", "INT", "POINT", "value", np.repeat(np.arange(n_curves) * k_pts, k_pts)),
        ("part_dir", "FLOAT_VECTOR", "CURVE", "vector", p_dir),
    ):
        cu.attributes.new(attr, kind, dom).data.foreach_set(prop, val.astype(np.int32 if kind == "INT" else np.float32).ravel())

    # Posed root surface normal N
    sn_root = ng.nodes.new("GeometryNodeSampleUVSurface")
    sn_root.data_type = "FLOAT_VECTOR"
    nrm_s3 = ng.nodes.new("GeometryNodeInputNormal")
    ng.links.new(skin_geo, _in(sn_root, "Mesh"))
    ng.links.new(nrm_s3.outputs[0], _in(sn_root, "Value"))
    ng.links.new(suv_attr, _in(sn_root, "UV Map"))
    ng.links.new(named("surface_uv_coordinate", "FLOAT_VECTOR"), _in(sn_root, "Sample UV"))
    sw_n = ng.nodes.new("GeometryNodeSwitch")
    sw_n.input_type = "VECTOR"
    ng.links.new(_out(sn_root, "Is Valid"), _in(sw_n, "Switch"))
    _in(sw_n, "False").default_value = (0.0, 0.0, 1.0)
    ng.links.new(_out(sn_root, "Value"), _in(sw_n, "True"))
    N = vmath("NORMALIZE", _out(sw_n, "Output"))

    wd_out = ni.outputs["WorldDown"]
    sep_wd = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(wd_out, sep_wd.inputs["Vector"])
    u_map = ng.nodes.new("ShaderNodeMapRange")
    u_map.clamp = True
    u_map.interpolation_type = "SMOOTHSTEP"
    u_map.inputs["From Min"].default_value, u_map.inputs["From Max"].default_value = 0.15, 0.90
    ng.links.new(fmath("MULTIPLY", sep_wd.outputs["Z"], -1.0), u_map.inputs["Value"])
    m_roll = fmath("SUBTRACT", 1.0, u_map.outputs["Result"])

    c = vdot(wd_out, N)
    c_in = fmath("MINIMUM", c, 0.0)
    w_inv = fmath("MAXIMUM", fmath("MULTIPLY", c, -1.0), 0.0)
    g_slide = vmath("SUBTRACT", wd_out, vscale(N, c_in))

    pdir_attr = named("part_dir", "FLOAT_VECTOR")
    P_tan = vmath("NORMALIZE", vmath("SUBTRACT", pdir_attr, vscale(N, vdot(pdir_attr, N))))
    d_dir = vmath(
        "NORMALIZE",
        vmath(
            "ADD",
            vmath("ADD", g_slide, vscale(P_tan, fmath("MULTIPLY", w_inv, 0.42))),
            vscale(N, fmath("MULTIPLY", w_inv, 0.28)),
        ),
    )
    d_world = vscale(d_dir, named("hang_len", "FLOAT"))

    pos_in3 = ng.nodes.new("GeometryNodeInputPosition")
    root_at = ng.nodes.new("GeometryNodeFieldAtIndex")
    root_at.data_type = "FLOAT_VECTOR"
    root_at.domain = "POINT"
    ng.links.new(pos_in3.outputs[0], _in(root_at, "Value"))
    ng.links.new(named("root_index", "INT"), _in(root_at, "Index"))
    p0 = _out(root_at, "Value")
    d_def = vmath("SUBTRACT", pos_in3.outputs[0], p0)

    mix_t = ng.nodes.new("ShaderNodeMix")
    mix_t.data_type = "VECTOR"
    ng.links.new(m_roll, _in(mix_t, "Factor"))
    ng.links.new(named("hang", "FLOAT_VECTOR"), _in(mix_t, "A"))
    ng.links.new(d_world, _in(mix_t, "B"))

    mix_w = ng.nodes.new("ShaderNodeMix")
    mix_w.data_type = "FLOAT"
    ng.links.new(m_roll, _in(mix_w, "Factor"))
    ng.links.new(named("hang_weight", "FLOAT"), _in(mix_w, "A"))
    ng.links.new(named("roll_weight", "FLOAT"), _in(mix_w, "B"))

    mix_d = ng.nodes.new("ShaderNodeMix")
    mix_d.data_type = "VECTOR"
    ng.links.new(_out(mix_w, "Result"), _in(mix_d, "Factor"))
    ng.links.new(d_def, _in(mix_d, "A"))
    ng.links.new(_out(mix_t, "Result"), _in(mix_d, "B"))

    lag_vec = vscale(ni.outputs["MotionLag"], named("lag_scale", "FLOAT"))
    pos_draped = vmath("ADD", vmath("ADD", p0, _out(mix_d, "Result")), lag_vec)

    up = vscale(wd_out, -1.0)
    z_w = fmath("ADD", vdot(pos_draped, up), ni.outputs["FloorOffset"])
    pen = fmath("MAXIMUM", 0.0, fmath("SUBTRACT", 0.001, z_w))
    pos_final = vmath("ADD", pos_draped, vscale(up, pen))

    put3 = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(cur_geo, _in(put3, "Geometry"))
    ng.links.new(pos_final, _in(put3, "Position"))
    ng.links.new(_out(put3, "Geometry"), no.inputs[0])
    return ob


# ---------------------------------------------------------------------------
# Hair Material (Principled Hair BSDF + Agouti Strand Banding)
# ---------------------------------------------------------------------------

def make_fur_material(name: str = "maine_coon_fur", sheen: float = 1.0) -> bpy.types.Material:
    """`sheen` < 1 dulls the strand highlight, so black face markings read black."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hb = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hb.parametrization = "COLOR"
    for name, val in (
        ("Roughness", 0.34),
        ("Radial Roughness", 0.52),
        ("Coat", 0.18 * sheen),
        ("IOR", 1.0 + 0.55 * sheen),
        ("Random Color", 0.05),
        ("Random Roughness", 0.20),
    ):
        if name in hb.inputs:
            hb.inputs[name].default_value = val

    # Read per-curve coat color & cream factor
    attr_col = nt.nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "coat_col"
    attr_col.attribute_type = "GEOMETRY"

    attr_crm = nt.nodes.new("ShaderNodeAttribute")
    attr_crm.attribute_name = "is_cream"
    attr_crm.attribute_type = "GEOMETRY"

    # Agouti strand banding: darker root -> warm golden-tan mid-band -> dark tip
    info = nt.nodes.new("ShaderNodeHairInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.62, 0.56, 0.50, 1.0)
    els[1].position, els[1].color = 1.0, (0.58, 0.52, 0.48, 1.0)
    mid = els.new(0.54)
    mid.color = (1.12, 1.00, 0.80, 1.0)
    nt.links.new(info.outputs["Intercept"], ramp.inputs[0])

    # Reduce agouti darkening on cream fur (bib, chin, muzzle, ear furnishings)
    agouti_fac = nt.nodes.new("ShaderNodeMapRange")
    agouti_fac.inputs["From Min"].default_value = 0.0
    agouti_fac.inputs["From Max"].default_value = 1.0
    agouti_fac.inputs["To Min"].default_value = 0.80
    agouti_fac.inputs["To Max"].default_value = 0.18
    nt.links.new(attr_crm.outputs["Fac"], agouti_fac.inputs["Value"])

    mult = nt.nodes.new("ShaderNodeMix")
    mult.data_type = "RGBA"
    mult.blend_type = "MULTIPLY"
    nt.links.new(agouti_fac.outputs["Result"], next(i for i in mult.inputs if i.name == "Factor" and i.type == "VALUE"))
    cols = [i for i in mult.inputs if i.type == "RGBA"]
    nt.links.new(attr_col.outputs["Color"], cols[0])
    nt.links.new(ramp.outputs["Color"], cols[1])

    nt.links.new(next(o for o in mult.outputs if o.type == "RGBA"), hb.inputs["Color"])
    nt.links.new(hb.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def _build_coat(skin_ob, mesh, bvh, probs, n_under: int, n_guides: int, rng, suffix: str, mat, tail_mesh=None) -> list[bpy.types.Object]:
    """One undercoat + one clumped guard coat, roots drawn from the quads with probability `probs`."""
    q_pts, q_uvs, normals, poly_to_q = mesh
    long_coat = not suffix  # the body coat has pointed, uneven locks; the head coat is combed fine

    def ruffle(p):  # how much of the body's lock-by-lock unevenness a root gets: the head coat takes it up on the way to the mane
        return np.ones((len(p), 1)) if long_coat else 1.0 - C3.head_weight(p[:, 0], p[:, 2])[:, None]

    # 1. Undercoat: short dense hairs (5 points/curve)
    fi_u = rng.choice(len(q_pts), size=n_under, p=probs)
    su = rng.uniform(0.10, 0.90, size=n_under)
    tu = rng.uniform(0.10, 0.90, size=n_under)
    pts_u, uvs_u = _quad_pos_uv(q_pts, q_uvs, fi_u, su, tu)
    keep, _l, ulen, cdir, grav, _cl, rgba, crm, rs = _fur_fields(pts_u, normals[fi_u])
    # Pale, woolly undercoat glimpsed between the locks
    rgba[:, :3] += np.array([0.040, 0.030, 0.019]) * np.clip(rgba[:, :1] / 0.10, 0.0, 1.0) * ruffle(pts_u)
    under_trajs = _build_curve_positions(pts_u[keep], cdir[keep], ulen[keep], grav[keep] * 0.4, 5, rng)
    extra_u = {}
    if long_coat:
        n_u = int(keep.sum())
        t5 = np.linspace(0.0, 1.0, 5, dtype=np.float32)
        side_u = np.where(pts_u[keep, 1] + rng.normal(0.0, 0.006, n_u) >= 0.0, 1.0, -1.0)
        extra_u = dict(
            enable_drape=True,
            upright_hang=False,
            roll_weight=(0.55 * _smooth(0.010, 0.017, ulen[keep])[:, None] * (2.0 * t5 - t5 ** 2)[None, :]),
            part_dir=_normalize(np.column_stack((np.full(n_u, -0.35), 0.94 * side_u, np.zeros(n_u)))),
        )
    ob_under = _create_hair_curves_object(
        "cat_undercoat" + suffix, skin_ob, under_trajs, uvs_u[keep], rgba[keep], crm[keep],
        r_root=0.00018, r_tip=0.00003, mat=mat, r_scale=rs[keep], **extra_u,
    )

    # 2. Guard coat: guide locks -> 11/6 clumped child strands per lock (7 points/curve)
    n_children = 11 if long_coat else 6
    fi_g = rng.choice(len(q_pts), size=n_guides, p=probs)
    sg = rng.uniform(0.15, 0.85, size=n_guides)
    tg = rng.uniform(0.15, 0.85, size=n_guides)
    pts_g, uvs_g = _quad_pos_uv(q_pts, q_uvs, fi_g, sg, tg)
    nrm_g = normals[fi_g]
    keep, len_g, _ul, dir_g, grav_g, _cl, _rgba, _crm, rs_g = _fur_fields(pts_g, nrm_g)
    if long_coat:
        tip_damp = _smooth(-0.42, -0.50, pts_g[:, 0])
        len_jit = np.clip(rng.lognormal(0.0, 0.17, len(len_g)), 0.70, 1.35)
        len_g = len_g * (1.0 + (len_jit - 1.0) * (1.0 - 0.55 * tip_damp))
    guide_trajs = _build_curve_positions(pts_g[keep], dir_g[keep], len_g[keep], grav_g[keep], 7, rng).astype(np.float64)
    guide_trajs = _lay_down(guide_trajs, dir_g[keep], nrm_g[keep], len_g[keep], bvh)

    def spread(a):
        return np.repeat(a[keep], n_children, axis=0)

    n_rep, uv_rep, len_rep, fi_rep = spread(nrm_g), spread(uvs_g), spread(len_g), spread(fi_g)
    side_g = np.where(pts_g[:, 1] + rng.normal(0.0, 0.006, len(pts_g)) >= 0.0, 1.0, -1.0)
    side_rep = spread(side_g)
    gt_rep = np.repeat(guide_trajs, n_children, axis=0)

    # Children sit 1.0-3.8 mm around their guide on the body, as close as 0.45 mm on the fine face hair
    j_min = np.where(spread(rs_g) < 0.99, 0.00045, 0.0010)
    raw_off = rng.normal(0.0, 1.0, size=(len(n_rep), 3)) * np.clip(len_rep * 0.08, j_min, 0.0046 if long_coat else 0.0038)[:, None]
    raw_off -= np.sum(raw_off * n_rep, axis=1, keepdims=True) * n_rep
    pts_c, nrm_c, uvs_c = _snap_points_to_uv(spread(pts_g) + raw_off, bvh, q_pts, q_uvs, poly_to_q, fi_rep, uv_rep, n_rep)

    keep_c, len_c, _ul, dir_c, grav_c, clump_c, rgba_c, crm_c, rs_c = _fur_fields(pts_c, nrm_c)
    converge = None
    if long_coat:
        len_c = len_rep * rng.uniform(0.72, 1.12, size=len(len_rep))
        stray = (rng.random(len(len_rep)) < 0.03) & (pts_c[:, 0] > -0.42)
        rs_c[stray] *= 0.6
        converge = np.where(stray, 0.0, 0.85 * clump_c)[keep_c]
        clump_c = np.where(stray, 0.60, 0.5 + 0.5 * clump_c)  # every hair follows its laid lock, even where locks are loose
    else:
        len_c = len_c * rng.uniform(0.82, 1.16, size=len(len_c))
    shade = np.repeat(rng.uniform(0.80, 1.22, int(keep.sum())), n_children) * rng.uniform(0.88, 1.12, len(len_rep))
    rgba_c[:, :3] *= 1.0 + (shade[:, None] - 1.0) * ruffle(pts_c)
    guard_trajs = _build_curve_positions(
        pts_c[keep_c], dir_c[keep_c], len_c[keep_c], grav_c[keep_c], 7, rng, guide_pos=gt_rep[keep_c], clump=clump_c[keep_c], converge=converge
    )
    t7 = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    hang_len_g = np.linalg.norm(guard_trajs - guard_trajs[:, :1], axis=2)
    side_c = side_rep[keep_c]
    n_c = len(side_c)
    part_dir_g = _normalize(np.column_stack((np.full(n_c, -0.35), 0.94 * side_c, np.zeros(n_c))))
    g_kept = grav_c[keep_c]
    if long_coat:
        roll_w_g = 0.82 * _smooth(0.14, 0.42, g_kept)[:, None] * (2.0 * t7 - t7 ** 2)[None, :]
        lag_s_g = hang_len_g * (t7 ** 1.4)[None, :] * (0.35 + 0.65 * _smooth(0.18, 0.48, g_kept))[:, None]
        tail_attrs = _compute_tail_follow_attrs(guard_trajs, bvh, q_pts, q_uvs, tail_mesh[0], tail_mesh[1], poly_to_q) if tail_mesh is not None else None
    else:
        roll_w_g = 0.78 * _smooth(0.18, 0.45, g_kept)[:, None] * (2.0 * t7 - t7 ** 2)[None, :]
        lag_s_g = hang_len_g * (t7 ** 1.4)[None, :] * _smooth(0.25, 0.50, g_kept)[:, None]
        tail_attrs = None
    ob_guard = _create_hair_curves_object(
        "cat_guard_fur" + suffix, skin_ob, guard_trajs, uvs_c[keep_c], rgba_c[keep_c], crm_c[keep_c],
        r_root=0.00022 if long_coat else 0.00026, r_tip=0.000025, mat=mat, r_scale=rs_c[keep_c], grav=g_kept,
        enable_drape=True, roll_weight=roll_w_g, part_dir=part_dir_g, lag_scale=lag_s_g, tail_attrs=tail_attrs,
    )
    return [ob_under, ob_guard]


def _build_ear_tufts(skin_ob, mesh, areas: np.ndarray, mat) -> list[bpy.types.Object]:
    """Cream furnishings sweeping out across the concha + a soft dark tuft on each ear tip."""
    q_pts, q_uvs, normals, _ = mesh
    rng = np.random.default_rng(11)
    ctr = q_pts.mean(axis=1)
    side = np.where(ctr[:, 1] >= 0.0, 1.0, -1.0)
    sym = np.column_stack((ctr[:, 0], np.abs(ctr[:, 1]), ctr[:, 2]))
    _u, ev, _ew, _vt, _uc, hw_in, hw_out, u_rel, _cup, ew_rel = SDF.ear_local_coords(sym)
    v = ev / SDF._EAR_TIP_V
    on_ear = SDF.on_ear_mask(sym, 0.004)
    facing = np.column_stack((normals[:, 0], normals[:, 1] * side, normals[:, 2])) @ SDF._EAR_N

    def roots(weight, n):
        fi = rng.choice(len(q_pts), size=n, p=weight / weight.sum())
        pts, uvs = _quad_pos_uv(q_pts, q_uvs, fi, rng.uniform(0.1, 0.9, n), rng.uniform(0.1, 0.9, n))
        return fi, pts, uvs, side[fi]

    def mirror(vec, sd):
        return np.column_stack((np.full(len(sd), vec[0]), vec[1] * sd, np.full(len(sd), vec[2])))

    # Furnishings: rooted on the inner (medial) rim, arching clear of the cup
    bell = np.sin(math.pi * np.clip((v - 0.04) / 0.86, 0.0, 1.0))
    w = areas * on_ear * (facing > -0.15) * (ew_rel > -0.0008) * (0.25 + 0.75 * bell) * (bell > 0.0) * _smooth(-0.20, -0.65, u_rel) * _smooth(-1.0, -0.82, u_rel)
    fi, pts, uvs, sd = roots(w, 900)
    d = mirror(_normalize((SDF._EAR_U + 0.78 * SDF._EAR_V + 0.14 * SDF._EAR_N)[None, :])[0], sd)
    d[:, 2] += 0.24 * (v[fi] - 0.26) + rng.normal(0.0, 0.12, len(fi))
    ln = (hw_in + hw_out)[fi] * rng.uniform(0.35, 0.74, len(fi))  # never past the outer rim
    traj = _build_curve_positions(pts, _normalize(d), ln, np.full(len(fi), 0.20), 7, rng).astype(np.float64)
    traj += 0.0024 * np.sin(math.pi * np.linspace(0.0, 1.0, 7))[None, :, None] * mirror(SDF._EAR_N, sd)[:, None, :]
    cream = np.tile([0.56, 0.48, 0.38, 1.0], (len(fi), 1))
    ob_furn = _create_hair_curves_object(
        "cat_ear_furnishings", skin_ob, traj.astype(np.float32), uvs, cream, np.full(len(fi), 0.98), r_root=0.00015, r_tip=0.00002, mat=mat,
    )

    # Ear-tip tuft: a few loose wisps fanning up and back, never gathered into a point (quadratic Bezier)
    fi, pts, uvs, sd = roots(areas * on_ear * (v >= 0.86), 240)
    n = len(fi)
    ln = rng.uniform(0.003, 0.009, n)[:, None]
    axis = _normalize(mirror((-0.38, 0.26, 0.89), sd))
    ctrl = pts + 0.45 * ln * axis
    end = pts + axis * ln + rng.normal(0.0, 0.0018, (n, 3))
    t = np.linspace(0.0, 1.0, 7)[None, :, None]
    traj = (1 - t) ** 2 * pts[:, None, :] + 2 * (1 - t) * t * ctrl[:, None, :] + t ** 2 * end[:, None, :]
    black = np.tile([0.012, 0.008, 0.005, 1.0], (n, 1))
    ob_lynx = _create_hair_curves_object(
        "cat_lynx_tips", skin_ob, traj.astype(np.float32), uvs, black, np.zeros(n), r_root=0.00022, r_tip=0.00002, mat=mat,
    )
    return [ob_furn, ob_lynx]


def build_fur(skin_ob: bpy.types.Object) -> list[bpy.types.Object]:
    """Generate and bind all hair_curves onto `cat_skin`: whole-cat coat, finer head coat, ear tufts."""
    t0 = time.time()
    _v_co, v_nrm, q_vi, q_pts, q_uvs, areas, normals, poly_indices = _extract_mesh_arrays(skin_ob)
    mesh = (q_pts, q_uvs, normals, {int(pi): qi for qi, pi in enumerate(poly_indices)})
    bvh = BVHTree.FromObject(skin_ob, bpy.context.evaluated_depsgraph_get())
    mat = make_fur_material(sheen=0.35)  # full sheen washes the black markings out to grey
    face_mat = make_fur_material("maine_coon_face_fur", sheen=0.45)

    # The coarse body coat fades out toward the face, where a finer and denser coat takes over
    ctr = q_pts.mean(axis=1)
    head = C3.head_weight(ctr[:, 0], ctr[:, 2])
    front = head * _smooth(-0.035, 0.000, ctr[:, 0] - A.E0.x)
    cx, cz = ctr[:, 0], ctr[:, 2]
    plush = 1.0 + 0.9 * _smooth(-0.236, -0.252, cx) + 0.85 * _smooth(0.105, 0.148, cx) * _smooth(0.165, 0.205, cz) + 0.4 * _smooth(0.205, 0.185, cz) * _smooth(0.10, 0.13, cz)
    body_w = areas * (1.0 - front) * plush
    head_w = areas * head * (2.6 + 1.9 * front)
    obs = _build_coat(skin_ob, mesh, bvh, body_w / body_w.sum(), 105_000, 16_000, np.random.default_rng(42), "", mat, tail_mesh=(q_vi, v_nrm))
    obs += _build_coat(skin_ob, mesh, bvh, head_w / head_w.sum(), 95_000, 19_000, np.random.default_rng(43), "_head", face_mat)
    obs += _build_ear_tufts(skin_ob, mesh, areas, face_mat)

    print(f"[cat_fur] built {sum(len(o.data.curves) for o in obs)} curves in {time.time() - t0:.2f}s", flush=True)
    return obs
