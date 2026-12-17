"""Cat armature: sagittal FK spine/neck/head/ears/tail + 4 IK legs, 2-step cage skinning + rigid head hygiene."""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import cat_anatomy as A
import cat_sdf as SDF

TAIL_BONES = tuple(f"tail{i}" for i in range(1, len(A.TAIL)))
LEGS = ("fL", "fR", "hL", "hR")  # L = +Y (far side from camera), R = -Y (near side)


def _side(leg: str) -> int:
    return 1 if leg.endswith("L") else -1


def _leg_pts(leg: str) -> list[Vector]:
    return A.front_leg(_side(leg)) if leg[0] == "f" else A.hind_leg(_side(leg))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_rig(parts: dict) -> bpy.types.Object:
    arm = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def bone(name, head, tail, parent=None, deform=True, connect=False):
        b = eb.new(name)
        b.head, b.tail = Vector(head), Vector(tail)
        d = (b.tail - b.head).normalized()
        b.align_roll(Vector((0, 1, 0)).cross(d))  # local X -> world +Y
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        b.use_deform = deform
        return b

    hip_c = A.HIPS_CENTER
    sp = A.SPINE_PTS
    bone("hips", hip_c, hip_c + Vector((0, 0, 0.05)), deform=False)
    bone("pelvis", hip_c, A.PELVIS_TAIL, "hips")
    bone("spine1", sp[0], sp[1], "hips")
    bone("spine2", sp[1], sp[2], "spine1", connect=True)
    bone("chest", sp[2], sp[3], "spine2", connect=True)
    bone("neck", sp[3], sp[4], "chest", connect=True)
    bone("head", sp[4], sp[5], "neck", connect=True)

    # Unified ear deform bones parented to head
    for s, name in ((1, "ear_L"), (-1, "ear_R")):
        piv = Vector((A.EAR_PIVOT_L.x, A.EAR_PIVOT_L.y * s, A.EAR_PIVOT_L.z))
        tip = Vector((A.EAR_TIP_L.x, A.EAR_TIP_L.y * s, A.EAR_TIP_L.z))
        bone(name, piv, tip, "head", deform=True, connect=False)

    prev = "pelvis"
    for i, name in enumerate(TAIL_BONES):
        bone(name, A.TAIL[i], A.TAIL[i + 1], prev, connect=i > 0)
        prev = name

    for leg in LEGS:
        p = _leg_pts(leg)
        if leg[0] == "f":
            bone(f"up_{leg}", p[0], p[1], "chest")
        else:
            bone(f"up_{leg}", p[0], p[1], "pelvis")
        bone(f"lo_{leg}", p[1], p[2], f"up_{leg}", connect=True)
        bone(f"meta_{leg}", p[2], p[3], f"lo_{leg}", connect=True)
        bone(f"toe_{leg}", p[3], p[3] + Vector((0.028, 0, 0)), f"meta_{leg}", connect=True)

        # IK controls (parentless, positioned in armature space every frame)
        bone(f"ik_{leg}", p[3], p[3] + Vector((0.028, 0, 0)), deform=False)
        bone(f"ikj_{leg}", p[2], p[2] + Vector((0, 0, 0.02)), deform=False)
        pole_dir = -1.0 if leg[0] == "f" else 1.0  # elbow points back, knee points forward
        pole = p[1] + Vector((0.16 * pole_dir, 0, 0))
        bone(f"pole_{leg}", pole, pole + Vector((0, 0, 0.02)), "hips", deform=False)

    bpy.ops.object.mode_set(mode="OBJECT")

    for leg in LEGS:
        lo = rig.pose.bones[f"lo_{leg}"]
        ik = lo.constraints.new("IK")
        ik.target, ik.subtarget = rig, f"ikj_{leg}"
        ik.pole_target, ik.pole_subtarget = rig, f"pole_{leg}"
        ik.chain_count = 2
        dt = rig.pose.bones[f"meta_{leg}"].constraints.new("DAMPED_TRACK")
        dt.target, dt.subtarget = rig, f"ik_{leg}"
        cr = rig.pose.bones[f"toe_{leg}"].constraints.new("COPY_ROTATION")
        cr.target, cr.subtarget = rig, f"ik_{leg}"
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
    _calibrate_poles(rig)

    # 2-Step Clean Cage Skinning on unified `cat_skin`:
    # Duplicate -> Decimate to ~15-20k clean manifold verts -> ARMATURE_AUTO -> DATA_TRANSFER to hero mesh
    skin = parts["skin"]
    _skin_via_cage(skin, rig)
    _enforce_head_ear_weights(skin, rig)

    # Rigidly parent non-skin head/chest accessories to their bones
    head_parts = parts["eyes"] + parts["lids"] + [parts["mouth"]] + parts["whiskers"]
    for ob in head_parts:
        _parent_to_bone(ob, rig, "head")
    # Bail-pivoted crucifix pendant so gravity drapes it cleanly on belly roll / climb / sit
    cross_pivot = bpy.data.objects.new("cross_pivot", None)
    bpy.context.scene.collection.objects.link(cross_pivot)
    cross_pivot.location = Vector((0.217, 0.0, 0.229))
    cross_pivot.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    inv_piv = cross_pivot.matrix_world.inverted()
    for ob in parts["cross"][:3]:
        mw = ob.matrix_world.copy()
        ob.parent = cross_pivot
        ob.matrix_parent_inverse = inv_piv
        ob.matrix_basis = mw
    _parent_to_bone(cross_pivot, rig, "chest")
    _parent_to_bone(parts["cross"][3], rig, "chest")
    parts["cross_pivot"] = cross_pivot

    halo = parts["props"]["halo"]
    halo.location = (A.HEAD.x - 0.008, 0.0, A.HEAD.z + 0.095)
    halo.rotation_euler = (0.0, math.radians(-12), 0.0)
    _parent_to_bone(halo, rig, "head")
    return rig


def _skin_via_cage(skin: bpy.types.Object, rig: bpy.types.Object) -> None:
    """Compute bone-heat weights on a lightweight decimated cage and transfer cleanly to hero mesh."""
    me_copy = skin.data.copy()
    cage = bpy.data.objects.new("cat_cage", me_copy)
    bpy.context.scene.collection.objects.link(cage)

    dec = cage.modifiers.new("dec", "DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = min(1.0, max(0.08, 18000.0 / max(1, len(me_copy.vertices))))
    bpy.context.view_layer.objects.active = cage
    bpy.ops.object.modifier_apply(modifier=dec.name)

    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    cage.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as exc:
        print(f"[rig] ARMATURE_AUTO fallback ({exc}); using envelope weights", flush=True)
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")

    # Create matching vertex groups on hero skin & transfer via NEAREST
    for vg in cage.vertex_groups:
        if vg.name not in skin.vertex_groups:
            skin.vertex_groups.new(name=vg.name)

    dt = skin.modifiers.new("dt", "DATA_TRANSFER")
    dt.object = cage
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"

    bpy.context.view_layer.objects.active = skin
    bpy.ops.object.modifier_apply(modifier=dt.name)

    arm_mod = skin.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig
    skin.parent = rig

    bpy.data.objects.remove(cage)
    bpy.data.meshes.remove(me_copy)


def _enforce_head_ear_weights(skin: bpy.types.Object, rig: bpy.types.Object) -> None:
    """Guarantee rigid distortion-free face/eyes/muzzle/ears & smooth throat/occiput blend."""
    me = skin.data
    n_v = len(me.vertices)
    coords = np.empty(n_v * 3, dtype=np.float64)
    me.vertices.foreach_get("co", coords)
    co = coords.reshape(-1, 3)

    # Ensure deform groups exist
    deform_names = [b.name for b in rig.data.bones if b.use_deform]
    vg_map = {
        name: (skin.vertex_groups[name] if name in skin.vertex_groups else skin.vertex_groups.new(name=name))
        for name in deform_names
    }

    # Gather existing weights into dense (n_v, n_bones) array for fast hygiene + fallback
    bone_idx = {name: i for i, name in enumerate(deform_names)}
    W = np.zeros((n_v, len(deform_names)), dtype=np.float64)
    for vi, v in enumerate(me.vertices):
        for g in v.groups:
            gname = skin.vertex_groups[g.group].name
            if gname in bone_idx:
                W[vi, bone_idx[gname]] = g.weight

    # Fallback if any vertex received zero total weight from heat diffusion
    wsum = W.sum(axis=1)
    bad = wsum < 1e-4
    if np.any(bad):
        bad_pts = co[bad]
        best_d2 = np.full(len(bad_pts), np.inf)
        best_bi = np.zeros(len(bad_pts), dtype=np.int64)
        for bi, bname in enumerate(deform_names):
            b = rig.data.bones[bname]
            a = np.array(b.head_local)
            ab = np.array(b.tail_local) - a
            ab2 = max(float(np.dot(ab, ab)), 1e-10)
            t = np.clip(((bad_pts - a) @ ab) / ab2, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            d2 = np.sum((bad_pts - proj) ** 2, axis=1)
            better = d2 < best_d2
            best_d2[better] = d2[better]
            best_bi[better] = bi
        for k, vi in enumerate(np.nonzero(bad)[0]):
            W[vi, best_bi[k]] = 1.0
        print(f"[rig] filled {int(bad.sum())} zero-weight vert(s) via bone distance", flush=True)

    # Head rigidity cut-plane from C1 occiput-throat forward: prevents neck/chest pulling the chin/muzzle
    c1 = np.array([A.HEAD_PIVOT.x, A.HEAD_PIVOT.y, A.HEAD_PIVOT.z], dtype=np.float64)
    plane_s = (co[:, 0] - c1[0]) * 0.72 + (co[:, 2] - c1[2]) * 0.69
    # Also exclude upper chest/neck below chin level behind skull
    in_head = _smoothstep(0.002, 0.026, plane_s) * _smoothstep(-0.062, -0.042, co[:, 2] - c1[2])

    i_head = bone_idx["head"]
    i_earL = bone_idx["ear_L"]
    i_earR = bone_idx["ear_R"]

    # Zero non-head/ear weights proportionally inside the rigid head region
    non_head_mask = np.ones(len(deform_names), dtype=bool)
    non_head_mask[i_head] = False
    non_head_mask[i_earL] = False
    non_head_mask[i_earR] = False

    # Ear weights follow the pinna outline, so flicking an ear never drags the skull crown
    eu, ev, _ew, _vt, u_ctr, hw_in, hw_out, _ur, _cup, ew_rel = SDF.ear_local_coords(np.column_stack((co[:, 0], np.abs(co[:, 1]), co[:, 2])))
    du = eu - u_ctr
    over = np.abs(du) - np.where(du >= 0.0, hw_out, hw_in)
    w_pinna = _smoothstep(0.002, 0.016, ev) * (1.0 - _smoothstep(0.008, 0.018, over)) * (1.0 - _smoothstep(0.014, 0.024, np.abs(ew_rel)))
    ear_weights = {i: w_pinna * _smoothstep(0.006, 0.016, co[:, 1] * side) for side, i in ((1, i_earL), (-1, i_earR))}

    # Blend non-head weights down by (1 - in_head), put rest into head + ears
    W[:, non_head_mask] *= (1.0 - in_head)[:, None]
    non_head_sum = W[:, non_head_mask].sum(axis=1)
    head_budget = np.maximum(0.0, 1.0 - non_head_sum)
    # In head region, assign ear share and head share cleanly
    w_eL = ear_weights[i_earL]
    w_eR = ear_weights[i_earR]
    w_e_tot = np.clip(w_eL + w_eR, 0.0, 1.0)
    W[:, i_earL] = head_budget * w_eL * in_head + W[:, i_earL] * (1.0 - in_head)
    W[:, i_earR] = head_budget * w_eR * in_head + W[:, i_earR] * (1.0 - in_head)
    W[:, i_head] = head_budget * (1.0 - w_e_tot) * in_head + W[:, i_head] * (1.0 - in_head)

    # Only rewrite weights on vertices touched by fallback or head/ear/neck mask (keeps C++ DataTransfer weights untouched elsewhere!)
    dirty_mask = bad | (in_head > 1e-4) | (w_eL > 1e-4) | (w_eR > 1e-4)
    dirty_ids = [int(i) for i in np.nonzero(dirty_mask)[0]]
    if dirty_ids:
        for vg in skin.vertex_groups:
            vg.remove(dirty_ids)
        W_dirty = W[dirty_mask]
        W_dirty /= np.maximum(W_dirty.sum(axis=1, keepdims=True), 1e-8)
        for bi, bname in enumerate(deform_names):
            vg = vg_map[bname]
            nz_loc = np.nonzero(W_dirty[:, bi] > 1e-4)[0]
            for k in nz_loc:
                vg.add([dirty_ids[int(k)]], float(W_dirty[k, bi]), "REPLACE")


def _parent_to_bone(ob, rig, bone_name):
    bpy.context.view_layer.update()
    mw = ob.matrix_world.copy()
    pb = rig.pose.bones[bone_name]
    parent_m = rig.matrix_world @ pb.matrix @ Matrix.Translation((0, pb.bone.length, 0))
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = bone_name
    ob.matrix_parent_inverse = parent_m.inverted()
    ob.matrix_basis = mw


def _calibrate_poles(rig) -> None:
    """Pick the pole angle that reproduces the rest pose for each leg."""
    for leg in LEGS:
        ik = rig.pose.bones[f"lo_{leg}"].constraints["IK"]
        want = _leg_pts(leg)[1]
        best = None
        for deg in range(-180, 180, 15):
            ik.pole_angle = math.radians(deg)
            bpy.context.view_layer.update()
            err = (rig.pose.bones[f"lo_{leg}"].head - want).length
            if best is None or err < best[0]:
                best = (err, deg)
        ik.pole_angle = math.radians(best[1])
        print(f"[rig] pole {leg}: {best[1]} deg (err {best[0]*1000:.2f} mm)", flush=True)


# ---------------------------------------------------------------------------
# Posing
# ---------------------------------------------------------------------------

def _rot(pb, pitch=0.0, yaw=0.0, roll=0.0):
    pb.rotation_euler = Euler((math.radians(pitch), math.radians(roll), math.radians(yaw)), "XYZ")


def _place(pb, pos, pitch=0.0):
    """Set a parentless control bone's armature-space position (+ pitch about world Y)."""
    rest = pb.bone.matrix_local
    r = Matrix.Rotation(math.radians(pitch), 4, "Y") @ rest.to_3x3().to_4x4()
    pb.matrix = Matrix.Translation(Vector(pos)) @ r


IK_SOFT = 0.04  # share of the leg length over which extension eases out


def rest_pose() -> dict:
    p = {
        "hips": (A.HIPS_CENTER.x, A.HIPS_CENTER.z, 0.0),  # x, z, pitch
        "pelvis": 0.0,
        "spine": [(0.0, 0.0)] * 3,       # (pitch, yaw) for spine1, spine2, chest
        "neck": (0.0, 0.0, 0.0),
        "head": (0.0, 0.0, 0.0),         # pitch, yaw, roll
        "tail": [(0.0, 0.0)] * len(TAIL_BONES),
        "paws": {},
        "joints": {},
        "eyes": 1.0,                     # 1 open, 0 closed
        "mouth": 0.0,
        "ears": 0.0,                     # + = flattened back
        "root": (0.0, 0.0, 0.0, 0.0),    # whole-cat offset x, z, roll and yaw (deg; - yaw turns toward camera)
    }
    for leg in LEGS:
        pts = _leg_pts(leg)
        p["paws"][leg] = (pts[3].x, pts[3].y, pts[3].z, 0.0)
        p["joints"][leg] = (pts[2] - pts[3]).to_tuple()  # wrist / hock relative to paw
    return p


def apply_pose(rig, parts: dict, pose: dict) -> None:
    pbs = rig.pose.bones
    hx, hz, hp = pose["hips"]
    rx, rz, rroll, ryaw = pose["root"]
    rig.location = (rx, 0.0, rz)
    rig.rotation_euler = (math.radians(rroll), 0.0, math.radians(ryaw))
    rig_rot = Euler((math.radians(rroll), 0.0, math.radians(ryaw)), "XYZ").to_matrix()
    g_local = rig_rot.transposed() @ Vector((0.0, 0.0, -1.0))
    lag_local = Vector(pose.get("fur_lag", (0.0, 0.0, 0.0)))
    gn_vals = {
        "WorldDown": (float(g_local.x), float(g_local.y), float(g_local.z)),
        "FloorOffset": float(rz),
        "MotionLag": (float(lag_local.x), float(lag_local.y), float(lag_local.z)),
    }
    for ob in parts.get("fur", ()):
        mod = ob.modifiers.get("DeformOnSurface")
        if mod and mod.node_group and hasattr(mod, "properties"):
            inps = mod.properties.inputs
            for it in mod.node_group.interface.items_tree:
                if it.in_out == "INPUT" and it.name in gn_vals and hasattr(inps, it.identifier):
                    getattr(inps, it.identifier).value = gn_vals[it.name]
            ob.update_tag()
    _place(pbs["hips"], (hx, 0.0, hz), hp)
    _rot(pbs["pelvis"], pose["pelvis"])
    for name, (pt, yw) in zip(("spine1", "spine2", "chest"), pose["spine"]):
        _rot(pbs[name], pt, yw)
    _rot(pbs["neck"], *pose["neck"])
    _rot(pbs["head"], *pose["head"])
    # Rotate unified ear bones back/down cleanly when ears flatten (+ears = airplane/flattened back)
    ear_deg = pose["ears"] * 38.0
    _rot(pbs["ear_L"], pitch=-ear_deg, roll=ear_deg * 0.45)
    _rot(pbs["ear_R"], pitch=-ear_deg, roll=-ear_deg * 0.45)
    for name, (pt, yw) in zip(TAIL_BONES, pose["tail"]):
        _rot(pbs[name], pt, yw)
    for leg in LEGS:
        x, y, z, pitch = pose["paws"][leg]
        _place(pbs[f"ik_{leg}"], (x, y, z), pitch)
    # Soft IK: ease into full extension, or the elbow/knee snaps 10-20 mm in one frame as a straight leg bends
    bpy.context.view_layer.update()
    for leg in LEGS:
        x, y, z, _ = pose["paws"][leg]
        j = pose["joints"][leg]
        root = pbs[f"up_{leg}"].head.copy()
        reach = pbs[f"up_{leg}"].length + pbs[f"lo_{leg}"].length
        v = Vector((x + j[0], y + j[1], z + j[2])) - root
        soft = IK_SOFT * reach
        over = v.length - (reach - soft)
        if over > 0.0:
            v *= (reach - soft * math.exp(-over / soft)) / v.length
        _place(pbs[f"ikj_{leg}"], root + v)

    # Eyelids, eyes (hide eyes + corneas when closed) & mouth cavity
    eyes_closed = pose["eyes"] < 0.5
    for ob in parts["eyes"]:
        ob.hide_render = eyes_closed
    for lid in parts["lids"]:
        lid.hide_render = not eyes_closed
    m = parts["mouth"]
    mv = float(pose["mouth"])
    m.hide_render = mv < 0.05
    bx, by, bz = m["base"]
    m.scale = (bx * (0.60 + 0.40 * mv), by * (0.45 + 0.55 * mv), bz * max(0.05, mv))

    if "cross_pivot" in parts:
        bpy.context.view_layer.update()
        pb_c = pbs["chest"]
        r_chest = (rig.matrix_world @ pb_c.matrix @ pb_c.bone.matrix_local.inverted()).to_3x3().normalized()
        down_local = (r_chest.inverted() @ Vector((0.0, 0.0, -1.0))).normalized()
        if down_local.z > 0.5 and abs(down_local.y) < 0.12:
            down_local.y = math.copysign(0.12, -rroll if rroll != 0.0 else 1.0)
            down_local.normalize()
        n_brisket = Vector((0.61, 0.0, -0.79)).normalized()
        d_brisket = down_local.dot(n_brisket)
        if d_brisket < 0.58:
            down_local = (down_local + (0.58 - d_brisket) * n_brisket).normalized()
        parts["cross_pivot"].rotation_quaternion = Vector((0.0, 0.0, -1.0)).rotation_difference(down_local)

    ground = bpy.data.objects.get("ground")
    if ground is not None:
        ground.hide_render = not pose.get("ground", True)  # no floor shadow under a cat held in the air
    halo = float(pose.get("halo", 0.0))  # its size, so it can grow in
    parts["props"]["halo"].hide_render = halo < 0.05
    parts["props"]["halo"].scale = (halo,) * 3
    for name, ob in parts.get("props", {}).items():
        if name == "halo":
            continue
        spec = pose.get("props", {}).get(name)
        ob.hide_render = spec is None
        if spec is not None:
            ob.location = spec[:3]
            if len(spec) > 3:
                ob.rotation_euler = spec[3]
            if len(spec) > 4:
                ob.scale = spec[4]
