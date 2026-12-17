"""The reaction icons (heart, zzz, claw marks...) as small 3D objects under the cat's own studio lights.

    blender -b --python-exit-code 1 -P estudio-3d/icons.py -- [name,...]

Writes imagens/reacoes/<name>.png; sprites.build_vfx_sprites scales them for the app.
"""

from __future__ import annotations

import math
import os
import sys

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cat3d import add_mesh_obj, make_simple_material, setup_render  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "imagens", "reacoes")
CENTER = Vector((-0.04, 0.0, 0.22))  # where the cat's lamps aim
SIZE = 0.1  # metres per icon unit; every icon fits in a 2x2 square around the origin


def material(name, rgb, rough=0.22, metallic=0.0, coat=1.0, glow=0.0):
    mat = make_simple_material(name, (*rgb, 1), rough=rough, metallic=metallic, coat=coat)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def puff(outline, depth, mat, rings=16):
    """Pillow-shaped solid: copies of the outline shrink to the centre as they rise to ``depth``."""
    n = len(outline)
    verts, faces = [], []
    for k in range(-rings + 1, rings):
        a = k / rings * math.pi / 2
        verts += [(x * math.cos(a), y * math.cos(a), depth * math.sin(a)) for x, y in outline]
    for r in range(2 * rings - 2):
        faces += [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for i in range(n)]
    verts += [(0, 0, -depth), (0, 0, depth)]
    top = (2 * rings - 2) * n
    faces += [((i + 1) % n, i, len(verts) - 2) for i in range(n)]
    faces += [(top + i, top + (i + 1) % n, len(verts) - 1) for i in range(n)]
    return add_mesh_obj("puff", verts, faces, mat)


def ball(center, scale, mat, tilt=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=center, rotation=(0, 0, tilt))
    ob = bpy.context.active_object
    ob.scale = scale
    ob.data.materials.append(mat)
    ob.data.shade_smooth()
    return ob


def tube(points, radii, mat, z=0.0):
    """Round-ended tube through 2D points; the radius tapers from point to point."""
    cu = bpy.data.curves.new("tube", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = 10
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, (x, y), r in zip(sp.points, points, radii):
        p.co, p.radius = (x, y, z, 1.0), r
    sp.use_smooth = True
    ob = bpy.data.objects.new("tube", cu)
    cu.materials.append(mat)
    bpy.context.scene.collection.objects.link(ob)
    return [ob] + [ball((*points[i], z), (radii[i],) * 3, mat) for i in (0, -1)]


def arc(cx, cy, r, a0, a1, n=32):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def star_outline(points, outer, inner, rounding=3):
    pts = [
        ((outer if i % 2 == 0 else inner) * math.sin(i * math.pi / points), (outer if i % 2 == 0 else inner) * math.cos(i * math.pi / points))
        for i in range(2 * points)
    ]
    for _ in range(rounding):  # corner cutting: rounded tips
        pts = [
            (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            for a, b in zip(pts, pts[1:] + pts[:1])
            for t in (0.2, 0.8)
        ]
    return pts


def heart():
    ts = [i / 96 * 2 * math.pi for i in range(96)]
    pts = [(math.sin(t) ** 3 * 0.92, (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) / 17.4 + 0.06) for t in ts]
    puff(pts[::-1], 0.46, material("heart", (0.62, 0.002, 0.012), rough=0.30, coat=0.6))


def star():
    puff(star_outline(5, 1.14, 0.56)[::-1], 0.38, material("star", (1.0, 0.56, 0.03), rough=0.26, metallic=1.0, glow=0.50))


def sparkle():
    puff(star_outline(4, 1.16, 0.30)[::-1], 0.28, material("sparkle", (1.0, 0.50, 0.04), rough=0.2, coat=0.5, glow=1.5))


def note():
    mat = material("note", (0.002, 0.09, 0.50), rough=0.24, coat=0.6)
    ball((-0.28, -0.56, 0), (0.40, 0.29, 0.26), mat, tilt=math.radians(22))
    tube([(0.06, -0.48), (0.06, 0.78)], [0.085, 0.085], mat)
    flag = [(0.06, 0.78), (0.12, 0.56), (0.30, 0.38), (0.48, 0.18), (0.54, -0.04), (0.46, -0.26)]
    tube(flag, [0.10, 0.16, 0.15, 0.12, 0.08, 0.03], mat)


def zed(cx, cy, w, h, r, mat):
    tl, tr, bl, br = (cx - w, cy + h), (cx + w, cy + h), (cx - w, cy - h), (cx + w, cy - h)
    for seg in ((tl, tr), (tr, bl), (bl, br)):
        tube(seg, [r, r], mat)


def zzz():
    mat = material("zzz", (0.035, 0.22, 0.80), rough=0.34, coat=0.4)
    zed(0.34, 0.36, 0.40, 0.42, 0.135, mat)
    zed(-0.56, -0.54, 0.24, 0.25, 0.10, mat)


def question():
    mat = material("question", (0.90, 0.17, 0.0), rough=0.36, coat=0.3)
    hook = arc(0.0, 0.42, 0.40, 170, -50) + [(0.08, -0.02), (0.0, -0.18), (0.0, -0.32)]
    tube(hook, [0.155] * len(hook), mat)
    ball((0.0, -0.74, 0), (0.19, 0.19, 0.19), mat)


def swish():
    """Three claw marks: a dark cut with a raised pale lip, like a scratched door."""
    lip = material("lip", (0.80, 0.52, 0.26), rough=0.6, coat=0.0)
    cut = material("cut", (0.02, 0.003, 0.002), rough=0.8, coat=0.0)
    for dx, length in ((-0.56, 0.78), (0.0, 0.96), (0.56, 0.78)):
        n = 24
        line = [(dx + 0.34 * u - 0.10 * (1 - u * u), length * u) for u in (i / n * 2 - 1 for i in range(n + 1))]
        width = [math.sin(math.pi * (i + 0.15) / (n + 0.3)) ** 0.7 * (0.75 + 0.25 * i / n) for i in range(n + 1)]
        tube(line, [0.20 * w for w in width], lip)
        tube(line, [0.115 * w for w in width], cut, z=0.125)


def cross_glow():
    """The silver cross the cat wears, enlarged."""
    mat = material("cross", (0.93, 0.90, 0.84), rough=0.16, metallic=1.0, coat=0.0, glow=0.10)
    for size, y in (((0.40, 1.96, 0.34), 0.0), ((1.40, 0.40, 0.34), 0.34)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, y, 0))
        ob = bpy.context.active_object
        ob.scale = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bev = ob.modifiers.new("bev", "BEVEL")
        bev.width, bev.segments = 0.08, 4
        ob.data.materials.append(mat)


ICONS = (heart, star, note, zzz, question, sparkle, swish, cross_glow)


def main(names: list[str]) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render(256, 128)
    sc = bpy.context.scene
    sc.view_settings.exposure = -0.55  # glossy colours wash out under lamps tuned for fur
    bpy.data.objects["ground"].hide_render = True
    cam = sc.camera
    cam.data.ortho_scale = 2.3 * SIZE
    cam.location = CENTER + cam.rotation_euler.to_quaternion() @ Vector((0, 0, 2.0))
    turn = cam.rotation_euler.to_quaternion() @ Euler((math.radians(-8), math.radians(-20), 0)).to_quaternion()
    for icon in ICONS:
        if names and icon.__name__ not in names:
            continue
        before = set(bpy.data.objects)
        icon()
        made = set(bpy.data.objects) - before
        pivot = bpy.data.objects.new("pivot", None)
        sc.collection.objects.link(pivot)
        for ob in made:
            ob.parent = pivot
        pivot.rotation_mode = "QUATERNION"
        pivot.rotation_quaternion = turn
        pivot.location = CENTER
        pivot.scale = (SIZE,) * 3
        sc.render.filepath = os.path.join(OUT, f"{icon.__name__}.png")
        bpy.ops.render.render(write_still=True)
        for ob in made:
            ob.hide_render = True


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1].split(",") if "--" in sys.argv else [])
