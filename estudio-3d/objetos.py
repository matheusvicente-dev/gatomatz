"""The bowl (full and empty) and the ball, under the cat's own camera direction, lights and scale.

    blender -b --factory-startup --python-exit-code 1 -P estudio-3d/objetos.py

Writes imagens/objetos/<name>.png, already tight, and objetos.json with, per object, "largura" (its width / the cat
frame's width) and "chao" (how far below the image's bottom edge the floor is, in the same unit).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cat_anatomy as A  # noqa: E402
from cat3d import add_mesh_obj, setup_render  # noqa: E402
from icons import ball, material  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "imagens", "objetos")
SPOT = Vector((0.25, 0.0, 0.0))  # on the floor under the muzzle of "eat", so the lamps hit it from the same side
PX_PER_M = 8 * 272 / A.ORTHO_SCALE  # 8x the cat's master frames: these are tiny, and the app scales them down

BOWL_R, BOWL_H = 0.058, 0.038
# Lathe profile (radius, z): foot, round belly, rim, then down the inside
BELLY = tuple((0.041 + 0.017 * math.sin(k / 12 * math.pi / 2), 0.003 + 0.032 * k / 12) for k in range(13))
BOWL = ((0.0, 0.002), (0.037, 0.002), (0.038, 0.0), (0.041, 0.0), *BELLY, (0.0577, 0.0365), (0.0565, BOWL_H), (0.0548, 0.0370),
        (0.052, 0.029), (0.046, 0.014), (0.036, 0.007), (0.0, 0.006))
RIM = 14  # from this profile point on: cream rim and inside
BALL_R = 0.021  # about as wide as the muzzle


def bowl():
    n = 96
    verts = [(SPOT.x + r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for r, z in BOWL for i in range(n)]
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(BOWL) - 1) for i in range(n)]
    ob = add_mesh_obj("bowl", verts, faces, material("glaze", (0.004, 0.17, 0.24), rough=0.2, coat=0.6))
    ob.data.materials.append(material("rim", (0.80, 0.66, 0.44), rough=0.25, coat=0.6))
    for p in ob.data.polygons:
        p.use_smooth = True
        p.material_index = int(p.index // n >= RIM)
    return [ob]


def kibble():
    rng = random.Random(7)
    mats = [material(f"kibble{i}", rgb, rough=0.75, coat=0.0) for i, rgb in enumerate(((0.13, 0.036, 0.008), (0.19, 0.06, 0.014), (0.09, 0.022, 0.005)))]
    made = []
    for i in range(190):  # sunflower spiral: an even heap, higher in the middle
        r = 0.049 * math.sqrt((i + 0.5) / 190)
        a = i * 2.39996
        z = 0.034 + 0.013 * (1.0 - (r / 0.049) ** 2) + rng.uniform(-0.0015, 0.0015)
        s = rng.uniform(0.0044, 0.0056)
        made.append(ball((SPOT.x + r * math.cos(a), r * math.sin(a), z), (s, s, 0.7 * s), mats[i % 3]))
        made[-1].rotation_euler = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.0)
    return made


def toy():
    return [ball(SPOT + Vector((0.0, 0.0, BALL_R)), (BALL_R,) * 3, material("toy", (0.80, 0.012, 0.006), rough=0.35, coat=0.4))]


OBJECTS = {
    "potinho_cheio": (lambda: bowl() + kibble(), BOWL_R),
    "potinho_vazio": (bowl, BOWL_R),
    "bolinha": (toy, BALL_R),
}


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render(64, 256)
    os.makedirs(OUT, exist_ok=True)
    sc = bpy.context.scene
    sc.view_settings.exposure = -1.0  # smooth surfaces wash out under lamps tuned for fur
    cam = sc.camera
    turn = cam.rotation_euler.to_quaternion()
    info = {}
    for name, (build, radius) in OBJECTS.items():
        made = build()
        bpy.context.view_layer.update()
        width, height = 2 * radius, max((ob.matrix_world @ v.co).z for ob in made for v in ob.data.vertices)
        # The camera is level and everything is round and stands on z=0: this frame is the object's own outline
        sc.render.resolution_x, sc.render.resolution_y = (math.ceil(side * PX_PER_M) for side in (width, height))
        cam.data.ortho_scale = max(sc.render.resolution_x, sc.render.resolution_y) / PX_PER_M
        cam.location = SPOT + turn @ Vector((0.0, sc.render.resolution_y / PX_PER_M / 2, 3.0))
        sc.render.filepath = os.path.join(OUT, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        info[name] = {"largura": round(sc.render.resolution_x / PX_PER_M / A.ORTHO_SCALE, 4), "chao": 0.0}
        for ob in made:
            bpy.data.objects.remove(ob)
    with open(os.path.join(OUT, "objetos.json"), "w", newline="\n") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
