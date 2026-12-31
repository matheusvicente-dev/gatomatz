"""Where the cat's mouth is in every frame in which it eats or may carry the ball, for the app to draw the ball there.

    blender -b --factory-startup --python-exit-code 1 -P estudio-3d/boca.py

Writes imagens/gato/boca.json: {animation: [[x, y], ...]}, one point per frame, as fractions of the frame from its
top-left corner, facing right like the renders. Nothing is rendered; run it again when a pose or the rig changes.
"""

from __future__ import annotations

import json
import os
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CAT_NOFUR"] = "1"  # only the bones matter here

import anims  # noqa: E402
import rig as R  # noqa: E402
from cat3d import build_cat, setup_render  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "imagens", "gato", "boca.json")
CLIPS = ("eat", "walk", "trot_run", "turn_stand")  # with their _in and _out


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render()
    parts = build_cat()
    scene = bpy.context.scene
    points = {}
    for name, (n, fn) in {**anims.ANIMS, **anims.TRANSITIONS}.items():
        if name.removesuffix("_in").removesuffix("_out") not in CLIPS:
            continue
        points[name] = []
        for i in range(n):
            R.apply_pose(parts["rig"], parts, fn(i / n))
            bpy.context.view_layer.update()
            v = world_to_camera_view(scene, scene.camera, parts["mouth"].matrix_world.translation)
            assert 0.0 < v.x < 1.0 and 0.0 < v.y < 1.0, f"{name} {i}: mouth out of the frame"
            points[name].append([round(v.x, 4), round(1.0 - v.y, 4)])
    with open(OUT, "w", newline="\n") as fh:
        fh.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in points.items()) + "\n}\n")
    print(f"[boca] {', '.join(f'{k} {len(v)}' for k, v in points.items())}", flush=True)


if __name__ == "__main__":
    main()
