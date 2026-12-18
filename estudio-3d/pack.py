"""Turn estudio-3d/renders (cat3d.py anims) into the app's images: imagens/gato/<size>.zip and imagens/icone/gato.ico.

Run with normal Python from anywhere: python estudio-3d/pack.py
While the render is still going, --parcial packs a preview: missing frames repeat the nearest finished one.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import sys
import zipfile

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "programa"))
from sprites import ANIM_FRAME_COUNTS, FLOOR_Y_RATIO, PACK_DIR, SIZE_PRESETS, TRANSITION_FRAME_COUNTS, TRAY_ICON_PATH  # noqa: E402

RENDERS = HERE / "renders"
ALPHA_FLOOR = 8  # drops shadow-catcher noise that would cover the whole frame


def edge_mask(res: int) -> Image.Image:
    """Fades the frame's sides out and hides what is pressed into the floor (seen edge-on), like the fur of a rolling cat."""
    side = [min(1.0, (x + 0.5) / (0.06 * res), (res - x - 0.5) / (0.12 * res)) for x in range(res)]
    down = [float(y < math.ceil(FLOOR_Y_RATIO * res)) for y in range(res)]
    mask = Image.new("L", (res, res))
    mask.putdata([round(255 * side[x] * down[y]) for y in range(res) for x in range(res)])
    return mask


def load_frame(open_id: str, closed_id: str, openness: float, mask: Image.Image) -> Image.Image:
    """Premultiplied, cleaned master frame; half-shut eyes are a mix of the open and closed renders."""
    frame = Image.open(RENDERS / f"{open_id}.png").convert("RGBa")
    if closed_id != open_id:
        frame = Image.blend(Image.open(RENDERS / f"{closed_id}.png").convert("RGBa"), frame, openness)
    return Image.merge("RGBa", [ImageChops.multiply(band, mask) for band in frame.split()])


def save_tray_icon() -> None:
    """Multi-resolution .ico for the tray, the shortcuts and the .exe, from the cat's portrait (gato.png)."""
    src = Image.open(TRAY_ICON_PATH.with_suffix(".png")).convert("RGBA")
    src = src.crop(src.getchannel("A").point(lambda a: 255 if a >= 64 else 0).getbbox())
    side = round(max(src.size) / 0.96)  # ~2% breathing room, still legible at 16 px
    square = Image.new("RGBA", (side, side))
    square.paste(src, ((side - src.width) // 2, (side - src.height) // 2))
    master = square.convert("RGBa").resize((256, 256), Image.Resampling.LANCZOS).convert("RGBA")  # premultiplied: no halos
    master.save(TRAY_ICON_PATH, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 256)])


def main() -> None:
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    recipes = {}
    for anim, count in (ANIM_FRAME_COUNTS | TRANSITION_FRAME_COUNTS).items():
        recipes[anim] = json.loads((RENDERS / f"{anim}.frames.json").read_text())
        assert len(recipes[anim]) == count, f"{anim}: {len(recipes[anim])} frames baked, app expects {count}"
        if "--parcial" in sys.argv:
            done = [r for r in enumerate(recipes[anim]) if all((RENDERS / f"{k}.png").exists() for k in r[1][:2])]
            recipes[anim] = [min(done, key=lambda r: abs(r[0] - i))[1] for i in range(count)]
    res = Image.open(RENDERS / f"{recipes['idle_sit'][0][0]}.png").width
    mask = edge_mask(res)
    floor = [round(max(0, a - ALPHA_FLOOR) * 255 / (255 - ALPHA_FLOOR)) for a in range(256)]  # ramp, not a cut: no outline

    tmp = {px: PACK_DIR / f"{px}.zip.tmp" for px in SIZE_PRESETS.values()}
    packs = {px: zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) for px, path in tmp.items()}
    encoded: dict[tuple, dict[int, bytes]] = {}  # repeated poses are encoded once
    for anim, recipe in recipes.items():
        for i, (open_id, closed_id, openness) in enumerate(recipe):
            key = (open_id, closed_id, openness)
            if key not in encoded:
                master = load_frame(*key, mask)
                encoded[key] = {}
                for px in packs:
                    r, g, b, a = master.resize((px, px), Image.Resampling.LANCZOS).convert("RGBA").split()
                    buf = io.BytesIO()
                    Image.merge("RGBA", (r, g, b, a.point(floor))).save(buf, "WEBP", quality=92, method=4)
                    encoded[key][px] = buf.getvalue()
            for px, pack in packs.items():
                pack.writestr(f"{anim}/{i:03d}.webp", encoded[key][px])
        print(anim, len(recipe), flush=True)
    for px, pack in packs.items():
        pack.close()
        os.replace(tmp[px], PACK_DIR / f"{px}.zip")
        print(f"{px}px: {(PACK_DIR / f'{px}.zip').stat().st_size / 1e6:.1f} MB")
    save_tray_icon()


if __name__ == "__main__":
    main()
