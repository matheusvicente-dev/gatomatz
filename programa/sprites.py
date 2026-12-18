"""Cat sprites for the app: 27 animations + 38 transitions from the 3D render pack, and 8 3D reaction icons.

The Maine Coon is modelled and rendered in estudio-3d/ (cat3d.py anims) and packed by estudio-3d/pack.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import io
import math
from pathlib import Path
import sys
import zipfile

from PIL import Image, ImageFilter, ImageOps

# GatoMatz.exe unpacks imagens/ next to this code; in the source tree it is one folder up.
IMAGES_DIR: Path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "imagens"
PACK_DIR: Path = IMAGES_DIR / "gato"
VFX_DIR: Path = IMAGES_DIR / "reacoes"
TRAY_ICON_PATH: Path = IMAGES_DIR / "icone" / "gato.ico"

# Frame side in px. The cat fills about half the height: the rest is headroom for climbing and jumping.
SIZE_PRESETS: dict[str, int] = {
    "small": 110,
    "medium": 150,
    "large": 196,
}
DEFAULT_SIZE: str = "medium"

GROUND_Y_RATIO: float = 0.95
FLOOR_Y_RATIO: float = 0.98  # lowest paw pixel: the paws nearest the camera reach below the ground line

# Visible body (alpha > 40) of the poses that touch a screen edge: (first, last + 1) column over all their frames, as
# fractions of the frame width, facing right. The rest of the frame is transparent margin that may hang off the screen.
VISIBLE_X: dict[str, tuple[float, float]] = {
    "climb_edge": (0.153, 0.760),  # right: front paws on the wall
    "climb_edge_in": (0.112, 0.842),  # right: the nose, before rearing up
    "corner_stretch": (0.071, 0.847),  # left: rump and tail
    "edge_peek": (0.082, 0.872),  # right: the nose
    "edge_react": (0.071, 0.842),
    "scratch_edge": (0.148, 0.796),  # right: the claws
    "turn_stand": (0.112, 0.852),  # left: the tail, once turned away from the wall
}

ANIMATION_KEYS: tuple[str, ...] = (
    # Movements / Idle / Screen-Geometry (19)
    "idle_sit",
    "idle_look_around",
    "sit_transition",
    "walk",
    "trot_run",
    "climb_edge",
    "jump",
    "sleep",
    "groom",
    "dragged",
    "drag_lift",
    "taskbar_rest",
    "edge_peek",
    "corner_stretch",
    "edge_react",
    "scratch_edge",
    "play_yarn",
    "chase_butterfly",
    "loaf_knead",
    # Hover interactions (4)
    "hover_purr",
    "hover_curious",
    "hover_chase_paw",
    "hover_stretch",
    # Click interactions (4)
    "click_meow",
    "click_happy_hop",
    "click_belly_roll",
    "click_holy_blessing",
)

# Sprites are baked once at MASTER_FPS; lower FPS options just step over frames of the same pack.
MASTER_FPS: int = 144
FPS_OPTIONS: tuple[int, ...] = (24, 30, 60, 120, 144)
DEFAULT_FPS: int = 144

ANIM_FRAME_COUNTS: dict[str, int] = {
    "idle_sit": 192,
    "idle_look_around": 192,
    "sit_transition": 72,
    "walk": 128,
    "trot_run": 111,
    "climb_edge": 115,
    "jump": 144,
    "sleep": 270,
    "groom": 144,
    "dragged": 33,  # not timed: frame j = legs and tail trailing by s = (j - 16) / 16, s = +1 toward +x facing right
    "drag_lift": 49,  # not timed: frame i = lifted by the scruff i / 48, from standing to "dragged" frame 16
    "taskbar_rest": 227,
    "edge_peek": 157,
    "corner_stretch": 202,
    "edge_react": 144,
    "scratch_edge": 121,
    "play_yarn": 136,
    "chase_butterfly": 128,
    "loaf_knead": 144,
    "hover_purr": 195,
    "hover_curious": 180,
    "hover_chase_paw": 83,
    "hover_stretch": 202,
    "click_meow": 209,
    "click_happy_hop": 87,
    "click_belly_roll": 224,
    "click_holy_blessing": 267,
}

# Scruff held by the cursor, (x from the left, y from the top) as fractions of the frame facing right, for each
# drag_lift frame; the last one is also the pivot of every "dragged" frame, whose torso does not move.
# shortcut: placeholders read off the old standing and hanging frames, straight line between them; swap in the
# 49 pairs measured on the new renders.
DRAG_LIFT_PIVOTS: tuple[tuple[float, float], ...] = tuple(
    (0.65 + (0.50 - 0.65) * i / 48, 0.63 + (0.28 - 0.63) * i / 48) for i in range(49)
)
HANG_CENTRE_OF_MASS: tuple[float, float] = (0.565, 0.547)  # shortcut: alpha centroid of the old hanging frame

# In-between clips (TRANSITIONS in estudio-3d/anims.py); transitions.py decides when each one plays.
TRANSITION_FRAME_COUNTS: dict[str, int] = {
    "lie_down": 80,
    "turn_stand": 44,
    "turn_sit": 34,
    "walk_in": 32,
    "walk_out": 32,
    "trot_run_in": 28,
    "trot_run_out": 28,
    "dragged_out": 18,
    "idle_look_around_in": 34,
    "idle_look_around_out": 34,
    "groom_in": 44,
    "groom_out": 44,
    "chase_butterfly_in": 40,
    "chase_butterfly_out": 40,
    "loaf_knead_in": 26,
    "hover_purr_in": 32,
    "hover_purr_out": 32,
    "hover_curious_in": 34,
    "hover_curious_out": 34,
    "hover_chase_paw_in": 18,
    "hover_chase_paw_out": 18,
    "click_meow_in": 22,
    "click_holy_blessing_in": 32,
    "edge_peek_in": 40,
    "edge_peek_out": 40,
    "corner_stretch_in": 24,
    "hover_stretch_in": 24,
    "edge_react_in": 22,
    "scratch_edge_in": 64,
    "scratch_edge_out": 64,
    "play_yarn_in": 44,
    "play_yarn_out": 44,
    "click_happy_hop_in": 22,
    "click_happy_hop_out": 22,
    "sleep_in": 80,
    "click_belly_roll_in": 22,
    "climb_edge_in": 56,
    "climb_edge_out": 56,
}

VFX_KEYS: tuple[str, ...] = (
    "heart",
    "star",
    "note",
    "zzz",
    "question",
    "sparkle",
    "swish",
    "cross_glow",
)


def ground_y_for_size(size_px: int) -> int:
    """Return canonical ground baseline Y coordinate in target pixel space."""
    return int(round(size_px * GROUND_Y_RATIO))


@lru_cache(maxsize=4)
def _open_pack(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


@lru_cache(maxsize=400)
def _load_frame(path: str, anim: str, idx: int, mirrored: bool) -> Image.Image:
    with Image.open(io.BytesIO(_open_pack(path).read(f"{anim}/{idx:03d}.webp"))) as raw:
        frame = raw.convert("RGBA")
    return ImageOps.mirror(frame) if mirrored else frame


class _PackFrames(Sequence):
    """Frames of one animation, decoded on demand (all frames at once would use ~600 MB of RAM)."""

    def __init__(self, path: str, anim: str, mirrored: bool) -> None:
        self._key = (path, anim)
        self._mirrored = mirrored
        self._n = (ANIM_FRAME_COUNTS | TRANSITION_FRAME_COUNTS)[anim]

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Image.Image:
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        return _load_frame(*self._key, idx, self._mirrored)


def build_all_sprites(size_name: str = DEFAULT_SIZE) -> dict[str, dict[str, Sequence[Image.Image]]]:
    """All 27 animations + 38 transitions ('right' and mirrored 'left') from the 3D render pack."""
    path = str(PACK_DIR / f"{SIZE_PRESETS[size_name]}.zip")
    _open_pack(path)  # fail at startup, not mid-animation, when the pack is missing
    return {
        anim: {"right": _PackFrames(path, anim, False), "left": _PackFrames(path, anim, True)}
        for anim in (*ANIM_FRAME_COUNTS, *TRANSITION_FRAME_COUNTS)
    }


# ---------------------------------------------------------------------------
# Reaction icons rendered in 3D (estudio-3d/icons.py)
# ---------------------------------------------------------------------------

_VFX_LIGHT = {"sparkle": (232, 150, 30), "cross_glow": (236, 176, 80)}  # these glow; the rest cast a soft shadow


def build_vfx_sprites(size_name: str = DEFAULT_SIZE) -> dict[str, Image.Image]:
    icon_px = max(18, round(SIZE_PRESETS[size_name] * 0.14))
    pad = math.ceil(icon_px * 0.2)
    out = {}
    for key in VFX_KEYS:
        with Image.open(VFX_DIR / f"{key}.png") as raw:
            small = raw.convert("RGBa").resize((icon_px, icon_px), Image.Resampling.LANCZOS).convert("RGBA")
        icon = Image.new("RGBA", (icon_px + 2 * pad,) * 2)
        icon.paste(small, (pad, pad))
        strength = 1.0 if key in _VFX_LIGHT else 0.5
        aura = Image.new("RGBA", icon.size, _VFX_LIGHT.get(key, (24, 16, 10)))
        aura.putalpha(icon.getchannel("A").filter(ImageFilter.GaussianBlur(icon_px * 0.065)).point(lambda a: int(a * strength)))
        out[key] = Image.alpha_composite(aura, icon)
    return out
