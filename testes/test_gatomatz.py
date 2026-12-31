"""Contract, behavior, and Win32 integration tests for GatoMatz. Run: python -m unittest discover -s testes"""

from __future__ import annotations

import gc
import math
import os
import re
import sys
import time
import tkinter as tk
import unittest
from unittest import mock

from PIL import Image, ImageChops, ImageOps

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.join(PROJECT_ROOT, "programa")
sys.path.insert(0, APP_DIR)
gc.disable()  # each test opens a Tk window; a background thread freeing an old one aborts Python (Tcl_AsyncDelete)

WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
WS_EX_NOACTIVATE = 0x08000000

EXPECTED_ANIMATIONS = (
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
    "hover_purr",
    "hover_curious",
    "hover_chase_paw",
    "hover_stretch",
    "click_meow",
    "click_happy_hop",
    "click_belly_roll",
    "click_holy_blessing",
    "hunt_wiggle",
    "wake_yawn",
    "edge_hide",
    "fall_twist",
    "dizzy",
    "hang_top",
    "box_sit",
    "eat",
)

EXPECTED_FRAME_COUNTS = {
    "idle_sit": 192,
    "idle_look_around": 192,
    "sit_transition": 72,
    "walk": 128,
    "trot_run": 111,
    "climb_edge": 115,
    "jump": 144,
    "sleep": 270,
    "groom": 144,
    "dragged": 33,
    "drag_lift": 49,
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
    "hunt_wiggle": 160,
    "wake_yawn": 216,
    "edge_hide": 200,
    "fall_twist": 72,
    "dizzy": 192,
    "hang_top": 200,
    "box_sit": 192,
    "eat": 144,
}

GROUNDED_ANIMATIONS = (
    "idle_sit",
    "idle_look_around",
    "sit_transition",
    "walk",
    "trot_run",
    "sleep",
    "groom",
    "taskbar_rest",
    "edge_peek",
    "corner_stretch",
    "edge_react",
    "scratch_edge",
    "play_yarn",
    "chase_butterfly",
    "loaf_knead",
    "hover_purr",
    "hover_curious",
    "hover_chase_paw",
    "hover_stretch",
    "click_meow",
    "click_holy_blessing",
    "eat",
)

EXPECTED_VFX = (
    "heart",
    "star",
    "note",
    "zzz",
    "question",
    "sparkle",
    "swish",
    "cross_glow",
)


def _foreground_bbox_and_area(
    img: Image.Image, alpha_threshold: int = 16
) -> tuple[tuple[int, int, int, int], int]:
    """Return bounding box (left, top, right, bottom_inclusive) and pixel area of visible RGBA pixels."""
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    w, h = rgba.size
    pix = rgba.load()
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    area = 0
    for y in range(h):
        for x in range(w):
            if pix[x, y][3] >= alpha_threshold:
                area += 1
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
    return (min_x, min_y, max_x, max_y), area


def _find_single_pixel_alpha_holes(
    img: Image.Image, solid_alpha: int = 180
) -> list[tuple[int, int]]:
    """Return isolated completely-transparent pinholes enclosed on all sides by solid pixels."""
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    w, h = rgba.size
    pix = rgba.load()
    holes: list[tuple[int, int]] = []
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if pix[x, y][3] == 0:
                if (
                    pix[x - 1, y][3] >= solid_alpha
                    and pix[x + 1, y][3] >= solid_alpha
                    and pix[x, y - 1][3] >= solid_alpha
                    and pix[x, y + 1][3] >= solid_alpha
                ):
                    holes.append((x, y))
    return holes


def _find_magenta_fringe(img: Image.Image) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Return visible foreground pixels that look like accidental magenta chroma fringe."""
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    w, h = rgba.size
    pix = rgba.load()
    bad = []
    for y in range(h):
        for x in range(w):
            r, g, b, a = pix[x, y]
            if a >= 16 and r >= 180 and g <= 70 and b >= 180:
                bad.append((x, y, (r, g, b, a)))
    return bad


def _sampled(frames, n: int = 8) -> list[Image.Image]:
    """n frames spread over the animation: these pixel checks are too slow for all 4151."""
    return [frames[i * len(frames) // n] for i in range(n)]


class TestSpritesContract(unittest.TestCase):
    """Verify the 3D sprite pack contract, proportions, VFX, and tray icon."""

    def test_size_presets_and_default(self) -> None:
        import sprites

        self.assertEqual(sprites.SIZE_PRESETS, {"small": 110, "medium": 150, "large": 196})
        self.assertEqual(sprites.DEFAULT_SIZE, "medium")

        for name, px in sprites.SIZE_PRESETS.items():
            pack = sprites.build_all_sprites(size_name=name)
            sample = pack["idle_sit"]["right"][0]
            self.assertEqual(sample.mode, "RGBA")
            self.assertEqual(sample.size, (px, px), f"Preset {name} gave wrong dimensions")

    def test_animations_complete_distinct_and_mirrored(self) -> None:
        import sprites

        self.assertEqual(set(sprites.ANIMATION_KEYS), set(EXPECTED_ANIMATIONS))
        self.assertEqual(len(sprites.ANIMATION_KEYS), 35)
        self.assertEqual(sprites.ANIM_FRAME_COUNTS, EXPECTED_FRAME_COUNTS)

        target_px = sprites.SIZE_PRESETS["medium"]
        expected_size = (target_px, target_px)
        all_sprites = sprites.build_all_sprites(size_name="medium")

        for anim in EXPECTED_ANIMATIONS:
            self.assertIn(anim, all_sprites, f"Missing animation {anim}")
            anim_dict = all_sprites[anim]
            self.assertIn("right", anim_dict, f"{anim} missing 'right' frames")
            self.assertIn("left", anim_dict, f"{anim} missing 'left' frames")

            right_frames = anim_dict["right"]
            left_frames = anim_dict["left"]
            expected_n = EXPECTED_FRAME_COUNTS[anim]
            if anim not in ("dragged", "drag_lift"):  # posed by the cursor, not played in time
                self.assertGreaterEqual(len(right_frames), sprites.MASTER_FPS // 2, f"{anim} is shorter than half a second")
            self.assertEqual(len(right_frames), expected_n, f"{anim} frame count mismatch")
            self.assertEqual(len(right_frames), len(left_frames), f"{anim} left/right frame count mismatch")
            right_frames, left_frames = _sampled(right_frames), _sampled(left_frames)

            for idx, (r_frame, l_frame) in enumerate(zip(right_frames, left_frames)):
                self.assertEqual(r_frame.mode, "RGBA", f"{anim}[{idx}] must be RGBA")
                self.assertEqual(r_frame.size, expected_size, f"{anim}[{idx}] wrong size")
                self.assertEqual(l_frame.mode, "RGBA")
                self.assertEqual(l_frame.size, expected_size)

                for cx, cy in ((0, 0), (target_px - 1, 0), (0, target_px - 1), (target_px - 1, target_px - 1)):
                    self.assertEqual(
                        r_frame.getpixel((cx, cy))[3],
                        0,
                        f"{anim}[{idx}] corner {(cx, cy)} must be transparent",
                    )

                holes = _find_single_pixel_alpha_holes(r_frame)
                self.assertEqual(
                    holes,
                    [],
                    f"{anim}[{idx}] has transparent 1-2px hole(s) enclosed in foreground: {holes}",
                )
                fringe = _find_magenta_fringe(r_frame)
                self.assertEqual(
                    fringe,
                    [],
                    f"{anim}[{idx}] has magenta fringe pixels: {fringe[:5]}",
                )

                # Left frame must be a clean horizontal mirror of right frame
                mirrored = ImageOps.mirror(r_frame)
                self.assertIsNone(
                    ImageChops.difference(mirrored, l_frame).getbbox(),
                    f"{anim}[{idx}] left frame is not an exact horizontal mirror of right frame",
                )

            # Pixel diff check: ensure consecutive frames are genuinely distinct
            distinct_pairs = 0
            for i in range(len(right_frames)):
                j = (i + 1) % len(right_frames)
                if ImageChops.difference(right_frames[i], right_frames[j]).getbbox() is not None:
                    distinct_pairs += 1
            self.assertGreaterEqual(
                distinct_pairs,
                len(right_frames) - 1,
                f"Animation {anim} has duplicate/static consecutive frames",
            )

    def test_proportional_consistency_baseline_and_area(self) -> None:
        import sprites

        target_px = sprites.SIZE_PRESETS["medium"]  # 150
        all_sprites = sprites.build_all_sprites(size_name="medium")
        baselines: dict[str, list[int]] = {}
        areas: dict[str, float] = {}
        widths: dict[str, float] = {}
        heights: dict[str, float] = {}

        for anim in EXPECTED_ANIMATIONS:
            frames = _sampled(all_sprites[anim]["right"])
            anim_areas = []
            anim_widths = []
            anim_heights = []
            anim_bottoms = []
            for frame in frames:
                (min_x, min_y, max_x, max_y), area = _foreground_bbox_and_area(frame)
                self.assertGreater(area, 160, f"{anim} has unreasonably tiny foreground area {area}")
                anim_areas.append(area)
                anim_widths.append(max_x - min_x + 1)
                anim_heights.append(max_y - min_y + 1)
                anim_bottoms.append(max_y)
            areas[anim] = sum(anim_areas) / len(anim_areas)
            widths[anim] = sum(anim_widths) / len(anim_widths)
            heights[anim] = sum(anim_heights) / len(anim_heights)
            if anim in GROUNDED_ANIMATIONS:
                baselines[anim] = anim_bottoms

        self.assertEqual(sprites.GROUND_Y_RATIO, 0.95)
        expected_ground_y = sprites.ground_y_for_size(target_px)
        for anim, b_list in baselines.items():
            for f_idx, bottom_y in enumerate(b_list):
                self.assertLessEqual(
                    abs(bottom_y - expected_ground_y),
                    0.04 * target_px,
                    f"Grounded pose {anim}[{f_idx}] bottom_y={bottom_y} deviates >4% from ground_y_for_size({target_px})={expected_ground_y}",
                )

        # Side-profile walk/trot_run sprites must have a compact feline muzzle (no elongated dog beak)
        for anim in ("walk", "trot_run"):
            for f_idx, frame in enumerate(_sampled(all_sprites[anim]["right"])):
                pix = frame.load()
                rows: dict[int, tuple[int, int]] = {}
                for y in range(target_px):
                    xs = [x for x in range(target_px) if pix[x, y][3] >= 180]
                    if xs:
                        rows[y] = (min(xs), max(xs))
                head_ys = [y for y in sorted(rows) if y <= int(target_px * 0.65)]
                self.assertTrue(head_ys, f"{anim}[{f_idx}] missing head rows")
                max_face_x = max(rows[y][1] for y in head_ys)
                eye_band_ys = [
                    y for y in head_ys if int(target_px * 0.55) <= y <= int(target_px * 0.59)
                ]
                self.assertTrue(eye_band_ys, f"{anim}[{f_idx}] missing eye band rows")
                eye_band_x = max(rows[y][1] for y in eye_band_ys)
                protrusion = max_face_x - eye_band_x
                near_tip_rows = sum(1 for y in head_ys if rows[y][1] >= max_face_x - 3)
                self.assertLessEqual(
                    protrusion,
                    0.06 * target_px,
                    f"{anim}[{f_idx}] protrudes {protrusion}px past eye band (dog-snout regression)",
                )
                self.assertGreaterEqual(
                    near_tip_rows,
                    5,
                    f"{anim}[{f_idx}] front muzzle profile too thin/beak-like ({near_tip_rows} rows)",
                )

        ref_area = areas["idle_sit"]
        for anim, avg_area in areas.items():
            ratio = avg_area / ref_area
            self.assertGreaterEqual(ratio, 0.45, f"{anim} looks too shrunk compared to idle_sit (ratio={ratio:.2f})")
            self.assertLessEqual(ratio, 1.85, f"{anim} looks ballooned/chubby compared to idle_sit (ratio={ratio:.2f})")
            self.assertLessEqual(widths[anim], target_px - 2, f"{anim} width {widths[anim]:.1f} overflows frame")
            self.assertLessEqual(heights[anim], target_px - 2, f"{anim} height {heights[anim]:.1f} overflows frame")

    def test_v5_yarn_and_butterfly_prop_pixels(self) -> None:
        import sprites

        target_px = sprites.SIZE_PRESETS["medium"]
        all_sprites = sprites.build_all_sprites(size_name="medium")
        for f_idx, frame in enumerate(_sampled(all_sprites["play_yarn"]["right"])):
            pix = frame.load()
            coral_pixels = sum(
                1
                for y in range(target_px)
                for x in range(target_px)
                for r, g, b, a in (pix[x, y],)
                if a >= 40 and r >= 165 and g <= 155 and b <= 135 and (r - b) >= 75
            )
            self.assertGreaterEqual(
                coral_pixels,
                10,
                f"play_yarn[{f_idx}] missing vibrant coral yarn pixels (found {coral_pixels})",
            )

        for f_idx, frame in enumerate(_sampled(all_sprites["chase_butterfly"]["right"])):
            pix = frame.load()
            gold_pixels = sum(
                1
                for y in range(int(target_px * 0.65))
                for x in range(target_px // 2, target_px)
                for r, g, b, a in (pix[x, y],)
                if a >= 40 and r >= 210 and g >= 170 and b <= 170
            )
            sky_pixels = sum(
                1
                for y in range(int(target_px * 0.65))
                for x in range(target_px // 2, target_px)
                for r, g, b, a in (pix[x, y],)
                if a >= 40 and b >= 165 and r <= 200 and g >= 125
            )
            self.assertGreaterEqual(
                gold_pixels,
                4,
                f"chase_butterfly[{f_idx}] missing golden butterfly pixels (found {gold_pixels})",
            )
            self.assertGreaterEqual(
                sky_pixels,
                3,
                f"chase_butterfly[{f_idx}] missing sky-blue butterfly pixels (found {sky_pixels})",
            )

    def test_vfx_sprites_and_tray_icon(self) -> None:
        import sprites

        vfx = sprites.build_vfx_sprites(size_name="medium")
        self.assertEqual(set(vfx.keys()), set(EXPECTED_VFX))
        for key in EXPECTED_VFX:
            self.assertIn(key, vfx, f"Missing VFX sprite {key}")
            img = vfx[key]
            self.assertEqual(img.mode, "RGBA", f"VFX {key} must be RGBA")
            w, h = img.size
            for cx, cy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                self.assertEqual(
                    img.getpixel((cx, cy))[3],
                    0,
                    f"VFX {key} corner {(cx, cy)} must have alpha == 0",
                )
            pix = img.load()
            opaque_count = 0
            for py in range(h):
                for px in range(w):
                    r, g, b, a = pix[px, py]
                    self.assertTrue(0 <= a <= 255)
                    if a >= 128:
                        opaque_count += 1
            self.assertGreater(opaque_count, 6, f"VFX {key} has no visible opaque pixels")

        ico_path = str(sprites.TRAY_ICON_PATH)
        self.assertTrue(os.path.isfile(ico_path), f"Missing tray icon at {ico_path}")
        with Image.open(ico_path) as ico:
            self.assertEqual(ico.format, "ICO")
            self.assertGreaterEqual(ico.size[0], 16)
            self.assertGreaterEqual(ico.size[1], 16)

    def test_sprite_packs_hold_every_frame(self) -> None:
        import zipfile
        import sprites

        expected = {
            f"{anim}/{i:03d}.webp"
            for anim, n in (EXPECTED_FRAME_COUNTS | sprites.TRANSITION_FRAME_COUNTS).items()
            for i in range(n)
        }
        for px in sprites.SIZE_PRESETS.values():
            with zipfile.ZipFile(sprites.PACK_DIR / f"{px}.zip") as pack:
                self.assertEqual(set(pack.namelist()), expected, f"{px}px pack is incomplete")
                self.assertIsNone(pack.testzip())

    def test_wall_pose_extents_match_the_pack(self) -> None:
        import sprites

        for size_name, px in sprites.SIZE_PRESETS.items():
            frames = sprites.build_all_sprites(size_name)
            for anim, (left, right) in sprites.VISIBLE_X.items():
                boxes = [f.getchannel("A").point(lambda a: 255 * (a > 40)).getbbox() for f in frames[anim]["right"]]
                slack = 0.5 if px == 196 else 3.0  # measured on the 196 px pack; resizing fades the whisker tips
                self.assertAlmostEqual(min(b[0] for b in boxes), left * px, delta=slack, msg=f"{px}px {anim} left")
                self.assertAlmostEqual(max(b[2] for b in boxes), right * px, delta=slack, msg=f"{px}px {anim} right")
            for k, (left, right) in enumerate(sprites.DRAG_LIFT_VISIBLE_X):
                box = frames["drag_lift"]["right"][4 * k].getchannel("A").point(lambda a: 255 * (a > 40)).getbbox()
                self.assertAlmostEqual(box[0], left * px, delta=slack + 0.5, msg=f"{px}px drag_lift[{4 * k}] left")
                self.assertAlmostEqual(box[2], right * px, delta=slack + 0.5, msg=f"{px}px drag_lift[{4 * k}] right")
            self.assertEqual(4 * k, sprites.ANIM_FRAME_COUNTS["drag_lift"] - 1)

    def test_animation_speed_is_the_same_at_every_fps_option(self) -> None:
        import brain
        import sprites
        import win_screen

        self.assertEqual(sprites.FPS_OPTIONS, (24, 30, 60, 120, 144))
        for fps in sprites.FPS_OPTIONS:
            cat = brain.CatBrain(win_screen.get_screen_metrics(), 136, 136)
            cat._enter_pose("taskbar_sleep", "sleep", 5.0)
            seen = [cat.tick(1.0 / fps).frame_idx for _ in range(fps)]
            count = EXPECTED_FRAME_COUNTS["sleep"]
            self.assertLessEqual(abs(seen[-1] - sprites.MASTER_FPS % count), 1, f"{fps} fps plays at the wrong speed")
            steps = {(b - a) % count for a, b in zip(seen, seen[1:])}
            self.assertLessEqual(steps, {144 // fps, 144 // fps + 1}, f"{fps} fps repeats or skips frames")


class TestWinScreenAndNoWindowEnumeration(unittest.TestCase):
    """Verify screen/taskbar metrics, window ledges, and that other windows are only ever read."""

    def test_get_screen_metrics_valid(self) -> None:
        import win_screen

        metrics = win_screen.get_screen_metrics()
        self.assertIsInstance(metrics, win_screen.ScreenMetrics)
        self.assertGreater(metrics.screen_w, 0)
        self.assertGreater(metrics.screen_h, 0)
        self.assertGreater(metrics.work_right, metrics.work_left)
        self.assertGreater(metrics.work_bottom, metrics.work_top)
        self.assertGreater(metrics.taskbar_right, metrics.taskbar_left)
        self.assertGreater(metrics.taskbar_bottom, metrics.taskbar_top)
        self.assertIsInstance(metrics.taskbar_visible, bool)
        self.assertIsInstance(metrics.taskbar_auto_hidden, bool)
        self.assertEqual(len(metrics.live_tray_rect), 4)

        live_rect = win_screen.get_live_taskbar_rect()
        self.assertEqual(len(live_rect), 4)
        self.assertIsInstance(win_screen.is_desktop_foreground(), bool)
        self.assertIsInstance(win_screen.is_foreground_fullscreen(metrics.screen_w, metrics.screen_h), bool)

    def test_windows_of_other_programs_inside_the_taskbar_count_as_icons(self) -> None:
        import win_screen

        shell, other = 10, 20
        children = {  # hwnd: (owner pid, visible, left, right); every one is 48 px high
            1: (other, True, 1421, 1630),
            2: (shell, True, 900, 1000),  # Explorer's own are read elsewhere
            3: (other, False, 200, 400),  # e.g. the player closed to the tray
            4: (win_screen._OWN_PID, True, 500, 600),
            5: (other, True, 0, 1920),  # covers the whole bar: not an icon
            6: (other, True, 1700, 1705),
        }
        order = list(children)

        class FakeUser32:
            @staticmethod
            def FindWindowExW(_parent, after, _cls, _title):
                return next(iter(order[order.index(after) + 1 :] if after else order), None)

            @staticmethod
            def GetWindowThreadProcessId(hwnd, pid):
                pid._obj.value = children[hwnd][0] if hwnd in children else shell

            @staticmethod
            def IsWindowVisible(hwnd):
                return children[hwnd][1]

            @staticmethod
            def GetWindowRect(hwnd, rect):
                rect._obj.left, rect._obj.right = children[hwnd][2:]
                return True

        with mock.patch.object(win_screen, "_user32", FakeUser32):
            zones = win_screen._guest_zones_inside_taskbar(99, 1032, 1080, 1920)
        self.assertEqual(zones, [(1421, 1032, 1630, 1080)])

    def test_window_enumeration_is_confined_and_read_only(self) -> None:
        # Only win_screen.py may list other windows (for ledges), and it may only read them:
        # never their titles, never move, focus, resize, close or message them.
        enumerate_ = ("EnumWindows", "EnumChildWindows", "EnumThreadWindows", "EnumDesktopWindows")
        touch = (
            "GetWindowText", "InternalGetWindowText", "SetWindowPos", "MoveWindow", "SetForegroundWindow",
            "BringWindowToTop", "SetActiveWindow", "SetFocus", "ShowWindow", "SetWindowPlacement",
            "SetWindowLong", "SetParent", "SendMessage", "PostMessage", "CloseWindow", "DestroyWindow",
        )
        for fname in (
            "sprites.py",
            "brain.py",
            "win_screen.py",
            "win_window.py",
            "win_tray.py",
            "ui_menu.py",
            "main.py",
            "install_shortcuts.py",
            "transitions.py",
            "routine.py",
            "sounds.py",
            "updates.py",
        ):
            with open(os.path.join(APP_DIR, fname), "r", encoding="utf-8") as fh:
                src = fh.read()
            banned = touch if fname == "win_screen.py" else (*enumerate_, "GetWindowText")
            for symbol in banned:
                self.assertNotIn(symbol, src, f"{fname} uses {symbol}; other windows are only read, in win_screen.py")

    def test_ledges_from_windows_occlusion(self) -> None:
        from win_screen import _ledges_from_windows as ledges

        work, band = (0, 0, 1920, 1040), 100
        win = (200, 400, 1000, 900, 7)  # (left, top, right, bottom, hwnd), topmost first
        self.assertEqual(ledges([win], work, band), ((200, 1000, 400, 7),))
        # partial cover from the left, a split in two, and a full cover
        self.assertEqual(ledges([(0, 300, 500, 800, 1), win], work, band)[-1], (500, 1000, 400, 7))
        self.assertEqual(
            ledges([(400, 350, 600, 700, 0), win], work, band), ((200, 400, 400, 7), (600, 1000, 400, 7))
        )
        self.assertEqual(ledges([(100, 300, 1100, 950, 0), win], work, band), ())
        # a window whose bottom reaches the band above the edge blocks it; one ending above the band or
        # starting below the edge does not; a window lower in z-order never covers a higher one
        self.assertEqual(ledges([(300, 100, 700, 301, 0), win], work, band), ((200, 300, 400, 7), (700, 1000, 400, 7)))
        self.assertEqual(ledges([(300, 100, 700, 300, 0), win], work, band), ((200, 1000, 400, 7),))
        self.assertEqual(ledges([(300, 401, 700, 800, 0), win], work, band), ((200, 1000, 400, 7),))
        self.assertEqual(ledges([win, (0, 300, 1920, 1000, 0)], work, band), ((200, 1000, 400, 7),))
        # a stack: A on top, B behind it (edge higher), C at the back losing both covered parts
        a, b, c = (100, 500, 900, 1000, 1), (300, 300, 1200, 900, 2), (0, 600, 1500, 1000, 3)
        self.assertEqual(
            ledges([a, b, c], work, band),
            ((300, 1200, 300, 2), (100, 900, 500, 1), (0, 100, 600, 3), (1200, 1500, 600, 3)),
        )
        # leftovers under 60 px are dropped; narrow windows and occluder-only windows give no edge
        self.assertEqual(ledges([(259, 350, 1000, 700, 0), win], work, band), ())
        self.assertEqual(ledges([(260, 350, 1000, 700, 0), win], work, band), ((200, 260, 400, 7),))
        self.assertEqual(ledges([(500, 400, 619, 900, 5), (500, 400, 900, 900, 0)], work, band), ())
        # clipped to the work area; no edge too close to the top for the cat, or below the work area
        self.assertEqual(ledges([(-200, 400, 300, 900, 4), (1800, 400, 2400, 900, 5)], work, band),
                         ((0, 300, 400, 4), (1800, 1920, 400, 5)))
        self.assertEqual(ledges([(200, 99, 1000, 900, 7)], work, band), ())
        self.assertEqual(ledges([(200, 100, 1000, 900, 7)], work, band), ((200, 1000, 100, 7),))
        self.assertEqual(ledges([(200, 1040, 1000, 1200, 7)], work, band), ())

    def test_live_window_ledges_are_cheap_and_inside_the_work_area(self) -> None:
        import win_screen

        m = win_screen.get_screen_metrics()
        t0 = time.perf_counter()
        found = win_screen.get_window_ledges(m, 136)
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(list(found), sorted(found, key=lambda s: (s[2], s[0])))
        for left, right, top, hwnd in found:
            self.assertTrue(m.work_left <= left < right <= m.work_right and hwnd)
            self.assertGreaterEqual(right - left, win_screen.MIN_LEDGE_SEGMENT_W)
            self.assertTrue(m.work_top + 136 <= top < m.work_bottom)


class TestCatBrainV2Contract(unittest.TestCase):
    """Verify speeds, stationary mode, screen-geometry behaviors, hover/click, and bounds."""

    def _make_metrics(self):
        import win_screen

        return win_screen.ScreenMetrics(
            screen_w=1920,
            screen_h=1080,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1032,
            taskbar_left=0,
            taskbar_top=1032,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=True,
            taskbar_auto_hidden=False,
            live_tray_rect=(0, 1032, 1920, 1080),
        )

    def _make_autohide_metrics(self):
        import win_screen

        return win_screen.ScreenMetrics(
            screen_w=1920,
            screen_h=1080,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1080,
            taskbar_left=0,
            taskbar_top=1078,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=False,
            taskbar_auto_hidden=True,
            live_tray_rect=(0, 1078, 1920, 1080),
        )

    def test_true_floor_y_autohide_and_visible_taskbar(self) -> None:
        from brain import CatBrain
        import sprites

        ground_px = round(72 * sprites.FLOOR_Y_RATIO)

        # Auto-hidden taskbar (work_bottom == 1080): initial paws must sit flush at 1080 (+-2px)
        autohide_metrics = self._make_autohide_metrics()
        cat_auto = CatBrain(autohide_metrics, sprite_w=72, sprite_h=72)
        st_auto = cat_auto.tick(0.016)
        paws_auto = st_auto.y + ground_px
        self.assertLessEqual(
            abs(paws_auto - 1080),
            2,
            f"Auto-hide floor paws at {paws_auto} (y={st_auto.y}, ground_px={ground_px}), expected flush at 1080",
        )

        # Stay on floor in taskbar_only mode on auto-hide screen
        cat_auto.set_mode("taskbar_only")
        for _ in range(120):
            st_floor = cat_auto.tick(0.05)
            self.assertLessEqual(abs((st_floor.y + ground_px) - 1080), 2)

        # Visible taskbar (work_bottom == 1032): initial paws rest flush at 1032 (+-2px)
        vis_metrics = self._make_metrics()
        cat_vis = CatBrain(vis_metrics, sprite_w=72, sprite_h=72)
        st_vis = cat_vis.tick(0.016)
        paws_vis = st_vis.y + ground_px
        self.assertLessEqual(
            abs(paws_vis - 1032),
            2,
            f"Visible-taskbar floor paws at {paws_vis}, expected flush at 1032",
        )

    def test_walk_and_trot_speeds(self) -> None:
        import brain as brain_mod
        from brain import CatBrain

        self.assertGreaterEqual(brain_mod.TASKBAR_WALK_SPEED, 105.0)
        self.assertLessEqual(brain_mod.TASKBAR_WALK_SPEED, 130.0)
        self.assertGreaterEqual(brain_mod.DESKTOP_WALK_SPEED, 115.0)
        self.assertLessEqual(brain_mod.DESKTOP_WALK_SPEED, 145.0)
        self.assertLessEqual(brain_mod.TROT_RUN_SPEED, 165.0)

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=104, sprite_h=104)
        cat.set_mode("roam_all")

        dt = 0.05
        seg_phase = None
        seg_start = None
        seg_ticks = 0
        prev_pos = None
        segment_speeds: dict[str, list[float]] = {"taskbar_walk": [], "desktop_walk": [], "desktop_trot": []}
        trot_distances: list[float] = []

        for _ in range(1800):
            st = cat.tick(dt)
            phase = cat._auto_phase
            if phase != seg_phase:
                if seg_phase in segment_speeds and seg_ticks >= 4 and prev_pos is not None and seg_start is not None:
                    dist = ((prev_pos[0] - seg_start[0]) ** 2 + (prev_pos[1] - seg_start[1]) ** 2) ** 0.5
                    dur = (seg_ticks - 1) * dt
                    if dist > 20.0 and dur > 0.0:
                        segment_speeds[seg_phase].append(dist / dur)
                        if seg_phase == "desktop_trot":
                            trot_distances.append(dist)
                seg_phase = phase
                seg_start = (st.x, st.y)
                seg_ticks = 1
            else:
                seg_ticks += 1
            prev_pos = (st.x, st.y)

        all_walks = segment_speeds["taskbar_walk"] + segment_speeds["desktop_walk"]
        self.assertTrue(all_walks, "Never observed complete walk segment")
        for spd in segment_speeds["taskbar_walk"]:
            self.assertGreaterEqual(spd, 100.0)
            self.assertLessEqual(spd, 130.0)
        for spd in segment_speeds["desktop_walk"]:
            self.assertGreaterEqual(spd, 110.0)
            self.assertLessEqual(spd, 145.0)
        self.assertTrue(segment_speeds["desktop_trot"], "Never observed complete trot_run segment")
        for spd in segment_speeds["desktop_trot"]:
            self.assertLessEqual(spd, 165.0, f"Trot segment speed too fast: {spd:.1f}")
        for dist in trot_distances:
            self.assertLessEqual(dist, 422.0, f"Trot segment distance exceeded 420px cap: {dist:.1f}")

    def test_stationary_mode_zero_drift_and_interactions(self) -> None:
        from brain import CatBrain, HOVER_INTERACTIONS, CLICK_INTERACTIONS

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=72, sprite_h=72)
        cat.set_stationary(True)
        self.assertTrue(cat.stationary)

        base = cat.tick(0.033)
        start_x, start_y = base.x, base.y
        self.assertTrue(base.stationary)

        observed_anims = set()
        for _ in range(200):
            st = cat.tick(0.1)
            self.assertEqual((st.x, st.y), (start_x, start_y), "Cat drifted while stationary=True")
            self.assertTrue(st.stationary)
            observed_anims.add(st.anim)

        allowed_stationary = {
            "idle_sit",
            "idle_look_around",
            "groom",
            "taskbar_rest",
            "loaf_knead",
            "sleep",
            "sit_transition",
        }
        self.assertTrue(
            observed_anims.issubset(allowed_stationary),
            f"Unexpected non-stationary anims while stationary: {observed_anims - allowed_stationary}",
        )
        self.assertGreaterEqual(len(observed_anims), 2, "Stationary cat did not cycle subtle poses")

        # Hover & click still work in place without x drift
        chosen_hover = cat.on_hover_enter(start_x + 20, start_y + 20)
        self.assertIn(chosen_hover, HOVER_INTERACTIONS)
        st_h = cat.tick(0.033)
        self.assertEqual(st_h.x, start_x)

        chosen_click = cat.on_click(start_x + 20, start_y + 20)
        self.assertIn(chosen_click, CLICK_INTERACTIONS)
        for _ in range(90):
            st_c = cat.tick(0.033)
            self.assertEqual(st_c.x, start_x)
        # After click (including click_happy_hop) finishes, y returns cleanly to start_y
        self.assertEqual(st_c.y, start_y)

        # Drag & release while stationary=True stays parked at released (x, y)
        cat.on_drag_start(start_x + 20, start_y + 20)
        cat.on_drag_move(640, 420)
        for _ in range(10):  # lifted by the scruff, then hanging
            dragged = cat.tick(0.033)
        self.assertEqual(dragged.anim, "dragged")
        parked_pos = (dragged.x, dragged.y)
        cat.on_drag_end()
        for _ in range(60):
            after = cat.tick(0.05)
            self.assertEqual((after.x, after.y), parked_pos, "Stationary cat fell/drifted after drag release")

    def test_screen_geometry_states_reachable_and_600_ticks_in_bounds(self) -> None:
        import brain
        from brain import CatBrain
        import sprites

        metrics = self._make_metrics()
        sprite_w, sprite_h = 72, 72
        ground_px = round(sprite_h * sprites.FLOOR_Y_RATIO)
        paws = sprites.VISIBLE_X["climb_edge"][1] * sprite_w  # climbing hangs the most transparent margin off the screen
        cat = CatBrain(metrics, sprite_w=sprite_w, sprite_h=sprite_h)
        cat.set_mode("roam_all")

        observed = set()
        # Run 600 ticks strictly checking bounds, plus continue up to 3600 ticks to cover stochastic geometry states
        for step in range(3600):
            st = cat.tick(0.1)
            self.assertIn(st.anim, sprites.ANIMATION_KEYS)
            self.assertIn(st.facing, ("left", "right"))
            if cat._auto_phase not in brain._OFFSCREEN_PHASES:  # hides there on purpose
                self.assertGreaterEqual(st.x, paws - sprite_w - 1)
                self.assertLessEqual(st.x, metrics.screen_w - paws + 1)
            self.assertGreaterEqual(st.y, -round(sprites.HANG_TOP_GRIP_Y * sprite_h))  # hanging from the very top
            self.assertLessEqual(st.y, metrics.screen_h - ground_px)
            observed.add(st.anim)
            if step == 599:
                self.assertGreaterEqual(len(observed), 3)

        for geom_state in ("edge_peek", "taskbar_rest", "corner_stretch", "edge_react", "idle_look_around"):
            self.assertIn(
                geom_state,
                observed,
                f"Screen-geometry state {geom_state} was never reached during roaming (observed: {sorted(observed)})",
            )

    def test_hover_click_cycles_and_summon(self) -> None:
        from brain import CatBrain, HOVER_INTERACTIONS, CLICK_INTERACTIONS

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=72, sprite_h=72)

        hover_seen = []
        for i in range(8):
            for _ in range(60):
                cat.tick(0.033)
            chosen = cat.on_hover_enter(400 + i * 5, 800)
            self.assertIn(chosen, HOVER_INTERACTIONS)
            if hover_seen:
                self.assertNotEqual(chosen, hover_seen[-1])
            hover_seen.append(chosen)
        self.assertEqual(set(hover_seen[:4]), set(HOVER_INTERACTIONS))

        click_seen = []
        for i in range(8):
            chosen = cat.on_click(400 + i * 5, 800)
            self.assertIn(chosen, CLICK_INTERACTIONS)
            if click_seen:
                self.assertNotEqual(chosen, click_seen[-1])
            click_seen.append(chosen)
        self.assertEqual(set(click_seen[:4]), set(CLICK_INTERACTIONS))

        cat.on_summon(target_x=500, target_y=500)
        st = cat.tick(0.033)
        self.assertGreaterEqual(st.x, 0)
        self.assertLessEqual(st.x, metrics.screen_w - 72)

    def test_zero_backwards_walking_under_hostile_hover(self) -> None:
        from brain import CatBrain, _HORIZONTAL_LOCOMOTION_PHASES

        metrics = self._make_metrics()
        for mode in ("roam_all", "taskbar_only"):
            cat = CatBrain(metrics, sprite_w=72, sprite_h=72)
            cat.set_mode(mode)
            prev_x = cat.tick(0.05).x
            last_hover: tuple[int, int] | None = None

            for step in range(1500):
                if step % 15 == 0:
                    behind_x = max(0, int(cat.x) - 120) if cat.facing == "right" else min(metrics.screen_w - 1, int(cat.x) + 192)
                    behind_y = int(cat.y) + 36
                    cat.on_hover_move(behind_x, behind_y)
                    last_hover = (behind_x, behind_y)
                mx, my = last_hover if last_hover is not None else (None, None)
                st = cat.tick(0.05)
                dx = st.x - prev_x
                in_locomotion = (
                    st.anim in ("walk", "trot_run")
                    or cat._auto_phase in _HORIZONTAL_LOCOMOTION_PHASES
                )
                if in_locomotion:
                    if dx > 0.5:
                        self.assertEqual(
                            st.facing,
                            "right",
                            f"Moonwalk in {mode} tick {step}: dx={dx}, facing={st.facing}, anim={st.anim}, phase={cat._auto_phase}",
                        )
                    elif dx < -0.5:
                        self.assertEqual(
                            st.facing,
                            "left",
                            f"Moonwalk in {mode} tick {step}: dx={dx}, facing={st.facing}, anim={st.anim}, phase={cat._auto_phase}",
                        )
                prev_x = st.x

    def test_v5_new_behaviors_reachable_and_in_bounds(self) -> None:
        import brain
        from brain import CatBrain
        import sprites

        metrics = self._make_metrics()
        sprite_w, sprite_h = 72, 72
        ground_px = round(sprite_h * sprites.FLOOR_Y_RATIO)
        paws = sprites.VISIBLE_X["climb_edge"][1] * sprite_w

        cat = CatBrain(metrics, sprite_w=sprite_w, sprite_h=sprite_h)
        cat.set_mode("roam_all")

        observed = set()
        wall_poses: set[str] = set()
        for _ in range(4500):
            st = cat.tick(0.1)
            if cat._auto_phase not in brain._OFFSCREEN_PHASES:  # hides there on purpose
                self.assertGreaterEqual(st.x, paws - sprite_w - 1)
                self.assertLessEqual(st.x, metrics.screen_w - paws + 1)
            self.assertGreaterEqual(st.y, -round(sprites.HANG_TOP_GRIP_Y * sprite_h))  # hanging from the very top
            self.assertLessEqual(st.y, metrics.screen_h - ground_px)
            observed.add(st.anim)
            if st.anim in ("edge_peek", "edge_react", "scratch_edge", "corner_stretch") and cat._auto_phase == st.anim:
                # The visible body (claws, nose, rump) touches the screen edge, without being cut by it
                left, right = sprites.VISIBLE_X[st.anim]
                if st.facing == "left":
                    left, right = 1.0 - right, 1.0 - left
                gaps = (st.x + left * sprite_w, metrics.screen_w - st.x - right * sprite_w)
                self.assertLessEqual(abs(min(gaps)), 1.0, f"{st.anim} facing {st.facing} at x={st.x}: {gaps}")
                wall_poses.add(st.anim)

        for new_anim in ("scratch_edge", "play_yarn", "chase_butterfly", "loaf_knead"):
            self.assertIn(
                new_anim,
                observed,
                f"v5 animation {new_anim} was never triggered during roaming (observed: {sorted(observed)})",
            )
        self.assertEqual(wall_poses, {"edge_peek", "edge_react", "scratch_edge", "corner_stretch"})


class TestWin32WindowTrayAndAppContract(unittest.TestCase):
    """Verify Win32 non-activating styles, Z-order modes, tray icon lifecycle, and no .lift() calls."""

    def test_main_contains_no_lift_or_unconditional_topmost(self) -> None:
        main_path = os.path.join(APP_DIR, "main.py")
        with open(main_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertIsNone(
            re.search(r"\.lift\s*\(", src),
            "main.py must NOT contain any .lift() calls",
        )
        self.assertNotIn(
            'wm_attributes("-topmost", True)',
            src,
            "main.py must NOT set -topmost True via Tkinter",
        )

    def test_system_tray_icon_starts_and_stops_cleanly(self) -> None:
        import sprites
        from win_tray import SystemTrayIcon, TrayState

        ico_path = str(sprites.TRAY_ICON_PATH)
        actions = []
        tray_auto = SystemTrayIcon(
            icon_path=ico_path,
            tooltip="GatoMatz Test",
            on_action=lambda name, val: actions.append((name, val)),
            get_state=lambda: TrayState(
                summoned=False,
                stationary=False,
                mode="roam_all",
                size_name="large",
                auto_size=True,
            ),
        )
        started = tray_auto.start()
        self.assertTrue(started, "SystemTrayIcon.start() returned False with auto_size=True")
        time.sleep(0.15)
        tray_auto.stop()

        tray_manual = SystemTrayIcon(
            icon_path=ico_path,
            tooltip="GatoMatz Test Manual",
            on_action=lambda name, val: actions.append((name, val)),
            get_state=lambda: TrayState(
                summoned=True,
                stationary=True,
                mode="taskbar_only",
                size_name="small",
                auto_size=False,
            ),
        )
        self.assertTrue(tray_manual.start(), "SystemTrayIcon.start() returned False with auto_size=False")
        time.sleep(0.15)
        tray_manual.stop()

    def test_gatomatz_app_window_styles_zorder_and_tray_shutdown(self) -> None:
        from unittest.mock import patch
        from main import GatoMatzApp

        app = GatoMatzApp(size_name="medium", enable_tray=True, persist_settings=False)
        try:
            app.root.update_idletasks()
            app.root.update()

            # Verify 32-bit RGBA layered window contract and mode labels
            self.assertEqual(app.pad_bottom, 4)
            self.assertEqual(len(app.vfx_photos), len(EXPECTED_VFX))
            self.assertTrue(app.window_ctrl.is_layered(), "Window must use WS_EX_LAYERED for UpdateLayeredWindow")
            self.assertIsNotNone(app._last_composite_img)
            self.assertEqual(app._last_composite_img.mode, "RGBA")
            self.assertEqual(app._last_composite_img.size, (app.canvas_w, app.canvas_h))
            with open(os.path.join(APP_DIR, "win_tray.py"), "r", encoding="utf-8") as fh:
                tray_src = fh.read()
            self.assertIn("Tela toda (Área de Trabalho)", tray_src)
            self.assertIn("Só no chão da tela", tray_src)
            self.assertIn("Automático (Grande no Desktop)", tray_src)

            exstyle = app.window_ctrl.get_exstyle()
            self.assertTrue(
                bool(exstyle & WS_EX_NOACTIVATE),
                f"WS_EX_NOACTIVATE missing in exstyle=0x{exstyle:08x}",
            )
            self.assertTrue(
                bool(exstyle & WS_EX_TOOLWINDOW),
                f"WS_EX_TOOLWINDOW missing in exstyle=0x{exstyle:08x}",
            )
            self.assertFalse(
                bool(exstyle & WS_EX_APPWINDOW),
                f"WS_EX_APPWINDOW should be cleared in exstyle=0x{exstyle:08x}",
            )
            self.assertTrue(app.window_ctrl.has_no_activate())
            self.assertEqual(
                app.window_ctrl.get_display_affinity(),
                0,
                "Display affinity must be WDA_NONE (0) so screen capture is allowed",
            )

            # Summoned=True => WS_EX_TOPMOST must be True
            z_summoned = app.window_ctrl.sync_z_order(summoned=True)
            self.assertEqual(z_summoned, "summoned_topmost")
            self.assertTrue(
                app.window_ctrl.is_topmost(),
                "WS_EX_TOPMOST should be True when summoned=True",
            )

            # desktop_bottom mode (even at bottom edge with visible taskbar) => WS_EX_TOPMOST must be False
            with patch("win_window.is_desktop_foreground", return_value=False):
                z_bottom = app.window_ctrl.sync_z_order(summoned=False)
            self.assertEqual(z_bottom, "desktop_bottom")
            self.assertFalse(
                app.window_ctrl.is_topmost(),
                "WS_EX_TOPMOST must be False in desktop_bottom even at bottom edge",
            )

            # desktop_top mode (even at bottom edge with visible taskbar) => WS_EX_TOPMOST must be False
            with patch("win_window.is_desktop_foreground", return_value=True):
                z_top = app.window_ctrl.sync_z_order(summoned=False)
            self.assertEqual(z_top, "desktop_top")
            self.assertFalse(
                app.window_ctrl.is_topmost(),
                "WS_EX_TOPMOST must be False in desktop_top even at bottom edge",
            )
        finally:
            app.close()


class TestV4SnugBubbleAutoSizeDarkMenuShortcuts(unittest.TestCase):
    """Verify v4 snug bubbles & VFX, context auto-size, dark popup menu, and Windows shortcuts."""

    def test_snug_speech_bubble_and_close_vfx(self) -> None:
        from brain import _INTERACTION_SPECS, CatBrain
        from main import GatoMatzApp
        import win_screen

        # 1. Verify brain.py interaction specs, zzz, summon, and edge_react spawn close to head with gentle velocity
        for name, (_bubble, _dur, specs) in _INTERACTION_SPECS.items():
            for kind, _rx, ry, vx, vy, _max_life, _text in specs:
                self.assertGreaterEqual(
                    ry, 0.20, f"{name} particle {kind} ry={ry} spawns too high above head"
                )
                self.assertLessEqual(
                    abs(vy), 14.0, f"{name} particle {kind} vy={vy} flies too fast vertically"
                )
                self.assertLessEqual(
                    abs(vx), 10.0, f"{name} particle {kind} vx={vx} drifts too fast horizontally"
                )

        metrics = win_screen.ScreenMetrics(
            screen_w=1920,
            screen_h=1080,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1032,
            taskbar_left=0,
            taskbar_top=1032,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=True,
            taskbar_auto_hidden=False,
            live_tray_rect=(0, 1032, 1920, 1080),
        )
        sprite_h = 72
        brain = CatBrain(metrics, sprite_w=72, sprite_h=sprite_h)
        brain._spawn_zzz()
        brain.on_summon(target_x=500, target_y=500)
        brain._enter_edge_react_pose()
        self.assertTrue(brain.particles)
        for p in brain.particles:
            ry = p.y / sprite_h
            self.assertGreaterEqual(ry, 0.20, f"Particle {p.kind} ry={ry:.2f} too high")
            self.assertLessEqual(abs(p.vy), 14.0, f"Particle {p.kind} vy={p.vy:.2f} too fast")

        # 2. Verify live rendered compact RGBA bubble bottom sits snugly above the cat's actual head top in hover_stretch
        app_hover = GatoMatzApp(size_name="medium", demo_state="hover_stretch", enable_tray=False)
        try:
            app_hover.root.update_idletasks()
            app_hover.root.update()
            state_h = app_hover.brain.tick(0.016)
            state_h.anim = "hover_stretch"
            state_h.facing = "right"
            state_h.frame_idx = 0
            state_h.bubble_text = "aaaah~"
            app_hover._render_state(state_h)

            bubble_img = app_hover._get_bubble_image("aaaah~")
            self.assertEqual(bubble_img.mode, "RGBA")
            self.assertLessEqual(bubble_img.height, 40, f"Bubble too tall ({bubble_img.height}px)")
            head_top_y = app_hover._get_head_top_y("hover_stretch", "right", 0)
            cat_head_canvas_y = app_hover.cat_offset_y + head_top_y
            # Render places bubble at by = max(2, cat_head_canvas_y - bubble_img.height - 4)
            by = max(2, cat_head_canvas_y - bubble_img.height - 4)
            bubble_bottom = by + bubble_img.height
            gap_hover = cat_head_canvas_y - bubble_bottom
            self.assertGreaterEqual(gap_hover, 0, f"Bubble overlaps cat head (gap={gap_hover}px)")
            self.assertLessEqual(gap_hover, 18, f"hover_stretch bubble gap={gap_hover}px is not snug (<= 18px)")
            self.assertIsNotNone(app_hover._last_composite_img)
            band = app_hover._last_composite_img.crop((0, by, app_hover.canvas_w, bubble_bottom)).getchannel("A")
            self.assertIsNotNone(band.getbbox(), "Expected rendered RGBA pixels for speech bubble")
        finally:
            app_hover.close()

        # 3. Verify idle_sit bubble snugness as well
        app_idle = GatoMatzApp(size_name="medium", demo_state="idle_sit", enable_tray=False)
        try:
            app_idle.root.update_idletasks()
            app_idle.root.update()
            state_i = app_idle.brain.tick(0.016)
            state_i.anim = "idle_sit"
            state_i.facing = "right"
            state_i.frame_idx = 0
            state_i.bubble_text = "Miau!"
            app_idle._render_state(state_i)

            bubble_img = app_idle._get_bubble_image("Miau!")
            head_top_y = app_idle._get_head_top_y("idle_sit", "right", 0)
            cat_head_canvas_y = app_idle.cat_offset_y + head_top_y
            by = max(2, cat_head_canvas_y - bubble_img.height - 4)
            gap_idle = cat_head_canvas_y - (by + bubble_img.height)
            self.assertGreaterEqual(gap_idle, 0, f"Bubble overlaps cat head (gap={gap_idle}px)")
            self.assertLessEqual(gap_idle, 18, f"idle_sit bubble gap={gap_idle}px is not snug (<= 18px)")
            self.assertIsNotNone(app_idle._last_composite_key)
            self.assertIsNotNone(app_idle._last_composite_key[2])
        finally:
            app_idle.close()

    def test_every_tick_lets_mouse_input_through(self) -> None:
        # Without the pump, Tk's own timer messages outrank hardware input and the cat cannot be clicked or dragged.
        # Posted messages skip that queue, so only a real mouse reproduces it; here we check the pump itself.
        from unittest.mock import patch
        from main import GatoMatzApp

        app = GatoMatzApp(size_name="medium", enable_tray=False)
        try:
            with patch.object(app.root, "update", wraps=app.root.update) as pump:
                app._tick()
            pump.assert_called_once()
        finally:
            app.close()

    def test_reaction_icons_follow_the_head_and_fade(self) -> None:
        from brain import CatBrain
        from main import _particle_fade
        from win_screen import get_screen_metrics

        brain = CatBrain(get_screen_metrics(), sprite_w=100, sprite_h=100)
        spawned = {}
        for facing in ("right", "left"):
            brain.facing = facing
            brain.particles.clear()
            brain._spawn_zzz()
            spawned[facing] = brain.particles[0]
        self.assertAlmostEqual(spawned["right"].x, 100 - spawned["left"].x)
        self.assertGreater(spawned["right"].x, 50, "zzz must rise from the head, not the tail")
        self.assertEqual(spawned["right"].vx, -spawned["left"].vx)

        brain.x = brain.metrics.screen_w - 100.0
        brain.facing = "right"
        brain.particles.clear()
        brain._spawn_interaction_vfx("click_happy_hop")
        for p in brain.particles:
            self.assertLessEqual(brain.x + p.x + 12, brain.metrics.screen_w, "icon cut by the screen border")
        brain._set_anim("walk")
        for p in brain.particles:
            self.assertLessEqual(p.life, 0.30, "icons must leave with the pose that emitted them")

        icon = spawned["right"]
        self.assertEqual(_particle_fade(icon), 0.0)
        icon.life = icon.max_life / 2
        self.assertEqual(_particle_fade(icon), 1.0)
        icon.life = 0.01
        self.assertLess(_particle_fade(icon), 0.1)

    def test_context_auto_size_switching_and_manual_override(self) -> None:
        from unittest.mock import patch
        from main import GatoMatzApp

        app = GatoMatzApp(enable_tray=False)
        try:
            app.root.update_idletasks()
            self.assertTrue(app.auto_size)
            self.assertFalse(app.summoned)
            self.assertEqual(app.size_name, "large")
            self.assertEqual((app.sprite_w, app.sprite_h), (196, 196))

            # Summoned over non-desktop foreground => switches to "medium" (104x104)
            with patch("main.is_desktop_foreground", return_value=False):
                app.set_summoned(True)
                self.assertTrue(app.summoned)
                self.assertEqual(app.size_name, "medium")
                self.assertEqual((app.sprite_w, app.sprite_h), (150, 150))

            # Return to desktop (summoned=False) => switches back to "large" (136x136)
            app.set_summoned(False)
            self.assertFalse(app.summoned)
            self.assertEqual(app.size_name, "large")
            self.assertEqual((app.sprite_w, app.sprite_h), (196, 196))

            # Manual selection locks size and disables auto_size
            app._set_size("small")
            self.assertFalse(app.auto_size)
            self.assertEqual(app.size_name, "small")
            self.assertEqual((app.sprite_w, app.sprite_h), (110, 110))

            with patch("main.is_desktop_foreground", return_value=False):
                app.set_summoned(True)
                self.assertEqual(app.size_name, "small")
                self.assertEqual((app.sprite_w, app.sprite_h), (110, 110))
                app.set_summoned(False)
                self.assertEqual(app.size_name, "small")
                self.assertEqual((app.sprite_w, app.sprite_h), (110, 110))

            # Re-enabling auto restores context-aware sizing
            app._set_size("auto")
            self.assertTrue(app.auto_size)
            self.assertEqual(app.size_name, "large")
            self.assertEqual((app.sprite_w, app.sprite_h), (196, 196))
        finally:
            app.close()

    def test_dark_context_menu_theme_bounds_callbacks_and_hide(self) -> None:
        import ui_menu
        from ui_menu import DarkContextMenu, MenuState

        self.assertEqual(ui_menu.CARD_BG, "#18181f")

        root = tk.Tk()
        root.withdraw()
        dispatched: list[tuple[str, object]] = []
        closed_events: list[bool] = []
        state = MenuState(
            summoned=False,
            stationary=False,
            mode="roam_all",
            size_name="large",
            auto_size=True,
            effective_size_name="large",
        )

        menu = DarkContextMenu(
            root,
            on_action=lambda action, payload: dispatched.append((action, payload)),
            get_state=lambda: state,
            on_close=lambda: closed_events.append(True),
        )
        try:
            menu.show(1890, 1070, 1920, 1080)
            self.assertTrue(menu.is_open())
            root.update_idletasks()
            root.update()

            win = menu._win
            self.assertIsNotNone(win)
            x = win.winfo_x()
            y = win.winfo_y()
            w = win.winfo_width()
            h = win.winfo_height()
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 1920)
            self.assertLessEqual(y + h, 1080)

            # Trigger a callback via canvas click on the stationary toggle region
            target = next(r for r in menu._regions if r.action == "toggle_stationary")
            cx = (target.x1 + target.x2) // 2
            cy = (target.y1 + target.y2) // 2

            class _FakeEvent:
                def __init__(self, ex: int, ey: int) -> None:
                    self.x = ex
                    self.y = ey

            menu._handle_click(_FakeEvent(cx, cy))
            self.assertEqual(dispatched, [("toggle_stationary", None)])
            self.assertFalse(menu.is_open())
            self.assertEqual(len(closed_events), 1)

            # Show again and verify hide() cleans up cleanly
            menu.show(200, 200, 1920, 1080)
            self.assertTrue(menu.is_open())
            menu.hide()
            self.assertFalse(menu.is_open())
            self.assertEqual(len(closed_events), 2)
        finally:
            menu.hide()
            root.destroy()

    def test_startup_shortcut_turns_on_and_off(self) -> None:
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        import install_shortcuts

        self.assertTrue(install_shortcuts.desktop_dir().is_dir())
        with tempfile.TemporaryDirectory(suffix="João's d’água") as tmp, patch("install_shortcuts.startup_dir", return_value=Path(tmp)):
            self.assertFalse(install_shortcuts.is_startup_enabled())
            install_shortcuts.set_startup_enabled(True)
            self.assertTrue(install_shortcuts.is_startup_enabled())
            lnk = (Path(tmp) / install_shortcuts.SHORTCUT_NAME).read_bytes()
            target = install_shortcuts._launch_target()[0].name
            self.assertIn(target.encode("utf-16-le"), lnk)
            install_shortcuts.set_startup_enabled(False)
            self.assertFalse(install_shortcuts.is_startup_enabled())

    def test_second_launch_calls_the_first_cat(self) -> None:
        import subprocess

        from sprites import TRAY_ICON_PATH
        import win_tray

        if win_tray._user32.FindWindowW(None, win_tray.TRAY_WINDOW_TITLE):
            self.skipTest("a real cat is running")
        actions = []
        tray = win_tray.SystemTrayIcon(str(TRAY_ICON_PATH), "GatoMatz Test", lambda *a: actions.append(a), win_tray.TrayState)
        win_tray._kernel32.CreateMutexW(None, False, "GatoMatz")
        self.assertTrue(tray.start())
        try:
            code = f"import sys; sys.path.insert(0, {APP_DIR!r}); import win_tray; sys.exit(win_tray.claim_single_instance())"
            self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)
            time.sleep(0.2)
            self.assertEqual(actions, [("summon", True)])
        finally:
            tray.stop()


class TestV5EmojiModeAndMenuToggles(unittest.TestCase):
    """Verify v5 emoji-only mode, demo bubbles, and dark menu / tray toggle contracts."""

    def test_emoji_only_mode_hides_bubbles_keeps_vfx_and_toggles(self) -> None:
        from main import DEMO_BUBBLES, GatoMatzApp

        for new_anim in ("scratch_edge", "play_yarn", "chase_butterfly", "loaf_knead"):
            self.assertIn(new_anim, DEMO_BUBBLES, f"DEMO_BUBBLES missing {new_anim}")

        app = GatoMatzApp(
            size_name="medium",
            show_bubbles=False,
            demo_state="click_happy_hop",
            enable_tray=False,
        )
        try:
            app.root.update_idletasks()
            app.root.update()

            self.assertFalse(app.show_bubbles)
            self.assertIsNotNone(app._last_composite_key)
            self.assertIsNone(app._last_composite_key[2])
            self.assertTrue(app._last_composite_key[1], "Expected VFX particles even with bubbles hidden")

            app.set_show_bubbles(True)
            app.root.update_idletasks()
            self.assertTrue(app.show_bubbles)
            self.assertIsNotNone(app._last_composite_key[2])
            self.assertTrue(app._last_composite_key[1])

            app.set_show_bubbles(False)
            app.root.update_idletasks()
            self.assertFalse(app.show_bubbles)
            self.assertIsNone(app._last_composite_key[2])
            self.assertTrue(app._last_composite_key[1])
        finally:
            app.close()

    def test_company_while_typing_can_be_turned_off_and_is_remembered(self) -> None:
        import tempfile
        import main

        with tempfile.TemporaryDirectory() as tmp:
            for expected in (True, False):  # on by default, then off as saved by the first run
                app = main.GatoMatzApp(
                    size_name="small", enable_tray=False, persist_settings=True, settings_path=os.path.join(tmp, "s.json")
                )
                try:
                    self.assertEqual(app.follow_typing, expected)
                    self.assertEqual(app._get_menu_state().follow_typing, expected)
                    self.assertEqual(app._get_tray_state().follow_typing, expected)
                    app._last_taskbar_poll_time = 0.0
                    with mock.patch.object(main, "get_text_caret", return_value=(500, 10, 30, 7)):
                        app._tick()
                    self.assertEqual(app.brain._caret is not None, expected)
                    if expected:
                        app._handle_action("toggle_typing")
                finally:
                    app.close()

    def test_menu_and_tray_state_include_v5_toggles_and_clamping(self) -> None:
        from ui_menu import DarkContextMenu, MenuState
        from win_tray import TrayState

        ms = MenuState()
        self.assertTrue(hasattr(ms, "show_bubbles"))
        self.assertTrue(hasattr(ms, "startup_enabled"))
        self.assertIsInstance(ms.show_bubbles, bool)
        self.assertIsInstance(ms.startup_enabled, bool)

        ts = TrayState()
        self.assertTrue(hasattr(ts, "show_bubbles"))
        self.assertTrue(hasattr(ts, "startup_enabled"))
        self.assertIsInstance(ts.show_bubbles, bool)
        self.assertIsInstance(ts.startup_enabled, bool)

        root = tk.Tk()
        root.withdraw()
        dispatched: list[tuple[str, object]] = []
        state = MenuState(
            summoned=False,
            stationary=False,
            mode="roam_all",
            size_name="large",
            auto_size=True,
            effective_size_name="large",
            show_bubbles=False,
            startup_enabled=True,
        )
        menu = DarkContextMenu(
            root,
            on_action=lambda action, payload: dispatched.append((action, payload)),
            get_state=lambda: state,
        )
        try:
            menu.show(1890, 1070, 1920, 1080)
            root.update_idletasks()
            root.update()

            win = menu._win
            self.assertIsNotNone(win)
            x, y, w, h = win.winfo_x(), win.winfo_y(), win.winfo_width(), win.winfo_height()
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 1920)
            self.assertLessEqual(y + h, 1080)

            actions_present = {r.action for r in menu._regions}
            self.assertIn("toggle_bubbles", actions_present)
            self.assertIn("toggle_startup", actions_present)

            class _FakeEvent:
                def __init__(self, ex: int, ey: int) -> None:
                    self.x = ex
                    self.y = ey

            for expected_action in ("toggle_bubbles", "toggle_typing", "toggle_startup"):
                menu.show(200, 200, 1920, 1080)
                root.update_idletasks()
                target = next(r for r in menu._regions if r.action == expected_action)
                menu._handle_click(_FakeEvent((target.x1 + target.x2) // 2, (target.y1 + target.y2) // 2))

            self.assertEqual(
                dispatched,
                [("toggle_bubbles", None), ("toggle_typing", None), ("toggle_startup", None)],
            )
        finally:
            menu.hide()
            root.destroy()

    def test_dark_menu_offers_all_fps_options_and_emits_set_fps(self) -> None:
        from sprites import FPS_OPTIONS
        from ui_menu import DarkContextMenu, MenuState

        class _FakeEvent:
            def __init__(self, ex: int, ey: int) -> None:
                self.x = ex
                self.y = ey

        root = tk.Tk()
        root.withdraw()
        dispatched: list[tuple[str, object]] = []
        menu = DarkContextMenu(
            root,
            on_action=lambda action, payload: dispatched.append((action, payload)),
            get_state=lambda: MenuState(fps=120),
        )
        try:
            for fps in FPS_OPTIONS:
                menu.show(200, 200, 1920, 1080)
                segments = [r for r in menu._regions if r.action == "set_fps"]
                self.assertEqual([r.payload for r in segments], list(FPS_OPTIONS))
                self.assertEqual([r.payload for r in segments if r.active], [120])
                # Quit row plus bottom pad must end exactly at the computed height.
                self.assertEqual(menu._regions[-1].y2 + 10, menu._height)

                target = next(r for r in segments if r.payload == fps)
                menu._handle_click(_FakeEvent((target.x1 + target.x2) // 2, (target.y1 + target.y2) // 2))
                self.assertFalse(menu.is_open())

            self.assertEqual(dispatched, [("set_fps", fps) for fps in FPS_OPTIONS])
        finally:
            menu.hide()
            root.destroy()


class TestFloorOnlyGravityAndCaptureFixes(unittest.TestCase):
    """Regression tests for strict taskbar_only floor gravity and capture affinity."""

    def _make_metrics(self):
        from win_screen import ScreenMetrics

        return ScreenMetrics(
            screen_w=1920,
            screen_h=1080,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1080,
            taskbar_left=0,
            taskbar_top=1036,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=False,
            taskbar_auto_hidden=True,
            live_tray_rect=(0, 0, 0, 0),
        )

    def test_taskbar_only_drag_release_falls_even_when_hovered(self) -> None:
        from brain import CatBrain

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=72, sprite_h=72)
        cat.set_mode("taskbar_only")
        ledge = int(round(cat._ledge_y()))

        cat.on_drag_start(400, ledge + 36)
        cat.on_drag_move(400, 200)
        dragged = cat.tick(0.033)
        drop_x = dragged.x
        self.assertLess(dragged.y, ledge - 100)

        cat.on_drag_end()
        # Immediately spam hover enter/move while falling — must NOT cancel gravity!
        cat.on_hover_enter(drop_x + 120, dragged.y + 20)
        for _ in range(45):
            cat.on_hover_move(drop_x + 120, dragged.y + 20)
            st = cat.tick(0.033)
            self.assertEqual(st.x, drop_x, "Gravity fall drifted horizontally!")

        final = cat.tick(0.033)
        self.assertAlmostEqual(final.y, ledge, delta=2)

    def test_taskbar_only_unstationary_in_midair_falls_straight_to_floor(self) -> None:
        from brain import CatBrain

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=72, sprite_h=72)
        cat.set_mode("taskbar_only")
        cat.set_stationary(True)
        ledge = cat._ledge_y()

        cat.on_drag_start(500, int(ledge) + 36)
        cat.on_drag_move(500, 220)
        parked = cat.tick(0.033)
        parked_x = parked.x
        cat.on_drag_end()
        cat.on_hover_enter(parked_x + 30, parked.y + 20)
        self.assertLess(cat.y, ledge - 100)

        cat.set_stationary(False)
        for _ in range(45):
            st = cat.tick(0.033)
            self.assertEqual(st.x, parked_x, "Un-stationary midair drop moved horizontally!")
        self.assertAlmostEqual(cat.y, ledge, delta=2.0)

        # Across 600 subsequent ticks in taskbar_only, cat must NEVER roam onto desktop
        for _ in range(600):
            st = cat.tick(0.1)
            if st.anim != "click_happy_hop":
                self.assertLessEqual(
                    abs(cat.y - ledge),
                    1.0,
                    f"Cat left floor in taskbar_only mode (phase={cat._auto_phase}, y={cat.y}, ledge={ledge})",
                )
            self.assertFalse(cat._auto_phase.startswith("desktop_"))
            self.assertNotEqual(cat._auto_phase, "jump_to_desktop")

    def test_taskbar_only_switch_from_desktop_with_active_hover_drops_to_floor(self) -> None:
        from brain import CatBrain

        metrics = self._make_metrics()
        cat = CatBrain(metrics, sprite_w=72, sprite_h=72)
        cat.set_mode("roam_all")
        ledge = cat._ledge_y()

        cat.x = 600.0
        cat.y = 300.0
        cat._start_linear_move("desktop_walk", "walk", 900.0, 300.0, 110.0)
        cat.on_hover_enter(630, 330)
        self.assertEqual(cat._override_kind, "hover")

        cat.set_mode("taskbar_only")
        for _ in range(45):
            st = cat.tick(0.033)
            self.assertEqual(st.x, 600, "Mode-switch drop moved horizontally!")
        self.assertAlmostEqual(cat.y, ledge, delta=2.0)

        for _ in range(300):
            st = cat.tick(0.1)
            if st.anim != "click_happy_hop":
                self.assertLessEqual(abs(cat.y - ledge), 1.0)

    def test_translucent_taskbar_icon_zone_hop_and_return(self) -> None:
        from brain import CatBrain
        import sprites
        from win_screen import ScreenMetrics

        metrics = ScreenMetrics(
            screen_w=1920,
            screen_h=1080,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1080,
            taskbar_left=0,
            taskbar_top=1036,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=False,
            taskbar_auto_hidden=True,
            live_tray_rect=(0, 1078, 1920, 1080),
        )
        sprite_size = 104
        ground_px = round(sprite_size * sprites.FLOOR_Y_RATIO)
        cat = CatBrain(metrics, sprite_w=sprite_size, sprite_h=sprite_size)
        cat.set_mode("taskbar_only")

        zones = ((760, 1032, 1160, 1080), (1680, 1032, 1920, 1080))
        cat.update_taskbar_zones(True, 1032, zones)

        # 1. Empty translucent taskbar margin (x=200): stays on base floor (paws at 1080)
        cat.x = 200.0
        cat.y = float(1080 - ground_px)
        cat.set_stationary(True)
        st = cat.tick(0.05)
        self.assertAlmostEqual(st.y + ground_px, 1080, delta=2.0)

        # 2. Stationary over center icon strip (x=880): hops up onto taskbar_top (1032)
        cat.x = 880.0
        for _ in range(30):
            st = cat.tick(0.04)
        self.assertAlmostEqual(st.y + ground_px, 1032, delta=2.0)

        # 3. Stationary over right-corner tray cluster (x=1760): hops/stays at 1032
        cat.x = 1760.0
        cat.y = float(1080 - ground_px)
        for _ in range(30):
            st = cat.tick(0.04)
        self.assertAlmostEqual(st.y + ground_px, 1032, delta=2.0)

        # 4. Walking out of center icon zone to empty translucent margin (x=200) drops smoothly back to floor (1080)
        cat.set_stationary(False)
        cat.x = 820.0
        cat.y = float(1032 - ground_px)
        cat._on_icon_perch = True
        cat._start_linear_move("taskbar_walk", "walk", 200.0, float(1032 - ground_px), 118.0)
        for _ in range(125):
            st = cat.tick(0.05)
        self.assertLess(cat.x, 700.0)
        self.assertAlmostEqual(cat.y + ground_px, 1080, delta=2.0)

        # 5. Perched on center zone -> taskbar hides -> returns smoothly to base floor (1080)
        cat.set_stationary(True)
        cat.x = 880.0
        for _ in range(30):
            cat.tick(0.04)
        self.assertAlmostEqual(cat.y + ground_px, 1032, delta=2.0)
        cat.update_taskbar_zones(False, 1080, ())
        for _ in range(30):
            st = cat.tick(0.04)
        self.assertAlmostEqual(st.y + ground_px, 1080, delta=2.0)

        # 6. Perched on a taller mini-player zone, then moved over the lower tray: steps down, no floating
        cat.update_taskbar_zones(True, 1032, ((1468, 1010, 1624, 1080), (1634, 1032, 1920, 1080)))
        cat.x = 1500.0
        for _ in range(30):
            cat.tick(0.04)
        self.assertAlmostEqual(cat.y + ground_px, 1010, delta=2.0)
        cat.x = 1760.0
        for _ in range(30):
            st = cat.tick(0.04)
        self.assertAlmostEqual(st.y + ground_px, 1032, delta=2.0)

    def test_cat_beside_mini_player_stays_on_floor_and_walks_up_in_a_leap(self) -> None:
        from brain import CatBrain
        import sprites
        from win_screen import ScreenMetrics

        metrics = ScreenMetrics(1920, 1080, 0, 0, 1920, 1080, 0, 1032, 1920, 1080, True, True)
        size = 136
        ground_px = round(size * sprites.FLOOR_Y_RATIO)
        cat = CatBrain(metrics, sprite_w=size, sprite_h=size)
        cat.set_mode("taskbar_only")
        cat.update_taskbar_zones(True, 1032, ((1468, 1037, 1624, 1080),))
        # Screenshot case: sprite 1367..1503 facing right, visible body ends ~1460 (< player at 1468)
        cat.facing = "right"
        self.assertIsNone(cat._icon_zone_overlap_top(1367.0))
        cat.facing = "left"
        self.assertIsNone(cat._icon_zone_overlap_top(1367.0 - 0.15 * size))

        # Walking right into the player: leaps forward onto it (x and y both change during the hop)
        cat.facing = "right"
        cat.x, cat.y = 1300.0, float(1080 - ground_px)
        cat._start_linear_move("taskbar_walk", "walk", 1500.0, cat.y, 118.0)
        path: list[tuple[float, float]] = []
        for _ in range(150):
            cat.tick(0.02)
            if cat._override_kind == "taskbar_hop":
                path.append((cat.x, cat.y))
        self.assertTrue(path, "never hopped onto the player")
        xs = [p[0] for p in path]
        self.assertGreater(max(xs) - min(xs), 30.0, "hop had no forward travel (not a parabola)")
        self.assertLess(min(p[1] for p in path), 1037 - ground_px - 5, "apex not above the player")
        self.assertAlmostEqual(cat.y + ground_px, 1037, delta=2.0)

    def test_planted_paws_do_not_skate(self) -> None:
        import brain
        import win_screen

        for size in (110, 196):
            for anim, speed in (("walk", brain.TASKBAR_WALK_SPEED), ("trot_run", brain.TROT_RUN_SPEED)):
                cat = brain.CatBrain(win_screen.get_screen_metrics(), size, size)
                cat.x, cat.y = 100.0, float(cat._ledge_y())
                cat._start_linear_move("desktop_walk", anim, 700.0, cat.y, speed)
                start, turns, last = cat.x, 0, 0
                while cat._auto_phase == "desktop_walk" and cat.x < 600.0:
                    idx = cat.tick(1 / 144).frame_idx
                    turns, last = turns + (idx < last), idx
                cycles = turns + last / EXPECTED_FRAME_COUNTS[anim]
                self.assertAlmostEqual((cat.x - start) / cycles, brain._CYCLE_LENGTH[anim] * size, delta=1.0)

    def _continuous(self, old: tuple[str, int, str], new: tuple[str, int, str]) -> bool:
        """Whether ``new`` can follow ``old`` without a visible jump of the body."""
        import sprites
        from transitions import _HOME

        counts = sprites.ANIM_FRAME_COUNTS | sprites.TRANSITION_FRAME_COUNTS
        ends = {a: (a, a) for a in sprites.ANIM_FRAME_COUNTS}
        ends |= {"idle_sit": ("sit", "sit"), "taskbar_rest": ("lie", "lie"), "jump": ("stand", "stand")}
        ends |= {"sit_transition": ("stand", "sit"), "lie_down": ("sit", "lie")}
        ends |= {"turn_stand": ("stand", "nose"), "turn_sit": ("sit", "nose"), "drag_lift": ("stand", "dragged@16"), "dragged_out": ("dragged@16", "jump@88")}
        ends |= {"hunt_pounce_in": ("hunt_wiggle", "jump@18"), "hang_top_in": ("climb_edge", "hang_top")}
        ends |= {"hang_top_out": ("hang_top", "jump@90"), "fall_twist": ("fall_twist", "jump@90"), "wake_yawn": ("sleep", "lie")}
        for clip in sprites.TRANSITION_FRAME_COUNTS:
            anim = clip.removesuffix("_in").removesuffix("_out")
            if clip not in ends and clip.endswith("_out"):
                ends[clip] = (anim, _HOME[anim])
            elif clip not in ends:
                ends[clip] = (_HOME[anim], anim)
        ends["walk_in"], ends["trot_run_in"] = ("stand", "walk@32"), ("stand", "trot_run@28")

        def poses(frame: tuple[str, int, str]) -> set[str]:
            anim, idx, _ = frame
            near = {f"{anim}@{i}" for i in range(idx - 3, idx + 4)}
            first, last = ends[anim]
            return near | ({first} if idx <= 3 else set()) | ({last} if idx >= counts[anim] - 4 else set())

        return old[2] == new[2] and bool(poses(old) & poses(new))

    def test_body_never_jumps_between_poses(self) -> None:
        import random

        import brain
        from transitions import Transitions

        metrics = self._make_metrics()
        for seed, mode in ((1, "taskbar_only"), (2, "roam_all"), (3, "taskbar_only")):
            rng = random.Random(seed)
            cat = brain.CatBrain(metrics, 196, 196)
            cat._rng.seed(seed)
            cat.set_mode(mode)
            body = Transitions(cat)
            last = None
            seen: set[str] = set()
            for n in range(144 * 480):
                if seed == 3 and rng.random() < 0.002:
                    mx = int(cat.x + rng.uniform(0, 196))
                    rng.choice((cat.on_click, cat.on_hover_enter, cat.on_hover_move))(mx, int(cat.y))
                st = body.tick(1 / 144)
                frame = (st.anim, st.frame_idx, st.facing)
                if last is not None and not st.dissolve:
                    self.assertTrue(self._continuous(last, frame), f"{last} -> {frame} (seed {seed}, tick {n})")
                last = frame
                seen.add(st.anim)
            self.assertTrue({"sit_transition", "turn_stand", "walk_in", "walk_out", "lie_down"} <= seen, seen)

    def test_wall_poses_touch_the_screen_edge(self) -> None:
        import brain
        import sprites
        from transitions import Transitions

        metrics, screen_w = self._make_metrics(), 1920
        frames = sprites.build_all_sprites("large")
        boxes: dict[tuple[str, str, int], tuple[int, int]] = {}

        def gap(st: brain.CatRenderState, side: str) -> int:
            """Columns between the visible body and the screen edge on ``side``; negative where the edge cuts it."""
            key = (st.anim, st.facing, st.frame_idx)
            if key not in boxes:
                box = frames[st.anim][st.facing][st.frame_idx].getchannel("A").point(lambda a: 255 * (a > 40)).getbbox()
                boxes[key] = box[0], box[2]
            return st.x + boxes[key][0] if side == "left" else screen_w - st.x - boxes[key][1]

        for start, pose in (
            ("_start_edge_peek", "edge_peek"),
            ("_start_edge_react", "edge_react"),
            ("_start_scratch_edge", "scratch_edge"),
            ("_start_corner_stretch", "corner_stretch"),
            ("_pick_next_desktop_phase", "desktop_climb"),
        ):
            for side, x in (("left", 400.0), ("right", 1300.0)):
                cat = brain.CatBrain(metrics, 196, 196)
                cat.set_mode("roam_all")
                cat.x = x
                body = Transitions(cat)
                cat._desktop_steps_left, cat._desktop_action_bag.next = 1, lambda: "desktop_climb"
                getattr(cat, start)()
                at_pose, climbing, done = [], [], False
                for _ in range(60 * 40):
                    st = body.tick(1 / 60)
                    g = gap(st, side)
                    if cat._auto_phase == pose and st.anim in (pose, "climb_edge"):
                        at_pose.append(g)
                        done = True
                        if 0.2 < 1.0 - max(0.0, cat._phase_timer) / cat._phase_duration < 0.8:
                            climbing.append(g)
                    if pose in ("corner_stretch", "desktop_climb"):  # no clip on the way in or out is cut either
                        self.assertGreaterEqual(g, 0, f"{pose} {side}: {st.anim}[{st.frame_idx}] cut by the edge")
                    if done and cat._auto_phase != pose and st.anim == "walk":  # turned round and walking away
                        break
                self.assertTrue(at_pose, f"{pose} {side} never reached")
                self.assertGreaterEqual(min(at_pose), 0, f"{pose} {side} is cut by the screen edge")
                self.assertLessEqual(min(at_pose), 2, f"{pose} {side} stops short of the screen edge")
                if pose == "desktop_climb":
                    self.assertLessEqual(max(climbing), 3, f"climbing paws leave the {side} edge")

        # A walk into the wall goes all the way and reacts to it
        cat = brain.CatBrain(metrics, 196, 196)
        cat.x = cat._work_x_bounds()[1] - 100.0
        cat._rng.random = lambda: 0.0  # turns round, toward the near wall
        cat._start_taskbar_walk()
        self.assertEqual(cat._auto_phase, "edge_react_approach")
        self.assertAlmostEqual(cat._move_target_x, screen_w - sprites.VISIBLE_X["edge_react"][1] * 196)

    def test_cat_turns_and_gets_up_instead_of_flipping(self) -> None:
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        cat._enter_pose("taskbar_rest", "taskbar_rest", 5.0)
        for _ in range(300):
            body.tick(1 / 144)
        x = cat.x
        cat._start_linear_move("taskbar_walk", "walk", x - 400.0, cat.y, 118.0)
        order: list[str] = []
        for _ in range(500):
            st = body.tick(1 / 144)
            if st.anim not in order[-1:]:
                order.append(st.anim)
            if st.anim == "walk":
                break
            if st.anim != "walk_in":
                self.assertEqual(st.x, round(x), f"slid while in {st.anim}")
        self.assertEqual(order, ["lie_down", "turn_sit", "sit_transition", "walk_in", "walk"])

    def test_grabbing_the_cat_answers_at_once(self) -> None:
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        cat._enter_pose("taskbar_sleep", "sleep", 5.0)
        before = body.tick(1 / 144)  # still lying down
        cat.on_drag_start(int(cat.x) + 90, int(cat.y) + 90)
        st = body.tick(1 / 144)
        self.assertEqual((st.anim, st.frame_idx, st.x, st.y), ("drag_lift", 0, before.x, before.y))
        self.assertGreater(st.dissolve, 0.0)
        cat.on_drag_move(int(cat.x) + 290, int(cat.y) - 110)
        for _ in range(60):  # off the floor: hanging within LIFT_SEC
            st = body.tick(1 / 144)
        self.assertEqual(st.anim, "dragged")
        cat.on_drag_end()
        self.assertEqual(body.tick(1 / 144).anim, "dragged_out")
        # Interrupting dragged_out mid-air (e.g., set_stationary(True)) must dissolve instead of snapping to sit_transition
        cat.set_stationary(True)
        st_int = body.tick(1 / 144)
        self.assertTrue(st_int.dissolve > 0.0 or self._continuous(("dragged_out", 0, st_int.facing), (st_int.anim, st_int.frame_idx, st_int.facing)))

    def _grab_on_floor(self):
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        for _ in range(20):
            body.tick(1 / 144)
        sx, sy = cat._scruff(0.0)
        cursor = (round(cat.x + sx + 6), round(cat.y + sy + 10))  # a little off the scruff
        cat.on_drag_start(*cursor)
        return cat, body, cursor

    def test_lift_follows_the_cursor_and_lowering_sets_the_paws_back_down(self) -> None:
        cat, body, (mx, my) = self._grab_on_floor()
        floor = cat._floor_y_for_x(cat.x)
        lifts = []
        for k in range(320):  # 160 px up, slower than the fastest lift
            cy = round(my - k * 0.5)
            cat.on_drag_move(mx, cy)
            st = body.tick(1 / 144)
            lifts.append(cat.lift)
            if cat.lift < 1.0:
                self.assertEqual(st.y, round(floor), "left the floor before the paws did")
                self.assertAlmostEqual(cat.y + cat._grip(cat.lift)[1], cy, delta=1.0)  # 1:1 under the cursor
            else:
                self.assertEqual(st.y, round(cy - cat._scruff(1.0)[1]), "not hanging from the scruff")
        self.assertEqual(lifts, sorted(lifts))
        self.assertEqual(lifts[-1], 1.0)
        self.assertLess(cat.y, floor - 60)
        for k in range(400):  # back down, and on past the floor
            cat.on_drag_move(mx, round(my - 160 + k * 0.5))
            st = body.tick(1 / 144)
            self.assertLessEqual(cat.y, floor)
        self.assertEqual((cat.lift, st.anim, st.frame_idx, st.y), (0.0, "drag_lift", 0, round(floor)))

    def test_held_cat_never_jumps_ahead_of_the_cursor(self) -> None:
        import math
        import random

        cat, body, cursor = self._grab_on_floor()
        rng = random.Random(7)
        last_pos, last_cursor = (cat.x, cat.y), cursor
        for n in range(2000):
            if rng.random() < 0.05:  # a flick: far in one event
                cursor = (cursor[0] + rng.uniform(-250, 250), cursor[1] + rng.uniform(-250, 150))
            else:  # jitter, stops and reversals
                cursor = (cursor[0] + rng.choice((0.0, 0.0, rng.uniform(-6, 6))), cursor[1] + rng.uniform(-6, 5))
            cursor = (min(1900.0, max(20.0, cursor[0])), min(1070.0, max(20.0, cursor[1])))
            cat.on_drag_move(round(cursor[0]), round(cursor[1]))
            body.tick(1 / 144)
            moved = math.dist((cat.x, cat.y), last_pos)
            self.assertLessEqual(moved, math.dist(cursor, last_cursor) + 5.0, f"jumped at tick {n}")
            self.assertLessEqual(cat.y, cat._floor_y_for_x(cat.x))
            last_pos, last_cursor = (cat.x, cat.y), cursor

    def _hold_in_mid_air(self, facing: str = "right"):
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        cat.x, cat.y, cat.facing = 860.0, 250.0, facing
        sx, sy = cat._scruff(0.0)
        cat.on_drag_start(round(cat.x + sx), round(cat.y + sy))
        for _ in range(60):
            body.tick(1 / 144)
        return cat, body

    def _let_go(self, cat, body) -> list:
        """Release the cat and return every frame until it is sitting on the floor again."""
        cat.on_drag_end()
        seen = []
        while cat._auto_phase != "taskbar_sit" or cat.airborne:
            seen.append(body.tick(1 / 144))
            self.assertLess(len(seen), 144 * 15, "never sat down")
        return seen

    def test_thrown_cat_hits_the_wall_turns_over_and_lands_dizzy(self) -> None:
        import sprites

        left, right = (round(v * 196) for v in sprites.VISIBLE_X["jump"])
        for facing in ("right", "left"):
            for side in (1, -1):
                cat, body = self._hold_in_mid_air(facing)
                mx, my = cat._cursor
                for k in range(1, 22):
                    cat.on_drag_move(round(mx + side * 13 * k), round(my))  # about 1900 px/s
                    body.tick(1 / 144)
                seen = self._let_go(cat, body)
                air = [s for s in seen if s.anim in ("jump", "fall_twist")]
                gaps = []
                for s in air:
                    lo, hi = (left, right) if s.facing == "right" else (196 - right, 196 - left)
                    gaps.append(1920 - (s.x + hi) if side > 0 else s.x + lo)
                    self.assertGreaterEqual(s.y, 0)
                self.assertGreaterEqual(min(gaps), -1, "went through the wall")
                self.assertLessEqual(min(gaps), 1, "stopped short of the wall")
                self.assertIn("fall_twist", {s.anim for s in seen})
                self.assertIn("dizzy", {s.anim for s in seen})
                self.assertEqual(seen[-1].y, round(cat._floor_y_for_x(cat.x)))

    def test_cat_held_still_before_letting_go_drops_straight_down(self) -> None:
        cat, body = self._hold_in_mid_air()
        mx, my = cat._cursor
        for k in range(1, 22):
            cat.on_drag_move(round(mx + 13 * k), round(my))
            body.tick(1 / 144)
        for _ in range(72):
            body.tick(1 / 144)
        x = cat.x
        seen = self._let_go(cat, body)
        self.assertLessEqual(max(abs(s.x - x) for s in seen), 1.0)
        self.assertFalse({"fall_twist", "dizzy"} & {s.anim for s in seen})

    def test_shaking_the_cat_makes_it_dizzy_but_carrying_it_does_not(self) -> None:
        import math

        for hertz, reach, dizzy in ((4.0, 120.0, True), (0.7, 300.0, False)):
            cat, body = self._hold_in_mid_air()
            mx, my = cat._cursor
            for k in range(144 * 2):
                cat.on_drag_move(round(mx + reach * math.sin(2 * math.pi * hertz * k / 144)), round(my))
                body.tick(1 / 144)
            for _ in range(144):  # the hand stops before it lets go
                body.tick(1 / 144)
            self.assertEqual("dizzy" in {s.anim for s in self._let_go(cat, body)}, dizzy, f"{hertz} Hz")

    def test_cat_lands_on_an_open_window_and_falls_when_it_goes(self) -> None:
        import sprites

        window = (700, 1300, 600, 7)
        for mode in ("roam_all", "taskbar_only"):
            cat, body = self._hold_in_mid_air()
            cat.set_mode(mode)
            self.assertTrue(cat.uses_windows)
            cat.update_window_ledges((window,))
            cat.on_drag_end()
            while cat.airborne:
                st = body.tick(1 / 144)
            paws = st.y + round(196 * sprites.FLOOR_Y_RATIO)
            self.assertEqual(paws, 600, mode)
            for _ in range(144 * 4):  # strolls or rests, never off the edge
                st = body.tick(1 / 144)
                cat.update_window_ledges((window,))
                if cat._window is None:
                    break  # had enough: leapt down by itself
                self.assertEqual(st.y + round(196 * sprites.FLOOR_Y_RATIO), 600)
            if cat._window is not None:
                cat.update_window_ledges(())  # minimised
                self.assertEqual(cat._override_kind, "fall")
                while cat.airborne:
                    st = body.tick(1 / 144)
                self.assertEqual(st.y + round(196 * sprites.FLOOR_Y_RATIO), 1080)

    def test_floor_only_cat_leaps_onto_windows_and_back_and_never_floats(self) -> None:
        import random

        import brain
        import sprites
        from transitions import Transitions

        paws, window = round(196 * sprites.FLOOR_Y_RATIO), (700, 1300, 600, 7)
        for windows in ((window,), ()):
            cat = brain.CatBrain(self._make_metrics(), 196, 196)
            cat.set_mode("taskbar_only")
            body, rng, was_on, was, landed, left = Transitions(cat), random.Random(3), False, "", 0, 0
            for n in range(144 * 480):
                if n % 14 == 0:
                    cat.update_window_ledges(windows)
                if rng.random() < 0.002:  # petted at any moment, mid-leap included
                    rng.choice((cat.on_click, cat.on_hover_enter))(int(cat.x) + 100, int(cat.y) + 120)
                x = cat.x
                st = body.tick(1 / 144)
                if cat._auto_phase in ("jump_to_desktop", "jump_to_taskbar"):
                    self.assertLessEqual(abs(cat.x - x), 6.0, "flew across the screen")
                on = cat._window is not None
                if on and not was_on:
                    landed += 1
                    self.assertEqual(was, "jump")  # leaps up and lands: no popping up there
                left += was_on and not on
                was_on, was = on, st.anim
                if st.anim not in ("jump", "hunt_pounce_in", "click_happy_hop"):
                    self.assertIn(st.y + paws, (600, 1080) if windows else (1080,), f"floating in {st.anim}")
            if windows:
                self.assertGreaterEqual(min(landed, left), 2)
            else:
                self.assertEqual(landed, 0)

        cat.update_window_ledges((window,))
        cat.x = 100.0
        self.assertFalse(cat._can_leap(), "leaps at a window on the other side of the screen")
        self.assertTrue(cat._go_for_a_window())  # walks up to it instead
        self.assertEqual(cat._auto_phase, "taskbar_walk")
        self.assertTrue(600 < cat._move_target_x < 1300)
        cat.x = 500.0
        self.assertTrue(cat._can_leap())
        cat._start_jump_to_desktop()
        while cat._window is None:
            body.tick(1 / 144)
        cat.set_mode("roam_all")
        cat.set_mode("taskbar_only")  # the menu does not knock it off the window
        self.assertEqual((cat._window, cat.airborne), (window, False))

    def _leaping(self, phase: str):
        """A floor-only cat that has just decided to leap onto a window, or down from it, and is still getting up."""
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        cat.set_mode("taskbar_only")
        cat.update_window_ledges(((700, 1300, 600, 7),))
        body = Transitions(cat)
        for _ in range(30):
            body.tick(1 / 144)
        cat._start_jump_to_desktop()
        if phase == "jump_to_taskbar":
            while cat._window is None:
                body.tick(1 / 144)
            cat._enter_pose("desktop_sit", "taskbar_rest", 9.0)
            for _ in range(400):
                body.tick(1 / 144)
            cat._start_jump_to_taskbar()
        for _ in range(5):
            body.tick(1 / 144)
        self.assertEqual((cat._auto_phase, cat._held), (phase, True))
        return cat, body

    def test_leaps_to_and_from_windows_survive_interruptions(self) -> None:
        import sprites

        for phase in ("jump_to_desktop", "jump_to_taskbar"):
            cat, _ = self._leaping(phase)
            cat.on_click(int(cat.x) + 100, int(cat.y) + 120)
            self.assertEqual(cat._override_kind, "click", f"ignored while getting up for {phase}")

        cat, _ = self._leaping("jump_to_taskbar")
        cat.update_window_ledges(())  # closed under a cat that was about to leap down
        self.assertEqual(cat._override_kind, "fall")

        for phase in ("jump_to_desktop", "jump_to_taskbar"):
            cat, body = self._leaping(phase)
            y = cat.y
            while abs(cat.y - y) < 60:
                body.tick(1 / 144)
            cat.on_summon()
            self.assertEqual((cat._override_kind, cat.bubble_text), ("fall", "Oi! Me chamou?"))

        cat, body = self._grab_on_floor()[:2]
        cat.on_drag_end()
        cat.on_click(int(cat.x) + 100, int(cat.y) + 120)
        cat.anim, cat.y = "click_happy_hop", cat._hop_base_y - 28.0  # called at the top of a hop
        cat.on_summon()
        self.assertEqual(cat.y, cat._ledge_y())

        cat, body = self._leaping("jump_to_desktop")
        cat.update_metrics(cat.metrics, 150, 150)  # "auto" size, on the way up and again while strolling there
        while cat._window is None:
            body.tick(1 / 144)
        self.assertEqual(round(cat.y) + round(150 * sprites.FLOOR_Y_RATIO), 600)
        cat._start_linear_move("desktop_walk", "walk", 900.0, cat.y, 132.0)
        cat.update_metrics(cat.metrics, 196, 196)
        for _ in range(200):
            body.tick(1 / 144)
            if cat._auto_phase == "desktop_walk":
                self.assertEqual(round(cat.y) + round(196 * sprites.FLOOR_Y_RATIO), 600)

    def test_cat_let_go_at_the_edge_lands_on_the_taskbar_icons_there(self) -> None:
        for up in (0, 25, 60, 200):
            cat, body, (mx, my) = self._grab_on_floor()
            cat.update_taskbar_zones(True, 1040, ((0, 1036, 500, 1080),))
            for k in range(1, 73):
                cat.on_drag_move(round(mx * (1 - k / 72)), my - 110 - up)
                body.tick(1 / 144)
            cat.on_drag_end()
            for _ in range(144):
                body.tick(1 / 144)
            self.assertEqual((cat.y, cat.airborne), (cat._floor_y_for_x(cat.x), False), f"let go {up} px up")
            self.assertLess(cat.y, cat._ledge_y())  # on the icons, not beside them
            self.assertGreaterEqual(cat.x, -0.078 * 196, "left behind the edge")

    def test_held_cat_reaches_both_screen_edges_and_steps_off_them_when_let_go(self) -> None:
        import sprites

        frames = sprites.build_all_sprites("large")

        def gap(st, side: str) -> int:
            """Columns between the body drawn and the screen edge; negative where the edge cuts it."""
            img = frames[st.anim][st.facing][st.frame_idx].getchannel("A")
            if round(st.tilt_deg, 1):
                canvas = Image.new("L", (596, 596))
                canvas.paste(img, (200, 200))
                img = canvas.rotate(st.tilt_deg, Image.Resampling.BILINEAR, center=(200 + st.pivot[0], 200 + st.pivot[1]))
            off = (img.width - 196) // 2
            box = img.point(lambda a: 255 * (a > 40)).getbbox()
            return st.x + box[0] - off if side == "left" else 1920 - (st.x + box[2] - off)

        for facing in ("right", "left"):
            for side, edge in (("left", 0), ("right", 1919)):
                cat, body = self._hold_in_mid_air(facing)
                mx, my = cat._cursor
                for k in range(1, 73):
                    cat.on_drag_move(round(mx + (edge - mx) * k / 72), round(my))
                    st = body.tick(1 / 144)
                    self.assertGreaterEqual(gap(st, side), -1, f"{facing} {side}: swings through the edge")
                for _ in range(144 * 3):
                    st = body.tick(1 / 144)
                self.assertAlmostEqual(gap(st, side), 0, delta=1, msg=f"{facing} {side}: stops short of the edge")
                last = st
                for n, st in enumerate(self._let_go(cat, body)):
                    self.assertGreaterEqual(gap(st, side), -10 if n < 18 else -2, f"{facing} {side}: {st.anim} cut by the edge")
                    self.assertLessEqual(abs(st.x - last.x), 20, f"{facing} {side}: jumped sideways")
                    self.assertNotEqual(st.bubble_text, "Pof!")
                    last = st

        cat, body = self._hold_in_mid_air()  # thrown from the edge into the screen: nothing to bump into
        cat.on_drag_move(0, 300)
        for _ in range(144):
            body.tick(1 / 144)
        for k in range(1, 22):
            cat.on_drag_move(13 * k, 300)
            body.tick(1 / 144)
        self.assertNotIn("Pof!", {st.bubble_text for st in self._let_go(cat, body) if st.x < 900})

    def test_edges_behind_other_windows_do_not_count_for_a_cat_drawn_behind_them(self) -> None:
        from win_screen import _ledges_from_windows as ledges

        work, win, back = (0, 0, 1920, 1040), (200, 400, 1000, 900, 7), (0, 0, 600, 1000, 0)
        self.assertEqual(ledges([win, back], work, 100), ((200, 1000, 400, 7),))
        self.assertEqual(ledges([win, back], work, 100, behind=True), ((600, 1000, 400, 7),))
        self.assertEqual(ledges([win, (0, 400, 1920, 1000, 0)], work, 100, behind=True), ((200, 1000, 400, 7),))

    def test_climb_to_the_top_hangs_by_the_paws_then_drops_to_the_floor(self) -> None:
        import brain
        import sprites
        from transitions import Transitions

        for side in ("left", "right"):
            cat = brain.CatBrain(self._make_metrics(), 196, 196)
            cat.set_mode("roam_all")
            body = Transitions(cat)
            cat.x, cat.y, cat._edge_side = cat._wall_x("climb_edge_in", side=side), 300.0, side
            cat._enter_desktop_climb()
            cat._to_the_top, cat._climb_target_y = True, cat._hang_y()
            seen, last = [], None
            while not seen or cat._auto_phase != "taskbar_sit" or cat.airborne:
                st = body.tick(1 / 144)
                if st.anim == "hang_top":
                    self.assertEqual(st.y + round(196 * sprites.HANG_TOP_GRIP_Y), 0)
                if last is not None:
                    self.assertLessEqual(abs(st.x - last.x), 3, f"{last.anim} -> {st.anim}")
                    self.assertLessEqual(abs(st.y - last.y), 8, f"{last.anim} -> {st.anim}")
                seen.append(st.anim)
                last = st
                self.assertLess(len(seen), 144 * 40, "never came down")
            order = list(dict.fromkeys(seen))
            self.assertEqual(order[order.index("hang_top_in"):][:4], ["hang_top_in", "hang_top", "hang_top_out", "jump"])

    def _floor_cat(self, mode: str = "taskbar_only", x: float = 860.0):
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        cat.set_mode(mode)
        cat.x, cat.facing = x, "right"
        body = Transitions(cat)
        for _ in range(10):
            body.tick(1 / 144)
        return cat, body

    def _play_until_sitting(self, cat, body) -> list:
        seen = []
        while not seen or cat._auto_phase != "taskbar_sit" or body._clips:
            seen.append(body.tick(1 / 144))
            self.assertLess(len(seen), 144 * 60, "never finished")
        return seen

    def test_cat_stalks_a_restless_pointer_and_lands_on_it(self) -> None:
        from unittest import mock

        for mode in ("taskbar_only", "roam_all"):
            for dx in (420, -420):
                cat, body = self._floor_cat(mode)
                pointer = (int(cat.x) + 98 + dx, 960)
                cat.update_cursor(*pointer)
                with mock.patch("brain.HUNT_CHANCE", 1.0):
                    cat._pick_taskbar_idle_or_action()
                self.assertEqual(cat.anim, "hunt_wiggle")
                seen = self._play_until_sitting(cat, body)
                order = list(dict.fromkeys(s.anim for s in seen))
                self.assertEqual(order[order.index("hunt_wiggle"):][:3], ["hunt_wiggle", "hunt_pounce_in", "jump"])
                first = next(s for s in seen if s.anim == "jump")
                self.assertLessEqual(abs(first.frame_idx - 18), 3, "the leap does not follow from the crouch")
                paws = cat.x + 196 * (0.72 if dx > 0 else 0.28)
                self.assertLessEqual(abs(paws - pointer[0]), 2.0)
                self.assertEqual(cat.y, cat._floor_y_for_x(cat.x))
        cat, _ = self._floor_cat()
        cat.update_cursor(int(cat.x) + 500, 100)  # far above the floor: out of reach
        self.assertIsNone(cat._prey_dx())

    def test_hiding_cat_shows_only_its_head_past_the_screen_edge(self) -> None:
        import sprites

        frames = sprites.build_all_sprites("large")["edge_hide"]
        for x, side in ((200.0, "left"), (1500.0, "right")):
            cat, body = self._floor_cat(x=x)
            cat._start_edge_hide()
            self.assertEqual(cat._edge_side, side)
            showing = []
            for st in self._play_until_sitting(cat, body):
                if st.anim == "edge_hide":
                    box = frames[st.facing][st.frame_idx].getchannel("A").point(lambda a: 255 * (a > 40)).getbbox()
                    showing.append(st.x + box[2] if side == "left" else 1920 - (st.x + box[0]))
            self.assertLessEqual(showing[0], 1, "pops up instead of sliding out")
            self.assertLessEqual(showing[-1], 4)
            self.assertTrue(15 <= max(showing) <= 60, max(showing))
            self.assertLessEqual(max(abs(b - a) for a, b in zip(showing, showing[1:])), 4)
            self.assertEqual(cat.x, cat._clamp_x(cat.x))

    def test_waking_cat_yawns_and_stretches_and_the_box_is_climbed_in_and_out(self) -> None:
        cat, body = self._floor_cat()
        cat._enter_pose("taskbar_sleep", "sleep", 2.0)
        order = list(dict.fromkeys(s.anim for s in self._play_until_stretched(cat, body)))
        self.assertEqual(order[order.index("sleep"):][:2], ["sleep", "wake_yawn"])
        self.assertIn("hover_stretch", order)
        cat, body = self._floor_cat()
        cat._enter_pose("taskbar_box", "box_sit", 2.0)
        order = list(dict.fromkeys(s.anim for s in self._play_until_sitting(cat, body)))
        self.assertEqual(order[order.index("box_sit_in"):][:3], ["box_sit_in", "box_sit", "box_sit_out"])

    def _play_until_stretched(self, cat, body) -> list:
        seen = []
        while not seen or seen[-1].anim != "hover_stretch":
            seen.append(body.tick(1 / 144))
            self.assertLess(len(seen), 144 * 30, "never woke up")
        return seen

    def test_held_cat_swings_under_the_cursor_and_settles(self) -> None:
        import math

        import brain

        for facing in ("right", "left"):
            cat = brain.CatBrain(self._make_metrics(), 196, 196)
            cat.x, cat.y, cat.facing = 700.0, 200.0, facing
            sx, sy = cat._scruff(0.0)
            cat.on_drag_start(round(cat.x + sx), round(cat.y + sy))  # in mid-air: hangs at once
            for _ in range(60):
                cat.tick(1 / 144)
            mx, my = cat._cursor
            tilts, frames = [], []
            for k in range(144 * 8):
                cat.on_drag_move(round(mx) + 10 * min(k, 29), round(my))  # 290 px to the right in 0.2 s, then still
                st = cat.tick(1 / 144)
                self.assertEqual(st.anim, "dragged")
                tilts.append(st.tilt_deg)
                frames.append(st.frame_idx)
            self.assertLess(min(tilts[:60]), -10.0, "the body did not lag behind the hand")
            self.assertGreater(max(tilts[60:300]), 5.0, "it did not swing back")
            self.assertLessEqual(max(map(abs, tilts)), 35.0)
            self.assertLess(max(map(abs, tilts[-144:])), 2.0, "still swinging after 7 s")
            if facing == "right":  # legs trail the body's turn: toward +x in the facing-right frames
                self.assertGreater(max(frames[:40]), 20)
            else:
                self.assertLess(min(frames[:40]), 12)

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        cat.on_drag_start(900, 300)
        for k in range(300):  # long frames and a cursor that teleports
            cat.on_drag_move(420 + (k % 7) * 160, 200 + (k % 3) * 90)
            st = cat.tick(0.1)
            self.assertTrue(math.isfinite(st.tilt_deg) and abs(st.tilt_deg) <= 35.0)
            self.assertTrue(math.isfinite(cat._legs) and 0 <= st.frame_idx < EXPECTED_FRAME_COUNTS[st.anim])

    def test_letting_go_sets_the_paws_down_or_drops(self) -> None:
        for lift_px in (0, 40):  # standing, and half lifted with the hind paws on the floor
            cat, body, (mx, my) = self._grab_on_floor()
            floor = round(cat._floor_y_for_x(cat.x))
            for k in range(144):
                cat.on_drag_move(mx, round(my - lift_px * min(1.0, k / 100)))
                st = body.tick(1 / 144)
            self.assertEqual((st.anim, st.frame_idx == 0), ("drag_lift", lift_px == 0))
            cat.on_drag_end()
            shown = [st] + [body.tick(1 / 144) for _ in range(150)]
            lifts = [s.frame_idx for s in shown if s.anim == "drag_lift"]
            self.assertEqual(lifts, sorted(lifts, reverse=True))
            self.assertLessEqual(len(lifts), 49 // 2 + 2, "slower than the lift")
            self.assertEqual({s.y for s in shown}, {floor})
            self.assertIn("idle_sit", [s.anim for s in shown])
            self.assertTrue(all(s.tilt_deg == 0.0 and not s.dissolve for s in shown))
            for a, b in zip(shown, shown[1:]):
                self.assertTrue(self._continuous((a.anim, a.frame_idx, a.facing), (b.anim, b.frame_idx, b.facing)))

        cat, body, (mx, my) = self._grab_on_floor()  # hanging well above the floor, swinging
        for k in range(160):
            cat.on_drag_move(mx + 8 * max(0, k - 145), my - 2 * min(k, 120))
            st = body.tick(1 / 144)
        self.assertEqual(st.anim, "dragged")
        self.assertLess(st.tilt_deg, -1.0)
        cat.on_drag_end()
        shown = [body.tick(1 / 144) for _ in range(300)]
        self.assertEqual(shown[0].anim, "dragged_out")
        tilts = [abs(s.tilt_deg) for s in shown]
        self.assertEqual(tilts, sorted(tilts, reverse=True), "the angle snapped")
        self.assertEqual(tilts[round(0.15 * 144) + 1], 0.0)
        self.assertTrue({"jump", "idle_sit"} <= {s.anim for s in shown})
        self.assertEqual(shown[-1].y, round(cat._floor_y_for_x(cat.x)))

    def test_hovering_at_the_top_of_the_lift_never_flickers(self) -> None:
        import math

        cat, body, (mx, my) = self._grab_on_floor()
        k = 0
        while cat.lift < 1.0:  # up to where the paws leave the floor
            k += 1
            cat.on_drag_move(mx, round(my - k * 0.5))
            body.tick(1 / 144)
        edge = my - k * 0.5
        last, anims = None, set()
        for k in range(1500):  # a few px above and below it, swaying sideways
            cat.on_drag_move(round(mx + 30 * math.sin(k / 40)), round(edge + 6 * math.sin(k / 9)))
            st = body.tick(1 / 144)
            frame = (st.anim, st.frame_idx, st.facing)
            self.assertEqual(st.dissolve, 0.0)
            if last is not None:
                self.assertTrue(self._continuous(last, frame), f"{last} -> {frame}")
            last = frame
            anims.add(st.anim)
        self.assertEqual(anims, {"drag_lift", "dragged"})

    def test_swinging_cat_turns_around_the_scruff_without_clipping(self) -> None:
        from main import GatoMatzApp

        app = GatoMatzApp(size_name="large", enable_tray=False)
        try:
            pivot = app.brain._scruff(1.0)
            for idx in range(0, EXPECTED_FRAME_COUNTS["dragged"], 8):
                frame = app.cat_photos["dragged"]["right"][idx]
                for tilt in (-35.0, 35.0):
                    turned = app._compose_rgba_frame(frame, [], None, (0.0, 0.0), 1.0, tilt, pivot)
                    left, top, right, bottom = turned.getchannel("A").getbbox()
                    self.assertTrue(0 < left and 0 < top and right < app.canvas_w and bottom < app.canvas_h, (idx, tilt))
        finally:
            app.close()

    def test_icon_perch_jump_to_desktop_stays_on_desktop(self) -> None:
        import brain

        metrics = self._make_metrics()
        metrics = type(metrics)(
            screen_w=metrics.screen_w,
            screen_h=metrics.screen_h,
            work_left=0,
            work_top=0,
            work_right=1920,
            work_bottom=1080,
            taskbar_left=0,
            taskbar_top=1032,
            taskbar_right=1920,
            taskbar_bottom=1080,
            taskbar_visible=True,
            taskbar_auto_hidden=True,
            live_tray_rect=(0, 1032, 1920, 1080),
            taskbar_icon_zones=((760, 1032, 1160, 1080),),
        )
        cat = brain.CatBrain(metrics, 196, 196)
        cat.set_mode("roam_all")
        cat.x = 880.0
        cat.y = float(1032 - round(196 * 0.98))
        cat._on_icon_perch = True
        cat._start_jump_to_desktop()
        self.assertFalse(cat._on_icon_perch)
        for _ in range(int(cat._phase_duration * 60) + 5):
            cat.tick(1 / 60)
        self.assertLess(cat.y, 1032 - round(196 * 0.98) - 20)
        cat._enter_chase_butterfly(on_desktop=True)
        for _ in range(20):
            cat.tick(1 / 60)
            self.assertNotEqual(cat._override_kind, "taskbar_hop", "Desktop pose was yanked back to taskbar")

    def test_bubble_leaves_with_its_pose_and_clicks_wait_for_the_answer(self) -> None:
        import brain
        from transitions import Transitions

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        cat._enter_edge_peek_pose()
        cat._walk_back_inward("edge_peek_return", False)
        self.assertFalse(any(body.tick(1 / 144).bubble_text for _ in range(400)), "an old bubble came back")

        cat = brain.CatBrain(self._make_metrics(), 196, 196)
        body = Transitions(cat)
        cat._enter_pose("taskbar_sleep", "sleep", 5.0)
        for _ in range(400):
            body.tick(1 / 144)
        chosen = cat.on_click(int(cat.x) + 150, int(cat.y))
        for _ in range(30):  # an impatient user: the cat still gets to the first answer
            body.tick(1 / 144)
            self.assertEqual(cat.on_click(int(cat.x) + 150, int(cat.y)), chosen)

    def test_in_between_clips_match_the_renderer(self) -> None:
        import ast
        from pathlib import Path

        import sprites

        tree = ast.parse((Path(PROJECT_ROOT) / "estudio-3d" / "anims.py").read_text(encoding="utf-8"))
        leads = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign | ast.Assign) and "LEADS" in ast.unparse(n).split("=")[0])
        for key, value in zip(leads.keys, leads.values):
            _home, frames, moving = value.elts
            self.assertEqual(sprites.TRANSITION_FRAME_COUNTS[f"{key.value}_in"], frames.value)
            self.assertEqual(f"{key.value}_out" in sprites.TRANSITION_FRAME_COUNTS, moving.value)

    def test_paws_stay_on_the_visible_side_of_the_screen_floor(self) -> None:
        import brain
        import sprites

        for size_name, px in sprites.SIZE_PRESETS.items():
            cat = brain.CatBrain(self._make_metrics(), px, px)
            visible = cat.metrics.screen_h - int(round(cat.y))  # sprite rows above the bottom of the screen
            for anim, sides in sprites.build_all_sprites(size_name=size_name).items():
                for idx in range(0, len(sides["right"]), 24):
                    below = sides["right"][idx].getchannel("A").crop((0, visible, px, px))
                    self.assertLess(below.getextrema()[1], 192, f"{size_name} {anim}[{idx}] is cut by the screen edge")

    def test_speech_bubble_pops_in_and_fades_out(self) -> None:
        from main import BUBBLE_POP_SEC, GatoMatzApp

        app = GatoMatzApp(size_name="small", enable_tray=False, show_bubbles=True)
        try:
            app.brain._enter_pose("taskbar_sit", "idle_sit", 9.0)
            app.brain._set_bubble("Miau!", 0.5)
            levels = []
            for _ in range(60):
                app._step(1 / 60)
                levels.append(app._bubble_level)
            self.assertLess(levels[0], 0.3)
            self.assertEqual(max(levels), 1.0)
            self.assertEqual(levels[-1], 0.0)
            self.assertLessEqual(max(abs(b - a) for a, b in zip(levels, levels[1:])), 1 / 60 / BUBBLE_POP_SEC + 1e-6)

            state = app._last_state  # against the left border the whole text stays on the screen
            state.x, state.facing, state.bubble_text = 0, "left", "Arranha, arranha~"
            app._render_state(state)
            (_text, _size, (bubble_x, _y), _level) = app._last_composite_key[2]
            self.assertGreaterEqual(bubble_x - app.cat_offset_x, app._get_bubble_image(state.bubble_text).width / 2)
        finally:
            app.close()

    def test_jump_is_parabola_with_crouch_and_landing(self) -> None:
        import brain

        plan = brain._plan_jump(900.0, 600.0, 40.0)  # leap UP 300px, apex 40px above target
        total = brain._jump_total_sec(plan)
        samples = [brain._jump_sample(total * i / 400, plan) for i in range(401)]
        self.assertEqual(samples[0], (0.0, 900.0, 0))  # crouch
        self.assertEqual(samples[-1][:2], (1.0, 600.0))
        frames = [f for _u, _y, f in samples]
        self.assertEqual(frames, sorted(frames))  # the pose never jumps back
        self.assertEqual(frames[-1], EXPECTED_FRAME_COUNTS["jump"] - 1)  # settled after landing
        self.assertLessEqual(max(b - a for a, b in zip(frames, frames[1:])), 2)  # and never skips ahead
        self.assertAlmostEqual(min(y for _u, y, _f in samples), 560.0, delta=1.0)
        # Ballistic: constant second difference of y in time while airborne
        dt = total / 400
        air = [y for u, y, f in samples if 0.0 < u < 1.0]
        second = [air[i + 1] - 2 * air[i] + air[i - 1] for i in range(1, len(air) - 1)]
        for d2 in second:
            self.assertAlmostEqual(d2, brain.JUMP_GRAVITY * dt * dt, delta=1e-6)

    def test_merge_zones_keeps_different_heights_apart(self) -> None:
        from win_screen import _merge_horizontal_zones

        merged = _merge_horizontal_zones([(1624, 1032, 1920, 1080), (1468, 1010, 1624, 1080), (850, 1032, 895, 1080), (895, 1032, 983, 1080)])
        self.assertEqual(merged, ((850, 1032, 983, 1080), (1468, 1010, 1624, 1080), (1624, 1032, 1920, 1080)))

    def _type(self, cat, seconds, x, bottom, ledges=(), step=12.0, hwnd=7):
        """Run the cat while someone types at ``x``; returns how many ticks it covered the text cursor."""
        hidden = 0
        for i in range(int(seconds * 60)):
            if i % 6 == 0:  # main.py polls at 10 Hz, the text cursor is read at 2 Hz
                cat.update_window_ledges(ledges)
                cat.update_caret((int(x + (i // 30) * step) % 1900, bottom - 20, bottom, hwnd))
            cat.tick(1 / 60)
            hidden += cat._hides_caret()
        return hidden

    def test_only_a_moving_text_cursor_counts_as_typing(self) -> None:
        from brain import CatBrain, TYPING_RESTS_SEC

        cat = CatBrain(self._make_metrics(), 196, 196)
        for caret in ((100, 10, 30, 7), (300, 10, 30, 7), (300, 10, 30, 8), (500, 10, 30, 8), None):
            cat.update_caret(caret)  # clicks here and there, in two windows
            self.assertFalse(cat.typing)
        self._type(cat, 3.0, 400, 300)
        self.assertTrue(cat.typing)
        for _ in range(int(TYPING_RESTS_SEC * 60) + 60):
            cat.tick(1 / 60)
        self.assertFalse(cat.typing)  # back to its own things

    def test_cat_sits_on_the_window_being_written_in(self) -> None:
        from brain import CatBrain

        mine, other = (700, 1500, 500, 7), (100, 600, 400, 9)
        for mode in ("roam_all", "taskbar_only"):
            for seed in range(8):
                cat = CatBrain(self._make_metrics(), 196, 196)
                cat._rng.seed(seed)
                cat.set_mode(mode)
                cat.set_summoned(seed % 2 == 0)
                self._type(cat, 45.0, 1000, 800, (other, mine), step=1.0)
                self.assertEqual(cat._window, mine, f"{mode} seed {seed}: {cat._auto_phase}")
                self.assertLessEqual(abs(cat.x + 98 - 1090), 2.0 * 196)
                self.assertIsNone(cat.bubble_text)

    def test_cat_never_stays_over_the_line_being_written(self) -> None:
        from brain import CatBrain

        for mode in ("roam_all", "taskbar_only"):
            for seed in range(8):
                for x in (358, 960, 1700):  # a chat box at the bottom of a maximised window, which has no ledge
                    cat = CatBrain(self._make_metrics(), 196, 196)
                    cat._rng.seed(seed)
                    cat.set_mode(mode)
                    cat.set_summoned(True)
                    cat.x = float(x - 98)
                    self._type(cat, 25.0, x, 1000, step=2.0)
                    self.assertEqual(self._type(cat, 20.0, x + 100, 1000, step=2.0), 0, f"{mode} seed {seed} x {x}")

    def test_cat_waits_under_a_line_high_on_the_screen(self) -> None:
        from brain import CatBrain

        cat = CatBrain(self._make_metrics(), 196, 196)
        cat.set_summoned(True)
        cat.x = 0.0
        self.assertEqual(self._type(cat, 40.0, 1200, 400, step=1.0), 0)
        self.assertTrue(cat._is_on_ledge())
        self.assertLessEqual(abs(cat.x + 98 - 1280), 2.0 * 196)

    def test_stationary_cat_ignores_typing(self) -> None:
        from brain import CatBrain

        cat = CatBrain(self._make_metrics(), 196, 196)
        cat.set_summoned(True)
        cat.set_stationary(True)
        at = (cat.x, cat.y)
        self._type(cat, 10.0, cat.x + 98, 1000, step=1.0)
        self.assertEqual((cat.x, cat.y), at)

    def _run_until(self, cat, body, done, minutes: float = 1.0) -> list:
        seen = []
        while not done():
            seen.append(body.tick(1 / 144))
            self.assertLess(len(seen), 144 * 60 * minutes, f"stuck in {cat._auto_phase}")
        return seen

    def test_cat_walks_to_the_bowl_empties_it_and_grooms(self) -> None:
        for mode in ("taskbar_only", "roam_all"):
            for x in (0.0, 860.0, 1724.0):
                cat, body = self._floor_cat(mode, x)
                cat.offer_food()
                bowl = cat.prop
                self._run_until(cat, body, lambda: cat.anim == "eat" and not body._clips)
                self.assertLessEqual(abs(bowl.x - cat.x - cat._bowl_x(cat.facing)), 1.0, "the mouth misses the bowl")
                self._run_until(cat, body, lambda: cat.anim == "groom")
                self.assertLess(bowl.full, 0.02)
                self._run_until(cat, body, lambda: cat.prop is None)
                self.assertFalse(cat._errand)

    def test_startled_cat_goes_back_to_its_bowl(self) -> None:
        cat, body = self._floor_cat()
        cat.offer_food()
        self._run_until(cat, body, lambda: cat.prop.full < 0.5)
        cat.on_drag_start(int(cat.x) + 100, 960)
        cat.on_drag_move(300, 500)
        for _ in range(100):
            body.tick(1 / 144)
        left = cat.prop.full
        self.assertGreater(left, 0.4, "it ate while held in the air")
        cat.on_drag_end()
        self._run_until(cat, body, lambda: cat.anim == "eat")
        self.assertEqual(cat.prop.full, left)
        self._run_until(cat, body, lambda: cat.prop is None)

    def test_cat_fetches_the_ball_back_to_where_it_was_thrown(self) -> None:
        for mode, start in (("taskbar_only", (400, 500)), ("roam_all", (1700, 900)), ("taskbar_only", (1900, 1079))):
            cat, body = self._floor_cat(mode)
            cat.throw_ball(*start)
            home = cat.prop.home_x
            seen = self._run_until(cat, body, lambda: cat.prop.carried)
            self.assertIn("hunt_wiggle", {s.anim for s in seen}, "it did not wait for the ball to stop")
            watching = [s.facing for s in seen if s.anim == "hunt_wiggle"][-1]
            self.assertEqual(watching, next(s.facing for s in reversed(seen) if s.anim == "trot_run"), "it looked away from the ball")
            self.assertGreater(cat.prop.bounces, 1)
            self._run_until(cat, body, lambda: not cat._errand)
            self.assertLessEqual(abs(cat.x - home), 0.35 * cat.sprite_w)  # a whole number of strides
            self.assertFalse(cat.prop.carried)

    def test_dropped_ball_is_fetched_again(self) -> None:
        cat, body = self._floor_cat()
        cat.throw_ball(400, 500)
        self._run_until(cat, body, lambda: cat._auto_phase == "ball_return")
        cat.on_click(int(cat.x) + 98, int(cat.y))
        cat.drop_ball()  # main.py does this as soon as a pose without a mouth position shows
        self._run_until(cat, body, lambda: cat.prop.carried)
        self._run_until(cat, body, lambda: not cat._errand)

    def test_errands_survive_windows_edges_and_a_busy_user(self) -> None:
        import random

        for seed in range(6):
            rng = random.Random(seed)
            cat, body = self._floor_cat("roam_all" if seed % 2 else "taskbar_only")
            cat._rng.seed(seed)
            last = None
            for n in range(144 * 90):
                if n % 2000 == 500:
                    rng.choice((cat.offer_food, lambda: cat.throw_ball(rng.uniform(0, 1920), rng.uniform(0, 1079))))()
                if n % 3000 == 1500:
                    cat.update_window_ledges(rng.choice(((), ((300, 1200, 600, 5),))))
                if rng.random() < 0.002:
                    rng.choice((cat.on_click, cat.on_hover_enter))(int(cat.x) + 98, int(cat.y) + 98)
                    if cat.prop is not None and cat.prop.carried and cat.reacting:
                        cat.drop_ball()
                st = body.tick(1 / 144)
                frame = (st.anim, st.frame_idx, st.facing)
                if last is not None and not st.dissolve:
                    self.assertTrue(self._continuous(last, frame), f"{last} -> {frame} (seed {seed}, tick {n})")
                last = frame
            cat.update_window_ledges(())
            self._run_until(cat, body, lambda: not cat._errand, 2.0)

    def test_laser_is_chased_across_the_floor_and_forgotten_when_off(self) -> None:
        cat, body = self._floor_cat(x=100.0)
        cat.set_laser(True)
        seen = set()
        for n in range(144 * 20):
            cat.update_cursor(1500 + 10 * (n // 14 % 2), 1000)
            seen.add(body.tick(1 / 144).anim)
        self.assertTrue({"trot_run", "hunt_wiggle", "jump"} <= seen, seen)
        self.assertLess(abs(cat.x + 98 - 1500), 196 * 1.5)
        cat.set_laser(False)
        self._play_until_sitting(cat, body)

    def test_laser_makes_the_cat_run_at_any_height_and_turn_back_after_it(self) -> None:
        for y in (1000, 450):  # within a leap, and too high for one
            cat, body = self._floor_cat(x=800.0)
            cat.update_cursor(1300, y)
            cat.set_laser(True)
            seen = {s.anim for s in self._run_until(cat, body, lambda: cat.x > 950.0)}
            self.assertIn("trot_run", seen)
            self.assertNotIn("jump", seen, "it leapt at the dot from afar")
            last = None
            for n in range(144 * 30):
                cat.update_cursor(int(960 + 700 * math.sin(n * 0.8 / 144)), y)
                st = body.tick(1 / 144)
                frame = (st.anim, st.frame_idx, st.facing)
                if last is not None and not st.dissolve:
                    self.assertTrue(self._continuous(last, frame), f"{last} -> {frame} (tick {n})")
                if last is not None and last[0] == "hunt_wiggle" != st.anim:
                    self.assertEqual(st.anim, "hunt_pounce_in", "it got ready to leap and did not")
                last = frame
        cat, body = self._floor_cat(x=200.0)
        cat.set_laser(True)
        cat.update_cursor(1700, 1000)
        self._run_until(cat, body, lambda: cat.x > 700.0)
        cat.update_cursor(100, 1000)
        self._run_until(cat, body, lambda: cat.facing == "left")
        self.assertLess(cat.x, 900.0, "it ran on to where the dot no longer was")

    def test_cat_sleeps_more_at_night(self) -> None:
        asleep = []
        for night in (False, True):
            cat, body = self._floor_cat()
            cat.night = night
            asleep.append(sum(body.tick(1 / 144).anim == "sleep" for _ in range(144 * 600)))
        self.assertGreater(asleep[1], 2 * asleep[0])

    def test_news_is_told_awake_even_by_a_cat_told_to_stay_put(self) -> None:
        for stationary in (False, True):
            cat, body = self._floor_cat()
            cat.set_stationary(stationary)
            cat.night = True
            self._run_until(cat, body, lambda: cat.anim == "sleep", 5.0)
            at = cat.x
            cat.tell("pausa", "Hora de beber água!")
            seen = self._run_until(cat, body, lambda: cat.bubble_text == "Hora de beber água!" and not body._clips, 0.25)
            self.assertEqual(cat.telling, "Hora de beber água!")
            self.assertTrue(seen)
            if stationary:
                self.assertEqual(cat.x, at)


class TestRoutineAndSounds(unittest.TestCase):
    def test_greetings_come_once_a_day_even_after_a_restart(self) -> None:
        from datetime import datetime

        from routine import Routine

        morning = datetime(2027, 1, 1, 8)
        routine = Routine()
        self.assertEqual([k for k, _ in routine.due(morning, 3.0, 0.0, "", True)], ["festa", "dia"])
        self.assertEqual(Routine(routine.greeted).due(morning, 3.0, 0.0, "", True), [])
        self.assertEqual(routine.due(datetime(2027, 1, 2, 15), 3.0, 0.0, "", True), [])
        self.assertEqual(routine.due(datetime(2027, 1, 3, 8), 3.0, 0.0, "", True), [("dia", "Bom dia!")])

    def test_special_days_and_birthdays(self) -> None:
        from datetime import date

        from routine import parse_birthday, special_day

        self.assertEqual(parse_birthday(" 7/3 "), "07/03")
        self.assertEqual(parse_birthday(""), "")
        for wrong in ("31/02", "abc", "12", "1/13", "1/1/1990"):
            self.assertIsNone(parse_birthday(wrong), wrong)
        self.assertEqual(special_day(date(2026, 12, 25)), "Feliz Natal!")
        self.assertEqual(special_day(date(2027, 1, 1)), "Feliz Ano Novo!")
        self.assertEqual(special_day(date(2027, 3, 7), "07/03"), "Feliz aniversário!")
        self.assertEqual(special_day(date(2027, 2, 28), "29/02"), "Feliz aniversário!")
        self.assertIsNone(special_day(date(2028, 2, 28), "29/02"))
        self.assertIsNone(special_day(date(2027, 3, 8), "07/03"))

    def test_break_reminder_counts_only_time_in_use(self) -> None:
        from datetime import datetime

        from routine import BREAK_AFTER_SEC, Routine

        now = datetime(2027, 3, 8, 15)
        routine = Routine()
        self.assertEqual(routine.due(now, BREAK_AFTER_SEC - 10, 0.0, "", True), [])
        self.assertEqual(routine.due(now, 3.0, 400.0, "", True), [])  # got up: starts again
        self.assertEqual(routine.due(now, BREAK_AFTER_SEC - 10, 0.0, "", True), [])
        self.assertEqual(routine.due(now, 10.0, 0.0, "", True)[0][0], "pausa")
        self.assertEqual(routine.due(now, BREAK_AFTER_SEC, 0.0, "", False), [])  # turned off

    def test_sounds_exist_and_follow_only_what_the_user_asked_for(self) -> None:
        import wave

        import sounds

        for name in (*sounds.MEOWS, *sounds.LOOPS.values(), "bolinha"):
            with wave.open(str(sounds.SOUNDS_DIR / f"{name}.wav")) as wav:
                self.assertEqual((wav.getsampwidth(), wav.getcomptype()), (2, "NONE"), name)
        played = []
        with mock.patch.object(sounds.winsound, "PlaySound", lambda name, flags: played.append(name and os.path.basename(name))):
            player = sounds.Sounds()
            for pose in (None, "hover_purr", "hover_purr", None, "click_meow", None):
                player.follow(pose)
            player.enabled = False
            player.follow("eat")
            player.once("bolinha")
            deadline = time.monotonic() + 2.0
            while len(played) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)
        self.assertEqual(played[:2], ["ronronar.wav", None])
        self.assertEqual(len(played), 3)
        self.assertIn(played[2].removesuffix(".wav"), sounds.MEOWS)

    def test_food_toys_and_profile_from_the_menu(self) -> None:
        import tempfile

        import main

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "is_busy_fullscreen", return_value=False):
            path = os.path.join(tmp, "s.json")
            app = main.GatoMatzApp(size_name="small", stationary=True, enable_tray=False, persist_settings=True, settings_path=path)
            try:
                self.assertEqual(app.name, "Matz")
                app.sounds.enabled = False
                app._handle_action("give_food")
                self.assertFalse(app.stationary)
                self.assertEqual(app.brain.prop.kind, "bowl")
                app._step(0.01)
                self.assertIsNotNone(app.prop_window._key)
                app._handle_action("throw_ball")
                self.assertEqual(app.brain.prop.kind, "ball")
                for _ in range(3000):
                    app._step(1 / 60)
                    if app.brain.prop.carried and app._last_state.anim == "trot_run":
                        break
                self.assertTrue(app.brain.prop.carried)
                self.assertLess(abs(app.brain.prop.x - app.brain.x - app.sprite_w / 2), app.sprite_w * 0.6)
                app._handle_action("toggle_laser")
                app._step(0.01)
                self.assertIsNotNone(app.laser_window._key)
                app._handle_action("edit_profile")
                dialog = app._profile
                dialog.birthday.insert(0, "40/13")
                dialog.save()
                self.assertTrue(dialog.win.winfo_exists())
                dialog.birthday.delete(0, tk.END)
                dialog.birthday.insert(0, "7/3")
                dialog.name.delete(0, tk.END)
                dialog.name.insert(0, "  Bola   de Neve ")
                dialog.save()
                app._handle_action("toggle_break_reminder")
            finally:
                app.close()
            app = main.GatoMatzApp(size_name="small", enable_tray=False, persist_settings=True, settings_path=path)
            try:
                self.assertEqual((app.name, app.birthday, app.break_reminder), ("Bola de Neve", "07/03", False))
            finally:
                app.close()

    def test_update_version_parsing_and_location_validation(self) -> None:
        import updates

        self.assertEqual(updates.parse_version("v1.5.0"), (1, 5, 0))
        self.assertEqual(updates.parse_version("1.10"), (1, 10))
        for bad in ("", "abc", "v1.5.0-beta", "1..2", "v1.5.0/evil"):
            self.assertIsNone(updates.parse_version(bad), bad)

        self.assertTrue(updates.is_newer("1.6.0", "1.5.0"))
        self.assertTrue(updates.is_newer("1.10.0", "1.9.9"))
        self.assertTrue(updates.is_newer("2.0", "1.9.9"))
        self.assertFalse(updates.is_newer("1.5.0", "1.5.0"))
        self.assertFalse(updates.is_newer("1.5", "1.5.0"))
        self.assertFalse(updates.is_newer("1.4.9", "1.5.0"))

        self.assertEqual(
            updates.extract_release_version("https://github.com/matheusvicente-dev/gatomatz/releases/tag/v1.6.0"),
            "1.6.0",
        )
        self.assertEqual(
            updates.extract_release_version("https://github.com/matheusvicente-dev/gatomatz/releases/tag/v1.6.0?ref=x#top"),
            "1.6.0",
        )
        self.assertEqual(
            updates.extract_release_version("/matheusvicente-dev/gatomatz/releases/tag/v2.0.1"),
            "2.0.1",
        )
        for bad_loc in (
            "https://evil.com/matheusvicente-dev/gatomatz/releases/tag/v9.9.9",
            "https://github.com/other/gatomatz/releases/tag/v9.9.9",
            "https://github.com/matheusvicente-dev/gatomatz/releases",
            "https://github.com/matheusvicente-dev/gatomatz/releases/tag/v1.6.0-rc1",
        ):
            self.assertIsNone(updates.extract_release_version(bad_loc), bad_loc)

    def test_update_check_flow_menu_and_persistence(self) -> None:
        import tempfile

        import main
        import updates

        def drain_until_done(app: main.GatoMatzApp) -> None:
            deadline = time.monotonic() + 2.0
            while app._checking_update and time.monotonic() < deadline:
                app._drain_tray_actions()
                time.sleep(0.01)
            app._drain_tray_actions()
            self.assertFalse(app._checking_update)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "is_busy_fullscreen", return_value=False):
            path = os.path.join(tmp, "s.json")
            app = main.GatoMatzApp(size_name="small", enable_tray=False, persist_settings=True, settings_path=path)
            try:
                self.assertTrue(app.check_updates)
                self.assertIsNone(app.available_update)

                with mock.patch.object(main, "check_latest_version", return_value="99.0.0"):
                    app._handle_action("check_updates")
                    drain_until_done(app)
                self.assertEqual(app.available_update, "99.0.0")
                self.assertIn(("update", "Nova versão v99.0.0!"), app.brain._news)
                app.brain._news.clear()

                # Menu exposes open_update highlighted and calls open_download_page on click
                app.context_menu.show(200, 200, 1920, 1080)
                upd_region = next(r for r in app.context_menu._regions if r.key == "update")
                self.assertEqual(upd_region.action, "open_update")
                self.assertTrue(upd_region.active)
                self.assertEqual(app.context_menu._regions[-1].y2 + 10, app.context_menu._height)
                app.context_menu.hide()

                with mock.patch.object(main, "open_download_page", return_value=True) as mocked_open:
                    app._handle_action("open_update")
                    mocked_open.assert_called_once()

                # Offline error on manual check preserves state and sets error status
                with mock.patch.object(main, "check_latest_version", return_value=None):
                    app._handle_action("check_updates")
                    drain_until_done(app)
                self.assertEqual(app.update_status, "error")
                self.assertIn(("update", "Não consegui checar"), app.brain._news)
                app.brain._news.clear()

                # Up to date clears available_update
                with mock.patch.object(main, "check_latest_version", return_value=updates.APP_VERSION):
                    app._handle_action("check_updates")
                    drain_until_done(app)
                self.assertIsNone(app.available_update)
                self.assertEqual(app.update_status, "up_to_date")
                self.assertIn(("update", "Já estou atualizado!"), app.brain._news)

                # Re-notify a newer version then persist toggle off
                with mock.patch.object(main, "check_latest_version", return_value="99.0.0"):
                    app._handle_action("check_updates")
                    drain_until_done(app)
                app._handle_action("toggle_check_updates")
                self.assertFalse(app.check_updates)
            finally:
                app.close()

            # Restart preserves check_updates=False and remembers available_update without hitting network
            app = main.GatoMatzApp(size_name="small", enable_tray=False, persist_settings=True, settings_path=path)
            try:
                self.assertFalse(app.check_updates)
                self.assertEqual(app.available_update, "99.0.0")
                with mock.patch.object(main, "check_latest_version") as mocked_net:
                    app.enable_tray = True  # simulate real run
                    app._maybe_auto_check_updates("2099-01-01")
                    mocked_net.assert_not_called()
            finally:
                app.close()

            # Auto-check offline tries only once per day (no 3s retry storm)
            app = main.GatoMatzApp(size_name="small", enable_tray=False, persist_settings=False)
            try:
                app.enable_tray = True
                with mock.patch.object(main, "check_latest_version", return_value=None) as mocked_net:
                    app._maybe_auto_check_updates("2099-01-02")
                    drain_until_done(app)
                    app._maybe_auto_check_updates("2099-01-02")
                    drain_until_done(app)
                    self.assertEqual(mocked_net.call_count, 1)
            finally:
                app.close()

    def test_criar_exe_blocks_reusing_old_release_tag(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("criar_exe", os.path.join(PROJECT_ROOT, "ferramentas", "criar_exe.py"))
        criar_exe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(criar_exe)
        with mock.patch.object(criar_exe, "APP_VERSION", "1.4.0"):
            with self.assertRaises(SystemExit):
                criar_exe._check_version_tag()


if __name__ == "__main__":
    unittest.main()
