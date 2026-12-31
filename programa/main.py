"""GatoMatz: a 3D Maine Coon living on the Windows desktop (tkinter, Pillow and Win32 APIs)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, datetime
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from brain import CLICK_INTERACTIONS, HOVER_INTERACTIONS, NEWS_SEC, PROP_FADE_SEC, CatBrain, Particle
from install_shortcuts import (
    is_startup_enabled,
    set_startup_enabled as apply_startup_shortcut,
)
from routine import Routine, is_night, parse_birthday
from sounds import Sounds
from sprites import (
    ANIMATION_KEYS,
    DEFAULT_FPS,
    DEFAULT_SIZE,
    FPS_OPTIONS,
    MASTER_FPS,
    MOUTH,
    SIZE_PRESETS,
    TRAY_ICON_PATH,
    build_all_sprites,
    build_props,
    build_vfx_sprites,
)
from transitions import Transitions
from ui_menu import DEFAULT_NAME, NAME_MAX, DarkContextMenu, MenuState, ProfileDialog
from updates import APP_VERSION, check_latest_version, is_newer, open_download_page
from win_screen import (
    get_live_taskbar_icon_zones,
    get_screen_metrics,
    get_text_caret,
    get_window_ledges,
    is_busy_fullscreen,
    is_desktop_foreground,
    seconds_without_input,
)
from win_tray import SystemTrayIcon, TrayState, claim_single_instance
from win_window import OverlayWindow, WindowController

DRAG_THRESHOLD_PX = 6
METRICS_REFRESH_SEC = 3.0
TASKBAR_POLL_INTERVAL_SEC = 0.10
STANDING_HEIGHT = 0.5  # of the sprite: free room the cat needs above a window to stand on it
Z_SYNC_INTERVAL_SEC = 0.15

NEWS_IN_FRONT_SEC = NEWS_SEC + 5.0  # a cat with something to say comes in front of the windows for a moment
LASER_PX = 22

BUBBLE_POP_SEC = 0.14
BUBBLE_BG_RGBA = (255, 252, 247, 255)
BUBBLE_SHADOW_RGBA = (28, 20, 14, 110)
BUBBLE_BORDER_RGBA = (206, 186, 166, 255)
BUBBLE_TEXT_RGBA = (66, 46, 34, 255)

# Outside the program folder: the .exe unpacks itself into a new temporary folder every time it starts.
SETTINGS_PATH = Path(os.environ.get("APPDATA", Path.home())) / "GatoMatz" / "settings.json"

DEMO_BUBBLES: dict[str, tuple[str, str | None]] = {
    "hover_purr": ("prrr~", "heart"),
    "hover_curious": ("Hum?", "question"),
    "hover_chase_paw": ("paf!", "swish"),
    "hover_stretch": ("aaaah~", "sparkle"),
    "click_meow": ("Miau!", "note"),
    "click_happy_hop": ("Eba!", "star"),
    "click_belly_roll": ("Carinho!", "heart"),
    "click_holy_blessing": ("Bênção felina!", "cross_glow"),
    "sleep": ("zzz", "zzz"),
    "edge_peek": ("Psiu~", None),
    "taskbar_rest": ("Aconchego~", None),
    "corner_stretch": ("Que cantinho bom~", None),
    "edge_react": ("Fim da tela!", "question"),
    "scratch_edge": ("Arranha, arranha~", "swish"),
    "play_yarn": ("Novelo!", "sparkle"),
    "chase_butterfly": ("Pega!", "sparkle"),
    "loaf_knead": ("Pãozinho~", "heart"),
}


def load_settings(settings_path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Load persisted JSON preferences if present and valid."""
    try:
        if not settings_path.is_file():
            return {}
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings(data: dict[str, Any], settings_path: Path = SETTINGS_PATH) -> None:
    """Persist user preferences cleanly to JSON."""
    try:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def _laser_dot() -> Image.Image:
    """Bright red dot with a soft glow."""
    big = Image.new("L", (LASER_PX * 4,) * 2, 0)
    c = LASER_PX * 2
    ImageDraw.Draw(big).ellipse((c - 16, c - 16, c + 16, c + 16), fill=255)
    glow = big.filter(ImageFilter.GaussianBlur(11)).point(lambda a: min(255, int(a * 1.3)))
    dot = Image.new("RGBA", big.size, (255, 30, 30, 0))
    dot.putalpha(ImageChops.lighter(glow, big))
    core = Image.new("L", big.size, 0)
    ImageDraw.Draw(core).ellipse((c - 7, c - 7, c + 7, c + 7), fill=255)
    dot.paste((255, 225, 220, 255), mask=core.filter(ImageFilter.GaussianBlur(3)))
    return dot.convert("RGBa").resize((LASER_PX,) * 2, Image.Resampling.LANCZOS).convert("RGBA")


def _particle_fade(p: Particle) -> float:
    """Opacity over an icon's life: quick fade in, softer fade out."""
    return max(0.0, min(1.0, p.life / 0.30, (p.max_life - p.life) / 0.12))


def _load_bubble_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in (
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_compact_bubble(text: str) -> Image.Image:
    """Rounded speech bubble with a curved tail; the shape is drawn 8x larger so every edge is smooth."""
    font = _load_bubble_font(13)
    text_w = math.ceil(font.getlength(text))
    body_w, body_h, tail_h, margin = max(34, text_w + 22), 24, 6, 5
    size = (body_w + 2 * margin, body_h + tail_h + 2 * margin - 1)
    cx = size[0] / 2

    def silhouette(inset: float) -> Image.Image:
        big = Image.new("L", (size[0] * 8, size[1] * 8), 0)
        draw = ImageDraw.Draw(big)
        box = (margin + inset, margin + inset, margin + body_w - inset, margin + body_h - inset)
        draw.rounded_rectangle([8 * v for v in box], radius=8 * (body_h / 2 - inset), fill=255)
        tip, half = margin + body_h + tail_h - 1.6 * inset, 6.5 - inset  # sides curve in towards the tip
        side = [(half * (1 - t) ** 2 + 0.7 * t, box[3] - 0.5 + (tip - box[3] + 0.5) * t) for t in (k / 12 for k in range(13))]
        outline = [(cx - dx, y) for dx, y in side] + [(cx + dx, y) for dx, y in reversed(side)]
        draw.polygon([(8 * x, 8 * y) for x, y in outline], fill=255)
        return big.resize(size, Image.Resampling.LANCZOS)

    def layer(rgba: tuple[int, int, int, int], mask: Image.Image) -> Image.Image:
        out = Image.new("RGBA", size, rgba[:3])
        out.putalpha(mask.point(lambda a: a * rgba[3] // 255))
        return out

    shape = silhouette(0.0)
    shadow = ImageChops.offset(shape, 0, 1).filter(ImageFilter.GaussianBlur(2.2))
    bubble = Image.alpha_composite(layer(BUBBLE_SHADOW_RGBA, shadow), layer(BUBBLE_BORDER_RGBA, shape))
    bubble = Image.alpha_composite(bubble, layer(BUBBLE_BG_RGBA, silhouette(1.0)))
    ImageDraw.Draw(bubble).text((cx, margin + body_h / 2 + 4.5), text, font=font, fill=BUBBLE_TEXT_RGBA, anchor="ms")
    return bubble


class GatoMatzApp:
    """Desktop overlay application rendering the animated tabby cat."""

    def __init__(
        self,
        size_name: str | None = None,
        mode: str | None = None,
        stationary: bool | None = None,
        demo_state: str | None = None,
        enable_tray: bool = True,
        auto_size: bool | None = None,
        show_bubbles: bool | None = None,
        fps: int | None = None,
        persist_settings: bool | None = None,
        settings_path: Path | str | None = None,
    ) -> None:
        self._settings_path = (
            Path(settings_path) if settings_path is not None else SETTINGS_PATH
        )
        if persist_settings is None:
            self.persist_settings = bool(enable_tray and not demo_state)
        else:
            self.persist_settings = bool(
                persist_settings and (enable_tray or settings_path is not None) and not demo_state
            )

        saved = load_settings(self._settings_path) if self.persist_settings else {}

        if auto_size is not None:
            self.auto_size = bool(auto_size)
        elif size_name is not None:
            self.auto_size = size_name == "auto" or size_name not in SIZE_PRESETS
        elif "auto_size" in saved:
            self.auto_size = bool(saved["auto_size"])
        elif saved.get("size_name") in SIZE_PRESETS:
            self.auto_size = False
        else:
            self.auto_size = True

        if mode is not None:
            self.mode = mode if mode in ("roam_all", "taskbar_only") else "roam_all"
        elif saved.get("mode") in ("roam_all", "taskbar_only"):
            self.mode = str(saved["mode"])
        else:
            self.mode = "roam_all"

        if stationary is not None:
            self.stationary = bool(stationary)
        elif "stationary" in saved:
            self.stationary = bool(saved["stationary"])
        else:
            self.stationary = False

        if show_bubbles is not None:
            self.show_bubbles = bool(show_bubbles)
        elif "show_bubbles" in saved:
            self.show_bubbles = bool(saved["show_bubbles"])
        else:
            self.show_bubbles = True

        self.follow_typing = bool(saved.get("follow_typing", True))
        self.sounds = Sounds(bool(saved.get("sounds", True)))
        self.break_reminder = bool(saved.get("break_reminder", True))
        self.check_updates = bool(saved.get("check_updates", True))
        self._update_checked_day = str(saved.get("update_checked_day") or "")
        self._update_notified = str(saved.get("update_notified") or "")
        self._update_attempted_day = ""
        self._checking_update = False
        self.available_update: str | None = (
            self._update_notified if is_newer(self._update_notified, APP_VERSION) else None
        )
        self.update_status = ""
        self.name = str(saved.get("name") or DEFAULT_NAME)[:NAME_MAX]
        self.birthday = parse_birthday(str(saved.get("birthday") or "")) or ""
        greeted = saved.get("greeted")
        self.routine = Routine(greeted if isinstance(greeted, list) else None)
        self._front_until = 0.0
        self._bounces = 0

        wanted_fps = fps if fps is not None else saved.get("fps")
        self.fps = wanted_fps if wanted_fps in FPS_OPTIONS else DEFAULT_FPS

        self.demo_state = demo_state
        self.enable_tray = enable_tray
        self.summoned = False
        self.startup_enabled = self._read_startup_enabled()
        self._menu_open = False
        self._closed = False
        self._after_id: str | None = None
        self._last_state: Any = None

        saved_size = saved.get("size_name")
        if self.auto_size:
            self.size_name = self._compute_effective_size()
        elif size_name in SIZE_PRESETS:
            self.size_name = str(size_name)
        elif saved_size in SIZE_PRESETS:
            self.size_name = str(saved_size)
        else:
            self.size_name = DEFAULT_SIZE

        self.root = tk.Tk()
        self.root.title("GatoMatz")
        self.root.overrideredirect(True)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._asset_cache: dict[str, dict[str, Any]] = {}
        self.cat_photos: dict[str, dict[str, Sequence[Image.Image]]] = {}
        self.vfx_photos: dict[str, Image.Image] = {}
        self._bubble_cache: dict[str, Image.Image] = {}

        self.canvas = tk.Canvas(
            self.root,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self._last_composite_key: tuple[Any, ...] | None = None
        self._last_composite_img: Image.Image | None = None
        self._last_layered_pos: tuple[int, int] | None = None
        self._last_cat_img: Image.Image | None = None
        self._fade_from: Image.Image | None = None
        self._fade_left = self._fade_sec = 0.0
        self._bubble_text: str | None = None  # last thing said, kept while its bubble fades out
        self._bubble_level = 0.0  # 0 hidden .. 1 fully open
        self._bubble_at = (0.0, 0.0)

        self._load_size_assets(self.size_name)
        self.metrics = get_screen_metrics()
        self.brain = CatBrain(self.metrics, self.sprite_w, self.sprite_h)
        self.transitions = Transitions(self.brain)
        self.brain.set_mode(self.mode)
        self.brain.set_stationary(self.stationary)

        # Resolve Win32 top-level window and apply non-activating layered overlay styles.
        self.root.update_idletasks()
        self.window_ctrl = WindowController(self.root)
        self.window_ctrl.apply_no_activate_styles(layered=True)

        self.prop_window = OverlayWindow(self.root)
        self.prop_window.win.bind("<ButtonRelease-1>", self._on_prop_click)
        self.laser_window = OverlayWindow(self.root, click_through=True)
        self._laser_img = _laser_dot()
        self._profile: ProfileDialog | None = None

        # Pointer tracking state for distinguishing click vs drag.
        self._pointer_down = False
        self._is_dragging = False
        self._drag_start_x = 0
        self._drag_start_y = 0
        self._demo_elapsed = 0.0

        start_x = self.metrics.work_left + max(
            0, (self.metrics.work_right - self.metrics.work_left - self.sprite_w) // 2
        )
        start_y = max(0, self.metrics.taskbar_top - self.sprite_h)
        self._last_cat_rect: tuple[int, int, int, int] = (
            start_x,
            start_y,
            start_x + self.sprite_w,
            start_y + self.sprite_h,
        )

        self.context_menu = DarkContextMenu(
            self.root,
            on_action=self._handle_action,
            get_state=self._get_menu_state,
            on_close=self._on_menu_closed,
        )

        self._bind_events()

        self._action_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.tray_icon: SystemTrayIcon | None = None
        if self.enable_tray:
            self._start_tray_icon()

        self._last_tick_time = time.monotonic()
        self._last_metrics_time = self._last_tick_time
        self._last_taskbar_poll_time = self._last_tick_time
        self._last_z_sync_time = self._last_tick_time
        self._next_tick_time = self._last_tick_time

        # Initial placement, frame render, and Z-order sync before entering loop.
        self._step(0.016)
        self.window_ctrl.sync_z_order(
            summoned=self.summoned,
            menu_open=self._menu_open,
        )

    def _compute_effective_size(self) -> str:
        """Return context-aware preset size: large on Desktop, medium over apps."""
        if (not self.summoned) or is_desktop_foreground():
            return "large"
        return "medium"

    def _start_tray_icon(self) -> None:
        """Start the Win32 notification icon."""
        self.tray_icon = SystemTrayIcon(
            icon_path=str(TRAY_ICON_PATH),
            tooltip=self.name,
            on_action=self._enqueue_tray_action,
            get_state=self._get_tray_state,
        )
        self.tray_icon.start()

    def _enqueue_tray_action(self, action: str, payload: Any = None) -> None:
        """Thread-safe queue bridge from Win32 tray thread to Tk main thread."""
        self._action_queue.put((action, payload))

    @staticmethod
    def _read_startup_enabled() -> bool:
        try:
            return bool(is_startup_enabled())
        except Exception:
            return False

    def _save_current_settings(self) -> None:
        if not self.persist_settings:
            return
        save_settings(
            {
                "show_bubbles": self.show_bubbles,
                "follow_typing": self.follow_typing,
                "sounds": self.sounds.enabled,
                "break_reminder": self.break_reminder,
                "check_updates": self.check_updates,
                "update_checked_day": self._update_checked_day,
                "update_notified": self._update_notified,
                "name": self.name,
                "birthday": self.birthday,
                "greeted": self.routine.greeted,
                "fps": self.fps,
                "auto_size": self.auto_size,
                "size_name": self.size_name,
                "mode": self.mode,
                "stationary": self.stationary,
            },
            self._settings_path,
        )

    def _get_tray_state(self) -> TrayState:
        """Snapshot current pet state for the tray right-click menu."""
        self.startup_enabled = self._read_startup_enabled()
        return TrayState(
            summoned=self.summoned,
            stationary=self.stationary,
            mode=self.mode,
            size_name=self.size_name,
            auto_size=self.auto_size,
            show_bubbles=self.show_bubbles,
            follow_typing=self.follow_typing,
            fps=self.fps,
            startup_enabled=self.startup_enabled,
            sounds=self.sounds.enabled,
            break_reminder=self.break_reminder,
            laser=self.brain.laser,
            name=self.name,
            check_updates=self.check_updates,
            available_update=self.available_update,
        )

    def _get_menu_state(self) -> MenuState:
        """Snapshot current pet state for the dark custom context menu."""
        self.startup_enabled = self._read_startup_enabled()
        return MenuState(
            summoned=self.summoned,
            stationary=self.stationary,
            mode=self.mode,
            size_name=self.size_name,
            auto_size=self.auto_size,
            effective_size_name=self.size_name,
            show_bubbles=self.show_bubbles,
            follow_typing=self.follow_typing,
            fps=self.fps,
            startup_enabled=self.startup_enabled,
            sounds=self.sounds.enabled,
            break_reminder=self.break_reminder,
            laser=self.brain.laser,
            name=self.name,
            check_updates=self.check_updates,
            available_update=self.available_update,
            update_status=self.update_status,
        )

    def _handle_action(self, action: str, payload: Any = None) -> None:
        """Dispatch a UI or tray action safely on the Tk main thread."""
        if action == "summon_toggle":
            self.set_summoned(not self.summoned)
        elif action == "summon":
            target = (not self.summoned) if payload is None else bool(payload)
            self.set_summoned(target)
        elif action == "toggle_stationary":
            self.set_stationary(not self.stationary)
        elif action == "toggle_bubbles":
            target = (not self.show_bubbles) if payload is None else bool(payload)
            self.set_show_bubbles(target)
        elif action == "toggle_typing":
            self.follow_typing = not self.follow_typing
            self._save_current_settings()
        elif action == "toggle_sounds":
            self.sounds.enabled = not self.sounds.enabled
            self._save_current_settings()
        elif action == "toggle_break_reminder":
            self.break_reminder = not self.break_reminder
            self._save_current_settings()
        elif action == "give_food":
            self._let_walk()
            self.brain.offer_food()
        elif action == "throw_ball":
            self._throw_ball(*self.root.winfo_pointerxy())
        elif action == "toggle_laser":
            self._let_walk()
            self.brain.set_laser(not self.brain.laser)
        elif action == "edit_profile":
            self._edit_profile()
        elif action == "toggle_check_updates":
            self.check_updates = not self.check_updates
            self._save_current_settings()
        elif action == "check_updates":
            self._start_update_check(manual=True)
        elif action == "open_update":
            open_download_page()
        elif action == "update_result" and isinstance(payload, tuple) and len(payload) == 2:
            self._on_update_result(payload[0], bool(payload[1]))
        elif action == "toggle_startup":
            target = (not self.startup_enabled) if payload is None else bool(payload)
            self.set_startup_enabled(target)
        elif action == "set_mode" and payload in ("roam_all", "taskbar_only"):
            self._set_mode(str(payload))
        elif action == "set_size" and (payload == "auto" or payload in SIZE_PRESETS):
            self._set_size(str(payload))
        elif action == "set_fps" and payload in FPS_OPTIONS:
            self.fps = int(payload)
            self._save_current_settings()
        elif action == "trigger_click":
            self._trigger_menu_click()
        elif action == "trigger_hover":
            self._trigger_menu_hover()
        elif action == "quit":
            self.close()

    def _let_walk(self) -> None:
        """Food and toys are across the floor: a cat told to stay put is free again."""
        if self.stationary:
            self.set_stationary(False)

    def _throw_ball(self, x: int, y: int) -> None:
        self._let_walk()
        self._bounces = 0
        self.brain.throw_ball(x, y)

    def _on_prop_click(self, event: tk.Event[Any]) -> None:
        if self.brain.prop is not None and self.brain.prop.kind == "ball":
            self._throw_ball(event.x_root, event.y_root)

    def _edit_profile(self) -> None:
        if self._profile is not None:
            self._profile.win.destroy()
        self._profile = ProfileDialog(self.root, self.name, self.birthday, self._save_profile)

    def _save_profile(self, name: str, birthday: str) -> None:
        self.name, self.birthday = name, birthday
        if self.tray_icon is not None:
            self.tray_icon.set_tooltip(name)
        self._save_current_settings()

    def _maybe_auto_check_updates(self, today: str) -> None:
        """Check GitHub Releases at most once per day in the background when enabled."""
        if not (self.enable_tray and not self.demo_state and self.check_updates):
            return
        if self._checking_update or today in (self._update_checked_day, self._update_attempted_day):
            return
        self._update_attempted_day = today
        self._start_update_check(manual=False)

    def _start_update_check(self, manual: bool) -> None:
        if self._checking_update:
            return
        self._checking_update = True
        if manual:
            self.update_status = "checking"

        def worker() -> None:
            latest = check_latest_version()
            self._action_queue.put(("update_result", (latest, manual)))

        threading.Thread(target=worker, name="GatoMatzUpdateCheck", daemon=True).start()

    def _on_update_result(self, latest: str | None, manual: bool) -> None:
        self._checking_update = False
        if latest is None:
            if manual:
                self.update_status = "error"
                if self.show_bubbles:
                    self.brain.tell("update", "Não consegui checar")
            return
        self._update_checked_day = date.today().isoformat()
        if is_newer(latest, APP_VERSION):
            self.available_update = latest
            self.update_status = "available"
            if manual or self._update_notified != latest:
                self._update_notified = latest
                if self.show_bubbles and (manual or not is_busy_fullscreen()):
                    self.brain.tell("update", f"Nova versão v{latest}!")
        else:
            self.available_update = None
            self.update_status = "up_to_date"
            if manual and self.show_bubbles:
                self.brain.tell("update", "Já estou atualizado!")
        self._save_current_settings()

    def _follow_routine(self, elapsed: float) -> None:
        """Night naps, greetings and break reminders; a film or a game is never interrupted."""
        now = datetime.now()
        self.brain.night = is_night(now)
        self._maybe_auto_check_updates(now.date().isoformat())
        if is_busy_fullscreen():
            return
        news = self.routine.due(now, elapsed, seconds_without_input(), self.birthday, self.break_reminder and self.show_bubbles)
        for kind, text in news:
            self.brain.tell(kind, text)
        if news:
            self._save_current_settings()

    def _drain_tray_actions(self) -> None:
        """Execute queued tray actions safely on the Tk main thread."""
        while True:
            try:
                action, payload = self._action_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_action(action, payload)
            if self._closed:
                return

    def _load_size_assets(self, size_name: str) -> None:
        """Build or reuse cached 32-bit RGBA sprites/VFX for size_name."""
        entry = self._asset_cache.get(size_name)
        if entry is None:
            raw_sprites = build_all_sprites(size_name=size_name)
            raw_vfx = build_vfx_sprites(size_name=size_name)

            sample_img = raw_sprites[ANIMATION_KEYS[0]]["right"][0]
            sprite_w, sprite_h = sample_img.size
            pad_x = max(56, sprite_w // 2 + 24)
            pad_top = max(56, int(sprite_h * 0.80))
            pad_bottom = 4

            entry = {
                "sprite_w": sprite_w,
                "sprite_h": sprite_h,
                "pad_x": pad_x,
                "pad_top": pad_top,
                "pad_bottom": pad_bottom,
                "canvas_w": sprite_w + 2 * pad_x,
                "canvas_h": sprite_h + pad_top + pad_bottom,
                "cat_photos": raw_sprites,
                "vfx_photos": raw_vfx,
                "props": build_props(size_name),
            }
            self._asset_cache[size_name] = entry

        self.sprite_w = entry["sprite_w"]
        self.sprite_h = entry["sprite_h"]
        self.pad_x = entry["pad_x"]
        self.pad_top = entry["pad_top"]
        self.pad_bottom = entry["pad_bottom"]
        self.cat_offset_x = self.pad_x
        self.cat_offset_y = self.pad_top
        self.canvas_w = entry["canvas_w"]
        self.canvas_h = entry["canvas_h"]
        self.cat_photos = entry["cat_photos"]
        self.vfx_photos = entry["vfx_photos"]
        self.props = entry["props"]

        self.canvas.config(width=self.canvas_w, height=self.canvas_h)
        self.root.geometry(f"{self.canvas_w}x{self.canvas_h}")
        self._last_composite_key = None
        self._last_composite_img = None
        self._last_layered_pos = None
        self._last_cat_img = None
        self._fade_from = None

    def _get_head_top_y(self, anim: str, facing: str, frame_idx: int) -> int:
        """Topmost visible row on the head's side of the frame, so a raised tail does not count."""
        frames = self.cat_photos[anim][facing]
        w, h = self.sprite_w, self.sprite_h
        head = (0.42, 0.95) if facing == "right" else (0.05, 0.58)
        side = frames[frame_idx % len(frames)].getchannel("A").crop((round(head[0] * w), 0, round(head[1] * w), h))
        return (side.getbbox() or (0, 0))[1]

    def _bind_events(self) -> None:
        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<ButtonPress-1>", self._on_b1_press)
        self.canvas.bind("<B1-Motion>", self._on_b1_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_b1_release)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.root.bind("<Escape>", lambda _e: self.close())

    def _on_enter(self, event: tk.Event[Any]) -> None:
        self.brain.on_hover_enter(event.x_root, event.y_root)

    def _on_motion(self, event: tk.Event[Any]) -> None:
        self.brain.on_hover_move(event.x_root, event.y_root)

    def _on_b1_press(self, event: tk.Event[Any]) -> None:
        self._pointer_down = True
        self._is_dragging = False
        self._drag_start_x = event.x_root
        self._drag_start_y = event.y_root

    def _on_b1_motion(self, event: tk.Event[Any]) -> None:
        if not self._pointer_down:
            return
        if not self._is_dragging:
            dist = math.hypot(
                event.x_root - self._drag_start_x,
                event.y_root - self._drag_start_y,
            )
            if dist >= DRAG_THRESHOLD_PX:
                self._is_dragging = True
                self.brain.on_drag_start(self._drag_start_x, self._drag_start_y)
        if self._is_dragging:
            self.brain.on_drag_move(event.x_root, event.y_root)

    def _on_b1_release(self, event: tk.Event[Any]) -> None:
        if not self._pointer_down:
            return
        was_dragging = self._is_dragging
        self._pointer_down = False
        self._is_dragging = False
        if was_dragging:
            self.brain.on_drag_end()
        else:
            self.brain.on_click(event.x_root, event.y_root)

    def _on_right_click(self, event: tk.Event[Any]) -> None:
        self._menu_open = True
        self.context_menu.show(
            event.x_root,
            event.y_root,
            self.metrics.screen_w,
            self.metrics.screen_h,
        )

    def _on_menu_closed(self) -> None:
        self._menu_open = False

    def _apply_size(self, size_name: str, render_now: bool = True) -> None:
        """Switch active sprite preset if different from current size_name."""
        if size_name not in SIZE_PRESETS or size_name == self.size_name:
            return
        self.size_name = size_name
        self._load_size_assets(size_name)
        self.metrics = get_screen_metrics()
        self.brain.update_metrics(self.metrics, self.sprite_w, self.sprite_h)
        if render_now:
            self._step(0.001)

    def _sync_auto_size(self, render_now: bool = True) -> None:
        """Apply context-aware size when auto_size is enabled."""
        if not self.auto_size:
            return
        target_size = self._compute_effective_size()
        if target_size != self.size_name:
            self._apply_size(target_size, render_now=render_now)

    def set_summoned(self, summoned: bool) -> None:
        """Bring the cat to the front or return it to the desktop layer."""
        self.summoned = bool(summoned)
        if self.summoned:
            self.brain.on_summon()
        else:
            self.brain.summoned = False
        self._sync_auto_size(render_now=True)
        self.window_ctrl.sync_z_order(
            summoned=self.summoned,
            menu_open=self._menu_open,
        )

    def set_stationary(self, stationary: bool) -> None:
        """Toggle stationary ('Ficar Parado') behavior mode."""
        self.stationary = bool(stationary)
        self.brain.set_stationary(self.stationary)
        self._save_current_settings()

    def set_show_bubbles(self, enabled: bool) -> None:
        """Toggle speech bubble visibility while preserving emoji/particle VFX."""
        self.show_bubbles = bool(enabled)
        self._last_composite_key = None
        if self._last_state is not None:
            self._render_state(self._last_state)
        self._save_current_settings()

    def set_startup_enabled(self, enabled: bool) -> None:
        """Enable or disable Windows Startup shortcut for automatic launch."""
        target = bool(enabled)
        try:
            apply_startup_shortcut(target)
            self.startup_enabled = self._read_startup_enabled()
        except Exception:
            self.startup_enabled = target

    def _set_mode(self, mode: str) -> None:
        if mode not in ("roam_all", "taskbar_only"):
            return
        self.mode = mode
        if self.stationary:
            self.stationary = False
            self.brain.set_stationary(False)
        self.brain.set_mode(mode)
        self._save_current_settings()

    def _set_size(self, size_name: str) -> None:
        if size_name == "auto":
            self.auto_size = True
            self._sync_auto_size(render_now=True)
            self._save_current_settings()
            return
        if size_name not in SIZE_PRESETS:
            return
        self.auto_size = False
        self._apply_size(size_name, render_now=True)
        self._save_current_settings()

    def _trigger_menu_click(self) -> None:
        if not CLICK_INTERACTIONS:
            return
        cx = (self._last_cat_rect[0] + self._last_cat_rect[2]) // 2
        cy = (self._last_cat_rect[1] + self._last_cat_rect[3]) // 2
        self.brain.on_click(cx, cy)

    def _trigger_menu_hover(self) -> None:
        if not HOVER_INTERACTIONS:
            return
        cx = (self._last_cat_rect[0] + self._last_cat_rect[2]) // 2
        cy = (self._last_cat_rect[1] + self._last_cat_rect[3]) // 2
        self.brain.on_hover_enter(cx, cy)

    def _get_bubble_image(self, text: str) -> Image.Image:
        """Return a cached compact 32-bit RGBA bubble image for text."""
        cached = self._bubble_cache.get(text)
        if cached is None:
            if len(self._bubble_cache) >= 64:
                self._bubble_cache.clear()
            cached = _render_compact_bubble(text)
            self._bubble_cache[text] = cached
        return cached

    def _resolve_particle_canvas_pos(
        self, px: float, py: float, head_top_y: int = 0
    ) -> tuple[float, float]:
        """Convert sprite-relative particle coordinates to cozy clamped canvas coords."""
        cx = max(10.0, min(float(self.canvas_w - 10), self.cat_offset_x + px))
        min_cy = max(10.0, float(self.cat_offset_y + head_top_y - 24))
        cy = max(min_cy, min(float(self.canvas_h - 10), self.cat_offset_y + py))
        return cx, cy

    def _compose_rgba_frame(
        self,
        cat_img: Image.Image,
        resolved_particles: list[tuple[Particle, float, float]],
        bubble_text: str | None,
        bubble_at: tuple[float, float],
        bubble_level: float = 1.0,
        tilt_deg: float = 0.0,
        pivot: tuple[float, float] = (0.0, 0.0),
    ) -> Image.Image:
        """Compose the cat, VFX sprites, and compact speech bubble into one RGBA surface."""
        composite = Image.new("RGBA", (self.canvas_w, self.canvas_h), (0, 0, 0, 0))
        composite.alpha_composite(cat_img, (self.cat_offset_x, self.cat_offset_y))
        if tilt_deg:  # turned premultiplied, or the fur edges darken; on the whole canvas, so no leg is clipped
            centre = (self.cat_offset_x + pivot[0], self.cat_offset_y + pivot[1])
            composite = composite.convert("RGBa").rotate(tilt_deg, Image.Resampling.BILINEAR, center=centre).convert("RGBA")

        for particle, px, py in resolved_particles:
            vfx_img = self.vfx_photos.get(particle.kind)
            if vfx_img is not None:
                fade = _particle_fade(particle)
                if fade < 1.0:
                    vfx_img = vfx_img.copy()
                    vfx_img.putalpha(vfx_img.getchannel("A").point(lambda a: int(a * fade)))
                vx = max(
                    0,
                    min(
                        self.canvas_w - vfx_img.width,
                        int(round(px)) - vfx_img.width // 2,
                    ),
                )
                vy = max(
                    0,
                    min(
                        self.canvas_h - vfx_img.height,
                        int(round(py)) - vfx_img.height // 2,
                    ),
                )
                composite.alpha_composite(vfx_img, (vx, vy))
            elif particle.text:
                text_img = self._get_bubble_image(particle.text)
                vx = max(
                    0,
                    min(
                        self.canvas_w - text_img.width,
                        int(round(px)) - text_img.width // 2,
                    ),
                )
                vy = max(
                    0,
                    min(
                        self.canvas_h - text_img.height,
                        int(round(py)) - text_img.height // 2,
                    ),
                )
                composite.alpha_composite(text_img, (vx, vy))

        if bubble_text:
            bubble_img = self._get_bubble_image(bubble_text)
            if bubble_level < 1.0:  # grows out of the tail
                scale = 0.7 + 0.3 * bubble_level
                small = bubble_img.convert("RGBa").resize([round(v * scale) for v in bubble_img.size], Image.Resampling.BILINEAR)
                bubble_img = small.convert("RGBA")
                bubble_img.putalpha(bubble_img.getchannel("A").point(lambda a: int(a * bubble_level)))
            bx = max(2, min(self.canvas_w - bubble_img.width - 2, round(bubble_at[0] - bubble_img.width / 2)))
            by = max(2, round(bubble_at[1]) - bubble_img.height - 4)
            composite.alpha_composite(bubble_img, (bx, by))

        return composite

    def _head_anchor(self, state: Any) -> tuple[float, float]:
        """Canvas point just above the head, where a speech bubble hangs."""
        top = self._get_head_top_y(state.anim, state.facing, state.frame_idx)
        return self.cat_offset_x + self.sprite_w * (0.6 if state.facing == "right" else 0.4), self.cat_offset_y + top

    def _render_state(
        self, state: Any, bubble_level: float = 1.0, bubble_at: tuple[float, float] | None = None
    ) -> None:
        """Compose 32-bit RGBA surface on change and push via UpdateLayeredWindow."""
        self._last_state = state
        anim = state.anim if state.anim in self.cat_photos else ANIMATION_KEYS[0]
        facing = state.facing if state.facing in ("left", "right") else "right"
        frames = self.cat_photos[anim][facing]
        frame_idx = state.frame_idx % len(frames)
        cat_img = frames[frame_idx]
        head_top_y = self._get_head_top_y(anim, facing, frame_idx)
        fade = self._fade_left / self._fade_sec if self._fade_from is not None else 0.0
        if fade > 0.0:  # blend premultiplied, or the fur edges darken
            cat_img = Image.blend(cat_img.convert("RGBa"), self._fade_from.convert("RGBa"), fade).convert("RGBA")
        self._last_cat_img = cat_img

        cat_x = int(state.x)
        cat_y = int(state.y)
        self._last_cat_rect = (
            cat_x,
            cat_y,
            cat_x + self.sprite_w,
            cat_y + self.sprite_h,
        )

        win_x = cat_x - self.cat_offset_x
        win_y = cat_y - self.cat_offset_y

        particles = tuple(getattr(state, "particles", ()))
        resolved_particles = [
            (p, *self._resolve_particle_canvas_pos(p.x, p.y, head_top_y))
            for p in particles
        ]
        vfx_key = tuple(
            (p.kind, round(cx, 1), round(cy, 1), p.text, round(_particle_fade(p), 2))
            for p, cx, cy in resolved_particles
        )
        bubble_text = getattr(state, "bubble_text", None) if self.show_bubbles else None
        bubble_key = None
        if bubble_text:
            bx, by = bubble_at or self._head_anchor(state)
            half = self._get_bubble_image(bubble_text).width / 2
            bx = round(max(half - win_x, min(self.metrics.screen_w - half - win_x, bx)))  # whole on the screen
            bubble_at = (bx, round(by))
            bubble_key = (bubble_text, self.size_name, bubble_at, round(bubble_level, 2))
        tilt = round(state.tilt_deg, 1)
        sprite_key = (anim, facing, frame_idx, self.size_name, round(fade, 3), tilt, state.pivot if tilt else None)
        composite_key = (sprite_key, vfx_key, bubble_key)

        if composite_key != self._last_composite_key or self._last_composite_img is None:
            self._last_composite_img = self._compose_rgba_frame(
                cat_img, resolved_particles, bubble_text, bubble_at or (0.0, 0.0), bubble_level, tilt, state.pivot
            )
            self._last_composite_key = composite_key
            if self.window_ctrl.update_layered_frame(
                self._last_composite_img, win_x, win_y
            ):
                self._last_layered_pos = (win_x, win_y)
            else:
                self.window_ctrl.move_no_activate(
                    win_x, win_y, self.canvas_w, self.canvas_h
                )
        elif self._last_layered_pos != (win_x, win_y):
            self._last_layered_pos = (win_x, win_y)
            self.window_ctrl.move_no_activate(
                win_x, win_y, self.canvas_w, self.canvas_h
            )

    def _draw_prop(self, state: Any) -> None:
        """Bowl or ball in its own window, just in front of the cat; and the laser dot at the pointer."""
        prop = self.brain.prop
        if prop is not None and prop.carried:
            mouth = MOUTH.get(state.anim)
            if mouth is None:
                self.brain.drop_ball()
            else:
                mx, my = mouth[state.frame_idx % len(mouth)]
                prop.x = state.x + self.sprite_w * (mx if state.facing == "right" else 1.0 - mx)
                prop.y = state.y + self.sprite_h * my + 0.5 * self.props["bolinha"].height
        if prop is None:
            self.prop_window.hide()
        else:
            fade = 1.0 if prop.left is None else min(1.0, prop.left / PROP_FADE_SEC)
            key = (prop.kind, self.size_name, round(prop.full, 2), round(prop.angle / 3.0), round(fade, 2))
            if prop.kind == "bowl":
                img = Image.blend(self.props["potinho_vazio"], self.props["potinho_cheio"], key[2])
            else:
                img = self.props["bolinha"].rotate(-3.0 * key[3], Image.Resampling.BICUBIC)
            if fade < 1.0:
                img = img.copy()
                img.putalpha(img.getchannel("A").point(lambda a: int(a * fade)))
            self.prop_window.draw(img, round(prop.x - img.width / 2), round(prop.y - img.height), key)
        if self.brain.laser:
            px, py = self.root.winfo_pointerxy()
            self.laser_window.draw(self._laser_img, px - LASER_PX // 2, py - LASER_PX // 2, "laser")
        else:
            self.laser_window.hide()

    def _make_sounds(self, state: Any) -> None:
        prop = self.brain.prop
        eating = state.anim == "eat" and prop is not None and prop.kind == "bowl"
        self.sounds.follow(state.anim if self.brain.reacting or eating else None)
        bounces = prop.bounces if prop is not None else 0
        if bounces > self._bounces:
            self.sounds.once("bolinha")
        self._bounces = bounces

    def _step(self, dt: float) -> None:
        state = self.transitions.tick(dt)
        if state.bubble_text and state.bubble_text == self.brain.telling:
            self._front_until = time.monotonic() + NEWS_IN_FRONT_SEC
            self.brain.telling = None
        self._make_sounds(state)

        if self.demo_state and self.demo_state in self.cat_photos:
            self._demo_elapsed += dt
            frames = self.cat_photos[self.demo_state]["right"]
            state.anim = self.demo_state
            state.facing = "right"
            state.frame_idx = int(self._demo_elapsed * MASTER_FPS) % len(frames)
            bubble, vfx_kind = DEMO_BUBBLES.get(self.demo_state, (None, None))
            if bubble and not state.bubble_text:
                state.bubble_text = bubble
            if vfx_kind and vfx_kind in self.vfx_photos and not state.particles:
                head_top_y = self._get_head_top_y(
                    state.anim, state.facing, state.frame_idx
                )
                state.particles = [
                    Particle(
                        kind=vfx_kind,
                        x=self.sprite_w * 0.78,
                        y=float(head_top_y + 4),
                        vx=0.0,
                        vy=0.0,
                        life=0.5,
                        max_life=1.0,
                    )
                ]

        self._fade_left = max(0.0, self._fade_left - dt)
        if state.dissolve and self._last_cat_img is not None:
            self._fade_from, self._fade_left, self._fade_sec = self._last_cat_img, state.dissolve, state.dissolve

        head = self._head_anchor(state)
        if state.bubble_text and state.bubble_text != self._bubble_text:
            self._bubble_text, self._bubble_level = state.bubble_text, 0.0
        if self._bubble_level <= 0.0:
            self._bubble_at = head
        follow = min(1.0, dt / 0.10)  # floats after the head without trembling
        self._bubble_at = tuple(old + (new - old) * follow for old, new in zip(self._bubble_at, head))
        change = dt / BUBBLE_POP_SEC
        self._bubble_level = max(0.0, min(1.0, self._bubble_level + (change if state.bubble_text else -change)))
        state.bubble_text = self._bubble_text if self._bubble_level > 0.0 else None
        if state.bubble_text is None:
            self._bubble_text = None
        self._render_state(state, self._bubble_level, self._bubble_at)
        self._draw_prop(state)

    def _tick(self) -> None:
        if self._closed:
            return

        self.root.update()  # a timer that is always due starves Tk's queue: without this no mouse event ever arrives
        if self._closed:
            return
        self._drain_tray_actions()
        if self._closed:
            return

        now = time.monotonic()
        dt = min(0.1, max(0.001, now - self._last_tick_time))
        self._last_tick_time = now

        if now - self._last_metrics_time >= METRICS_REFRESH_SEC:
            self._follow_routine(now - self._last_metrics_time)
            self._last_metrics_time = now
            self.metrics = get_screen_metrics()
            self.brain.update_metrics(self.metrics, self.sprite_w, self.sprite_h)

        if now - self._last_taskbar_poll_time >= TASKBAR_POLL_INTERVAL_SEC:
            self._last_taskbar_poll_time = now
            tb_visible, tb_top, tb_zones = get_live_taskbar_icon_zones(
                self.metrics.screen_w, self.metrics.screen_h
            )
            self.brain.update_taskbar_zones(tb_visible, tb_top, tb_zones)
            self.brain.update_cursor(*self.root.winfo_pointerxy())
            if self.brain.uses_windows:
                # Unless summoned the cat is drawn behind the windows: only edges with the desktop above them show it.
                band = int(self.sprite_h * STANDING_HEIGHT)
                self.brain.update_window_ledges(get_window_ledges(self.metrics, band, behind=not self.summoned))
            self.brain.update_caret(get_text_caret() if self.follow_typing else None)

        z_sync_due = now - self._last_z_sync_time >= Z_SYNC_INTERVAL_SEC
        if z_sync_due:
            self._last_z_sync_time = now
            self._sync_auto_size(render_now=False)

        self._step(dt)

        if z_sync_due:
            self.window_ctrl.sync_z_order(
                summoned=self.summoned or now < self._front_until,
                menu_open=self._menu_open,
            )
            if self.brain.prop is not None:
                self.prop_window.stack_above(self.window_ctrl)
            if self.brain.laser:
                self.laser_window.keep_on_top()

        if not self._closed:
            # Tk timers on Windows drift by up to 15 ms (33 ms asked gave 22 fps), so sleep to the exact deadline.
            self._next_tick_time = max(self._next_tick_time + 1.0 / self.fps, time.monotonic())
            time.sleep(max(0.0, self._next_tick_time - time.monotonic()))
            self._after_id = self.root.after(0, self._tick)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        if getattr(self, "context_menu", None) is not None:
            try:
                if self.context_menu.is_open():
                    self.context_menu.hide()
            except Exception:
                pass
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
            self.tray_icon = None
        self.sounds.stop()
        for overlay in (getattr(self, "prop_window", None), getattr(self, "laser_window", None)):
            if overlay is not None:
                overlay.close()
        if getattr(self, "window_ctrl", None) is not None:
            try:
                self.window_ctrl.cleanup()
            except Exception:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self._next_tick_time = time.monotonic()
        self._after_id = self.root.after(0, self._tick)
        self.root.mainloop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GatoMatz: um gatinho 3D na area de trabalho do Windows."
    )
    parser.add_argument(
        "--size",
        choices=("auto",) + tuple(SIZE_PRESETS.keys()),
        default=None,
        help="Tamanho do gatinho: auto (padrao: Grande no Desktop, Medio sobre janelas), small (110px), medium (150px) ou large (196px).",
    )
    parser.add_argument(
        "--mode",
        choices=("roam_all", "taskbar_only"),
        default=None,
        help="Modo de movimentacao: roam_all ou taskbar_only.",
    )
    parser.add_argument(
        "--stationary",
        action="store_true",
        default=None,
        help="Inicia no modo Ficar Parado (sem deslocamento autonomo).",
    )
    parser.add_argument(
        "--no-bubbles",
        dest="show_bubbles",
        action="store_false",
        default=None,
        help="Oculta os baloes de texto e mostra apenas reacoes com emojis/particulas.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        choices=FPS_OPTIONS,
        default=None,
        help="Quadros por segundo da animacao (padrao: a ultima escolha do menu).",
    )
    parser.add_argument(
        "--demo-state",
        type=str,
        default=None,
        help="Forca uma animacao especifica para verificacao/capturas.",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Desativa o icone da bandeja do sistema (util para testes automatizados).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not (args.no_tray or args.demo_state or claim_single_instance()):
        return
    app = GatoMatzApp(
        size_name=args.size,
        mode=args.mode,
        stationary=args.stationary,
        demo_state=args.demo_state,
        enable_tray=not args.no_tray,
        show_bubbles=args.show_bubbles,
        fps=args.fps,
    )
    app.run()


if __name__ == "__main__":
    main()
