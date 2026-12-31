"""Modern dark-theme frameless popup menu of GatoMatz."""

from __future__ import annotations

from dataclasses import dataclass
import math
import tkinter as tk
from typing import Any, Callable

from routine import parse_birthday
from sprites import DEFAULT_FPS, FPS_OPTIONS
from updates import APP_VERSION

TRANSPARENT_KEY = "#ff00ff"
CARD_BG = "#18181f"
CARD_BORDER = "#2e2e3a"
SURFACE_BG = "#20202a"
SURFACE_BORDER = "#2a2a36"
PILL_HOVER_BG = "#262634"
ACCENT_GOLD = "#e4b255"
ACCENT_GOLD_HOVER = "#edc16d"
ACCENT_TEXT = "#16161c"
TEXT_PRIMARY = "#f3f3f7"
TEXT_SECONDARY = "#c8c8d6"
TEXT_MUTED = "#8b8b9e"
DIVIDER_COLOR = "#262632"
DANGER_TEXT = "#f27474"
DANGER_HOVER_BG = "#2f1d23"
SWITCH_OFF_BG = "#2b2b38"
SWITCH_OFF_BORDER = "#3a3a4b"

DEFAULT_NAME = "Matz"
NAME_MAX = 20

MENU_WIDTH = 252
CARD_RADIUS = 12
INNER_PAD_X = 12
SCREEN_MARGIN = 8

FONT_BODY = ("Segoe UI", -12)
FONT_BODY_BOLD = ("Segoe UI", -12, "bold")
FONT_HEADER = ("Segoe UI", -10, "bold")
FONT_PILL = ("Segoe UI", -11, "bold")
FONT_PILL_REGULAR = ("Segoe UI", -11)
FONT_CAPTION = ("Segoe UI", -10)

_SIZE_LABELS = {
    "small": "Pequeno",
    "medium": "Médio",
    "large": "Grande",
}


@dataclass
class MenuState:
    """Snapshot of pet state displayed by :class:`DarkContextMenu`."""

    summoned: bool = False
    stationary: bool = False
    mode: str = "roam_all"
    size_name: str = "large"
    auto_size: bool = True
    effective_size_name: str = "large"
    show_bubbles: bool = True
    follow_typing: bool = True
    startup_enabled: bool = True
    fps: int = DEFAULT_FPS
    sounds: bool = True
    break_reminder: bool = True
    laser: bool = False
    name: str = DEFAULT_NAME
    check_updates: bool = True
    available_update: str | None = None
    update_status: str = ""


@dataclass
class _HitRegion:
    """Interactive rectangular hit target inside the menu canvas."""

    key: str
    x1: int
    y1: int
    x2: int
    y2: int
    action: str
    payload: Any
    kind: str  # "button" | "toggle" | "segment" | "danger"
    active: bool = False
    label: str = ""
    radius: int = 8


def _rounded_rect_points(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    steps: int = 16,
) -> list[float]:
    """Build polygon vertices for a crisp rounded rectangle."""
    r = max(0.0, min(radius, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    if r <= 0.5:
        return [x1, y1, x2, y1, x2, y2, x1, y2]

    pts: list[float] = []
    corners = [
        (x2 - r, y1 + r, -math.pi / 2.0, 0.0),
        (x2 - r, y2 - r, 0.0, math.pi / 2.0),
        (x1 + r, y2 - r, math.pi / 2.0, math.pi),
        (x1 + r, y1 + r, math.pi, 3.0 * math.pi / 2.0),
    ]
    for cx, cy, start_a, end_a in corners:
        for i in range(steps + 1):
            ang = start_a + (end_a - start_a) * (i / steps)
            pts.append(cx + r * math.cos(ang))
            pts.append(cy + r * math.sin(ang))
    return pts


def _draw_rounded_rect(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    fill: str,
    outline: str = "",
    width: int = 1,
    tags: tuple[str, ...] = (),
) -> int:
    """Draw a rounded rectangle on ``canvas`` using crisp polygon vertices."""
    pts = _rounded_rect_points(x1, y1, x2, y2, radius)
    return canvas.create_polygon(
        pts,
        fill=fill,
        outline=outline,
        width=width if outline else 0,
        tags=tags,
    )


class DarkContextMenu:
    """Frameless dark-theme custom popup menu drawn on a rounded Tk Canvas."""

    def __init__(
        self,
        parent: tk.Misc,
        on_action: Callable[[str, Any], None],
        get_state: Callable[[], MenuState],
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._parent = parent
        self._on_action = on_action
        self._get_state = get_state
        self._on_close = on_close

        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._open = False
        self._width = MENU_WIDTH
        self._height = 320
        self._regions: list[_HitRegion] = []
        self._hovered_key: str | None = None
        self._focus_ready = False
        self._focus_after_id: str | None = None

    def is_open(self) -> bool:
        """Return True while the custom popup menu is currently visible."""
        if not self._open or self._win is None:
            return False
        try:
            return bool(self._win.winfo_exists())
        except tk.TclError:
            return False

    def show(
        self,
        screen_x: int,
        screen_y: int,
        screen_w: int,
        screen_h: int,
    ) -> None:
        """Build, clamp inside screen bounds, and display the dark popup menu."""
        if self.is_open():
            self.hide()

        state = self._get_state()
        self._hovered_key = None
        self._focus_ready = False

        layout_height = self._compute_height(state)
        self._height = layout_height

        x, y = self._clamp_position(
            screen_x, screen_y, screen_w, screen_h, self._width, self._height
        )

        win = tk.Toplevel(self._parent)
        win.withdraw()
        win.overrideredirect(True)
        win.wm_attributes("-topmost", True)
        win.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        win.configure(bg=TRANSPARENT_KEY)

        canvas = tk.Canvas(
            win,
            width=self._width,
            height=self._height,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
            cursor="arrow",
        )
        canvas.pack(fill=tk.BOTH, expand=True)

        self._win = win
        self._canvas = canvas
        self._open = True

        self._render_menu(state)

        win.geometry(f"{self._width}x{self._height}+{x}+{y}")
        win.deiconify()
        win.update_idletasks()
        try:
            win.focus_force()
        except tk.TclError:
            pass

        win.bind("<Escape>", self._handle_escape)
        win.bind("<FocusOut>", self._handle_focus_out)
        canvas.bind("<Motion>", self._handle_motion)
        canvas.bind("<Leave>", self._handle_leave)
        canvas.bind("<Button-1>", self._handle_click)

        # Allow initial focus settlement before treating FocusOut as dismissal.
        self._focus_after_id = win.after(60, self._mark_focus_ready)

    def hide(self) -> None:
        """Dismiss the popup menu cleanly and notify ``on_close`` once."""
        was_open = self._open or (self._win is not None)
        self._open = False
        self._hovered_key = None
        self._regions.clear()
        self._focus_ready = False

        win = self._win
        after_id = self._focus_after_id
        self._focus_after_id = None
        self._win = None
        self._canvas = None

        if win is not None:
            if after_id is not None:
                try:
                    win.after_cancel(after_id)
                except tk.TclError:
                    pass
            try:
                if win.winfo_exists():
                    win.destroy()
            except tk.TclError:
                pass

        if was_open and self._on_close is not None:
            self._on_close()

    def _mark_focus_ready(self) -> None:
        self._focus_after_id = None
        if self._open:
            self._focus_ready = True

    @staticmethod
    def _compute_height(state: MenuState) -> int:
        caption_h = 16 if state.auto_size else 0
        # Top pad (10) + summon (32+5) + stationary (28+4) + divider (5)
        # + food and toys (16+28+6) + mode (16+28+6) + size (16+28+caption_h+6) + fps (16+28+6) + interact (16+26+5)
        # + divider (5) + toggles (6*26+5*3+5) + profile (26+3) + update (26+5) + divider (5) + quit (28) + bottom pad (10)
        return 615 + caption_h

    @staticmethod
    def _clamp_position(
        screen_x: int,
        screen_y: int,
        screen_w: int,
        screen_h: int,
        w: int,
        h: int,
    ) -> tuple[int, int]:
        """Compute clamped top-left position, flipping upward near the floor."""
        target_x = screen_x - w if screen_x > screen_w - w - 16 else screen_x
        target_y = screen_y - h if screen_y > screen_h - h - 16 else screen_y

        min_x = SCREEN_MARGIN if screen_w >= w + 2 * SCREEN_MARGIN else 0
        min_y = SCREEN_MARGIN if screen_h >= h + 2 * SCREEN_MARGIN else 0
        max_x = max(min_x, screen_w - w - min_x)
        max_y = max(min_y, screen_h - h - min_y)

        clamped_x = max(min_x, min(max_x, int(target_x)))
        clamped_y = max(min_y, min(max_y, int(target_y)))
        return clamped_x, clamped_y

    def _render_menu(self, state: MenuState) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        canvas.delete("all")
        self._regions.clear()

        w = self._width
        h = self._height
        x_left = INNER_PAD_X
        x_right = w - INNER_PAD_X
        content_w = x_right - x_left

        # Outer rounded card with 1px crisp border inside transparent key cutout.
        _draw_rounded_rect(
            canvas,
            1,
            1,
            w - 2,
            h - 2,
            CARD_RADIUS,
            fill=CARD_BG,
            outline=CARD_BORDER,
            width=1,
            tags=("card",),
        )

        y = 10

        # 1. Primary summon / return action button
        summon_label = (
            "Voltar à Área de Trabalho" if state.summoned else "Trazer para frente"
        )
        self._regions.append(
            _HitRegion(
                key="summon",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 32,
                action="summon",
                payload=not state.summoned,
                kind="button",
                active=state.summoned,
                label=summon_label,
                radius=8,
            )
        )
        y += 32 + 5

        # 2. Stationary toggle row with sleek ON/OFF pill
        self._regions.append(
            _HitRegion(
                key="stationary",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 28,
                action="toggle_stationary",
                payload=None,
                kind="toggle",
                active=state.stationary,
                label="Ficar Parado",
                radius=8,
            )
        )
        y += 28 + 4

        # Divider
        canvas.create_line(x_left, y, x_right, y, fill=DIVIDER_COLOR, width=1)
        y += 5

        # Food and toys (Comida | Bolinha | Laser)
        canvas.create_text(
            x_left + 2,
            y + 6,
            text="CUIDAR E BRINCAR",
            font=FONT_HEADER,
            fill=TEXT_MUTED,
            anchor=tk.W,
        )
        y += 16
        care_defs = [
            ("give_food", "Comida", False),
            ("throw_ball", "Bolinha", False),
            ("toggle_laser", "Laser", state.laser),
        ]
        care_w = (content_w - 2 * 6) // 3
        for i, (action, label, is_active) in enumerate(care_defs):
            self._regions.append(
                _HitRegion(
                    key=action,
                    x1=x_left + i * (care_w + 6),
                    y1=y,
                    x2=x_left + i * (care_w + 6) + care_w,
                    y2=y + 28,
                    action=action,
                    payload=None,
                    kind="segment" if is_active else "button",
                    active=is_active,
                    label=label,
                    radius=7,
                )
            )
        y += 28 + 6

        # 3. Mode segmented control
        canvas.create_text(
            x_left + 2,
            y + 6,
            text="MODO",
            font=FONT_HEADER,
            fill=TEXT_MUTED,
            anchor=tk.W,
        )
        y += 16

        _draw_rounded_rect(
            canvas,
            x_left,
            y,
            x_right,
            y + 28,
            8,
            fill=SURFACE_BG,
            outline=SURFACE_BORDER,
            width=1,
        )
        seg_gap = 2
        half_w = (content_w - 6 - seg_gap) // 2
        mode_defs = [
            ("mode_roam", "Tela toda", "roam_all", x_left + 3, x_left + 3 + half_w),
            (
                "mode_floor",
                "Só no chão",
                "taskbar_only",
                x_left + 3 + half_w + seg_gap,
                x_right - 3,
            ),
        ]
        for key, label, mode_val, sx1, sx2 in mode_defs:
            self._regions.append(
                _HitRegion(
                    key=key,
                    x1=sx1,
                    y1=y + 3,
                    x2=sx2,
                    y2=y + 25,
                    action="set_mode",
                    payload=mode_val,
                    kind="segment",
                    active=(state.mode == mode_val),
                    label=label,
                    radius=6,
                )
            )
        y += 28 + 6

        # 4. Size segmented control (Auto | P | M | G)
        canvas.create_text(
            x_left + 2,
            y + 6,
            text="TAMANHO",
            font=FONT_HEADER,
            fill=TEXT_MUTED,
            anchor=tk.W,
        )
        if state.auto_size:
            eff_label = _SIZE_LABELS.get(
                state.effective_size_name or state.size_name, "Grande"
            )
            canvas.create_text(
                x_right - 2,
                y + 6,
                text=f"Atual: {eff_label}",
                font=FONT_CAPTION,
                fill=ACCENT_GOLD,
                anchor=tk.E,
            )
        y += 16

        _draw_rounded_rect(
            canvas,
            x_left,
            y,
            x_right,
            y + 28,
            8,
            fill=SURFACE_BG,
            outline=SURFACE_BORDER,
            width=1,
        )
        inner_w = content_w - 6
        auto_w = int(inner_w * 0.34)
        small_gap = 2
        unit_w = (inner_w - auto_w - 3 * small_gap) // 3
        sx = x_left + 3
        size_defs = [
            ("size_auto", "Auto", "auto", auto_w, state.auto_size),
            (
                "size_small",
                "P",
                "small",
                unit_w,
                (not state.auto_size) and state.size_name == "small",
            ),
            (
                "size_medium",
                "M",
                "medium",
                unit_w,
                (not state.auto_size) and state.size_name == "medium",
            ),
            (
                "size_large",
                "G",
                "large",
                (x_right - 3) - (sx + auto_w + 2 * unit_w + 3 * small_gap),
                (not state.auto_size) and state.size_name == "large",
            ),
        ]
        cur_x = sx
        for key, label, size_val, seg_w, is_active in size_defs:
            self._regions.append(
                _HitRegion(
                    key=key,
                    x1=cur_x,
                    y1=y + 3,
                    x2=cur_x + seg_w,
                    y2=y + 25,
                    action="set_size",
                    payload=size_val,
                    kind="segment",
                    active=is_active,
                    label=label,
                    radius=6,
                )
            )
            cur_x += seg_w + small_gap
        y += 28

        if state.auto_size:
            canvas.create_text(
                x_left + 2,
                y + 8,
                text="Auto: Grande no Desktop · Médio em apps",
                font=FONT_CAPTION,
                fill=TEXT_MUTED,
                anchor=tk.W,
            )
            y += 16

        y += 6

        # 5. FPS segmented control (one segment per FPS_OPTIONS entry)
        canvas.create_text(
            x_left + 2,
            y + 6,
            text="FLUIDEZ (FPS)",
            font=FONT_HEADER,
            fill=TEXT_MUTED,
            anchor=tk.W,
        )
        y += 16

        _draw_rounded_rect(
            canvas,
            x_left,
            y,
            x_right,
            y + 28,
            8,
            fill=SURFACE_BG,
            outline=SURFACE_BORDER,
            width=1,
        )
        for i, fps in enumerate(FPS_OPTIONS):
            self._regions.append(
                _HitRegion(
                    key=f"fps_{fps}",
                    x1=sx + i * (inner_w + small_gap) // len(FPS_OPTIONS),
                    y1=y + 3,
                    x2=sx + (i + 1) * (inner_w + small_gap) // len(FPS_OPTIONS) - small_gap,
                    y2=y + 25,
                    action="set_fps",
                    payload=fps,
                    kind="segment",
                    active=(state.fps == fps),
                    label=str(fps),
                    radius=6,
                )
            )
        y += 28 + 6

        # 6. Interaction row (Clique | Hover)
        canvas.create_text(
            x_left + 2,
            y + 6,
            text="INTERAGIR",
            font=FONT_HEADER,
            fill=TEXT_MUTED,
            anchor=tk.W,
        )
        y += 16

        btn_gap = 8
        btn_w = (content_w - btn_gap) // 2
        self._regions.append(
            _HitRegion(
                key="interact_click",
                x1=x_left,
                y1=y,
                x2=x_left + btn_w,
                y2=y + 26,
                action="trigger_click",
                payload=None,
                kind="button",
                active=False,
                label="Clique",
                radius=7,
            )
        )
        self._regions.append(
            _HitRegion(
                key="interact_hover",
                x1=x_left + btn_w + btn_gap,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="trigger_hover",
                payload=None,
                kind="button",
                active=False,
                label="Hover",
                radius=7,
            )
        )
        y += 26 + 5

        # Divider
        canvas.create_line(x_left, y, x_right, y, fill=DIVIDER_COLOR, width=1)
        y += 5

        # 7. Preferences toggles
        self._regions.append(
            _HitRegion(
                key="show_bubbles",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_bubbles",
                payload=None,
                kind="toggle",
                active=state.show_bubbles,
                label="Mostrar falas",
                radius=7,
            )
        )
        y += 26 + 3

        self._regions.append(
            _HitRegion(
                key="follow_typing",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_typing",
                payload=None,
                kind="toggle",
                active=state.follow_typing,
                label="Companhia ao digitar",
                radius=7,
            )
        )
        y += 26 + 3

        self._regions.append(
            _HitRegion(
                key="sounds",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_sounds",
                payload=None,
                kind="toggle",
                active=state.sounds,
                label="Sons",
                radius=7,
            )
        )
        y += 26 + 3

        self._regions.append(
            _HitRegion(
                key="break_reminder",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_break_reminder",
                payload=None,
                kind="toggle",
                active=state.break_reminder,
                label="Lembrete de pausa",
                radius=7,
            )
        )
        y += 26 + 3

        self._regions.append(
            _HitRegion(
                key="startup_enabled",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_startup",
                payload=None,
                kind="toggle",
                active=state.startup_enabled,
                label="Iniciar com o Windows",
                radius=7,
            )
        )
        y += 26 + 3

        self._regions.append(
            _HitRegion(
                key="check_updates",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="toggle_check_updates",
                payload=None,
                kind="toggle",
                active=state.check_updates,
                label="Avisar atualizações",
                radius=7,
            )
        )
        y += 26 + 5

        self._regions.append(
            _HitRegion(
                key="profile",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action="edit_profile",
                payload=None,
                kind="button",
                active=False,
                label="Nome e aniversário...",
                radius=7,
            )
        )
        y += 26 + 3

        if state.available_update:
            upd_action, upd_label, upd_kind, upd_active = (
                "open_update",
                f"Baixar atualização · v{state.available_update}",
                "segment",
                True,
            )
        elif state.update_status == "checking":
            upd_action, upd_label, upd_kind, upd_active = (
                "check_updates",
                "Verificando atualizações...",
                "button",
                False,
            )
        elif state.update_status == "up_to_date":
            upd_action, upd_label, upd_kind, upd_active = (
                "check_updates",
                f"Atualizado · v{APP_VERSION}",
                "button",
                False,
            )
        elif state.update_status == "error":
            upd_action, upd_label, upd_kind, upd_active = (
                "check_updates",
                "Sem conexão · tentar de novo",
                "button",
                False,
            )
        else:
            upd_action, upd_label, upd_kind, upd_active = (
                "check_updates",
                f"Verificar atualizações · v{APP_VERSION}",
                "button",
                False,
            )
        self._regions.append(
            _HitRegion(
                key="update",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 26,
                action=upd_action,
                payload=None,
                kind=upd_kind,
                active=upd_active,
                label=upd_label,
                radius=7,
            )
        )
        y += 26 + 5

        # Divider
        canvas.create_line(x_left, y, x_right, y, fill=DIVIDER_COLOR, width=1)
        y += 5

        # 8. Danger quit footer row
        self._regions.append(
            _HitRegion(
                key="quit",
                x1=x_left,
                y1=y,
                x2=x_right,
                y2=y + 28,
                action="quit",
                payload=None,
                kind="danger",
                active=False,
                label=f"Fechar {state.name}",
                radius=8,
            )
        )

        self._redraw_regions()

    def _redraw_regions(self) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        canvas.delete("region")

        for region in self._regions:
            hovered = region.key == self._hovered_key
            self._draw_region(canvas, region, hovered)

    def _draw_region(
        self,
        canvas: tk.Canvas,
        region: _HitRegion,
        hovered: bool,
    ) -> None:
        x1, y1, x2, y2 = region.x1, region.y1, region.x2, region.y2
        cy = (y1 + y2) / 2.0
        cx = (x1 + x2) / 2.0
        tags = ("region", f"region:{region.key}")

        if region.kind == "button":
            fill = PILL_HOVER_BG if hovered else SURFACE_BG
            outline = "#3a3a4b" if hovered else SURFACE_BORDER
            if region.key == "summon" and region.active and not hovered:
                outline = "#4b4130"
            _draw_rounded_rect(
                canvas,
                x1,
                y1,
                x2,
                y2,
                region.radius,
                fill=fill,
                outline=outline,
                width=1,
                tags=tags,
            )
            if region.key == "summon":
                dot_color = ACCENT_GOLD if region.active else TEXT_MUTED
                canvas.create_oval(
                    x1 + 11,
                    cy - 3,
                    x1 + 17,
                    cy + 3,
                    fill=dot_color,
                    outline="",
                    tags=tags,
                )
                canvas.create_text(
                    x1 + 25,
                    cy,
                    text=region.label,
                    font=FONT_BODY_BOLD,
                    fill=TEXT_PRIMARY,
                    anchor=tk.W,
                    tags=tags,
                )
            else:
                canvas.create_text(
                    cx,
                    cy,
                    text=region.label,
                    font=FONT_BODY,
                    fill=TEXT_PRIMARY if hovered else TEXT_SECONDARY,
                    anchor=tk.CENTER,
                    tags=tags,
                )

        elif region.kind == "toggle":
            fill = PILL_HOVER_BG if hovered else CARD_BG
            outline = SURFACE_BORDER if hovered else ""
            _draw_rounded_rect(
                canvas,
                x1,
                y1,
                x2,
                y2,
                region.radius,
                fill=fill,
                outline=outline,
                width=1,
                tags=tags,
            )
            canvas.create_text(
                x1 + 8,
                cy,
                text=region.label,
                font=FONT_BODY,
                fill=TEXT_PRIMARY,
                anchor=tk.W,
                tags=tags,
            )
            pill_w = 38
            pill_h = 18
            px2 = x2 - 6
            px1 = px2 - pill_w
            py1 = cy - pill_h / 2.0
            py2 = cy + pill_h / 2.0
            if region.active:
                pill_fill = ACCENT_GOLD_HOVER if hovered else ACCENT_GOLD
                _draw_rounded_rect(
                    canvas,
                    px1,
                    py1,
                    px2,
                    py2,
                    pill_h / 2.0,
                    fill=pill_fill,
                    outline="",
                    tags=tags,
                )
                canvas.create_text(
                    (px1 + px2) / 2.0,
                    cy,
                    text="ON",
                    font=FONT_PILL,
                    fill=ACCENT_TEXT,
                    anchor=tk.CENTER,
                    tags=tags,
                )
            else:
                _draw_rounded_rect(
                    canvas,
                    px1,
                    py1,
                    px2,
                    py2,
                    pill_h / 2.0,
                    fill=SWITCH_OFF_BG,
                    outline=SWITCH_OFF_BORDER,
                    width=1,
                    tags=tags,
                )
                canvas.create_text(
                    (px1 + px2) / 2.0,
                    cy,
                    text="OFF",
                    font=FONT_PILL,
                    fill=TEXT_MUTED,
                    anchor=tk.CENTER,
                    tags=tags,
                )

        elif region.kind == "segment":
            if region.active:
                fill = ACCENT_GOLD_HOVER if hovered else ACCENT_GOLD
                text_color = ACCENT_TEXT
                font = FONT_PILL
            elif hovered:
                fill = PILL_HOVER_BG
                text_color = TEXT_PRIMARY
                font = FONT_PILL_REGULAR
            else:
                fill = SURFACE_BG
                text_color = TEXT_SECONDARY
                font = FONT_PILL_REGULAR

            if region.active or hovered:
                _draw_rounded_rect(
                    canvas,
                    x1,
                    y1,
                    x2,
                    y2,
                    region.radius,
                    fill=fill,
                    outline="",
                    tags=tags,
                )
            canvas.create_text(
                cx,
                cy,
                text=region.label,
                font=font,
                fill=text_color,
                anchor=tk.CENTER,
                tags=tags,
            )

        elif region.kind == "danger":
            fill = DANGER_HOVER_BG if hovered else CARD_BG
            outline = "#4b2831" if hovered else ""
            _draw_rounded_rect(
                canvas,
                x1,
                y1,
                x2,
                y2,
                region.radius,
                fill=fill,
                outline=outline,
                width=1,
                tags=tags,
            )
            canvas.create_text(
                cx,
                cy,
                text=region.label,
                font=FONT_BODY_BOLD if hovered else FONT_BODY,
                fill=DANGER_TEXT,
                anchor=tk.CENTER,
                tags=tags,
            )

    def _hit_test(self, x: int, y: int) -> _HitRegion | None:
        for region in self._regions:
            if region.x1 <= x <= region.x2 and region.y1 <= y <= region.y2:
                return region
        return None

    def _handle_motion(self, event: tk.Event[Any]) -> None:
        region = self._hit_test(event.x, event.y)
        new_key = region.key if region is not None else None
        if new_key != self._hovered_key:
            self._hovered_key = new_key
            if self._canvas is not None:
                self._canvas.configure(cursor="hand2" if new_key else "arrow")
            self._redraw_regions()

    def _handle_leave(self, _event: tk.Event[Any]) -> None:
        if self._hovered_key is not None:
            self._hovered_key = None
            if self._canvas is not None:
                self._canvas.configure(cursor="arrow")
            self._redraw_regions()

    def _handle_click(self, event: tk.Event[Any]) -> None:
        region = self._hit_test(event.x, event.y)
        if region is None:
            return
        action = region.action
        payload = region.payload
        self.hide()
        self._on_action(action, payload)

    def _handle_escape(self, _event: tk.Event[Any]) -> str:
        self.hide()
        return "break"

    def _handle_focus_out(self, event: tk.Event[Any]) -> None:
        if not self._focus_ready or not self._open:
            return
        if event.widget is not self._win:
            return
        self.hide()


class ProfileDialog:
    """Asks for the cat's name and the user's birthday. The cat goes on living while it is open."""

    def __init__(self, parent: tk.Misc, name: str, birthday: str, on_save: Callable[[str, str], None]) -> None:
        self._on_save = on_save
        self.win = win = tk.Toplevel(parent, bg=CARD_BG, padx=18, pady=14)
        win.title("GatoMatz")
        win.resizable(False, False)
        win.wm_attributes("-topmost", True)
        self.name = self._field("Nome do gato", name)
        self.birthday = self._field("Seu aniversário (dia/mês, opcional)", birthday)
        self.error = tk.Label(win, text="", bg=CARD_BG, fg=DANGER_TEXT, font=FONT_BODY)
        self.error.pack(anchor=tk.W)
        tk.Button(
            win, text="Salvar", command=self.save, bg=ACCENT_GOLD, fg=ACCENT_TEXT, activebackground=ACCENT_GOLD_HOVER,
            font=FONT_BODY_BOLD, relief=tk.FLAT, padx=18, pady=4,
        ).pack(anchor=tk.E)
        win.bind("<Return>", lambda _e: self.save())
        win.bind("<Escape>", lambda _e: win.destroy())
        win.update_idletasks()
        x = (win.winfo_screenwidth() - win.winfo_reqwidth()) // 2
        win.geometry(f"+{x}+{(win.winfo_screenheight() - win.winfo_reqheight()) // 2}")
        self.name.focus_force()

    def _field(self, label: str, value: str) -> tk.Entry:
        tk.Label(self.win, text=label, bg=CARD_BG, fg=TEXT_SECONDARY, font=FONT_BODY).pack(anchor=tk.W)
        entry = tk.Entry(
            self.win, width=30, bg=SURFACE_BG, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY, font=FONT_BODY, relief=tk.FLAT,
        )
        entry.insert(0, value)
        entry.pack(fill=tk.X, ipady=5, pady=(3, 10))
        return entry

    def save(self) -> None:
        birthday = parse_birthday(self.birthday.get())
        if birthday is None:
            self.error.config(text="Escreva o dia e o mês, como 25/12.")
            return
        self._on_save(" ".join(self.name.get().split())[:NAME_MAX] or DEFAULT_NAME, birthday)
        self.win.destroy()
